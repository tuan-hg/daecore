"""CLI orchestration for independent corpus and native catch-up lanes."""
from __future__ import annotations

import argparse
import contextlib
import sys
from typing import Any

from daecore.cli import exit_codes
from daecore.sync.discovery import persist_native_discovery
from daecore.sync.result import LaneResult


def catch_up_all(args: argparse.Namespace) -> list[LaneResult]:
    """Attempt every enabled workspace and every consented native source.

    Lanes are independent: one failure does not skip the rest. Consent is
    never granted here.
    """
    lanes: list[LaneResult] = []
    lanes.extend(_catch_up_workspaces(args))
    lanes.extend(_catch_up_native())
    return lanes


def _catch_up_workspaces(args: argparse.Namespace) -> list[LaneResult]:
    from daecore.cli.retrieval_commands.refresh import cmd_refresh
    from daecore.config import load_config
    from daecore.config.application import hard_refresh_required
    from daecore.workspace.registry import load_registry

    try:
        registry = load_registry()
    except Exception as exc:  # noqa: BLE001 - report the registry as one failed lane
        return [LaneResult(
            lane_id='registry',
            family='corpus',
            source_ref=None,
            ok=False,
            detail=str(exc),
            repair='daecore absorb',
        )]
    if registry is None or not registry.enabled_workspaces():
        return []
    try:
        config = load_config()
        if hard_refresh_required(config):
            return [LaneResult(
                lane_id='configuration',
                family='corpus',
                source_ref=None,
                ok=False,
                detail='a hard configuration change requires an explicit refresh',
                repair='daecore refresh --all',
            )]
    except Exception as exc:  # noqa: BLE001
        return [LaneResult(
            lane_id='configuration',
            family='corpus',
            source_ref=None,
            ok=False,
            detail=str(exc),
            repair='daecore refresh',
        )]
    lanes: list[LaneResult] = []
    for entry in registry.enabled_workspaces():
        child = argparse.Namespace(**dict(vars(args)))
        child.rebuild_global = False
        child.cold = False
        child.reembed_only = False
        child._complete_profile_transition = False
        child._skip_daemon_restart = True
        child._workspace_id = entry.workspace_id
        try:
            if bool(getattr(args, 'json', False)):
                # ``sync --json`` owns stdout's single machine envelope.
                # Refresh is an internal child whose human progress remains
                # useful, but it must stay on stderr in that mode.
                with contextlib.redirect_stdout(sys.stderr):
                    rc = cmd_refresh(child)
            else:
                rc = cmd_refresh(child)
        except Exception as exc:  # noqa: BLE001 - other lanes still run
            lanes.append(LaneResult(
                lane_id=entry.workspace_id,
                family='corpus',
                source_ref=entry.source_ref,
                ok=False,
                detail=str(exc),
                repair='daecore refresh',
            ))
            continue
        lanes.append(LaneResult(
            lane_id=entry.workspace_id,
            family='corpus',
            source_ref=entry.source_ref,
            ok=rc == exit_codes.OK,
            detail='current' if rc == exit_codes.OK else f'refresh exited {rc}',
            repair=None if rc == exit_codes.OK else 'daecore refresh',
        ))
    return lanes


def _catch_up_native() -> list[LaneResult]:
    from daecore.config import load_config
    from daecore.memory.native_import import (
        discover_native_memory_sources,
        import_native_memory_sources,
        select_consented_native_memory_sources,
    )
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import command_argument

    lanes: list[LaneResult] = []
    try:
        discovered = discover_native_memory_sources(include_empty=True)
        registry = load_registry()
        names = {
            entry.workspace_id: entry.display_name
            for entry in (registry.workspaces if registry is not None else ())
        }
        from daecore.memory.native_import import consent_state

        consent = consent_state()

        discovery_rows = persist_native_discovery(
            discovered,
            complete_scan=True,
            workspace_display=names,
            existing_consent=consent,
        )
        selected = select_consented_native_memory_sources(
            discovered,
            state=consent,
            include_all_consent=True,
        )
    except Exception as exc:  # noqa: BLE001
        return [LaneResult(
            lane_id='native-discovery',
            family='native',
            source_ref=None,
            ok=False,
            detail=str(exc),
            repair='daecore sync',
        )]
    for row in discovery_rows:
        if row.consent_key in consent:
            continue
        lanes.append(LaneResult(
            lane_id=row.consent_key,
            family='native',
            source_ref=row.source_ref,
            ok=True,
            detail='available; not connected',
            next_action=(
                'daecore sync connect '
                f'{command_argument(row.source_ref)}'
            ),
            applicable=False,
        ))
    if not selected:
        return lanes
    try:
        config = load_config()
    except Exception as exc:  # noqa: BLE001
        return [LaneResult(
            lane_id='native-config',
            family='native',
            source_ref=None,
            ok=False,
            detail=str(exc),
            repair='daecore sync',
        )]
    grouped: dict[str, list[Any]] = {}
    for source in selected:
        grouped.setdefault(source.consent_key, []).append(source)
    for consent_key, source_group in grouped.items():
        source = source_group[0]
        identity = _source_ref_for(source, consent=consent, names=names)
        try:
            report = import_native_memory_sources(config, source_group)
        except Exception as exc:  # noqa: BLE001 - remaining native lanes still run
            lanes.append(LaneResult(
                lane_id=consent_key,
                family='native',
                source_ref=identity,
                ok=False,
                detail=str(exc),
                repair='daecore sync',
            ))
            continue
        errors = [str(error) for error in report.errors]
        skipped_oversize = int(getattr(report, 'skipped_oversize', 0) or 0)
        if skipped_oversize:
            errors.append(
                f'{skipped_oversize} native-memory item(s) exceeded the size limit'
            )
        if int(getattr(report, 'transient_unavailable_sources', 0) or 0):
            errors.append('one or more native-memory directories could not be fully read')
        lanes.append(LaneResult(
            lane_id=consent_key,
            family='native',
            source_ref=identity,
            ok=not errors,
            detail=(
                'current'
                if not errors
                else '; '.join(errors)
            ),
            repair=(
                None if not errors else 'daecore sync'
            ),
        ))
    return lanes


def _source_ref_for(
    source: Any,
    *,
    consent: dict[str, dict[str, Any]],
    names: dict[str, str],
) -> str:
    from daecore.sync.identity import consent_identity_fields

    return consent_identity_fields(
        kind=source.kind,
        consent_key=source.consent_key,
        workspace_display=names.get(source.workspace_id or ''),
        workspace_id=source.workspace_id,
        existing=consent.get(source.consent_key, {}),
    )['source_ref']


__all__ = ['catch_up_all']
