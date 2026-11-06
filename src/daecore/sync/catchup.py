"""Independent corpus and native catch-up lanes."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from daecore import exit_codes
from daecore.sync.discovery import persist_native_discovery
from daecore.sync.result import LaneResult


def catch_up_all(*, refresh: Callable[[Any | None], int]) -> list[LaneResult]:
    """Attempt every enabled workspace and every consented native source.

    Lanes are independent: one failure does not skip the rest. The only
    consent granted here is for an enabled workspace's own memory.
    """
    lanes: list[LaneResult] = []
    lanes.extend(_catch_up_workspaces(refresh))
    lanes.extend(_catch_up_native())
    return lanes


def _catch_up_workspaces(refresh: Callable[[Any | None], int]) -> list[LaneResult]:
    from daecore.config import hard_refresh_required, load_config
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
            repair='daecore add',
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
    except Exception as exc:  # noqa: BLE001 - report failure without skipping native lanes
        return [LaneResult(
            lane_id='configuration',
            family='corpus',
            source_ref=None,
            ok=False,
            detail=str(exc),
            repair='daecore refresh',
        )]
    entries = registry.enabled_workspaces()
    stale = _workspaces_behind(config, entries)
    behind = [entry for entry in entries if entry.workspace_id in stale]
    outcome: int | Exception = exit_codes.OK
    if behind:
        # One workspace refreshes alone; several share one cache-aware global build.
        try:
            outcome = refresh(behind[0] if len(behind) == 1 else None)
        except Exception as exc:  # noqa: BLE001 - native lanes still run after corpus failure
            outcome = exc
    lanes: list[LaneResult] = []
    for entry in entries:
        result = outcome if entry in behind else exit_codes.OK
        failed = isinstance(result, Exception) or result != exit_codes.OK
        lanes.append(LaneResult(
            lane_id=entry.workspace_id,
            family='corpus',
            source_ref=entry.source_ref,
            ok=not failed,
            detail=(
                str(result) if isinstance(result, Exception)
                else f'refresh exited {result}' if failed
                else 'current'
            ),
            repair='daecore refresh' if failed else None,
        ))
    return lanes


def _workspaces_behind(config: Any, entries: list[Any]) -> set[str]:
    """The workspaces whose files the served index does not match.

    Anything that cannot be shown current counts as behind, so a failed check
    costs a rebuild, never a missed change.
    """
    from dataclasses import replace

    from daecore.retrieval.freshness import index_contracts_current, workspace_matches_index
    from daecore.retrieval.workspace_resolution import resolve_workspace_config
    from daecore.server.watch_queues import read_given_up

    every = {entry.workspace_id for entry in entries}
    try:
        given_up = read_given_up()
        if given_up is None or '*' in given_up or not index_contracts_current(config):
            return every
    except Exception:  # noqa: BLE001 - an index that cannot be read is behind
        return every
    # Paths the daemon gave up on can predate the index's latest change.
    behind = {scope for scope, paths in given_up.items() if paths} & every
    for entry in entries:
        if entry.workspace_id in behind:
            continue
        try:
            resolved = resolve_workspace_config(
                entry, embedder_model=config.embedder_model, embed_for_admission=False,
                manifest_index_path=config.index_path,
            )
            if resolved is None or not workspace_matches_index(
                replace(resolved, index_path=config.index_path, is_global=True),
            ):
                behind.add(entry.workspace_id)
        except Exception:  # noqa: BLE001 - a workspace that cannot be checked is behind
            behind.add(entry.workspace_id)
    return behind


def _finished_disconnections() -> list[LaneResult]:
    """With nothing to import, a disconnection that stopped partway still finishes."""
    from daecore.sync.consent import retire_gone_sources

    try:
        errors = retire_gone_sources(())
    except Exception as exc:  # noqa: BLE001 - one failed lane, never a failed sync
        errors = [str(exc)]
    return [LaneResult(
        lane_id='native-disconnection',
        family='native',
        source_ref=None,
        ok=False,
        detail='; '.join(errors),
        repair='daecore sync',
    )] if errors else []


def _catch_up_native() -> list[LaneResult]:
    from daecore.config import load_config
    from daecore.memory.native_folders import leaving_note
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
        from daecore.memory.consent import consent_state
        from daecore.sync.consent import connect_registered_workspaces, retire_gone_sources

        discovery_rows = persist_native_discovery(
            discovered,
            complete_scan=True,
            workspace_display=names,
        )
        connect_registered_workspaces(discovered, registry)
        consent = consent_state()
        selected = select_consented_native_memory_sources(
            discovered,
            state=consent,
            include_all_consent=True,
        )
    except Exception as exc:  # noqa: BLE001 - discovery is one independently failing lane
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
        return lanes + _finished_disconnections()
    try:
        config = load_config()
    except Exception as exc:  # noqa: BLE001 - retain discovered lanes when import cannot start
        return lanes + [LaneResult(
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
        identity = consent[consent_key]['source_ref']
        try:
            report = import_native_memory_sources(config, source_group)
            retirement_errors = retire_gone_sources(report.gone_sources)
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
        disconnected = 'disconnected: every folder stayed missing past the wait, and their memory has left'
        errors = [*(str(error) for error in report.errors), *retirement_errors]
        if int(getattr(report, 'transient_unavailable_sources', 0) or 0):
            errors.append('one or more native-memory directories could not be fully read')
        lanes.append(LaneResult(
            lane_id=consent_key,
            family='native',
            source_ref=identity,
            ok=not errors,
            detail='; '.join(errors) if errors else disconnected if report.gone_sources else 'current',
            repair=(
                None if not errors else 'daecore sync'
            ),
            # None fails the lane: syncing again repairs neither a size refusal
            # nor a folder that is gone.
            warnings=(
                *(f'skipped {item}' for item in getattr(report, 'skipped', ()) or ()),
                *(leaving_note(path, leaves_at) for path, leaves_at in report.waiting_folders.items()),
                *(f'folder gone: {path}; its memory has left' for path in report.left_folders),
                *((disconnected,) if report.gone_sources else ()),
            ),
        ))
    return lanes
