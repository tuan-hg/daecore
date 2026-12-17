"""Independent corpus and native catch-up lanes."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from daecore import exit_codes
from daecore.sync.result import LaneResult


def catch_up_all(*, refresh: Callable[[Any | None], int],
                 on_wait: Callable[[float], None] | None = None) -> list[LaneResult]:
    """Attempt every enabled workspace and every consented native source.

    Lanes are independent: one failure does not skip the rest. The only
    consent granted here is for an enabled workspace's own memory. A
    workspace whose index Daecore's own update holds waits for that update
    to pause, and ``on_wait`` hears the wait's limit in seconds.
    """
    lanes: list[LaneResult] = []
    lanes.extend(_catch_up_workspaces(refresh, on_wait))
    lanes.extend(_catch_up_native())
    return lanes


def _repair(detail: str, entry, registry) -> str | None:
    """What clears a workspace's catch-up state: a sync again only where one can."""
    from daecore.workspace.scope import display_label

    if detail == 'current':
        return None
    if detail in {'index-fault', 'contract'}:
        return 'daecore refresh --all'
    if detail == 'missing':
        return ('restore its folder, or run '
                f'`daecore add <new folder> --reattach {display_label(entry, registry)}` if it moved')
    if detail == 'inaccessible':
        return 'give your account access to its folder, then run `daecore sync`'
    if detail == 'removing':
        return f'daecore remove {display_label(entry, registry)}'
    if detail == 'incomplete':
        return 'daecore sources -v'
    return 'daecore sync'


def _check_in_turn(serving, workspace, model, on_wait) -> str:
    """Compare one workspace and publish what changed, once Daecore's own update lets go of its index.

    Operator priority asks a running automatic update to pause at its next save point, as refresh
    does, and the check waits while that update finishes its step. Only a held index is waited
    out; any other answer stands. ``busy`` means the index stayed held past the wait's limit, or another writer
    kept it busy, so the comparison has to run again.
    """
    from daecore.retrieval import rebuild
    from daecore.retrieval.embedders import embed_passages
    from daecore.retrieval.file_turns import Walked
    from daecore.storage.index.generations import GenerationLeaseHeldError, manual_build_priority

    def waiting(limit):
        # A loaded model is never held while waiting for the index; the next read loads it again.
        model.release()
        if on_wait is not None:
            on_wait(limit)

    try:
        with manual_build_priority('sync'):
            wait = rebuild.ManualBuildWait(on_wait=waiting)
            checked = wait.run(lambda: serving.file_turns.check_workspace(workspace, trigger='sync', wait_turn=True))
            # A comparison that another process overtook, whose rows the service's edits kept changing, or that a
            # new index interrupted finishes when sync runs again: its index stayed busy. Otherwise the walk's own
            # word stands, such as incomplete for a folder that could not be listed.
            overtaken = {Walked.OVERTAKEN, Walked.NEW_INDEX, Walked.ROWS_CHANGED}
            detail = 'busy' if checked.kind in overtaken else checked.end
            if checked.kind.compared:
                done = serving.file_turns.drain_ready(workspace, embed=lambda chunks: embed_passages(chunks, model),
                                                      wait_for_lease=wait.run)
                if detail == 'complete' or done.end in {'index-fault', 'contract'}:
                    detail = 'current' if done.end == 'empty' else done.end
    except GenerationLeaseHeldError:
        return 'busy'
    return detail


def _catch_up_workspaces(refresh: Callable[[Any | None], int],
                         on_wait: Callable[[float], None] | None) -> list[LaneResult]:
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
                detail='new settings need every index rebuilt',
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
    from contextlib import ExitStack
    from dataclasses import replace
    from pathlib import Path

    from daecore.retrieval.embedders import BuildEmbedderLease
    from daecore.server.lifecycle import ServingContext

    lanes = []
    with ExitStack() as stack:
        serving = stack.enter_context(ServingContext(config))
        model = BuildEmbedderLease(model_id=config.embedder_model)
        stack.callback(model.release)
        for entry in entries:
            scope = entry.workspace_id
            try:
                if entry.availability == 'catchup':
                    result = refresh(entry)
                    detail = 'current' if result == exit_codes.OK else f'catch-up publication exited {result}'
                elif entry.availability != 'available':
                    detail = entry.availability
                else:
                    workspace = replace(config, repo_root=Path(entry.root_path), workspace_id=scope)
                    detail = _check_in_turn(serving, workspace, model, on_wait)
            except Exception as exc:  # noqa: BLE001 - a failed workspace never suppresses its neighbors
                detail = str(exc)
            lanes.append(LaneResult(lane_id=scope, family='corpus', source_ref=entry.source_ref, ok=detail == 'current',
                                    detail=detail, repair=_repair(detail, entry, registry)))
    return lanes


def _finished_disconnections() -> list[LaneResult]:
    """With nothing to import, a disconnection that stopped partway still finishes."""
    from daecore.sync.consent import iter_disconnection_errors

    try:
        errors = list(iter_disconnection_errors(()))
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
    from daecore.memory.consent import consent_state
    from daecore.sync.consent import iter_disconnection_errors
    from daecore.sync.full_scan import FullScan
    from daecore.sync.reattach import import_native_sources
    from daecore.sync.recorded_sources import found_but_unconnected, pair_recorded_sources
    from daecore.workspace.scope import command_argument

    lanes: list[LaneResult] = []
    scan = FullScan()
    try:
        scan.run()
    except Exception as exc:  # noqa: BLE001 - discovery is one independently failing lane
        return [LaneResult(
            lane_id='native-discovery',
            family='native',
            source_ref=None,
            ok=False,
            detail=str(exc),
            repair='daecore sync',
        )]
    consent, selected = scan.consent, scan.sources
    for row in (recorded.scan for recorded in found_but_unconnected(pair_recorded_sources(consent, scan.rows))):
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
            report = import_native_sources(config, source_group)
            # A source that took back its kept memory's identity can have a new name.
            identity = consent_state().get(consent_key, {}).get('source_ref', identity)
            retirement_errors = list(iter_disconnection_errors(report.gone_sources))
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
            errors.append('some memory folders could not be fully read')
        # Syncing again helps only with an error it can clear; the others name what the user does.
        retryable = report.retry_helps or bool(retirement_errors)
        lanes.append(LaneResult(
            lane_id=consent_key,
            family='native',
            source_ref=identity,
            ok=not errors,
            detail='; '.join(errors) if errors else disconnected if report.gone_sources else 'current',
            repair='daecore sync' if retryable else None,
            # None fails the lane: syncing again repairs neither a size refusal
            # nor a folder that is gone.
            warnings=(
                *(f'skipped {item}' for item in getattr(report, 'skipped', ()) or ()),
                *(f'folder gone: {path}; its memory has left' for path in report.left_folders),
                *((disconnected,) if report.gone_sources else ()),
            ),
            leaving=tuple((str(path), leaves_at) for path, leaves_at in report.waiting_folders.items()),
        ))
    return lanes
