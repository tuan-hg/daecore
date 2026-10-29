"""Render the result of the existing exclusive refresh operation."""
from __future__ import annotations

import sys

from daecore import exit_codes, term

from . import refresh_reporting as report


def run(
    config,
    decision,
    *,
    cold: bool = False,
    registry_override=None,
    workspace_config_overrides=None,
    attempt_publication_recovery: bool = False,
    connected: bool = False,
    flow=None,
    finish_flow: bool = False,
) -> int:
    """Rebuild the index under the exclusive offline maintenance fence.

    Entered when the dispatch seam escalated a resource-heavy refresh to the
    offline operation type. Mirrors the offline migration flow: enter the fence
    inside the already-admitted operation scope, run the rebuild (marking cutover
    at the pointer flip), then verify the current identity and reopen — binding
    the residency decision this operation was admitted under into the reopen
    evidence. ``domain_operation_scope`` reuses the admitted offline context and
    refuses to borrow any other, so the fence is never entered from a live scope.
    """
    from daecore.daemon.refresh import refresh_offline

    term.step(
        'info',
        'Maintenance',
        detail=(
            'resource-heavy rebuild requires exclusive maintenance; entering '
            'offline automatically'
        ),
        stream=sys.stdout,
    )
    try:
        refreshed = refresh_offline(
            config, decision, cold=cold, registry_override=registry_override,
            workspace_config_overrides=workspace_config_overrides,
            attempt_publication_recovery=attempt_publication_recovery,
        )
    except Exception as exc:  # noqa: BLE001 - the offline surface renders neutrally
        from daecore._exclusive_lock import lock_fault

        if lock_fault(exc) is not None:
            raise  # A lock fault is the operator's to repair; the command boundary reports it.
        return _failure(exc)
    result = refreshed.build
    publication_recovery = refreshed.publication
    if publication_recovery is not None:
        return _finish_publication(publication_recovery, config, flow, finish_flow)
    return _finish_build(result, config, connected, flow, finish_flow)


def _failure(exc):
    # Any offline failure renders a neutral refusal, mirroring the offline
    # migration surface: a fence that could not be entered/held (a
    # concurrent lifecycle operation holds the lease), a build failure
    # (already reopened on the frozen identity above), or a cutover-phase
    # failure deferred to adjudicated recovery. Fence entry/exit has already
    # cleaned up or armed recovery, so no partial index is ever served.
    # The exception: this scope IS the offline destination, so a
    # host-memory floor reached here has nowhere left to escalate to and
    # must not send the operator back around the same command.
    from daecore.cli.common import host_memory_floor_refusal

    floor = host_memory_floor_refusal(exc, subject='refresh')
    title = floor.title if floor else 'offline refresh did not complete'
    term.step(
        'fail',
        title,
        detail=floor.detail if floor else str(exc),
        stream=sys.stderr,
    )
    term.fix_hint(
        floor.fix if floor else 'daecore refresh', stream=sys.stderr,
    )
    return exit_codes.FAILED


def _finish_publication(publication_recovery, config, flow, finish_flow):
    recovery_rc, recovery_note = report.publication_outcome(*publication_recovery)
    if recovery_rc == exit_codes.OK:
        from daecore.retrieval.resource_posture import clear_daemon_residency_skip

        clear_daemon_residency_skip(config)
    if flow is not None:
        flow.stage(
            'verify', 'Completed interrupted publication', detail=recovery_note,
        )
        if finish_flow and not flow.finished:
            flow.finish(
                'ready' if recovery_rc == exit_codes.OK else 'partial',
                detail=recovery_note,
            )
    return recovery_rc


def _finish_build(result, config, connected, flow, finish_flow):
    assert result is not None
    chunk_count = int(result.get('chunk_count', 0))
    memory_projection_degraded = bool(result.get('memory_projection_degraded'))
    publication_incomplete = result.get('publication_incomplete')
    # The fence reopened cleanly, so the resource-heavy whole-index rebuild the
    # daemon deferred has now run under the exclusive path; clear the durable
    # residency-skip marker so doctor/status stop nagging. Any failure returned
    # above, so this clear is success-gated.
    from daecore.retrieval.resource_posture import clear_daemon_residency_skip
    clear_daemon_residency_skip(config)
    # The fence has reopened and, when one was running before maintenance,
    # restored the daemon; render the verdict.
    report.partial_warnings(
        memory_projection_degraded=memory_projection_degraded,
        publication_incomplete=publication_incomplete,
        unavailable_workspaces=result.get('unavailable_workspaces'),
    )
    report.build_receipt(result)
    if flow is not None:
        if finish_flow and not flow.finished:
            flow.finish(
                (
                    'ready'
                    if chunk_count > 0
                    and not memory_projection_degraded
                    and not publication_incomplete
                    and not result.get('unavailable_workspaces')
                    else 'partial'
                ),
                detail=f'rebuilt {term.count(chunk_count, "chunk")} under exclusive maintenance',
            )
    elif not connected:
        term.summary(
            f"Indexed {term.count(chunk_count, 'chunk')} under exclusive maintenance",
            ok=chunk_count > 0,
            stream=sys.stdout,
        )
    if memory_projection_degraded or publication_incomplete:
        return exit_codes.DRIFT
    if result.get('unavailable_workspaces'):
        return exit_codes.PARTIAL
    return exit_codes.OK
