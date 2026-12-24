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
    refresh_request=None,
    workspace: str | None = None,
    flow=None,
) -> int:
    """Rebuild the index under the exclusive offline maintenance fence.

    Entered when the dispatch seam escalated a resource-heavy refresh to the
    offline operation type. Mirrors the offline migration flow: enter the fence
    inside the already-admitted operation scope, run the rebuild (marking cutover
    at the pointer flip), then verify the current identity and reopen — binding
    the residency decision this operation was admitted under into the reopen
    evidence. ``domain_operation_scope`` reuses the admitted offline context and
    refuses to borrow any other, so the fence is never entered from a live scope.
    ``workspace`` is the only one it is for, and ``flow`` the screen it closes.
    """
    from daecore.daemon.refresh import refresh_offline
    from daecore.retrieval.damaged_index import is_damaged

    if is_damaged(config, every_page=True):
        return refuse_damaged_index()
    term.step(
        'info',
        'Refreshing with Daecore stopped',
        detail='this rebuild needs more memory than it can use while Daecore runs',
        stream=sys.stdout,
    )
    try:
        refreshed = refresh_offline(
            config, decision, cold=cold, registry_override=registry_override,
            workspace_config_overrides=workspace_config_overrides,
            attempt_publication_recovery=attempt_publication_recovery, refresh_request=refresh_request,
        )
    except Exception as exc:  # noqa: BLE001 - the offline surface renders neutrally
        from daecore._exclusive_lock import lock_fault

        if lock_fault(exc) is not None:
            raise  # A lock fault is the operator's to repair; the command boundary reports it.
        return _failure(exc)
    if refreshed.publication is not None:
        code = report.recovered(*refreshed.publication, flow)
        if code == exit_codes.OK:
            _clear_skip(config)
        return code
    # The fence reopened cleanly, and restored a Daecore that ran before.
    _clear_skip(config)
    done = report.Refreshed(refreshed.build, workspace)
    report.partial_warnings(done.status)
    if flow is not None:
        done.close(flow)
    return done.exit_code


def _clear_skip(config) -> None:
    """Forget that the daemon put this work off for lack of memory, or Doctor and status would go on telling it."""
    from daecore.retrieval.resource_posture import clear_daemon_residency_skip

    clear_daemon_residency_skip(config)


def refuse_damaged_index() -> int:
    """The pause must first read the index it would replace, so only a refresh beside a running Daecore repairs one."""
    term.step('fail', 'The search index is damaged, and building a new one needs more free memory',
              detail='Daecore cannot stop to free some, because it would have to read the damaged index first',
              fix='close other programs, then run `daecore refresh --all`', stream=sys.stderr)
    return exit_codes.FAILED


def _failure(exc):
    # Whatever failed, the fence has cleaned up or armed its recovery, so no
    # partial index is served. This run had stopped Daecore already: when the
    # memory was too small even so, the same command would only fail again.
    from daecore.cli.common import host_memory_floor_refusal

    floor = host_memory_floor_refusal(exc, subject='refresh')
    term.step('fail', floor.title if floor else 'The refresh with Daecore stopped did not finish',
              detail=floor.detail if floor else str(exc), fix=floor.fix if floor else 'daecore refresh', stream=sys.stderr)
    return exit_codes.FAILED
