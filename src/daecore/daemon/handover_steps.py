"""What a handover asks a runtime it built to do, before that runtime's commands take over.

The handover runs these steps through the ``activate`` and ``finish-update`` entries of
:mod:`daecore.entry`, in the runtime's own Python.

``activate [<tree> <hash>]`` selects this runtime on an install that has none selected. No
daemon of this install is running and there is no predecessor to fall back to, so this needs
no fence: it checks the runtime can serve the home, then points at it.

``finish-update`` finishes an interrupted update in the release that started it. A recovery
kit runs it in its own candidate, on a machine that may have no network.
"""
from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path


def activate(source_path: str | None = None, source_hash: str | None = None) -> None:
    """Point at this runtime; ``source_path`` names the tree it was built from, if any."""
    from daecore import __version__
    from daecore.daemon import candidate_checks, release_notices, runtime
    from daecore.daemon.update import state as update_state
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    target = Path(sys.prefix).resolve()
    candidate_checks.validate_runtime_candidate(target)
    with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
        runtime.publish_native_relay(target)
        runtime.flip_to(target)
        update_state.write_update_state(update_state.UpdateState(
            source_kind='local' if source_path else 'published', installed_version=__version__,
            runtime_target=str(target), source_path=source_path, source_hash=source_hash,
            source_revision=release_notices.committed_revision(source_path) if source_path else None,
            checked_at=time.time(),
        ))
        runtime.record_runtime_outcome(target, verified=True)


def finish_update() -> None:
    """Finish the interrupted update, or say why it still needs attention."""
    from daecore import term
    from daecore.daemon.update import dispatch as update_dispatch
    from daecore.daemon.update import journal as update_journal

    outcome = update_dispatch.recover_pending()
    if outcome is None:
        return
    if not update_dispatch.recovery_settled(outcome):
        raise RuntimeError(outcome.detail)
    if outcome.status not in update_journal.RESOLVED_RECOVERY:
        term.step('warn', 'Undid the interrupted update', detail=outcome.detail, fix=outcome.repair,
                  persistent=True, stream=sys.stdout)
        return
    term.step('ok', 'Finished the interrupted update', detail=outcome.detail, stream=sys.stdout)


def run_step(step: Callable[[], None]) -> int:
    """Run one step for its entry; a refusal is shown as one failed step and exits with status 1."""
    from daecore import term

    try:
        step()
    except (OSError, RuntimeError, ValueError) as exc:
        term.step('fail', 'Could not finish the install', detail=str(exc), stream=sys.stderr)
        return 1
    return 0
