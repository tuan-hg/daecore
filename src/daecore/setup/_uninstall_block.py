"""The one refusal of every kind of setup that meets an uninstall."""
from __future__ import annotations

import sys

from daecore import term


def stopped_by_uninstall(*, finished_too: bool = True) -> bool:
    """Say why setup cannot go on behind an uninstall, when it cannot. Full setup passes a finished one."""
    from daecore.daemon.uninstall_barrier import (
        FINISH_COMMAND,
        UninstallState,
        inspect_uninstall_transaction,
    )

    barrier = inspect_uninstall_transaction()
    finished = barrier.status is UninstallState.UNINSTALLED
    if barrier.spawn_allowed or (finished and not finished_too):
        return False
    if finished:
        term.step('fail', 'Daecore was uninstalled', fix='daecore setup', stream=sys.stderr)
    else:
        term.step('fail', 'An earlier uninstall is not finished', detail=barrier.reason, fix=FINISH_COMMAND,
                  stream=sys.stderr)
    return True


__all__ = ['stopped_by_uninstall']
