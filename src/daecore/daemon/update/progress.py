"""What the update worker shows while it runs: one live stage, and each failure told once."""
from __future__ import annotations

import contextlib
import sys

from daecore._exclusive_lock import lock_fault

VERIFICATION_STAGE = "Verifying the installation, models and stored data"

# The stage a failure belongs to; this single-use worker reports one at a time.
_STAGE = ["Updating Daecore"]


class ShownFailure(RuntimeError):
    """A failure the worker already showed where it happened."""


def progress_stage(label: str) -> None:
    """Name actual work on the worker's live row; captured output keeps only
    problems and the parent's settled stages, like the finished screen."""
    from daecore import term

    _STAGE[0] = label
    with contextlib.suppress(OSError, ValueError):
        term.step("info", label, stream=sys.stdout)


def show_failure(exc: BaseException) -> None:
    """Tell a failure once, on the stage it stopped, instead of a traceback,
    and keep an unexpected failure's traceback in the crash log."""
    from daecore import term
    from daecore.observability.crash_log import write_crash_log
    from daecore.private_files import ControlCustodyError, custody_refusal

    if isinstance(exc, ControlCustodyError):
        problem, remedy = custody_refusal(exc)
        with contextlib.suppress(OSError, ValueError):
            term.step("fail", _STAGE[0], detail=problem, path=exc.path,
                      fix=f"{remedy}, then run daecore update", stream=sys.stdout)
    elif (fault := lock_fault(exc)) is not None:
        # The operator's to repair, not a crash: its fix, and no crash log.
        with contextlib.suppress(OSError, ValueError):
            term.step("fail", _STAGE[0], detail=fault.problem, fix=fault.action, stream=sys.stdout)
    elif not isinstance(exc, ShownFailure):
        with contextlib.suppress(OSError, ValueError):
            term.step("fail", _STAGE[0], detail=term.reason(exc), stream=sys.stdout)
        # A failure re-told from an interrupted run has no traceback to keep.
        if exc.__traceback__ is not None:
            write_crash_log(exc, ["update"])


__all__ = [
    'VERIFICATION_STAGE',
    'ShownFailure',
    'progress_stage',
    'show_failure',
]
