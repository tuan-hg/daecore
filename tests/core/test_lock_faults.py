"""A coordination lock's fault stays recognizable behind the errors that report it."""
from __future__ import annotations

import errno

from daecore._exclusive_lock import ExecutionQueueLockError, lock_fault


def test_a_lock_faults_own_text_names_its_repair():
    fault = ExecutionQueueLockError('native', errno.EACCES, 5)
    # Any message that shows the fault tells the operator what to do; a screen with its own fix line shows
    # the problem alone.
    assert fault.problem == 'Daecore could not acquire its model execution lock (EACCES).'
    assert str(fault) == ("Daecore could not acquire its model execution lock (EACCES); repair access to "
                          "Daecore's coordination files, then run `daecore doctor` and retry.")
    assert f'setup stopped: {fault}'.endswith(f'{fault.action}.')


def test_a_lock_fault_is_found_behind_a_wrapper_inside_a_group():
    fault = ExecutionQueueLockError('native', errno.EACCES, 5)
    try:
        raise RuntimeError('maintenance entry failed') from fault
    except RuntimeError as wrapped:
        entry = wrapped
    # A refusal raised from a group names the group, not the member that carries the fault.
    refusal = RuntimeError('publication failed')
    refusal.__cause__ = BaseExceptionGroup('publication and its resumption failed',
                                           [ValueError('resumption refused'), entry])
    assert lock_fault(refusal) is fault
    assert lock_fault(fault) is fault


def test_only_an_explicit_cause_counts():
    fault = ExecutionQueueLockError('control', errno.EACCES, None)
    try:
        try:
            raise fault
        except OSError:
            raise RuntimeError('cleanup failed afterwards')  # noqa: B904 - an implicit context, on purpose
    except RuntimeError as later:
        assert later.__context__ is fault
        assert lock_fault(later) is None
    assert lock_fault(None) is None
