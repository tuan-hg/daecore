"""Exclusive admission leaves an operation holding the installation alone, or leaves nothing held."""
import threading

import pytest

from daecore.operations.admission import admit_operation
from daecore.operations.context import OperationContext
from daecore.operations.contract import Initiator
from daecore.operations.errors import OperationAuthorityError
from daecore.operations.lease import acquire_operation_admission_lease


def _offline_operation():
    return admit_operation('daecore.cli.store.restore', initiator=Initiator.RECOVERY)


def test_exclusive_admission_binds_to_the_operation_and_excludes_everyone_else(isolated_control):
    operation = _offline_operation()

    assert operation.acquire_exclusive_admission(timeout_sec=0.0) is True

    try:
        assert operation.has_admission_lease
        assert acquire_operation_admission_lease(exclusive=False) is None
    finally:
        operation.release_admission_lease()


def test_a_live_holder_leaves_the_operation_without_a_lease(isolated_control):
    holder = acquire_operation_admission_lease(exclusive=False)
    assert holder is not None
    operation = _offline_operation()

    try:
        assert operation.acquire_exclusive_admission(timeout_sec=0.0) is False
        assert not operation.has_admission_lease
    finally:
        holder.release()


def test_admission_waits_for_a_holder_that_lets_go_in_time(isolated_control):
    holder = acquire_operation_admission_lease(exclusive=False)
    assert holder is not None
    operation = _offline_operation()
    letting_go = threading.Timer(0.2, holder.release)
    letting_go.start()

    try:
        assert operation.acquire_exclusive_admission(timeout_sec=10.0) is True
    finally:
        letting_go.join()
        operation.release_admission_lease()


def test_a_refused_bind_releases_the_lease_it_just_took(isolated_control, monkeypatch):
    """A leaked exclusive lease would refuse every other operation until this process exits."""
    offered = []

    def refuse(_context, lease):
        # Holding it here means only an explicit release can free it, not its collection.
        offered.append(lease)
        raise OperationAuthorityError('operation context cannot bind another lease')

    operation = _offline_operation()
    monkeypatch.setattr(OperationContext, 'bind_admission_lease', refuse)

    with pytest.raises(OperationAuthorityError, match='cannot bind another lease'):
        operation.acquire_exclusive_admission(timeout_sec=0.0)

    released = acquire_operation_admission_lease(exclusive=True)
    assert len(offered) == 1
    assert released is not None
    released.release()
