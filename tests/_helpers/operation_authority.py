"""Test-only operation contexts for offline store mutations."""

from __future__ import annotations

from contextlib import contextmanager


@contextmanager
def offline_store_operation(operation_type: str):
    """Run one test under a real exclusive cutover authority."""
    from daecore.operations.admission import admit_operation
    from daecore.operations.context import (
        activate_operation_context,
        current_operation_context,
    )
    from daecore.operations.contract import Authority, Effect, Initiator
    from daecore.operations.lease import acquire_operation_admission_lease

    outer = current_operation_context()
    if outer is not None and outer.descriptor.permits(
        Authority.CANONICAL_STORE, Effect.REPLACE,
    ):
        outer.require(Authority.CANONICAL_STORE, Effect.REPLACE)
        yield outer
        return

    restore_outer_lease = outer is not None and outer.has_admission_lease
    if restore_outer_lease:
        outer.release_admission_lease()
    try:
        context = admit_operation(operation_type, initiator=Initiator.INTERNAL)
        try:
            lease = acquire_operation_admission_lease(exclusive=True)
            if lease is None:
                raise RuntimeError(
                    'test could not take the exclusive store lease; '
                    'another operation is holding admission'
                )
            context.bind_admission_lease(lease)
            context._set_offline_phase('cutover')
            with activate_operation_context(context):
                yield context
        finally:
            context.close()
    finally:
        if restore_outer_lease:
            resumed = acquire_operation_admission_lease(exclusive=False)
            if resumed is None:  # pragma: no cover - single-process suite
                raise RuntimeError('test could not restore the caller lease')
            outer.bind_admission_lease(resumed)


__all__ = ['offline_store_operation']
