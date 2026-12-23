"""What every writer of the canonical store shares."""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps

from daecore.memory.canonical.connections import StoreConnections
from daecore.memory.canonical.retry_outcomes import current_invocation
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect


def requires_store_effect(effect: Effect):
    def decorate(method):
        @wraps(method)
        def guarded(self, *args, **kwargs):
            require_operation_authority(Authority.CANONICAL_STORE, effect)
            self.finish_check()
            return method(self, *args, **kwargs)

        return guarded

    return decorate


class StoreWrites(StoreConnections):
    """A store connection that can also own a background write."""

    @contextmanager
    def _worker_transaction(self):
        """Own a worker write without ever committing a request's transaction."""
        if current_invocation(self) is not None:
            raise RuntimeError('worker bookkeeping requires an independent connection')
        conn = self._connection()
        if conn.in_transaction:
            raise RuntimeError('worker connection already has an active transaction')
        try:
            conn.execute('BEGIN IMMEDIATE')
            yield conn
            conn.commit()
        except BaseException as error:
            try:
                conn.rollback()
                if conn.in_transaction:
                    raise RuntimeError('rollback left an active transaction')
            except BaseException as cleanup_error:  # noqa: BLE001 - the original failure is raised with this one noted
                error.add_note(f'worker rollback failed: {cleanup_error}')
                with self._conn_lock:
                    self._conn = None
                    try:
                        conn.close()
                    except BaseException as close_error:  # noqa: BLE001 - the original failure is raised with this one noted
                        error.add_note(f'worker connection close failed: {close_error}')
            raise
