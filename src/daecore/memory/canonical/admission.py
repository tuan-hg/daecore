"""Share canonical integrity admission across one owner's connections."""
import time
from pathlib import Path
from threading import Lock

from daecore.memory.canonical import store_schema
from daecore.request_deadline import current_read_budget
from daecore.sqlite_identity import read_snapshot


def file_identity(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino


class CanonicalAdmission:
    """A bounded proof for one physical file and schema, never a global cache.

    Each connection still opens with its key and access policy. Ordinary
    writes are constrained by the admitted schema; full row integrity is
    rechecked for a new file/schema or owner, and by Doctor's complete checks.
    An owner's own workers share its proof.
    """

    def __init__(self):
        self._lock = Lock()
        self._verified = None

    def verify(self, connection, identity: tuple[int, int], *, deadline: float | None = None) -> None:
        """Honor an observer's SQL budget while waiting for shared admission too."""
        budget = current_read_budget()
        if budget is not None:
            budget.check()
            stop = time.monotonic() + budget.remaining()
            deadline = stop if deadline is None else min(deadline, stop)
        remaining = -1 if deadline is None else max(0.0, deadline - time.monotonic())
        if not self._lock.acquire(timeout=remaining):
            if budget is not None:
                budget.check()
            raise TimeoutError('canonical admission deadline expired')
        try:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError('canonical admission deadline expired')
            with read_snapshot(connection):
                schema = connection.execute('PRAGMA schema_version').fetchone()[0]
                new_schema = self._verified is None or self._verified[:2] != (identity, schema) or not all(identity)
                if new_schema:
                    store_schema.validate_encrypted_schema(connection)
                versions = tuple(tuple(row) for row in connection.execute(
                    "SELECT key, value FROM daecore_meta WHERE key IN "
                    "('encrypted_schema_version', 'memory_schema_version') ORDER BY key",
                ))
                token = (identity, schema, versions)
                if not new_schema and token != self._verified:
                    store_schema.validate_encrypted_schema(connection)
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError('canonical admission deadline expired')
                self._verified = token
        finally:
            self._lock.release()
