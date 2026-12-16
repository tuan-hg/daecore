"""Share canonical integrity admission across one owner's connections."""
import time
from pathlib import Path
from threading import Lock

from daecore.memory.canonical import store_schema
from daecore.request_deadline import current_read_budget
from daecore.sqlite_identity import read_snapshot
from daecore.storage.database import is_database_interruption


def file_identity(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino


class CanonicalAdmission:
    """A bounded proof for one physical file and schema, never a global cache.

    Each connection still opens with its key and access policy. Ordinary
    writes are constrained by the admitted schema; full row integrity is
    rechecked for a new file/schema or owner, and by Doctor's complete checks.
    An owner's own workers share its proof.

    ``stopped`` names a file the last planned stop left proven and unchanged.
    Connections that only read are let in on that proof, while this process
    still owes its own. ``verify`` gives it, so whoever writes waits for that.
    """

    def __init__(self, stopped: tuple[int, int] | None = None):
        self._lock = Lock()
        self._verified = None
        self._stopped, self._owed = stopped, stopped is not None
        self._read = None
        self._abandoned = False

    @property
    def owed(self) -> bool:
        """Whether this process has yet to check rows that an earlier stop vouched for."""
        return self._owed

    @property
    def vouched(self) -> bool:
        """Whether readers are let in on the last stop's proof."""
        return self._stopped is not None

    @property
    def proven(self) -> bool:
        return self._verified is not None

    @property
    def abandoned(self) -> bool:
        return self._abandoned

    def abandon(self) -> None:
        """Stop the check an owner still owes, since it is closing."""
        self._abandoned = True

    def admit_reader(self, connection, identity: tuple[int, int], *, deadline: float | None = None) -> None:
        """Admit a connection that will not write until the rows are proven."""
        if self._stopped is None or self._stopped != identity:
            self.verify(connection, identity, deadline=deadline)
            return
        with read_snapshot(connection):
            schema = connection.execute('PRAGMA schema_version').fetchone()[0]
            if self._read != (identity, schema):
                store_schema.validate_encrypted_structure(connection)
                self._read = (identity, schema)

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
                # A finished proof counts, even for a caller that ran out of time.
                self._verified, self._stopped, self._owed = token, None, False
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError('canonical admission deadline expired')
        except Exception as exc:
            if not (is_database_interruption(exc) or isinstance(exc, TimeoutError)):
                self._stopped = None  # The rows failed: no reader is let in on the earlier proof again.
            raise
        finally:
            self._lock.release()
