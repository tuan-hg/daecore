"""The open erasure ledger: how it is found, opened and closed, and the counters every decision reads."""
from __future__ import annotations

from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from daecore import exception_text, file_probe
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.paths import home as default_home
from daecore.sqlite_identity import read_snapshot

from . import _erasure_schema as schema
from ._erasure_records import ErasureAuthorityError

ERASURE_LEDGER_FILENAME = 'erasure.enc'


def daecore_home_for(config) -> Path:
    memory_root = getattr(config, 'memory_root', None)
    if memory_root is not None:
        return Path(memory_root).parent
    return default_home()


def erasure_ledger_path(home: Path) -> Path:
    return Path(home) / ERASURE_LEDGER_FILENAME


def resolve_master_key(config) -> bytes:
    from daecore.security.key_material import resolve_master

    try:
        return resolve_master(
            config=config,
            home=daecore_home_for(config),
        ).key
    except Exception as exc:
        raise ErasureAuthorityError(
            'the erasure authority cannot resolve the installation key '
            f'({exception_text.reason(exc)}); refusing to treat erasure state '
            'as empty'
        ) from exc


def _ledger_key(master_key: bytes | None, key_config: Any | None) -> bytes:
    if master_key is not None:
        return master_key
    if key_config is not None:
        return resolve_master_key(key_config)
    raise ErasureAuthorityError(
        'the erasure authority needs the master key or a key-resolving '
        'config'
    )


@contextmanager
def refusing_unreadable(path: Path):
    try:
        yield
    except ErasureAuthorityError:
        raise
    except Exception as exc:
        raise ErasureAuthorityError(
            f'the erasure ledger at {path} is unreadable '
            f'({exception_text.reason(exc)}); refusing to treat erasure '
            'state as empty'
        ) from exc


@dataclass(repr=False)  # It holds the installation's key.
class LedgerOpening:
    """One connection attempt, including admission before writable setup."""

    path: Path
    key: bytes
    create: bool = False
    read_only: bool = False
    deadline: float | None = None
    provision: bool = field(default=False, init=False)

    def _admit_existing(self, connection):
        self.provision = self.create and not connection.execute(
            'SELECT 1 FROM sqlite_master LIMIT 1',
        ).fetchone()
        if not self.provision:
            schema.validate(connection)

    def _connect(self, open_db, derive_key):
        if not self.read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        return open_db(
            self.path, derive_key(self.key),
            mode='recovery-ro' if self.read_only else 'active', durability='full',
            before_write=None if self.read_only else self._admit_existing,
            deadline=self.deadline,
        )

    def connect(self):
        from daecore.security.key_material import derive_erasure_ledger_key
        from daecore.storage.database import open_encrypted_db

        try:
            return self._connect(open_encrypted_db, derive_erasure_ledger_key)
        except ErasureAuthorityError:
            raise
        except Exception as exc:
            raise ErasureAuthorityError(
                f'the erasure ledger at {self.path} cannot be opened '
                f'({exception_text.reason(exc)}); refusing to treat erasure '
                'state as empty'
            ) from exc

    def open(self):
        conn = self.connect()
        try:
            with refusing_unreadable(self.path):
                if self.provision:
                    schema.provision(conn)
                elif self.read_only:
                    with read_snapshot(conn):
                        schema.validate(conn)
        except BaseException:
            conn.close()
            raise
        return conn


class OpenLedger:
    """An open ledger, or its proven absence, with its generation and marker totals."""

    def __init__(self, *, conn: Any | None, master_key: bytes | None, path: Path, writes: bool = False) -> None:
        self._conn = conn
        self._writes = writes
        self._master_key = master_key
        self._path = path

    @classmethod
    def open(
        cls,
        home: Path,
        *,
        master_key: bytes | None = None,
        key_config: Any | None = None,
        create: bool = False,
        read_only: bool = False,
        deadline: float | None = None,
    ) -> Self:
        if create and read_only:
            raise ValueError('a read-only erasure authority cannot be created')
        if deadline is not None and not read_only:
            raise ValueError('deadline requires a read-only erasure authority')
        path = erasure_ledger_path(home)
        key = _ledger_key(master_key, key_config)
        if not file_probe.path_exists(path):
            if not create:
                return cls(conn=None, master_key=key, path=path)
            require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        conn = LedgerOpening(path, key, create=create, read_only=read_only, deadline=deadline).open()
        return cls(conn=conn, master_key=key, path=path, writes=not read_only)

    def close(self) -> None:
        if self._conn is None:
            return
        try:
            if self._writes:
                from daecore.storage.database import DB_ERRORS

                # SQLite empties its log when the last connection closes, but a service keeps a reader open.
                with suppress(*DB_ERRORS):
                    self._conn.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
            self._conn.close()
        finally:
            self._conn = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()

    @property
    def ledger_exists(self) -> bool:
        return self._conn is not None

    def generation(self) -> int:
        if self._conn is None:
            return 0
        return int(self._meta_value('generation'))

    def generation_from(self, floor: int) -> int:
        """The current generation, refused when the canonical store proves a later one."""
        if not self.ledger_exists and floor > 0:
            raise ErasureAuthorityError(
                f'the canonical store proves erasure generation {floor} '
                f'but the ledger at {self._path} is missing'
            )
        generation = self.generation()
        if generation < floor:
            raise ErasureAuthorityError(
                f'the erasure ledger is at generation {generation}, but the '
                f'canonical store proves generation {floor}; the ledger has '
                'been rolled back or replaced'
            )
        return generation

    def marker_count(self) -> int:
        """Total opaque marker rows, not the number of forgotten records.

        One completed target owns an exact-incarnation row and may also own an
        identity-only conversion fence. Backup and uninstall use this value as
        a byte-state/preimage proof, so counting both kinds is intentional.
        """
        if self._conn is None:
            return 0
        return int(self._meta_value('marker_count'))

    def markers(self) -> dict[str, int]:
        if self._conn is None:
            return {}
        return {
            str(row[0]): int(row[1])
            for row in self._conn.execute(
                'SELECT fingerprint, generation FROM erasure_markers'
            )
        }

    def _meta_value(self, key: str) -> str:
        row = self._conn.execute(
            'SELECT value FROM erasure_meta WHERE key = ?', (key,),
        ).fetchone()
        if row is None:
            raise ErasureAuthorityError(
                f'the erasure ledger metadata key {key!r} is missing'
            )
        return str(row[0])

    @contextmanager
    def _transaction(self):
        """One write, committed at the end and rolled back on any failure.

        A caller that finds nothing to change rolls back itself; the commit is then empty.
        """
        self._conn.execute('BEGIN IMMEDIATE')
        try:
            yield
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise


__all__ = [
    'ERASURE_LEDGER_FILENAME',
    'LedgerOpening',
    'OpenLedger',
    'daecore_home_for',
    'erasure_ledger_path',
    'refusing_unreadable',
    'resolve_master_key',
]
