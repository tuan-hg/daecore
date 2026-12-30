"""Encrypted authority for delayed requests and permanent memory erasure.

One SQLCipher database owns the whole protocol: pending request targets,
deadlines, execution state, bounded completed receipts, and permanent
markers. No editable plaintext plan or journal participates in a decision.

Owned memory uses a content-derived public reference and a random durable
``incarnation_id``. An incarnation marker fingerprints both. Restoring the
historical row therefore remains refused, while deliberately remembering the
same content again mints a new incarnation and is admitted without comparing
clocks. A second, identity-only marker records that the reference itself was
forgotten, so memory that would be re-derived automatically from a surviving
native mirror -- by a continuity transfer -- is withheld rather than re-owned.

Every execution also advances one installation-wide generation. The canonical
store records the greatest generation it has applied; an older ledger cannot
masquerade as current merely because it happens to contain the same number of
distinct fingerprints.

Explicit transfers retain comparison families for historical keyed markers.
New exact-instance markers also retain portable commitments. Opaque dependency
bindings preserve route uncertainty across later transfers without keeping an
erased intermediate's raw identity or incarnation.
"""
from __future__ import annotations

from collections.abc import Iterable
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import file_probe
from daecore.evidence_identity import EvidenceKind
from daecore.memory.records.exclusions import Exclusions
from daecore.memory.records.succession import SuccessionEndpoint
from daecore.sqlite_identity import read_snapshot

from . import _erasure_proofs as proofs
from . import _erasure_schema as schema
from ._erasure_connection import (
    ERASURE_LEDGER_FILENAME,
    LedgerOpening,
    daecore_home_for,
    erasure_ledger_path,
    refusing_unreadable,
    resolve_master_key,
)
from ._erasure_exclusions import ExclusionDecisions
from ._erasure_proofs import identity_fingerprint, marker_fingerprint
from ._erasure_records import (
    ERASURE_REQUEST_ID_PATTERN,
    FORGET_DELAY,
    ErasureAdmissionResult,
    ErasureAuthorityError,
    ErasurePermission,
    ErasureRequest,
    ErasureRequestCollisionError,
    ErasureTarget,
)
from ._erasure_requests import ForgetRequests
from ._erasure_schema import ERASURE_LEDGER_SCHEMA_VERSION

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryRecord

ERASURE_GENERATION_FLOOR_META_KEY = 'erasure_generation_floor'
_LOCK_WAIT_MS = 5000


class ErasureAuthority(ForgetRequests, ExclusionDecisions):
    """One validated handle over ``erasure.enc``."""


class _LedgerHandle:
    """One pooled connection to a ledger, and the state of it that last passed the full check."""

    def __init__(self) -> None:
        self._conn: Any | None = None
        self._file: tuple | None = None
        self._checked: int | None = None

    def open(self, path: Path, key_config: Any) -> ErasureAuthority | None:
        """The ledger at ``path``, opened again if its file changed outside SQLite; None if there is no telling."""
        info = file_probe.path_stat(path)
        file = ((path, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
                if info is not None and info.st_dev and info.st_ino else None)
        if self._file != file:
            self.close()
        if file is None:
            return None
        if self._conn is None:
            self._conn = LedgerOpening(path, resolve_master_key(key_config), read_only=True).connect()
            self._file = file
            # An opener short of time leaves its brief lock wait on the handle, which outlives that opener.
            self._conn.execute(f'PRAGMA busy_timeout={_LOCK_WAIT_MS}')
        # Only the opening needed the installation's key, so no pooled handle keeps it.
        return ErasureAuthority(conn=self._conn, master_key=None, path=path)

    def check(self, path: Path) -> None:
        """Check this snapshot in full unless the last full check saw the same one."""
        with refusing_unreadable(path):
            version = self._conn.execute('PRAGMA data_version').fetchone()[0]
            if version != self._checked:
                schema.validate(self._conn)
                proofs.read(self._conn).composed_routes()
                self._checked = version

    def close(self) -> None:
        conn, self._conn, self._file, self._checked = self._conn, None, None, None
        if conn is not None:
            conn.close()


class LedgerReader:
    """One store owner's open readers, so a call checks the ledger in full only after it changed.

    Each use reads the generation and the requests in a new transaction; no answer about forgotten memory is kept.
    SQLite moves ``data_version`` with every commit by another connection. File times cannot stand in for it: rapid
    commits can leave a log's size and time as they were.
    """

    def __init__(self) -> None:
        from daecore.storage.database import ReadPool

        self._handles = ReadPool(_LedgerHandle)

    @contextmanager
    def read(self, home: Path, *, key_config: Any):
        """Lend the checked ledger at one snapshot, or an authority without a ledger when there is none."""
        from daecore.storage.database import ReadPoolRetired, sql_read_budget

        path = erasure_ledger_path(home)
        with ExitStack() as resources:
            handle = authority = None
            # An owner that has closed holds no file open again, however late a prepared reply asks.
            with suppress(ReadPoolRetired):
                handle = resources.enter_context(self._handles.acquire())
            if handle is not None:
                authority = handle.open(path, key_config)
            if authority is None:
                handle = None
                authority = resources.enter_context(ErasureAuthority.open(home, key_config=key_config, read_only=True))
            if authority.ledger_exists:
                resources.enter_context(sql_read_budget((authority._conn,)))
                resources.enter_context(read_snapshot(authority._conn))
                if handle is not None:
                    handle.check(path)
            yield authority

    def close(self) -> None:
        self._handles.close()


def validate_existing_erasure_authority(
    config,
    *,
    master_key: bytes | None = None,
) -> None:
    """Fail before activation when this runtime cannot read durable erasure state.

    An absent ledger is the valid never-erased state and must not resolve key
    material or create a file.  A present ledger is opened read-only through
    the same full validator every erasure consumer trusts.  This is a
    compatibility refusal, not a predecessor reader or conversion path.
    """
    authority_home = daecore_home_for(config)
    path = erasure_ledger_path(authority_home)
    try:
        path.stat()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise ErasureAuthorityError(
            f'the erasure ledger cannot be inspected: {path}: {exc}'
        ) from exc
    key_args = (
        {'master_key': master_key}
        if master_key is not None
        else {'key_config': config}
    )
    with ErasureAuthority.open(authority_home, read_only=True, **key_args):
        return


class ErasureAdmissionSnapshot:
    def __init__(
        self,
        *,
        exclusions: Exclusions,
        generation: int,
    ) -> None:
        self.exclusions = exclusions
        self.generation = generation

    def successions_for(self, targets: dict[str, str]) -> dict[str, SuccessionEndpoint]:
        return self.exclusions.successions_for(targets)

    @property
    def marker_count(self) -> int:
        """Total marker rows available to the admission predicates below."""
        return len(self.exclusions.proofs)

    def is_refused(self, record_id: str, incarnation_id: str | None) -> bool:
        if not self.exclusions.proofs or not str(record_id).startswith(
            EvidenceKind.MEMORY.prefix
        ):
            return False
        if incarnation_id is None:
            return True
        try:
            return bool(self.exclusions.matching(record_id, incarnation_id))
        except (TypeError, ValueError):
            return True

    def is_identity_refused(self, record_id: str) -> bool:
        """Whether this installation permanently forgot ``record_id`` at any incarnation.

        Consulted only where memory would be re-derived automatically -- a
        continuity transfer turning a native mirror of forgotten text back into
        owned memory. A deliberate ``remember`` of the same content still mints
        an admissible new incarnation and is never refused here.
        """
        if not self.exclusions.proofs or not str(record_id).startswith(
            EvidenceKind.MEMORY.prefix
        ):
            return False
        try:
            return bool(self.exclusions.matching(record_id))
        except (TypeError, ValueError):
            return True

    def filter_records(self, records: Iterable[MemoryRecord]) -> ErasureAdmissionResult:
        admitted: list[Any] = []
        refused: list[str] = []
        for record in records:
            if self.is_refused(record.id, getattr(record, 'incarnation_id', None)):
                refused.append(record.id)
            else:
                admitted.append(record)
        return ErasureAdmissionResult(tuple(admitted), tuple(refused))


def erasure_admission(
    home: Path,
    *,
    generation_floor: int,
    master_key: bytes | None = None,
    key_config: Any | None = None,
) -> ErasureAdmissionSnapshot:
    floor = max(0, int(generation_floor))
    path = erasure_ledger_path(home)
    if floor == 0 and not file_probe.path_exists(path):
        return ErasureAdmissionSnapshot(
            exclusions=Exclusions({}, ()), generation=0,
        )
    with ErasureAuthority.open(
        home, master_key=master_key, key_config=key_config, read_only=True,
    ) as authority:
        with read_snapshot(authority._conn) if authority.ledger_exists else nullcontext():
            generation = authority.generation_from(floor)
            authority.succession_routes()
            return ErasureAdmissionSnapshot(
                exclusions=authority.exclusions(),
                generation=generation,
            )


__all__ = [
    'ERASURE_LEDGER_FILENAME',
    'ERASURE_LEDGER_SCHEMA_VERSION',
    'ERASURE_GENERATION_FLOOR_META_KEY',
    'ERASURE_REQUEST_ID_PATTERN',
    'FORGET_DELAY',
    'ErasureAdmissionResult',
    'ErasureAdmissionSnapshot',
    'ErasureAuthority',
    'ErasureAuthorityError',
    'ErasurePermission',
    'ErasureRequest',
    'ErasureRequestCollisionError',
    'ErasureTarget',
    'LedgerReader',
    'daecore_home_for',
    'erasure_admission',
    'erasure_ledger_path',
    'identity_fingerprint',
    'marker_fingerprint',
    'validate_existing_erasure_authority',
]
