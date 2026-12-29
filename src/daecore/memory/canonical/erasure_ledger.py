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

from collections.abc import Callable, Iterable
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import exception_text, file_probe
from daecore.evidence_identity import EvidenceKind
from daecore.memory.records.cancellation import Cancellation
from daecore.memory.records.exclusions import ExclusionProof, Exclusions
from daecore.memory.records.schema import format_time
from daecore.memory.records.succession import (
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.paths import home as default_home
from daecore.sqlite_identity import read_snapshot
from daecore.time_utils import utc_now

from . import _erasure_proofs as proofs
from . import _erasure_schema as schema
from ._erasure_proofs import (
    identity_fingerprint,
    marker_fingerprint,
    validate_request_markers,
)
from ._erasure_records import (
    ERASURE_REQUEST_ID_PATTERN,
    FORGET_DELAY,
    ErasureAdmissionResult,
    ErasureAuthorityError,
    ErasurePermission,
    ErasureRequest,
    ErasureRequestCollisionError,
    ErasureTarget,
    request_from_row,
    request_row,
    validate_request,
    validate_request_id,
)
from ._erasure_schema import ERASURE_LEDGER_SCHEMA_VERSION

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryRecord

ERASURE_LEDGER_FILENAME = 'erasure.enc'
ERASURE_GENERATION_FLOOR_META_KEY = 'erasure_generation_floor'
CLOSED_REQUEST_RETENTION = 256
_LOCK_WAIT_MS = 5000

def daecore_home_for(config) -> Path:
    memory_root = getattr(config, 'memory_root', None)
    if memory_root is not None:
        return Path(memory_root).parent
    return default_home()


def erasure_ledger_path(home: Path) -> Path:
    return Path(home) / ERASURE_LEDGER_FILENAME


def _resolve_master_key(config) -> bytes:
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


@contextmanager
def _refusing_unreadable(path: Path):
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


class _LedgerOpening:
    """One connection attempt, including admission before writable setup."""

    def __init__(
        self, path: Path, key: bytes, create: bool, read_only: bool,
        deadline: float | None,
    ) -> None:
        self.path, self.key = path, key
        self.create, self.read_only, self.deadline = create, read_only, deadline
        self.provision = False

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
        except Exception as exc:
            if isinstance(exc, ErasureAuthorityError):
                raise
            raise ErasureAuthorityError(
                f'the erasure ledger at {self.path} cannot be opened '
                f'({exception_text.reason(exc)}); refusing to treat erasure '
                'state as empty'
            ) from exc

    def open(self):
        conn = self.connect()
        try:
            with _refusing_unreadable(self.path):
                if self.provision:
                    schema.provision(conn)
                elif self.read_only:
                    with read_snapshot(conn):
                        schema.validate(conn)
        except BaseException:
            conn.close()
            raise
        return conn


@dataclass(frozen=True)
class ExecutionOffer:
    ledger: Path
    family: str
    request: ErasureRequest
    targets: tuple[ErasureTarget, ...]

    def confirm(self, ask: Callable[[ErasureRequest], bool]) -> _ExecutionApproval | None:
        if ask(self.request) is True:
            return _ExecutionApproval(self, utc_now())
        return None


@dataclass(frozen=True)
class _ExecutionApproval:
    offer: ExecutionOffer
    at: datetime


class ErasureAuthority:
    """One validated handle over ``erasure.enc``."""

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
    ) -> ErasureAuthority:
        if create and read_only:
            raise ValueError('a read-only erasure authority cannot be created')
        if deadline is not None and not read_only:
            raise ValueError('deadline requires a read-only erasure authority')
        path = erasure_ledger_path(home)
        if master_key is not None:
            key = master_key
        elif key_config is not None:
            key = _resolve_master_key(key_config)
        else:
            raise ErasureAuthorityError(
                'the erasure authority needs the master key or a key-resolving '
                'config'
            )
        exists = file_probe.path_exists(path)
        if not exists and not create:
            return cls(conn=None, master_key=key, path=path)
        if not exists:
            require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        conn = _LedgerOpening(path, key, create, read_only, deadline).open()
        return cls(conn=conn, master_key=key, path=path, writes=not read_only)

    def close(self) -> None:
        if self._conn is not None:
            try:
                if self._writes:
                    from daecore.storage.database import DB_ERRORS

                    # SQLite empties its log when the last connection closes, but a service keeps a reader open.
                    with suppress(*DB_ERRORS):
                        self._conn.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
                self._conn.close()
            finally:
                self._conn = None

    def __enter__(self) -> ErasureAuthority:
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

    def _meta_value(self, key: str) -> str:
        row = self._conn.execute(
            'SELECT value FROM erasure_meta WHERE key = ?', (key,),
        ).fetchone()
        if row is None:
            raise ErasureAuthorityError(
                f'the erasure ledger metadata key {key!r} is missing'
            )
        return str(row[0])

    def markers(self) -> dict[str, int]:
        if self._conn is None:
            return {}
        return {
            str(row[0]): int(row[1])
            for row in self._conn.execute(
                'SELECT fingerprint, generation FROM erasure_markers'
            )
        }

    def exclusions(self) -> Exclusions:
        """Read the same comparison contract used by transfer and restore."""
        return proofs.read(self._conn)

    def preview_exclusions(self, incoming: Exclusions) -> Exclusions:
        """Check the same full authority candidate that the writer will admit."""
        with read_snapshot(self._conn) if self._conn is not None else nullcontext():
            combined = self.exclusions().union(incoming)
            used = {proof.family_id for proof in combined.proofs.values() if proof.family_id is not None}
            if used != combined.families.keys():
                raise ErasureAuthorityError('a transferred comparison family has no exclusion proofs')
            if self._conn is not None:
                generations = self.markers()
                next_generation = self.generation() + 1
                validate_request_markers(
                    ((request_from_row(row), str(row['comparison_family_id']))
                     for row in self._conn.execute('SELECT * FROM erasure_requests')),
                    ((proof.family_id, proof.request_id, generations.get(key, next_generation), proof.kind)
                     for key, proof in combined.proofs.items()),
                )
            return combined

    def import_exclusions(self, incoming: Exclusions) -> int:
        """Seal an authenticated transfer's checked union before publishing memory.

        This is irreversible authority admission, not a rollbackable payload
        write. The caller must first validate the complete candidate transfer.
        """
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        if self._conn is None:
            raise ErasureAuthorityError('the erasure ledger is not open for writing')
        self._conn.execute('BEGIN IMMEDIATE')
        try:
            prior = self.exclusions()
            combined = self.preview_exclusions(incoming)
            used = {proof.family_id for proof in combined.proofs.values() if proof.family_id is not None}
            if used != combined.families.keys():
                raise ErasureAuthorityError('a transferred comparison family has no exclusion proofs')
            if combined.proofs == prior.proofs and combined.cancellations == prior.cancellations:
                generation = self.generation()
                self._conn.rollback()
                return generation
            generation = self.generation() + 1
            proofs.store_union(self._conn, prior, combined, generation=generation)
            schema.validate(self._conn)
            self._conn.commit()
            return generation
        except BaseException:
            self._conn.rollback()
            raise

    def succession_routes(self) -> dict[str, SuccessionEndpoint]:
        proofs = self.exclusions()
        if proofs.proofs != proofs.normalized().proofs:
            raise ErasureAuthorityError('surviving succession still references an excluded raw instance')
        return proofs.composed_routes()

    def successions_for(self, targets: Iterable[ErasureTarget]) -> dict[str, SuccessionEndpoint]:
        return self.exclusions().successions_for({target.record_id: target.incarnation_id for target in targets})

    def pending_cancellations(self):
        if self._conn is None:
            return ()
        return tuple(str(row[0]) for row in self._conn.execute(
            'SELECT correction_id FROM correction_cancellations WHERE completed_at IS NULL ORDER BY generation,correction_id',
        ))

    def begin_cancellation(self, decision: Cancellation) -> int:
        """Seal one proven inverse and its optional removal, without a forget request."""
        proofs = []
        if decision.winner_disposition.value == 'created':
            commitment = decision.winner.commitment
            proofs.append(ExclusionProof(commitment, None, 'incarnation', decision.correction_id,
                                         None, UNAVAILABLE_SUCCESSION, commitment,
                                         origin='correction_cancel'))
        # Dependencies are existing authenticated cancellation decisions. Keep
        # them in the union used by the shared preflight and admission owner.
        current = self.exclusions()
        incoming = Exclusions(current.families, [*current.proofs.values(), *proofs],
                              [*current.cancellations.values(), decision]).normalized()
        return self.import_exclusions(incoming)

    def complete_pending_cancellations(self) -> None:
        """Finish each cancellation a published store already reflects, no earlier than its decision."""
        from daecore.time_utils import parse_time, utc_now

        for identity in self.pending_cancellations():
            decision = self.exclusions().cancellations[identity]
            self.complete_cancellation(identity, at=max(utc_now(), parse_time(decision.canceled_at)))

    def complete_cancellation(self, correction_id, *, at):
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        self._conn.execute('BEGIN IMMEDIATE')
        try:
            if correction_id not in self.exclusions().cancellations:
                raise ErasureAuthorityError('cancellation completion requires its durable intent')
            self._conn.execute('UPDATE correction_cancellations SET completed_at=COALESCE(completed_at,?) '
                               'WHERE correction_id=?', (format_time(at), correction_id))
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    def permission_for(
        self, targets: Iterable[ErasureTarget], observed: dict[str, SuccessionEndpoint],
        *, referenced_instances: Iterable[tuple[str, str]] = (),
    ) -> ErasurePermission:
        """Seal recovered routing and its generation in one authority transaction."""
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        targets = tuple(targets)
        referenced_instances = tuple(referenced_instances)

        self._conn.execute('BEGIN IMMEDIATE')
        try:
            self.succession_routes()
            prior = self.exclusions()
            updated, merged = prior.extend_successions(
                {target.record_id: target.incarnation_id for target in targets}, observed,
            )
            generation = self.generation()
            changed = {identity: proof for identity, proof in updated.proofs.items()
                       if proof != prior.proofs[identity]}
            if changed:
                generation += 1
                for proof in changed.values():
                    proofs.store_route_proof(self._conn, proof, generation=generation)
                self._conn.execute("UPDATE erasure_meta SET value=? WHERE key='generation'", (str(generation),))
            excluded = tuple(updated.instance_successions(referenced_instances).items())
            admitted = ErasurePermission(generation, tuple(merged.items()), excluded)
            self._conn.commit()
            return admitted
        except BaseException:
            self._conn.rollback()
            raise

    def requests(self, *, include_closed: bool = False) -> list[ErasureRequest]:
        if self._conn is None:
            return []
        where = '' if include_closed else "WHERE status IN ('pending', 'executing')"
        return [
            request_from_row(row)
            for row in self._conn.execute(
                'SELECT * FROM erasure_requests '
                f'{where} ORDER BY created_at, request_id'
            )
        ]

    def request(self, request_id: str) -> ErasureRequest:
        validate_request_id(request_id)
        if self._conn is None:
            raise ErasureAuthorityError(f'no forget request matches {request_id}')
        row = self._conn.execute(
            'SELECT * FROM erasure_requests WHERE request_id = ?',
            (request_id,),
        ).fetchone()
        if row is None:
            raise ErasureAuthorityError(f'no forget request matches {request_id}')
        return request_from_row(row)

    def execution_offers(self) -> tuple[ExecutionOffer, ...]:
        if self._conn is None:
            return ()
        with read_snapshot(self._conn):
            requests = sorted(self.requests(), key=lambda r: (r.execute_after, r.request_id))
            if not requests:
                return ()
            targets = {r.request_id: [] for r in requests}
            for request_id, identity, incarnation in self._conn.execute(
                'SELECT request_id, record_id, incarnation_id FROM erasure_request_items ORDER BY request_id, ordinal'
            ):
                targets[request_id].append(ErasureTarget(identity, incarnation))
            path, family = self._path.resolve(), proofs.local_family_id(self._master_key)
            return tuple(ExecutionOffer(path, family, r, tuple(targets[r.request_id])) for r in requests)

    def targets(self, request_id: str) -> tuple[ErasureTarget, ...]:
        validate_request_id(request_id)
        if self._conn is None:
            return ()
        return tuple(
            ErasureTarget(str(row[0]), str(row[1]))
            for row in self._conn.execute(
                'SELECT record_id, incarnation_id FROM erasure_request_items '
                'WHERE request_id = ? ORDER BY ordinal',
                (request_id,),
            )
        )

    def require_available(self, targets: Iterable[ErasureTarget]) -> None:
        """Refuse a second request for any exact incarnation already pending or executing."""
        if self._conn is None:
            return
        ordered = tuple(targets)
        for offset in range(0, len(ordered), 400):
            batch = ordered[offset:offset + 400]
            overlapping = self._conn.execute(
                'SELECT item.record_id, existing.request_id '
                'FROM erasure_request_items AS item '
                'JOIN erasure_requests AS existing '
                'ON existing.request_id = item.request_id '
                "WHERE existing.status IN ('pending', 'executing') "
                'AND ('
                + ' OR '.join(
                    '(item.record_id = ? AND item.incarnation_id = ?)'
                    for _target in batch
                )
                + ') LIMIT 1',
                tuple(
                    value
                    for target in batch
                    for value in (target.record_id, target.incarnation_id)
                ),
            ).fetchone()
            if overlapping is not None:
                raise ErasureAuthorityError(
                    f'forget request {overlapping[1]} already owns the '
                    f'approved target {overlapping[0]}'
                )

    def create_request(
        self,
        request: ErasureRequest,
        targets: Iterable[ErasureTarget],
    ) -> None:
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        if self._conn is None:
            raise ErasureAuthorityError('the erasure ledger is not open for writing')
        validate_request(request)
        if request.status != 'pending':
            raise ErasureAuthorityError('only a pending forget request can be scheduled')
        ordered = tuple(targets)
        if len(ordered) != request.record_count or not ordered:
            raise ValueError('forget request count does not match its exact targets')
        if len({target.record_id for target in ordered}) != len(ordered):
            raise ValueError('forget request contains duplicate record targets')
        self._conn.execute('BEGIN IMMEDIATE')
        try:
            if self._conn.execute(
                'SELECT 1 FROM erasure_requests WHERE request_id = ?',
                (request.request_id,),
            ).fetchone() is not None:
                raise ErasureRequestCollisionError(
                    f'forget request id collision: {request.request_id}'
                )
            self.require_available(ordered)
            family = proofs.ensure_local_family(self._conn, master_key=self._master_key)
            self._conn.execute(
                'INSERT INTO erasure_requests('
                'request_id, scope_kind, scope_label, record_count, direct_match_count, shared_origin_count, '
                'quarantined_count, unattributable_held_count, status, '
                'created_at, execute_after, started_at, completed_at, undone_at, '
                'generation, last_error, early_approved_at, comparison_family_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (*request_row(request), family),
            )
            self._conn.executemany(
                'INSERT INTO erasure_request_items('
                'request_id, ordinal, record_id, incarnation_id) '
                'VALUES (?, ?, ?, ?)',
                [
                    (request.request_id, ordinal, target.record_id, target.incarnation_id)
                    for ordinal, target in enumerate(ordered)
                ],
            )
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    def undo_request(self, request_id: str, *, at: datetime) -> ErasureRequest:
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        target = self.request(request_id)
        if target.status == 'undone':
            return target
        if target.status == 'executing':
            raise ErasureAuthorityError(
                f'{request_id} can no longer be undone: execution has begun'
            )
        if target.status == 'completed':
            raise ErasureAuthorityError(
                f'{request_id} was already executed and permanent erasure '
                'cannot be undone'
            )
        self._conn.execute('BEGIN IMMEDIATE')
        try:
            cursor = self._conn.execute(
                "UPDATE erasure_requests SET status = 'undone', undone_at = ?, "
                "last_error = NULL WHERE request_id = ? AND status = 'pending'",
                (format_time(at), request_id),
            )
            if cursor.rowcount != 1:
                raise ErasureAuthorityError(
                    f'{request_id} changed while undo was being applied; retry'
                )
            self._conn.execute(
                'DELETE FROM erasure_request_items WHERE request_id = ?',
                (request_id,),
            )
            self._prune_closed_core(protected_request_id=request_id)
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        return self.request(request_id)

    def due_requests(self, *, at: datetime) -> list[ErasureRequest]:
        if self._conn is None:
            return []
        out: list[ErasureRequest] = []
        for request in self.requests():
            if request.status == 'executing' or (
                request.status == 'pending'
                and request.created_at <= at
                and request.execute_after <= at
            ):
                out.append(request)
        return out

    def begin_execution(
        self,
        request_id: str,
        *,
        at: datetime,
        successions: dict[str, SuccessionEndpoint] | None = None,
        approval: _ExecutionApproval | None = None,
    ) -> tuple[ErasureRequest, tuple[ErasureTarget, ...]]:
        """Atomically cross the irreversible boundary for one request."""

        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        if self._conn is None:
            raise ErasureAuthorityError(f'no forget request matches {request_id}')
        self._conn.execute('BEGIN IMMEDIATE')
        try:
            request = self.request(request_id)
            targets = self.targets(request_id)
            if approval is not None:
                if not isinstance(approval, _ExecutionApproval):
                    raise ErasureAuthorityError('early execution requires confirmation of this forget request')
                current = ExecutionOffer(self._path.resolve(), proofs.local_family_id(self._master_key), request, targets)
                if approval.offer != current:
                    raise ErasureAuthorityError('the forget request changed after approval')
            if request.status == 'executing':
                if not targets:
                    raise ErasureAuthorityError(f'executing request {request_id} has no durable targets')
                self._conn.rollback()
                return request, targets
            if request.status != 'pending':
                raise ErasureAuthorityError(f'forget request {request_id} is {request.status}, not pending')
            if approval is None and at < request.execute_after:
                raise ErasureAuthorityError(
                    f'forget request {request_id} has not reached its fixed deadline'
                )
            if len(targets) != request.record_count:
                raise ErasureAuthorityError(f'forget request {request_id} target set is incomplete')
            generation = int(self._meta_value('generation')) + 1
            early = approval.at if approval is not None and at < request.execute_after else None
            validate_request(replace(request, status='executing', generation=generation, started_at=at,
                                     early_approved_at=early))
            family = proofs.ensure_local_family(self._conn, master_key=self._master_key)
            cursor = self._conn.execute(
                "UPDATE erasure_requests SET status = 'executing', "
                "started_at = ?, generation = ?, early_approved_at = ?, last_error = NULL "
                "WHERE request_id = ? AND status = 'pending'",
                (format_time(at), generation, format_time(early) if early else None, request_id),
            )
            if cursor.rowcount != 1:
                raise ErasureAuthorityError(
                    f'forget request {request_id} changed before execution; retry'
                )
            seal = proofs.ExecutionSeal(request_id, family, generation, at)
            counts = seal.write_markers(self._conn, self._master_key, targets)
            proofs.write_successions(self._conn, targets, successions or {}, generation=generation, master_key=self._master_key)
            seal.publish_counts(self._conn, counts)
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        return self.request(request_id), targets

    def complete_request(self, request_id: str, *, at: datetime) -> ErasureRequest:
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        self._conn.execute('BEGIN IMMEDIATE')
        try:
            existing = self.request(request_id)
            if existing.status == 'completed':
                self._conn.rollback()
                return existing
            if existing.started_at is not None and at < existing.started_at:
                raise ErasureAuthorityError('forget request completion precedes execution')
            cursor = self._conn.execute(
                "UPDATE erasure_requests SET status = 'completed', "
                "completed_at = ?, last_error = NULL "
                "WHERE request_id = ? AND status = 'executing'",
                (format_time(at), request_id),
            )
            if cursor.rowcount != 1:
                raise ErasureAuthorityError(
                    f'forget request {request_id} is not executing'
                )
            self._conn.execute(
                'DELETE FROM erasure_request_items WHERE request_id = ?',
                (request_id,),
            )
            self._prune_closed_core(protected_request_id=request_id)
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        return self.request(request_id)

    def set_request_error(self, request_id: str, exc: BaseException) -> None:
        if self._conn is None:
            return
        detail = exception_text.reason(exc)[:1000]
        self._conn.execute(
            'UPDATE erasure_requests SET last_error = ? WHERE request_id = ?',
            (detail, request_id),
        )
        self._conn.commit()

    def _prune_closed_core(self, *, protected_request_id: str) -> None:
        self._conn.execute(
            'DELETE FROM erasure_requests WHERE request_id IN ('
            'SELECT request_id FROM erasure_requests '
            "WHERE status IN ('completed', 'undone') "
            'AND request_id <> ? '
            'ORDER BY COALESCE(completed_at, undone_at) DESC, request_id DESC '
            'LIMIT -1 OFFSET ?)',
            (protected_request_id, CLOSED_REQUEST_RETENTION - 1),
        )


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
            self._conn = _LedgerOpening(path, _resolve_master_key(key_config), False, True, None).connect()
            self._file = file
            # An opener short of time leaves its brief lock wait on the handle, which outlives that opener.
            self._conn.execute(f'PRAGMA busy_timeout={_LOCK_WAIT_MS}')
        # Only the opening needed the installation's key, so no pooled handle keeps it.
        return ErasureAuthority(conn=self._conn, master_key=None, path=path)

    def check(self, path: Path) -> None:
        """Check this snapshot in full unless the last full check saw the same one."""
        with _refusing_unreadable(path):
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
    'CLOSED_REQUEST_RETENTION',
    'ERASURE_LEDGER_FILENAME',
    'ERASURE_LEDGER_SCHEMA_VERSION',
    'ERASURE_GENERATION_FLOOR_META_KEY',
    'ERASURE_REQUEST_ID_PATTERN',
    'FORGET_DELAY',
    'ErasureAdmissionResult',
    'ErasureAdmissionSnapshot',
    'ErasureAuthority',
    'ErasureAuthorityError',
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
