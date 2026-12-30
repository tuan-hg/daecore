"""The life of a forget request in the erasure ledger: scheduled, undone, started and completed."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from daecore import exception_text
from daecore.memory.records.schema import format_time
from daecore.memory.records.succession import SuccessionEndpoint
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.sqlite_identity import read_snapshot
from daecore.time_utils import utc_now

from . import _erasure_proofs as proofs
from ._erasure_connection import OpenLedger
from ._erasure_records import (
    ErasureAuthorityError,
    ErasureRequest,
    ErasureRequestCollisionError,
    ErasureTarget,
    request_from_row,
    request_row,
    validate_request,
    validate_request_id,
)

_TARGET_BATCH = 400
_UNDO_REFUSALS = {
    'executing': '{} can no longer be undone: execution has begun',
    'completed': '{} was already executed and permanent erasure cannot be undone',
}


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


def _scheduled_targets(request: ErasureRequest, targets: Iterable[ErasureTarget]) -> tuple[ErasureTarget, ...]:
    """The exact targets of a request that may be scheduled."""
    validate_request(request)
    if request.status != 'pending':
        raise ErasureAuthorityError('only a pending forget request can be scheduled')
    ordered = tuple(targets)
    if len(ordered) != request.record_count or not ordered:
        raise ValueError('forget request count does not match its exact targets')
    if len({target.record_id for target in ordered}) != len(ordered):
        raise ValueError('forget request contains duplicate record targets')
    return ordered


def _is_due(request: ErasureRequest, at: datetime) -> bool:
    if request.status == 'executing':
        return True
    return request.status == 'pending' and request.created_at <= at and request.execute_after <= at


def _require_startable(request: ErasureRequest, targets: tuple[ErasureTarget, ...], *, at: datetime, approved: bool) -> None:
    if request.status != 'pending':
        raise ErasureAuthorityError(f'forget request {request.request_id} is {request.status}, not pending')
    if not approved and at < request.execute_after:
        raise ErasureAuthorityError(
            f'forget request {request.request_id} has not reached its fixed deadline'
        )
    if len(targets) != request.record_count:
        raise ErasureAuthorityError(f'forget request {request.request_id} target set is incomplete')


class ForgetRequests(OpenLedger):
    """Read forget requests and move them through their states."""

    CLOSED_REQUEST_RETENTION = 256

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

    def due_requests(self, *, at: datetime) -> list[ErasureRequest]:
        return [request for request in self.requests() if _is_due(request, at)]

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
        for offset in range(0, len(ordered), _TARGET_BATCH):
            overlapping = self._owned_target(ordered[offset:offset + _TARGET_BATCH])
            if overlapping is not None:
                raise ErasureAuthorityError(
                    f'forget request {overlapping[1]} already owns the '
                    f'approved target {overlapping[0]}'
                )

    def _owned_target(self, batch: tuple[ErasureTarget, ...]):
        return self._conn.execute(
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

    def create_request(
        self,
        request: ErasureRequest,
        targets: Iterable[ErasureTarget],
    ) -> None:
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        if self._conn is None:
            raise ErasureAuthorityError('the erasure ledger is not open for writing')
        ordered = _scheduled_targets(request, targets)
        with self._transaction():
            if self._conn.execute(
                'SELECT 1 FROM erasure_requests WHERE request_id = ?',
                (request.request_id,),
            ).fetchone() is not None:
                raise ErasureRequestCollisionError(
                    f'forget request id collision: {request.request_id}'
                )
            self.require_available(ordered)
            self._store_request(request, ordered)

    def _store_request(self, request: ErasureRequest, ordered: tuple[ErasureTarget, ...]) -> None:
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

    def undo_request(self, request_id: str, *, at: datetime) -> ErasureRequest:
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        target = self.request(request_id)
        if target.status == 'undone':
            return target
        if target.status in _UNDO_REFUSALS:
            raise ErasureAuthorityError(_UNDO_REFUSALS[target.status].format(request_id))
        with self._transaction():
            self._change_request(
                "UPDATE erasure_requests SET status = 'undone', undone_at = ?, "
                "last_error = NULL WHERE request_id = ? AND status = 'pending'",
                (format_time(at), request_id),
                refusal=f'{request_id} changed while undo was being applied; retry',
            )
            self._close_request(request_id)
        return self.request(request_id)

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
        with self._transaction():
            request = self.request(request_id)
            targets = self.targets(request_id)
            if approval is not None:
                self._require_approved(approval, request, targets)
            if request.status == 'executing':
                if not targets:
                    raise ErasureAuthorityError(f'executing request {request_id} has no durable targets')
                self._conn.rollback()
                return request, targets
            _require_startable(request, targets, at=at, approved=approval is not None)
            started = self._start_request(request, at=at, approval=approval)
            self._seal_targets(started, targets, successions or {})
        return self.request(request_id), targets

    def _require_approved(self, approval, request: ErasureRequest, targets: tuple[ErasureTarget, ...]) -> None:
        if not isinstance(approval, _ExecutionApproval):
            raise ErasureAuthorityError('early execution requires confirmation of this forget request')
        current = ExecutionOffer(self._path.resolve(), proofs.local_family_id(self._master_key), request, targets)
        if approval.offer != current:
            raise ErasureAuthorityError('the forget request changed after approval')

    def _start_request(self, request: ErasureRequest, *, at: datetime, approval) -> proofs.ExecutionSeal:
        generation = self.generation() + 1
        early = approval.at if approval is not None and at < request.execute_after else None
        validate_request(replace(request, status='executing', generation=generation, started_at=at,
                                 early_approved_at=early))
        family = proofs.ensure_local_family(self._conn, master_key=self._master_key)
        self._change_request(
            "UPDATE erasure_requests SET status = 'executing', "
            "started_at = ?, generation = ?, early_approved_at = ?, last_error = NULL "
            "WHERE request_id = ? AND status = 'pending'",
            (format_time(at), generation, format_time(early) if early else None, request.request_id),
            refusal=f'forget request {request.request_id} changed before execution; retry',
        )
        return proofs.ExecutionSeal(request.request_id, family, generation, at)

    def _seal_targets(self, seal: proofs.ExecutionSeal, targets, successions: dict[str, SuccessionEndpoint]) -> None:
        counts = seal.write_markers(self._conn, self._master_key, targets)
        proofs.write_successions(self._conn, targets, successions, generation=seal.generation, master_key=self._master_key)
        seal.publish_counts(self._conn, counts)

    def complete_request(self, request_id: str, *, at: datetime) -> ErasureRequest:
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        with self._transaction():
            existing = self.request(request_id)
            if existing.status == 'completed':
                self._conn.rollback()
                return existing
            if existing.started_at is not None and at < existing.started_at:
                raise ErasureAuthorityError('forget request completion precedes execution')
            self._change_request(
                "UPDATE erasure_requests SET status = 'completed', "
                "completed_at = ?, last_error = NULL "
                "WHERE request_id = ? AND status = 'executing'",
                (format_time(at), request_id),
                refusal=f'forget request {request_id} is not executing',
            )
            self._close_request(request_id)
        return self.request(request_id)

    def _change_request(self, sql: str, values: tuple, *, refusal: str) -> None:
        """Move one request to its next state, unless it is no longer in the state it must leave."""
        if self._conn.execute(sql, values).rowcount != 1:
            raise ErasureAuthorityError(refusal)

    def _close_request(self, request_id: str) -> None:
        """Drop a closed request's targets, and the oldest closed requests beyond the number kept."""
        self._conn.execute(
            'DELETE FROM erasure_request_items WHERE request_id = ?',
            (request_id,),
        )
        self._conn.execute(
            'DELETE FROM erasure_requests WHERE request_id IN ('
            'SELECT request_id FROM erasure_requests '
            "WHERE status IN ('completed', 'undone') "
            'AND request_id <> ? '
            'ORDER BY COALESCE(completed_at, undone_at) DESC, request_id DESC '
            'LIMIT -1 OFFSET ?)',
            (request_id, self.CLOSED_REQUEST_RETENTION - 1),
        )

    def set_request_error(self, request_id: str, exc: BaseException) -> None:
        if self._conn is None:
            return
        detail = exception_text.reason(exc)[:1000]
        self._conn.execute(
            'UPDATE erasure_requests SET last_error = ? WHERE request_id = ?',
            (detail, request_id),
        )
        self._conn.commit()


__all__ = ['ExecutionOffer', 'ForgetRequests']
