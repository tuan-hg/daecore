"""Erasure request contracts, row encoding and state validation."""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from daecore.digests import is_sha256
from daecore.evidence_identity import EvidenceKind, require_canonical_kind
from daecore.memory.records.schema import format_time
from daecore.memory.records.succession import (
    SuccessionEndpoint,
)
from daecore.time_utils import parse_time

ERASURE_REQUEST_ID_PATTERN = re.compile(r'fg_[0-9a-f]{32}')
FORGET_DELAY = timedelta(hours=24)


# Two marker kinds share one table but remain structurally distinguishable. An
# incarnation marker refuses the exact stored record a restore or import could
# bring back. An identity marker records that this installation permanently
# forgot a content-derived identity at some incarnation; it is consulted only
# where memory would be re-derived automatically, so a deliberate ``remember``
# still mints an admissible new incarnation. Keeping the kind in the checked
# row contract lets validation prove that an identity marker never stands in
# for the exact-incarnation marker every approved target must seal.
MARKER_INCARNATION = 'incarnation'
MARKER_IDENTITY = 'identity'
_REQUEST_STATUSES = frozenset({'pending', 'undone', 'executing', 'completed'})


class ErasureAuthorityError(RuntimeError):
    """Erasure state cannot be proved; callers must fail closed."""


class ErasureRequestCollisionError(ErasureAuthorityError):
    """A freshly minted request id already exists."""


@dataclass(frozen=True)
class ErasurePermission:
    """Durable authority admitted while the canonical writer still holds its view."""

    generation: int
    successions: tuple[tuple[str, SuccessionEndpoint], ...]
    excluded_successions: tuple[tuple[tuple[str, str], SuccessionEndpoint], ...] = ()

    def routes_for(self, targets: Iterable[tuple[str, str]]) -> dict[tuple[str, str], SuccessionEndpoint]:
        """Bind body cleanup and reference-only exclusions without conflating them."""
        routes = dict(self.excluded_successions)
        observed = dict(self.successions)
        routes.update({instance: observed[instance[0]] for instance in targets})
        return routes


@dataclass(frozen=True)
class ErasureTarget:
    record_id: str
    incarnation_id: str

    def __post_init__(self) -> None:
        require_canonical_kind(
            self.record_id,
            EvidenceKind.MEMORY,
            operation='permanent erasure target',
        )
        if not is_sha256(self.incarnation_id):
            raise ValueError(
                'erasure target incarnation must be 64 lowercase hex characters'
            )


@dataclass(frozen=True)
class ErasureRequest:
    request_id: str
    scope_kind: str
    scope_label: str | None
    record_count: int
    direct_match_count: int
    shared_origin_count: int | None
    quarantined_count: int
    unattributable_held_count: int
    status: str
    created_at: datetime
    execute_after: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    undone_at: datetime | None = None
    generation: int | None = None
    last_error: str | None = None
    early_approved_at: datetime | None = None

    @property
    def scope(self) -> dict[str, str]:
        if self.scope_kind == 'all':
            return {'kind': 'all'}
        if self.scope_kind == 'record':
            return {'kind': 'record', 'reference': str(self.scope_label)}
        if self.scope_kind == 'filter':
            return {'kind': 'filter', 'state': str(self.scope_label)}
        return {
            'kind': 'workspace',
            'workspace_label': str(self.scope_label),
        }

    @property
    def historical_count(self) -> int:
        return self.record_count - self.direct_match_count


@dataclass(frozen=True)
class ErasureAdmissionResult:
    admitted: tuple[Any, ...]
    refused: tuple[str, ...]


def strict_time(value: Any, *, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ErasureAuthorityError(
            f'the erasure ledger has an unreadable {field} timestamp'
        )
    try:
        parsed = parse_time(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ErasureAuthorityError(
            f'the erasure ledger has an unreadable {field} timestamp'
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ErasureAuthorityError(
            f'the erasure ledger has a timezone-naive {field} timestamp'
        )
    return parsed


def validate_request_id(request_id: str) -> None:
    if ERASURE_REQUEST_ID_PATTERN.fullmatch(str(request_id)) is None:
        raise ErasureAuthorityError(f'invalid forget request id: {request_id!r}')


def _validate_scope(request: ErasureRequest) -> None:
    if request.scope_kind not in {'record', 'workspace', 'filter', 'all'}:
        raise ErasureAuthorityError('forget request has an unknown scope')
    if request.scope_kind == 'all':
        if request.scope_label is not None:
            raise ErasureAuthorityError('all-memory scope cannot carry a label')
    elif not isinstance(request.scope_label, str) or not request.scope_label:
        raise ErasureAuthorityError('forget request scope label is missing')
    if request.scope_kind == 'filter' and request.scope_label not in {'current', 'retired', 'all'}:
        raise ErasureAuthorityError('filtered forget request has an unknown revision state')


def _validate_counts(request: ErasureRequest) -> None:
    if request.record_count <= 0:
        raise ErasureAuthorityError('forget request must contain at least one record')
    if not 0 < request.direct_match_count <= request.record_count:
        raise ErasureAuthorityError('forget direct count does not fit its targets')
    if request.shared_origin_count is not None and not 0 <= request.shared_origin_count <= request.record_count:
        raise ErasureAuthorityError('forget shared count does not fit its targets')


def _validate_state(request: ErasureRequest) -> None:
    if request.status == 'pending' and any((
        request.started_at,
        request.completed_at,
        request.undone_at,
        request.generation,
    )):
        raise ErasureAuthorityError('pending forget request has terminal state')
    if request.status == 'undone' and (
        request.undone_at is None
        or request.started_at is not None
        or request.generation is not None
    ):
        raise ErasureAuthorityError('undone forget request state is inconsistent')
    if request.status in {'executing', 'completed'} and (
        request.started_at is None or request.generation is None
    ):
        raise ErasureAuthorityError('executing forget request lacks its generation')


def _validate_execution_times(request: ErasureRequest) -> None:
    approval = request.early_approved_at
    if approval is not None:
        if (request.status not in {'executing', 'completed'} or request.started_at is None
                or not request.created_at <= approval <= request.started_at < request.execute_after):
            raise ErasureAuthorityError('forget request has an invalid early approval time')
    elif request.started_at is not None and request.started_at < request.execute_after:
        raise ErasureAuthorityError(
            'forget request execution began before its fixed deadline'
        )
    if request.status == 'completed' and request.completed_at is None:
        raise ErasureAuthorityError('completed forget request lacks completion time')
    if (
        request.completed_at is not None
        and request.started_at is not None
        and request.completed_at < request.started_at
    ):
        raise ErasureAuthorityError(
            'forget request completion precedes execution'
        )


def validate_request(request: ErasureRequest) -> None:
    validate_request_id(request.request_id)
    _validate_scope(request)
    if request.status not in _REQUEST_STATUSES:
        raise ErasureAuthorityError('forget request has an unknown status')
    _validate_counts(request)
    if request.execute_after - request.created_at != FORGET_DELAY:
        raise ErasureAuthorityError(
            'forget request does not carry the fixed 24-hour delay'
        )
    _validate_state(request)
    _validate_execution_times(request)


def request_from_row(row: Any) -> ErasureRequest:
    request = ErasureRequest(
        request_id=str(row['request_id']),
        scope_kind=str(row['scope_kind']),
        scope_label=(None if row['scope_label'] is None else str(row['scope_label'])),
        record_count=int(row['record_count']),
        direct_match_count=int(row['direct_match_count']),
        shared_origin_count=(None if row['shared_origin_count'] is None else int(row['shared_origin_count'])),
        quarantined_count=int(row['quarantined_count']),
        unattributable_held_count=int(row['unattributable_held_count']),
        status=str(row['status']),
        created_at=strict_time(row['created_at'], field='created_at'),
        execute_after=strict_time(row['execute_after'], field='execute_after'),
        started_at=(
            None if row['started_at'] is None
            else strict_time(row['started_at'], field='started_at')
        ),
        completed_at=(
            None if row['completed_at'] is None
            else strict_time(row['completed_at'], field='completed_at')
        ),
        undone_at=(
            None if row['undone_at'] is None
            else strict_time(row['undone_at'], field='undone_at')
        ),
        generation=(None if row['generation'] is None else int(row['generation'])),
        last_error=(None if row['last_error'] is None else str(row['last_error'])),
        early_approved_at=(None if row['early_approved_at'] is None
                           else strict_time(row['early_approved_at'], field='early_approved_at')),
    )
    validate_request(request)
    return request


def request_row(request: ErasureRequest) -> tuple[Any, ...]:
    return (
        request.request_id,
        request.scope_kind,
        request.scope_label,
        request.record_count,
        request.direct_match_count,
        request.shared_origin_count,
        request.quarantined_count,
        request.unattributable_held_count,
        request.status,
        format_time(request.created_at),
        format_time(request.execute_after),
        format_time(request.started_at) if request.started_at else None,
        format_time(request.completed_at) if request.completed_at else None,
        format_time(request.undone_at) if request.undone_at else None,
        request.generation,
        request.last_error,
        format_time(request.early_approved_at) if request.early_approved_at else None,
    )
