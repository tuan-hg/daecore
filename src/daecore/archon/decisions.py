"""Archon decision loop + audit log writer.

Archon's repair, breach-response, feedback-intake, tuning, and forget
flows all produce :class:`ArchonDecision` records — one per discrete
action. Each decision is recorded immutably to either:

 - ``meta.enc.archon_global`` for cross-project events (chain genesis,
 breach acknowledge, schema-drift remediation, daemon-revival,
 forget orchestration across projects);
 - ``store.enc.archon_per_project`` for project-scoped events
 (project-scoped layer crash repair, per-project tuning, project
 breach acknowledgment).

Routing key: ``decision.project_id``. ``None`` → global; otherwise →
per-project.

Idempotency: decisions land via the UNIQUE constraint on ``decision_id``.
A daemon restart that replays its in-flight queue produces no duplicate
rows because the second ``append_archon_global`` / ``append_archon_per_project``
raises an IntegrityError — wrapped here and treated as no-op when
``allow_idempotent=True``.

Chain fields (``prev_hash`` / ``row_hash``) are stamped by the chain
walker in :mod:`daecore.archon.chain` .; this writer leaves them
``None`` when the caller does not supply them.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol
from uuid import uuid4

from daecore.archon.bus import (
    ArchonBus,
    EventType,
    LayerEvent,
    LayerId,
)
from daecore.archon.chain import (
    compute_row_hash,
    latest_row_hash,
    read_global_chain,
    read_project_chain,
)
from daecore.memory.schema import format_time, utc_now

logger = logging.getLogger(__name__)


class ArchonAction(str):
    """Archon action vocabulary.

    Free-form for v1; a future SemConv pass can tighten the set.
    """

    REPAIR_LAYER = 'repair_layer'
    QUARANTINE = 'quarantine'
    ARCHIVE = 'archive'
    ROUTE_EXTERNAL = 'route_external'
    TUNE_THRESHOLD = 'tune_threshold'
    ACCEPT_FEEDBACK = 'accept_feedback'
    CHAIN_ANCHOR_GENESIS = 'chain_anchor_genesis'
    CHAIN_ANCHOR_RESET = 'chain_anchor_reset'
    BREACH_ACKNOWLEDGE = 'breach_acknowledge'
    FORGET_SCHEDULED = 'forget_scheduled'
    FORGET_EXECUTED = 'forget_executed'
    FORGET_CANCELLED = 'forget_cancelled'
    DAEMON_REVIVED_AFTER_CRASH = 'daemon_revived_after_crash'
    SCHEMA_DRIFT_REMEDIATED = 'schema_drift_remediated'
    CHECKPOINT_WRITTEN = 'checkpoint_written'


class ArchonOutcome(str):
    SUCCESS = 'success'
    PARTIAL = 'partial'
    FAILED = 'failed'
    PENDING = 'pending'


@dataclass(frozen=True, slots=True)
class ArchonDecision:
    """Single Archon governance decision.

    Recorded immutably by :meth:`DecisionLog.record`. ``decision_id``
    must be unique across the daemon lifetime — duplicate writes raise
    :class:`DuplicateDecisionError` unless the caller passes
    ``allow_idempotent=True``.
    """

    decision_id: str
    timestamp: datetime
    trigger_event_ids: tuple[str, ...]
    action: str
    target: dict[str, Any]
    rationale: str
    outcome: str | None = None
    duration_ms: int | None = None
    project_id: str | None = None
    correlation_id: str | None = None
    causality_parent_event_id: str | None = None
    severity: str = 'info'
    prev_hash: str | None = None
    row_hash: str | None = None
    payload_extra: dict[str, Any] = field(default_factory=dict)

    def is_global(self) -> bool:
        """True when this decision spans projects (routes to meta.enc)."""
        return self.project_id is None

    def to_payload(self) -> dict[str, Any]:
        """Serialize the decision into a JSON-ready payload dict."""
        return {
            'decision_id': self.decision_id,
            'timestamp': format_time(self.timestamp),
            'trigger_event_ids': list(self.trigger_event_ids),
            'action': self.action,
            'target': dict(self.target),
            'rationale': self.rationale,
            'outcome': self.outcome,
            'duration_ms': self.duration_ms,
            'project_id': self.project_id,
            'correlation_id': self.correlation_id,
            'causality_parent_event_id': self.causality_parent_event_id,
            'severity': self.severity,
            **dict(self.payload_extra),
        }


class DuplicateDecisionError(RuntimeError):
    """Raised when ``decision_id`` collides with an existing row.

    The audit log enforces uniqueness so a daemon-restart replay path
    can be idempotent: callers that intend replay pass
    ``allow_idempotent=True`` and treat the raise as a no-op.
    """


class _MetaStoreProtocol(Protocol):
    """Subset of :class:`MetaStore` the decision writer relies on."""

    def append_archon_global(
        self,
        *,
        decision_id: str,
        kind: str,
        severity: str,
        payload: dict[str, Any],
        correlation_id: str | None = None,
        causality_parent_event_id: str | None = None,
        trigger_event_ids: list[str] | None = None,
        project_id: str | None = None,
        timestamp: str | None = None,
        prev_hash: str | None = None,
        row_hash: str | None = None,
    ) -> None: ...

    def read_archon_global(
        self,
        *,
        since: str | None = None,
        kind: str | None = None,
        correlation_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]: ...


class _ProjectBackendProtocol(Protocol):
    """Subset of :class:`SqlcipherBackend` the decision writer relies on."""

    def append_archon_per_project(
        self,
        *,
        kind: str,
        payload: dict[str, Any],
        timestamp: str | None = None,
        decision_id: str | None = None,
        severity: str | None = None,
        correlation_id: str | None = None,
        causality_parent_event_id: str | None = None,
        trigger_event_ids: list[str] | None = None,
        prev_hash: str | None = None,
        row_hash: str | None = None,
    ) -> None: ...

    def read_archon_per_project(
        self,
        *,
        since: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]: ...


ProjectBackendFactory = Any
"""Callable ``(project_id: str) -> _ProjectBackendProtocol``.

Injected by the daemon at startup; the in-tree factory resolves the
home + master key + derives the per-project key + returns a live
:class:`SqlcipherBackend`. Tests pass a closure returning a backend
opened against a tempdir.
"""


class DecisionLog:
    """Append-only audit-log writer for :class:`ArchonDecision` records.

    Routes by ``decision.project_id`` — None to ``meta_store``, str to
    the per-project backend produced by ``project_backend_factory``.
    Tests inject a dict-backed factory; production uses
    :func:`daecore.archon.coordinator.project_backend_factory_for_home`.
    """

    def __init__(
        self,
        meta_store: _MetaStoreProtocol,
        project_backend_factory: ProjectBackendFactory | None = None,
    ):
        self._meta = meta_store
        self._factory = project_backend_factory

    def record(
        self,
        decision: ArchonDecision,
        *,
        allow_idempotent: bool = False,
    ) -> None:
        """Persist ``decision`` to the appropriate audit log.

        Raises :class:`DuplicateDecisionError` on ``decision_id``
        collision unless ``allow_idempotent=True`` — in which case the
        duplicate is silently dropped (intended for daemon-restart
        replay paths).
        """
        payload = decision.to_payload()
        # Chain hashes are computed inside record rather than at
        # make_decision time so a caller cannot bypass tamper-evidence
        # by leaving prev_hash/row_hash at their default None. The chain
        # walker rejects empty row_hash on subsequent rows; computing
        # here also keeps the chain order tied to the actual write
        # sequence rather than the decision timestamp.
        try:
            if decision.is_global():
                prev_hash, row_hash = self._compute_global_hashes(payload)
                self._meta.append_archon_global(
                    decision_id=decision.decision_id,
                    kind=decision.action,
                    severity=decision.severity,
                    payload=payload,
                    correlation_id=decision.correlation_id,
                    causality_parent_event_id=decision.causality_parent_event_id,
                    trigger_event_ids=list(decision.trigger_event_ids),
                    project_id=None,
                    timestamp=format_time(decision.timestamp),
                    prev_hash=prev_hash,
                    row_hash=row_hash,
                )
            else:
                backend = self._resolve_project_backend(decision.project_id)
                prev_hash, row_hash = self._compute_project_hashes(backend, payload)
                backend.append_archon_per_project(
                    kind=decision.action,
                    payload=payload,
                    timestamp=format_time(decision.timestamp),
                    decision_id=decision.decision_id,
                    severity=decision.severity,
                    correlation_id=decision.correlation_id,
                    causality_parent_event_id=decision.causality_parent_event_id,
                    trigger_event_ids=list(decision.trigger_event_ids),
                    prev_hash=prev_hash,
                    row_hash=row_hash,
                )
        except Exception as exc:
            if _is_duplicate_error(exc):
                if allow_idempotent:
                    logger.debug(
                        'DecisionLog: idempotent replay of decision_id=%s',
                        decision.decision_id,
                    )
                    return
                raise DuplicateDecisionError(
                    f'decision_id={decision.decision_id!r} already recorded; '
                    f'pass allow_idempotent=True for replay paths'
                ) from exc
            raise

    def read(
        self,
        *,
        since: str | None = None,
        project_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return decisions in chronological order across global + project logs.

        ``project_id=None`` returns the unified view (global + every
        project that the factory produces a backend for in this call).
        ``project_id=<str>`` returns only that project's log. To read
        only global events, pass the sentinel ``'_global'`` — the
        factory ignores the argument for the meta store.
        """
        out: list[dict[str, Any]] = []
        if project_id is None or project_id == '_global':
            global_rows = self._meta.read_archon_global(since=since, limit=limit)
            for row in global_rows:
                payload = row.get('payload') or {}
                out.append({
                    **payload,
                    'timestamp': row.get('timestamp'),
                    'kind': row.get('kind'),
                    'severity': row.get('severity'),
                    '_source': 'global',
                })
        if project_id == '_global':
            return self._sort_by_timestamp(out)[:limit] if limit else self._sort_by_timestamp(out)
        if project_id is None:
            return self._sort_by_timestamp(out)[:limit] if limit else self._sort_by_timestamp(out)
        backend = self._resolve_project_backend(project_id)
        project_rows = backend.read_archon_per_project(since=since, limit=limit)
        for row in project_rows:
            meta = row.get('_archon_meta') or {}
            out.append({
                **{k: v for k, v in row.items() if k != '_archon_meta'},
                **meta,
                '_source': f'project:{project_id}',
            })
        return self._sort_by_timestamp(out)[:limit] if limit else self._sort_by_timestamp(out)

    def _compute_global_hashes(self, payload: dict[str, Any]) -> tuple[str, str]:
        """Return ``(prev_hash, row_hash)`` for the next global-chain row.

        Reads the latest row_hash from ``meta.enc.archon_global`` (or
        :data:`GENESIS_PREV_HASH` when the stream is empty) and hashes
        the canonical payload against it. Same code path makes every
        DecisionLog write tamper-evident — callers cannot opt out.
        """
        rows = read_global_chain(self._meta)
        prev_hash = latest_row_hash(rows)
        row_hash = compute_row_hash(prev_hash, payload)
        return prev_hash, row_hash

    def _compute_project_hashes(
        self,
        backend: _ProjectBackendProtocol,
        payload: dict[str, Any],
    ) -> tuple[str, str]:
        """Return ``(prev_hash, row_hash)`` for the next per-project row.

        Per-project streams are independent — each project's chain has
        its own genesis-anchored sequence.
        """
        rows = read_project_chain(backend)
        prev_hash = latest_row_hash(rows)
        row_hash = compute_row_hash(prev_hash, payload)
        return prev_hash, row_hash

    def _resolve_project_backend(self, project_id: str) -> _ProjectBackendProtocol:
        if self._factory is None:
            raise RuntimeError(
                f'DecisionLog: no project_backend_factory configured; '
                f'cannot write/read project_id={project_id!r}'
            )
        return self._factory(project_id)

    @staticmethod
    def _sort_by_timestamp(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(rows, key=lambda r: r.get('timestamp') or '')


def _is_duplicate_error(exc: BaseException) -> bool:
    """True when ``exc`` is the SQLite UNIQUE-constraint violation.

    Caught by message-text because the sqlcipher3 driver wraps SQLite
    errors via the DB-API; both surface as ``IntegrityError`` subclasses
    with consistent message text.
    """
    msg = str(exc).upper()
    return (
        'UNIQUE' in msg
        and ('CONSTRAINT' in msg or 'INTEGRITY' in msg or 'DECISION_ID' in msg)
    )


def make_decision(
    *,
    action: str,
    rationale: str,
    target: dict[str, Any] | None = None,
    trigger_events: Sequence[LayerEvent] | None = None,
    project_id: str | None = None,
    correlation_id: str | None = None,
    causality_parent_event_id: str | None = None,
    severity: str = 'info',
    outcome: str | None = None,
    duration_ms: int | None = None,
    payload_extra: dict[str, Any] | None = None,
    decision_id: str | None = None,
    timestamp: datetime | None = None,
) -> ArchonDecision:
    """Ergonomic constructor for :class:`ArchonDecision`.

    Defaults ``decision_id`` to ``AD-<uuid v4>`` per the failure-mode-
    catalog ID convention. When ``trigger_events`` is supplied, the
    resulting decision's ``trigger_event_ids`` and (if unset)
    ``correlation_id`` / ``causality_parent_event_id`` propagate from
    the first event.
    """
    trigger_ids: tuple[str, ...] = tuple(
        e.event_id for e in (trigger_events or ())
    )
    if trigger_events and correlation_id is None:
        first = trigger_events[0]
        correlation_id = first.correlation_id
    if trigger_events and causality_parent_event_id is None:
        causality_parent_event_id = trigger_events[0].event_id
    return ArchonDecision(
        decision_id=decision_id or f'AD-{uuid4()}',
        timestamp=timestamp or utc_now(),
        trigger_event_ids=trigger_ids,
        action=action,
        target=dict(target or {}),
        rationale=rationale,
        outcome=outcome,
        duration_ms=duration_ms,
        project_id=project_id,
        correlation_id=correlation_id,
        causality_parent_event_id=causality_parent_event_id,
        severity=severity,
        payload_extra=dict(payload_extra or {}),
    )


def subscribe_decision_audit(
    bus: ArchonBus,
    log: DecisionLog,
    *,
    layer: LayerId | None = None,
) -> Any:
    """Subscribe the decision audit writer to the Bus.

    Listens for :attr:`EventType.DECISION` events; each event's payload
    is expected to carry a serialized :class:`ArchonDecision` under the
    ``decision`` key. Non-decision payloads are ignored — the writer
    is conservative: it never invents a decision from a non-decision
    event.

    Returns the unsubscribe callable :meth:`ArchonBus.subscribe` returns.
    """

    def _on_event(evt: LayerEvent) -> None:
        decision_payload = evt.payload.get('decision') if evt.payload else None
        if not isinstance(decision_payload, ArchonDecision):
            return
        try:
            log.record(decision_payload, allow_idempotent=True)
        except DuplicateDecisionError:
            # allow_idempotent=True converts this to no-op; the only
            # other DuplicateDecisionError path is _resolve_project_backend
            # raising RuntimeError which is not duplicate.
            pass

    return bus.subscribe(_on_event, layer=layer, event_type=EventType.DECISION)


__all__ = [
    'ArchonAction',
    'ArchonDecision',
    'ArchonOutcome',
    'DecisionLog',
    'DuplicateDecisionError',
    'ProjectBackendFactory',
    'make_decision',
    'subscribe_decision_audit',
]


# Re-exports for ergonomic ``from daecore.archon.decisions import ...``.
__all__.extend(['ArchonBus', 'LayerEvent', 'LayerId', 'EventType', 'Severity'])
