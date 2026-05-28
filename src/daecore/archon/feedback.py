"""Feedback intake pipeline + Archon routing.

Holds operator/agent feedback submissions, classifies them by ``kind``,
and routes each to the right downstream consumer:

 - ``contradiction`` → contradiction_detector layer (training signal)
 - ``refutation`` → refutation_manager layer (correction signal)
 - ``high_confidence`` / ``low_confidence`` / ``guessing`` → meta_learner
 - ``request_review`` → operator review-queue (no auto-routing)
 - ``general`` → audit log only

Submissions go through :class:`FeedbackIntake`:
 - rate limiting per source (default 10 / 5 minutes)
 - queue backpressure with bounded retention
 - audit-log integration (one decision per submission)
 - Bus event emission so downstream subscribers can consume

The FeedbackConsumptionReconciler registers against the intake queue
depth and per-zone scorecards; scorecard population is handled by the
feedback analytics layer.
"""
from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any
from uuid import uuid4

from daecore.archon.bus import (
    ArchonBus,
    EventType,
    LayerEvent,
    LayerId,
    Severity,
)
from daecore.archon.decisions import (
    ArchonAction,
    DecisionLog,
    DuplicateDecisionError,
    make_decision,
)
from daecore.memory.schema import utc_now

logger = logging.getLogger(__name__)


class FeedbackKind(str, Enum):
    """Classification used for class-based routing weights."""

    CONTRADICTION = 'contradiction'
    REFUTATION = 'refutation'
    HIGH_CONFIDENCE = 'high_confidence'
    LOW_CONFIDENCE = 'low_confidence'
    GUESSING = 'guessing'
    REQUEST_REVIEW = 'request_review'
    GENERAL = 'general'


_LAYER_ROUTING: dict[FeedbackKind, LayerId] = {
    FeedbackKind.CONTRADICTION: LayerId.CONTRADICTION_DETECTOR,
    FeedbackKind.REFUTATION: LayerId.REFUTATION_MANAGER,
    FeedbackKind.HIGH_CONFIDENCE: LayerId.META_LEARNER,
    FeedbackKind.LOW_CONFIDENCE: LayerId.META_LEARNER,
    FeedbackKind.GUESSING: LayerId.META_LEARNER,
    FeedbackKind.REQUEST_REVIEW: LayerId.API,
    FeedbackKind.GENERAL: LayerId.ARCHON,
}


@dataclass(frozen=True, slots=True)
class FeedbackSubmission:
    """Single feedback record."""

    feedback_id: str
    kind: FeedbackKind
    source: str  # operator id or agent id
    content: str
    submitted_at: datetime
    target_memory_id: str | None = None
    project_id: str | None = None
    correlation_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _SourceRateState:
    """Per-source rate-limit window."""

    submissions: deque[datetime] = field(default_factory=deque)


class FeedbackRateLimitExceeded(RuntimeError):
    """Per-source rate limit exceeded for the configured window."""


class FeedbackIntake:
    """Feedback intake + Archon routing.

    Submissions go through ``submit`` which:
    1. Validates the ``kind`` enum,
    2. Enforces the per-source rate limit,
    3. Records an :class:`ArchonDecision` (action=accept_feedback),
    4. Publishes a FEEDBACK :class:`LayerEvent` targeted at the
    routed layer.

    The pipeline never blocks downstream consumers — slow consumers
    fall behind via the Bus's backpressure mechanism.
    """

    DEFAULT_RATE_LIMIT_PER_SOURCE = 10
    DEFAULT_RATE_WINDOW_SECONDS = 5 * 60.0
    DEFAULT_QUEUE_MAXLEN = 200

    def __init__(
        self,
        bus: ArchonBus,
        decision_log: DecisionLog | None = None,
        *,
        rate_limit_per_source: int = DEFAULT_RATE_LIMIT_PER_SOURCE,
        rate_window_seconds: float = DEFAULT_RATE_WINDOW_SECONDS,
        queue_maxlen: int = DEFAULT_QUEUE_MAXLEN,
        clock: Callable[[], datetime] | None = None,
    ):
        self._bus = bus
        self._log = decision_log
        self._rate_limit = int(rate_limit_per_source)
        self._rate_window = float(rate_window_seconds)
        self._queue: deque[FeedbackSubmission] = deque(maxlen=int(queue_maxlen))
        self._sources: dict[str, _SourceRateState] = {}
        self._clock = clock or utc_now

    # ------------------------------------------------------------------
    # Submission
    # ------------------------------------------------------------------

    def submit(
        self,
        *,
        kind: FeedbackKind | str,
        source: str,
        content: str,
        target_memory_id: str | None = None,
        project_id: str | None = None,
        correlation_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> FeedbackSubmission:
        """Enqueue + route a feedback submission.

        Raises :class:`FeedbackRateLimitExceeded` when the source has
        exceeded its window quota. The error message tells the operator
        when to retry.
        """
        if not source:
            raise ValueError('feedback.submit: source must be non-empty')
        if not content or not content.strip():
            raise ValueError('feedback.submit: content must be non-empty')
        kind_enum = kind if isinstance(kind, FeedbackKind) else FeedbackKind(kind)
        now = self._clock()
        self._enforce_rate_limit(source=source, now=now)
        submission = FeedbackSubmission(
            feedback_id=f'FB-{uuid4()}',
            kind=kind_enum,
            source=source,
            content=content.strip(),
            submitted_at=now,
            target_memory_id=target_memory_id,
            project_id=project_id,
            correlation_id=correlation_id,
            metadata=dict(metadata or {}),
        )
        self._queue.append(submission)
        self._record_decision(submission)
        self._emit_bus_event(submission)
        return submission

    def queue_depth(self) -> int:
        return len(self._queue)

    def recent(self, *, limit: int | None = None) -> list[FeedbackSubmission]:
        if limit is None:
            return list(self._queue)
        return list(self._queue)[-limit:]

    # ------------------------------------------------------------------
    # Rate limiting + routing helpers
    # ------------------------------------------------------------------

    def _enforce_rate_limit(self, *, source: str, now: datetime) -> None:
        state = self._sources.setdefault(source, _SourceRateState())
        # Trim out-of-window submissions.
        window_start = now - timedelta(seconds=self._rate_window)
        while state.submissions and state.submissions[0] < window_start:
            state.submissions.popleft()
        if len(state.submissions) >= self._rate_limit:
            oldest = state.submissions[0]
            retry_at = oldest + timedelta(seconds=self._rate_window)
            raise FeedbackRateLimitExceeded(
                f'source {source!r} exceeded {self._rate_limit} submissions '
                f'in {self._rate_window:.0f}s window; retry after {retry_at.isoformat()}'
            )
        state.submissions.append(now)

    def _record_decision(self, submission: FeedbackSubmission) -> None:
        if self._log is None:
            return
        try:
            self._log.record(make_decision(
                action=ArchonAction.ACCEPT_FEEDBACK,
                rationale=f'feedback submission from {submission.source}',
                target={
                    'feedback_id': submission.feedback_id,
                    'kind': submission.kind.value,
                    'target_memory_id': submission.target_memory_id,
                },
                project_id=submission.project_id,
                correlation_id=submission.correlation_id,
                timestamp=submission.submitted_at,
                payload_extra={
                    'feedback_content': submission.content[:500],
                    'metadata': dict(submission.metadata),
                },
            ))
        except DuplicateDecisionError:
            # Idempotent — never let a duplicate audit row block intake.
            pass
        except Exception:
            # Audit-write failure must NOT silently succeed: caller
            # asked for durability and we couldn't deliver. Re-raise
            # so the CLI verb returns a non-zero exit code and the
            # operator sees the failure. The previous swallow-and-log
            # path made project-scoped feedback look successful while
            # leaving audit rows at 0 when the CLI forgot to wire a
            # project_backend_factory.
            logger.exception(
                'FeedbackIntake: failed to record decision for %s',
                submission.feedback_id,
            )
            raise

    def _emit_bus_event(self, submission: FeedbackSubmission) -> None:
        target_layer = _LAYER_ROUTING.get(submission.kind, LayerId.ARCHON)
        evt = LayerEvent(
            layer=target_layer,
            event_type=EventType.FEEDBACK,
            severity=Severity.INFO,
            payload={
                'feedback_id': submission.feedback_id,
                'kind': submission.kind.value,
                'source': submission.source,
                'content_preview': submission.content[:200],
                'target_memory_id': submission.target_memory_id,
                'metadata': dict(submission.metadata),
            },
            timestamp=submission.submitted_at,
            correlation_id=submission.correlation_id,
            project_id=submission.project_id,
            event_name=f'feedback.{submission.kind.value}',
        )
        self._bus.publish(evt)


__all__ = [
    'FeedbackIntake',
    'FeedbackKind',
    'FeedbackRateLimitExceeded',
    'FeedbackSubmission',
]
