"""Layer crash detection + repair orchestrator.

Owns the "Archon as sole repair actor for internal failures" invariant
from. Watches three crash signals and orchestrates respawn with
exponential backoff but **no retry limit** (discipline: an
internal issue Archon can theoretically fix should be fixed by Archon,
however long that takes — only escalation severity changes).

Signals:
 - **Caught exception in layer task** — :meth:`record_crash`.
 - **Silence-threshold violated** — :meth:`detect_stalled_layers`
 against per-layer cadences .
 - **Explicit ``health=critical`` event** — :meth:`record_event`
 treats severity=CRITICAL as crash equivalent.

Repair flow:
 1. crash detected → :class:`LayerRepairState` records crash + sets
 next-retry instant via exponential backoff (cap 1 h).
 2. Operator-visible doctor signal: ``layer_repair_in_progress`` for
 active repairs; flips to ``archon_blocked_repair`` after the
 configurable threshold (default 24h) without success.
 3. The threshold elapsing does NOT stop retry; it ONLY marks the
 layer as archon-blocked so doctor + the autonomy-boundary handoff
 surface the parallel external-fix request.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from daecore.archon.bus import EventType, LayerEvent, LayerId, Severity
from daecore.memory.schema import utc_now

logger = logging.getLogger(__name__)

DEFAULT_BACKOFF_INITIAL_SECONDS = 1.0
DEFAULT_BACKOFF_MAX_SECONDS = 3600.0
DEFAULT_BACKOFF_FACTOR = 2.0
DEFAULT_ARCHON_BLOCKED_THRESHOLD_HOURS = 24


PER_LAYER_SILENCE_THRESHOLD_SECONDS: dict[LayerId, float] = {
    LayerId.CONV_SPECIALIST: 5 * 60.0,
    LayerId.CURATOR: 24 * 3600.0,
    LayerId.CONTRADICTION_DETECTOR: 6 * 3600.0,
    LayerId.REFUTATION_MANAGER: 12 * 3600.0,
    LayerId.META_LEARNER: 26 * 3600.0,
    LayerId.SCANNER: 5 * 60.0,
    LayerId.DRAINER: 10 * 60.0,
    LayerId.RETRIEVAL: 30 * 60.0,
}
"""Per-layer silence thresholds.

A layer that hasn't emitted any event of any type within its threshold
is considered stalled and triggers a ``layer_silent`` repair flow.
ARCHON, API, and STORAGE are not listed — they emit so frequently that
silence detection is irrelevant.
"""


@dataclass
class LayerRepairState:
    """Per-layer state for the repair orchestrator."""

    layer: LayerId
    last_event_at: datetime | None = None
    crash_count: int = 0
    first_crash_at: datetime | None = None
    last_crash_at: datetime | None = None
    last_failure_message: str | None = None
    next_retry_at: datetime | None = None
    current_backoff_seconds: float = DEFAULT_BACKOFF_INITIAL_SECONDS
    repair_in_progress: bool = False
    archon_blocked: bool = False
    success_count: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def is_silent(
        self, *, now: datetime, threshold_seconds: float,
    ) -> tuple[bool, float]:
        """Return ``(silent, duration_seconds)``.

        ``last_event_at`` of None means the layer has never reported —
        not silent yet (no baseline to compare).
        """
        if self.last_event_at is None:
            return False, 0.0
        delta = (now - self.last_event_at).total_seconds()
        return delta > threshold_seconds, delta

    def is_repair_due(self, *, now: datetime) -> bool:
        """True when ``next_retry_at`` has elapsed AND repair is pending."""
        if not self.crash_count:
            return False
        if self.next_retry_at is None:
            return True
        return now >= self.next_retry_at


class RepairOrchestrator:
    """Coordinates layer crash detection + respawn with exponential backoff.

    Stateless wrt daemon-process lifecycle; the orchestrator's state
    lives in the in-memory ``_states`` dict and gets recomputed from
    archon.jsonl on daemon restart (the audit log replays each crash +
    each repair attempt for forensic reconstruction).
    """

    def __init__(
        self,
        *,
        backoff_initial_seconds: float = DEFAULT_BACKOFF_INITIAL_SECONDS,
        backoff_max_seconds: float = DEFAULT_BACKOFF_MAX_SECONDS,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
        archon_blocked_threshold_hours: float = DEFAULT_ARCHON_BLOCKED_THRESHOLD_HOURS,
        silence_thresholds: dict[LayerId, float] | None = None,
    ):
        self._states: dict[LayerId, LayerRepairState] = {}
        self.backoff_initial = float(backoff_initial_seconds)
        self.backoff_max = float(backoff_max_seconds)
        self.backoff_factor = float(backoff_factor)
        self.archon_blocked_threshold_seconds = float(
            archon_blocked_threshold_hours * 3600
        )
        self.silence_thresholds = dict(
            silence_thresholds if silence_thresholds is not None
            else PER_LAYER_SILENCE_THRESHOLD_SECONDS
        )

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def _state(self, layer: LayerId) -> LayerRepairState:
        if layer not in self._states:
            self._states[layer] = LayerRepairState(layer=layer)
        return self._states[layer]

    def states(self) -> dict[LayerId, LayerRepairState]:
        return dict(self._states)

    # ------------------------------------------------------------------
    # Event recording — drives silence detection
    # ------------------------------------------------------------------

    def record_event(self, event: LayerEvent) -> None:
        """Update per-layer last-seen state from a Bus event.

        CRITICAL-severity events count as crashes regardless of
        event_type (— explicit ``health=critical`` is a crash
        signal).
        """
        state = self._state(event.layer)
        state.last_event_at = event.timestamp
        if event.severity is Severity.CRITICAL:
            self.record_crash(
                event.layer,
                message=event.payload.get('detail') or f'critical event {event.event_id}',
                now=event.timestamp,
            )
            return
        if event.event_type is EventType.LAYER_CRASH:
            self.record_crash(
                event.layer,
                message=event.payload.get('detail') or f'layer crash {event.event_id}',
                now=event.timestamp,
            )

    # ------------------------------------------------------------------
    # Silence detection
    # ------------------------------------------------------------------

    def detect_stalled_layers(
        self, *, now: datetime | None = None,
    ) -> list[tuple[LayerId, float]]:
        """Return layers whose silence exceeds their per-layer threshold."""
        if now is None:
            now = utc_now()
        stalled: list[tuple[LayerId, float]] = []
        for layer, state in self._states.items():
            threshold = self.silence_thresholds.get(layer)
            if threshold is None:
                continue
            silent, duration = state.is_silent(now=now, threshold_seconds=threshold)
            if silent:
                stalled.append((layer, duration))
        return stalled

    # ------------------------------------------------------------------
    # Crash recording + backoff schedule
    # ------------------------------------------------------------------

    def record_crash(
        self,
        layer: LayerId,
        *,
        message: str,
        now: datetime | None = None,
    ) -> LayerRepairState:
        """Record a crash + schedule the next retry per exponential backoff."""
        if now is None:
            now = utc_now()
        state = self._state(layer)
        is_first_crash_in_chain = state.crash_count == 0
        state.crash_count += 1
        if state.first_crash_at is None:
            state.first_crash_at = now
        state.last_crash_at = now
        state.last_failure_message = message
        # First crash in a chain (either ever, or after a successful
        # repair reset) uses initial backoff. Consecutive crashes double
        # (capped at max).
        if is_first_crash_in_chain:
            state.current_backoff_seconds = self.backoff_initial
        else:
            next_backoff = state.current_backoff_seconds * self.backoff_factor
            state.current_backoff_seconds = min(next_backoff, self.backoff_max)
        state.next_retry_at = now + timedelta(seconds=state.current_backoff_seconds)
        state.repair_in_progress = True
        # Reset success_count on new crash chain so the next success
        # triggers backoff reset.
        state.success_count = 0
        # archon-blocked classification — true when first_crash_at is
        # older than threshold AND no success has occurred yet.
        elapsed_since_first = (now - state.first_crash_at).total_seconds()
        if elapsed_since_first >= self.archon_blocked_threshold_seconds:
            state.archon_blocked = True
        state.history.append({
            'kind': 'crash',
            'at': now,
            'message': message,
            'backoff': state.current_backoff_seconds,
            'next_retry_at': state.next_retry_at,
        })
        return state

    # ------------------------------------------------------------------
    # Repair attempt
    # ------------------------------------------------------------------

    def attempt_repair(
        self,
        layer: LayerId,
        repair_fn: Callable[[], bool],
        *,
        now: datetime | None = None,
    ) -> bool:
        """Invoke ``repair_fn`` and update state per the verdict.

        ``repair_fn`` returns True on success, False on transient failure.
        Exceptions are caught and treated as failures with the exception
        message recorded; the orchestrator never propagates a repair
        exception to its caller (Archon must stay alive even when an
        individual repair fn explodes).
        """
        if now is None:
            now = utc_now()
        state = self._state(layer)
        try:
            ok = bool(repair_fn())
        except Exception as exc:
            state.last_failure_message = (
                f'repair_fn raised {type(exc).__name__}: {exc}'
            )
            ok = False
        if ok:
            state.repair_in_progress = False
            state.archon_blocked = False
            state.success_count += 1
            state.crash_count = 0
            state.first_crash_at = None
            state.next_retry_at = None
            state.current_backoff_seconds = self.backoff_initial
            state.history.append({
                'kind': 'repair_success',
                'at': now,
            })
            return True
        # Failure → exponentially extend backoff, schedule next retry.
        next_backoff = state.current_backoff_seconds * self.backoff_factor
        state.current_backoff_seconds = min(next_backoff, self.backoff_max)
        state.next_retry_at = now + timedelta(seconds=state.current_backoff_seconds)
        # archon-blocked check: if first_crash_at + threshold passed,
        # mark blocked. Repair still continues; only severity escalates.
        if state.first_crash_at is not None:
            elapsed = (now - state.first_crash_at).total_seconds()
            if elapsed >= self.archon_blocked_threshold_seconds:
                state.archon_blocked = True
        state.history.append({
            'kind': 'repair_failed',
            'at': now,
            'backoff': state.current_backoff_seconds,
            'next_retry_at': state.next_retry_at,
        })
        return False

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def in_progress(self) -> list[LayerId]:
        return [layer for layer, s in self._states.items() if s.repair_in_progress]

    def archon_blocked(self) -> list[LayerId]:
        return [layer for layer, s in self._states.items() if s.archon_blocked]


# ----------------------------------------------------------------------
# Heartbeat staleness probe — pure function used by launcher revival
# ----------------------------------------------------------------------


HEARTBEAT_STALE_THRESHOLD_SECONDS = 5 * 60.0
"""Default staleness threshold for the launcher-side revival probe.

Tuned to balance: too aggressive → revive a still-warming daemon
mid-startup; too lax → leave a dead daemon undetected. 5 minutes
matches the conv_specialist silence threshold and the heartbeat
cadence (60s) by enough headroom (~5x).
"""


def is_daemon_stale(
    heartbeat_path,
    *,
    threshold_seconds: float = HEARTBEAT_STALE_THRESHOLD_SECONDS,
    now: float | None = None,
) -> tuple[bool, float | None]:
    """Probe the heartbeat sentinel for staleness.

    Returns ``(stale, age_seconds)``. ``age_seconds`` is None when the
    heartbeat file is missing or unreadable — caller treats that as
    "daemon hasn't started yet" rather than stale.
    """
    import time as _time
    from pathlib import Path

    p = Path(heartbeat_path)
    if not p.exists():
        return False, None
    try:
        raw = p.read_text(encoding='utf-8').strip()
        last = float(raw)
    except (OSError, ValueError):
        return False, None
    current = now if now is not None else _time.time()
    age = current - last
    return age > threshold_seconds, age


def revival_gap_seconds(
    heartbeat_path,
    *,
    now: float | None = None,
) -> float | None:
    """Return the age (seconds) of the most-recent heartbeat, or ``None``."""
    _stale, age = is_daemon_stale(heartbeat_path, now=now)
    return age


__all__ = [
    'DEFAULT_ARCHON_BLOCKED_THRESHOLD_HOURS',
    'DEFAULT_BACKOFF_FACTOR',
    'DEFAULT_BACKOFF_INITIAL_SECONDS',
    'DEFAULT_BACKOFF_MAX_SECONDS',
    'HEARTBEAT_STALE_THRESHOLD_SECONDS',
    'LayerRepairState',
    'PER_LAYER_SILENCE_THRESHOLD_SECONDS',
    'RepairOrchestrator',
    'is_daemon_stale',
    'revival_gap_seconds',
]
