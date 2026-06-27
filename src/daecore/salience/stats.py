"""Per-session firing state for the inference firing pipeline.

The firing daemon is a singleton serving concurrent sessions, so per-session
state (shown-content hashes for dedup, the token budget, and the adoption-nudge
cooldown) lives in memory keyed by session_id — never in a shared persistent
table, which would clobber across sessions. The cooldown is a single
``last_nudge_at`` scalar (the generic frequency cap on the "utilize Daecore"
adoption reminder), NOT a per-rule cooldown dict — explicit firing rules are
gone; inference is the sole firing model.

The attention gate READS this state to decide; the engine COMMITS it only when a
candidate actually surfaces (or a nudge renders), so a candidate the composer
later truncates never leaves a phantom dedup/nudge mark. The mutation methods
are therefore engine-only and are unit-tested here so the commit path is not
dark code.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime

from daecore.memory.schema import utc_now


@dataclass
class SessionState:
    """In-memory firing state for one session (cleared on compaction)."""

    shown_hashes: set[str] = field(default_factory=set)
    tokens_used: int = 0
    tokens_by_zone: dict[str, int] = field(default_factory=dict)
    # Rate-limit state: total evaluations seen this window, and the eval index of
    # the last FIRE. The gate paces fires to at most one per `fire_min_gap_evals`
    # evaluations (≈ tool calls), so a window's budget is spread across the session
    # instead of spent in an early burst. `last_fire_eval` starts far negative so
    # the first fire of a window is never rate-limited.
    evals_seen: int = 0
    last_fire_eval: int = -1_000_000_000
    # Generic adoption-nudge frequency cap: the timestamp of the last NUDGE
    # surfaced in this session. Per-session by design — a fresh context window
    # (working memory reset) re-arms the reminder. Cross-session durability is
    # deferred; the audit log makes the cap observable and the knob tunable.
    last_nudge_at: datetime | None = None

    # --- read side (attention gate) ---
    def was_shown(self, content_hash: str) -> bool:
        return content_hash in self.shown_hashes

    def remaining_budget(self, total: int) -> int:
        return max(0, total - self.tokens_used)

    def seconds_since_nudge(self, now: datetime | None = None) -> float:
        if self.last_nudge_at is None:
            return float('inf')
        return ((now or utc_now()) - self.last_nudge_at).total_seconds()

    def evals_since_fire(self) -> int:
        """Evaluations elapsed since the last FIRE — the gate's rate-limit input."""
        return self.evals_seen - self.last_fire_eval

    # --- commit side (engine, on actual surface) ---
    def mark_shown(self, content_hash: str) -> None:
        self.shown_hashes.add(content_hash)

    def record_nudge(self, when: datetime | None = None) -> None:
        self.last_nudge_at = when or utc_now()

    def consume_tokens(self, n: int, zone: str | None = None) -> None:
        if n <= 0:
            return
        self.tokens_used += n
        if zone:
            self.tokens_by_zone[zone] = self.tokens_by_zone.get(zone, 0) + n

    def record_eval(self) -> None:
        """Count one evaluation (the engine calls this once per evaluate, before
        the gate reads `evals_since_fire`)."""
        self.evals_seen += 1

    def record_fire(self) -> None:
        """Stamp the current eval as the last fire (the engine calls this on a
        committed FIRE, resetting the rate-limit gap)."""
        self.last_fire_eval = self.evals_seen

    def reset(self) -> None:
        """Clear the window — the engine calls this on a compaction boundary so
        the token budget, dedup memory, and nudge cooldown start fresh each
        context window."""
        self.shown_hashes.clear()
        self.tokens_used = 0
        self.tokens_by_zone.clear()
        self.evals_seen = 0
        self.last_fire_eval = -1_000_000_000
        self.last_nudge_at = None


class SessionStateRegistry:
    """In-memory map of session_id -> SessionState.

    Keyed in memory because the daemon is a singleton serving concurrent
    sessions; a shared persisted counter would clobber across them. A missing
    session_id collapses to one shared default bucket rather than failing.
    """

    def __init__(self) -> None:
        self._states: dict[str, SessionState] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    @staticmethod
    def _key(session_id: str | None) -> str:
        return session_id or '__default__'

    def lock_for(self, session_id: str | None) -> threading.Lock:
        """Per-session lock serializing one session's read-gate-commit + reset.

        The daemon serves ``/salience/evaluate`` off a thread pool; without this,
        two concurrent same-session evaluations could both read the same
        remaining budget / cooldown / fire count and both commit (double-spend).
        Distinct sessions get distinct locks (no cross-session contention)."""
        key = self._key(session_id)
        with self._locks_guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._locks[key] = lock
            return lock

    def get_or_create(self, session_id: str | None) -> SessionState:
        key = self._key(session_id)
        state = self._states.get(key)
        if state is None:
            state = SessionState()
            self._states[key] = state
        return state

    def reset(self, session_id: str | None) -> None:
        state = self._states.get(self._key(session_id))
        if state is not None:
            state.reset()

    def __len__(self) -> int:
        return len(self._states)


__all__ = ['SessionState', 'SessionStateRegistry']
