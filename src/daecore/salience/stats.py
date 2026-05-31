"""Per-session firing state + the cross-session lifetime-stats port.

The firing daemon is a singleton serving concurrent sessions, so per-session
counters (fires, cooldowns, shown-content hashes, token budget) live in memory
keyed by session_id — never in the shared persistent table, which would clobber
across sessions. ``SessionState`` is the in-memory half; ``RuleFireStats`` is the
thin exempt-append port over the encrypted backend's daemon-only stats channel
(the cross-session learning signal: lifetime fire counts feed promote/demote).

The attention gate READS this state to decide; the engine COMMITS it only when a
candidate actually surfaces, so a candidate the composer later truncates never
leaves a phantom fire/cooldown/dedup mark. The mutation methods are therefore
engine-only and are unit-tested here so the commit path is not dark code until
the engine wires it.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime

from daecore.memory.schema import utc_now


@dataclass
class SessionState:
    """In-memory firing state for one session (cleared on compaction)."""

    fires_by_rule: dict[str, int] = field(default_factory=dict)
    last_fired_at: dict[str, datetime] = field(default_factory=dict)
    shown_hashes: set[str] = field(default_factory=set)
    tokens_used: int = 0
    tokens_by_zone: dict[str, int] = field(default_factory=dict)

    # --- read side (attention gate) ---
    def fire_count(self, rule_id: str) -> int:
        return self.fires_by_rule.get(rule_id, 0)

    def seconds_since_fire(self, rule_id: str, now: datetime | None = None) -> float:
        last = self.last_fired_at.get(rule_id)
        if last is None:
            return float('inf')
        return ((now or utc_now()) - last).total_seconds()

    def was_shown(self, content_hash: str) -> bool:
        return content_hash in self.shown_hashes

    def remaining_budget(self, total: int) -> int:
        return max(0, total - self.tokens_used)

    # --- commit side (engine, on actual surface) ---
    def record_fire(self, rule_id: str, when: datetime | None = None) -> None:
        self.fires_by_rule[rule_id] = self.fires_by_rule.get(rule_id, 0) + 1
        self.last_fired_at[rule_id] = when or utc_now()

    def mark_shown(self, content_hash: str) -> None:
        self.shown_hashes.add(content_hash)

    def consume_tokens(self, n: int, zone: str | None = None) -> None:
        if n <= 0:
            return
        self.tokens_used += n
        if zone:
            self.tokens_by_zone[zone] = self.tokens_by_zone.get(zone, 0) + n

    def reset(self) -> None:
        """Clear the window — the engine calls this on a compaction boundary so
        the token budget and dedup memory start fresh each context window."""
        self.fires_by_rule.clear()
        self.last_fired_at.clear()
        self.shown_hashes.clear()
        self.tokens_used = 0
        self.tokens_by_zone.clear()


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

    def drop(self, session_id: str | None) -> None:
        self._states.pop(self._key(session_id), None)

    def __len__(self) -> int:
        return len(self._states)


class RuleFireStats:
    """Exempt-append port over the daemon-only lifetime fire-stats channel.

    Wraps the encrypted backend's increment/read/delete methods (writer identity
    'daemon'; not MCP-reachable — see the storage fence tests). On a backend
    without the channel (e.g. a plaintext test store) the write side is a no-op:
    lifetime learning telemetry is non-load-bearing side data, and a firing
    decision must not fail because a stats row could not be persisted. The
    pedigree floor and every gate run independently of this port.
    """

    def __init__(self, backend) -> None:
        self._backend = backend

    def record_fire(self, rule_id: str, project_id: str | None) -> bool:
        fn = getattr(self._backend, 'increment_rule_fire_stats', None)
        if not callable(fn):
            return False
        try:
            fn(rule_id, project_id or '')
        except Exception:  # noqa: BLE001 — non-load-bearing telemetry; a firing
            # decision must never fail (or partially commit) because a lifetime
            # stats row could not be persisted. Swallow + report not-recorded.
            return False
        return True

    def lifetime(self, rule_id: str) -> dict | None:
        fn = getattr(self._backend, 'read_rule_stats', None)
        return fn(rule_id) if callable(fn) else None

    def all(self) -> list[dict]:
        fn = getattr(self._backend, 'read_all_rule_stats', None)
        return fn() if callable(fn) else []

    def forget(self, rule_ids) -> int:
        fn = getattr(self._backend, 'delete_rule_stats', None)
        return fn(rule_ids) if callable(fn) else 0


__all__ = ['RuleFireStats', 'SessionState', 'SessionStateRegistry']
