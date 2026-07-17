"""Cooperative quiescence gate for daemon-owned background mutation."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from daecore.daemon.maintenance.intent import (
    MaintenanceIntentIntegrityError,
    read_maintenance_intent,
)


@dataclass(frozen=True)
class QuiescenceSnapshot:
    """One diagnostic view of background-mutation admission."""

    requested: bool
    durable_blocked: bool
    reason: str | None
    active_units: tuple[tuple[str, int], ...]


def _durable_gate_closed() -> bool:
    """Treat a valid or undecidable durable intent as a closed gate."""
    try:
        return read_maintenance_intent() is not None
    except MaintenanceIntentIntegrityError:
        return True


class MaintenanceQuiescenceController:
    """Admit units before a fence and count them through completion."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._requested = False
        self._reason: str | None = None
        self._active: dict[str, int] = {}

    def request_quiescence(self, reason: str) -> None:
        normalized = str(reason).strip()
        if not normalized:
            raise ValueError("maintenance quiescence reason must be non-empty")
        with self._condition:
            self._requested = True
            self._reason = normalized
            self._condition.notify_all()

    def _try_enter(self, name: str) -> bool:
        normalized = str(name).strip()
        if not normalized:
            raise ValueError("background mutation name must be non-empty")
        durable_blocked = _durable_gate_closed()
        with self._condition:
            if self._requested or durable_blocked:
                return False
            self._active[normalized] = self._active.get(normalized, 0) + 1
            return True

    def _leave(self, name: str) -> None:
        with self._condition:
            remaining = self._active.get(name, 0) - 1
            if remaining > 0:
                self._active[name] = remaining
            else:
                self._active.pop(name, None)
            self._condition.notify_all()

    def wait_for_quiescence(self, *, timeout_sec: float) -> bool:
        if timeout_sec < 0:
            raise ValueError("maintenance quiescence timeout must be non-negative")
        deadline = time.monotonic() + timeout_sec
        with self._condition:
            while self._active:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(timeout=remaining)
            return True

    def snapshot(self) -> QuiescenceSnapshot:
        durable_blocked = _durable_gate_closed()
        with self._condition:
            return QuiescenceSnapshot(
                requested=self._requested,
                durable_blocked=durable_blocked,
                reason=self._reason,
                active_units=tuple(sorted(self._active.items())),
            )

    @contextmanager
    def mutation_unit(self, name: str) -> Iterator[bool]:
        normalized = str(name).strip()
        admitted = self._try_enter(normalized)
        try:
            yield admitted
        finally:
            if admitted:
                self._leave(normalized)


_controller: MaintenanceQuiescenceController | None = None
_controller_lock = threading.Lock()


def get_quiescence_controller() -> MaintenanceQuiescenceController:
    global _controller
    with _controller_lock:
        if _controller is None:
            _controller = MaintenanceQuiescenceController()
        return _controller


@contextmanager
def background_mutation_unit(name: str) -> Iterator[bool]:
    """Admit and track one daemon-owned mutation unit, or yield ``False``."""
    with get_quiescence_controller().mutation_unit(name) as admitted:
        yield admitted


def reset_quiescence_controller_for_tests() -> None:
    global _controller
    with _controller_lock:
        _controller = None


__all__ = [
    "MaintenanceQuiescenceController",
    "QuiescenceSnapshot",
    "background_mutation_unit",
    "get_quiescence_controller",
    "reset_quiescence_controller_for_tests",
]
