"""Content-free, exclusive stage durations for one tool call.

The request passes its collector explicitly to its worker. A snapshot clips open
stages at reply/timeout, so late work cannot rewrite the reported observation.
Nested waits subtract from their enclosing stage; uninstrumented work is other.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock

STAGES = ('worker_wait', 'reader_wait', 'model_queue_wait', 'query_embedding',
          'search', 'reranking', 'reply', 'other')


@dataclass
class _Span:
    name: str
    started: float
    parent: int | None
    ended: float | None = None


class CallTimings:
    """One thread-safe collector, with no query, path, identity or model input."""

    def __init__(self, started: float):
        self.started = started
        self._lock = Lock()
        self._spans: list[_Span] = []

    def begin(self, name: str, parent: int | None = None) -> int:
        if name not in STAGES:
            raise ValueError('unknown timing stage')
        with self._lock:
            self._spans.append(_Span(name, time.perf_counter(), parent))
            return len(self._spans) - 1

    def end(self, index: int) -> None:
        with self._lock:
            if self._spans[index].ended is None:
                self._spans[index].ended = time.perf_counter()

    def add_elapsed(self, name: str, seconds: float) -> None:
        """Charge a worker-reported wait inside the caller's current stage."""
        if name not in STAGES:
            raise ValueError('unknown timing stage')
        ended = time.perf_counter()
        with self._lock:
            self._spans.append(_Span(name, ended - seconds, _PARENT.get(), ended))

    def snapshot(self, ended: float) -> dict[str, float]:
        with self._lock:
            spans = list(self._spans)
            durations = [max(0., min(span.ended if span.ended is not None else ended, ended)
                                - max(span.started, self.started)) for span in spans]
            exclusive = durations.copy()
            totals = dict.fromkeys(STAGES, 0.)
            accounted = 0.
            for index, span in enumerate(spans):
                if span.parent is None:
                    accounted += durations[index]
                else:
                    exclusive[span.parent] -= durations[index]
            for span, seconds in zip(spans, exclusive, strict=True):
                totals[span.name] += max(0., seconds)
            totals['other'] += max(0., ended - self.started - accounted)
            return {name + '_ms': seconds * 1000 for name, seconds in totals.items()}


_CURRENT: ContextVar[CallTimings | None] = ContextVar('call_timings', default=None)
_PARENT: ContextVar[int | None] = ContextVar('timing_parent', default=None)


def current_timings() -> CallTimings | None:
    return _CURRENT.get()


@contextmanager
def bind_timings(timings: CallTimings | None):
    token, parent = _CURRENT.set(timings), _PARENT.set(None)
    try:
        yield
    finally:
        _PARENT.reset(parent)
        _CURRENT.reset(token)


@contextmanager
def stage(name: str):
    """Measure a synchronous phase or decorate a non-generator function."""
    timings = current_timings()
    if timings is None:
        yield
        return
    index = timings.begin(name, _PARENT.get())
    token = _PARENT.set(index)
    try:
        yield
    finally:
        timings.end(index)
        _PARENT.reset(token)


__all__ = ['CallTimings', 'STAGES', 'bind_timings', 'current_timings', 'stage']
