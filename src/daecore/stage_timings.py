"""Content-free, exclusive stage durations for a tool call, file update or checkpoint.

The request passes its collector explicitly to its worker. A snapshot clips open
stages at reply/timeout, so late work cannot rewrite the reported observation.
Nested waits subtract from their enclosing stage; uninstrumented work is other.
A collector measures the stages it declares: a stage that belongs to the other
kind of work passes through unmeasured, so shared code can name its stage once.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock

STAGES = ('worker_wait', 'reader_wait', 'model_queue_wait', 'query_embedding',
          'search', 'reranking', 'reply', 'other')
# One file update, in the order the work happens. `open` opens the served index
# and checks it can hold the file's passages; `write` is the transaction that
# stores the file's passages and record; waiting for the embedder is separate
# from embedding.
FILE_UPDATE_STAGES = ('open', 'read', 'decode', 'structure', 'packing',
                      'model_queue_wait', 'embedding', 'write', 'other')
FILE_OPEN_DETAILS = ('bind_payloads', 'verify_contract')
CHECKPOINT_STAGES = ('copy', 'pages', 'database', 'digests', 'ledger', 'other')
_DECLARED = frozenset(STAGES + FILE_UPDATE_STAGES + FILE_OPEN_DETAILS + CHECKPOINT_STAGES)


@dataclass
class _Span:
    name: str
    started: float
    parent: int | None
    ended: float | None = None


class CallTimings:
    """One thread-safe collector, with no query, path, identity or model input."""

    def __init__(self, started: float, stages: tuple[str, ...] = STAGES):
        self.started = started
        self.stages = stages
        self._lock = Lock()
        self._spans: list[_Span] = []

    def begin(self, name: str, parent: int | None = None) -> int:
        if name not in self.stages:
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
        if name not in self.stages:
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
            totals = dict.fromkeys(self.stages, 0.)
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
    if timings is None or (name not in timings.stages and name in _DECLARED):
        yield
        return
    index = timings.begin(name, _PARENT.get())
    token = _PARENT.set(index)
    try:
        yield
    finally:
        timings.end(index)
        _PARENT.reset(token)


__all__ = ['CHECKPOINT_STAGES', 'CallTimings', 'FILE_OPEN_DETAILS', 'FILE_UPDATE_STAGES', 'STAGES',
           'bind_timings', 'current_timings', 'stage']
