"""Content-free rolling windows the health snapshot summarizes.

Bounded process windows: the last 1,000 MCP calls by tool and outcome,
the last 1,000 recall calls by served state and stage timing, the last 1,000
reranker attempts for the degradation objective, the last 1,000 memory writes
by host runtime and where their model came from, 1,000 background native hold
durations by provider and operation, 1,000 store lease holds by operation,
faults from the last 24 hours by kind, and the searches that ran out of time in a row. Entries carry codes, counts, durations and host runtime names
only; no query, result text, record identity or path enters a window.
"""
from __future__ import annotations

import time
from collections import Counter, deque
from collections.abc import Mapping
from math import ceil
from threading import Lock

from daecore import read_posture

WINDOW = 1000
FAULT_WINDOW_SECONDS = 24 * 3600


def _percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, min(len(ordered) - 1, ceil(fraction * len(ordered)) - 1))], 1)


def _summarize(entries, capacity, *, groups=('outcome',), duration='duration_ms'):
    durations = [entry[duration] for entry in entries if isinstance(entry.get(duration), int | float)]
    return {
        'window': capacity, 'count': len(entries),
        **{'by_' + group: dict(sorted(Counter(str(entry.get(group)) for entry in entries).items()))
           for group in groups},
        'p50_ms': _percentile(durations, 0.5), 'p95_ms': _percentile(durations, 0.95),
    }


class RollingWindow:
    """The last ``capacity`` content-free records of one kind."""

    def __init__(self, capacity=WINDOW):
        self._lock = Lock()
        self._entries = deque(maxlen=capacity)
        self.capacity = capacity

    def record(self, **fields):
        if read_posture.active():
            return
        with self._lock:
            self._entries.append({'at': time.time(), **fields})

    def snapshot(self, *, group='outcome', duration='duration_ms'):
        return _summarize(self.entries(), self.capacity, groups=(group,), duration=duration)

    def entries(self):
        with self._lock:
            return list(self._entries)

class FaultWindow:
    """Up to 1,000 faults in the last 24 hours, with an explicit coverage flag."""

    def __init__(self, seconds=FAULT_WINDOW_SECONDS):
        self._lock = Lock()
        self._entries = deque(maxlen=WINDOW)
        self.seconds = seconds
        self._evicted_at = None

    def record(self, kind: str):
        if read_posture.active():
            return
        with self._lock:
            if len(self._entries) == self._entries.maxlen:
                at = self._entries[0][0]
                self._evicted_at = max(at, self._evicted_at) if self._evicted_at is not None else at
            self._entries.append((time.time(), str(kind)))

    def snapshot(self):
        cutoff = time.time() - self.seconds
        with self._lock:
            recent = [(at, kind) for at, kind in self._entries if at >= cutoff]
            complete = self._evicted_at is None or self._evicted_at < cutoff
        return {'window_seconds': self.seconds, 'count': len(recent),
                'by_kind': dict(sorted(Counter(kind for _, kind in recent).items())),
                'last_at': max((at for at, _ in recent), default=None),
                'capacity': self._entries.maxlen, 'complete': complete}


class TimeoutStreak:
    """The searches that ran out of time since the last one that answered in time, each with when it did and the
    step that used most of its time; only the last half hour counts."""

    seconds = 30 * 60

    def __init__(self):
        self._lock = Lock()
        self._entries = deque(maxlen=WINDOW)

    def record(self, stage: str | None):
        """Add one timeout and return the run it ends, read together so no other call's change comes between."""
        with self._lock:
            self._entries.append((time.time(), stage))
            return self._recent()

    def clear(self):
        with self._lock:
            self._entries.clear()

    def recent(self):
        with self._lock:
            return self._recent()

    def _recent(self):
        cutoff = time.time() - self.seconds
        return [(at, stage) for at, stage in self._entries if at >= cutoff]


# Agent recall, its cursor pages included, and the search command's searches alike. Two in a row make a repeating
# timeout, which retrying does not fix.
SEARCH_TIMEOUTS = TimeoutStreak()
# Each measured step of a search, as the people who read a timeout are told it.
_SEARCH_STEPS = {
    'worker_wait': 'waiting for a free search worker',
    'admission': 'waiting to be allowed to start',
    'store_wait': 'waiting for the memory store',
    'reader_wait': 'waiting to read the memory store',
    'model_queue_wait': 'waiting for a model',
    'query_embedding': 'embedding the query',
    'search': 'searching the index',
    'reranking': 'reranking',
    'reply': 'preparing the reply',
}
# Time that no step explains: the tool's own unnamed work, and what passed outside it.
_UNNAMED = ('work_ms', 'other_ms')
MCP_CALLS = RollingWindow()
BACKGROUND_MODEL_HOLDS = RollingWindow()
RECALLS = RollingWindow()
RERANK_ATTEMPTS = RollingWindow()
WRITE_ATTRIBUTIONS = RollingWindow()
FAULTS = FaultWindow()
STORE_LEASE_HOLDS = RollingWindow()


def record_mcp_call(tool: str, outcome: str, duration_ms: float, *, stages: dict | None = None) -> None:
    from daecore.stage_timings import STAGES

    MCP_CALLS.record(tool=tool, outcome=outcome, duration_ms=round(duration_ms, 1),
                     **{'stage_' + name + '_ms': round(stages[name + '_ms'], 1)
                        for name in STAGES if stages is not None and name + '_ms' in stages})


def record_search_timeout(stages: dict | None) -> dict:
    """One search that ran out of time, by the measured step that used most of its time (none when unnamed
    work took longer than every measured step); returns the run as this record left it."""
    times = stage_times(stages)
    timed = {name: times.get(name + '_ms', 0.0) for name in _SEARCH_STEPS}
    slowest = max(timed, key=timed.get)
    unnamed = sum(times.get(name, 0.0) for name in _UNNAMED)
    return _timeout_run(SEARCH_TIMEOUTS.record(slowest if timed[slowest] > unnamed else None))


def record_search_answered() -> None:
    """A search answered in time, so the timeouts before it no longer repeat."""
    SEARCH_TIMEOUTS.clear()


def search_timeouts() -> dict:
    """The searches that ran out of time in a row in the last half hour: how many, whether they repeat, and for
    the last one when it ended and the step that used most of its time (``None`` when unmeasured)."""
    return _timeout_run(SEARCH_TIMEOUTS.recent())


def _timeout_run(recent) -> dict:
    if not recent:
        return {'count': 0, 'repeating': False}
    at, stage = recent[-1]
    return {'count': len(recent), 'repeating': len(recent) >= 2, 'last_at': at, 'stage': stage}


def search_timeouts_block(block) -> dict | None:
    """A search-timeouts block a service reported, or ``None`` when it does not have the shape this reads."""
    if not isinstance(block, Mapping):
        return None
    count, stage, at = (block.get(key) for key in ('count', 'stage', 'last_at'))
    readable = (type(count) is int and count >= 0, type(block.get('repeating')) is bool,
                stage is None or isinstance(stage, str), at is None or type(at) in {int, float})
    return dict(block) if all(readable) else None


def describe_search_timeouts(window: dict) -> str:
    """Repeating search timeouts in plain words, for each place that reports them."""
    step = _SEARCH_STEPS.get(window.get('stage'))
    return (f"{window['count']} searches in a row ran out of time in the last 30 minutes"
            + (f", the last spending most of its time {step}" if step else ''))


def record_background_model_hold(provider: str, operation: str, seconds: float | None, *, outcome: str) -> None:
    try:
        BACKGROUND_MODEL_HOLDS.record(provider=provider, operation=operation, outcome=outcome,
                                     duration_ms=None if seconds is None else round(seconds * 1000, 1))
    except Exception:  # noqa: BLE001 - telemetry cannot change a model operation's result
        pass


def record_store_lease_hold(operation: str, seconds: float) -> None:
    try:
        STORE_LEASE_HOLDS.record(operation=operation, duration_ms=round(seconds * 1000, 1))
    except Exception:  # noqa: BLE001 - telemetry cannot change a write's result
        pass


def record_write_attribution(client: str, source: str) -> None:
    """One memory write: its host runtime and where its model came from."""
    WRITE_ATTRIBUTIONS.record(client=client, source=source)


def _attribution_window() -> dict:
    by_client: dict[str, Counter] = {}
    entries = WRITE_ATTRIBUTIONS.entries()
    for entry in entries:
        by_client.setdefault(str(entry['client']), Counter())[str(entry['source'])] += 1
    return {'window': WRITE_ATTRIBUTIONS.capacity, 'count': len(entries),
            'by_client': {client: dict(sorted(sources.items())) for client, sources in sorted(by_client.items())}}


def stage_times(stages: dict | None) -> dict[str, float]:
    """The search's stage timings (``*_ms`` only) among ``stages``, rounded as a log row keeps them."""
    return {name: round(value, 1) for name, value in (stages or {}).items()
            if name.endswith('_ms') and isinstance(value, int | float) and not isinstance(value, bool)}


def record_recall(*, state: str, selection: str, depth: int, duration_ms: float, stages: dict | None = None) -> None:
    """One composed recall: the state its search produced, selection status, depth, and stage timings
    (``*_ms`` only). It describes the search, not delivery: the call window says how its reply ended."""
    RECALLS.record(state=state, selection=selection, depth=int(depth), duration_ms=round(duration_ms, 1),
                   **{f'stage_{name}': value for name, value in stage_times(stages).items()})


# Reranks a slow device cut short to answer in time: the model served what the
# time allowed, so the window counts them, but never as degraded attempts.
SPEED_LIMITED_RERANKS = frozenset({'partial', 'rerank_time_limited'})


def record_rerank_attempt(outcome: str, duration_ms: float | None = None, *, provider_fault: bool = True) -> None:
    RERANK_ATTEMPTS.record(outcome=outcome, duration_ms=None if duration_ms is None else round(duration_ms, 1))
    if provider_fault and outcome not in {'served', 'cached'}:
        FAULTS.record('rerank:' + outcome)


def rerank_degraded_count(snapshot: dict) -> int:
    """Attempts the reranker failed to serve; an over-long query is refused before it counts, and a rerank a
    slow device cut short to answer in time is reduced coverage, not a failure."""
    by_outcome = snapshot.get('by_outcome') or {}
    excluded = sum(int(count) for outcome, count in by_outcome.items()
                   if outcome in {'served', 'cached', *SPEED_LIMITED_RERANKS})
    return int(snapshot.get('count', 0)) - excluded


def _stage_percentiles(entries):
    """p50/p95 per recorded stage over the recall window."""
    stages = {}
    for entry in entries:
        for key, value in entry.items():
            if key.startswith('stage_') and isinstance(value, int | float):
                stages.setdefault(key[len('stage_'):-3], []).append(value)
    return {name: {'p50_ms': _percentile(values, 0.5), 'p95_ms': _percentile(values, 0.95)}
            for name, values in sorted(stages.items())}


def _background_holds():
    entries = BACKGROUND_MODEL_HOLDS.entries()
    summary = _summarize(entries, BACKGROUND_MODEL_HOLDS.capacity, groups=('provider', 'operation', 'outcome'))
    summary['unmeasured'] = sum(row['duration_ms'] is None for row in entries)
    summary['by_execution'] = {}
    for provider, operation in sorted({(row['provider'], row['operation']) for row in entries}):
        rows = [row for row in entries if (row['provider'], row['operation']) == (provider, operation)]
        summary['by_execution'].setdefault(provider, {})[operation] = {
            **_summarize(rows, BACKGROUND_MODEL_HOLDS.capacity),
            'max_ms': max((row['duration_ms'] for row in rows if row['duration_ms'] is not None), default=None),
            'unmeasured': sum(row['duration_ms'] is None for row in rows),
        }
    return summary


def _lease_holds():
    entries = STORE_LEASE_HOLDS.entries()
    longest: dict[str, float] = {}
    for row in entries:
        longest[row['operation']] = max(longest.get(row['operation'], 0.0), row['duration_ms'])
    return {**_summarize(entries, STORE_LEASE_HOLDS.capacity, groups=('operation',)),
            'longest_ms': dict(sorted(longest.items()))}


def health_windows() -> dict:
    """The call windows as health reports them: counts, codes and timings only.

    Faults are a separate snapshot (``FAULTS.snapshot()``) beside the windows.
    """
    call_entries = MCP_CALLS.entries()
    calls = _summarize(call_entries, MCP_CALLS.capacity, groups=('tool', 'outcome'))
    calls['stages_by_tool'] = {tool: _stage_percentiles([row for row in call_entries if row['tool'] == tool])
                               for tool in sorted({row['tool'] for row in call_entries})}
    recalls = RECALLS.entries()
    reranks = RERANK_ATTEMPTS.snapshot()
    degraded = rerank_degraded_count(reranks)
    return {
        'mcp_calls': calls,
        'recalls': {**_summarize(recalls, RECALLS.capacity, groups=('state', 'selection')),
                    'stages': _stage_percentiles(recalls)},
        'rerank_attempts': {**reranks, 'degraded': degraded,
                            'objective': {'max_degraded_per_window': 1, 'breached': degraded > 1}},
        'write_attribution': _attribution_window(),
        'background_model_holds': _background_holds(),
        'store_lease_holds': _lease_holds(),
    }


__all__ = ['FAULTS', 'MCP_CALLS', 'RECALLS', 'RERANK_ATTEMPTS', 'SEARCH_TIMEOUTS', 'SPEED_LIMITED_RERANKS',
           'WRITE_ATTRIBUTIONS', 'FaultWindow', 'RollingWindow', 'TimeoutStreak', 'describe_search_timeouts',
           'health_windows', 'record_mcp_call', 'record_recall', 'record_rerank_attempt', 'record_search_answered',
           'record_search_timeout', 'record_write_attribution', 'rerank_degraded_count', 'search_timeouts',
           'stage_times']
