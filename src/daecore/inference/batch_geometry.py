"""Batch geometry for accelerated sessions, planned against the live device budget.

An accelerated realization is qualified with a memory model — resident
footprint measured by the executor plus a marginal cost per row per padded token — and a time
reference. A session turns that model into concrete batch sizes from the
budget the device reports when the session is built, re-plans when the
budget itself moves (another process took or released memory), learns a
lower ceiling for a length bucket the moment the device refuses an
allocation, and treats a batch that ran far slower than its reference as
the silent overflow Windows produces instead of an error. A lowered ceiling
grows back by cautious trials once the pressure that lowered it is gone.
Row counts are therefore never a swept constant: the same graph runs
sixteen rows on an 8 GB card with nothing else resident and four beside a
resident reranker.
"""
from __future__ import annotations

import math
import statistics
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from daecore.inference.execution import request_budget, wait_for_memory
from daecore.inference.failures import is_capacity_refusal
from daecore.inference.memory_budget import Capacity

PAD_MULTIPLE = 32
BACKGROUND_HOLD_TARGET_SECONDS = 0.1
_BUDGET_MOVE_FRACTION = 0.10
_SPILL_FACTOR = 6.0
# A warm batch is read as paged only when it exceeds its reference by the
# spill factor AND by this much wall time: scheduler jitter on a short batch
# is tens of milliseconds, paging on the batches large enough to page is
# seconds, and a mis-read halves a bucket for the session's life.
_SPILL_FLOOR_SECONDS = 0.25
# Warm batches whose pace a session keeps: enough that one slow batch, such as
# one beside another model's work, does not set the price of the next search.
_PACE_SAMPLES = 8
# Regrowth of a lowered ceiling, chosen from measured jitter on the
# qualification machine (see the execution record of the model-recovery plan):
# judged completions at the ceiling before a trial, the quiet time after any
# ceiling change before one, and the wait after a failed trial, which doubles
# for each consecutive failure up to its cap.
REGROWTH_SUCCESSES = 3
REGROWTH_INTERVAL_SECONDS = 60.0
FAILED_TRIAL_BACKOFF_SECONDS = 240.0
FAILED_TRIAL_BACKOFF_CAP_SECONDS = 1800.0

@dataclass(frozen=True)
class RealizationGeometry:
    """The qualified batch envelope and memory model of one accelerated realization.

    ``floor_rows`` records the qualified reference geometry; unknown capacity
    always plans one row. ``max_rows`` is the qualified ceiling no budget may
    exceed, which also bounds how many distinct shapes Vulkan compiles.
    ``bytes_per_row_token`` is the marginal device cost of one row of one
    padded token, measured at ``max_tokens`` where attention scratch is
    largest, so shorter rows are planned conservatively.
    """

    max_tokens: int
    floor_rows: int
    max_rows: int
    bytes_per_row_token: int
    reference_ms_per_row: float

    def __post_init__(self) -> None:
        if self.max_tokens <= 0 or self.floor_rows <= 0 or self.max_rows < self.floor_rows:
            raise ValueError('realization geometry rows and tokens must be positive with floor <= max')
        if self.bytes_per_row_token <= 0 or self.reference_ms_per_row <= 0:
            raise ValueError('realization geometry costs must be positive')

    def batch_bytes(self, rows: int, padded_tokens: int) -> int:
        return rows * padded_tokens * self.bytes_per_row_token

    def expected_seconds(self, rows: int, padded_tokens: int) -> float:
        # Attention cost grows faster than linearly with length; a linear
        # scale is the conservative reference for shorter rows.
        return rows * self.reference_ms_per_row * (padded_tokens / self.max_tokens) / 1000.0


def padded_length(tokens: int, *, multiple: int = PAD_MULTIPLE) -> int:
    """The padded row length the tokenizer will produce for ``tokens``."""
    return max(multiple, int(math.ceil(max(1, tokens) / multiple)) * multiple)


class SessionGeometry:
    """The live batch plan of one accelerated session.

    Capacity comes from the shared admission owner, after all live Daecore
    allocations and the external-use peak. Geometry adds no resident-size
    estimate or reserve. Another allocation moves the plan
    once capacity has moved by more than ten percent. A refused allocation
    halves the learned ceiling of its length bucket for the session's
    lifetime; a warm batch slower than six times its reference is treated
    the same way, since Windows pages an over-budget allocation instead of
    refusing it.

    A lowered ceiling grows back by trials. After enough judged completions
    at the ceiling, with measured room and no ceiling change for an interval,
    the ceiling is raised to at most twice itself; the trial is proven by the
    next judged completion at that size, and a refusal or paged run restores
    the last proven ceiling and waits longer before another trial, so a
    bucket held down by the session's own allocation cap costs at most one
    refused batch per wait until a new session. Measured pressure and unknown
    capacity withdraw an open trial without counting against it.
    """

    def __init__(
        self, geometry: RealizationGeometry, reading: Capacity | None, *, clock=time.monotonic,
    ) -> None:
        self.geometry = geometry
        self._clock = clock
        self._unknown_rows = 1
        if not 1 <= self._unknown_rows <= geometry.max_rows:
            raise ValueError('unknown-capacity rows must fit the realization')
        self._lock = threading.Lock()
        self._capacity_bytes: int | None = None
        # Whether the latest reading measured capacity: planning keeps the last
        # known figure, but only a fresh measurement may open an upward trial.
        self._capacity_measured = False
        self._resident_bytes = 0
        self._sources: tuple[str, ...] = ()
        self._last_observation: int | None = None
        self._ceilings: dict[int, int] = {}
        # Rows per padded length are fixed once planned so a session presents
        # each input shape repeatedly: Vulkan compiles kernels per shape,
        # and a plan that drifted with every batch would compile forever.
        self._planned_rows: dict[int, int] = {}
        self._seen_shapes: set[tuple[int, int]] = set()
        # How much slower than the reference recent warm batches ran, newest last.
        self._paces: deque[float] = deque(maxlen=_PACE_SAMPLES)
        self._overflow_events = 0
        self._hold_costs: dict[int, float] = {}
        self._hold_rows: dict[int, int] = {}
        self._hold_samples = 0
        self._hold_overruns = 0
        # Regrowth, per padded length: judged completions at the ceiling since it
        # last changed, no trial before a time, consecutive failed trials, and
        # the proven ceiling under an open trial.
        self._proven: dict[int, int] = {}
        self._trial_after: dict[int, float] = {}
        self._failed_trials: dict[int, int] = {}
        self._safe: dict[int, int] = {}
        self.observe_budget(reading)

    @property
    def capacity_bytes(self) -> int | None:
        return self._capacity_bytes

    @property
    def overflow_events(self) -> int:
        return self._overflow_events

    def observe_budget(self, reading: Capacity | None) -> bool:
        """Re-plan when measured capacity moves; missing evidence cannot erase learning.

        Fresh worker admission still rejects multi-row work when capacity is
        unknown. Its caller retries one row without changing shared ceilings.
        """
        if reading is None:
            return False
        with self._lock:
            if self._last_observation is not None and reading.observed_at_ns <= self._last_observation:
                return False
            self._last_observation = reading.observed_at_ns
            self._resident_bytes = reading.resident_bytes
            capacity = reading.available_bytes
            self._capacity_measured = capacity is not None
            if capacity is None:
                return False
            previous = self._capacity_bytes
            self._sources = tuple(reading.sources)
            if previous is not None and abs(capacity - previous) <= previous * _BUDGET_MOVE_FRACTION:
                return False
            self._capacity_bytes = capacity
            self._planned_rows.clear()
            return True

    def session_started(self) -> None:
        """Record construction before requesting a fresh worker/device reading."""
        with self._lock:
            # Keep learned safe ceilings; the rebuilt session has cold shapes,
            # proves nothing yet and has its own allocation cap.
            self._capacity_bytes = None
            self._capacity_measured = False
            self._last_observation = None
            self._planned_rows.clear()
            self._seen_shapes.clear()
            self._hold_costs.clear()
            self._hold_rows.clear()
            self._hold_samples = self._hold_overruns = 0
            self._ceilings.update(self._safe)
            self._safe.clear()
            self._proven.clear()
            self._failed_trials.clear()

    def require_capacity(self, rows: int, padded_tokens: int, reading: Capacity | None) -> None:
        """Final admission uses a current observation, not the planner's cached row choice.

        Unknown memory permits a conservative attempt. The native worker owns
        this check immediately before Run, including its retained arena credit.
        """
        from daecore.inference.failures import AcceleratorError

        if reading is None:
            if rows > 1:
                raise AcceleratorError('gpu_capacity_unknown', operation='batch admission')
            return
        reading.admit(self.geometry.batch_bytes(rows, padded_tokens), rows=rows)

    def memory_limit_bytes(self) -> int | None:
        """The hard device allocation cap for this session, when capacity is known.

        Handing this to a runtime that can enforce it turns the silent
        overflow into a refused allocation the plan can react to. The cap
        never sits below the session plus one row at the realization's token
        ceiling: a contended device that leaves less than that still gets to
        try a single row, and the device — not an arena starved by its own
        cap — says whether the row fits.
        """
        with self._lock:
            return self._memory_limit_locked()

    def _memory_limit_locked(self) -> int | None:
        if self._capacity_bytes is None:
            return None
        geometry = self.geometry
        one_row = geometry.batch_bytes(1, geometry.max_tokens)
        return self._resident_bytes + max(self._capacity_bytes, one_row)

    def rows_for(self, padded_tokens: int) -> int:
        geometry = self.geometry
        tokens = max(PAD_MULTIPLE, int(padded_tokens))
        with self._lock:
            rows = self._planned_rows.get(tokens)
            if rows is None:
                if self._capacity_bytes is None:
                    rows = self._unknown_rows
                else:
                    rows = self._capacity_bytes // geometry.batch_bytes(1, tokens)
                    rows = max(1, min(geometry.max_rows, rows))
                self._planned_rows[tokens] = rows
            ceiling = self._ceilings.get(tokens)
            if ceiling is not None:
                rows = min(rows, ceiling)
            rows = max(1, rows)
            return rows

    def note_overflow(self, rows: int, padded_tokens: int) -> int | None:
        """Halve the ceiling of ``padded_tokens`` after a refused or paged batch.

        A batch above the proven ceiling was a trial: that ceiling stands and
        the next trial waits longer. Returns the new ceiling, or ``None`` when
        a single row already overflowed — that is not a geometry problem but
        a provider fault.
        """
        tokens = max(PAD_MULTIPLE, int(padded_tokens))
        with self._lock:
            self._overflow_events += 1
            self._proven[tokens] = 0
            safe = self._safe.pop(tokens, None)
            if safe is not None:
                self._ceilings[tokens] = safe
                if rows > safe:
                    failures = self._failed_trials.get(tokens, 0) + 1
                    self._failed_trials[tokens] = failures
                    self._trial_after[tokens] = self._clock() + min(
                        FAILED_TRIAL_BACKOFF_CAP_SECONDS, FAILED_TRIAL_BACKOFF_SECONDS * 2 ** (failures - 1))
                    return safe
            self._trial_after[tokens] = self._clock() + REGROWTH_INTERVAL_SECONDS
            if rows <= 1:
                return None
            ceiling = max(1, rows // 2)
            current = self._ceilings.get(tokens)
            self._ceilings[tokens] = ceiling if current is None else min(current, ceiling)
            return self._ceilings[tokens]

    def batch_rows(self, padded_tokens: int) -> int:
        """Apply the learned background time limit inside the memory ceiling."""
        rows = self.rows_for(padded_tokens)
        if request_budget() is not None:
            return rows
        tokens = max(PAD_MULTIPLE, int(padded_tokens))
        with self._lock:
            return min(rows, self._hold_rows.get(tokens, 1))

    def observe_hold(self, rows, padded_tokens, seconds) -> None:
        """Learn only completed holds; queue time and missing release proof cannot size work."""
        if (type(rows) is not int or rows < 1 or type(padded_tokens) is not int
                or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0):
            return
        tokens = max(PAD_MULTIPLE, padded_tokens)
        cost = seconds / rows
        with self._lock:
            previous = self._hold_costs.get(tokens, cost)
            # React immediately to a slower hold, recover gradually after cold work.
            estimate = max(cost, (previous + cost) / 2)
            self._hold_costs[tokens] = estimate
            target = max(1, int(BACKGROUND_HOLD_TARGET_SECONDS * 0.8 / estimate))
            growth = max(rows, self._hold_rows.get(tokens, 1)) * 2
            self._hold_rows[tokens] = min(self.geometry.max_rows, growth, target)
            self._hold_samples += 1
            self._hold_overruns += seconds > BACKGROUND_HOLD_TARGET_SECONDS

    def retry_rows(self, exc: BaseException, rows: int, padded_tokens: int) -> int | None:
        """Bound this retry; only an actual allocation refusal changes learned ceilings.

        Missing telemetry and measured external pressure are current admission
        facts, not evidence that the session's qualified geometry is wrong;
        they withdraw an open trial and hold growth while they last.
        """
        from daecore.inference.failures import AcceleratorError

        if isinstance(exc, AcceleratorError) and exc.code in {'gpu_capacity_unknown', 'gpu_memory_insufficient'}:
            self._hold_growth(rows, padded_tokens)
            if exc.code == 'gpu_capacity_unknown':
                return 1 if rows > 1 else None
            if rows > 1:
                return max(1, rows // 2)
            # Measured shortage at one row may be transient: wait a bounded
            # step, then admission measures again.
            return 1 if wait_for_memory() else None
        return self.note_overflow(rows, padded_tokens) if is_capacity_refusal(exc) else None

    def _hold_growth(self, rows: int, padded_tokens: int) -> None:
        tokens = max(PAD_MULTIPLE, int(padded_tokens))
        with self._lock:
            self._proven[tokens] = 0
            safe = self._safe.get(tokens)
            if safe is not None and rows > safe:
                self._ceilings[tokens] = self._safe.pop(tokens)
            self._trial_after[tokens] = max(self._trial_after.get(tokens, 0.0),
                                            self._clock() + REGROWTH_INTERVAL_SECONDS)

    def observe_completed(self, rows: int, padded_tokens: int, seconds: float) -> bool:
        """Judge a completed batch; True when it ran like paged overflow, which lowers its ceiling.

        The first run of an input shape is never judged: Vulkan compiles
        that shape's kernels on first use, which costs seconds and looks
        exactly like paging. Only a shape the session has already run warm
        can be slow for memory reasons, and only such a judged completion
        counts toward growing a lowered ceiling back.
        """
        rows, tokens = int(rows), max(PAD_MULTIPLE, int(padded_tokens))
        with self._lock:
            if (rows, tokens) not in self._seen_shapes:
                self._seen_shapes.add((rows, tokens))
                return False
        expected = self.geometry.expected_seconds(rows, tokens)
        if rows > 1 and seconds > max(expected * _SPILL_FACTOR, expected + _SPILL_FLOOR_SECONDS):
            self.note_overflow(rows, tokens)
            return True
        with self._lock:
            if expected > 0:
                self._paces.append(seconds / expected)
            self._credit(rows, tokens)
        return False

    def measured_pace(self) -> float | None:
        """How much slower than the reference this session's recent warm batches ran, at the median; None
        before any. A paged batch, which lowers its ceiling instead, never counts."""
        with self._lock:
            return statistics.median(self._paces) if self._paces else None

    def _credit(self, rows: int, tokens: int) -> None:
        ceiling = self._ceilings.get(tokens)
        if ceiling is None or rows < ceiling:
            return
        now = self._clock()
        if self._safe.pop(tokens, None) is not None:
            # The trial size ran warm without paging: it is the proven ceiling now.
            self._failed_trials.pop(tokens, None)
            self._proven[tokens] = 0
            self._trial_after[tokens] = now + REGROWTH_INTERVAL_SECONDS
            return
        self._proven[tokens] = proven = self._proven.get(tokens, 0) + 1
        if (proven < REGROWTH_SUCCESSES or now < self._trial_after.get(tokens, 0.0) or self._capacity_bytes is None
                or not self._capacity_measured):
            return
        room = self._capacity_bytes // self.geometry.batch_bytes(1, tokens)
        trial = min(2 * ceiling, self.geometry.max_rows, room)
        if trial > ceiling:
            self._safe[tokens], self._ceilings[tokens] = ceiling, trial

    def snapshot(self) -> dict:
        with self._lock:
            return {
                'capacity_bytes': self._capacity_bytes,
                'memory_limit_bytes': self._memory_limit_locked(),
                'sources': list(self._sources),
                'learned_ceilings': dict(self._ceilings),
                'ceiling_trials': dict(self._safe),
                'overflow_events': self._overflow_events,
                'background_hold_target_ms': BACKGROUND_HOLD_TARGET_SECONDS * 1000,
                'background_hold_samples': self._hold_samples,
                'background_hold_overruns': self._hold_overruns,
                'background_rows': dict(self._hold_rows),
            }


def plan_batches(
    token_lengths: Sequence[int],
    *,
    rows_for,
) -> list[list[int]]:
    """Group row indexes, longest first, so each group fits its padded length.

    ``rows_for(padded_tokens)`` answers how many rows of that padded length
    may share one batch. Groups are formed over the length-sorted order the
    caller already uses for padding efficiency, so every row in a group is
    no longer than the row that sized it.
    """
    order = sorted(range(len(token_lengths)), key=lambda index: token_lengths[index], reverse=True)
    groups: list[list[int]] = []
    position = 0
    while position < len(order):
        padded = padded_length(token_lengths[order[position]], multiple=PAD_MULTIPLE)
        rows = max(1, int(rows_for(padded)))
        groups.append(order[position:position + rows])
        position += rows
    return groups


__all__ = [
    'PAD_MULTIPLE',
    'RealizationGeometry',
    'SessionGeometry',
    'padded_length',
    'plan_batches',
]
