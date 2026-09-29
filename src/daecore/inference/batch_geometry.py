"""Batch geometry for accelerated sessions, planned against the live device budget.

An accelerated realization is qualified with a memory model — resident
session cost plus a marginal cost per row per padded token — and a time
reference. A session turns that model into concrete batch sizes from the
budget the device reports when the session is built, re-plans when the
budget itself moves (another process took or released memory), learns a
lower ceiling for a length bucket the moment the device refuses an
allocation, and treats a batch that ran far slower than its reference as
the silent overflow Windows produces instead of an error. Row counts are
therefore never a swept constant: the same graph runs sixteen rows on an
8 GB card with nothing else resident and four beside a resident reranker.
"""
from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass

from daecore.inference.device_memory import DeviceMemory

PAD_MULTIPLE = 32
_MIB = 1024 * 1024
_BUDGET_MOVE_FRACTION = 0.10
_SPILL_FACTOR = 6.0
# A warm batch is read as paged only when it exceeds its reference by the
# spill factor AND by this much wall time: scheduler jitter on a short batch
# is tens of milliseconds, paging on the batches large enough to page is
# seconds, and a mis-read halves a bucket for the session's life.
_SPILL_FLOOR_SECONDS = 0.25

_OUT_OF_MEMORY_MARKERS = (
    'out of memory',
    'not enough memory resources',
    '8007000e',
    'e_outofmemory',
    'failed to allocate memory',
    'cudaerrormemoryallocation',
    'cuda_error_out_of_memory',
    'cudnn_status_alloc_failed',
    'cublas_status_alloc_failed',
    'bad allocation',
    'vk_error_out_of_device_memory',
    'vk_error_out_of_host_memory',
)


@dataclass(frozen=True)
class RealizationGeometry:
    """The qualified batch envelope and memory model of one accelerated realization.

    ``floor_rows`` always fits the smallest host the realization is
    qualified for and is what a session plans with when the device budget
    cannot be read; ``max_rows`` is the qualified ceiling no budget may
    exceed, which also bounds how many distinct shapes DirectML compiles.
    ``bytes_per_row_token`` is the marginal device cost of one row of one
    padded token, measured at ``max_tokens`` where attention scratch is
    largest, so shorter rows are planned conservatively.
    """

    max_tokens: int
    floor_rows: int
    max_rows: int
    session_bytes: int
    bytes_per_row_token: int
    reference_ms_per_row: float
    headroom_fraction: float = 0.10
    headroom_floor_bytes: int = 512 * _MIB

    def __post_init__(self) -> None:
        if self.max_tokens <= 0 or self.floor_rows <= 0 or self.max_rows < self.floor_rows:
            raise ValueError('realization geometry rows and tokens must be positive with floor <= max')
        if self.session_bytes < 0 or self.bytes_per_row_token <= 0 or self.reference_ms_per_row <= 0:
            raise ValueError('realization geometry costs must be positive')

    def headroom(self, budget_bytes: int) -> int:
        return max(self.headroom_floor_bytes, int(budget_bytes * self.headroom_fraction))

    def batch_bytes(self, rows: int, padded_tokens: int) -> int:
        return rows * padded_tokens * self.bytes_per_row_token

    def expected_seconds(self, rows: int, padded_tokens: int) -> float:
        # Attention cost grows faster than linearly with length; a linear
        # scale is the conservative reference for shorter rows.
        return rows * self.reference_ms_per_row * (padded_tokens / self.max_tokens) / 1000.0


def padded_length(tokens: int, *, multiple: int = PAD_MULTIPLE) -> int:
    """The padded row length the tokenizer will produce for ``tokens``."""
    return max(multiple, int(math.ceil(max(1, tokens) / multiple)) * multiple)


def is_capacity_refusal(exc: BaseException) -> bool:
    """Whether allocation or admission refused this batch's memory demand."""
    from daecore.inference.execution import AcceleratorError

    if isinstance(exc, AcceleratorError):
        return exc.capacity_refused
    text = str(exc).casefold()
    return any(marker in text for marker in _OUT_OF_MEMORY_MARKERS)


class SessionGeometry:
    """The live batch plan of one accelerated session.

    Capacity is what the device leaves this session beyond its own resident
    cost and headroom, bounded by the OS budget for the serving process.
    Only this session's resident cost and completed batch high-water estimate
    receive reusable-arena credit; other sessions remain charged. Planned
    but unexecuted batches cannot claim memory. Another allocation moves the plan
    once capacity has moved by more than ten percent. A refused allocation
    halves the learned ceiling of its length bucket for the session's
    lifetime; a warm batch slower than six times its reference is treated
    the same way, since Windows pages an over-budget allocation instead of
    refusing it.
    """

    def __init__(
        self, geometry: RealizationGeometry, reading: DeviceMemory | None,
        *, session_resident: bool = False, unknown_rows: int | None = None,
    ) -> None:
        self.geometry = geometry
        self._unknown_rows = geometry.floor_rows if unknown_rows is None else unknown_rows
        if not 1 <= self._unknown_rows <= geometry.max_rows:
            raise ValueError('unknown-capacity rows must fit the realization')
        self._lock = threading.Lock()
        self._capacity_bytes: int | None = None
        self._sources: tuple[str, ...] = ()
        self._high_water_bytes = 0
        self._high_water_completed_at_ns = 0
        self._credited_high_water_bytes = 0
        self._session_resident = session_resident
        self._resident_since_ns = 0
        self._last_observation: int | None = None
        self._ceilings: dict[int, int] = {}
        # Rows per padded length are fixed once planned so a session presents
        # each input shape repeatedly: DirectML compiles kernels per shape,
        # and a plan that drifted with every batch would compile forever.
        self._planned_rows: dict[int, int] = {}
        self._seen_shapes: set[tuple[int, int]] = set()
        self._overflow_events = 0
        self.observe_budget(reading)

    @property
    def capacity_bytes(self) -> int | None:
        return self._capacity_bytes

    @property
    def overflow_events(self) -> int:
        return self._overflow_events

    def observe_budget(self, reading: DeviceMemory | None) -> bool:
        """Re-plan when measured capacity moves; missing evidence cannot erase learning.

        Fresh worker admission still rejects multi-row work when capacity is
        unknown. Its caller retries one row without changing shared ceilings.
        """
        if reading is None:
            return False
        geometry = self.geometry
        with self._lock:
            if self._last_observation is not None and reading.observed_at_ns <= self._last_observation:
                return False
            self._last_observation = reading.observed_at_ns
            if reading.observed_at_ns >= self._high_water_completed_at_ns:
                self._credited_high_water_bytes = self._high_water_bytes
            resident_observed = self._session_resident and reading.observed_at_ns >= self._resident_since_ns
            # Only DirectML retains working allocations between batches. CPU
            # scratch may be freed, and CUDA explicitly shrinks its arena.
            arena_credit = self._credited_high_water_bytes if reading.provider == 'DmlExecutionProvider' else 0
            capacity = reading.capacity_bytes(
                session_bytes=geometry.session_bytes,
                headroom_bytes=geometry.headroom(reading.total_bytes),
                own_bytes=(geometry.session_bytes + arena_credit) if resident_observed else 0,
            )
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
            self._session_resident = True
            self._resident_since_ns = time.perf_counter_ns()
            # A rebuilt session has no reusable arena or compiled shapes yet.
            # Keep learned safe ceilings, but never credit retired allocations.
            self._high_water_bytes = 0
            self._high_water_completed_at_ns = 0
            self._credited_high_water_bytes = 0
            self._capacity_bytes = None
            self._last_observation = None
            self._planned_rows.clear()
            self._seen_shapes.clear()

    def require_capacity(self, rows: int, padded_tokens: int, reading: DeviceMemory | None) -> None:
        """Final admission uses a current observation, not the planner's cached row choice.

        Unknown memory permits a conservative attempt. The native worker owns
        this check immediately before Run, including its retained arena credit.
        """
        from daecore.inference.execution import AcceleratorError

        if reading is None:
            if rows > 1:
                raise AcceleratorError('gpu_capacity_unknown', operation='batch admission')
            return
        with self._lock:
            geometry = self.geometry
            credit = (self._high_water_bytes if reading.provider == 'DmlExecutionProvider'
                      and reading.observed_at_ns >= self._high_water_completed_at_ns else 0)
            resident = self._session_resident and reading.observed_at_ns >= self._resident_since_ns
            capacity = reading.capacity_bytes(
                session_bytes=geometry.session_bytes, headroom_bytes=geometry.headroom(reading.total_bytes),
                own_bytes=geometry.session_bytes + credit if resident else 0,
            )
            required = geometry.batch_bytes(rows, padded_tokens)
            if capacity is None and rows > 1:
                raise AcceleratorError('gpu_capacity_unknown', provider=reading.provider,
                                       operation='batch admission')
            if capacity is not None and capacity < required:
                raise AcceleratorError(
                    'gpu_memory_insufficient', provider=reading.provider, operation='batch admission',
                    detail=f'Available batch budget: {capacity} bytes; estimated batch requirement: {required} bytes.',
                )

    def note_completed_batch(self, rows: int, padded_tokens: int) -> None:
        """Credit only memory attributable to work this session actually ran."""
        with self._lock:
            batch_bytes = self.geometry.batch_bytes(rows, padded_tokens)
            if batch_bytes > self._high_water_bytes:
                self._high_water_bytes = batch_bytes
                self._high_water_completed_at_ns = time.perf_counter_ns()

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
        return geometry.session_bytes + max(self._capacity_bytes, one_row)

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

        Returns the new ceiling, or ``None`` when a single row already
        overflowed — that is not a geometry problem but a provider fault.
        """
        tokens = max(PAD_MULTIPLE, int(padded_tokens))
        with self._lock:
            self._overflow_events += 1
            if rows <= 1:
                return None
            ceiling = max(1, rows // 2)
            current = self._ceilings.get(tokens)
            self._ceilings[tokens] = ceiling if current is None else min(current, ceiling)
            return self._ceilings[tokens]

    def retry_rows(self, exc: BaseException, rows: int, padded_tokens: int) -> int | None:
        """Bound this retry; only an actual allocation refusal changes learned ceilings.

        Missing telemetry and measured external pressure are current admission
        facts, not evidence that the session's qualified geometry is wrong.
        """
        from daecore.inference.execution import AcceleratorError

        if isinstance(exc, AcceleratorError):
            if exc.code == 'gpu_capacity_unknown':
                return 1 if rows > 1 else None
            if exc.code == 'gpu_memory_insufficient':
                return max(1, rows // 2) if rows > 1 else None
        return self.note_overflow(rows, padded_tokens) if is_capacity_refusal(exc) else None

    def ran_like_overflow(self, rows: int, padded_tokens: int, seconds: float) -> bool:
        """Whether a completed batch ran like paged overflow.

        The first run of an input shape is never judged: DirectML compiles
        that shape's kernels on first use, which costs seconds and looks
        exactly like paging. Only a shape the session has already run warm
        can be slow for memory reasons.
        """
        shape = (int(rows), max(PAD_MULTIPLE, int(padded_tokens)))
        with self._lock:
            if shape not in self._seen_shapes:
                self._seen_shapes.add(shape)
                return False
        expected = self.geometry.expected_seconds(rows, padded_tokens)
        return rows > 1 and seconds > max(
            expected * _SPILL_FACTOR, expected + _SPILL_FLOOR_SECONDS,
        )

    def snapshot(self) -> dict:
        with self._lock:
            return {
                'capacity_bytes': self._capacity_bytes,
                'memory_limit_bytes': self._memory_limit_locked(),
                'sources': list(self._sources),
                'learned_ceilings': dict(self._ceilings),
                'overflow_events': self._overflow_events,
            }


def plan_batches(
    token_lengths: Sequence[int],
    *,
    rows_for,
    pad_multiple: int = PAD_MULTIPLE,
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
        padded = padded_length(token_lengths[order[position]], multiple=pad_multiple)
        rows = max(1, int(rows_for(padded)))
        groups.append(order[position:position + rows])
        position += rows
    return groups


__all__ = [
    'PAD_MULTIPLE',
    'RealizationGeometry',
    'SessionGeometry',
    'is_capacity_refusal',
    'padded_length',
    'plan_batches',
]
