"""Resource limits for document packing and embedding.

Document readers share a CPU and memory ceiling. The embedder's existing
emergency RAM guard acts independently on model batches.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial

from daecore import envconf
from daecore.chunking.counter import CompositeTotalTokenCounter, DocumentCounter
from daecore.cpu_capacity import available_cpu_count
from daecore.inference.passage_geometry import document_tokenizer_digests
from daecore.input_budget import charge
from daecore.retrieval.resource_budget import ram_reserve_bytes


def _default_ram_pct_fn():
    """System-wide used-RAM percent probe (psutil), or None when psutil is
    absent. System-wide (not process RSS) because the cap protects the whole
    machine -- other processes' usage counts toward the danger the user fears."""
    try:
        import psutil
    except Exception:  # noqa: BLE001 — psutil optional; governor degrades to no-op
        return None
    return lambda: psutil.virtual_memory().percent


def _ingest_ram_cap_pct() -> float:
    try:
        return float(envconf.get('DAECORE_INGEST_MAX_RAM_PCT'))
    except ValueError:
        return 95.0


class IngestRamGovernor:
    """Last-resort guard against an ingest-driven 100%-RAM freeze.

    Reactive governor for the embed segment of the build. The cap (default 95%) is the slowdown threshold ITSELF, not a comfort
    margin: BELOW it the build runs at full batch so the GPU stays fully utilized
    at normal speed; only at/above it does the batch shrink to claw back headroom
    before the machine hits the 100% wall. The batch grows back once usage falls 5
    points under the cap (hysteresis, no flapping). The 5-point gap between the
    cap and 100% is the in-flight spike buffer -- intentionally narrow so the
    common case is full-speed, not a wide always-on throttle.

    What it bounds: the transient forward-pass activation spike. What it does NOT
    bound: the resident O(N) baseline (`all_chunks` content + the accumulating
    `new_emb` vectors), which is live data no governor can reclaim. If the resident
    set alone exceeds the cap it stays throttled at the floor -- a deliberate crawl
    (slow beats a frozen machine), and `gc.collect()` is skipped there because it
    cannot free live data anyway (the resident-bound trap). Batch-shrink, not
    gc/sleep, is the real lever; the sleep is only a brief yield. Forward progress
    is guaranteed by a bounded wait count, never by waiting for RAM to recede.

    Disabled (full batch, no waits, ~zero overhead) when psutil is unavailable, no
    probe is wired, or the cap is outside (0, 100). GPU embedding spikes VRAM,
    invisible to system-RAM%, so the governor is a near-no-op on the GPU path.
    """

    def __init__(
        self, max_batch: int, *, cap_pct: float | None = None,
        ram_pct_fn=None, floor_batch: int = 1, max_waits: int = 3,
        sleep_s: float = 0.5, note_fn=None,
    ):
        self.max_batch = max(1, int(max_batch))
        self.floor_batch = max(1, min(int(floor_batch), self.max_batch))
        self.batch_size = self.max_batch
        cap = cap_pct if cap_pct is not None else _ingest_ram_cap_pct()
        self._probe = ram_pct_fn if ram_pct_fn is not None else _default_ram_pct_fn()
        self.cap = float(cap)
        self.enabled = bool(self._probe) and 0.0 < self.cap < 100.0
        # The cap IS the slowdown line (default 95%): throttle only at/above it,
        # full batch below. Grow back 5 pts under for hysteresis.
        self.shrink_at = self.cap
        self.grow_at = max(1.0, self.cap - 5.0)
        self._room_for_preparation = True
        self._max_waits = max(1, int(max_waits))
        self._sleep_s = max(0.0, float(sleep_s))
        self._note_fn = note_fn

    def _safe_pct(self):
        try:
            used = float(self._probe())
        except Exception:  # noqa: BLE001 — a flaky probe disables the governor, never crashes ingest
            used = None
        self._room_for_preparation = used is not None and 0 <= used < self.grow_at
        return used

    def can_prepare_next(self) -> bool:
        """Pause extra reads immediately. Resume after two good samples, including batch checks."""
        if not self.enabled or self.batch_size < self.max_batch:
            return False
        # A single dip below the recovery line should not restart a worker
        # while usage hovers around the limit. Never change the batch here.
        had_room = self._room_for_preparation
        self._safe_pct()
        return had_room and self._room_for_preparation

    def _emit_note(self, text: str) -> None:
        """Push the live throttle status to the progress bar's note sink (shown
        in place on the SAME bar line). A raw print here would inject a newline
        mid-bar and freeze it; the sink updates the existing line instead. Empty
        text clears the note (healthy RAM). Never raises into ingest."""
        if self._note_fn is None:
            return
        try:
            self._note_fn(text)
        except Exception:  # noqa: BLE001 — a note sink must never break ingest
            pass

    def before_batch(self) -> int:
        """Size + pace the NEXT embed batch from current system RAM. Shrinks (and
        briefly yields) while in the danger band, grows back with headroom, holds
        otherwise. Bounded by `max_waits` so it always makes forward progress."""
        if not self.enabled:
            return self.batch_size
        import gc
        import time as _t
        for _ in range(self._max_waits):
            pct = self._safe_pct()
            if pct is None:
                self.enabled = False
                self._emit_note('')
                return self.batch_size
            if pct >= self.shrink_at:
                shrank = self.batch_size > self.floor_batch
                if shrank:
                    self.batch_size = max(self.floor_batch, self.batch_size // 2)
                self._emit_note(f'throttling · RAM {pct:.0f}% · batch {self.batch_size}')
                # gc only just after batch headroom is shed — at the floor the
                # remaining pressure is live data gc can't reclaim, so a full-heap
                # collection every batch is pure tax (the resident-bound crawl).
                if shrank:
                    gc.collect()
                if self._sleep_s:
                    _t.sleep(self._sleep_s)
                if self.batch_size <= self.floor_batch:
                    return self.batch_size  # at floor: can't shrink more, proceed
                continue
            if pct < self.grow_at and self.batch_size < self.max_batch:
                self.batch_size = min(self.max_batch, self.batch_size * 2)
            self._emit_note('')  # healthy RAM: clear any throttle notice
            return self.batch_size
        return self.batch_size


_MIB = 1 << 20
_FILE_YIELD_SECONDS = 0.25
_QUIET_SECONDS = 0.15


class WorkerLimit:
    """Samples belong to the process. A temporary request never changes its memory ceiling."""

    def __init__(self):
        self.width = None
        self.sampled = float('-inf')
        self.low = self.high = 0

    def current(self) -> int:
        now = time.monotonic()
        if now - self.sampled >= 1:
            try:
                import psutil

                memory = psutil.virtual_memory()
                total, available = int(memory.total), int(memory.available)
                cpus = available_cpu_count()
                reserve = ram_reserve_bytes()
            except Exception:  # noqa: BLE001 - unavailable machine readings select one worker
                self.update(now, 1, 0, 0, 0)
            else:
                self.update(now, cpus, total, available, reserve)
        return self.width

    def update(self, now: float, cpus: int, total: int, available: int, reserve: int) -> None:
        """Shrink promptly but grow just one step at a time after sustained headroom."""
        if now - self.sampled > 2.5:
            self.high = self.low = 0
        self.sampled = now
        ceiling = 1 if cpus < 4 else 2 if cpus < 8 else 4
        headroom = max(reserve, min(2048 * _MIB, max(512 * _MIB, total // 16)))
        spare = available - headroom
        target = min(ceiling, 1 if spare < 512 * _MIB else 2 if spare < 1024 * _MIB else 4)
        if self.width is None or total <= 0 or spare < 0 or ceiling < self.width:
            self.width = 1 if total <= 0 else target
            self.high = self.low = 0
            return
        self.low = self.low + 1 if target < self.width else 0
        roomy = spare >= (512 * self.width + 256) * _MIB
        self.high = self.high + 1 if target > self.width and roomy else 0
        if self.low >= 3 or self.high >= 30:
            self.width = target if self.low else self.width * 2
            self.low = self.high = 0


def _count(encoders, rows):
    results = []
    for index, text in rows:
        # The batch calls release the GIL. Keeping just one encoding at a time bounds temporary storage.
        total = 0
        for encode in encoders:
            item, = encode([text], add_special_tokens=True)
            total = max(total, len(item))
        results.append((index, total))
    return results


class DocumentWorkers:
    """One caller plus at most three helpers. Only document counts enter this lock."""

    def __init__(self):
        self._turn = threading.Lock()
        self._limit = WorkerLimit()
        self._pool = None
        self._width = 1
        self.quiet_seconds: Callable[[float], float] | None = None

    def _resize(self, width):
        if self._pool is not None and width != self._width:
            self._pool.shutdown()
            self._pool = None
        self._width = width

    def _totals(self, encoders, width, texts):
        size = min(width, len(texts))
        if size == 1 or sum(map(len, texts)) < 256:
            return [value for _, value in _count(encoders, enumerate(texts))]

        # Start with the longest strings and give each to the least loaded thread.
        parts = [[] for _ in range(size)]
        loads = [0] * size
        for index, text in sorted(enumerate(texts), key=lambda pair: -len(pair[1])):
            lane = loads.index(min(loads))
            parts[lane].append((index, text))
            loads[lane] += len(text) + 16
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=width - 1, thread_name_prefix='document-count')
        pending = []
        totals = [0] * len(texts)
        try:
            for part in parts[1:]:
                pending.append(self._pool.submit(_count, encoders, part))
            for i, value in _count(encoders, parts[0]):
                totals[i] = value
            for future in pending:
                for i, value in future.result():
                    totals[i] = value
        except BaseException:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None
            raise
        return totals

    @contextmanager
    def for_file(self, counter):
        """Use only verified readers. All waits and helper work spend the original file deadline."""
        if type(counter) is not CompositeTotalTokenCounter:
            yield counter
            return
        encoders = counter.document_encoders(document_tokenizer_digests())
        if not encoders:
            yield counter
            return
        methods = tuple(e.encode_batch_fast for e in encoders)
        remaining = _FILE_YIELD_SECONDS

        @contextmanager
        def turn():
            nonlocal remaining
            charge()
            quiet = self.quiet_seconds
            # Wait outside the worker lock. Recheck after admission in case another request arrived.
            if quiet is not None and remaining > 0 and quiet(0) == 0:
                start = time.monotonic()
                quiet(remaining)
                remaining -= time.monotonic() - start
            with self._turn:
                self._resize(self._limit.current())
                width = 1 if quiet is not None and quiet(0) < _QUIET_SECONDS else self._width
                charge()
                yield partial(self._totals, methods, width)
                charge()

        scoped = DocumentCounter(counter, turn)
        try:
            yield scoped
        finally:
            scoped.clear()


DOCUMENT_WORKERS = DocumentWorkers()
