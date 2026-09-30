"""RAM-aware ingest throttling.

Reactive governor that sizes and paces the embed / classify segments of an
index build against a system-RAM soft cap, so a large ingest degrades to a
slow build instead of a frozen machine. Degrades to a no-op when psutil is
unavailable or the cap is out of range.

The default RAM probe resolves through `daecore.retrieval.indexer` at call
time, so a monkeypatched `indexer._default_ram_pct_fn` is honored.
"""
from __future__ import annotations

from daecore import envconf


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
    except Exception:  # noqa: BLE001 untriaged
        return 95.0


class _IngestRamGovernor:
    """Last-resort guard against an ingest-driven 100%-RAM freeze.

    Reactive governor for the embed (and, via ``pace``, classify) segments of the
    build. The cap (default 95%) is the slowdown threshold ITSELF, not a comfort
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
        from daecore.retrieval import indexer as _ix
        self.max_batch = max(1, int(max_batch))
        self.floor_batch = max(1, min(int(floor_batch), self.max_batch))
        self.batch_size = self.max_batch
        cap = cap_pct if cap_pct is not None else _ingest_ram_cap_pct()
        self._probe = ram_pct_fn if ram_pct_fn is not None else _ix._default_ram_pct_fn()
        self.cap = float(cap)
        self.enabled = bool(self._probe) and 0.0 < self.cap < 100.0
        # The cap IS the slowdown line (default 95%): throttle only at/above it,
        # full batch below. Grow back 5 pts under for hysteresis.
        self.shrink_at = self.cap
        self.grow_at = max(1.0, self.cap - 5.0)
        self._max_waits = max(1, int(max_waits))
        self._sleep_s = max(0.0, float(sleep_s))
        self._note_fn = note_fn
        self._classify_pressure = False

    def _safe_pct(self):
        try:
            return float(self._probe())
        except Exception:  # noqa: BLE001 — a flaky probe disables the governor, never crashes ingest
            return None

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

    def pace(self) -> None:
        """Pace-only throttle (no resize) for the classify pass: when RAM is in
        the danger band, briefly yield so a long classify run does not sustain
        pressure. No batch resize -> identical batch composition -> bit-identical
        facet stamps (reproducible index). Bounded by `max_waits`."""
        if not self.enabled:
            return
        import gc
        import time as _t
        for _ in range(self._max_waits):
            pct = self._safe_pct()
            if pct is None:
                self.enabled = False
                self._emit_note('')
                return
            if pct >= self.shrink_at:
                self._emit_note(f'throttling · RAM {pct:.0f}% · pacing classify')
                # With no resize, repeatedly collecting the same live heap
                # cannot release it. Try once per pressure episode; retain
                # the bounded yields and re-arm only after real headroom.
                if not self._classify_pressure:
                    gc.collect()
                    self._classify_pressure = True
                if self._sleep_s:
                    _t.sleep(self._sleep_s)
                continue
            if pct < self.grow_at:
                self._classify_pressure = False
            self._emit_note('')  # healthy RAM: clear any throttle notice
            return
