"""RAM-aware ingest governor: shrink under pressure, no-op with headroom.

`IngestRamGovernor` throttles the embed forward-pass spike by resizing the
batch to keep system RAM under a soft cap on small machines. These
tests inject a scripted RAM% probe so the pressure behavior is deterministic and
the embedding model is never loaded; `sleep_s=0` keeps them fast.
"""
from __future__ import annotations

import sys
from unittest import mock

from daecore.retrieval.ingest_governor import IngestRamGovernor


def _const(pct):
    return lambda: float(pct)


class GovernorDisabledTests:
    def test_disabled_when_cap_out_of_range(self):
        for cap in (0, 100, -5, 150):
            g = IngestRamGovernor(64, cap_pct=cap, ram_pct_fn=_const(99), sleep_s=0)
            assert not g.enabled, f'cap={cap} must disable the governor'
            # Disabled -> always the full batch, never throttles, never raises.
            assert g.before_batch() == 64
            assert g.batch_size == 64

    def test_disabled_when_no_psutil(self):
        # No optional psutil library disables the default probe.
        with mock.patch.dict(sys.modules, {'psutil': None}):
            g = IngestRamGovernor(64, cap_pct=90, ram_pct_fn=None, sleep_s=0)
        assert not g.enabled
        assert g.before_batch() == 64


class GovernorThrottleTests:
    def test_shrinks_under_sustained_pressure(self):
        notes = []
        g = IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_const(95),
                               max_waits=3, sleep_s=0, note_fn=notes.append)
        assert g.enabled
        first = g.before_batch()
        assert first < 64, 'high RAM must shrink the batch below max'
        assert any('throttling' in n for n in notes), 'throttle must surface a live note'
        # Sustained pressure keeps shrinking toward the floor across calls.
        for _ in range(5):
            g.before_batch()
        assert g.batch_size == g.floor_batch

    def test_grows_back_with_headroom(self):
        g = IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_const(50), sleep_s=0)
        g.batch_size = 8  # pretend a prior spike shrank it
        grown = g.before_batch()
        assert grown > 8, 'ample headroom must let the batch grow back'
        assert grown <= 64

    def test_holds_in_hysteresis_band(self):
        # cap=90 -> shrink_at=90, grow_at=85; 87 is inside the hold band.
        g = IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_const(87), sleep_s=0)
        g.batch_size = 32
        assert g.before_batch() == 32, 'in-band RAM must neither shrink nor grow'

    def test_floor_is_respected_and_bounded(self):
        g = IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_const(99),
                               floor_batch=4, max_waits=2, sleep_s=0)
        for _ in range(10):
            bs = g.before_batch()  # must always return, never hang
            assert bs >= 4
        assert g.batch_size == 4

    def test_probe_exception_disables_not_crashes(self):
        def _boom():
            raise RuntimeError('probe failed')
        g = IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_boom, sleep_s=0)
        assert g.enabled
        assert g.before_batch() == 64  # falls through, no crash
        assert not g.enabled, 'a failing probe disables the governor'


class GovernorNoteTests:
    """The throttle status is pushed to a note sink (the live bar line), never
    printed — a raw print mid-bar injects a newline and freezes the bar."""

    def test_throttle_note_names_ram_and_batch(self):
        notes = []
        g = IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_const(95),
                               max_waits=1, sleep_s=0, note_fn=notes.append)
        g.before_batch()
        assert len(notes) == 1
        assert 'throttling' in notes[0]
        assert 'RAM 95%' in notes[0]
        assert f'batch {g.batch_size}' in notes[0]

    def test_headroom_clears_note(self):
        notes = []
        g = IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_const(50),
                               sleep_s=0, note_fn=notes.append)
        g.batch_size = 8  # pretend a prior spike shrank it
        g.before_batch()
        assert notes[-1] == '', 'headroom must clear the throttle note'

    def test_no_note_fn_is_safe(self):
        # Default note_fn=None: throttling must not raise without a sink wired.
        g = IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_const(99),
                               max_waits=2, sleep_s=0)
        assert g.before_batch() < 64  # throttles, no crash


class GovernorFreezeGuardTests:
    """The cap is a last-resort 100%-freeze guard, not a comfort margin: full
    batch (GPU saturated) below it, throttle only at/above it."""

    def test_default_cap_is_95_and_band_is_tight(self):
        g = IngestRamGovernor(64, ram_pct_fn=_const(50))  # no cap_pct -> default
        assert g.cap == 95.0
        assert g.shrink_at == 95.0     # throttle AT the cap, not 10 under
        assert g.grow_at == 90.0       # 5-pt hysteresis, not 20
        assert g.before_batch() == 64  # well below cap -> full batch

    def test_81_percent_runs_full_speed(self):
        # The reported stall: at 81% RAM the GPU must run full, not crawl.
        notes = []
        g = IngestRamGovernor(64, cap_pct=95, ram_pct_fn=_const(81),
                               sleep_s=0, note_fn=notes.append)
        g.batch_size = 8  # pretend a prior run had shrunk it
        assert g.before_batch() > 8, '81% < 95% must grow the batch back'
        assert all(n == '' for n in notes), 'no throttle note below the cap'

    def test_throttle_boundary_is_the_cap(self):
        just_under = IngestRamGovernor(64, cap_pct=95, ram_pct_fn=_const(94), sleep_s=0)
        just_under.batch_size = 32
        assert just_under.before_batch() == 32, '94% (<95) must not shrink'
        at_cap = IngestRamGovernor(64, cap_pct=95, ram_pct_fn=_const(96),
                                    max_waits=1, sleep_s=0)
        assert at_cap.before_batch() < 64, '96% (>=95) must shrink'

    def test_gc_not_re_run_once_pinned_at_floor(self):
        # The resident-bound crawl trap: a full-heap gc.collect every batch while
        # stuck at the floor is pure tax (it can't free live data). Only the
        # shrink steps may collect; once pinned at the floor, no more.
        g = IngestRamGovernor(64, cap_pct=95, ram_pct_fn=_const(99),
                               floor_batch=1, max_waits=1, sleep_s=0)
        with mock.patch('gc.collect') as gc_collect:
            while g.batch_size > g.floor_batch:   # drive down to the floor
                g.before_batch()
            calls_at_floor = gc_collect.call_count
            for _ in range(5):                    # spin at the floor
                g.before_batch()
            assert gc_collect.call_count == calls_at_floor, 'gc.collect must not re-run once pinned at the floor'
