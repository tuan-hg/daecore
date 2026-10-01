"""RAM-aware ingest governor: shrink/pace under pressure, no-op with headroom.

`_IngestRamGovernor` throttles the embed (batch resize) and classify (pace-only)
forward-pass spike to keep system RAM under a soft cap on small machines. These
tests inject a scripted RAM% probe so the pressure behavior is deterministic and
the embedding model is never loaded; `sleep_s=0` keeps them fast.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.retrieval import ingest_governor  # noqa: E402
from daecore.retrieval.ingest_governor import _IngestRamGovernor  # noqa: E402


def _const(pct):
    return lambda: float(pct)


def _scripted(seq):
    """Probe returning each value in `seq` in turn, holding the last forever."""
    values = [float(v) for v in seq]
    box = {'i': 0}

    def _fn():
        i = min(box['i'], len(values) - 1)
        box['i'] += 1
        return values[i]

    return _fn


class GovernorDisabledTests(unittest.TestCase):
    def test_disabled_when_cap_out_of_range(self):
        for cap in (0, 100, -5, 150):
            g = _IngestRamGovernor(64, cap_pct=cap, ram_pct_fn=_const(99), sleep_s=0)
            self.assertFalse(g.enabled, f'cap={cap} must disable the governor')
            # Disabled -> always the full batch, never throttles, never raises.
            self.assertEqual(g.before_batch(), 64)
            self.assertEqual(g.batch_size, 64)
            g.pace()

    def test_disabled_when_no_psutil(self):
        # ram_pct_fn=None falls to the real probe; simulate "psutil absent" by
        # making the default probe factory return None.
        with mock.patch.object(ingest_governor, '_default_ram_pct_fn', return_value=None):
            g = _IngestRamGovernor(64, cap_pct=90, ram_pct_fn=None, sleep_s=0)
        self.assertFalse(g.enabled)
        self.assertEqual(g.before_batch(), 64)
        g.pace()


class GovernorThrottleTests(unittest.TestCase):
    def test_shrinks_under_sustained_pressure(self):
        notes = []
        g = _IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_const(95),
                               max_waits=3, sleep_s=0, note_fn=notes.append)
        self.assertTrue(g.enabled)
        first = g.before_batch()
        self.assertLess(first, 64, 'high RAM must shrink the batch below max')
        self.assertTrue(any('throttling' in n for n in notes),
                        'throttle must surface a live note')
        # Sustained pressure keeps shrinking toward the floor across calls.
        for _ in range(5):
            g.before_batch()
        self.assertEqual(g.batch_size, g.floor_batch)

    def test_grows_back_with_headroom(self):
        g = _IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_const(50), sleep_s=0)
        g.batch_size = 8  # pretend a prior spike shrank it
        grown = g.before_batch()
        self.assertGreater(grown, 8, 'ample headroom must let the batch grow back')
        self.assertLessEqual(grown, 64)

    def test_holds_in_hysteresis_band(self):
        # cap=90 -> shrink_at=90, grow_at=85; 87 is inside the hold band.
        g = _IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_const(87), sleep_s=0)
        g.batch_size = 32
        self.assertEqual(g.before_batch(), 32, 'in-band RAM must neither shrink nor grow')

    def test_floor_is_respected_and_bounded(self):
        g = _IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_const(99),
                               floor_batch=4, max_waits=2, sleep_s=0)
        for _ in range(10):
            bs = g.before_batch()  # must always return, never hang
            self.assertGreaterEqual(bs, 4)
        self.assertEqual(g.batch_size, 4)

    def test_probe_exception_disables_not_crashes(self):
        def _boom():
            raise RuntimeError('probe failed')
        g = _IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_boom, sleep_s=0)
        self.assertTrue(g.enabled)
        self.assertEqual(g.before_batch(), 64)  # falls through, no crash
        self.assertFalse(g.enabled, 'a failing probe disables the governor')

    def test_pace_yields_then_returns(self):
        # Two pressured reads then relief: pace must loop-then-return, not hang.
        notes = []
        g = _IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_scripted([95, 95, 50]),
                               max_waits=5, sleep_s=0, note_fn=notes.append)
        g.pace()
        self.assertTrue(any('throttling' in n for n in notes))
        self.assertEqual(notes[-1], '', 'relief must clear the throttle note')
        self.assertTrue(g.enabled)

    def test_pace_does_not_resize(self):
        g = _IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_const(95),
                               max_waits=3, sleep_s=0)
        before = g.batch_size
        g.pace()
        self.assertEqual(g.batch_size, before, 'pace must never resize the batch')


class GovernorNoteTests(unittest.TestCase):
    """The throttle status is pushed to a note sink (the live bar line), never
    printed — a raw print mid-bar injects a newline and freezes the bar."""

    def test_throttle_note_names_ram_and_batch(self):
        notes = []
        g = _IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_const(95),
                               max_waits=1, sleep_s=0, note_fn=notes.append)
        g.before_batch()
        self.assertEqual(len(notes), 1)
        self.assertIn('throttling', notes[0])
        self.assertIn('RAM 95%', notes[0])
        self.assertIn(f'batch {g.batch_size}', notes[0])

    def test_headroom_clears_note(self):
        notes = []
        g = _IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_const(50),
                               sleep_s=0, note_fn=notes.append)
        g.batch_size = 8  # pretend a prior spike shrank it
        g.before_batch()
        self.assertEqual(notes[-1], '', 'headroom must clear the throttle note')

    def test_no_note_fn_is_safe(self):
        # Default note_fn=None: throttling must not raise without a sink wired.
        g = _IngestRamGovernor(64, cap_pct=90, ram_pct_fn=_const(99),
                               max_waits=2, sleep_s=0)
        self.assertLess(g.before_batch(), 64)  # throttles, no crash
        g.pace()


class GovernorFreezeGuardTests(unittest.TestCase):
    """The cap is a last-resort 100%-freeze guard, not a comfort margin: full
    batch (GPU saturated) below it, throttle only at/above it."""

    def test_default_cap_is_95_and_band_is_tight(self):
        g = _IngestRamGovernor(64, ram_pct_fn=_const(50))  # no cap_pct -> default
        self.assertEqual(g.cap, 95.0)
        self.assertEqual(g.shrink_at, 95.0)     # throttle AT the cap, not 10 under
        self.assertEqual(g.grow_at, 90.0)       # 5-pt hysteresis, not 20
        self.assertEqual(g.before_batch(), 64)  # well below cap -> full batch

    def test_81_percent_runs_full_speed(self):
        # The reported stall: at 81% RAM the GPU must run full, not crawl.
        notes = []
        g = _IngestRamGovernor(64, cap_pct=95, ram_pct_fn=_const(81),
                               sleep_s=0, note_fn=notes.append)
        g.batch_size = 8  # pretend a prior run had shrunk it
        self.assertGreater(g.before_batch(), 8, '81% < 95% must grow the batch back')
        self.assertTrue(all(n == '' for n in notes), 'no throttle note below the cap')

    def test_throttle_boundary_is_the_cap(self):
        just_under = _IngestRamGovernor(64, cap_pct=95, ram_pct_fn=_const(94), sleep_s=0)
        just_under.batch_size = 32
        self.assertEqual(just_under.before_batch(), 32, '94% (<95) must not shrink')
        at_cap = _IngestRamGovernor(64, cap_pct=95, ram_pct_fn=_const(96),
                                    max_waits=1, sleep_s=0)
        self.assertLess(at_cap.before_batch(), 64, '96% (>=95) must shrink')

    def test_gc_not_re_run_once_pinned_at_floor(self):
        # The resident-bound crawl trap: a full-heap gc.collect every batch while
        # stuck at the floor is pure tax (it can't free live data). Only the
        # shrink steps may collect; once pinned at the floor, no more.
        g = _IngestRamGovernor(64, cap_pct=95, ram_pct_fn=_const(99),
                               floor_batch=1, max_waits=1, sleep_s=0)
        with mock.patch('gc.collect') as gc_collect:
            while g.batch_size > g.floor_batch:   # drive down to the floor
                g.before_batch()
            calls_at_floor = gc_collect.call_count
            for _ in range(5):                    # spin at the floor
                g.before_batch()
            self.assertEqual(gc_collect.call_count, calls_at_floor,
                             'gc.collect must not re-run once pinned at the floor')

    def test_classification_collects_once_until_pressure_recedes(self):
        import gc

        pressure = [96.0]
        collections = []
        governor = _IngestRamGovernor(64, cap_pct=95, ram_pct_fn=lambda: pressure[0],
                                     max_waits=3, sleep_s=0)

        def observed(phase, info):
            if phase == 'stop' and info['generation'] == 2:
                collections.append(info['collected'])

        gc.callbacks.append(observed)
        try:
            for _ in range(5):
                governor.pace()
            self.assertEqual(len(collections), 1)
            pressure[0] = 94.0  # Minor fluctuation is not recovery.
            governor.pace()
            pressure[0] = 96.0
            governor.pace()
            self.assertEqual(len(collections), 1)
            pressure[0] = 80.0
            governor.pace()
            pressure[0] = 96.0
            governor.pace()
            self.assertEqual(len(collections), 2)
            self.assertEqual(governor.batch_size, 64)
        finally:
            gc.callbacks.remove(observed)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
