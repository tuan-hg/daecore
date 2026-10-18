"""Property tests for the durable scheduler's fire/skip boundary.

The existing scheduler tests cover specific overdue/recent/idle cases by
example. This pins the underlying invariant over arbitrary timings: a task
fires from ``replay_overdue`` iff ``(now - last_run) >= interval`` (or it
has never run), and a second replay at the same ``now`` never double-fires.
Lock parse-robustness and concurrency are already example-covered in
test_daemon_lock*.py / test_daemon_scheduler.py, so those tiers are skipped
here.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_PROFILE = settings(max_examples=50, deadline=2000)

_BASE = 1_000_000.0  # arbitrary fixed epoch base for deterministic timings


@pytest.mark.property
class SchedulerIntervalInvariantTests(unittest.TestCase):
    """replay_overdue fires exactly on the (now - last_run) >= interval boundary."""

    def setUp(self) -> None:
        # Scheduler state writes are control-plane mutations; run each
        # example under the registered scheduler policy like production.
        from contextlib import ExitStack

        from daecore.operations.contract import Initiator
        from daecore.operations.registry import (
            BACKGROUND_ENTRYPOINT_OPERATION_TYPES,
        )
        from daecore.operations.runtime import operation_scope

        stack = ExitStack()
        stack.enter_context(operation_scope(
            BACKGROUND_ENTRYPOINT_OPERATION_TYPES['daemon-scheduler'],
            initiator=Initiator.SCHEDULER,
        ))
        self.addCleanup(stack.close)

    def _scheduler(self):
        from daecore.daemon.scheduler import Scheduler
        d = Path(tempfile.mkdtemp(prefix='daecore-sched-prop-'))
        return Scheduler(d / 'state.json'), d

    @_PROFILE
    @given(
        interval=st.floats(min_value=1.0, max_value=10_000.0),
        elapsed=st.floats(min_value=0.0, max_value=20_000.0),
    )
    def test_fires_iff_interval_elapsed(self, interval: float, elapsed: float) -> None:
        sched, d = self._scheduler()
        try:
            # Anchor last_run at 0.0 so ``now - last_run`` is exactly
            # ``elapsed`` (IEEE: x - 0.0 == x). Anchoring at a large epoch
            # instead would inject float-cancellation noise at the boundary
            # and make the >= comparison disagree with this assertion.
            sched.register('task', interval, lambda: None)
            self.assertEqual(sched.replay_overdue(now=0.0), ['task'])
            fired = sched.replay_overdue(now=elapsed)
            # The boundary is inclusive (>=) in production.
            self.assertEqual('task' in fired, elapsed >= interval)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    @_PROFILE
    @given(interval=st.floats(min_value=1.0, max_value=10_000.0))
    def test_never_run_task_always_fires(self, interval: float) -> None:
        sched, d = self._scheduler()
        try:
            # No prior replay: a task that has never fired in any prior daemon
            # lifecycle is guaranteed-overdue regardless of interval.
            sched.register('task', interval, lambda: None)
            self.assertIn('task', sched.replay_overdue(now=_BASE))
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_inclusive_boundary_fires_at_exact_interval(self) -> None:
        # Explicit elapsed == interval case: random float pairs almost never
        # hit exact equality, so this pins the inclusive (>=) boundary and
        # kills a >=→> mutation that the property test would let survive.
        sched, d = self._scheduler()
        try:
            sched.register('task', 5.0, lambda: None)
            self.assertEqual(sched.replay_overdue(now=0.0), ['task'])
            self.assertIn('task', sched.replay_overdue(now=5.0))
        finally:
            shutil.rmtree(d, ignore_errors=True)

    @_PROFILE
    @given(interval=st.floats(min_value=1.0, max_value=10_000.0))
    def test_second_replay_at_same_now_does_not_double_fire(self, interval: float) -> None:
        sched, d = self._scheduler()
        try:
            sched.register('task', interval, lambda: None)
            first = sched.replay_overdue(now=_BASE)
            second = sched.replay_overdue(now=_BASE)
            # First fires (never-run); the recorded last_run == now makes the
            # immediate re-replay see (now - last_run) == 0 < interval.
            self.assertIn('task', first)
            self.assertEqual(second, [])
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
