"""Forget orchestration tests."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _at(hour: int = 12, minute: int = 0, second: int = 0):
    return datetime(2026, 5, 27, hour, minute, second, tzinfo=UTC)


class ForgetSchedulerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        self._master = b'\xf2' * 32
        self._cur = [_at()]

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _clock(self):
        return self._cur[0]

    def _build(self, *, executor=None, keychain_reauth=None, recovery_window_days=30):
        from daecore.archon.decisions import DecisionLog
        from daecore.archon.forget import ForgetScheduler
        from daecore.storage.meta_store import open_meta_store
        meta = open_meta_store(self._tmp, self._master)
        log = DecisionLog(meta)
        scheduler = ForgetScheduler(
            decision_log=log,
            executor=executor or (lambda req: {'snapshot_id': f'snap-{req.forget_id}'}),
            keychain_reauth=keychain_reauth,
            recovery_window_days=recovery_window_days,
            clock=self._clock,
        )
        return scheduler, meta

    # ------------------------------------------------------------------
    # Enqueue + delay
    # ------------------------------------------------------------------

    def test_operator_enqueue_pending_with_24h_delay(self) -> None:
        from daecore.archon.forget import ForgetStatus, ForgetTrigger
        scheduler, meta = self._build()
        try:
            req = scheduler.enqueue_operator_forget(
                scope={'kind': 'scope', 'value': 'temp'},
                rationale='operator cleanup',
            )
            self.assertEqual(req.status, ForgetStatus.PENDING)
            self.assertEqual(req.trigger, ForgetTrigger.OPERATOR)
            self.assertEqual(req.execute_at - req.requested_at, timedelta(hours=24))
        finally:
            meta.close()

    def test_autonomous_enqueue_records_trigger(self) -> None:
        from daecore.archon.forget import ForgetTrigger
        scheduler, meta = self._build()
        try:
            req = scheduler.enqueue_autonomous(
                scope={'kind': 'memory_id', 'value': 'mem_xxx'},
                rationale='cross-project leak detection',
            )
            self.assertEqual(req.trigger, ForgetTrigger.AUTONOMOUS)
            self.assertEqual(req.rationale, 'cross-project leak detection')
        finally:
            meta.close()

    def test_autonomous_requires_rationale(self) -> None:
        scheduler, meta = self._build()
        try:
            with self.assertRaises(ValueError):
                scheduler.enqueue_autonomous(scope={'kind': 'memory_id', 'value': 'x'}, rationale='')
        finally:
            meta.close()

    # ------------------------------------------------------------------
    # Cancellation
    # ------------------------------------------------------------------

    def test_cancel_within_delay_window(self) -> None:
        from daecore.archon.forget import ForgetStatus
        scheduler, meta = self._build()
        try:
            req = scheduler.enqueue_operator_forget(scope={'kind': 'scope', 'value': 'x'})
            cancelled = scheduler.cancel(req.forget_id, reason='changed my mind')
            self.assertEqual(cancelled.status, ForgetStatus.CANCELLED)
            self.assertEqual(cancelled.cancel_reason, 'changed my mind')
        finally:
            meta.close()

    def test_cancel_after_execution_refused(self) -> None:
        from daecore.archon.forget import ForgetSchedulerError
        scheduler, meta = self._build()
        try:
            req = scheduler.enqueue_operator_forget(scope={'kind': 'scope', 'value': 'x'})
            # Advance to execute_at and tick.
            self._cur[0] = req.execute_at + timedelta(seconds=1)
            scheduler.tick()
            with self.assertRaises(ForgetSchedulerError):
                scheduler.cancel(req.forget_id)
        finally:
            meta.close()

    # ------------------------------------------------------------------
    # Tick — executor invocation + snapshot
    # ------------------------------------------------------------------

    def test_tick_executes_due_forgets(self) -> None:
        from daecore.archon.forget import ForgetStatus
        executed_ids: list = []
        def executor(req):
            executed_ids.append(req.forget_id)
            return {'snapshot_id': f'snap-{req.forget_id}'}
        scheduler, meta = self._build(executor=executor)
        try:
            req = scheduler.enqueue_operator_forget(scope={'kind': 'scope', 'value': 'x'})
            self._cur[0] = req.execute_at + timedelta(seconds=1)
            executed = scheduler.tick()
            self.assertEqual(len(executed), 1)
            self.assertEqual(executed[0].status, ForgetStatus.EXECUTED)
            self.assertEqual(executed[0].snapshot_id, f'snap-{req.forget_id}')
            self.assertEqual(executed_ids, [req.forget_id])
        finally:
            meta.close()

    def test_tick_skips_undue_forgets(self) -> None:
        scheduler, meta = self._build()
        try:
            scheduler.enqueue_operator_forget(scope={'kind': 'scope', 'value': 'x'})
            # Advance only 1h (less than the 24h delay).
            self._cur[0] = _at() + timedelta(hours=1)
            executed = scheduler.tick()
            self.assertEqual(executed, [])
        finally:
            meta.close()

    def test_tick_executor_exception_keeps_pending(self) -> None:
        from daecore.archon.forget import ForgetStatus
        scheduler, meta = self._build(executor=lambda r: (_ for _ in ()).throw(RuntimeError('boom')))
        try:
            req = scheduler.enqueue_operator_forget(scope={'kind': 'scope', 'value': 'x'})
            self._cur[0] = req.execute_at + timedelta(seconds=1)
            executed = scheduler.tick()
            self.assertEqual(executed, [])
            self.assertEqual(scheduler.get(req.forget_id).status, ForgetStatus.PENDING)
        finally:
            meta.close()

    def test_all_scope_requires_keychain_reauth(self) -> None:
        """An `--all` forget cannot execute when keychain reauth fails."""
        from daecore.archon.forget import ForgetStatus
        scheduler, meta = self._build(keychain_reauth=lambda: False)
        try:
            req = scheduler.enqueue_operator_forget(scope={'kind': 'all'})
            self._cur[0] = req.execute_at + timedelta(seconds=1)
            executed = scheduler.tick()
            self.assertEqual(executed, [])
            # Still pending — keychain re-auth refused.
            self.assertEqual(scheduler.get(req.forget_id).status, ForgetStatus.PENDING)
        finally:
            meta.close()

    def test_all_scope_passes_reauth_then_executes(self) -> None:
        from daecore.archon.forget import ForgetStatus
        scheduler, meta = self._build(keychain_reauth=lambda: True)
        try:
            req = scheduler.enqueue_operator_forget(scope={'kind': 'all'})
            self._cur[0] = req.execute_at + timedelta(seconds=1)
            executed = scheduler.tick()
            self.assertEqual(len(executed), 1)
            self.assertEqual(scheduler.get(req.forget_id).status, ForgetStatus.EXECUTED)
        finally:
            meta.close()

    # ------------------------------------------------------------------
    # Recovery window + aging
    # ------------------------------------------------------------------

    def test_recoverable_within_window(self) -> None:
        scheduler, meta = self._build(recovery_window_days=30)
        try:
            req = scheduler.enqueue_operator_forget(scope={'kind': 'scope', 'value': 'x'})
            self._cur[0] = req.execute_at + timedelta(seconds=1)
            scheduler.tick()
            # 10 days after execution → still recoverable.
            self._cur[0] = req.execute_at + timedelta(days=10)
            recoverable = scheduler.list_recoverable()
            self.assertEqual(len(recoverable), 1)
        finally:
            meta.close()

    def test_recovery_window_expired(self) -> None:
        scheduler, meta = self._build(recovery_window_days=30)
        try:
            req = scheduler.enqueue_operator_forget(scope={'kind': 'scope', 'value': 'x'})
            self._cur[0] = req.execute_at + timedelta(seconds=1)
            scheduler.tick()
            # 31 days after execution → window expired.
            self._cur[0] = req.execute_at + timedelta(days=31)
            recoverable = scheduler.list_recoverable()
            self.assertEqual(recoverable, [])
        finally:
            meta.close()

    def test_aging_snapshots_listed(self) -> None:
        scheduler, meta = self._build(recovery_window_days=30)
        try:
            req = scheduler.enqueue_operator_forget(scope={'kind': 'scope', 'value': 'x'})
            self._cur[0] = req.execute_at + timedelta(seconds=1)
            scheduler.tick()
            # 25 days after execution → >80% of 30-day window.
            self._cur[0] = req.execute_at + timedelta(days=25)
            aging = scheduler.list_aging_snapshots()
            self.assertEqual(len(aging), 1)
        finally:
            meta.close()


class ForgetSchedulerRestartReplayTests(unittest.TestCase):
    """A daemon restart must not drop pending forgets on the floor.

    Reconstruct ``_requests`` from the durable audit log so pending
    requests remain executable + cancellable across process death.
    """

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        self._master = b'\xf4' * 32
        self._cur = [_at()]

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _clock(self):
        return self._cur[0]

    def _build_scheduler(self, *, meta, executor=None):
        from daecore.archon.decisions import DecisionLog
        from daecore.archon.forget import ForgetScheduler
        log = DecisionLog(meta)
        return ForgetScheduler(
            decision_log=log,
            executor=executor or (lambda req: {'snapshot_id': f'snap-{req.forget_id}'}),
            clock=self._clock,
        )

    def test_pending_forgets_survive_restart(self) -> None:
        from daecore.archon.forget import ForgetStatus
        from daecore.storage.meta_store import open_meta_store
        # Daemon run 1: enqueue 2 pending forgets.
        meta = open_meta_store(self._tmp, self._master)
        try:
            scheduler = self._build_scheduler(meta=meta)
            r1 = scheduler.enqueue_operator_forget(
                scope={'kind': 'scope', 'value': 'temp-1'},
                rationale='cleanup-1',
            )
            r2 = scheduler.enqueue_operator_forget(
                scope={'kind': 'scope', 'value': 'temp-2'},
                rationale='cleanup-2',
            )
            self.assertEqual(len(scheduler.list_pending()), 2)
        finally:
            meta.close()
        # Daemon restart: fresh meta + fresh scheduler.
        meta2 = open_meta_store(self._tmp, self._master)
        try:
            scheduler2 = self._build_scheduler(meta=meta2)
            self.assertEqual(len(scheduler2.list_pending()), 0)
            count = scheduler2.rebuild_from_audit_log()
            self.assertEqual(count, 2)
            pending = scheduler2.list_pending()
            self.assertEqual(len(pending), 2)
            ids = {r.forget_id for r in pending}
            self.assertEqual(ids, {r1.forget_id, r2.forget_id})
            for r in pending:
                self.assertEqual(r.status, ForgetStatus.PENDING)
        finally:
            meta2.close()

    def test_cancelled_state_survives_restart(self) -> None:
        from daecore.archon.forget import ForgetStatus
        from daecore.storage.meta_store import open_meta_store
        meta = open_meta_store(self._tmp, self._master)
        try:
            scheduler = self._build_scheduler(meta=meta)
            r1 = scheduler.enqueue_operator_forget(
                scope={'kind': 'scope', 'value': 'temp'}, rationale='x',
            )
            scheduler.cancel(r1.forget_id, reason='changed mind')
        finally:
            meta.close()
        meta2 = open_meta_store(self._tmp, self._master)
        try:
            scheduler2 = self._build_scheduler(meta=meta2)
            scheduler2.rebuild_from_audit_log()
            self.assertEqual(
                scheduler2.get(r1.forget_id).status,
                ForgetStatus.CANCELLED,
            )
            # Cancelled forgets must NOT appear in list_pending.
            self.assertEqual(scheduler2.list_pending(), [])
        finally:
            meta2.close()

    def test_executed_state_survives_restart(self) -> None:
        from daecore.archon.forget import ForgetStatus
        from daecore.storage.meta_store import open_meta_store
        meta = open_meta_store(self._tmp, self._master)
        try:
            scheduler = self._build_scheduler(meta=meta)
            r1 = scheduler.enqueue_operator_forget(
                scope={'kind': 'scope', 'value': 'temp'}, rationale='x',
            )
            self._cur[0] = r1.execute_at + timedelta(seconds=1)
            scheduler.tick()
            self.assertEqual(scheduler.get(r1.forget_id).status, ForgetStatus.EXECUTED)
        finally:
            meta.close()
        meta2 = open_meta_store(self._tmp, self._master)
        try:
            scheduler2 = self._build_scheduler(meta=meta2)
            scheduler2.rebuild_from_audit_log()
            self.assertEqual(
                scheduler2.get(r1.forget_id).status,
                ForgetStatus.EXECUTED,
            )
        finally:
            meta2.close()

    def test_project_scoped_forget_survives_restart(self) -> None:
        """Forget decisions with non-None project_id must still rebuild.

        Forget orchestration is daemon-level; decisions route to
        archon_global regardless of req.project_id so rebuild_from_audit_log
        reads them on restart. Without this routing, project-scoped
        forgets would land in per-project storage and be invisible to
        the rebuild path.
        """
        from daecore.archon.forget import ForgetStatus
        from daecore.storage.meta_store import open_meta_store
        meta = open_meta_store(self._tmp, self._master)
        try:
            scheduler = self._build_scheduler(meta=meta)
            req = scheduler.enqueue_operator_forget(
                scope={'kind': 'memory_id', 'value': 'mem_xxx'},
                rationale='project-scoped cleanup',
                project_id='proj-a',
            )
        finally:
            meta.close()
        meta2 = open_meta_store(self._tmp, self._master)
        try:
            scheduler2 = self._build_scheduler(meta=meta2)
            count = scheduler2.rebuild_from_audit_log()
            self.assertEqual(count, 1)
            rebuilt = scheduler2.get(req.forget_id)
            self.assertEqual(rebuilt.status, ForgetStatus.PENDING)
            self.assertEqual(rebuilt.project_id, 'proj-a')
        finally:
            meta2.close()

    def test_rebuild_idempotent(self) -> None:
        from daecore.storage.meta_store import open_meta_store
        meta = open_meta_store(self._tmp, self._master)
        try:
            scheduler = self._build_scheduler(meta=meta)
            scheduler.enqueue_operator_forget(
                scope={'kind': 'scope', 'value': 'temp'}, rationale='x',
            )
        finally:
            meta.close()
        meta2 = open_meta_store(self._tmp, self._master)
        try:
            scheduler2 = self._build_scheduler(meta=meta2)
            count1 = scheduler2.rebuild_from_audit_log()
            count2 = scheduler2.rebuild_from_audit_log()
            self.assertEqual(count1, 1)
            self.assertEqual(count2, 1)
            self.assertEqual(len(scheduler2.list_pending()), 1)
        finally:
            meta2.close()


class KeychainReauthTests(unittest.TestCase):
    def test_require_keychain_reauth_returns_true_on_key(self) -> None:
        from daecore.archon.forget import require_keychain_reauth
        class _V:
            key = b'k' * 32
        self.assertTrue(require_keychain_reauth(lambda: _V()))

    def test_require_keychain_reauth_returns_false_on_none(self) -> None:
        from daecore.archon.forget import require_keychain_reauth
        class _V:
            key = None
        self.assertFalse(require_keychain_reauth(lambda: _V()))

    def test_require_keychain_reauth_returns_false_on_exception(self) -> None:
        from daecore.archon.forget import require_keychain_reauth
        def boom():
            raise RuntimeError('keychain offline')
        self.assertFalse(require_keychain_reauth(boom))


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
