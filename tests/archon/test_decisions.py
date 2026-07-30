"""ArchonDecision audit-log writer tests.

Covers:
- decision-to-log routing (global vs per-project)
- idempotent replay on duplicate decision_id
- replay-on-restart correctness (read after restart yields original payload)
- correlation propagation from trigger_events
- read-side filter behavior (by project, by since)
- subscribe_decision_audit dispatching from Bus
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class DecisionLogTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        self._master = b'\xbb' * 32
        # Cache opened project backends so factory + test setUp share state.
        self._project_backends: dict = {}

    def _cleanup(self) -> None:
        # Close any open backends/stores before deleting tempdir.
        for backend in self._project_backends.values():
            try:
                backend.close()
            except Exception:
                pass
        if getattr(self, '_meta_store', None) is not None:
            try:
                self._meta_store.close()
            except Exception:
                pass
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _open_meta(self):
        from daecore.storage.meta_store import open_meta_store
        self._meta_store = open_meta_store(self._tmp, self._master)
        return self._meta_store

    def _project_factory(self):
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.memory.sqlcipher_backend import SqlcipherBackend

        def factory(project_id: str):
            if project_id in self._project_backends:
                return self._project_backends[project_id]
            project_dir = self._tmp / 'projects' / project_id
            project_dir.mkdir(parents=True, exist_ok=True)
            key = derive_project_key(self._master, project_id)
            backend = SqlcipherBackend(project_dir, key)
            self._project_backends[project_id] = backend
            return backend
        return factory

    # ------------------------------------------------------------------
    # Routing — global vs per-project
    # ------------------------------------------------------------------

    def test_global_decision_routes_to_meta_store(self) -> None:
        from daecore.archon.decisions import ArchonAction, DecisionLog, make_decision
        meta = self._open_meta()
        log = DecisionLog(meta, project_backend_factory=self._project_factory())
        decision = make_decision(
            action=ArchonAction.CHAIN_ANCHOR_GENESIS,
            rationale='Daemon initialized; chain genesis anchor written',
        )
        log.record(decision)
        rows = meta.read_archon_global()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['decision_id'], decision.decision_id)
        self.assertEqual(rows[0]['kind'], ArchonAction.CHAIN_ANCHOR_GENESIS)
        self.assertEqual(rows[0]['payload']['rationale'], decision.rationale)
        # Project_id None in payload + column.
        self.assertIsNone(rows[0]['project_id'])

    def test_project_scoped_decision_routes_to_per_project(self) -> None:
        from daecore.archon.decisions import ArchonAction, DecisionLog, make_decision
        meta = self._open_meta()
        factory = self._project_factory()
        log = DecisionLog(meta, project_backend_factory=factory)
        decision = make_decision(
            action=ArchonAction.REPAIR_LAYER,
            rationale='conv_specialist crashed; restart attempt 1/3',
            project_id='proj-a',
            severity='warn',
        )
        log.record(decision)
        # Global store empty.
        self.assertEqual(meta.read_archon_global(), [])
        # Per-project store has the row.
        backend = factory('proj-a')
        rows = backend.read_archon_per_project()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['kind'], ArchonAction.REPAIR_LAYER)
        # Chain/correlation metadata stamped under _archon_meta.
        meta_block = rows[0]['_archon_meta']
        self.assertEqual(meta_block['decision_id'], decision.decision_id)
        self.assertEqual(meta_block['severity'], 'warn')

    # ------------------------------------------------------------------
    # Idempotent replay on duplicate decision_id
    # ------------------------------------------------------------------

    def test_duplicate_decision_raises_without_allow_idempotent(self) -> None:
        from daecore.archon.decisions import (
            ArchonAction,
            DecisionLog,
            DuplicateDecisionError,
            make_decision,
        )
        meta = self._open_meta()
        log = DecisionLog(meta)
        decision = make_decision(
            action=ArchonAction.BREACH_ACKNOWLEDGE,
            rationale='operator-initiated breach acknowledge',
        )
        log.record(decision)
        with self.assertRaises(DuplicateDecisionError):
            log.record(decision)

    def test_duplicate_decision_silenced_when_allow_idempotent(self) -> None:
        from daecore.archon.decisions import ArchonAction, DecisionLog, make_decision
        meta = self._open_meta()
        log = DecisionLog(meta)
        decision = make_decision(
            action=ArchonAction.BREACH_ACKNOWLEDGE,
            rationale='operator-initiated breach acknowledge',
        )
        log.record(decision)
        log.record(decision, allow_idempotent=True)
        # Still only one row in the store.
        self.assertEqual(len(meta.read_archon_global()), 1)

    # ------------------------------------------------------------------
    # State replay on daemon restart
    # ------------------------------------------------------------------

    def test_state_replay_on_restart(self) -> None:
        """Re-open the meta store and read previously-written decisions."""
        from daecore.archon.decisions import ArchonAction, DecisionLog, make_decision
        from daecore.storage.meta_store import open_meta_store
        meta = self._open_meta()
        log = DecisionLog(meta)
        d1 = make_decision(action=ArchonAction.CHAIN_ANCHOR_GENESIS, rationale='boot')
        d2 = make_decision(action=ArchonAction.REPAIR_LAYER, rationale='r1', target={'layer': 'curator'})
        log.record(d1)
        log.record(d2)
        meta.close()
        # Re-open (simulates daemon restart).
        meta2 = open_meta_store(self._tmp, self._master)
        rows = meta2.read_archon_global()
        ids = {r['decision_id'] for r in rows}
        self.assertEqual(ids, {d1.decision_id, d2.decision_id})
        meta2.close()

    # ------------------------------------------------------------------
    # Correlation propagation from trigger_events
    # ------------------------------------------------------------------

    def test_make_decision_propagates_correlation_from_trigger(self) -> None:
        from daecore.archon.bus import EventType, LayerId, event
        from daecore.archon.decisions import ArchonAction, make_decision
        trigger = event(
            layer=LayerId.CONV_SPECIALIST,
            event_type=EventType.LAYER_CRASH,
            correlation_id='corr-trigger-001',
        )
        decision = make_decision(
            action=ArchonAction.REPAIR_LAYER,
            rationale='respawn',
            trigger_events=[trigger],
        )
        self.assertEqual(decision.trigger_event_ids, (trigger.event_id,))
        self.assertEqual(decision.correlation_id, 'corr-trigger-001')
        self.assertEqual(decision.causality_parent_event_id, trigger.event_id)

    # ------------------------------------------------------------------
    # Bus subscription — DECISION events drain into the log
    # ------------------------------------------------------------------

    def test_subscribe_decision_audit_persists_via_bus(self) -> None:
        from daecore.archon.bus import ArchonBus, EventType, LayerId, event
        from daecore.archon.decisions import (
            ArchonAction,
            DecisionLog,
            make_decision,
            subscribe_decision_audit,
        )
        meta = self._open_meta()
        log = DecisionLog(meta)
        bus = ArchonBus()
        subscribe_decision_audit(bus, log)
        decision = make_decision(
            action=ArchonAction.TUNE_THRESHOLD,
            rationale='threshold tuned within bounded delta',
        )
        bus.publish(event(
            layer=LayerId.ARCHON,
            event_type=EventType.DECISION,
            payload={'decision': decision},
        ))
        bus.drain()
        # Decision now persisted via the audit subscriber.
        rows = meta.read_archon_global()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['decision_id'], decision.decision_id)


class DecisionLogAutoChainHashingTests(unittest.TestCase):
    """DecisionLog.record() must auto-compute prev_hash + row_hash.

    Tamper-evidence relies on every persisted decision carrying a real
    chain row_hash; if the writer left them at the dataclass default of
    None, validate_chain() would treat the entire stream as pre-chain
    and silently accept payload mutations.
    """

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        self._master = b'\xc1' * 32
        self._project_backends: dict = {}
        self._meta_store = None

    def _cleanup(self) -> None:
        for backend in self._project_backends.values():
            try:
                backend.close()
            except Exception:
                pass
        if self._meta_store is not None:
            try:
                self._meta_store.close()
            except Exception:
                pass
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _open_meta(self):
        from daecore.storage.meta_store import open_meta_store
        self._meta_store = open_meta_store(self._tmp, self._master)
        return self._meta_store

    def _project_factory(self):
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.memory.sqlcipher_backend import SqlcipherBackend

        def factory(project_id: str):
            if project_id in self._project_backends:
                return self._project_backends[project_id]
            project_dir = self._tmp / 'projects' / project_id
            project_dir.mkdir(parents=True, exist_ok=True)
            key = derive_project_key(self._master, project_id)
            backend = SqlcipherBackend(project_dir, key)
            self._project_backends[project_id] = backend
            return backend
        return factory

    def test_decision_log_auto_chains_global_rows(self) -> None:
        """record() must populate prev_hash + row_hash for every global row."""
        from daecore.archon.chain import GENESIS_PREV_HASH
        from daecore.archon.decisions import (
            ArchonAction,
            DecisionLog,
            make_decision,
        )
        meta = self._open_meta()
        log = DecisionLog(meta)
        d1 = make_decision(action=ArchonAction.REPAIR_LAYER, rationale='r1')
        d2 = make_decision(action=ArchonAction.REPAIR_LAYER, rationale='r2')
        log.record(d1)
        log.record(d2)
        rows = meta.read_archon_global()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['prev_hash'], GENESIS_PREV_HASH)
        self.assertNotEqual(rows[0]['row_hash'], '')
        self.assertEqual(len(rows[0]['row_hash']), 64)
        # row[1]'s prev_hash chains back to row[0]'s row_hash.
        self.assertEqual(rows[1]['prev_hash'], rows[0]['row_hash'])
        self.assertNotEqual(rows[1]['row_hash'], '')

    def test_decision_log_auto_chains_project_rows(self) -> None:
        from daecore.archon.chain import GENESIS_PREV_HASH
        from daecore.archon.decisions import (
            ArchonAction,
            DecisionLog,
            make_decision,
        )
        meta = self._open_meta()
        factory = self._project_factory()
        log = DecisionLog(meta, project_backend_factory=factory)
        d1 = make_decision(
            action=ArchonAction.REPAIR_LAYER,
            rationale='r1',
            project_id='proj-a',
        )
        d2 = make_decision(
            action=ArchonAction.REPAIR_LAYER,
            rationale='r2',
            project_id='proj-a',
        )
        log.record(d1)
        log.record(d2)
        backend = factory('proj-a')
        rows = backend.read_archon_per_project()
        self.assertEqual(len(rows), 2)
        meta1 = rows[0]['_archon_meta']
        meta2 = rows[1]['_archon_meta']
        self.assertEqual(meta1['prev_hash'], GENESIS_PREV_HASH)
        self.assertNotEqual(meta1['row_hash'], '')
        self.assertEqual(meta2['prev_hash'], meta1['row_hash'])

    def test_tamper_through_public_api_detected_by_validate_chain(self) -> None:
        """Adversarial: record decisions through the public DecisionLog API,
        then mutate a payload via direct SQL, then validate_chain detects."""
        from daecore.archon.chain import (
            ChainBreakError,
            read_global_chain,
            validate_chain,
        )
        from daecore.archon.decisions import (
            ArchonAction,
            DecisionLog,
            make_decision,
        )
        meta = self._open_meta()
        log = DecisionLog(meta)
        # Write through the public API only.
        for i in range(3):
            log.record(make_decision(
                action=ArchonAction.REPAIR_LAYER,
                rationale=f'r-{i}',
            ))
        # Tamper.
        conn = meta._connection()
        conn.execute(
            "UPDATE archon_global SET payload = ? WHERE id = 2",
            ('{"action":"tampered"}',),
        )
        conn.commit()
        # validate_chain MUST raise — proves tamper-evidence covers the
        # public-API write path, not just hand-rolled chain rows.
        with self.assertRaises(ChainBreakError) as ctx:
            validate_chain(read_global_chain(meta))
        self.assertEqual(ctx.exception.row_index, 1)


class DecisionPayloadTests(unittest.TestCase):
    """Pure-payload tests; no encrypted storage required."""

    def test_to_payload_round_trip_preserves_fields(self) -> None:
        from daecore.archon.decisions import ArchonAction, make_decision
        decision = make_decision(
            action=ArchonAction.TUNE_THRESHOLD,
            rationale='APT tightened CFGT fence by 10%',
            target={'fence': 'cfgt', 'delta_pct': -10},
            severity='info',
            outcome='success',
            duration_ms=42,
            payload_extra={'bounded_adjustment_id': 'BA-001'},
        )
        payload = decision.to_payload()
        self.assertEqual(payload['decision_id'], decision.decision_id)
        self.assertEqual(payload['action'], ArchonAction.TUNE_THRESHOLD)
        self.assertEqual(payload['target']['fence'], 'cfgt')
        self.assertEqual(payload['outcome'], 'success')
        self.assertEqual(payload['duration_ms'], 42)
        self.assertEqual(payload['bounded_adjustment_id'], 'BA-001')

    def test_is_global_distinguishes_project_scope(self) -> None:
        from daecore.archon.decisions import ArchonAction, make_decision
        global_d = make_decision(action=ArchonAction.CHAIN_ANCHOR_GENESIS, rationale='x')
        project_d = make_decision(
            action=ArchonAction.REPAIR_LAYER,
            rationale='x',
            project_id='proj-a',
        )
        self.assertTrue(global_d.is_global())
        self.assertFalse(project_d.is_global())

    def test_make_decision_defaults_decision_id_format(self) -> None:
        from daecore.archon.decisions import ArchonAction, make_decision
        d = make_decision(action=ArchonAction.QUARANTINE, rationale='x')
        self.assertTrue(d.decision_id.startswith('AD-'))
        # uuid v4 part is 36 chars; total = 'AD-' + 36 = 39.
        self.assertEqual(len(d.decision_id), 39)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
