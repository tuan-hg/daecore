"""Reconciler framework + 7 reconcilers tests.

Covers: state contract; 2 fully-populated reconcilers' evaluate paths;
2 retrofit wrappers correctly emit typed state; 2 stubs register
correctly + emit IN_SYNC until population; cross-reconciler Bus
communication via correlation_id; reconciler crash recovery via the
registry's exception path; aggregate state-emission completeness.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class ReconcilerStateContractTests(unittest.TestCase):
    def test_state_enum_has_seven_states(self) -> None:
        from daecore.archon.reconcilers import ReconcilerState
        expected = {'IN_SYNC', 'DRIFT_DETECTED', 'REPAIR_STARTED',
                    'REPAIR_SUCCEEDED', 'REPAIR_BLOCKED_EXTERNAL', 'BREACH_SIGNAL',
                    'NOT_OBSERVING'}
        actual = {s.value for s in ReconcilerState}
        self.assertEqual(actual, expected)

    def test_evaluation_is_doctor_visible_only_for_breach_and_blocked(self) -> None:
        from daecore.archon.reconcilers import ReconcilerEvaluation, ReconcilerState
        from daecore.time_utils import utc_now
        for state in ReconcilerState:
            ev = ReconcilerEvaluation(
                state=state,
                reconciler_id='X',
                catalog_categories=('y',),
                timestamp=utc_now(),
                correlation_id='c',
            )
            doctor_visible = ev.is_doctor_visible()
            if state in {ReconcilerState.BREACH_SIGNAL, ReconcilerState.REPAIR_BLOCKED_EXTERNAL}:
                self.assertTrue(doctor_visible, f'{state} must surface in doctor')
            else:
                self.assertFalse(doctor_visible, f'{state} must stay inspect-only')


class StubReconcilerTests(unittest.TestCase):
    def test_stubs_register_and_emit_not_observing(self) -> None:
        # The salience firing engine no longer has a reconciler (explicit-rule
        # machinery was removed) and feedback consumption retired with the
        # feedback intake. Anchor freshness remains a stub awaiting its native
        # implementation; it emits NOT_OBSERVING (no observation supplier)
        # rather than a dishonest IN_SYNC.
        from daecore.archon.reconcilers import (
            AnchorFreshnessReconciler,
            ReconcilerState,
        )
        r = AnchorFreshnessReconciler()
        ev = r.evaluate()
        self.assertEqual(ev.state, ReconcilerState.NOT_OBSERVING)
        self.assertEqual(ev.reconciler_id, AnchorFreshnessReconciler.__name__)
        self.assertIn('stub', (ev.detail or '').lower())


class EncryptionReconcilerRetrofitTests(unittest.TestCase):
    def test_no_supplier_returns_not_observing(self) -> None:
        from daecore.archon.reconcilers import EncryptionReconciler, ReconcilerState
        r = EncryptionReconciler()
        ev = r.evaluate()
        self.assertEqual(ev.state, ReconcilerState.NOT_OBSERVING)

    def test_page_checksum_mismatch_routes_to_breach(self) -> None:
        from daecore.archon.reconcilers import EncryptionReconciler, ReconcilerState
        findings = [
            {
                'name': 'page-checksum-mismatch',
                'status': 'FAIL',
                'payload': {'failure_mode': 'page_checksum_mismatch'},
            },
        ]
        r = EncryptionReconciler(ecs_findings_supplier=lambda: findings)
        ev = r.evaluate()
        self.assertEqual(ev.state, ReconcilerState.BREACH_SIGNAL)

    def test_keychain_unreachable_routes_to_blocked_external(self) -> None:
        from daecore.archon.reconcilers import EncryptionReconciler, ReconcilerState
        findings = [
            {
                'name': 'keychain-unreachable',
                'status': 'FAIL',
                'payload': {'failure_mode': 'keychain_unreachable'},
            },
        ]
        r = EncryptionReconciler(ecs_findings_supplier=lambda: findings)
        ev = r.evaluate()
        self.assertEqual(ev.state, ReconcilerState.REPAIR_BLOCKED_EXTERNAL)

    def test_generic_fail_finding_emits_drift(self) -> None:
        from daecore.archon.reconcilers import EncryptionReconciler, ReconcilerState
        findings = [
            {
                'name': 'something-else',
                'status': 'FAIL',
                'payload': {'failure_mode': 'unrelated_diag'},
            },
        ]
        r = EncryptionReconciler(ecs_findings_supplier=lambda: findings)
        ev = r.evaluate()
        self.assertEqual(ev.state, ReconcilerState.DRIFT_DETECTED)

    def test_doctor_vocabulary_failures_emit_drift(self) -> None:
        # The production supplier feeds real DoctorFinding objects, whose
        # failure statuses are ACTIVATION/WARN (three-state vocabulary) —
        # never the bare 'FAIL' the raw-supplier stubs use. A non-breach,
        # non-external failure in that vocabulary must still classify as
        # drift, not silently read as healthy.
        from daecore.archon.reconcilers import EncryptionReconciler, ReconcilerState
        for status in ('ACTIVATION', 'WARN'):
            findings = [
                {
                    'name': 'project-key-decrypt-fail',
                    'status': status,
                    'payload': {'failure_mode': 'project_key_decrypt_fail'},
                },
            ]
            r = EncryptionReconciler(ecs_findings_supplier=lambda f=findings: f)
            ev = r.evaluate()
            self.assertEqual(
                ev.state, ReconcilerState.DRIFT_DETECTED,
                f'{status} finding must classify as drift',
            )


class EventSchemaReconcilerRetrofitTests(unittest.TestCase):
    def test_clean_report_is_in_sync(self) -> None:
        from daecore.archon.reconcilers import EventSchemaReconciler, ReconcilerState
        class _Report:
            issues = []
        r = EventSchemaReconciler(report_supplier=lambda: _Report())
        ev = r.evaluate()
        self.assertEqual(ev.state, ReconcilerState.IN_SYNC)

    def test_isolated_issues_emit_drift(self) -> None:
        from daecore.archon.reconcilers import EventSchemaReconciler, ReconcilerState
        class _Report:
            issues = [
                {'code': 'unknown_event_name', 'event_name': 'archon.weird.thing'},
                {'code': 'missing_required_field', 'event_name': 'archon.repair.started'},
            ]
        r = EventSchemaReconciler(report_supplier=lambda: _Report())
        ev = r.evaluate()
        self.assertEqual(ev.state, ReconcilerState.DRIFT_DETECTED)

    def test_persistent_unknown_name_blocks_external(self) -> None:
        from daecore.archon.reconcilers import EventSchemaReconciler, ReconcilerState
        class _Report:
            verified_at = '2026-07-16T12:00:00Z'
            issues = [
                {
                    'code': 'unknown_event_name',
                    'event_name': 'archon.weird.thing',
                    'event_timestamp': '2026-07-16T11:00:00Z',
                }
            ] * 5
        r = EventSchemaReconciler(report_supplier=lambda: _Report())
        ev = r.evaluate()
        self.assertEqual(ev.state, ReconcilerState.REPAIR_BLOCKED_EXTERNAL)

    def test_ancient_unknown_names_do_not_trigger_persistent_drift(self) -> None:
        from daecore.archon.reconcilers import EventSchemaReconciler, ReconcilerState
        class _Report:
            verified_at = '2026-07-16T12:00:00Z'
            issues = [
                {
                    'code': 'unknown_event_name',
                    'event_name': 'archon.weird.thing',
                    'event_timestamp': '2026-07-14T12:00:00Z',
                }
            ] * 5
        r = EventSchemaReconciler(report_supplier=lambda: _Report())
        ev = r.evaluate()
        self.assertEqual(ev.state, ReconcilerState.DRIFT_DETECTED)

    def test_only_unknown_names_in_rolling_24_hours_count_toward_threshold(self) -> None:
        from daecore.archon.reconcilers import EventSchemaReconciler, ReconcilerState
        class _Report:
            verified_at = '2026-07-16T12:00:00Z'
            issues = [
                {
                    'code': 'unknown_event_name',
                    'event_name': 'archon.weird.thing',
                    'event_timestamp': timestamp,
                }
                for timestamp in (
                    '2026-07-16T11:00:00Z',
                    '2026-07-15T12:00:00Z',
                    '2026-07-15T11:59:59Z',
                    'not-a-timestamp',
                    None,
                )
            ]
        r = EventSchemaReconciler(report_supplier=lambda: _Report())
        ev = r.evaluate()
        self.assertEqual(ev.state, ReconcilerState.DRIFT_DETECTED)

    def test_malformed_report_timestamp_falls_back_without_crashing(self) -> None:
        from daecore.archon.reconcilers import EventSchemaReconciler, ReconcilerState
        class _Report:
            verified_at = 'not-a-timestamp'
            issues = [
                {
                    'code': 'unknown_event_name',
                    'event_name': 'archon.weird.thing',
                    'event_timestamp': 'also-not-a-timestamp',
                }
            ] * 5
        r = EventSchemaReconciler(report_supplier=lambda: _Report())
        ev = r.evaluate()
        self.assertEqual(ev.state, ReconcilerState.DRIFT_DETECTED)


class BiTemporalSkewReconcilerTests(unittest.TestCase):
    def test_empty_queue_is_in_sync(self) -> None:
        from daecore.archon.reconcilers import BiTemporalSkewReconciler, ReconcilerState
        r = BiTemporalSkewReconciler()
        self.assertEqual(r.evaluate().state, ReconcilerState.IN_SYNC)

    def test_skewed_record_blocks_external(self) -> None:
        from daecore.archon.reconcilers import BiTemporalSkewReconciler, ReconcilerState
        r = BiTemporalSkewReconciler()
        r.add_candidate({
            'id': 'rec-001',
            'valid_at': '2026-05-01T10:00:00Z',
            'observed_at': '2026-05-27T10:00:00Z',
        })
        ev = r.evaluate()
        self.assertEqual(ev.state, ReconcilerState.REPAIR_BLOCKED_EXTERNAL)
        self.assertIn('skewed_records', ev.drift_evidence)


class ChainIntegrityReconcilerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        self._master = b'\xee' * 32

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _seed_clean_meta(self, n: int = 3):
        from daecore.archon.chain import GENESIS_PREV_HASH, compute_row_hash
        from daecore.archon.decisions import make_decision
        from daecore.storage.meta_store import open_meta_store
        from daecore.time_utils import format_time

        meta = open_meta_store(self._tmp, self._master)
        prev = GENESIS_PREV_HASH
        for i in range(n):
            d = make_decision(action='repair_layer', rationale=f's-{i}')
            payload = d.to_payload()
            rh = compute_row_hash(prev, payload)
            meta.append_archon_global(
                decision_id=d.decision_id,
                kind=d.action,
                severity=d.severity,
                payload=payload,
                timestamp=format_time(d.timestamp),
                prev_hash=prev,
                row_hash=rh,
            )
            prev = rh
        return meta

    def test_clean_chain_emits_in_sync(self) -> None:
        from daecore.archon.reconcilers import ChainIntegrityReconciler, ReconcilerState
        meta = self._seed_clean_meta(3)
        try:
            r = ChainIntegrityReconciler(meta_store=meta)
            ev = r.evaluate()
            self.assertEqual(ev.state, ReconcilerState.IN_SYNC)
        finally:
            meta.close()

    def test_chain_break_emits_breach(self) -> None:
        from daecore.archon.reconcilers import ChainIntegrityReconciler, ReconcilerState
        meta = self._seed_clean_meta(3)
        try:
            conn = meta._connection()
            conn.execute(
                "UPDATE archon_global SET payload = ? WHERE id = 2",
                ('{"action":"tampered"}',),
            )
            conn.commit()
            r = ChainIntegrityReconciler(meta_store=meta)
            ev = r.evaluate()
            self.assertEqual(ev.state, ReconcilerState.BREACH_SIGNAL)
            self.assertIn('global_break', ev.drift_evidence)
        finally:
            meta.close()

    def test_active_breach_state_surfaces_every_cycle(self) -> None:
        """Once breach watcher has an active breach, every evaluate() flags it."""
        from daecore.archon.breach import BreachWatcher
        from daecore.archon.reconcilers import ChainIntegrityReconciler, ReconcilerState
        watcher = BreachWatcher(self._tmp)
        watcher.check_page_checksum(conn=None, verifier=lambda _c: False)
        r = ChainIntegrityReconciler(breach_watcher=watcher)
        for _ in range(3):
            ev = r.evaluate()
            self.assertEqual(ev.state, ReconcilerState.BREACH_SIGNAL)

    def test_chain_break_persists_breach_and_refuses_recall(self) -> None:
        """Routing chain checks through BreachWatcher must persist the
        sentinel so assert_recall_allowed() ALSO refuses recall on the
        next call. The reconciler MUST NOT claim BREACH_SIGNAL while
        leaving the recall gate open.
        """
        from daecore.archon.breach import (
            BreachRefusedError,
            BreachWatcher,
        )
        from daecore.archon.reconcilers import (
            ChainIntegrityReconciler,
            ReconcilerState,
        )
        meta = self._seed_clean_meta(3)
        try:
            # Tamper.
            conn = meta._connection()
            conn.execute(
                "UPDATE archon_global SET payload = ? WHERE id = 2",
                ('{"action":"tampered"}',),
            )
            conn.commit()
            watcher = BreachWatcher(self._tmp)
            r = ChainIntegrityReconciler(
                meta_store=meta, breach_watcher=watcher,
            )
            ev = r.evaluate()
            self.assertEqual(ev.state, ReconcilerState.BREACH_SIGNAL)
            # Critical assertion: assert_recall_allowed() now raises.
            with self.assertRaises(BreachRefusedError):
                watcher.assert_recall_allowed()
            # Fresh BreachWatcher (simulates daemon restart) reads the
            # persisted sentinel — breach survives process death.
            fresh = BreachWatcher(self._tmp)
            self.assertTrue(fresh.current_state().active)
        finally:
            meta.close()


class DoctorSignalReconcilerTests(unittest.TestCase):
    def _findings(self, *snapshots):
        return list(snapshots)

    def test_no_supplier_is_not_observing(self) -> None:
        from daecore.archon.reconcilers import DoctorSignalReconciler, ReconcilerState
        r = DoctorSignalReconciler()
        evaluation = r.evaluate()
        self.assertEqual(evaluation.state, ReconcilerState.NOT_OBSERVING)
        self.assertIn('finding lifecycle supplier', evaluation.detail or '')

    def test_no_findings_emits_in_sync(self) -> None:
        from daecore.archon.reconcilers import DoctorSignalReconciler, ReconcilerState
        r = DoctorSignalReconciler()
        r.attach_findings_supplier(lambda: [])
        self.assertEqual(r.evaluate().state, ReconcilerState.IN_SYNC)

    def test_stuck_open_finding_emits_drift(self) -> None:
        from daecore.archon.reconcilers import (
            DoctorFindingSnapshot,
            DoctorSignalReconciler,
            ReconcilerState,
        )
        from daecore.time_utils import utc_now
        very_old = utc_now() - timedelta(hours=48)
        snapshot = DoctorFindingSnapshot(
            finding_id='F-1', category='storage_crypto', status='open',
            opened_at=very_old, last_transition_at=very_old,
        )
        r = DoctorSignalReconciler(stuck_open_hours=24.0)
        r.attach_findings_supplier(lambda: [snapshot])
        ev = r.evaluate()
        self.assertEqual(ev.state, ReconcilerState.DRIFT_DETECTED)
        self.assertEqual(ev.drift_evidence['stuck_open'], ['F-1'])

    def test_reconciler_state_drift_flagged(self) -> None:
        """A reconciler reporting IN_SYNC while doctor has open finding for its category → drift."""
        from daecore.archon.reconcilers import (
            DoctorFindingSnapshot,
            DoctorSignalReconciler,
            ReconcilerState,
        )
        from daecore.time_utils import utc_now
        recent = utc_now()
        snap = DoctorFindingSnapshot(
            finding_id='F-2', category='encryption', status='open',
            opened_at=recent, last_transition_at=recent,
        )
        r = DoctorSignalReconciler()
        r.attach_findings_supplier(lambda: [snap])
        # Encryption reconciler claims IN_SYNC but doctor has open finding.
        r.record_reconciler_state('EncryptionReconciler', ReconcilerState.IN_SYNC)
        ev = r.evaluate()
        self.assertEqual(ev.state, ReconcilerState.DRIFT_DETECTED)
        self.assertTrue(ev.drift_evidence['reconciler_state_drift'])


class RegistryDispatchTests(unittest.TestCase):
    def test_registry_evaluates_all_and_emits_to_bus(self) -> None:
        from daecore.archon.bus import ArchonBus, EventType
        from daecore.archon.reconcilers import (
            AnchorFreshnessReconciler,
            ReconcilerRegistry,
        )
        bus = ArchonBus()
        captured = []
        bus.subscribe(captured.append, event_type=EventType.RECONCILER_STATE)
        registry = ReconcilerRegistry(bus=bus)
        registry.register(AnchorFreshnessReconciler())
        evals = registry.evaluate_all()
        self.assertEqual(len(evals), 1)
        bus.drain()
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].reconciler_id, 'AnchorFreshnessReconciler')

    def test_registry_rejects_duplicate_id(self) -> None:
        from daecore.archon.reconcilers import (
            AnchorFreshnessReconciler,
            ReconcilerRegistry,
        )
        registry = ReconcilerRegistry()
        registry.register(AnchorFreshnessReconciler())
        with self.assertRaises(ValueError):
            registry.register(AnchorFreshnessReconciler())

    def test_registry_handles_evaluate_exception_gracefully(self) -> None:
        """Reconciler whose evaluate() raises → registry emits REPAIR_STARTED."""
        from daecore.archon.reconcilers import (
            ReconcilerBase,
            ReconcilerCadence,
            ReconcilerEvaluation,
            ReconcilerRegistry,
            ReconcilerState,
        )

        class BrokenReconciler(ReconcilerBase):
            reconciler_id = 'BrokenReconciler'
            catalog_categories = ('test',)
            cadence = ReconcilerCadence.PERIODIC

            def evaluate(self) -> ReconcilerEvaluation:
                raise RuntimeError('evaluate exploded')

        registry = ReconcilerRegistry()
        registry.register(BrokenReconciler())
        # MUST NOT raise.
        ev = registry.evaluate_one('BrokenReconciler')
        self.assertEqual(ev.state, ReconcilerState.REPAIR_STARTED)
        self.assertIn('evaluate exploded', ev.detail)


class CompletenessAndAuditTests(unittest.TestCase):
    def test_build_default_registry_has_expected_reconcilers(self) -> None:
        from daecore.archon.reconcilers import (
            EXPECTED_RECONCILER_IDS,
            build_default_registry,
        )
        registry = build_default_registry()
        self.assertEqual(len(registry.all()), len(EXPECTED_RECONCILER_IDS))
        ids = set(registry.reconciler_ids())
        self.assertEqual(ids, set(EXPECTED_RECONCILER_IDS))

    def test_state_emission_completeness_is_100pct(self) -> None:
        """Every registered reconciler MUST emit a state on every evaluate."""
        from daecore.archon.reconcilers import (
            EXPECTED_RECONCILER_IDS,
            build_default_registry,
        )
        registry = build_default_registry()
        evals = registry.evaluate_all()
        self.assertEqual(len(evals), len(EXPECTED_RECONCILER_IDS))
        # Every evaluation has a state (the dataclass enforces this).
        self.assertTrue(all(ev.state is not None for ev in evals))

    def test_subscribe_reconciler_audit_persists_evaluations(self) -> None:
        from daecore.archon.bus import ArchonBus
        from daecore.archon.reconcilers import (
            AnchorFreshnessReconciler,
            ReconcilerRegistry,
            subscribe_reconciler_audit,
        )
        bus = ArchonBus()
        sunk: list = []
        subscribe_reconciler_audit(bus, sunk.append)
        registry = ReconcilerRegistry(bus=bus)
        registry.register(AnchorFreshnessReconciler())
        registry.evaluate_all()
        bus.drain()
        self.assertEqual(len(sunk), 1)
        self.assertEqual(sunk[0].reconciler_id, 'AnchorFreshnessReconciler')


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
