"""Tests for the daemon reconciler loop + snapshot writer.

Covers the daemon main-task wiring that dispatches every registered
reconciler periodically AND the snapshot mechanism that makes
``daecore report inspect reconcilers`` work from operator-shell context
without crossing a process boundary into the daemon.
The functions under test:

  * ``_start_reconciler_loop`` — spawns the periodic evaluate_all thread,
    builds the registry, attaches storage when master_key present.
  * ``_write_reconciler_snapshot`` — writes ``<home>/.archon/reconciler_state.json``
    atomically each iteration with every reconciler's latest state.
  * ``_resolve_reconciler_cadence`` — env-var override of the default
    60s cadence.
  * ``_attach_chain_storage`` — best-effort attach helper that handles
    missing meta.enc and missing project stores.
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class StartReconcilerLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        import os
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-reconciler-loop-test-'))
        # Track the loop thread for a clean tearDown stop.
        self._stop_event = threading.Event()
        # Isolate the home: the loop now wires LIVE evidence suppliers into
        # the wrapper reconcilers (encrypted-store battery, event-log lint),
        # and those probes resolve the env home — a background evaluation
        # thread must never touch the operator's real ~/.daecore from a test.
        self._env_home = os.environ.get('DAECORE_HOME')
        os.environ['DAECORE_HOME'] = str(self._tmp)

    def tearDown(self) -> None:
        import os
        self._stop_event.set()
        # Give the loop thread a beat to exit BEFORE the env home is
        # restored — a final background tick must probe the tmp home, not
        # the operator's real one.
        time.sleep(0.1)
        if self._env_home is None:
            os.environ.pop('DAECORE_HOME', None)
        else:
            os.environ['DAECORE_HOME'] = self._env_home
        # Best-effort temp cleanup; Windows occasionally holds locks.
        try:
            import shutil
            shutil.rmtree(self._tmp, ignore_errors=True)
        except Exception:
            pass

    def test_loop_builds_default_registry_with_all_reconcilers(self) -> None:
        from daecore.archon.reconcilers import build_default_registry
        from daecore.cli.daemon_commands import _start_reconciler_loop
        registry = _start_reconciler_loop(
            home=self._tmp,
            master_key=None,
            cadence_sec=0.05,
            stop_event=self._stop_event,
            snapshot_each_iteration=False,
        )
        self.assertIsNotNone(registry)
        ids = sorted(registry.reconciler_ids())
        expected = sorted(r.reconciler_id for r in build_default_registry().all())
        self.assertEqual(ids, expected, 'every default reconciler must register')
        self.assertEqual(len(ids), len(expected))

    def test_loop_wires_doctor_signal_findings_supplier(self) -> None:
        # The DoctorSignalReconciler must get a findings-supplier so it stops
        # reporting the dead "no doctor-findings supplier wired" IN_SYNC.
        from daecore.archon.reconcilers._base import ReconcilerState
        from daecore.archon.reconcilers.doctor_signal import DoctorSignalReconciler
        from daecore.cli.daemon_commands import _start_reconciler_loop
        registry = _start_reconciler_loop(
            home=self._tmp,
            master_key=None,
            cadence_sec=0.05,
            stop_event=self._stop_event,
            snapshot_each_iteration=False,
        )
        doctor_signal = next(
            r for r in registry.all() if isinstance(r, DoctorSignalReconciler)
        )
        self.assertIsNotNone(doctor_signal._findings_supplier)
        # With the ephemeral (empty) supplier wired, evaluate() leaves the
        # dead "no supplier" path and reports IN_SYNC.
        result = doctor_signal.evaluate()
        self.assertEqual(result.state, ReconcilerState.IN_SYNC)
        self.assertNotIn('no doctor-findings supplier', result.detail or '')

    def test_loop_wires_wrapper_reconciler_suppliers(self) -> None:
        # Encryption + EventSchema must leave the NOT_OBSERVING dead path:
        # the loop wires their live evidence suppliers (TTL-cached) at start.
        from daecore.archon.reconcilers import (
            EncryptionReconciler,
            EventSchemaReconciler,
        )
        from daecore.archon.reconcilers._base import ReconcilerState
        from daecore.cli.daemon_commands import _start_reconciler_loop
        registry = _start_reconciler_loop(
            home=self._tmp,
            master_key=None,
            cadence_sec=0.05,
            stop_event=self._stop_event,
            snapshot_each_iteration=False,
        )
        encryption = next(
            r for r in registry.all() if isinstance(r, EncryptionReconciler)
        )
        event_schema = next(
            r for r in registry.all() if isinstance(r, EventSchemaReconciler)
        )
        self.assertIsNotNone(encryption._supplier)
        self.assertIsNotNone(event_schema._supplier)
        # A fresh (plaintext, log-less) home observes cleanly: neither
        # wrapper reports the unwired NOT_OBSERVING state any more.
        self.assertEqual(encryption.evaluate().state, ReconcilerState.IN_SYNC)
        self.assertEqual(event_schema.evaluate().state, ReconcilerState.IN_SYNC)

    def test_loop_wired_ecs_supplier_feeds_battery_failures_through(self) -> None:
        # A failing encrypted-store probe must flow through the wired
        # supplier into the reconciler's classification (breach here).
        from daecore.archon.reconcilers import EncryptionReconciler
        from daecore.archon.reconcilers._base import ReconcilerState
        from daecore.cli.daemon_commands import _start_reconciler_loop
        from daecore.doctor.signals import DoctorFinding, EncStoreFailure
        registry = _start_reconciler_loop(
            home=self._tmp,
            master_key=None,
            cadence_sec=0.05,
            stop_event=self._stop_event,
            snapshot_each_iteration=False,
        )
        encryption = next(
            r for r in registry.all() if isinstance(r, EncryptionReconciler)
        )
        ok = DoctorFinding('page-checksum-mismatch', 'OK', 'clean')
        breach = DoctorFinding(
            'page-checksum-mismatch', 'ACTIVATION', 'page checksum mismatch',
            payload=EncStoreFailure(failure_mode='page_checksum_mismatch'),
        )
        with patch.multiple(
            'daecore.doctor.checks.encryption',
            _check_keychain_unreachable_at_startup=lambda config=None: ok,
            _check_project_key_decrypt_fail=lambda config=None: ok,
            _check_page_checksum_mismatch=lambda: breach,
            _check_tpm_unavailable_after_opt_in=lambda: ok,
            _check_machine_derived_tier_refused=lambda config=None: ok,
        ):
            ev = encryption.evaluate()
        self.assertEqual(ev.state, ReconcilerState.BREACH_SIGNAL)

    def test_loop_feeds_peer_state_skipping_self(self) -> None:
        # The peer-state feed records other reconcilers' states but must skip
        # the DoctorSignalReconciler's own state events (no self-match).
        from daecore.archon.reconcilers._base import ReconcilerState
        from daecore.archon.reconcilers.doctor_signal import DoctorSignalReconciler
        from daecore.cli.daemon_commands import _start_reconciler_loop
        registry = _start_reconciler_loop(
            home=self._tmp,
            master_key=None,
            cadence_sec=0.02,
            stop_event=self._stop_event,
            snapshot_each_iteration=False,
        )
        doctor_signal = next(
            r for r in registry.all() if isinstance(r, DoctorSignalReconciler)
        )
        # Let a few evaluate_all iterations publish state events. Success
        # normally lands within a few cadence ticks; the wide deadline only
        # pays on a heavily loaded machine.
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not doctor_signal._recent_reconciler_states:
            time.sleep(0.02)
        states = doctor_signal._recent_reconciler_states
        self.assertTrue(states, 'peer-state feed never recorded any peer reconciler')
        self.assertNotIn(
            DoctorSignalReconciler.reconciler_id, states,
            'meta-reconciler must not feed its own state back (self-match guard)',
        )
        self.assertTrue(all(isinstance(v, ReconcilerState) for v in states.values()))

    def test_loop_attaches_breach_watcher_to_chain_integrity(self) -> None:
        from daecore.archon.reconcilers import ChainIntegrityReconciler
        from daecore.cli.daemon_commands import _start_reconciler_loop
        registry = _start_reconciler_loop(
            home=self._tmp,
            master_key=None,
            cadence_sec=0.05,
            stop_event=self._stop_event,
            snapshot_each_iteration=False,
        )
        chain = next(
            r for r in registry.all()
            if isinstance(r, ChainIntegrityReconciler)
        )
        # Breach watcher must be attached even when master_key is None;
        # the watcher is the read surface for the sentinel, independent
        # of storage attachment.
        self.assertIsNotNone(chain._breach)

    def test_loop_retries_chain_storage_attachment_each_iteration(self) -> None:
        from daecore.cli import daemon_commands
        calls = {'count': 0}

        def fake_attach(chain_reconciler, *, home, master_key):  # noqa: ARG001
            calls['count'] += 1
            return None

        with patch.object(daemon_commands, '_attach_chain_storage', side_effect=fake_attach):
            daemon_commands._start_reconciler_loop(
                home=self._tmp,
                master_key=b'\x11' * 32,
                cadence_sec=0.02,
                stop_event=self._stop_event,
                snapshot_each_iteration=False,
            )
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and calls['count'] < 2:
                time.sleep(0.05)
        self._stop_event.set()
        self.assertGreaterEqual(
            calls['count'], 2,
            'storage attach must retry after startup so transient locks recover',
        )

    def test_loop_runs_evaluate_all_at_cadence(self) -> None:
        from daecore.cli.daemon_commands import _start_reconciler_loop
        registry = _start_reconciler_loop(
            home=self._tmp,
            master_key=None,
            cadence_sec=0.02,
            stop_event=self._stop_event,
            snapshot_each_iteration=False,
        )
        # Wait long enough for at least 3 iterations.
        time.sleep(0.2)
        self._stop_event.set()
        # Every registered reconciler must have at least one evaluation
        # in recent_evaluations after the loop has cycled.
        recent = registry.recent_evaluations()
        evaluated_ids = {ev.reconciler_id for ev in recent}
        expected_ids = set(registry.reconciler_ids())
        self.assertEqual(evaluated_ids, expected_ids)

    def test_loop_honors_stop_event(self) -> None:
        from daecore.cli.daemon_commands import _start_reconciler_loop
        registry = _start_reconciler_loop(
            home=self._tmp,
            master_key=None,
            cadence_sec=0.02,
            stop_event=self._stop_event,
            snapshot_each_iteration=False,
        )
        time.sleep(0.1)
        self._stop_event.set()
        baseline = len(registry.recent_evaluations())
        # Give the thread plenty of time to notice the stop signal.
        time.sleep(0.3)
        # No further evaluations should accumulate after stop.
        final = len(registry.recent_evaluations())
        # Allow exactly one extra evaluate_all cycle in flight when stop
        # was raised (cadence-bounded grace). Anything beyond that means
        # the loop is ignoring the stop event.
        self.assertLessEqual(
            final, baseline + len(registry.reconciler_ids()),
            'loop must stop within one cycle of stop_event being set',
        )

    def test_loop_writes_snapshot_each_iteration(self) -> None:
        from daecore.archon.reconcilers import EXPECTED_RECONCILER_IDS
        from daecore.cli.daemon_commands import (
            RECONCILER_STATE_SNAPSHOT_FILENAME,
            _start_reconciler_loop,
        )
        _start_reconciler_loop(
            home=self._tmp,
            master_key=None,
            cadence_sec=0.02,
            stop_event=self._stop_event,
            snapshot_each_iteration=True,
        )
        # Wait for at least one snapshot to land.
        snapshot_path = self._tmp / '.archon' / RECONCILER_STATE_SNAPSHOT_FILENAME
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if snapshot_path.exists():
                break
            time.sleep(0.05)
        self._stop_event.set()
        self.assertTrue(snapshot_path.exists(), 'snapshot file must be written')
        payload = json.loads(snapshot_path.read_text(encoding='utf-8'))
        self.assertIn('snapshot_at', payload)
        self.assertIn('reconcilers', payload)
        # Snapshot must include every registered reconciler.
        self.assertEqual(
            len(payload['reconcilers']), len(EXPECTED_RECONCILER_IDS),
            'snapshot must include every registered reconciler',
        )

    def test_loop_continues_after_per_iteration_exception(self) -> None:
        """If one evaluate_all raises, the loop must keep cycling."""
        from daecore.cli.daemon_commands import _start_reconciler_loop
        registry = _start_reconciler_loop(
            home=self._tmp,
            master_key=None,
            cadence_sec=0.02,
            stop_event=self._stop_event,
            snapshot_each_iteration=False,
        )
        # Force the registry's evaluate_all to raise once then succeed.
        call_count = {'n': 0}
        original_evaluate_all = registry.evaluate_all

        def _flaky_evaluate_all():
            call_count['n'] += 1
            if call_count['n'] == 1:
                raise RuntimeError('simulated transient failure')
            return original_evaluate_all()

        registry.evaluate_all = _flaky_evaluate_all
        time.sleep(0.3)
        self._stop_event.set()
        # Loop should have called evaluate_all multiple times despite
        # the first raising.
        self.assertGreaterEqual(call_count['n'], 2)

    def test_loop_attaches_bus_to_registry(self) -> None:
        """Bus is allocated, attached to registry, and stashed on the server module."""
        from daecore.archon.bus import ArchonBus
        from daecore.cli.daemon_commands import _start_reconciler_loop
        registry = _start_reconciler_loop(
            home=self._tmp,
            master_key=None,
            cadence_sec=0.05,
            stop_event=self._stop_event,
            snapshot_each_iteration=False,
        )
        # Registry must have a bus attached — without it
        # reconciler.evaluate() publishes are swallowed.
        self.assertIsNotNone(registry._bus, 'registry must hold a Bus')
        self.assertIsInstance(registry._bus, ArchonBus)
        # Bus stashed on server module for in-process inspection.
        from daecore import server as _server
        self.assertIs(_server._archon_bus, registry._bus)

    def test_loop_drains_bus_so_subscribers_receive_events(self) -> None:
        """Reconciler-state events flow through the Bus to subscribers."""
        from daecore.archon.bus import EventType
        from daecore.cli.daemon_commands import _start_reconciler_loop
        registry = _start_reconciler_loop(
            home=self._tmp,
            master_key=None,
            cadence_sec=0.05,
            stop_event=self._stop_event,
            snapshot_each_iteration=False,
        )
        # Attach a counting subscriber AFTER startup but before the
        # drain thread first ticks; the drain thread should deliver
        # any newly-published events to it.
        received: list = []
        registry._bus.subscribe(
            lambda evt: received.append(evt),
            event_type=EventType.RECONCILER_STATE,
        )
        # Wait long enough for several reconciler cycles + drain ticks.
        time.sleep(2.0)
        self._stop_event.set()
        # Every reconciler publishes a RECONCILER_STATE event on each
        # cycle. At minimum, one event should be delivered per reconciler.
        self.assertGreaterEqual(
            len(received), len(registry.reconciler_ids()),
            f'Bus must deliver reconciler-state events; got {received!r}',
        )

    def test_loop_records_recent_evaluations_via_audit_subscriber(self) -> None:
        """subscribe_reconciler_audit sink fires for every reconciler-state event."""
        from daecore.cli.daemon_commands import _start_reconciler_loop
        _start_reconciler_loop(
            home=self._tmp,
            master_key=None,
            cadence_sec=0.05,
            stop_event=self._stop_event,
            snapshot_each_iteration=False,
        )
        time.sleep(2.0)
        self._stop_event.set()
        from daecore import server as _server
        self.assertTrue(
            len(_server._recent_reconciler_evaluations) >= 1,
            'audit subscriber must record at least one evaluation',
        )


class DrainArchonBusTests(unittest.TestCase):
    def test_idle_poll_does_not_admit_or_trace_an_operation(self) -> None:
        from daecore.archon.bus import ArchonBus
        from daecore.cli.daemon_commands import _drain_archon_bus_if_pending

        bus = ArchonBus()
        with patch(
            'daecore.daemon.maintenance.quiescence.background_mutation_unit',
        ) as mutation_unit:
            self.assertEqual(_drain_archon_bus_if_pending(bus), 0)

        mutation_unit.assert_not_called()

    def test_pending_events_are_drained_inside_the_operation_boundary(self) -> None:
        from daecore.archon.bus import ArchonBus, EventType, LayerId, event
        from daecore.cli.daemon_commands import _drain_archon_bus_if_pending

        bus = ArchonBus()
        received: list = []
        bus.subscribe(received.append)
        bus.publish(event(layer=LayerId.ARCHON, event_type=EventType.METRIC))

        with patch(
            'daecore.daemon.maintenance.quiescence.background_mutation_unit',
        ) as mutation_unit:
            mutation_unit.return_value.__enter__.return_value = True
            self.assertEqual(_drain_archon_bus_if_pending(bus), 1)

        mutation_unit.assert_called_once_with('archon-bus-drain')
        self.assertEqual(len(received), 1)


class WriteReconcilerSnapshotTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-snapshot-test-'))

    def tearDown(self) -> None:
        import shutil
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_snapshot_includes_all_registered_reconcilers(self) -> None:
        from daecore.archon.reconcilers import build_default_registry
        from daecore.cli.daemon_commands import (
            RECONCILER_STATE_SNAPSHOT_FILENAME,
            _write_reconciler_snapshot,
        )
        registry = build_default_registry()
        registry.evaluate_all()
        _write_reconciler_snapshot(self._tmp, registry)
        path = self._tmp / '.archon' / RECONCILER_STATE_SNAPSHOT_FILENAME
        payload = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(len(payload['reconcilers']), len(registry.reconciler_ids()))
        for rid in registry.reconciler_ids():
            self.assertIn(rid, payload['reconcilers'])

    def test_snapshot_marks_pending_when_no_evaluation_yet(self) -> None:
        from daecore.archon.reconcilers import build_default_registry
        from daecore.cli.daemon_commands import (
            RECONCILER_STATE_SNAPSHOT_FILENAME,
            _write_reconciler_snapshot,
        )
        registry = build_default_registry()
        # NOTE: no evaluate_all() — so reconcilers have no evaluation.
        _write_reconciler_snapshot(self._tmp, registry)
        path = self._tmp / '.archon' / RECONCILER_STATE_SNAPSHOT_FILENAME
        payload = json.loads(path.read_text(encoding='utf-8'))
        for rid, rec_state in payload['reconcilers'].items():
            self.assertEqual(
                rec_state['state'], 'PENDING',
                f'{rid} must surface PENDING before first evaluation',
            )
            self.assertIsNone(rec_state['evaluated_at'])
            self.assertEqual(rec_state['detail'], 'no evaluation yet')

    def test_snapshot_write_is_atomic_via_rename(self) -> None:
        """Snapshot must use a .tmp + rename so partial files don't leak."""
        from daecore.archon.reconcilers import build_default_registry
        from daecore.cli.daemon_commands import (
            RECONCILER_STATE_SNAPSHOT_FILENAME,
            _write_reconciler_snapshot,
        )
        registry = build_default_registry()
        registry.evaluate_all()
        _write_reconciler_snapshot(self._tmp, registry)
        target = self._tmp / '.archon' / RECONCILER_STATE_SNAPSHOT_FILENAME
        tmp_artifact = target.with_suffix('.tmp')
        # The .tmp must not linger after a successful write.
        self.assertTrue(target.exists())
        self.assertFalse(
            tmp_artifact.exists(),
            '.tmp must be renamed away atomically; lingering means write was non-atomic',
        )

    def test_snapshot_overwrites_prior_iteration(self) -> None:
        from daecore.archon.reconcilers import build_default_registry
        from daecore.cli.daemon_commands import (
            RECONCILER_STATE_SNAPSHOT_FILENAME,
            _write_reconciler_snapshot,
        )
        registry = build_default_registry()
        registry.evaluate_all()
        _write_reconciler_snapshot(self._tmp, registry)
        first = (self._tmp / '.archon' / RECONCILER_STATE_SNAPSHOT_FILENAME).read_text(encoding='utf-8')
        first_payload = json.loads(first)
        time.sleep(0.05)
        registry.evaluate_all()
        _write_reconciler_snapshot(self._tmp, registry)
        second = (self._tmp / '.archon' / RECONCILER_STATE_SNAPSHOT_FILENAME).read_text(encoding='utf-8')
        second_payload = json.loads(second)
        # Snapshot timestamp must advance between iterations.
        self.assertNotEqual(
            first_payload['snapshot_at'], second_payload['snapshot_at'],
            'snapshot_at must advance between iterations',
        )


class ResolveReconcilerCadenceTests(unittest.TestCase):
    def test_default_when_env_unset(self) -> None:
        import os

        from daecore.cli.daemon_commands import (
            RECONCILER_LOOP_DEFAULT_CADENCE_SEC,
            _resolve_reconciler_cadence,
        )
        original = os.environ.pop('DAECORE_RECONCILER_CADENCE_SEC', None)
        try:
            self.assertEqual(
                _resolve_reconciler_cadence(),
                RECONCILER_LOOP_DEFAULT_CADENCE_SEC,
            )
        finally:
            if original is not None:
                os.environ['DAECORE_RECONCILER_CADENCE_SEC'] = original

    def test_env_override_applied(self) -> None:
        import os

        from daecore.cli.daemon_commands import _resolve_reconciler_cadence
        original = os.environ.get('DAECORE_RECONCILER_CADENCE_SEC')
        os.environ['DAECORE_RECONCILER_CADENCE_SEC'] = '5.0'
        try:
            self.assertEqual(_resolve_reconciler_cadence(), 5.0)
        finally:
            if original is None:
                os.environ.pop('DAECORE_RECONCILER_CADENCE_SEC', None)
            else:
                os.environ['DAECORE_RECONCILER_CADENCE_SEC'] = original

    def test_env_override_min_floor(self) -> None:
        """Cadence < 1s is clamped to 1s to prevent runaway CPU loops."""
        import os

        from daecore.cli.daemon_commands import _resolve_reconciler_cadence
        original = os.environ.get('DAECORE_RECONCILER_CADENCE_SEC')
        os.environ['DAECORE_RECONCILER_CADENCE_SEC'] = '0.001'
        try:
            self.assertGreaterEqual(_resolve_reconciler_cadence(), 1.0)
        finally:
            if original is None:
                os.environ.pop('DAECORE_RECONCILER_CADENCE_SEC', None)
            else:
                os.environ['DAECORE_RECONCILER_CADENCE_SEC'] = original

    def test_env_override_malformed_falls_back_to_default(self) -> None:
        import os

        from daecore.cli.daemon_commands import (
            RECONCILER_LOOP_DEFAULT_CADENCE_SEC,
            _resolve_reconciler_cadence,
        )
        original = os.environ.get('DAECORE_RECONCILER_CADENCE_SEC')
        os.environ['DAECORE_RECONCILER_CADENCE_SEC'] = 'not-a-number'
        try:
            self.assertEqual(
                _resolve_reconciler_cadence(),
                RECONCILER_LOOP_DEFAULT_CADENCE_SEC,
            )
        finally:
            if original is None:
                os.environ.pop('DAECORE_RECONCILER_CADENCE_SEC', None)
            else:
                os.environ['DAECORE_RECONCILER_CADENCE_SEC'] = original


if __name__ == '__main__':
    unittest.main()
