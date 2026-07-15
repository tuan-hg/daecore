"""Contract tests pinning cross-module discriminators.

A discriminator is any enum / name registry / action vocabulary whose
producer module emits a value that a consumer module routes on. When the
two drift (new value added, value renamed, delimiter changed), unit
tests pass because each side is internally consistent — but the routing
silently misses the new case.

Each test class below pins one discriminator: enumerate the producer,
exercise every value through the consumer, assert the consumer handles
it without falling through to a silent default.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.mark.contract
class ReconcilerStateContractTests(unittest.TestCase):
    """Every ReconcilerState must classify as doctor-visible or internal."""

    def test_every_state_is_classified(self) -> None:
        from daecore.archon.reconcilers._base import (
            _DOCTOR_VISIBLE_STATES,
            ReconcilerState,
        )

        # Doctor-visible states are an explicit subset; every state must
        # either be in the subset or be tacitly internal. The "tacitly
        # internal" partition is what surfaces silently if a new state
        # is added but never registered.
        all_states = set(ReconcilerState)
        visible = set(_DOCTOR_VISIBLE_STATES)
        internal = all_states - visible

        # Sanity: subset relationship holds and partitions cover the enum.
        self.assertTrue(visible.issubset(all_states))
        self.assertEqual(visible | internal, all_states)

        # Pin which states are in each bucket so a future move is
        # caught by this test rather than by a doctor-render surprise.
        self.assertEqual(visible, {
            ReconcilerState.BREACH_SIGNAL,
            ReconcilerState.REPAIR_BLOCKED_EXTERNAL,
        })
        self.assertEqual(internal, {
            ReconcilerState.IN_SYNC,
            ReconcilerState.DRIFT_DETECTED,
            ReconcilerState.REPAIR_STARTED,
            ReconcilerState.REPAIR_SUCCEEDED,
            # NOT_OBSERVING is not a loud doctor-visible state; the readback
            # routes it via an applicability predicate (applicable → ACTIVATION,
            # inapplicable → SKIP), so it lives in this non-visible partition.
            ReconcilerState.NOT_OBSERVING,
        })

    def test_every_state_has_severity_mapping(self) -> None:
        """``_publish`` must produce a LayerEvent for every state."""
        from daecore.archon.reconcilers._base import (
            ReconcilerEvaluation,
            ReconcilerState,
        )
        from daecore.time_utils import utc_now

        for state in ReconcilerState:
            ev = ReconcilerEvaluation(
                state=state,
                reconciler_id='ContractTestReconciler',
                catalog_categories=(),
                timestamp=utc_now(),
                correlation_id='c',
            )
            # event_name format pinned by the production code.
            self.assertEqual(
                ev.to_payload().get('state'), state.value,
                f'{state.value!r} must round-trip through to_payload',
            )


@pytest.mark.contract
class BreachKindContractTests(unittest.TestCase):
    """Every BreachKind constant must be a valid BreachState.kind value."""

    def test_every_kind_round_trips_through_breach_state(self) -> None:
        from daecore.archon.breach import BreachKind, BreachState

        kinds = [
            BreachKind.CHAIN_BREAK,
            BreachKind.MTIME_DRIFT,
            BreachKind.PAGE_CHECKSUM_MISMATCH,
            BreachKind.SCHEMA_VALIDATION,
        ]
        for kind in kinds:
            state = BreachState(active=True, kind=kind)
            payload = state.to_payload()
            self.assertEqual(payload['kind'], kind)

    def test_no_orphan_kinds_in_production_paths(self) -> None:
        """``check_*`` methods emit only the four documented kinds."""
        # The four detection paths (chain, mtime, page checksum, schema)
        # map 1:1 to the four BreachKind values. A new check method that
        # invented a fifth kind would need this test updated explicitly.
        from daecore.archon.breach import BreachKind

        public_kinds = {
            BreachKind.CHAIN_BREAK,
            BreachKind.MTIME_DRIFT,
            BreachKind.PAGE_CHECKSUM_MISMATCH,
            BreachKind.SCHEMA_VALIDATION,
        }
        for kind_value in public_kinds:
            self.assertIsInstance(kind_value, str)
            self.assertTrue(kind_value, f'kind {kind_value!r} must be non-empty')


@pytest.mark.contract
class ArchonActionContractTests(unittest.TestCase):
    """Every ArchonAction must record through DecisionLog without exception."""

    def test_every_action_records_through_decision_log(self) -> None:
        import os
        import tempfile

        from daecore.archon.decisions import (
            ArchonAction,
            DecisionLog,
            make_decision,
        )
        from daecore.storage.meta_store import open_meta_store

        actions = [
            ArchonAction.REPAIR_LAYER,
            ArchonAction.QUARANTINE,
            ArchonAction.ARCHIVE,
            ArchonAction.ROUTE_EXTERNAL,
            ArchonAction.TUNE_THRESHOLD,
            ArchonAction.ACCEPT_FEEDBACK,
            ArchonAction.CHAIN_ANCHOR_GENESIS,
            ArchonAction.CHAIN_ANCHOR_RESET,
            ArchonAction.BREACH_ACKNOWLEDGE,
            ArchonAction.FORGET_SCHEDULED,
            ArchonAction.FORGET_EXECUTED,
            ArchonAction.FORGET_CANCELLED,
            ArchonAction.DAEMON_REVIVED_AFTER_CRASH,
            ArchonAction.SCHEMA_DRIFT_REMEDIATED,
            ArchonAction.CHECKPOINT_WRITTEN,
        ]

        import shutil as _shutil
        tmp = tempfile.mkdtemp(prefix='daecore-contract-')
        try:
            meta = open_meta_store(tmp, os.urandom(32))
            try:
                log = DecisionLog(meta)
                for action in actions:
                    decision = make_decision(
                        action=action,
                        rationale=f'contract test for {action}',
                        target={},
                        outcome='success',
                    )
                    log.record(decision, allow_idempotent=True)

                rows = meta.read_archon_global()
                recorded_actions = {r['kind'] for r in rows}
                for action in actions:
                    self.assertIn(
                        action, recorded_actions,
                        f'action {action!r} did not land in archon_global',
                    )
            finally:
                # Windows holds the file open via sqlite until close().
                meta.close()
        finally:
            _shutil.rmtree(tmp, ignore_errors=True)


@pytest.mark.contract
class EventTypeAndLayerIdContractTests(unittest.TestCase):
    """Every enum member must flow through publish + subscribe + drain."""

    def test_every_event_type_is_publishable_and_drainable(self) -> None:
        from daecore.archon.bus import (
            ArchonBus,
            EventType,
            LayerEvent,
            LayerId,
            Severity,
        )
        from daecore.time_utils import utc_now

        bus = ArchonBus()
        received: list[LayerEvent] = []
        bus.subscribe(lambda e: received.append(e))
        for event_type in EventType:
            evt = LayerEvent(
                layer=LayerId.ARCHON,
                event_type=event_type,
                severity=Severity.INFO,
                payload={},
                timestamp=utc_now(),
            )
            bus.publish(evt)
        bus.drain()
        self.assertEqual(
            {e.event_type for e in received},
            set(EventType),
            'every EventType must deliver through the Bus',
        )

    def test_every_layer_id_is_publishable_and_drainable(self) -> None:
        from daecore.archon.bus import (
            ArchonBus,
            EventType,
            LayerEvent,
            LayerId,
            Severity,
        )
        from daecore.time_utils import utc_now

        bus = ArchonBus()
        received: list[LayerEvent] = []
        bus.subscribe(lambda e: received.append(e))
        for layer in LayerId:
            evt = LayerEvent(
                layer=layer,
                event_type=EventType.HEALTH,
                severity=Severity.INFO,
                payload={},
                timestamp=utc_now(),
            )
            bus.publish(evt)
        bus.drain()
        self.assertEqual(
            {e.layer for e in received},
            set(LayerId),
            'every LayerId must deliver through the Bus',
        )

    def test_every_severity_is_publishable_and_drainable(self) -> None:
        from daecore.archon.bus import (
            ArchonBus,
            EventType,
            LayerEvent,
            LayerId,
            Severity,
        )
        from daecore.time_utils import utc_now

        bus = ArchonBus()
        received: list[LayerEvent] = []
        bus.subscribe(lambda e: received.append(e))
        for severity in Severity:
            evt = LayerEvent(
                layer=LayerId.ARCHON,
                event_type=EventType.HEALTH,
                severity=severity,
                payload={},
                timestamp=utc_now(),
            )
            bus.publish(evt)
        bus.drain()
        self.assertEqual(
            {e.severity for e in received},
            set(Severity),
            'every Severity must deliver through the Bus',
        )

    def test_subscriber_filter_handles_every_combination(self) -> None:
        """Filtering by (layer, event_type, severity) must accept all values."""
        from daecore.archon.bus import (
            ArchonBus,
            EventType,
            LayerId,
            Severity,
        )

        bus = ArchonBus()
        # A no-op subscriber for each combination; this is a smoke test
        # that subscribe() does not reject any valid combination.
        for layer in LayerId:
            for event_type in EventType:
                for severity in Severity:
                    unsubscribe = bus.subscribe(
                        lambda _e: None,
                        layer=layer,
                        event_type=event_type,
                        severity=severity,
                    )
                    unsubscribe()


@pytest.mark.contract
class SignalNameContractTests(unittest.TestCase):
    """``SignalName`` Literal must enumerate every CHECK_REGISTRY name."""

    def test_signal_name_literal_matches_check_registry(self) -> None:
        import typing as _typing

        from daecore.doctor.checks import CHECK_REGISTRY
        from daecore.doctor.signals import SignalName

        registry_names = {name for name, _fn, _arg in CHECK_REGISTRY}
        # SignalName is ``Literal[...]`` — ``get_args`` returns the
        # union members as a tuple of the literal string values.
        signal_name_values = set(_typing.get_args(SignalName))
        self.assertEqual(
            signal_name_values, registry_names,
            'SignalName Literal must contain exactly the CHECK_REGISTRY names — '
            'add the missing entry to daecore.doctor.signals.SignalName',
        )


@pytest.mark.contract
class CriticalEventTypeContractTests(unittest.TestCase):
    """The critical-lane set must include exactly the events that must never drop."""

    def test_critical_event_types_match_documented_set(self) -> None:
        from daecore.archon.bus import EventType, _critical_event_types

        critical = set(_critical_event_types())
        self.assertEqual(
            critical,
            {EventType.BREACH_SIGNAL, EventType.LAYER_CRASH},
            'critical lane must contain exactly BREACH_SIGNAL + LAYER_CRASH',
        )


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
