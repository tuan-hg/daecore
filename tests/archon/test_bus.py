"""ArchonBus tests.

Covers fire-and-forget publish semantics, severity routing, correlation_id
propagation, backpressure on overflow, critical-event preservation under
overflow, subscriber crash isolation, queue ordering, and drain protocol.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class ArchonBusTests(unittest.TestCase):
    def setUp(self) -> None:
        from daecore.archon.bus import ArchonBus
        self.bus = ArchonBus()

    # ------------------------------------------------------------------
    # Fire-and-forget + subscribe + drain
    # ------------------------------------------------------------------

    def test_publish_is_non_blocking_and_subscriber_receives_on_drain(self) -> None:
        from daecore.archon.bus import EventType, LayerId, Severity, event
        received: list = []
        self.bus.subscribe(received.append)

        evt = event(
            layer=LayerId.ARCHON,
            event_type=EventType.HEALTH,
            severity=Severity.INFO,
            payload={'msg': 'tick'},
        )
        self.bus.publish(evt)
        # Subscriber must NOT have been invoked yet — dispatch is during drain.
        self.assertEqual(received, [])

        dispatched = self.bus.drain()
        self.assertEqual(dispatched, 1)
        self.assertEqual(len(received), 1)
        self.assertIs(received[0], evt)

    def test_subscribe_layer_filter_only_matching_events_dispatched(self) -> None:
        from daecore.archon.bus import EventType, LayerId, event
        retrieval: list = []
        scanner: list = []
        self.bus.subscribe(retrieval.append, layer=LayerId.RETRIEVAL)
        self.bus.subscribe(scanner.append, layer=LayerId.SCANNER)

        self.bus.publish(event(layer=LayerId.RETRIEVAL, event_type=EventType.METRIC))
        self.bus.publish(event(layer=LayerId.SCANNER, event_type=EventType.HEALTH))
        self.bus.publish(event(layer=LayerId.RETRIEVAL, event_type=EventType.METRIC))

        self.bus.drain()
        self.assertEqual(len(retrieval), 2)
        self.assertEqual(len(scanner), 1)

    def test_subscribe_severity_filter(self) -> None:
        from daecore.archon.bus import EventType, LayerId, Severity, event
        critical_only: list = []
        self.bus.subscribe(critical_only.append, severity=Severity.CRITICAL)
        self.bus.publish(event(layer=LayerId.API, event_type=EventType.LAYER_CRASH, severity=Severity.CRITICAL))
        self.bus.publish(event(layer=LayerId.API, event_type=EventType.HEALTH, severity=Severity.INFO))
        self.bus.publish(event(layer=LayerId.API, event_type=EventType.METRIC, severity=Severity.WARN))
        self.bus.drain()
        self.assertEqual(len(critical_only), 1)
        self.assertIs(critical_only[0].severity, Severity.CRITICAL)

    def test_subscribe_reconciler_id_filter(self) -> None:
        from daecore.archon.bus import EventType, LayerId, event
        chain_only: list = []
        self.bus.subscribe(chain_only.append, reconciler_id='ChainIntegrityReconciler')

        self.bus.publish(event(
            layer=LayerId.ARCHON,
            event_type=EventType.RECONCILER_STATE,
            reconciler_id='ChainIntegrityReconciler',
            payload={'state': 'IN_SYNC'},
        ))
        self.bus.publish(event(
            layer=LayerId.ARCHON,
            event_type=EventType.RECONCILER_STATE,
            reconciler_id='DoctorSignalReconciler',
            payload={'state': 'DRIFT_DETECTED'},
        ))

        self.bus.drain()
        self.assertEqual(len(chain_only), 1)
        self.assertEqual(chain_only[0].reconciler_id, 'ChainIntegrityReconciler')

    # ------------------------------------------------------------------
    # Backpressure: routine overflow drops oldest; critical never dropped
    # ------------------------------------------------------------------

    def test_routine_overflow_drops_oldest_silently(self) -> None:
        from daecore.archon.bus import ArchonBus, EventType, LayerId, event
        bus = ArchonBus(maxlen=3)
        for i in range(5):
            bus.publish(event(
                layer=LayerId.ARCHON,
                event_type=EventType.METRIC,
                payload={'i': i},
            ))
        # Overflow counter incremented for the 2 dropped events.
        self.assertEqual(bus.overflow_count, 2)
        # Only the 3 most-recent events remain.
        seen: list = []
        bus.subscribe(seen.append)
        bus.drain()
        self.assertEqual([e.payload['i'] for e in seen], [2, 3, 4])

    def test_critical_events_never_dropped_under_overflow(self) -> None:
        """Critical lane is uncapped; LAYER_CRASH / BREACH_SIGNAL survive."""
        from daecore.archon.bus import ArchonBus, EventType, LayerId, Severity, event
        bus = ArchonBus(maxlen=2)
        for i in range(10):
            bus.publish(event(
                layer=LayerId.API,
                event_type=EventType.LAYER_CRASH,
                severity=Severity.CRITICAL,
                payload={'crash_id': i},
            ))
        for i in range(10):
            bus.publish(event(
                layer=LayerId.ARCHON,
                event_type=EventType.METRIC,
                payload={'i': i},
            ))
        # Routine queue overflowed (10 → maxlen=2 → 8 dropped).
        self.assertEqual(bus.overflow_count, 8)
        # Critical lane preserved all 10 crash events.
        seen: list = []
        bus.subscribe(seen.append)
        bus.drain()
        crash_events = [e for e in seen if e.event_type is EventType.LAYER_CRASH]
        self.assertEqual(len(crash_events), 10)

    # ------------------------------------------------------------------
    # Critical drains BEFORE routine; subscriber-exception isolation
    # ------------------------------------------------------------------

    def test_critical_events_drain_before_routine(self) -> None:
        """Critical lane has priority — drain pops it before bounded queue."""
        from daecore.archon.bus import EventType, LayerId, Severity, event
        ordered: list = []
        self.bus.subscribe(ordered.append)
        self.bus.publish(event(layer=LayerId.API, event_type=EventType.METRIC, payload={'tag': 'r1'}))
        self.bus.publish(event(
            layer=LayerId.API, event_type=EventType.BREACH_SIGNAL,
            severity=Severity.CRITICAL, payload={'tag': 'c1'},
        ))
        self.bus.publish(event(layer=LayerId.API, event_type=EventType.METRIC, payload={'tag': 'r2'}))
        self.bus.drain()
        # The critical event must arrive first regardless of publish order.
        self.assertEqual(ordered[0].payload['tag'], 'c1')

    def test_failing_subscriber_does_not_block_others(self) -> None:
        from daecore.archon.bus import EventType, LayerId, event
        good_seen: list = []

        def bad_subscriber(_evt) -> None:
            raise RuntimeError('subscriber blew up')

        self.bus.subscribe(bad_subscriber)
        self.bus.subscribe(good_seen.append)
        self.bus.publish(event(layer=LayerId.ARCHON, event_type=EventType.METRIC))
        # drain() must NOT raise.
        dispatched = self.bus.drain()
        self.assertEqual(dispatched, 1)
        # Good subscriber still received the event.
        self.assertEqual(len(good_seen), 1)

    # ------------------------------------------------------------------
    # Correlation propagation + drain_one helper + counters + unsubscribe
    # ------------------------------------------------------------------

    def test_correlation_id_propagates_to_subscribers(self) -> None:
        from daecore.archon.bus import EventType, LayerId, event
        captured: list = []
        self.bus.subscribe(captured.append)
        self.bus.publish(event(
            layer=LayerId.ARCHON,
            event_type=EventType.DECISION,
            correlation_id='corr-bus-001',
            causality_parent_event_id='evt-trigger-001',
        ))
        self.bus.drain()
        self.assertEqual(captured[0].correlation_id, 'corr-bus-001')
        self.assertEqual(captured[0].causality_parent_event_id, 'evt-trigger-001')

    def test_drain_one_pops_single_event(self) -> None:
        from daecore.archon.bus import EventType, LayerId, event
        for i in range(3):
            self.bus.publish(event(layer=LayerId.ARCHON, event_type=EventType.METRIC, payload={'i': i}))
        e1 = self.bus.drain_one()
        e2 = self.bus.drain_one()
        e3 = self.bus.drain_one()
        e4 = self.bus.drain_one()
        self.assertIsNotNone(e1)
        self.assertIsNotNone(e2)
        self.assertIsNotNone(e3)
        self.assertIsNone(e4)
        # Order preserved.
        self.assertEqual([e1.payload['i'], e2.payload['i'], e3.payload['i']], [0, 1, 2])

    def test_counters_and_snapshot(self) -> None:
        from daecore.archon.bus import EventType, LayerId, event
        for _ in range(5):
            self.bus.publish(event(layer=LayerId.ARCHON, event_type=EventType.METRIC))
        snap_before = self.bus.snapshot()
        self.assertEqual(snap_before['published'], 5)
        self.assertEqual(snap_before['dispatched'], 0)
        self.assertEqual(snap_before['pending_routine'], 5)
        self.assertEqual(snap_before['subscriber_count'], 0)

        seen: list = []
        unsub = self.bus.subscribe(seen.append)
        self.bus.drain()
        snap_after = self.bus.snapshot()
        self.assertEqual(snap_after['dispatched'], 5)
        self.assertEqual(snap_after['pending_routine'], 0)
        self.assertEqual(snap_after['subscriber_count'], 1)

        # Unsubscribe + publish a new event → subscriber MUST NOT see it.
        unsub()
        snap_after_unsub = self.bus.snapshot()
        self.assertEqual(snap_after_unsub['subscriber_count'], 0)
        self.bus.publish(event(layer=LayerId.ARCHON, event_type=EventType.METRIC))
        self.bus.drain()
        # seen list size unchanged from before the new publish.
        self.assertEqual(len(seen), 5)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
