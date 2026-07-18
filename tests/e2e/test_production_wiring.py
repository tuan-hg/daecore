"""End-to-end tests for the five production wiring paths.

Each test exercises a composed path from daemon startup through the
operator-visible effect — the level wiring-gap defects surface at when
unit-level mocks bypass the production composition.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tests._helpers.e2e_daemon import spawn_daemon  # noqa: E402


@pytest.mark.e2e
class ChainTamperRefusesRecallTests(unittest.TestCase):
    """Detected breach must refuse subsequent recall via the MCP guard."""

    def test_seeded_breach_blocks_guarded_recall_tool(self) -> None:
        from daecore.server.tool_runtime import McpError, mcp_tool_guard

        with spawn_daemon() as daemon:
            daemon.seed_breach()

            @mcp_tool_guard('recall_memory', breach_check=True)
            def _recall(query: str) -> str:
                return f'hit:{query}'

            with self.assertRaises(McpError) as ctx:
                daemon.call_guarded_tool(_recall, 'q')

            error_data = ctx.exception.error.data or {}
            self.assertTrue(error_data.get('breach_active'))
            self.assertEqual(error_data.get('kind'), 'page_checksum_mismatch')


@pytest.mark.e2e
class ReconcilerLoopPublishesStateTests(unittest.TestCase):
    """Loop must publish ``RECONCILER_STATE`` events through the Bus."""

    def test_each_cycle_publishes_one_event_per_reconciler(self) -> None:
        from daecore.archon.bus import EventType

        with spawn_daemon() as daemon:
            received: list = []
            bus = daemon.bus()
            self.assertIsNotNone(bus)
            bus.subscribe(
                lambda evt: received.append(evt),
                event_type=EventType.RECONCILER_STATE,
            )
            daemon.wait_for_cycle(n=1)
            # Drain thread fires every 1s — give it a tick beyond the
            # cycle for delivery.
            import time as _time
            _time.sleep(1.2)
            reconciler_ids = set(daemon.registry.reconciler_ids())
            event_reconciler_ids = {e.reconciler_id for e in received}
            self.assertEqual(
                event_reconciler_ids, reconciler_ids,
                'every reconciler must publish a state event each cycle',
            )


@pytest.mark.e2e
class BreachAcknowledgeWritesAnchorTests(unittest.TestCase):
    """``acknowledge`` must clear the sentinel AND write a chain_anchor row."""

    def test_acknowledge_with_meta_store_writes_anchor_and_clears(self) -> None:
        from daecore.archon.breach import BreachWatcher
        from daecore.archon.decisions import DecisionLog

        with spawn_daemon(master_key=os.urandom(32)) as daemon:
            meta = daemon.meta_store()
            self.assertIsNotNone(meta, 'meta_store must attach when master_key provided')

            daemon.seed_breach()
            self.assertTrue(daemon.current_sentinel().active)

            decision_log = DecisionLog(meta)
            watcher = BreachWatcher(daemon.home)
            cleared = watcher.acknowledge(
                reason='operator confirmed post-incident audit',
                meta_store=meta,
                decision_log=decision_log,
            )
            self.assertFalse(cleared.active)
            self.assertFalse(daemon.current_sentinel().active)

            anchors = meta.read_chain_anchors()
            self.assertEqual(len(anchors), 1, 'one chain_anchor row expected')
            self.assertIn('breach_acknowledge', anchors[0]['reason'])

    def test_acknowledge_is_idempotent_under_retry(self) -> None:
        """Retries against IDENTICAL prior state collapse to one anchor + one decision.

        Idempotency hinges on the deterministic uuid5 derived from
        ``(reason, detected_at, kind, stream, row_index)``. To exercise
        it the test re-writes the sentinel directly with the SAME state
        each retry — re-seeding via ``check_page_checksum`` would mint
        a fresh ``detected_at`` and the idempotent collapse would never
        be hit.
        """
        from daecore.archon.breach import BreachKind, BreachState, BreachWatcher
        from daecore.archon.decisions import DecisionLog

        fixed_state = BreachState(
            active=True,
            kind=BreachKind.PAGE_CHECKSUM_MISMATCH,
            stream='archon_global',
            row_index=7,
            detected_at='2026-05-28T00:00:00Z',
            detail='e2e idempotency fixed seed',
        )

        with spawn_daemon(master_key=os.urandom(32)) as daemon:
            meta = daemon.meta_store()
            decision_log = DecisionLog(meta)
            watcher = BreachWatcher(daemon.home)

            for _ in range(3):
                watcher._persist_state(fixed_state)
                watcher.acknowledge(
                    reason='e2e idempotency retry',
                    meta_store=meta,
                    decision_log=decision_log,
                )

            anchors = meta.read_chain_anchors()
            self.assertEqual(
                len(anchors), 1,
                f'idempotency broken: {len(anchors)} anchors after 3 retries',
            )
            rows = meta.read_archon_global()
            ack_rows = [r for r in rows if r['kind'] == 'breach_acknowledge']
            self.assertEqual(
                len(ack_rows), 1,
                f'idempotency broken: {len(ack_rows)} ack decisions after 3 retries',
            )


@pytest.mark.e2e
class BusDrainDeliversDecisionToAuditTests(unittest.TestCase):
    """DECISION events on the Bus must be persisted by the audit subscriber."""

    def test_published_decision_lands_in_archon_global(self) -> None:
        from daecore.archon.bus import EventType, LayerEvent, LayerId, Severity
        from daecore.archon.decisions import ArchonAction, make_decision
        from daecore.time_utils import utc_now

        with spawn_daemon(master_key=os.urandom(32)) as daemon:
            meta = daemon.meta_store()
            self.assertIsNotNone(meta)
            before = len(meta.read_archon_global())

            decision = make_decision(
                action=ArchonAction.TUNE_THRESHOLD,
                rationale='e2e drain test',
                target={'param': 'value'},
                outcome='success',
            )
            evt = LayerEvent(
                layer=LayerId.ARCHON,
                event_type=EventType.DECISION,
                severity=Severity.INFO,
                payload={'decision': decision},
                timestamp=utc_now(),
            )
            daemon.bus().publish(evt)

            # Drain runs every 1s. Wait for delivery + audit-log write.
            import time as _time
            _time.sleep(1.5)
            after = len(meta.read_archon_global())
            self.assertEqual(after, before + 1, 'drain must persist the DECISION row')


@pytest.mark.e2e
class DoctorFindingRoutesCorrectlyTests(unittest.TestCase):
    """Real check-emitted DoctorFinding names route to the right partition."""

    def test_production_check_name_routes_to_breach_bucket(self) -> None:
        from daecore.doctor.checks import CHECK_REGISTRY
        from daecore.doctor.signals import DoctorFinding
        from daecore.doctor.three_state import partition_findings

        # page-checksum-mismatch is the canonical breach signal. Pull
        # its name from the live registry — any future rename to a form
        # the partition doesn't recognize would surface here, not
        # later in manual review.
        page_checksum_name = next(
            (name for name, _fn, _arg in CHECK_REGISTRY if 'page-checksum' in name),
            None,
        )
        self.assertIsNotNone(page_checksum_name, 'page-checksum check missing from registry')

        finding = DoctorFinding(
            name=page_checksum_name,
            status='FAIL',
            message='synthetic breach for partition routing test',
        )
        view = partition_findings([finding])
        self.assertEqual(
            len(view.breach_signals), 1,
            f'{page_checksum_name!r} must route to BREACH bucket, '
            f'not upstream-patch; view={view!r}',
        )


if __name__ == '__main__':  # pragma: no cover
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(canonical_store_authority):
    """Breach-acknowledge wiring writes meta-store anchors through guarded
    writers that refuse without an admitted operation."""
    yield
