"""Breach detection + acknowledgement tests."""
from __future__ import annotations

import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class BreachWatcherTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        self._master = b'\xdd' * 32

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _acknowledge(self, watcher, *, reason: str):
        from daecore.archon.decisions import DecisionLog
        from daecore.storage.meta_store import open_meta_store

        meta = open_meta_store(self._tmp, self._master)
        try:
            return watcher.acknowledge(
                reason=reason,
                meta_store=meta,
                decision_log=DecisionLog(meta),
            )
        finally:
            meta.close()

    def _seed_chain(self, n: int):
        """Seed a chained meta store with ``n`` clean global rows."""
        from daecore.archon.chain import GENESIS_PREV_HASH, compute_row_hash
        from daecore.archon.decisions import make_decision
        from daecore.storage.meta_store import open_meta_store
        from daecore.time_utils import format_time

        meta = open_meta_store(self._tmp, self._master)
        prev = GENESIS_PREV_HASH
        for i in range(n):
            d = make_decision(action='repair_layer', rationale=f'seed-{i}')
            payload = d.to_payload()
            row_hash = compute_row_hash(prev, payload)
            meta.append_archon_global(
                decision_id=d.decision_id,
                kind=d.action,
                severity=d.severity,
                payload=payload,
                timestamp=format_time(d.timestamp),
                prev_hash=prev,
                row_hash=row_hash,
            )
            prev = row_hash
        return meta

    # ------------------------------------------------------------------
    # Default state — healthy + sentinel absent
    # ------------------------------------------------------------------

    def test_default_state_is_healthy(self) -> None:
        from daecore.archon.breach import BreachWatcher
        w = BreachWatcher(self._tmp)
        state = w.current_state()
        self.assertFalse(state.active)
        self.assertIsNone(state.kind)

    def test_assert_recall_allowed_passes_when_healthy(self) -> None:
        from daecore.archon.breach import BreachWatcher
        w = BreachWatcher(self._tmp)
        # MUST NOT raise.
        w.assert_recall_allowed()

    # ------------------------------------------------------------------
    # Chain-break detection
    # ------------------------------------------------------------------

    def test_chain_break_triggers_breach(self) -> None:
        """Tamper a row's payload; check_global_chain detects the break."""
        from daecore.archon.breach import BreachKind, BreachWatcher
        meta = self._seed_chain(3)
        try:
            # Tamper.
            conn = meta._connection()
            conn.execute(
                "UPDATE archon_global SET payload = ? WHERE id = 2",
                ('{"action":"tampered"}',),
            )
            conn.commit()
            w = BreachWatcher(self._tmp)
            state = w.check_global_chain(meta)
            self.assertTrue(state.active)
            self.assertEqual(state.kind, BreachKind.CHAIN_BREAK)
            self.assertEqual(state.stream, 'archon_global')
            self.assertEqual(state.row_index, 1)
        finally:
            meta.close()

    def test_breach_state_persists_to_sentinel(self) -> None:
        """After detection, sentinel file exists; survives BreachWatcher rebuild."""
        from daecore.archon.breach import BREACH_SENTINEL_FILENAME, BreachWatcher
        meta = self._seed_chain(2)
        try:
            conn = meta._connection()
            conn.execute(
                "UPDATE archon_global SET row_hash = ? WHERE id = 2",
                ('f' * 64,),
            )
            conn.commit()
            w = BreachWatcher(self._tmp)
            w.check_global_chain(meta)
            sentinel = self._tmp / BREACH_SENTINEL_FILENAME
            self.assertTrue(sentinel.exists())
            # Fresh watcher reads the same breach state.
            w2 = BreachWatcher(self._tmp)
            state = w2.current_state()
            self.assertTrue(state.active)
        finally:
            meta.close()

    def test_assert_recall_allowed_refuses_when_active(self) -> None:
        from daecore.archon.breach import BreachRefusedError, BreachWatcher
        meta = self._seed_chain(2)
        try:
            conn = meta._connection()
            conn.execute(
                "UPDATE archon_global SET row_hash = ? WHERE id = 2",
                ('f' * 64,),
            )
            conn.commit()
            w = BreachWatcher(self._tmp)
            w.check_global_chain(meta)
            with self.assertRaises(BreachRefusedError) as ctx:
                w.assert_recall_allowed()
            self.assertTrue(ctx.exception.state.active)
        finally:
            meta.close()

    # ------------------------------------------------------------------
    # mtime-drift detection
    # ------------------------------------------------------------------

    def test_mtime_drift_baseline_records_silently(self) -> None:
        """First call to baseline_mtime records mtime without flagging."""
        from daecore.archon.breach import BreachWatcher
        target = self._tmp / 'store.enc'
        target.write_bytes(b'x' * 100)
        w = BreachWatcher(self._tmp)
        w.baseline_mtime(target)
        state = w.check_mtime_drift([target])
        self.assertFalse(state.active)

    def test_mtime_drift_detects_out_of_band_mutation(self) -> None:
        from daecore.archon.breach import BreachKind, BreachWatcher
        target = self._tmp / 'store.enc'
        target.write_bytes(b'x' * 100)
        w = BreachWatcher(self._tmp)
        w.baseline_mtime(target)
        # Sleep to ensure mtime delta is observable; touch the file.
        time.sleep(0.05)
        target.write_bytes(b'y' * 100)
        state = w.check_mtime_drift([target])
        self.assertTrue(state.active)
        self.assertEqual(state.kind, BreachKind.MTIME_DRIFT)
        self.assertIn(str(target), state.affected_paths)

    # ------------------------------------------------------------------
    # Page-checksum mismatch
    # ------------------------------------------------------------------

    def test_page_checksum_mismatch_triggers_breach(self) -> None:
        """Stub verifier returning False triggers a page-checksum breach."""
        from daecore.archon.breach import BreachKind, BreachWatcher
        w = BreachWatcher(self._tmp)

        def stub_verifier(_conn: object) -> bool:
            return False

        state = w.check_page_checksum(
            conn=None, verifier=stub_verifier, affected_path='store.enc',
        )
        self.assertTrue(state.active)
        self.assertEqual(state.kind, BreachKind.PAGE_CHECKSUM_MISMATCH)
        self.assertEqual(state.affected_paths, ('store.enc',))

    def test_page_checksum_verifier_exception_treated_as_breach(self) -> None:
        from daecore.archon.breach import BreachKind, BreachWatcher
        w = BreachWatcher(self._tmp)

        def bad_verifier(_conn: object) -> bool:
            raise RuntimeError('cipher_integrity_check failed')

        state = w.check_page_checksum(conn=None, verifier=bad_verifier)
        self.assertTrue(state.active)
        self.assertEqual(state.kind, BreachKind.PAGE_CHECKSUM_MISMATCH)

    # ------------------------------------------------------------------
    # Acknowledgement flow
    # ------------------------------------------------------------------

    def test_acknowledge_clears_breach(self) -> None:
        from daecore.archon.breach import BREACH_SENTINEL_FILENAME, BreachWatcher
        # Manually inject a breach via a stub verifier.
        w = BreachWatcher(self._tmp)
        w.check_page_checksum(conn=None, verifier=lambda _c: False)
        self.assertTrue(w.current_state().active)
        # Acknowledge with a reason.
        ack = self._acknowledge(
            w, reason='Operator verified false-positive after restore'
        )
        self.assertFalse(ack.active)
        self.assertEqual(ack.acknowledged_reason, 'Operator verified false-positive after restore')
        self.assertIsNotNone(ack.acknowledged_at)
        # Sentinel removed.
        self.assertFalse((self._tmp / BREACH_SENTINEL_FILENAME).exists())
        # current_state reflects healthy.
        self.assertFalse(w.current_state().active)

    def test_acknowledge_reports_failure_when_sentinel_cannot_be_cleared(self) -> None:
        from daecore.archon.breach import BREACH_SENTINEL_FILENAME, BreachWatcher
        w = BreachWatcher(self._tmp)
        w.check_page_checksum(conn=None, verifier=lambda _c: False)
        self.assertTrue(w.current_state().active)

        original_unlink = Path.unlink

        def blocked_unlink(path_self: Path, *args, **kwargs):
            if path_self.name == BREACH_SENTINEL_FILENAME:
                raise PermissionError('sentinel held by another process')
            return original_unlink(path_self, *args, **kwargs)

        with patch('pathlib.Path.unlink', blocked_unlink):
            with self.assertRaises(RuntimeError) as ctx:
                self._acknowledge(
                    w, reason='operator verified false-positive after restore'
                )
        self.assertIn('breach sentinel still active', str(ctx.exception).lower())
        self.assertTrue(w.current_state().active)

    def test_acknowledge_requires_non_empty_reason(self) -> None:
        from daecore.archon.breach import BreachWatcher
        w = BreachWatcher(self._tmp)
        w.check_page_checksum(conn=None, verifier=lambda _c: False)
        with self.assertRaises(ValueError):
            self._acknowledge(w, reason='')
        with self.assertRaises(ValueError):
            self._acknowledge(w, reason='   ')
        # Breach still active after refused acknowledgements.
        self.assertTrue(w.current_state().active)

    def test_acknowledge_requires_durable_audit_stores(self) -> None:
        from daecore.archon.breach import BreachWatcher

        w = BreachWatcher(self._tmp)
        w.check_page_checksum(conn=None, verifier=lambda _c: False)
        with self.assertRaises(ValueError):
            w.acknowledge(
                reason='operator verified false-positive',
                meta_store=None,
                decision_log=None,
            )
        self.assertTrue(w.current_state().active)

    def test_acknowledge_is_idempotent_when_healthy(self) -> None:
        from daecore.archon.breach import BreachWatcher
        w = BreachWatcher(self._tmp)
        state = self._acknowledge(w, reason='no-op call')
        self.assertFalse(state.active)

    def test_acknowledge_writes_decision_and_chain_anchor(self) -> None:
        """acknowledge() with meta_store + decision_log MUST persist:
          - one ``breach_acknowledge`` decision in archon_global
          - one chain_anchor record in chain_anchors
        BEFORE the sentinel is cleared. Without either record, a
        tamper incident can be unlocked and disappear from durable state.
        """
        from daecore.archon.breach import BreachWatcher
        from daecore.archon.decisions import ArchonAction, DecisionLog
        from daecore.storage.meta_store import open_meta_store
        meta = open_meta_store(self._tmp, self._master)
        log = DecisionLog(meta)
        w = BreachWatcher(self._tmp)
        try:
            # Seed breach.
            w.check_page_checksum(conn=None, verifier=lambda _c: False)
            self.assertTrue(w.current_state().active)
            # Acknowledge with durable writes.
            ack = w.acknowledge(
                reason='operator verified false-positive after restore',
                meta_store=meta,
                decision_log=log,
            )
            self.assertFalse(ack.active)
            # Durable decision present.
            decisions = meta.read_archon_global(kind=ArchonAction.BREACH_ACKNOWLEDGE)
            self.assertEqual(len(decisions), 1)
            self.assertIn('operator verified false-positive', decisions[0]['payload']['rationale'])
            self.assertEqual(
                decisions[0]['payload']['target']['breach_kind'],
                'page_checksum_mismatch',
            )
            # Chain anchor reset present.
            anchors = meta.read_chain_anchors()
            self.assertEqual(len(anchors), 1)
            self.assertTrue(anchors[0]['reason'].startswith('breach_acknowledge:'))
        finally:
            meta.close()

    def test_acknowledge_decision_chains_into_global_audit(self) -> None:
        """The breach_acknowledge decision must be chain-hashed like every
        other decision (Fix 1 composition). validate_chain over the
        archon_global stream MUST pass after acknowledgement."""
        from daecore.archon.breach import BreachWatcher
        from daecore.archon.chain import read_global_chain, validate_chain
        from daecore.archon.decisions import DecisionLog
        from daecore.storage.meta_store import open_meta_store
        meta = open_meta_store(self._tmp, self._master)
        log = DecisionLog(meta)
        w = BreachWatcher(self._tmp)
        try:
            w.check_page_checksum(conn=None, verifier=lambda _c: False)
            w.acknowledge(
                reason='operator note',
                meta_store=meta,
                decision_log=log,
            )
            # validate_chain MUST NOT raise — the acknowledgement row
            # carries a real prev_hash + row_hash via Fix 1.
            validate_chain(read_global_chain(meta))
        finally:
            meta.close()


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
