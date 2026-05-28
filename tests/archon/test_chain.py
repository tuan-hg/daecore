"""Chain hash protocol + walker tests."""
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


class ChainHashTests(unittest.TestCase):
    def test_compute_row_hash_deterministic(self) -> None:
        from daecore.archon.chain import GENESIS_PREV_HASH, compute_row_hash
        h1 = compute_row_hash(GENESIS_PREV_HASH, {'a': 1, 'b': 'x'})
        h2 = compute_row_hash(GENESIS_PREV_HASH, {'b': 'x', 'a': 1})  # different key order
        self.assertEqual(h1, h2, 'canonical JSON must be key-order-independent')
        self.assertEqual(len(h1), 64)

    def test_compute_row_hash_changes_with_payload(self) -> None:
        from daecore.archon.chain import GENESIS_PREV_HASH, compute_row_hash
        h1 = compute_row_hash(GENESIS_PREV_HASH, {'a': 1})
        h2 = compute_row_hash(GENESIS_PREV_HASH, {'a': 2})
        self.assertNotEqual(h1, h2)

    def test_compute_row_hash_rejects_invalid_prev_hash(self) -> None:
        from daecore.archon.chain import compute_row_hash
        with self.assertRaises(ValueError):
            compute_row_hash('short', {'a': 1})
        with self.assertRaises(ValueError):
            compute_row_hash(b'0' * 64, {'a': 1})  # type: ignore[arg-type]


class ChainValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        self._master = b'\xcc' * 32

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _build_meta_with_chain(self, n: int):
        """Build a meta store with ``n`` chained archon_global rows."""
        from daecore.archon.chain import GENESIS_PREV_HASH, compute_row_hash
        from daecore.archon.decisions import make_decision
        from daecore.memory.schema import format_time
        from daecore.storage.meta_store import open_meta_store

        meta = open_meta_store(self._tmp, self._master)
        prev = GENESIS_PREV_HASH
        decisions = []
        for i in range(n):
            d = make_decision(action='repair_layer', rationale=f'r{i}')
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
            decisions.append(d)
            prev = row_hash
        return meta, decisions

    def test_validate_chain_passes_on_clean_chain(self) -> None:
        from daecore.archon.chain import read_global_chain, validate_chain
        meta, _ = self._build_meta_with_chain(5)
        try:
            rows = read_global_chain(meta)
            validate_chain(rows)  # MUST NOT raise
        finally:
            meta.close()

    def test_validate_chain_raises_on_payload_tamper(self) -> None:
        """Mutate a payload field; chain validation must detect the divergence."""
        from daecore.archon.chain import ChainBreakError, read_global_chain, validate_chain
        meta, _ = self._build_meta_with_chain(3)
        try:
            # Tamper: change the SECOND row's payload via direct UPDATE.
            conn = meta._connection()
            conn.execute(
                "UPDATE archon_global SET payload = ? WHERE id = 2",
                ('{"action":"tampered"}',),
            )
            conn.commit()
            rows = read_global_chain(meta)
            with self.assertRaises(ChainBreakError) as ctx:
                validate_chain(rows)
            self.assertEqual(ctx.exception.row_index, 1)  # 0-indexed
            self.assertEqual(ctx.exception.stream, 'archon_global')
        finally:
            meta.close()

    def test_validate_chain_raises_on_prev_hash_break(self) -> None:
        from daecore.archon.chain import ChainBreakError, read_global_chain, validate_chain
        meta, _ = self._build_meta_with_chain(3)
        try:
            # Break: change the second row's prev_hash to garbage.
            conn = meta._connection()
            conn.execute(
                "UPDATE archon_global SET prev_hash = ? WHERE id = 2",
                ('f' * 64,),
            )
            conn.commit()
            rows = read_global_chain(meta)
            with self.assertRaises(ChainBreakError) as ctx:
                validate_chain(rows)
            self.assertEqual(ctx.exception.row_index, 1)
        finally:
            meta.close()

    def test_empty_chain_validates_silently(self) -> None:
        from daecore.archon.chain import validate_chain
        # Empty input must pass without raising.
        validate_chain([])

    def test_pre_chain_stream_validates_silently(self) -> None:
        """A stream where every row has row_hash='' is treated as pre-chain."""
        from daecore.archon.chain import ChainRow, validate_chain
        rows = [
            ChainRow(row_index=0, decision_id='AD-1', timestamp='2026-05-27T10:00:00Z', prev_hash='', row_hash='', payload={'a': 1}),
            ChainRow(row_index=1, decision_id='AD-2', timestamp='2026-05-27T10:01:00Z', prev_hash='', row_hash='', payload={'a': 2}),
        ]
        validate_chain(rows)  # MUST NOT raise

    def test_latest_row_hash_returns_genesis_when_empty(self) -> None:
        from daecore.archon.chain import GENESIS_PREV_HASH, latest_row_hash
        self.assertEqual(latest_row_hash([]), GENESIS_PREV_HASH)

    def test_chain_anchor_walk_segments(self) -> None:
        """Walker splits a stream at anchor timestamps into named segments."""
        from daecore.archon.chain import ChainRow, chain_anchor_walk
        rows = [
            ChainRow(0, 'AD-1', '2026-05-27T10:00:00Z', '0' * 64, 'a' * 64, {}),
            ChainRow(1, 'AD-2', '2026-05-27T10:01:00Z', 'a' * 64, 'b' * 64, {}),
            ChainRow(2, 'AD-3', '2026-05-27T11:00:00Z', 'b' * 64, 'c' * 64, {}),
            ChainRow(3, 'AD-4', '2026-05-27T11:01:00Z', 'c' * 64, 'd' * 64, {}),
        ]
        anchors = [
            {
                'anchor_id': 'anchor-1',
                'timestamp': '2026-05-27T10:30:00Z',
                'new_segment_id': 'seg-002',
                'reason': 'post-restore',
            },
        ]
        segments = chain_anchor_walk(rows, anchors)
        self.assertEqual(len(segments), 2)
        # First segment has rows at 10:00 and 10:01.
        seg_id_1, rows_1 = segments[0]
        self.assertEqual(seg_id_1, 'seg-001')
        self.assertEqual(len(rows_1), 2)
        # Second segment has rows at 11:00 and 11:01 (after anchor at 10:30).
        seg_id_2, rows_2 = segments[1]
        self.assertEqual(seg_id_2, 'seg-002')
        self.assertEqual(len(rows_2), 2)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
