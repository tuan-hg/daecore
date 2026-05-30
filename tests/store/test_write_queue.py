"""Unit + property tests for the WriteQueue WAL / MemTable.

Named defect classes: crash-safe buffering (a write that returned must
survive replay; a tombstoned or corrupt line must not) and MemTable bound
enforcement (entry + byte caps, including the dedup byte-delta path). The
queue is a single class with no cross-module discriminator and no daemon
composition, so unit + property are the tiers that earn their place.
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

from daecore.store.write_queue import MemTableFullError, WriteQueue  # noqa: E402

_PROFILE = settings(max_examples=40, deadline=2000)


class _FakeMemoryStore:
    """Captures remember() calls so drain behaviour can be asserted."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def remember(self, **kwargs) -> None:
        self.calls.append(kwargs)


def _record(rec_id: str, content: str = 'body') -> dict:
    return {'id': rec_id, 'content': content, 'types': ['observation'], 'confidence': 0.7}


class WriteQueueTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = Path(tempfile.mkdtemp(prefix='daecore-wq-'))
        self._wal = self._dir / 'wq.wal.jsonl'

    def tearDown(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)

    def _queue(self, **kwargs) -> WriteQueue:
        kwargs.setdefault('_start_drainer', False)
        return WriteQueue(self._wal, **kwargs)


class WriteAndReadTests(WriteQueueTestBase):
    def test_write_then_get(self) -> None:
        q = self._queue()
        q.write(_record('a', 'hello'))
        self.assertEqual(q.get('a')['content'], 'hello')
        self.assertEqual(q.memtable_size(), (1, len(b'hello')))

    def test_write_requires_id(self) -> None:
        q = self._queue()
        with self.assertRaises(ValueError):
            q.write({'content': 'no id'})

    def test_dedup_keeps_one_entry_last_write_wins(self) -> None:
        q = self._queue()
        q.write(_record('a', 'first'))
        q.write(_record('a', 'second'))
        self.assertEqual(q.memtable_size()[0], 1)
        self.assertEqual(q.get('a')['content'], 'second')

    def test_scan_returns_searcher_row_shape(self) -> None:
        q = self._queue()
        q.write(_record('a', 'alpha beta'))
        [row] = q.scan('beta')
        # Row shape must mirror SemanticSearcher results for the server union.
        for field in ('chunk_id', 'text', 'content', 'source', 'score', 'scope'):
            self.assertIn(field, row)
        self.assertEqual(row['chunk_id'], 'a')
        self.assertEqual(row['source'], 'memory')


class CapEnforcementTests(WriteQueueTestBase):
    def test_entry_cap_raises_and_does_not_write_wal(self) -> None:
        q = self._queue(max_entries=2)
        q.write(_record('a'))
        q.write(_record('b'))
        with self.assertRaises(MemTableFullError):
            q.write(_record('c'))
        # Backpressure, not data loss: the rejected record is absent and a
        # fresh replay over the WAL never resurrects it.
        self.assertEqual(q.memtable_size()[0], 2)
        replayed = self._queue(max_entries=2)
        self.assertIsNone(replayed.get('c'))

    def test_byte_cap_raises(self) -> None:
        q = self._queue(max_bytes=10)
        q.write(_record('a', '12345'))
        with self.assertRaises(MemTableFullError):
            q.write(_record('b', '123456'))  # 5 + 6 = 11 > 10

    def test_dedup_larger_replacement_past_byte_cap_rejected(self) -> None:
        q = self._queue(max_bytes=10)
        q.write(_record('a', '12345'))           # 5 bytes
        q.write(_record('a', '1234567890'))      # delta +5 → 10, accepted
        self.assertEqual(q.memtable_size()[1], 10)
        with self.assertRaises(MemTableFullError):
            q.write(_record('a', '12345678901'))  # delta +6 → 11 > 10


class ReplayTests(WriteQueueTestBase):
    def test_replay_rebuilds_memtable(self) -> None:
        q = self._queue()
        q.write(_record('a', 'persisted'))
        replayed = self._queue()
        self.assertEqual(replayed.get('a')['content'], 'persisted')

    def test_replay_skips_tombstoned_ids(self) -> None:
        q = self._queue()
        q.write(_record('a'))
        q.write(_record('b'))
        # Simulate a flush of 'a' by writing its tombstone directly.
        q._append_tombstone('a')
        replayed = self._queue()
        self.assertIsNone(replayed.get('a'))
        self.assertIsNotNone(replayed.get('b'))

    def test_replay_skips_corrupt_lines(self) -> None:
        q = self._queue()
        q.write(_record('good'))
        # Append a partial / corrupt line, mimicking a crash mid-write.
        with self._wal.open('a', encoding='utf-8') as fh:
            fh.write('{"id": "bad", "content": "trunc')
        replayed = self._queue()
        self.assertIsNotNone(replayed.get('good'))
        self.assertIsNone(replayed.get('bad'))


class DrainTests(WriteQueueTestBase):
    def test_drain_flushes_tombstones_and_clears_memtable(self) -> None:
        store = _FakeMemoryStore()
        q = self._queue(memory_store=store)
        q.write(_record('a', 'flush me'))
        q._drain_once()
        self.assertEqual(len(store.calls), 1)
        self.assertEqual(store.calls[0]['content'], 'flush me')
        self.assertEqual(q.memtable_size()[0], 0)
        # Tombstone now records the flushed id.
        self.assertIn('a', q._read_tombstone())

    def test_second_drain_does_not_double_flush(self) -> None:
        store = _FakeMemoryStore()
        q = self._queue(memory_store=store)
        q.write(_record('a'))
        q._drain_once()
        q._drain_once()
        self.assertEqual(len(store.calls), 1)

    def test_drain_forwards_memory_kind(self) -> None:
        # A procedural rule written through the WAL queue must keep memory_kind on
        # drain — else it lands as a plain observation and never loads as a
        # SalienceRule (the registry gates on memory_kind == 'procedural').
        store = _FakeMemoryStore()
        q = self._queue(memory_store=store)
        rec = _record('rule-x', 'fire when editing payments')
        rec['memory_kind'] = 'procedural'
        q.write(rec)
        q._drain_once()
        self.assertEqual(store.calls[0]['memory_kind'], 'procedural')

    def test_drain_forwards_trigger_condition(self) -> None:
        # The trigger must survive the drain too — a procedural rule that loses
        # its trigger loads as procedural-but-un-fireable (SalienceRule.from_record
        # returns None without a non-empty trigger).
        store = _FakeMemoryStore()
        q = self._queue(memory_store=store)
        rec = _record('rule-y', 'fire when editing the ledger')
        rec['memory_kind'] = 'procedural'
        rec['trigger_condition'] = {'zone_match': ['ledger']}
        q.write(rec)
        q._drain_once()
        self.assertEqual(store.calls[0]['memory_kind'], 'procedural')
        self.assertEqual(store.calls[0]['trigger_condition'], {'zone_match': ['ledger']})


class ProceduralRulePersistenceTests(WriteQueueTestBase):
    """The WAL→store→rule chain for procedural rules. test_drain_forwards_*
    (above) prove the WAL drain forwards memory_kind + trigger_condition into
    store.remember; this proves store.remember persists them onto a MemoryRecord
    that reloads from disk as a fireable SalienceRule — closing the path a rule
    needs to be created and actually fire."""

    def test_persisted_procedural_rule_reloads_as_a_fireable_rule(self) -> None:
        from types import SimpleNamespace

        from daecore.memory import MemoryStore
        from daecore.salience.matcher import match
        from daecore.salience.rules import SalienceRule
        from daecore.salience.situation import SituationVector

        config = SimpleNamespace(
            repo_root=self._dir / 'project',
            memory_root=self._dir / 'home' / 'memory',
        )
        store = MemoryStore(config)
        rec = store.remember(
            'verify Decimal precision on ledger postings',
            types=['rule'],
            scope='proj',
            memory_kind='procedural',
            trigger_condition={'zone_match': ['ledger']},
        )

        reloaded = MemoryStore(config).get(rec.id)
        self.assertEqual(reloaded.memory_kind, 'procedural')
        self.assertEqual(reloaded.trigger_condition, {'zone_match': ['ledger']})

        rule = SalienceRule.from_record(reloaded)
        self.assertIsNotNone(rule, 'persisted procedural rule did not build a SalienceRule')
        self.assertEqual(rule.trigger.zone_match, ('ledger',))
        # And it fires on a matching situation.
        fired = match(SituationVector(zone='ledger', prompt='x', session_id='s'), [rule])
        self.assertEqual([r.rule_id for r in fired], [rec.id])


class HealthTests(WriteQueueTestBase):
    def test_not_stalled_without_drainer(self) -> None:
        q = self._queue()
        self.assertFalse(q.is_stalled())

    def test_stalled_when_flush_is_overdue(self) -> None:
        import time

        q = self._queue()
        # Drive the overdue branch deterministically: a live-looking drainer
        # whose last flush is far in the past must report stalled, without
        # depending on real thread timing.
        class _AliveThread:
            def is_alive(self) -> bool:
                return True

        q._drainer_thread = _AliveThread()
        q._last_flush_at = time.monotonic() - 1000.0
        self.assertTrue(q.is_stalled())


@pytest.mark.property
class WriteQueuePropertyTests(unittest.TestCase):
    """Cap, dedup, and replay invariants under arbitrary write sequences."""

    @_PROFILE
    @given(
        contents=st.lists(st.text(max_size=20), min_size=1, max_size=15),
        max_bytes=st.integers(min_value=5, max_value=200),
    )
    def test_table_bytes_never_exceeds_cap(self, contents: list[str], max_bytes: int) -> None:
        d = Path(tempfile.mkdtemp(prefix='daecore-wq-prop-'))
        try:
            q = WriteQueue(d / 'wq.jsonl', max_bytes=max_bytes, _start_drainer=False)
            for i, content in enumerate(contents):
                try:
                    q.write({'id': f'r{i}', 'content': content})
                except MemTableFullError:
                    pass  # backpressure is allowed; data loss is not
                # Invariant: accepted writes never push the table past the cap.
                self.assertLessEqual(q.memtable_size()[1], max_bytes)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    @_PROFILE
    @given(writes=st.integers(min_value=1, max_value=8), final=st.text(max_size=20))
    def test_dedup_collapses_to_single_entry(self, writes: int, final: str) -> None:
        d = Path(tempfile.mkdtemp(prefix='daecore-wq-prop-'))
        try:
            q = WriteQueue(d / 'wq.jsonl', _start_drainer=False)
            for i in range(writes):
                q.write({'id': 'same', 'content': f'v{i}'})
            q.write({'id': 'same', 'content': final})
            self.assertEqual(q.memtable_size()[0], 1)
            self.assertEqual(q.get('same')['content'], final)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    @_PROFILE
    @given(ids=st.lists(st.text(alphabet='abcdefgh', min_size=1, max_size=4), min_size=1, max_size=10))
    def test_replay_is_idempotent(self, ids: list[str]) -> None:
        d = Path(tempfile.mkdtemp(prefix='daecore-wq-prop-'))
        try:
            wal = d / 'wq.jsonl'
            q = WriteQueue(wal, _start_drainer=False)
            for i, rec_id in enumerate(ids):
                q.write({'id': rec_id, 'content': f'c{i}'})
            first = WriteQueue(wal, _start_drainer=False).memtable_ids()
            second = WriteQueue(wal, _start_drainer=False).memtable_ids()
            # Replaying the same WAL twice yields the same MemTable key set.
            self.assertEqual(first, second)
            self.assertEqual(first, set(ids))
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
