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

from daecore.store.write_queue import (  # noqa: E402
    _DLQ_MAX,
    _MAX_FLUSH_ATTEMPTS,
    MemTableFullError,
    WriteQueue,
)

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
        for field in ('chunk_id', 'text', 'content', 'source', 'score', 'workspace_id'):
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
        # A procedural-kind record written through the WAL queue must keep
        # memory_kind on drain — the classifier facet survives the WAL boundary
        # (salience fires by inference; there is no trigger payload to carry).
        store = _FakeMemoryStore()
        q = self._queue(memory_store=store)
        rec = _record('rule-x', 'fire when editing payments')
        rec['memory_kind'] = 'procedural'
        q.write(rec)
        q._drain_once()
        self.assertEqual(store.calls[0]['memory_kind'], 'procedural')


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


class _FailingMemoryStore:
    """Store that raises for records whose content starts with 'POISON' and
    flushes everything else. Models a single record-specific poison amid a
    HEALTHY store (the only condition under which eviction is correct).

    _flush_one never forwards 'id' to remember(), so discrimination must use
    a forwarded field — content is the natural choice.
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def remember(self, **kwargs):
        if str(kwargs.get('content', '')).startswith('POISON'):
            raise RuntimeError('simulated flush failure')
        self.calls.append(kwargs)
        return None


class _OutageMemoryStore:
    """Store that fails for EVERY record while ``up`` is False (a transient
    store-wide outage, e.g. 'database is locked'), and flushes everything once
    ``up`` is flipped True. Models the recoverable-outage case that must NEVER
    evict ack'd writes."""

    def __init__(self) -> None:
        self.up = False
        self.calls: list[dict] = []

    def remember(self, **kwargs):
        if not self.up:
            raise RuntimeError('database is locked')
        self.calls.append(kwargs)
        return None


class DLQTests(WriteQueueTestBase):
    """Dead-letter queue / poison-pill eviction behaviour.

    Eviction is gated on the store proving HEALTHY in the same drain cycle (a
    concurrent successful flush). The ``_drain_with_canary`` helper writes a
    fresh healthy record before each drain so the store is provably up every
    cycle — the realistic interleaved-write stream under which a record-specific
    poison is isolated and evicted.
    """

    def _queue_with_failing_store(self, **kwargs) -> tuple[WriteQueue, _FailingMemoryStore]:
        store = _FailingMemoryStore()
        kwargs.setdefault('_start_drainer', False)
        q = WriteQueue(self._wal, memory_store=store, **kwargs)
        return q, store

    def _drain_with_canary(self, q: WriteQueue, n: int) -> None:
        """Drain ``n`` cycles, each with a fresh healthy write so the store is
        proven healthy that cycle (the precondition for poison eviction)."""
        for i in range(n):
            q.write(_record(f'canary-{i}', f'healthy {i}'))
            q._drain_once()

    def test_poison_record_evicted_when_store_healthy(self) -> None:
        """A record that always fails while the store is HEALTHY (other records
        flush each cycle) is evicted after exactly _MAX_FLUSH_ATTEMPTS cycles."""
        q, _store = self._queue_with_failing_store()
        q.write(_record('poison-1', 'POISON payload'))

        self._drain_with_canary(q, _MAX_FLUSH_ATTEMPTS - 1)
        self.assertIsNotNone(q.get('poison-1'), 'should still be in MemTable')
        self.assertEqual(len(q.dead_letters()), 0)

        # The _MAX_FLUSH_ATTEMPTS-th healthy cycle triggers eviction.
        self._drain_with_canary(q, 1)
        self.assertIsNone(q.get('poison-1'), 'record must be removed from MemTable')
        dl = q.dead_letters()
        self.assertEqual(len(dl), 1)
        rec_id, rec, exc_repr = dl[0]
        self.assertEqual(rec_id, 'poison-1')
        self.assertIn('POISON', rec.get('content', ''))
        self.assertIn('simulated flush failure', exc_repr)

    def test_total_outage_never_evicts_ackd_writes(self) -> None:
        """REGRESSION: a transient store-wide outage must NOT evict ack'd writes.
        Every record fails each cycle (the outage signature), so none is evicted
        even past _MAX_FLUSH_ATTEMPTS; when the store recovers, all flush."""
        store = _OutageMemoryStore()  # up = False
        q = WriteQueue(self._wal, memory_store=store, _start_drainer=False)
        for i in range(10):
            q.write(_record(f'good-{i}', f'ack-d write {i}'))

        # Drain well past the eviction threshold while the store is DOWN.
        for _ in range(_MAX_FLUSH_ATTEMPTS + 3):
            q._drain_once()

        # Nothing evicted; every ack'd write survives in the MemTable.
        self.assertEqual(len(q.dead_letters()), 0)
        self.assertEqual(q.memtable_size()[0], 10)
        self.assertFalse(q._dlq_path.exists(), 'no durable dead-letter on an outage')

        # Store recovers -> the buffered writes flush, none lost.
        store.up = True
        q._drain_once()
        self.assertEqual(q.memtable_size()[0], 0)
        self.assertEqual(len(store.calls), 10)
        self.assertEqual(len(q.dead_letters()), 0)

    def test_transient_failure_then_recovery_resets_counter(self) -> None:
        """A record that fails N<_MAX during an outage then succeeds on recovery
        is never evicted and its failure counter resets."""
        store = _OutageMemoryStore()
        q = WriteQueue(self._wal, memory_store=store, _start_drainer=False)
        q.write(_record('survivor', 'transient failure then ok'))

        for _ in range(_MAX_FLUSH_ATTEMPTS - 1):  # all-fail cycles (outage)
            q._drain_once()
        self.assertIsNotNone(q.get('survivor'))
        self.assertEqual(len(q.dead_letters()), 0)

        store.up = True
        q._drain_once()
        self.assertIsNone(q.get('survivor'), 'flushed on recovery')
        self.assertEqual(len(store.calls), 1)
        self.assertEqual(len(q.dead_letters()), 0)
        self.assertNotIn('survivor', q._flush_failures)  # counter reset

    def test_memtable_bytes_reclaimed_after_eviction(self) -> None:
        """Evicted record's bytes are reclaimed from _table_bytes."""
        q, _store = self._queue_with_failing_store()
        q.write(_record('poison-2', 'POISON bytes check'))

        self._drain_with_canary(q, _MAX_FLUSH_ATTEMPTS)

        count_after, bytes_after = q.memtable_size()
        self.assertEqual(count_after, 0)
        self.assertEqual(bytes_after, 0)

    def test_tombstone_and_durable_dead_letter_written_on_eviction(self) -> None:
        """Eviction tombstones the record (no WAL-replay resurrection) AND
        persists it to the durable dead-letter file (recoverable, never silent)."""
        q, _store = self._queue_with_failing_store()
        q.write(_record('poison-3', 'POISON tomb'))

        self._drain_with_canary(q, _MAX_FLUSH_ATTEMPTS)

        self.assertIn('poison-3', q._read_tombstone())
        # A fresh queue over the same WAL must not re-surface the evicted record.
        q2 = WriteQueue(self._wal, _start_drainer=False)
        self.assertIsNone(q2.get('poison-3'))

        # Durable dead-letter file holds the recoverable payload.
        self.assertTrue(q._dlq_path.exists())
        body = q._dlq_path.read_text(encoding='utf-8')
        self.assertIn('poison-3', body)
        self.assertIn('POISON tomb', body)

    def test_healthy_record_never_blocked_by_poison(self) -> None:
        """A healthy record drains immediately regardless of a co-resident
        poison record (which is retried, not evicted, while it is alone)."""
        q, store = self._queue_with_failing_store()
        q.write(_record('poison-4', 'POISON block'))
        q.write(_record('healthy-1', 'good content'))

        q._drain_once()  # one cycle: healthy flushes, poison fails

        self.assertIn('good content', [c['content'] for c in store.calls])
        self.assertIsNone(q.get('healthy-1'), 'healthy record flushed')
        self.assertIsNotNone(q.get('poison-4'), 'poison retried, not evicted yet')

    def test_dlq_maxlen_respected(self) -> None:
        """dead_letters() never exceeds _DLQ_MAX; oldest entries are dropped."""
        q, _store = self._queue_with_failing_store()
        total = _DLQ_MAX + 5
        for i in range(total):
            q.write(_record(f'p-{i}', f'POISON item {i}'))

        # Each cycle a fresh canary proves the store healthy, so all poison
        # records increment together and evict on the _MAX_FLUSH_ATTEMPTS-th.
        self._drain_with_canary(q, _MAX_FLUSH_ATTEMPTS)

        self.assertLessEqual(len(q.dead_letters()), _DLQ_MAX)

    def test_eviction_aborted_when_dead_letter_persist_fails(self) -> None:
        """Codex HIGH#1: if the durable dead-letter persist FAILS, the poison
        record must NOT be popped/tombstoned (an ack'd write is never destroyed
        without a recoverable copy) — it is retained + retried. Once persist
        succeeds, the next healthy cycle evicts it."""
        q, _store = self._queue_with_failing_store()
        q.write(_record('poison-pf', 'POISON persist-fail'))

        original = q._persist_dead_letter
        q._persist_dead_letter = lambda *a, **k: False  # force durable persist to fail
        try:
            self._drain_with_canary(q, _MAX_FLUSH_ATTEMPTS + 2)
            # Eviction aborted every cycle: record retained, not tombstoned, deque empty.
            self.assertIsNotNone(q.get('poison-pf'), 'must NOT drop an unpersisted ack-d write')
            self.assertNotIn('poison-pf', q._read_tombstone())
            self.assertEqual(len(q.dead_letters()), 0)
        finally:
            q._persist_dead_letter = original

        # Persist now succeeds -> the next healthy cycle evicts (counter >= _MAX).
        self._drain_with_canary(q, 1)
        self.assertIsNone(q.get('poison-pf'), 'evicted once the durable persist succeeds')
        self.assertEqual(len(q.dead_letters()), 1)

    def test_successful_flush_unaffected(self) -> None:
        """Records that flush on the first try are unaffected by the DLQ path."""
        store = _FakeMemoryStore()
        q = WriteQueue(self._wal, memory_store=store, _start_drainer=False)
        q.write(_record('ok-1', 'hello'))
        q.write(_record('ok-2', 'world'))
        q._drain_once()

        self.assertEqual(len(store.calls), 2)
        self.assertEqual(q.memtable_size()[0], 0)
        self.assertEqual(len(q.dead_letters()), 0)


class DrainRaceTests(WriteQueueTestBase):
    """The flush window (I/O outside the lock) racing same-id dedup writes."""

    def test_dedup_write_during_flush_window_is_not_lost(self) -> None:
        # A same-id write landing while _drain_once is mid-flush must survive:
        # the drain flushed the OLD snapshot, so the NEW ack'd content must
        # stay in the MemTable, must NOT be tombstoned (a tombstone would mask
        # its WAL line on replay — durable loss of an acknowledged write), and
        # must flush on the next cycle. Kills the unconditional pop-by-id.
        class _InterleavingStore:
            """Flushes normally, but the FIRST flush triggers a same-id dedup
            write — remember() runs outside the queue lock, which is exactly
            the window a concurrent writer occupies."""

            def __init__(self) -> None:
                self.calls: list[dict] = []
                self.queue: WriteQueue | None = None
                self._fired = False

            def remember(self, **kwargs):
                if not self._fired:
                    self._fired = True
                    self.queue.write(_record('a', 'NEW ack-d content'))
                self.calls.append(kwargs)

        store = _InterleavingStore()
        q = WriteQueue(self._wal, memory_store=store, _start_drainer=False)
        store.queue = q
        q.write(_record('a', 'OLD content'))

        q._drain_once()   # flushes OLD; NEW lands mid-flush

        self.assertIsNotNone(q.get('a'), 'ack-d dedup write was evicted')
        self.assertEqual(q.get('a')['content'], 'NEW ack-d content')
        self.assertNotIn('a', q._read_tombstone())
        # Crash-safety: a fresh replay over the same WAL still yields NEW.
        replayed = WriteQueue(self._wal, _start_drainer=False)
        self.assertEqual(replayed.get('a')['content'], 'NEW ack-d content')
        # The next healthy cycle flushes the NEW content and clears the table.
        q._drain_once()
        self.assertEqual(store.calls[-1]['content'], 'NEW ack-d content')
        self.assertEqual(q.memtable_size()[0], 0)


class ReplayByteAccountingTests(WriteQueueTestBase):
    def test_replay_recomputes_bytes_from_surviving_entries(self) -> None:
        # Dedup leaves N WAL lines per id but replay's dict keeps only the
        # last version — the byte counter must equal the FINAL table's bytes,
        # not the sum over every historical line (a ~28x inflation here that
        # caused premature MemTableFullError backpressure after restart).
        q = self._queue()
        for i in range(50):
            q.write(_record('a', f'value-{i:03d}'))   # 9 bytes each version
        q.write(_record('b', 'keep me'))              # 7 bytes

        replayed = self._queue()

        self.assertEqual(
            replayed.memtable_size(),
            (2, len(b'value-049') + len(b'keep me')),
        )


class WalCompactionTests(WriteQueueTestBase):
    """WAL reclaim: startup-replay compaction and runtime threshold compaction.

    _compact_wal rewrites the WAL down to the live MemTable entries; the runtime
    path fires from a drain cycle once the WAL passes wal_compact_trigger_bytes.
    """

    def test_startup_replay_compacts_dedup_bloat(self) -> None:
        # Dedup writes leave superseded lines in the append-only WAL; a fresh
        # queue's replay rebuilds the MemTable then compacts the WAL down to the
        # surviving entries. Exercises _compact_wal's rewrite loop (the
        # ``json.dumps(rec) + '\n'`` body) with a NON-EMPTY surviving set.
        q = self._queue()
        for i in range(50):
            q.write(_record('a', f'value-{i:03d}'))   # 50 lines, one live entry
        q.write(_record('b', 'keep me'))
        wal_before = self._wal.stat().st_size

        replayed = self._queue()   # replay + startup compaction

        self.assertLess(self._wal.stat().st_size, wal_before)         # bloat reclaimed
        self.assertEqual(replayed.get('a')['content'], 'value-049')   # last-write-wins
        self.assertEqual(replayed.get('b')['content'], 'keep me')
        self.assertEqual(replayed.memtable_size()[0], 2)

    def test_runtime_compaction_fires_when_wal_exceeds_trigger(self) -> None:
        # A drain past wal_compact_trigger_bytes rewrites the WAL in place.
        store = _FakeMemoryStore()
        q = self._queue(memory_store=store, wal_compact_trigger_bytes=150)
        for i in range(40):
            q.write(_record('a', f'value-{i:03d}'))   # bloat the WAL past 150 bytes
        wal_before = self._wal.stat().st_size
        self.assertGreater(wal_before, 150)

        q._drain_once()   # flush 'a' + fire _maybe_compact_wal (wal_bytes > 150)

        self.assertLess(self._wal.stat().st_size, wal_before)   # compaction reclaimed
        self.assertEqual(q.memtable_size()[0], 0)

    def test_no_runtime_compaction_below_trigger(self) -> None:
        # Below the trigger the WAL is left intact — pins the other side of the
        # threshold so ``wal_bytes <= trigger`` cannot be mutated to always-compact.
        store = _FakeMemoryStore()
        q = self._queue(memory_store=store, wal_compact_trigger_bytes=10_000_000)
        q.write(_record('a', 'small'))
        q.write(_record('b', 'small'))
        wal_before = self._wal.stat().st_size

        q._drain_once()   # flush both; WAL well under trigger -> no compaction

        self.assertEqual(self._wal.stat().st_size, wal_before)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
