"""Tests for daecore.store.write_queue — WAL, MemTable, drainer, lexical scan."""
from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from daecore.store.write_queue import (
    _MAX_FLUSH_ATTEMPTS,
    MAX_BYTES,
    MAX_ENTRIES,
    MemTableFullError,
    WriteQueue,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _record(content: str = 'hello', *, record_id: str | None = None, **kwargs) -> dict:
    return {
        'id': record_id or str(uuid.uuid4()),
        'content': content,
        'types': ['observation'],
        'confidence': 0.70,
        **kwargs,
    }


def _make_wq(
    tmp_path: Path,
    *,
    memory_store: Any = None,
    drain_interval: float = 0.05,
    max_entries: int = MAX_ENTRIES,
    max_bytes: int = MAX_BYTES,
    start_drainer: bool = False,
) -> WriteQueue:
    wal = tmp_path / 'wq.wal.jsonl'
    return WriteQueue(
        wal_path=wal,
        memory_store=memory_store,
        drain_interval=drain_interval,
        max_entries=max_entries,
        max_bytes=max_bytes,
        _start_drainer=start_drainer,
    )


# ---------------------------------------------------------------------------
# 1. Write-then-ack latency: write returns after fsync, before drainer runs
# ---------------------------------------------------------------------------

def test_write_ack_before_drainer(tmp_path):
    """write() returns (fsync'd) before the drainer has a chance to run."""
    wq = _make_wq(tmp_path, start_drainer=False)
    rec = _record('ack test')
    wq.write(rec)

    # Still in MemTable — drainer never ran.
    count, _ = wq.memtable_size()
    assert count == 1
    assert wq.get(rec['id']) is not None

    # WAL file has the record.
    wal_text = (tmp_path / 'wq.wal.jsonl').read_text(encoding='utf-8')
    written = json.loads(wal_text.strip().splitlines()[-1])
    assert written['id'] == rec['id']


# ---------------------------------------------------------------------------
# 2. MemTable ID lookup: write 3, immediately recall by id
# ---------------------------------------------------------------------------

def test_memtable_id_lookup(tmp_path):
    """Three records written are immediately retrievable by ID."""
    wq = _make_wq(tmp_path)
    recs = [_record(f'content {i}') for i in range(3)]
    for r in recs:
        wq.write(r)
    for r in recs:
        found = wq.get(r['id'])
        assert found is not None
        assert found['content'] == r['content']


# ---------------------------------------------------------------------------
# 3. MemTable lexical scan: write record with 'alpha', scan returns it
# ---------------------------------------------------------------------------

def test_memtable_lexical_scan(tmp_path):
    """scan() surfaces records whose content contains query tokens."""
    wq = _make_wq(tmp_path)
    wq.write(_record('alpha beta gamma'))
    wq.write(_record('delta epsilon'))

    hits = wq.scan('alpha', limit=10)
    assert len(hits) == 1
    assert 'alpha' in hits[0]['text']

    # Non-matching query returns nothing.
    hits2 = wq.scan('zeta', limit=10)
    assert hits2 == []


# ---------------------------------------------------------------------------
# 4. Crash-replay: write 5, kill drainer, re-instantiate, verify 5 in MemTable
# ---------------------------------------------------------------------------

def test_crash_replay(tmp_path):
    """On restart, WAL is replayed and MemTable is reconstructed."""
    wal_path = tmp_path / 'wq.wal.jsonl'
    recs = [_record(f'crash record {i}') for i in range(5)]

    # First instance writes 5, never drains.
    wq1 = WriteQueue(wal_path=wal_path, _start_drainer=False)
    for r in recs:
        wq1.write(r)
    del wq1  # No explicit stop — simulates crash.

    # Second instance replays WAL.
    wq2 = WriteQueue(wal_path=wal_path, _start_drainer=False)
    count, _ = wq2.memtable_size()
    assert count == 5
    for r in recs:
        assert wq2.get(r['id']) is not None


# ---------------------------------------------------------------------------
# 5. Drainer flush: write 1, wait, verify in store AND removed from MemTable
# ---------------------------------------------------------------------------

def test_drainer_flush(tmp_path):
    """Drainer flushes a record to MemoryStore and removes it from MemTable."""
    store = MagicMock()
    store.remember = MagicMock(return_value=MagicMock(id='flushed'))

    wq = _make_wq(tmp_path, memory_store=store, drain_interval=0.05, start_drainer=True)
    rec = _record('to be flushed')
    wq.write(rec)

    # Wait up to 2s for drainer to flush.
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        count, _ = wq.memtable_size()
        if count == 0:
            break
        time.sleep(0.02)

    wq.stop()
    count, _ = wq.memtable_size()
    assert count == 0
    store.remember.assert_called_once()

    # After stop, tombstone may have been cleared by compact on next init —
    # but it was written at flush time. Check via store call as primary signal.
    assert store.remember.call_count == 1


# ---------------------------------------------------------------------------
# 6. Dirty-bit collapse: write same ID twice, MemTable has one entry
# ---------------------------------------------------------------------------

def test_dirty_bit_collapse(tmp_path):
    """Writing the same record ID twice results in one MemTable entry."""
    wq = _make_wq(tmp_path)
    rid = str(uuid.uuid4())
    wq.write(_record('first version', record_id=rid))
    wq.write(_record('second version', record_id=rid))

    count, _ = wq.memtable_size()
    assert count == 1
    found = wq.get(rid)
    assert found['content'] == 'second version'


# ---------------------------------------------------------------------------
# 7. MemTable cap (count): 1001st write raises MemTableFullError
# ---------------------------------------------------------------------------

def test_memtable_cap_count(tmp_path):
    """Writing past MAX_ENTRIES raises MemTableFullError."""
    wq = _make_wq(tmp_path, max_entries=10)
    for i in range(10):
        wq.write(_record(f'entry {i}'))

    with pytest.raises(MemTableFullError):
        wq.write(_record('one too many'))


# ---------------------------------------------------------------------------
# 8. MemTable cap (bytes): exceeding 10 MiB raises MemTableFullError
# ---------------------------------------------------------------------------

def test_memtable_cap_bytes(tmp_path):
    """Writing past MAX_BYTES raises MemTableFullError."""
    # Use a 1 KiB content limit to keep the test fast.
    limit = 1024
    wq = _make_wq(tmp_path, max_bytes=limit, max_entries=10_000)

    chunk = 'x' * 512  # 512 bytes per record
    wq.write(_record(chunk))  # 512 bytes — ok
    wq.write(_record(chunk))  # 1024 bytes — ok (exactly at limit)

    with pytest.raises(MemTableFullError):
        wq.write(_record(chunk))  # would be 1536 bytes — over limit


# ---------------------------------------------------------------------------
# 9. Drainer-stalled signal: pause drainer, is_stalled() True after 5× interval
# ---------------------------------------------------------------------------

def test_drainer_stalled_signal(tmp_path):
    """is_stalled() returns True after the drainer is blocked for 5× interval."""
    interval = 0.05

    # Use a store whose remember() blocks indefinitely.
    barrier = threading.Event()

    def blocking_remember(*args, **kwargs):
        barrier.wait(timeout=5.0)
        return MagicMock(id='x')

    store = MagicMock()
    store.remember = blocking_remember

    wq = _make_wq(tmp_path, memory_store=store, drain_interval=interval, start_drainer=True)

    # Write something so drainer has work and calls remember() → blocks.
    wq.write(_record('stall bait'))

    # Wait until the drainer is in the blocking remember call.
    time.sleep(interval * 2)

    # Manually set _last_flush_at to simulate a prior flush followed by stall.
    stall_threshold = interval * 5
    wq._last_flush_at = time.monotonic() - stall_threshold - 0.1

    assert wq.is_stalled() is True

    # Unblock drainer.
    barrier.set()
    wq.stop()


# ---------------------------------------------------------------------------
# 10. Drainer recovery: after stall, restart, is_stalled() returns False
# ---------------------------------------------------------------------------

def test_drainer_recovery(tmp_path):
    """After a stall, restarting the drainer clears the stalled state."""
    store = MagicMock()
    store.remember = MagicMock(return_value=MagicMock(id='ok'))
    interval = 0.05

    wq = _make_wq(tmp_path, memory_store=store, drain_interval=interval, start_drainer=True)

    # Write a record so the drainer has something to flush.
    wq.write(_record('recovery bait'))

    # Force stalled state by backdating last_flush_at.
    wq._last_flush_at = time.monotonic() - interval * 10

    assert wq.is_stalled() is True

    # Restart drainer and let it flush the pending record.
    wq.restart_drainer()
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if wq._last_flush_at is not None and not wq.is_stalled():
            break
        time.sleep(0.02)

    # After a successful flush, last_flush_at is updated → not stalled.
    assert wq.is_stalled() is False
    wq.stop()


# ---------------------------------------------------------------------------
# 11. WAL atomic write: partial line is skipped on replay
# ---------------------------------------------------------------------------

def test_wal_partial_line_tolerance(tmp_path):
    """Replay skips a partial (truncated) WAL line without crashing."""
    wal_path = tmp_path / 'wq.wal.jsonl'

    # Write one valid record.
    wq1 = WriteQueue(wal_path=wal_path, _start_drainer=False)
    rec = _record('valid record')
    wq1.write(rec)
    del wq1

    # Append a partial/corrupt line (simulates crash mid-write).
    with wal_path.open('a', encoding='utf-8') as fh:
        fh.write('{"id": "partial", "content": "trunc')  # no closing brace

    # Replay should recover the valid record and skip the partial line.
    wq2 = WriteQueue(wal_path=wal_path, _start_drainer=False)
    count, _ = wq2.memtable_size()
    assert count == 1
    assert wq2.get(rec['id']) is not None


# ---------------------------------------------------------------------------
# 12. MemTable empty after full drain
# ---------------------------------------------------------------------------

def test_memtable_empty_after_drain(tmp_path):
    """MemTable is empty after all records are flushed by the drainer."""
    store = MagicMock()
    store.remember = MagicMock(return_value=MagicMock(id='ok'))
    interval = 0.05

    wq = _make_wq(tmp_path, memory_store=store, drain_interval=interval, start_drainer=True)
    for i in range(5):
        wq.write(_record(f'drain me {i}'))

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        count, _ = wq.memtable_size()
        if count == 0:
            break
        time.sleep(0.02)

    wq.stop()
    count, _ = wq.memtable_size()
    assert count == 0


# ---------------------------------------------------------------------------
# 13. Both recall paths surface fresh writes (ID-lookup AND lexical scan)
# ---------------------------------------------------------------------------

def test_both_recall_paths_see_fresh_writes(tmp_path):
    """ID-lookup and lexical scan both surface records before drainer runs."""
    wq = _make_wq(tmp_path)
    rec = _record('unique_token_xyz_recall_test')
    wq.write(rec)

    # ID lookup.
    assert wq.get(rec['id']) is not None

    # Lexical scan.
    hits = wq.scan('unique_token_xyz_recall_test', limit=5)
    assert len(hits) == 1
    assert hits[0]['chunk_id'] == rec['id']
    assert hits[0]['text'] == rec['content']
    # Row shape has required searcher fields.
    assert 'source' in hits[0]
    assert 'score' in hits[0]


# ---------------------------------------------------------------------------
# 14. Concurrent write + drain: no records lost
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 15. Runtime WAL compaction fires once the WAL grows past the trigger
# ---------------------------------------------------------------------------

def test_runtime_wal_compaction_fires_above_trigger(tmp_path):
    """After drains push the WAL past wal_compact_trigger_bytes, it shrinks."""
    store = MagicMock()
    store.remember = MagicMock(return_value=MagicMock(id='ok'))

    # Small caps keep the test fast: trigger = 2 × 1024 = 2048 bytes.
    wq = _make_wq(
        tmp_path,
        memory_store=store,
        max_bytes=1024,
        max_entries=1000,
        start_drainer=False,
    )

    sizes_after_write: list[int] = []
    sizes_after_drain: list[int] = []
    for i in range(5):
        wq.write(_record('x' * 500, record_id=f'r-{i}'))
        sizes_after_write.append(wq._wal_path.stat().st_size)
        wq._drain_once()
        sizes_after_drain.append(wq._wal_path.stat().st_size)

    # WAL crossed the trigger after a write but before drain compacted it.
    assert max(sizes_after_write) >= 2048, sizes_after_write
    # Compaction fired at least once and emptied the WAL (MemTable drained).
    assert min(sizes_after_drain) == 0, sizes_after_drain
    # Every record made it to the durable store.
    assert store.remember.call_count == 5


# ---------------------------------------------------------------------------
# 16. Below trigger, drain does not rewrite the WAL
# ---------------------------------------------------------------------------

def test_no_runtime_compaction_below_trigger(tmp_path):
    """When the WAL is below the trigger, compaction does not fire after drain."""
    store = MagicMock()
    store.remember = MagicMock(return_value=MagicMock(id='ok'))

    # Default trigger (2 × 10 MiB) — a single small write never crosses it.
    wq = _make_wq(tmp_path, memory_store=store, start_drainer=False)

    wq.write(_record('small payload'))
    wal_size_before_drain = wq._wal_path.stat().st_size

    wq._drain_once()

    # WAL line still on disk; only the tombstone changed.
    assert wq._wal_path.stat().st_size == wal_size_before_drain
    assert store.remember.call_count == 1


# ---------------------------------------------------------------------------
# 17. Runtime compaction preserves records that have not yet drained
# ---------------------------------------------------------------------------

def test_runtime_compaction_preserves_undrained(tmp_path):
    """Compaction rewrites the WAL to only the current MemTable entries.

    Records that fail to flush stay in MemTable, and the post-compaction WAL
    still contains their lines while dropping the lines of drained records.
    """
    def selective_remember(content, **kwargs):
        if 'STAYS' in content:
            raise RuntimeError('intentional flush failure for stay-record')
        return MagicMock(id='ok')

    store = MagicMock()
    store.remember = selective_remember

    wq = _make_wq(
        tmp_path,
        memory_store=store,
        max_bytes=1024,
        start_drainer=False,
    )

    wq.write(_record('x' * 500, record_id='flushes-1'))
    wq.write(_record('STAYS content padding', record_id='stays-1'))
    wq.write(_record('y' * 500, record_id='flushes-2'))
    # Drain so flushes-1 and flushes-2 leave MemTable; stays-1 remains.
    # Required to free byte budget before the loop's writes.
    wq._drain_once()

    # Drive enough drain cycles to cross the compaction trigger, but keep
    # stays-1's count of failures-while-the-store-is-healthy BELOW
    # _MAX_FLUSH_ATTEMPTS — otherwise the (correct) poison-pill eviction would
    # remove stays-1 as record-specific poison (it fails every cycle while the
    # cycle-N records flush), and this test is about COMPACTION preserving an
    # undrained record, not about eviction. stays-1 accrues 1 healthy-cycle
    # failure on the initial drain above, so cap the loop at _MAX-2.
    for i in range(_MAX_FLUSH_ATTEMPTS - 2):
        wq.write(_record('z' * 500, record_id=f'cycle-{i}'))
        wq._drain_once()

    # The stay record is still in the MemTable (not yet poison-evicted).
    assert wq.get('stays-1') is not None

    # WAL retains the stay record's line; flushed-and-compacted lines are gone.
    wal_lines = wq._wal_path.read_text(encoding='utf-8').splitlines()
    ids_in_wal = {json.loads(line)['id'] for line in wal_lines if line.strip()}
    assert 'stays-1' in ids_in_wal
    assert 'flushes-1' not in ids_in_wal
    assert 'flushes-2' not in ids_in_wal


# ---------------------------------------------------------------------------
# 18. Dedup with a larger payload past the byte cap raises MemTableFullError
# ---------------------------------------------------------------------------

def test_dedup_larger_payload_rejected_at_cap(tmp_path):
    """A dedup write that would push past max_bytes is rejected, not silently accepted."""
    limit = 1024
    wq = _make_wq(tmp_path, max_bytes=limit, max_entries=10_000)
    rid = 'fixed-id'

    # Initial write fills the budget exactly.
    wq.write(_record('x' * 1024, record_id=rid))

    # Same-size replacement is fine (delta = 0).
    wq.write(_record('y' * 1024, record_id=rid))

    # Larger replacement would push past cap — must raise.
    with pytest.raises(MemTableFullError):
        wq.write(_record('z' * 2048, record_id=rid))


# ---------------------------------------------------------------------------
# 19. A dedup cap failure leaves MemTable and WAL fully intact
# ---------------------------------------------------------------------------

def test_dedup_cap_failure_does_not_mutate(tmp_path):
    """A rejected dedup write must not mutate MemTable, byte counter, or WAL."""
    limit = 1024
    wq = _make_wq(tmp_path, max_bytes=limit)
    rid = 'stable-id'

    wq.write(_record('x' * 500, record_id=rid))
    entries_before, bytes_before = wq.memtable_size()
    wal_size_before = wq._wal_path.stat().st_size

    # Would push bytes from 500 to 2000 — past 1024 cap.
    with pytest.raises(MemTableFullError):
        wq.write(_record('y' * 2000, record_id=rid))

    # MemTable still has the old content with the old byte total.
    entries_after, bytes_after = wq.memtable_size()
    assert entries_after == entries_before
    assert bytes_after == bytes_before
    assert wq.get(rid)['content'] == 'x' * 500

    # No extra WAL line appended.
    assert wq._wal_path.stat().st_size == wal_size_before


# ---------------------------------------------------------------------------
# 20. Dedup with a smaller payload frees bytes for subsequent writes
# ---------------------------------------------------------------------------

def test_dedup_smaller_payload_frees_bytes(tmp_path):
    """Shrinking an existing record returns its bytes to the budget."""
    limit = 1024
    wq = _make_wq(tmp_path, max_bytes=limit)
    rid = 'shrink-me'

    wq.write(_record('x' * 900, record_id=rid))
    _, bytes_after_initial = wq.memtable_size()
    assert bytes_after_initial == 900

    wq.write(_record('y' * 100, record_id=rid))
    _, bytes_after_shrink = wq.memtable_size()
    assert bytes_after_shrink == 100

    # A fresh write that would have failed before now fits inside the budget.
    wq.write(_record('z' * 800, record_id='different-id'))
    _, final_bytes = wq.memtable_size()
    assert final_bytes == 900


# ---------------------------------------------------------------------------
# 21. Concurrent write + drain: no records lost
# ---------------------------------------------------------------------------

def test_concurrent_write_and_drain(tmp_path):
    """Writing 100 records concurrently with the drainer loses none."""
    flushed_ids: list[str] = []
    lock = threading.Lock()

    def tracking_remember(*args, **kwargs):
        # Extract id from content kwarg or positional.
        content = kwargs.get('content', '')
        with lock:
            flushed_ids.append(content)
        return MagicMock(id='ok')

    store = MagicMock()
    store.remember = tracking_remember

    wq = _make_wq(tmp_path, memory_store=store, drain_interval=0.02, start_drainer=True)

    n = 100
    recs = [_record(f'concurrent {i}') for i in range(n)]
    errors: list[Exception] = []

    def writer(batch):
        for r in batch:
            try:
                wq.write(r)
            except Exception as e:
                with lock:
                    errors.append(e)

    threads = [
        threading.Thread(target=writer, args=(recs[i::4],))
        for i in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Write errors: {errors}"

    # Wait for drain.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        in_table, _ = wq.memtable_size()
        if in_table == 0:
            break
        time.sleep(0.05)

    wq.stop()

    in_table, _ = wq.memtable_size()
    total = in_table + len(flushed_ids)
    assert total == n, f"Lost records: in_table={in_table}, flushed={len(flushed_ids)}, expected {n}"
