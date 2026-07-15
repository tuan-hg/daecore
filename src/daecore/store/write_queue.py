"""App-level write-ahead log (WAL), MemTable, and background drainer.

Distinct from SQLite WAL (enabled in ``storage/__init__.py`` via
``PRAGMA journal_mode=WAL``). See ``store/RESPONSIBILITY.md`` for the
two-layer distinction.

Architecture
------------
Every `daecore_remember` write goes through WriteQueue instead of calling
MemoryStore.remember() directly.  The flow is:

  1. Caller calls WriteQueue.write(record).
  2. write() appends a JSONL line to the App-WAL file and fsyncs.
  3. The record is inserted into the in-memory MemTable.
  4. write() returns — the caller's ack is guaranteed after step 2's fsync.
  5. Background drainer thread wakes every `drain_interval` seconds, calls
     MemoryStore.remember() for each MemTable entry, then removes flushed
     entries from the MemTable and marks them in the tombstone file.
  6. On startup, WriteQueue reads the App-WAL, skips tombstoned IDs, and
     rebuilds the MemTable from the surviving lines.

WAL lifecycle
-------------
The App-WAL is an append-only NDJSON file at ~/.daecore/write_queue.wal.jsonl.
Flushed records are tracked in a companion tombstone file
(~/.daecore/write_queue.wal.tombstone), which is a plain text file of
newline-separated record IDs.

Tombstone design was chosen over WAL-rewrite because:
  - Rewriting the WAL on every flush requires a file-level rename-swap
    (temp write + os.replace) — on Windows this fails if any reader has the
    file open, and is expensive for high-write-rate bursts.
  - A tombstone file is append-only (same fsync cost as the WAL) and
    compaction (drop tombstoned IDs from both files) is deferred until the
    WAL grows past ``wal_compact_trigger_bytes`` (default 2 × ``max_bytes``).
    Compaction also runs once at startup after WAL replay so a long-idle
    process picks up the smaller WAL on the next launch.

MemTable caps
-------------
The MemTable is bounded by:
  - MAX_ENTRIES = 1000 records, OR
  - MAX_BYTES = 10 MiB total content size (whichever is hit first).
Past either cap, write() raises MemTableFullError — callers must handle
backpressure rather than silently losing writes.  Cap enforcement covers
dedup writes too: replacing an existing record with a larger payload is
rejected if the new byte delta would push past the byte cap.

Drainer health
--------------
is_stalled() returns True if the drainer thread has not completed a flush
cycle in > 5 × drain_interval seconds.  Doctor (Batch 4) will wire this
into the health report; this module only exposes the predicate.

Searcher union
--------------
scan(query_text, limit) returns MemTable entries that token-match the query.
Row shape mirrors SemanticSearcher._to_result so the union in server.py
works without an adapter layer.
"""
from __future__ import annotations

import collections
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

from daecore.memory.schema import MemoryState, MemoryTier

# Default caps — callers may override for tests.
MAX_ENTRIES: int = 1000
MAX_BYTES: int = 10 * 1024 * 1024  # 10 MiB

# WAL file size that triggers runtime compaction, as a multiple of max_bytes.
# At this threshold at least half the WAL is tombstoned or dedup duplicates,
# so a rewrite is guaranteed to shrink the file by a useful margin.
WAL_COMPACT_TRIGGER_MULTIPLIER: int = 2

# Default drainer interval in seconds.
DEFAULT_DRAIN_INTERVAL: float = 0.3  # 300 ms

# Stall threshold multiplier.
_STALL_MULTIPLIER: int = 5

# Poison-pill eviction: max flush failures (on cycles where the store was
# HEALTHY — see _drain_once) before a record is moved to the dead-letter file.
# A store-wide outage never counts toward this, so eviction is record-specific.
_MAX_FLUSH_ATTEMPTS: int = 5

# In-memory dead-letter snapshot cap (oldest dropped when full); the DURABLE
# trace is the dead-letter file (_dlq_path), which is never bounded here.
_DLQ_MAX: int = 128


class MemTableFullError(RuntimeError):
    """Raised when a write would exceed the MemTable hard cap.

    Callers must handle backpressure — writes are never silently dropped.
    """


class WriteQueue:
    """Crash-safe write buffer for daecore_remember writes.

    Parameters
    ----------
    wal_path:
        Path to the App-WAL NDJSON file.  Defaults to
        ~/.daecore/write_queue.wal.jsonl.
    memory_store:
        A MemoryStore instance used by the drainer to flush records to the
        durable JSONL store.  May be None for tests that only exercise the
        WAL/MemTable layer.
    drain_interval:
        Drainer wake period in seconds.  Lower values reduce latency;
        higher values reduce I/O pressure.  Default 0.3 s.
    max_entries:
        Hard cap on MemTable entry count.
    max_bytes:
        Hard cap on total MemTable content size in bytes.
    wal_compact_trigger_bytes:
        WAL file size at which runtime compaction fires after a drain
        cycle.  Defaults to ``WAL_COMPACT_TRIGGER_MULTIPLIER × max_bytes``.
    _start_drainer:
        Internal flag for tests.  Set False to construct without starting
        the background thread.
    """

    def __init__(
        self,
        wal_path: Path | str | None = None,
        *,
        memory_store: Any | None = None,
        drain_interval: float = DEFAULT_DRAIN_INTERVAL,
        max_entries: int = MAX_ENTRIES,
        max_bytes: int = MAX_BYTES,
        wal_compact_trigger_bytes: int | None = None,
        on_record_flushed: Any | None = None,
        _start_drainer: bool = True,
    ) -> None:
        if wal_path is None:
            from daecore.paths import home
            wal_path = home() / 'write_queue.wal.jsonl'

        self._wal_path = Path(wal_path)
        self._tombstone_path = self._wal_path.with_suffix('.wal.tombstone')
        # Durable dead-letter file: an evicted poison record is appended here
        # (NDJSON) before it is tombstoned, so a record dropped from the live
        # queue is still recoverable by an operator — the in-memory deque is
        # bounded + process-local and would otherwise be the only trace.
        self._dlq_path = self._wal_path.with_suffix('.wal.deadletter')
        self._memory_store = memory_store
        # Optional post-flush hook: called with the durably-stored
        # MemoryRecord after each successful flush (the index-projection
        # outbox seam). Exceptions are contained in _flush_one.
        self._on_record_flushed = on_record_flushed
        self._drain_interval = drain_interval
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        if wal_compact_trigger_bytes is None:
            wal_compact_trigger_bytes = max_bytes * WAL_COMPACT_TRIGGER_MULTIPLIER
        self._wal_compact_trigger_bytes = wal_compact_trigger_bytes

        # MemTable: dict keyed by record id for O(1) dedup and lookup.
        self._table: dict[str, dict] = {}
        # Approximate byte count across all content fields.
        self._table_bytes: int = 0
        # Current on-disk WAL size in bytes; kept in sync with append + compact.
        self._wal_bytes: int = 0

        self._lock = threading.Lock()

        # Poison-pill eviction tracking: per-id flush failure counts, incremented
        # ONLY on a drain cycle where the store proved healthy (>=1 other flush
        # succeeded). Touched only from _drain_once (single drainer thread).
        self._flush_failures: dict[str, int] = {}
        # Dead-letter queue: bounded deque of (record_id, record, repr(exc)) tuples
        # for records evicted as poison. The durable trace is _dlq_path; this is
        # the live observability snapshot (dead_letters()).
        self._dead_letters: collections.deque = collections.deque(maxlen=_DLQ_MAX)

        # Stall tracking.
        self._last_flush_at: float | None = None
        self._drainer_thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        # Ensure WAL directory exists.
        self._wal_path.parent.mkdir(parents=True, exist_ok=True)

        # Replay WAL into MemTable on startup.
        self._replay()

        if _start_drainer and memory_store is not None:
            self._start_drainer_thread()

    # ------------------------------------------------------------------
    # WAL helpers
    # ------------------------------------------------------------------

    def _read_tombstone(self) -> set[str]:
        """Return the set of record IDs already flushed to the durable store."""
        try:
            text = self._tombstone_path.read_text(encoding='utf-8')
            return {line.strip() for line in text.splitlines() if line.strip()}
        except FileNotFoundError:
            return set()

    def _append_tombstone(self, record_id: str) -> None:
        """Mark a record as flushed by appending its ID to the tombstone file."""
        with self._tombstone_path.open('a', encoding='utf-8') as fh:
            fh.write(record_id + '\n')
            fh.flush()
            os.fsync(fh.fileno())

    def _append_wal(self, record: dict) -> None:
        """Append one JSONL line to the WAL and fsync.

        Caller must hold self._lock.
        """
        line = json.dumps(record, sort_keys=True) + '\n'
        encoded = line.encode('utf-8')
        with self._wal_path.open('ab') as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        self._wal_bytes += len(encoded)

    def _replay(self) -> None:
        """Read WAL + tombstone on startup and rebuild MemTable.

        Partial lines (crash mid-write) are skipped silently — a partial
        JSON line is not a valid record and the write that created it never
        returned to the caller, so it was never ack'd.
        """
        tombstoned = self._read_tombstone()
        try:
            raw = self._wal_path.read_bytes()
        except FileNotFoundError:
            return

        for raw_line in raw.splitlines():
            line = raw_line.decode('utf-8', errors='replace').strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # Partial / corrupt line — skip (crash-replay tolerance).
                continue
            if not isinstance(record, dict):
                continue
            record_id = record.get('id')
            if not record_id or record_id in tombstoned:
                continue
            # Re-insert without cap check (replay from durable WAL).
            self._table[record_id] = record

        # Recompute bytes from the SURVIVING entries: dedup leaves multiple
        # WAL lines per id and the dict keeps only the last version, so
        # summing every line would inflate the counter (~Nx per rewritten
        # record) and trigger premature MemTableFullError backpressure for
        # the rest of the process's life.
        self._table_bytes = sum(
            len(rec.get('content', '').encode('utf-8'))
            for rec in self._table.values()
        )

        # Compact: rewrite WAL to only surviving entries, reset tombstone.
        self._compact_wal()

    def _compact_wal(self) -> None:
        """Rewrite WAL to only the current MemTable entries and clear tombstone.

        Caller must either hold self._lock or run before the drainer thread
        starts (startup replay).  After a successful rewrite, self._wal_bytes
        is resynced from the new file's size on disk.
        """
        surviving = list(self._table.values())
        # Write new WAL content atomically via temp file + rename.
        tmp = self._wal_path.with_suffix('.wal.tmp')
        new_size = 0
        try:
            with tmp.open('wb') as fh:
                for rec in surviving:
                    line = (json.dumps(rec, sort_keys=True) + '\n').encode('utf-8')
                    fh.write(line)
                    new_size += len(line)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(str(tmp), str(self._wal_path))
        except Exception:
            # Compaction is best-effort; if it fails the WAL is still valid
            # (old entries + tombstone covers them).
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            return
        # Clear tombstone only after WAL is compacted.
        try:
            self._tombstone_path.unlink(missing_ok=True)
        except Exception:
            pass
        self._wal_bytes = new_size

    def _maybe_compact_wal(self) -> None:
        """Trigger runtime compaction when the WAL has grown past threshold.

        Re-checks the trigger under the lock to avoid a redundant rewrite
        when two drain cycles race to compact the same WAL.
        """
        with self._lock:
            if self._wal_bytes <= self._wal_compact_trigger_bytes:
                return
            self._compact_wal()

    # ------------------------------------------------------------------
    # Public write API
    # ------------------------------------------------------------------

    def write(self, record: dict) -> None:
        """Write a record to the WAL (fsync) and MemTable.

        Returns only after the WAL line is fsynced — callers can treat
        this return as a durable ack.

        Raises MemTableFullError if the MemTable is at capacity.  The WAL
        is NOT written in that case (backpressure, not data loss).  The cap
        applies to dedup writes too: a replacement with a larger payload is
        rejected if the new byte delta would push past max_bytes.
        """
        record_id = record.get('id')
        if not record_id:
            raise ValueError("record must have an 'id' field")

        content_bytes = len(record.get('content', '').encode('utf-8'))

        with self._lock:
            # Project the post-write state for a unified cap check.  Dedup
            # leaves the entry count unchanged and shifts bytes by the
            # delta between old and new payloads; a fresh insert grows both.
            if record_id in self._table:
                old_bytes = len(self._table[record_id].get('content', '').encode('utf-8'))
                delta_bytes = content_bytes - old_bytes
                projected_entries = len(self._table)
            else:
                delta_bytes = content_bytes
                projected_entries = len(self._table) + 1
            projected_bytes = self._table_bytes + delta_bytes

            if projected_entries > self._max_entries or projected_bytes > self._max_bytes:
                raise MemTableFullError(
                    f"MemTable at capacity: {len(self._table)} entries / "
                    f"{self._table_bytes} bytes. Drain pending writes first."
                )

            # WAL first, then MemTable (crash-safe ordering).  Dedup appends
            # a new WAL line — last-write-wins on the next replay — and the
            # extra line is reclaimed by the next runtime compaction.
            self._append_wal(record)
            self._table[record_id] = record
            self._table_bytes += delta_bytes

    # ------------------------------------------------------------------
    # MemTable read API
    # ------------------------------------------------------------------

    def get(self, record_id: str) -> dict | None:
        """Return a MemTable record by ID, or None if not present."""
        with self._lock:
            return self._table.get(record_id)

    def scan(self, query_text: str, limit: int = 20) -> list[dict]:
        """Return MemTable entries that token-match query_text.

        Uses simple lowercase token-overlap (not BM25) — MemTable is bounded
        to 1000 entries so full BM25 is not needed.

        Row shape mirrors SemanticSearcher._to_result so the union in
        server.py can concatenate results without an adapter:
            {chunk_id, text, content, source, source_path, file,
             section_path, date, type, title, score}
        """
        tokens = set(query_text.lower().split())
        results = []
        with self._lock:
            snapshot = list(self._table.values())

        for record in snapshot:
            content = record.get('content', '')
            content_lower = content.lower()
            if any(t in content_lower for t in tokens if t):
                results.append(_to_searcher_row(record))
            if len(results) >= limit:
                break
        return results

    def memtable_ids(self) -> set[str]:
        """Return the set of record IDs currently in the MemTable."""
        with self._lock:
            return set(self._table.keys())

    def memtable_size(self) -> tuple[int, int]:
        """Return (entry_count, byte_total) for the current MemTable."""
        with self._lock:
            return len(self._table), self._table_bytes

    def dead_letters(self) -> list[tuple[str, dict, str]]:
        """Return a snapshot of the dead-letter queue for observability.

        Each entry is a (record_id, record, repr_exc) tuple representing a
        record evicted after _MAX_FLUSH_ATTEMPTS consecutive flush failures.
        The list is ordered oldest-first; the deque is bounded to _DLQ_MAX
        entries (oldest are silently dropped when the queue is full).
        """
        with self._lock:
            return list(self._dead_letters)

    # ------------------------------------------------------------------
    # Drainer
    # ------------------------------------------------------------------

    def _start_drainer_thread(self) -> None:
        self._stop_event.clear()
        t = threading.Thread(target=self._drain_loop, daemon=True, name='daecore-drainer')
        self._drainer_thread = t
        t.start()

    def _drain_loop(self) -> None:
        """Background thread: flush MemTable entries to MemoryStore."""
        while not self._stop_event.wait(timeout=self._drain_interval):
            self._drain_once()

    def _drain_once(self) -> None:
        """Flush all current MemTable entries to MemoryStore."""
        if self._memory_store is None:
            return
        with self._lock:
            to_flush = list(self._table.items())

        flushed: list[tuple[str, dict]] = []
        failed: list[tuple[str, dict, Exception]] = []
        for record_id, record in to_flush:
            try:
                self._flush_one(record)
                flushed.append((record_id, record))
                # Clear any prior failure count on success.
                self._flush_failures.pop(record_id, None)
            except Exception as exc:
                # Log but do not abort the drainer — other records may succeed.
                print(
                    f"daecore drainer: flush failed for id={record_id!r}: {exc}",
                    file=sys.stderr,
                )
                failed.append((record_id, record, exc))

        # Poison-pill eviction — ONLY when the store proved healthy THIS cycle
        # (>=1 record flushed). A drain where EVERY record failed is the
        # signature of a transient store-wide outage (e.g. SQLite "database is
        # locked" / a Windows file-lock) — NOT a poison record. Evicting then
        # would convert a recoverable outage into permanent loss of ack'd
        # writes, violating the WAL's ack-after-fsync contract. So on an all-fail
        # cycle, nothing increments and the next cycle retries (the original safe
        # behavior). A record that keeps failing WHILE OTHERS SUCCEED is
        # genuinely record-specific poison and is evicted after
        # _MAX_FLUSH_ATTEMPTS such cycles. A lone always-failing record (every
        # cycle is all-fail) is never evicted — retried forever, the accepted
        # fallback, since it cannot be distinguished from an outage of one.
        if failed and flushed:
            for record_id, record, exc in failed:
                self._flush_failures[record_id] = (
                    self._flush_failures.get(record_id, 0) + 1
                )
                if self._flush_failures[record_id] >= _MAX_FLUSH_ATTEMPTS:
                    # Clear the counter ONLY if the record was durably evicted;
                    # a persist-failed eviction keeps the counter so the next
                    # healthy cycle re-attempts (the record stays in the queue).
                    if self._evict_poison(record_id, record, exc):
                        self._flush_failures.pop(record_id, None)

        if flushed:
            # Remove from MemTable and write tombstones — but ONLY for records
            # whose table entry is still the exact object just flushed. A same-id
            # dedup write landing during the flush I/O window (outside the
            # lock) replaces the dict value; popping/tombstoning by id alone
            # would evict the NEWER ack'd content and mask its WAL line on
            # replay — durable loss of an acknowledged write. Superseded
            # entries stay queued and flush on the next cycle.
            tombstone_ids: list[str] = []
            with self._lock:
                for rid, flushed_rec in flushed:
                    if self._table.get(rid) is not flushed_rec:
                        continue
                    self._table.pop(rid, None)
                    self._table_bytes -= len(
                        flushed_rec.get('content', '').encode('utf-8')
                    )
                    if self._table_bytes < 0:
                        self._table_bytes = 0
                    tombstone_ids.append(rid)
            # Tombstone writes are outside the lock (I/O, not MemTable mutation).
            for rid in tombstone_ids:
                try:
                    self._append_tombstone(rid)
                except Exception as exc:
                    print(
                        f"daecore drainer: tombstone write failed for {rid!r}: {exc}",
                        file=sys.stderr,
                    )
            self._last_flush_at = time.monotonic()
            # Reclaim WAL space if the file has grown past threshold.
            # No-op when the WAL is still small; cheap stat-free check.
            self._maybe_compact_wal()

    def _evict_poison(self, record_id: str, record: dict, exc: Exception) -> bool:
        """Evict a proven-poison record (repeatedly failed while the store was
        healthy). Returns True iff the record was durably moved to the
        dead-letter file AND removed from the queue.

        Durability ordering is load-bearing: the record is persisted to the
        durable dead-letter file FIRST (fsync'd), and ONLY after that is
        confirmed is it popped from the MemTable + tombstoned (which makes it
        unrecoverable from the WAL). If the dead-letter persist fails, the
        eviction is ABORTED — the record is left in the MemTable + WAL and
        retried on the next healthy cycle (eviction re-attempted), so an ack'd
        write is never destroyed without a recoverable copy. Fail-soft: never
        propagates out of the drain loop."""
        try:
            # Persist FIRST. A failure here aborts the eviction (return False) so
            # the record stays durable in the WAL — never popped/tombstoned
            # without its dead-letter copy on disk.
            if not self._persist_dead_letter(record_id, record, exc):
                return False
            self._dead_letters.append((record_id, record, repr(exc)))
            with self._lock:
                evicted = self._table.pop(record_id, None)
                if evicted is not None:
                    self._table_bytes -= len(evicted.get('content', '').encode('utf-8'))
                    if self._table_bytes < 0:
                        self._table_bytes = 0
            print(
                f"daecore drainer: POISON - dropping id={record_id!r} after "
                f"{_MAX_FLUSH_ATTEMPTS} failed flushes while the store was healthy "
                f"(record-specific; preserved to {self._dlq_path.name}): {exc}",
                file=sys.stderr,
            )
            # Tombstone so replay never resurrects the evicted record into an
            # endless re-eviction loop. Safe now that the payload is durably
            # captured in the dead-letter file above. A tombstone-write failure
            # is tolerated: the record reappears on a crash restart and is
            # re-evicted (a harmless duplicate dead-letter line) — never lost.
            try:
                self._append_tombstone(record_id)
            except Exception as tomb_exc:
                print(
                    f"daecore drainer: tombstone write failed for evicted "
                    f"{record_id!r}: {tomb_exc}",
                    file=sys.stderr,
                )
            return True
        except Exception as evict_exc:
            # Eviction itself must never propagate out of the drain loop.
            print(
                f"daecore drainer: eviction error for id={record_id!r}: {evict_exc}",
                file=sys.stderr,
            )
            return False

    def _persist_dead_letter(self, record_id: str, record: dict, exc: Exception) -> bool:
        """Append an evicted record to the durable dead-letter NDJSON file and
        fsync it. Returns True iff the line is confirmed durable.

        Never raises — but the boolean return is the eviction's durability gate:
        a False here keeps the record in the queue (see _evict_poison) rather
        than tombstoning a write whose only recoverable copy failed to land. The
        fsync matches the WAL/tombstone durability discipline so the dead-letter
        copy is on disk before the WAL entry is tombstoned away."""
        import json as _json
        try:
            line = _json.dumps(
                {'record_id': record_id, 'record': record, 'error': repr(exc)},
                ensure_ascii=False, separators=(',', ':'), default=str,
            ) + '\n'
            with open(self._dlq_path, 'a', encoding='utf-8') as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            return True
        except Exception as e:  # noqa: BLE001 — never raise; signal via return
            print(
                f"daecore drainer: dead-letter persist failed for {record_id!r} "
                f"(eviction aborted, record retained): {e}",
                file=sys.stderr,
            )
            return False

    def _flush_one(self, record: dict) -> None:
        """Persist one MemTable record to MemoryStore.

        Translates the flat record dict into MemoryStore.remember() kwargs.

        When the record carries a ``_stamped_source`` field (set by the MCP
        server's ``remember`` handler from the MCP ``clientInfo.name``
        handshake), it is passed as ``_stamped_source=`` to
        ``MemoryStore.remember`` so the record lands with
        ``source_origin='stamped'``.  Without this pass-through the record
        would arrive with the plain ``source=`` kwarg and be tagged as
        ``source_origin='override'``, losing the trust-chain distinction.
        """
        # None passes through untouched: a free-form record (no declared
        # types) lets MemoryStore.remember run the comprehension classifier;
        # forcing a default here would silently disable facet stamping.
        types = record.get('types') or None
        tier_val = record.get('tier')
        try:
            tier = MemoryTier(tier_val) if tier_val else None
        except ValueError:
            tier = None

        stamped_source = record.get('_stamped_source')
        # Carry the scanner verdicts into durable storage — without this
        # the WAL-side flags are dropped at flush time and `install
        # --check-records` and doctor can't surface flagged or unscanned records.
        scanner_flagged = bool(record.get('_daecore_scanner_flagged'))
        scanner_unavailable = bool(record.get('_daecore_scanner_unavailable'))
        # Origin workspace, resolved per-request from the relay cwd by the
        # remember MCP tool and carried on the WAL record. Thread it through so
        # write provenance matches recall scoping instead of being re-resolved
        # from the global pointer at this (async) drain time. Omit the kwarg for a
        # pre-update WAL record (no key) so the engine keeps its legacy
        # pointer-based stamp for it -- an explicit None would wrongly clear it.
        workspace_kw = (
            {'workspace_id': record['workspace_id']}
            if 'workspace_id' in record else {}
        )
        # epistemic_class (trust pedigree), memory_kind (procedural classifier
        # facet), and action_vector (the MUST/Caution/Consider authority) must
        # survive the drain. Dropping memory_kind silently demotes a procedural
        # record to a plain observation. Salience fires by inference only, so no
        # explicit trigger payload travels with the record.
        if stamped_source is not None:
            stored = self._memory_store.remember(
                content=record.get('content', ''),
                types=types,
                tier=tier,
                scope=record.get('scope'),
                tags=record.get('tags'),
                confidence=record.get('confidence'),
                state=MemoryState.CANDIDATE,
                _stamped_source=stamped_source,
                epistemic_class=record.get('epistemic_class'),
                memory_kind=record.get('memory_kind'),
                action_vector=record.get('action_vector'),
                scanner_flagged=scanner_flagged,
                scanner_unavailable=scanner_unavailable,
                **workspace_kw,
            )
        else:
            stored = self._memory_store.remember(
                content=record.get('content', ''),
                types=types,
                tier=tier,
                scope=record.get('scope'),
                tags=record.get('tags'),
                confidence=record.get('confidence'),
                state=MemoryState.CANDIDATE,
                source=record.get('source', 'agent'),
                epistemic_class=record.get('epistemic_class'),
                memory_kind=record.get('memory_kind'),
                action_vector=record.get('action_vector'),
                scanner_flagged=scanner_flagged,
                scanner_unavailable=scanner_unavailable,
                **workspace_kw,
            )
        # Index-projection outbox hook: the durable record is on disk, so a
        # projection failure loses only index freshness (repaired by the next
        # full reindex), never the memory itself — fail-soft by design.
        if self._on_record_flushed is not None:
            try:
                self._on_record_flushed(stored)
            except Exception as e:  # noqa: BLE001
                print(f"daecore: memory index projection failed: {e}", file=sys.stderr)

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def is_stalled(self) -> bool:
        """Return True if the drainer has not flushed in 5× drain_interval.

        Returns False when no flush has been attempted yet (nothing to drain),
        or when the drainer is not running.
        """
        if self._drainer_thread is None or not self._drainer_thread.is_alive():
            return False
        if self._last_flush_at is None:
            # No flush yet — only stalled if enough time has passed since start.
            # Track thread start time via the stop_event cleared-at time;
            # fall back to: not stalled until first flush opportunity has passed.
            return False
        elapsed = time.monotonic() - self._last_flush_at
        threshold = self._drain_interval * _STALL_MULTIPLIER
        return elapsed > threshold

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def stop(self, *, timeout: float = 2.0) -> None:
        """Signal the drainer to stop and wait for it to exit."""
        self._stop_event.set()
        if self._drainer_thread is not None:
            self._drainer_thread.join(timeout=timeout)
            self._drainer_thread = None

    def restart_drainer(self) -> None:
        """Restart the background drainer thread (used after a stop/stall)."""
        if self._memory_store is None:
            return
        self.stop(timeout=1.0)
        self._start_drainer_thread()


# ------------------------------------------------------------------
# Row shape adapter
# ------------------------------------------------------------------

def _to_searcher_row(record: dict) -> dict:
    """Translate a MemTable record dict to SemanticSearcher result shape.

    Fields:
        chunk_id    — record['id']
        text        — record['content']  (primary text field)
        content     — record['content']  (alias)
        source      — 'memory' (MemTable entries are from the memory lane)
        source_path — None (no file path for memory records)
        section_path — None
        date        — record['created_at'] if present
        type        — first element of record['types'], or 'observation'
        title       — record.get('title')
        score       — record['confidence'] (confidence as a proxy score)
    """
    types = record.get('types') or ['observation']
    return {
        'chunk_id': record.get('id'),
        'text': record.get('content', ''),
        'content': record.get('content', ''),
        'source': 'memory',
        'source_path': None,
        'section_path': None,
        'date': record.get('created_at'),
        'type': types[0] if types else 'observation',
        'title': record.get('title'),
        'score': float(record.get('confidence', 0.70)),
        # Carry scope so `_scope_filter_memtable_entries` can apply
        # strict/relaxed/all gating against pending writes.
        'scope': record.get('scope'),
        # Carry the scanner verdict so the recall WAL-overlay can withhold a
        # flagged pending write (the overlay appends directly to results,
        # bypassing the durable-hit content filter).
        'scanner_flagged': bool(record.get('_daecore_scanner_flagged')),
    }


__all__ = [
    'MemTableFullError',
    'WriteQueue',
    'DEFAULT_DRAIN_INTERVAL',
    'MAX_ENTRIES',
    'MAX_BYTES',
    'WAL_COMPACT_TRIGGER_MULTIPLIER',
    '_MAX_FLUSH_ATTEMPTS',
    '_DLQ_MAX',
]
