"""JSONL file I/O layer for generated-memory records, events, and edges.

Handles file paths, atomic writes, file locking, and parse-skip reads.
Contains no business rules — callers (Engine, migration helpers) make
all decisions about what to persist.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any

from daecore.memory.schema import (
    MemoryEdge,
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    ProjectionObligation,
    utc_now,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect


def _requires_store_effect(effect: Effect):
    def decorate(method):
        @wraps(method)
        def guarded(*args, **kwargs):
            require_operation_authority(Authority.CANONICAL_STORE, effect)
            return method(*args, **kwargs)

        return guarded

    return decorate

if os.name == 'nt':
    import msvcrt
else:
    import fcntl

DEFAULT_RECENT_EVENT_SCAN_BYTES = 2_000_000
DEFAULT_LOCK_TIMEOUT_SECONDS = 5.0
DEFAULT_LOCK_RETRY_INTERVAL_SECONDS = 0.05


class MemoryStoreWriteError(RuntimeError):
    """Raised when generated-memory storage cannot confirm persistence."""


class MemoryStoreLockTimeout(MemoryStoreWriteError, TimeoutError):
    """Raised when the memory store lock cannot be acquired quickly."""


class JsonlBackend:
    """File I/O and locking for records.jsonl / events.jsonl / edges.jsonl.

    Handles atomic writes, file locking, and skip-on-parse-error reads.
    Contains no business rules — callers (Engine, migration helpers) make
    all decisions about what to persist.
    """

    def __init__(self, config_or_root):
        memory_root = getattr(config_or_root, 'memory_root', None)
        repo_root_attr = getattr(config_or_root, 'repo_root', None)
        if repo_root_attr is None and not hasattr(config_or_root, 'memory_root'):
            repo_root_attr = config_or_root
        self.repo_root = Path(repo_root_attr) if repo_root_attr is not None else None
        if memory_root is not None:
            self.memory_dir = Path(memory_root)
        elif self.repo_root is not None:
            self.memory_dir = self.repo_root / '.daecore' / 'memory'
        else:
            raise TypeError(
                'MemoryStore requires either memory_root or repo_root on '
                'the config; both were absent.'
            )
        self.records_path = self.memory_dir / 'records.jsonl'
        self.events_path = self.memory_dir / 'events.jsonl'
        self.edges_path = self.memory_dir / 'edges.jsonl'
        self.lock_path = self.memory_dir / '.store.lock'
        self._thread_lock = threading.RLock()
        self._lock_depth = 0
        self._lock_handle = None
        self.lock_timeout_seconds = max(
            0.0,
            float(getattr(
                config_or_root,
                'lock_timeout_seconds',
                DEFAULT_LOCK_TIMEOUT_SECONDS,
            )),
        )
        self.lock_retry_interval_seconds = max(
            0.001,
            float(getattr(
                config_or_root,
                'lock_retry_interval_seconds',
                DEFAULT_LOCK_RETRY_INTERVAL_SECONDS,
            )),
        )
        # In-memory projection queue — see the projection section below.
        self._projection_lock = threading.Lock()
        self._projection_seq = 0
        self._projection_pending: dict[str, ProjectionObligation] = {}

    def _ensure_dir(self) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)

    def _acquire_file_lock_nonblocking(self, handle) -> bool:
        try:
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def _release_file_lock(self, handle) -> None:
        handle.seek(0)
        if os.name == 'nt':
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _fsync_parent_dir(self, path: Path) -> None:
        if os.name == 'nt':
            return
        try:
            flags = getattr(os, 'O_DIRECTORY', 0) | os.O_RDONLY
            dir_fd = os.open(path.parent, flags)
        except OSError:
            return
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

    @contextmanager
    def _locked(self):
        self._ensure_dir()
        with self._thread_lock:
            if self._lock_depth == 0:
                handle = self.lock_path.open('a+b')
                try:
                    if handle.tell() == 0:
                        handle.write(b'\0')
                        handle.flush()
                        os.fsync(handle.fileno())
                    handle.seek(0)
                    deadline = time.monotonic() + self.lock_timeout_seconds
                    while not self._acquire_file_lock_nonblocking(handle):
                        if time.monotonic() >= deadline:
                            raise MemoryStoreLockTimeout(
                                'timed out waiting for memory store lock '
                                f'{self.lock_path} after '
                                f'{self.lock_timeout_seconds:.3f}s'
                            )
                        time.sleep(self.lock_retry_interval_seconds)
                except Exception:
                    handle.close()
                    raise
                self._lock_handle = handle
            self._lock_depth += 1
            try:
                yield
            finally:
                self._lock_depth -= 1
                if self._lock_depth == 0 and self._lock_handle is not None:
                    handle = self._lock_handle
                    self._lock_handle = None
                    try:
                        self._release_file_lock(handle)
                    finally:
                        handle.close()

    @_requires_store_effect(Effect.MUTATE)
    def _atomic_write_text(self, path: Path, text: str) -> None:
        self._ensure_dir()
        tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
        try:
            with tmp.open('w', encoding='utf-8') as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            self._fsync_parent_dir(path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def _read_records(self) -> dict[str, MemoryRecord]:
        if not self.records_path.exists():
            return {}
        records: dict[str, MemoryRecord] = {}
        for line in self.records_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                record = MemoryRecord.from_dict(json.loads(line))
                records[record.id] = record
        return records

    def iter_record_batches(self, *, batch_size: int = 256):
        """Stream a stable snapshot without pinning the live JSONL handle."""
        if batch_size < 1:
            raise ValueError("record batch size must be positive")
        if not self.records_path.exists():
            return
        fd, snapshot_name = tempfile.mkstemp(
            prefix="daecore-memory-read-",
            suffix=".jsonl",
        )
        os.close(fd)
        snapshot = Path(snapshot_name)
        try:
            # Writers hold the same cross-process lock through atomic replace.
            # Keep that exclusion only for the file copy; model inference over
            # yielded batches must never retain a live records.jsonl handle.
            with self._locked():
                if not self.records_path.exists():
                    return
                shutil.copyfile(self.records_path, snapshot)
            batch: list[MemoryRecord] = []
            with snapshot.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    batch.append(MemoryRecord.from_dict(json.loads(line)))
                    if len(batch) >= batch_size:
                        yield batch
                        batch = []
            if batch:
                yield batch
        finally:
            snapshot.unlink(missing_ok=True)

    def read_identity_snapshot(self) -> dict[str, object]:
        """Return a path-free semantic identity for the legacy JSONL store."""
        from daecore.memory.schema import MEMORY_SCHEMA_VERSION

        records = [
            record.to_dict()
            for record in sorted(self._read_records().values(), key=lambda item: item.id)
        ]
        events = [event.to_dict() for event in self.list_events()]
        edges = [
            edge.to_dict()
            for edge in sorted(self._read_edges().values(), key=lambda item: item.id)
        ]
        payload = json.dumps(
            {
                'records': records,
                'events': events,
                'edges': edges,
            },
            sort_keys=True,
            separators=(',', ':'),
            ensure_ascii=False,
        ).encode('utf-8')
        pending = self.pending_projection()
        return {
            'semantic_sha256': hashlib.sha256(payload).hexdigest(),
            'schema_version': str(MEMORY_SCHEMA_VERSION),
            'record_count': len(records),
            'projection_outbox_count': len(pending),
            'projection_outbox_max_seq': max(
                (item.seq for item in pending),
                default=0,
            ),
        }

    def get_record(self, record_id: str) -> MemoryRecord | None:
        """Single-record read by id. The JSONL backend has no on-disk index, so
        this is O(store) — acceptable for the small / fresh-install / test stores
        it serves; the production SqlcipherBackend reads by PK in O(1). Mirrors
        that method's contract: returns terminal records too (state gating is a
        recall-layer concern)."""
        return self._read_records().get(record_id)

    def predecessors_of(self, record_id: str) -> list[MemoryRecord]:
        """Records whose ``superseded_by`` points at ``record_id`` — the reverse
        supersession edge for walking a bi-temporal chain backward. O(store) here
        (no on-disk index); the SqlcipherBackend serves this from
        ``idx_records_superseded_by``. Mirrors that contract: returns terminal
        rows, never the record itself.
        """
        return [
            r for r in self._read_records().values()
            if r.superseded_by == record_id
        ]

    def last_observed_at(self):
        """Return the maximum ``observed_at`` across all on-disk records.

        Used by the engine's monotonic-clock enforcement:
        a new record's ``observed_at`` MUST NOT regress below the most-recent
        ``observed_at`` already in the store. Returns ``None`` when the store
        is empty or no record carries an ``observed_at`` field (legacy v1
        records written before the multi-axis schema bump).
        """
        records = self._read_records()
        candidates = [r.observed_at for r in records.values() if r.observed_at is not None]
        if not candidates:
            return None
        return max(candidates)

    def _write_records(self, records: dict[str, MemoryRecord]) -> None:
        old_payloads = {
            record_id: json.dumps(record.to_dict(), sort_keys=True)
            for record_id, record in self._read_records().items()
        }
        ordered = sorted(records.values(), key=lambda r: (r.created_at, r.id))
        new_payloads = {
            record.id: json.dumps(record.to_dict(), sort_keys=True)
            for record in ordered
        }
        self._atomic_write_text(
            self.records_path,
            ''.join(new_payloads[record.id] + '\n' for record in ordered),
        )
        # Enqueue only after the write is durable: an obligation must never
        # reference state that was not persisted. Mirrors the encrypted
        # backend's write_records diff semantics.
        for record_id in sorted(old_payloads.keys() - new_payloads.keys()):
            self._enqueue_projection(record_id, 'delete')
        for record_id in sorted(new_payloads):
            if old_payloads.get(record_id) != new_payloads[record_id]:
                self._enqueue_projection(record_id, 'upsert')

    # ------------------------------------------------------------------
    # In-memory projection queue (live write → retrieval-index sync)
    # ------------------------------------------------------------------
    #
    # Non-durable peer of the encrypted backend's projection_outbox table:
    # records.jsonl is the canonical store, so a queue lost with the
    # process costs only index freshness until the next refresh.
    # Obligations are keyed by record id with replace semantics — every
    # newer obligation gets a distinct acknowledgement seq, so completing
    # a stale seq can never consume a replacement enqueued concurrently.

    def _enqueue_projection(self, record_id: str, op: str) -> None:
        if op not in {'upsert', 'delete'}:
            raise ValueError(f'unsupported projection operation: {op!r}')
        with self._projection_lock:
            self._projection_seq += 1
            self._projection_pending[record_id] = ProjectionObligation(
                seq=self._projection_seq,
                record_id=record_id,
                op=op,
                enqueued_at=utc_now().isoformat(),
                attempts=0,
                last_error=None,
            )

    def pending_projection(
        self, *, limit: int | None = None, max_attempts: int | None = None,
    ) -> list[ProjectionObligation]:
        with self._projection_lock:
            items = sorted(
                self._projection_pending.values(), key=lambda item: item.seq,
            )
        if max_attempts is not None:
            items = [item for item in items if item.attempts < int(max_attempts)]
        if limit is not None:
            items = items[:max(0, int(limit))]
        return items

    @_requires_store_effect(Effect.MUTATE)
    def complete_projection(self, seq: int) -> None:
        with self._projection_lock:
            for record_id, item in self._projection_pending.items():
                if item.seq == seq:
                    del self._projection_pending[record_id]
                    break

    @_requires_store_effect(Effect.MUTATE)
    def record_projection_failure(self, seq: int, error: str) -> None:
        from dataclasses import replace as _replace

        with self._projection_lock:
            for record_id, item in self._projection_pending.items():
                if item.seq == seq:
                    self._projection_pending[record_id] = _replace(
                        item,
                        attempts=item.attempts + 1,
                        last_error=str(error)[:2000],
                    )
                    break

    def pending_projection_records(
        self, *, limit: int | None = None,
    ) -> list[MemoryRecord]:
        out: list[MemoryRecord] = []
        records: dict[str, MemoryRecord] | None = None
        for item in self.pending_projection(limit=limit):
            if item.op != 'upsert':
                continue
            if records is None:
                records = self._read_records()
            record = records.get(item.record_id)
            if record is not None:
                out.append(record)
        return out

    # ------------------------------------------------------------------
    # Atomic multi-file migration commit (content-rekey crash-safety)
    # ------------------------------------------------------------------

    @property
    def rekey_journal_path(self) -> Path:
        """The crash-recovery journal for an in-flight content-rekey.

        Multi-file ``os.replace`` is NOT atomic across files: a crash between
        the records replace and the events/edges replace would leave records
        content-keyed but events/edges pointing at vanished old ids, and the
        old->new map for re-keyed singletons is hash-unrecoverable (old id is a
        hash of ``scope\\ncontent``, the new id a hash of ``content`` -- not
        invertible). So before any replace, the FULL target state of all three
        files is journaled here; a crashed rerun replays it. The journal is
        plaintext, but so is every JSONL store file -- no encryption invariant
        is at stake (the encrypted backend uses an atomic DB transaction
        instead, never this journal)."""
        return self.memory_dir / '.content-rekey.journal'

    @_requires_store_effect(Effect.REPLACE)
    def commit_rekey(
        self,
        *,
        records: dict[str, MemoryRecord],
        events: list[MemoryEvent],
        edges: dict[str, MemoryEdge],
        bindings: list[dict[str, Any]] | None = None,
    ) -> None:
        """Persist a content-rekey's records+events+edges as a crash-safe unit.

        Journals the full target state of all three files, fsyncs it, then runs
        the three ``os.replace`` calls. A crash before the journal is durable
        loses nothing (no file was replaced). A crash after the journal but
        before/between the replaces is healed by :meth:`recover_pending_rekey`,
        which replays the journal. The journal is removed only after all three
        files are in their final state. ``bindings`` is accepted for interface
        parity with the encrypted backend but ignored -- the JSONL backend has
        no bindings table.

        """
        self._ensure_dir()
        self._write_and_apply_journal(
            records=records, events=events, edges=edges,
        )

    @_requires_store_effect(Effect.REPLACE)
    def commit_snapshot_restore(
        self,
        *,
        records: dict[str, MemoryRecord],
        events: list[MemoryEvent] | None,
        edges: dict[str, MemoryEdge],
        restored_ids: set[str],
    ) -> None:
        """Persist a snapshot restore's records+events+edges as one unit.

        Same journaled-replace crash safety as :meth:`commit_rekey` — a
        crash between the journal and the replaces is healed by
        :meth:`recover_pending_rekey` — but the projection queue is updated
        additively: only the restored ids get an obligation, and pending
        obligations for untouched records survive. ``commit_rekey`` enqueues
        nothing at all here, so a restore routed through it would leave the
        recovered records absent from the retrieval index.

        ``events=None`` leaves ``events.jsonl`` byte-for-byte untouched; the
        caller appends instead. It exists for a caller that could not parse
        the current log and therefore must not rewrite it — replacing a log
        that failed to load would destroy the readable history it still
        holds.
        """
        self._ensure_dir()
        self._write_and_apply_journal(
            records=records, events=events, edges=edges,
        )
        for record_id in sorted(restored_ids):
            self._enqueue_projection(record_id, 'upsert')

    def _write_and_apply_journal(
        self,
        *,
        records: dict[str, MemoryRecord],
        events: list[MemoryEvent] | None,
        edges: dict[str, MemoryEdge],
    ) -> None:
        """Journal the full target state, then replace. ``events=None``
        keeps the existing events file out of the replace set."""
        records_text = ''.join(
            json.dumps(r.to_dict(), sort_keys=True) + '\n'
            for r in sorted(records.values(), key=lambda r: (r.created_at, r.id))
        )
        edges_text = ''.join(
            json.dumps(e.to_dict(), sort_keys=True) + '\n'
            for e in sorted(edges.values(), key=lambda e: (e.created_at, e.id))
        )
        journal = {
            'records': records_text,
            'edges': edges_text,
        }
        if events is not None:
            journal['events'] = ''.join(
                json.dumps(e.to_dict(), sort_keys=True) + '\n' for e in events
            )
        self._write_journal(journal)
        self._apply_journal(journal)
        self._clear_journal()

    @_requires_store_effect(Effect.REPLACE)
    def _write_journal(self, journal: dict[str, str]) -> None:
        """Write the rekey journal durably (fsync file AND parent dir) so a
        crash after this returns leaves a replayable manifest on disk."""
        path = self.rekey_journal_path
        tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
        try:
            with tmp.open('w', encoding='utf-8') as f:
                f.write(json.dumps(journal, sort_keys=True))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            self._fsync_parent_dir(path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def _apply_journal(self, journal: dict[str, str]) -> None:
        """Replace the journaled files with their target state. Each file
        write is itself atomic (temp + replace); the journal makes the SET
        of writes recoverable as a unit. ``events`` is optional: a restore
        that could not parse the existing log journals records+edges only,
        leaving the log untouched."""
        self._atomic_write_text(self.records_path, journal['records'])
        if 'events' in journal:
            self._atomic_write_text(self.events_path, journal['events'])
        self._atomic_write_text(self.edges_path, journal['edges'])

    @_requires_store_effect(Effect.REPLACE)
    def _clear_journal(self) -> None:
        path = self.rekey_journal_path
        try:
            path.unlink()
        except FileNotFoundError:
            return
        self._fsync_parent_dir(path)

    def pending_rekey_journal_bytes(self) -> bytes | None:
        """Return the raw pending journal, or None when none is staged.

        Read-only: maintenance recovery uses the exact bytes as the sealed
        evidence it validates before replaying under the fence.
        """
        try:
            return self.rekey_journal_path.read_bytes()
        except FileNotFoundError:
            return None

    @_requires_store_effect(Effect.REPLACE)
    def recover_pending_rekey(self, *, clear_journal: bool = True) -> bool:
        """Replay a leftover content-rekey journal, if one exists.

        Called at the TOP of ``content_rekey`` (before the census) so a store
        crashed mid-migration is repaired to its full target state before the
        census runs -- otherwise the census would see content-keyed records,
        report zero work, and return the early no-op, masking the orphaned
        events/edges forever. Returns True when a journal was replayed.

        ``clear_journal=False`` replays without removing the journal:
        maintenance recovery replays at its apply boundary but keeps the
        journal as the durable evidence its finalize boundary re-validates,
        then discards via :meth:`discard_pending_rekey`. Replaying the same
        journal twice converges to the same state, so a crash between the
        two boundaries stays repairable.

        A corrupt/unreadable journal is removed rather than crashing the
        migration: the original files are still in a consistent (pre- or
        post-replace) state -- the operator's pre-apply backup is the recovery
        floor for a torn journal -- and leaving a dead journal would block every
        future run."""
        path = self.rekey_journal_path
        if not path.exists():
            return False
        try:
            journal = json.loads(path.read_text(encoding='utf-8'))
            # `events` is optional (see `_apply_journal`); records and edges
            # are always journaled together.
            if not all(k in journal for k in ('records', 'edges')):
                raise ValueError('journal missing records or edges')
        except (json.JSONDecodeError, ValueError, OSError):
            self._clear_journal()
            return False
        self._apply_journal(journal)
        if clear_journal:
            self._clear_journal()
        return True

    @_requires_store_effect(Effect.REPLACE)
    def discard_pending_rekey(self) -> bool:
        """Remove a pending journal without applying it. Returns whether one
        existed. Pairs with ``recover_pending_rekey(clear_journal=False)``."""
        existed = self.rekey_journal_path.exists()
        self._clear_journal()
        return existed

    def _read_edges(self) -> dict[str, MemoryEdge]:
        if not self.edges_path.exists():
            return {}
        edges: dict[str, MemoryEdge] = {}
        for line in self.edges_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                edge = MemoryEdge.from_dict(json.loads(line))
                edges[edge.id] = edge
        return edges

    def _write_edges(self, edges: dict[str, MemoryEdge]) -> None:
        ordered = sorted(edges.values(), key=lambda e: (e.created_at, e.id))
        self._atomic_write_text(
            self.edges_path,
            ''.join(json.dumps(e.to_dict(), sort_keys=True) + '\n' for e in ordered),
        )

    @_requires_store_effect(Effect.MUTATE)
    def _append_event_unlocked(self, event: MemoryEvent) -> None:
        self._ensure_dir()
        with self.events_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(event.to_dict(), sort_keys=True) + '\n')
            f.flush()
            os.fsync(f.fileno())

    def append_event(self, event: MemoryEvent) -> None:
        with self._locked():
            self._append_event_unlocked(event)

    def append_event_type(
        self,
        record_id: str,
        event_type: MemoryEventType,
        *,
        created_at=None,
        reason: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.append_event(MemoryEvent(
            record_id=record_id,
            event_type=event_type,
            created_at=created_at or utc_now(),
            reason=reason,
            metadata=dict(metadata or {}),
        ))

    def list_events(self) -> list[MemoryEvent]:
        if not self.events_path.exists():
            return []
        return [
            MemoryEvent.from_dict(json.loads(line))
            for line in self.events_path.read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]

    def list_edges(self) -> list[MemoryEdge]:
        return list(self._read_edges().values())

    def _recent_events(self, *, max_bytes: int = DEFAULT_RECENT_EVENT_SCAN_BYTES) -> list[MemoryEvent]:
        if not self.events_path.exists():
            return []
        size = self.events_path.stat().st_size
        with self.events_path.open('rb') as f:
            if size > max_bytes:
                f.seek(-max_bytes, os.SEEK_END)
                f.readline()
            data = f.read().decode('utf-8', errors='ignore')
        events: list[MemoryEvent] = []
        for line in data.splitlines():
            if not line.strip():
                continue
            try:
                events.append(MemoryEvent.from_dict(json.loads(line)))
            except (json.JSONDecodeError, ValueError):
                continue
        return events
