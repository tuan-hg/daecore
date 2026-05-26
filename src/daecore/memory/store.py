"""Local generated-memory store for Daecore — public facade."""
from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from typing import Any

# Re-exports kept here so existing ``from daecore.memory.store import X``
# imports continue to resolve without change.
from daecore.memory.engine import (
    _DISTINCT_QUERIES_CAP,
    _PRODUCER_HISTORY_CAP,
    _PROMOTION_DISTINCT_QUERIES_THRESHOLD,
    _QUERY_BEARING_EVENT_TYPES,
    ACTIVATION_PROFILES,
    DEFAULT_OVERLOAD_THRESHOLD,
    DEFAULT_OVERLOAD_WINDOW_HOURS,
    Engine,
    _constrain_content,
    _fit_utf8,
)
from daecore.memory.jsonl_backend import (
    DEFAULT_LOCK_RETRY_INTERVAL_SECONDS,
    DEFAULT_LOCK_TIMEOUT_SECONDS,
    JsonlBackend,
    MemoryStoreLockTimeout,
    MemoryStoreWriteError,
)
from daecore.memory.migration import merge_from as _merge_from
from daecore.memory.migration import migrate_per_repo_memory_if_needed
from daecore.memory.schema import (
    TIER_CONTENT_BYTE_LIMITS,
    MemoryEdge,
    MemoryEdgeType,
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    MemoryState,
    MemoryTier,
)

if os.name == 'nt':
    import msvcrt
else:
    import fcntl

__all__ = [
    'MemoryStore',
    'MemoryStoreLockTimeout',
    'MemoryStoreWriteError',
    'migrate_per_repo_memory_if_needed',
    '_constrain_content',
    '_fit_utf8',
    '_DISTINCT_QUERIES_CAP',
    '_PRODUCER_HISTORY_CAP',
    '_PROMOTION_DISTINCT_QUERIES_THRESHOLD',
    '_QUERY_BEARING_EVENT_TYPES',
    'ACTIVATION_PROFILES',
    'DEFAULT_OVERLOAD_THRESHOLD',
    'DEFAULT_OVERLOAD_WINDOW_HOURS',
    'TIER_CONTENT_BYTE_LIMITS',
]


class MemoryStore:
    """File-backed generated memory store.

    ``records.jsonl`` is the materialized current state; ``events.jsonl`` is
    append-only activation/resolution history. This layer never edits canonical
    source docs.

    Owns the file lock so that test patches on ``store._locked`` or
    ``store._acquire_file_lock_nonblocking`` intercept every lock acquisition
    initiated by the engine or migration helpers.
    """

    def __init__(self, config_or_root):
        self._backend = JsonlBackend(config_or_root)
        self._engine = Engine(self)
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

    # ------------------------------------------------------------------
    # Path attributes — back-compat; tests and callers access these directly.
    # ------------------------------------------------------------------

    @property
    def memory_dir(self):
        return self._backend.memory_dir

    @property
    def repo_root(self):
        return self._backend.repo_root

    @property
    def records_path(self):
        return self._backend.records_path

    @property
    def events_path(self):
        return self._backend.events_path

    @property
    def edges_path(self):
        return self._backend.edges_path

    @property
    def lock_path(self):
        return self._backend.lock_path

    # ------------------------------------------------------------------
    # Locking — lives here so test patches on store._locked /
    # store._acquire_file_lock_nonblocking intercept every acquisition.
    # ------------------------------------------------------------------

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

    @contextmanager
    def _locked(self):
        self._backend._ensure_dir()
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

    # ------------------------------------------------------------------
    # Event passthrough
    # ------------------------------------------------------------------

    def append_event(self, event: MemoryEvent) -> None:
        with self._locked():
            self._backend._append_event_unlocked(event)

    def append_event_type(
        self,
        record_id: str,
        event_type: MemoryEventType,
        *,
        created_at=None,
        reason: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        from daecore.memory.schema import utc_now
        self.append_event(MemoryEvent(
            record_id=record_id,
            event_type=event_type,
            created_at=created_at or utc_now(),
            reason=reason,
            metadata=dict(metadata or {}),
        ))

    def list_events(self) -> list[MemoryEvent]:
        return self._backend.list_events()

    def list_edges(self) -> list[MemoryEdge]:
        return self._backend.list_edges()

    # ------------------------------------------------------------------
    # Engine delegates
    # ------------------------------------------------------------------

    def get(self, record_id: str) -> MemoryRecord | None:
        return self._engine.get(record_id)

    def list_records(self, *, include_inactive: bool = False) -> list[MemoryRecord]:
        return self._engine.list_records(include_inactive=include_inactive)

    def intake_pressure(
        self,
        *,
        now=None,
        threshold: int = DEFAULT_OVERLOAD_THRESHOLD,
        window_hours: float = DEFAULT_OVERLOAD_WINDOW_HOURS,
    ) -> dict[str, Any]:
        return self._engine.intake_pressure(
            now=now, threshold=threshold, window_hours=window_hours,
        )

    def reinforce_edges(
        self,
        record_ids: list[str],
        *,
        now=None,
        edge_type: MemoryEdgeType = MemoryEdgeType.COACTIVATED,
        weight_delta: float = 1.0,
    ) -> list[MemoryEdge]:
        return self._engine.reinforce_edges(
            record_ids, now=now, edge_type=edge_type, weight_delta=weight_delta,
        )

    def save_record(
        self,
        record: MemoryRecord,
        *,
        event_type: MemoryEventType | None = None,
        reason: str | None = None,
    ) -> MemoryRecord:
        return self._engine.save_record(record, event_type=event_type, reason=reason)

    def remember(
        self,
        content: str,
        *,
        tier: MemoryTier | str | None = None,
        source: str = 'agent',
        types: list[str] | None = None,
        type: str | None = None,
        kind: str | None = None,
        scope: str | None = None,
        confidence: float = 0.70,
        tags: list[str] | None = None,
        evidence: dict[str, Any] | None = None,
        now=None,
        state: MemoryState = MemoryState.ACTIVE,
        linked_memory_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        content_byte_limit: int | None = None,
        overload_threshold: int = DEFAULT_OVERLOAD_THRESHOLD,
        overload_window_hours: float = DEFAULT_OVERLOAD_WINDOW_HOURS,
        source_origin: str | None = None,
        _stamped_source: str | None = None,
        scanner_flagged: bool = False,
        scanner_unavailable: bool = False,
        content_type: str | None = None,
        epistemic_class: str | None = None,
        lifecycle_state: str | None = None,
        validation_status: str | None = None,
        action_vector: str | None = None,
        memory_kind: str | None = None,
        zone: str | None = None,
        code_anchors: list[dict[str, Any]] | None = None,
        valid_at=None,
        invalid_at=None,
        observed_at=None,
        superseded_at=None,
    ) -> MemoryRecord:
        return self._engine.remember(
            content,
            tier=tier, source=source, types=types, type=type, kind=kind,
            scope=scope, confidence=confidence, tags=tags, evidence=evidence,
            now=now, state=state, linked_memory_ids=linked_memory_ids,
            metadata=metadata, content_byte_limit=content_byte_limit,
            overload_threshold=overload_threshold,
            overload_window_hours=overload_window_hours,
            source_origin=source_origin, _stamped_source=_stamped_source,
            scanner_flagged=scanner_flagged, scanner_unavailable=scanner_unavailable,
            content_type=content_type, epistemic_class=epistemic_class,
            lifecycle_state=lifecycle_state, validation_status=validation_status,
            action_vector=action_vector, memory_kind=memory_kind,
            zone=zone, code_anchors=code_anchors,
            valid_at=valid_at, invalid_at=invalid_at,
            observed_at=observed_at, superseded_at=superseded_at,
        )

    def activate(
        self,
        record_id: str,
        event_type: MemoryEventType | str,
        *,
        now=None,
        reason: str | None = None,
        coactivated_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        query: str | None = None,
    ) -> MemoryRecord:
        return self._engine.activate(
            record_id, event_type,
            now=now, reason=reason, coactivated_ids=coactivated_ids,
            metadata=metadata, query=query,
        )

    def activate_many(
        self,
        record_ids: list[str],
        event_type: MemoryEventType | str,
        *,
        now=None,
        reason: str | None = None,
        coactivate_all: bool = False,
    ) -> list[MemoryRecord]:
        return self._engine.activate_many(
            record_ids, event_type,
            now=now, reason=reason, coactivate_all=coactivate_all,
        )

    def merge_from(
        self,
        other: MemoryStore,
        *,
        source_scope: str | None = None,
        now=None,
    ) -> dict[str, int]:
        return _merge_from(self, other, source_scope=source_scope, now=now)

    def update_many(
        self,
        records_to_update: list[MemoryRecord],
        *,
        event_type: MemoryEventType | None = None,
        reason: str | None = None,
    ) -> None:
        self._engine.update_many(
            records_to_update, event_type=event_type, reason=reason,
        )
