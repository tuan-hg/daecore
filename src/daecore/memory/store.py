"""Local generated-memory store for Daecore."""
from __future__ import annotations

import json
import os
import threading
import time
import types
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path
from typing import Any

from daecore.memory.decay import current_strength
from daecore.memory.policy import ACTIVATABLE_STATES, TERMINAL_STATES, clamp_half_life
from daecore.memory.schema import (
    TIER_CONTENT_BYTE_LIMITS,
    TIER_DEFAULT_HALF_LIFE_HOURS,
    TIER_DEFAULT_STRENGTH,
    MemoryEdge,
    MemoryEdgeType,
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    MemoryState,
    MemoryTier,
    memory_edge_id,
    memory_id,
    normalize_query,
    tier_for_types,
    utc_now,
)

if os.name == 'nt':
    import msvcrt
else:
    import fcntl

DEFAULT_OVERLOAD_THRESHOLD = 25
DEFAULT_OVERLOAD_WINDOW_HOURS = 1.0
DEFAULT_RECENT_EVENT_SCAN_BYTES = 2_000_000
DEFAULT_LOCK_TIMEOUT_SECONDS = 5.0
DEFAULT_LOCK_RETRY_INTERVAL_SECONDS = 0.05


class MemoryStoreWriteError(RuntimeError):
    """Raised when generated-memory storage cannot confirm persistence."""


class MemoryStoreLockTimeout(MemoryStoreWriteError, TimeoutError):
    """Raised when the memory store lock cannot be acquired quickly."""

# Soft caps so re-assertion loops cannot bloat per-record metadata. ADR
# `2026-05-08-daecore-memory-write-policy.md` 2026-05-09 amendment: producer
# history is durable but bounded; distinct-query history feeds the gate
# but doesn't need infinite history to satisfy the threshold of 2.
_PRODUCER_HISTORY_CAP = 32
_DISTINCT_QUERIES_CAP = 32

# Promotion threshold for `candidate → active`. ADR Decision 3 / 2026-05-09
# amendment: "recall_count ≥ 2 across distinct queries (normalised)."
_PROMOTION_DISTINCT_QUERIES_THRESHOLD = 2

# Event types that bump `recall_count` and therefore admit a query string
# into the distinct-query gate. Matches the set already enumerated inside
# `MemoryStore.activate()`.
_QUERY_BEARING_EVENT_TYPES = frozenset({
    MemoryEventType.RECALLED,
    MemoryEventType.BRIEF,
    MemoryEventType.USED,
    MemoryEventType.VALIDATED,
    MemoryEventType.SYNTHESIZED,
})

ACTIVATION_PROFILES: dict[MemoryEventType, tuple[float, float]] = {
    MemoryEventType.RECALLED: (0.03, 1.03),
    MemoryEventType.BRIEF: (0.08, 1.08),
    MemoryEventType.USED: (0.15, 1.15),
    MemoryEventType.VALIDATED: (0.25, 1.25),
    MemoryEventType.CONTRADICTED: (-0.20, 0.92),
    MemoryEventType.SYNTHESIZED: (0.20, 1.20),
    MemoryEventType.DECAYED: (0.0, 1.0),
    MemoryEventType.EXPIRED: (0.0, 1.0),
    MemoryEventType.ARCHIVED: (0.0, 1.0),
    MemoryEventType.RESOLVED: (0.05, 1.05),
}


class MemoryStore:
    """File-backed generated memory store.

    ``records.jsonl`` is the materialized current state; ``events.jsonl`` is
    append-only activation/resolution history. This layer never edits canonical
    source docs.
    """

    def __init__(self, config_or_root):
        # Path resolution per ADR Decision 6 — memory store is portable
        # across workspaces. Resolution order:
        #   1. `memory_root` attr on the config (production sets this to
        #      `~/.daecore/memory/` so memories survive across repo cwds)
        #   2. Fallback to `<repo_root>/.daecore/memory/` (legacy / tests)
        # Production path is set at config-load time; tests pass the
        # tempdir-rooted fallback by omitting `memory_root`.
        memory_root = getattr(config_or_root, 'memory_root', None)
        repo_root_attr = getattr(config_or_root, 'repo_root', None)
        if repo_root_attr is None and not hasattr(config_or_root, 'memory_root'):
            # Bare path / namespace passed positionally — treat as repo_root.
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

    def _write_records(self, records: dict[str, MemoryRecord]) -> None:
        ordered = sorted(records.values(), key=lambda r: (r.created_at, r.id))
        self._atomic_write_text(
            self.records_path,
            ''.join(json.dumps(r.to_dict(), sort_keys=True) + '\n' for r in ordered),
        )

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

    def get(self, record_id: str) -> MemoryRecord | None:
        return self._read_records().get(record_id)

    def list_records(self, *, include_inactive: bool = False) -> list[MemoryRecord]:
        records = list(self._read_records().values())
        if include_inactive:
            return records
        inactive = {
            MemoryState.EXPIRED,
            MemoryState.ARCHIVED,
            MemoryState.SUPERSEDED,
            MemoryState.QUARANTINED,
        }
        return [r for r in records if r.state not in inactive]

    def intake_pressure(
        self,
        *,
        now=None,
        threshold: int = DEFAULT_OVERLOAD_THRESHOLD,
        window_hours: float = DEFAULT_OVERLOAD_WINDOW_HOURS,
    ) -> dict[str, Any]:
        at = now or utc_now()
        threshold = max(1, int(threshold))
        window_hours = max(0.01, float(window_hours))
        window_seconds = window_hours * 3600.0
        recent_created = [
            event for event in self._recent_events()
            if event.event_type == MemoryEventType.CREATED
            and 0 <= (at - event.created_at).total_seconds() <= window_seconds
        ]
        projected_count = len(recent_created) + 1
        pressure = max(0.0, (projected_count - threshold) / threshold)
        return {
            'overloaded': pressure > 0,
            'pressure': round(min(1.0, pressure), 4),
            'recent_created': len(recent_created),
            'projected_created': projected_count,
            'threshold': threshold,
            'window_hours': window_hours,
        }

    def reinforce_edges(
        self,
        record_ids: list[str],
        *,
        now=None,
        edge_type: MemoryEdgeType = MemoryEdgeType.COACTIVATED,
        weight_delta: float = 1.0,
    ) -> list[MemoryEdge]:
        with self._locked():
            records = self._read_records()
            return self._reinforce_edges_locked(
                records,
                record_ids,
                now=now,
                edge_type=edge_type,
                weight_delta=weight_delta,
            )

    def _reinforce_edges_locked(
        self,
        records: dict[str, MemoryRecord],
        record_ids: list[str],
        *,
        now=None,
        edge_type: MemoryEdgeType = MemoryEdgeType.COACTIVATED,
        weight_delta: float = 1.0,
    ) -> list[MemoryEdge]:
        at = now or utc_now()
        active_ids = sorted({
            record_id for record_id in record_ids
            if (record := records.get(record_id)) is not None
            and record.state in ACTIVATABLE_STATES
        })
        if len(active_ids) < 2:
            return []
        edges = self._read_edges()
        changed: list[MemoryEdge] = []
        for source_id, target_id in combinations(active_ids, 2):
            edge_id = memory_edge_id(source_id, target_id, edge_type)
            edge = edges.get(edge_id)
            if edge is None:
                edge = MemoryEdge(
                    id=edge_id,
                    source_id=source_id,
                    target_id=target_id,
                    edge_type=edge_type,
                    weight=weight_delta,
                    activation_count=1,
                    created_at=at,
                    updated_at=at,
                    last_activated_at=at,
                )
            else:
                edge.weight += weight_delta
                edge.activation_count += 1
                edge.updated_at = at
                edge.last_activated_at = at
            edges[edge.id] = edge
            changed.append(edge)
        self._write_edges(edges)
        return changed

    def save_record(
        self,
        record: MemoryRecord,
        *,
        event_type: MemoryEventType | None = None,
        reason: str | None = None,
    ) -> MemoryRecord:
        with self._locked():
            records = self._read_records()
            records[record.id] = record
            self._write_records(records)
            if event_type:
                self._append_event_unlocked(MemoryEvent(
                    record_id=record.id,
                    event_type=event_type,
                    created_at=record.updated_at,
                    reason=reason,
                ))
        return record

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
    ) -> MemoryRecord:
        # Type-taxonomy resolution. Canonical kwarg is `types=` (list); the
        # single-value `type=` and the legacy `kind=` aliases lift to a
        # one-element list. Multi-input ambiguity is rejected loudly so a
        # caller passing both can't silently drop one. See ADR
        # `2026-05-08-daecore-memory-write-policy.md` Decision 2 amendment +
        # Decision 7 (renamed kind → type, then type → types).
        if kind is not None:
            import warnings as _warnings
            _warnings.warn(
                "Daecore.remember(kind=...) is deprecated; use types= instead.",
                DeprecationWarning, stacklevel=2,
            )
        provided = sum(1 for x in (types, type, kind) if x is not None)
        if provided > 1:
            raise TypeError(
                'Daecore.remember accepts only one of types= / type= / kind=, '
                f'got {provided}.'
            )
        if types is not None:
            resolved_types = list(types) or ['observation']
        elif type is not None:
            resolved_types = [type]
        elif kind is not None:
            resolved_types = [kind]
        else:
            resolved_types = ['observation']
        # Auto-tier from types when caller didn't pin one. Explicit `tier=`
        # always wins. Single source of truth for the mapping is
        # schema.tier_for_types — recall-side composers may need the same
        # rule to surface tier-aware bundles.
        if tier is None:
            tier = tier_for_types(resolved_types)

        # Resolve `source` + `source_origin`. Three branches per ADR Decision 5:
        # `_stamped_source` set → server stamped from MCP clientInfo (trustworthy)
        # caller-overridden `source`  → 'override' (captured but not trusted as
        #                               cross-agent attribution)
        # neither                     → 'unknown' (no attribution available)
        # An explicit `source_origin=` from the caller wins over the inferred
        # value; that is how the MCP-side helper labels stamps unambiguously.
        if _stamped_source is not None:
            source = _stamped_source
            inferred_origin = 'stamped'
        elif source != 'agent':
            inferred_origin = 'override'
        else:
            inferred_origin = 'unknown'
        resolved_origin = source_origin if source_origin is not None else inferred_origin

        tier = MemoryTier(tier)
        created_at = now or utc_now()
        metadata = dict(metadata or {})
        content, content_budget = _constrain_content(
            content,
            content_byte_limit or TIER_CONTENT_BYTE_LIMITS[tier],
        )
        if content_budget:
            metadata['content_budget'] = content_budget
            if state == MemoryState.ACTIVE:
                state = MemoryState.CANDIDATE
            confidence = min(confidence, 0.65)
        record_id = memory_id(content, tier, scope)
        if scanner_flagged:
            # Persist the scanner verdict on the durable record so
            # `install --check-records` and doctor can surface flagged
            # records after the async drainer has run.
            metadata['scanner_flagged'] = True
        if scanner_unavailable:
            # Persist the unavailable marker on the durable record so
            # `install --check-records` and doctor can surface records
            # admitted unscanned (scanner absent at write time).
            metadata['scanner_unavailable'] = True
        with self._locked():
            records = self._read_records()
            existing = records.get(record_id)
            if existing:
                if tags:
                    existing.tags = sorted(set(existing.tags).union(tags))
                if evidence:
                    existing.evidence.update(evidence)
                attempted_confidence = max(0.0, min(1.0, float(confidence)))
                existing.metadata.setdefault('confidence_sources', []).append({
                    'source': source,
                    'source_origin': resolved_origin,
                    'attempted_confidence': attempted_confidence,
                    'accepted_confidence': existing.confidence,
                    'reason': 'duplicate remember cannot raise confidence',
                    'ts': created_at.isoformat(),
                })
                new_types = [t for t in resolved_types if t not in existing.types]
                if new_types:
                    existing.types = list(existing.types) + new_types
                history = list(existing.metadata.get('producer_history', []))
                history.append({
                    'source': source,
                    'source_origin': resolved_origin,
                    'ts': created_at.isoformat(),
                })
                if len(history) > _PRODUCER_HISTORY_CAP:
                    history = history[-_PRODUCER_HISTORY_CAP:]
                existing.metadata['producer_history'] = history
                records[record_id] = existing
                self._write_records(records)
                return self.activate(
                    record_id,
                    MemoryEventType.RECALLED,
                    now=created_at,
                    reason='duplicate remember reinforced existing memory',
                )
            overload = self.intake_pressure(
                now=created_at,
                threshold=overload_threshold,
                window_hours=overload_window_hours,
            )
            strength = None
            half_life = None
            if overload['overloaded']:
                pressure = overload['pressure']
                metadata['overload'] = overload
                if state == MemoryState.ACTIVE:
                    state = MemoryState.CANDIDATE
                strength = TIER_DEFAULT_STRENGTH[tier] * max(0.25, 1.0 - (0.75 * pressure))
                half_life = TIER_DEFAULT_HALF_LIFE_HOURS[tier] * max(0.10, 1.0 - (0.85 * pressure))
            record = MemoryRecord(
                id=record_id,
                content=content,
                tier=tier,
                state=state,
                source=source,
                source_origin=resolved_origin,
                types=list(resolved_types),
                scope=scope,
                confidence=confidence,
                strength=strength,
                base_half_life_hours=half_life,
                tags=list(tags or []),
                evidence=dict(evidence or {}),
                created_at=created_at,
                updated_at=created_at,
                last_activated_at=created_at,
                linked_memory_ids=list(linked_memory_ids or []),
                metadata=metadata,
            )
            records[record.id] = record
            self._write_records(records)
            self._append_event_unlocked(MemoryEvent(
                record_id=record.id,
                event_type=MemoryEventType.CREATED,
                created_at=created_at,
                reason='memory created',
                metadata={
                    'content_bytes': len(record.content.encode('utf-8')),
                    **({'content_budget': content_budget} if content_budget else {}),
                    **({'overload': overload} if overload['overloaded'] else {}),
                },
            ))
            return record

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
        event_type = MemoryEventType(event_type)
        at = now or utc_now()
        with self._locked():
            records = self._read_records()
            record = records[record_id]
            if record.state not in ACTIVATABLE_STATES or record.state in TERMINAL_STATES:
                self._append_event_unlocked(MemoryEvent(
                    record_id=record.id,
                    event_type=MemoryEventType.BLOCKED,
                    created_at=at,
                    reason=reason or f'activation blocked for {record.state.value} memory',
                    metadata={
                        'requested_event_type': event_type.value,
                        'state': record.state.value,
                        **dict(metadata or {}),
                    },
                ))
                return record
            delta, multiplier = ACTIVATION_PROFILES.get(event_type, (0.0, 1.0))
            record.strength = current_strength(record, now=at)
            record.strength = max(0.0, min(1.0, record.strength + delta))
            record.base_half_life_hours = clamp_half_life(
                record.tier,
                record.base_half_life_hours * multiplier,
            )
            record.updated_at = at
            record.last_activated_at = at
            record.activation_count += 1
            if event_type in _QUERY_BEARING_EVENT_TYPES:
                record.recall_count += 1
                if query is not None:
                    normalised = normalize_query(query)
                    if normalised and normalised not in record.distinct_recall_queries:
                        record.distinct_recall_queries.append(normalised)
                        if len(record.distinct_recall_queries) > _DISTINCT_QUERIES_CAP:
                            record.distinct_recall_queries = (
                                record.distinct_recall_queries[-_DISTINCT_QUERIES_CAP:]
                            )
            if event_type in {
                MemoryEventType.USED,
                MemoryEventType.VALIDATED,
                MemoryEventType.SYNTHESIZED,
            }:
                record.successful_use_count += 1
            if event_type == MemoryEventType.VALIDATED:
                record.validated_use_count += 1
                record.confidence = min(1.0, max(record.confidence, record.confidence + 0.05))
            if event_type == MemoryEventType.CONTRADICTED:
                record.conflict_count += 1
            if coactivated_ids:
                record.linked_memory_ids = sorted(set(record.linked_memory_ids).union(coactivated_ids))
            if metadata:
                record.metadata.update(metadata)

            promotion_metadata: dict[str, Any] | None = None
            if (
                event_type in _QUERY_BEARING_EVENT_TYPES
                and record.state == MemoryState.CANDIDATE
                and len(record.distinct_recall_queries) >= _PROMOTION_DISTINCT_QUERIES_THRESHOLD
            ):
                record.state = MemoryState.ACTIVE
                promotion_metadata = {
                    'state_transition': 'candidate->active',
                    'gate': 'distinct_queries',
                    'distinct_query_count': len(record.distinct_recall_queries),
                }
            records[record_id] = record
            self._write_records(records)
            event_metadata = dict(metadata or {})
            if promotion_metadata:
                event_metadata.update(promotion_metadata)
            self._append_event_unlocked(MemoryEvent(
                record_id=record.id,
                event_type=event_type,
                created_at=at,
                reason=reason,
                delta_strength=delta,
                half_life_multiplier=multiplier,
                coactivated_ids=list(coactivated_ids or []),
                metadata=event_metadata,
            ))
            if coactivated_ids and event_type in {
                MemoryEventType.BRIEF,
                MemoryEventType.USED,
                MemoryEventType.VALIDATED,
            }:
                self._reinforce_edges_locked(records, [record.id, *coactivated_ids], now=at)
            return record

    def activate_many(
        self,
        record_ids: list[str],
        event_type: MemoryEventType | str,
        *,
        now=None,
        reason: str | None = None,
        coactivate_all: bool = False,
    ) -> list[MemoryRecord]:
        event_type = MemoryEventType(event_type)
        at = now or utc_now()
        activated: list[MemoryRecord] = []
        unique_ids = list(dict.fromkeys(record_ids))
        with self._locked():
            for record_id in unique_ids:
                if record_id not in self._read_records():
                    continue
                coactivated = [rid for rid in unique_ids if rid != record_id] if coactivate_all else []
                activated.append(
                    self.activate(
                        record_id,
                        event_type,
                        now=at,
                        reason=reason,
                        coactivated_ids=coactivated,
                    )
                )
        return activated

    def merge_from(
        self,
        other: 'MemoryStore',
        *,
        source_scope: str | None = None,
        now=None,
    ) -> dict[str, int]:
        """Merge another MemoryStore's records / events / edges into self.

        Used by the per-repo → user-home migration (ADR Decision 6).
        Records without a `scope` are stamped with `source_scope` so the
        portable store knows where each migrated record originated.
        Records that collide on `record_id` keep the existing record's
        primary scope (first-write-wins) and append the new scope to
        `metadata['migration_alternate_scopes']` so a later
        `recall_memory(scope=...)` filter still surfaces them under any
        of their original scopes.

        Returns a counters dict: `{records_added, records_collided,
        events_appended, edges_added}`.
        """
        counters = {
            'records_added': 0,
            'records_collided': 0,
            'events_appended': 0,
            'edges_added': 0,
        }
        at = now or utc_now()

        with self._locked():
            own_records = self._read_records()
            # ADR Decision 6 spec: migrations merge by **content_hash**, not
            # by exact record_id, so the same content recorded in different
            # scopes (e.g., `git@…:user/repo-a.git` vs `…/repo-b.git`)
            # unions into one home record with alternate scopes rather than
            # fragmenting into two. The content+tier index drives this
            # cross-scope dedup at merge time. Note: agent writes via
            # `Daecore.remember()` after migration preserve the
            # scope-as-identity semantic (full memory_id with scope) — the
            # cross-scope union is a migration-time policy only.
            content_tier_to_id: dict[tuple[str, str], str] = {}
            for rid, rec in own_records.items():
                ct_key = (rec.content, rec.tier.value)
                content_tier_to_id.setdefault(ct_key, rid)

            id_map: dict[str, str] = {}
            for rid, record in other._read_records().items():
                original_id = rid
                if record.scope is None and source_scope is not None:
                    record.scope = source_scope
                    # `record_id = memory_id(content, tier, scope)` — stamp
                    # changes the conceptual id; rekey so a subsequent
                    # home-store write with `(content, tier, scope)` finds
                    # this record on its scope-aware dedup path.
                    rid = memory_id(record.content, record.tier, record.scope)
                    record.id = rid
                ct_key = (record.content, record.tier.value)
                existing_id = content_tier_to_id.get(ct_key)
                if existing_id is None:
                    own_records[rid] = record
                    content_tier_to_id[ct_key] = rid
                    id_map[original_id] = rid
                    id_map[rid] = rid
                    counters['records_added'] += 1
                    continue
                # Cross-scope content collision. Existing record's primary
                # scope wins (first-write-wins); the new scope joins the
                # alternates list (deduped) so scope-filtered recall still
                # surfaces the record under either origin.
                counters['records_collided'] += 1
                id_map[original_id] = existing_id
                id_map[rid] = existing_id
                existing = own_records[existing_id]
                if record.scope and record.scope != existing.scope:
                    existing_meta = existing.metadata or {}
                    alternates = list(existing_meta.get('migration_alternate_scopes') or [])
                    if record.scope not in alternates and record.scope != existing.scope:
                        alternates.append(record.scope)
                    existing_meta['migration_alternate_scopes'] = alternates
                    existing.metadata = existing_meta
                new_types = [t for t in record.types if t not in existing.types]
                if new_types:
                    existing.types = list(existing.types) + new_types
                existing.tags = sorted(set(existing.tags).union(record.tags))
                if record.evidence:
                    existing.evidence.update(record.evidence)
            self._write_records(own_records)

            # Events: append-only across the merge. Tag each event with the
            # source_scope in its metadata so the migration trail is durable.
            for event in other.list_events():
                event.metadata = dict(event.metadata or {})
                if source_scope is not None:
                    event.metadata.setdefault('migrated_from_scope', source_scope)
                event.record_id = id_map.get(event.record_id, event.record_id)
                event.coactivated_ids = [
                    id_map.get(record_id, record_id)
                    for record_id in event.coactivated_ids
                ]
                self._append_event_unlocked(event)
                counters['events_appended'] += 1

            # Edges: dedup by edge_id; reinforce on collision rather than
            # overwrite so coactivation weights aggregate across repos.
            own_edges = self._read_edges()
            for eid, edge in other._read_edges().items():
                edge.source_id = id_map.get(edge.source_id, edge.source_id)
                edge.target_id = id_map.get(edge.target_id, edge.target_id)
                if edge.source_id == edge.target_id:
                    continue
                edge.id = memory_edge_id(edge.source_id, edge.target_id, edge.edge_type)
                eid = edge.id
                existing = own_edges.get(eid)
                if existing is None:
                    own_edges[eid] = edge
                    counters['edges_added'] += 1
                else:
                    existing.weight += edge.weight
                    existing.activation_count += edge.activation_count
                    existing.updated_at = max(existing.updated_at, edge.updated_at)
            self._write_edges(own_edges)

            # Migration provenance event on the destination store, keyed at
            # the store level (not per-record) so a future audit can answer
            # "which migrations have run into this user-home store?".
            self._append_event_unlocked(MemoryEvent(
                record_id='__migration__',
                event_type=MemoryEventType.SYNTHESIZED,
                created_at=at,
                reason=(
                    f"merged {counters['records_added']} records ("
                    f"{counters['records_collided']} collisions) from "
                    f"scope={source_scope!r}"
                ),
                metadata={
                    'migration_source_scope': source_scope,
                    'records_added': counters['records_added'],
                    'records_collided': counters['records_collided'],
                    'events_appended': counters['events_appended'],
                    'edges_added': counters['edges_added'],
                },
            ))
        return counters

    def update_many(
        self,
        records_to_update: list[MemoryRecord],
        *,
        event_type: MemoryEventType | None = None,
        reason: str | None = None,
    ) -> None:
        with self._locked():
            records = self._read_records()
            for record in records_to_update:
                records[record.id] = record
            self._write_records(records)
            if event_type:
                for record in records_to_update:
                    self._append_event_unlocked(MemoryEvent(
                        record_id=record.id,
                        event_type=event_type,
                        created_at=record.updated_at,
                        reason=reason,
                    ))


def migrate_per_repo_memory_if_needed(
    per_repo_root: Path,
    home_memory_dir: Path,
    *,
    source_scope: str | None = None,
    now=None,
) -> dict[str, int] | None:
    """One-shot, idempotent migration of `<repo_root>/.daecore/memory/` → home.

    Detects a per-repo memory directory and, if present and not already
    marked migrated, merges its records/events/edges into the user-home
    store and renames the source directory to `memory.migrated.<date>`.
    Idempotent: re-running on an already-migrated directory is a no-op.
    Returns the merge counters when a migration ran, or None when there
    was nothing to migrate. ADR `2026-05-08-daecore-memory-write-policy.md`
    Decision 6.
    """
    per_repo_root = Path(per_repo_root)
    per_repo_memory = per_repo_root / '.daecore' / 'memory'
    if home_memory_dir.resolve() == per_repo_memory.resolve():
        return None
    if not per_repo_memory.is_dir():
        return None
    if not (per_repo_memory / 'records.jsonl').exists():
        # An empty .daecore/memory dir is a no-op; rename so we don't
        # re-detect on every server start.
        marker_date = (now or utc_now()).strftime('%Y-%m-%d')
        marker_dir = per_repo_root / '.daecore' / f'memory.migrated.{marker_date}'
        if marker_dir.exists():
            return None
        per_repo_memory.rename(marker_dir)
        return {'records_added': 0, 'records_collided': 0,
                'events_appended': 0, 'edges_added': 0}
    home = MemoryStore(types.SimpleNamespace(memory_root=home_memory_dir))
    src = MemoryStore(per_repo_root)
    counters = home.merge_from(src, source_scope=source_scope, now=now)
    marker_date = (now or utc_now()).strftime('%Y-%m-%d')
    marker_dir = per_repo_root / '.daecore' / f'memory.migrated.{marker_date}'
    # If a same-day marker already exists (re-run), append a counter.
    if marker_dir.exists():
        i = 2
        while (per_repo_root / '.daecore' / f'memory.migrated.{marker_date}-{i}').exists():
            i += 1
        marker_dir = per_repo_root / '.daecore' / f'memory.migrated.{marker_date}-{i}'
    per_repo_memory.rename(marker_dir)
    return counters


def _fit_utf8(value: str, max_bytes: int) -> str:
    while len(value.encode('utf-8')) > max_bytes and value:
        value = value[:-1]
    return value


def _constrain_content(content: str, max_bytes: int) -> tuple[str, dict[str, Any] | None]:
    content = str(content)
    original_bytes = len(content.encode('utf-8'))
    if original_bytes <= max_bytes:
        return content, None
    marker = '\n...[truncated by Daecore content budget]...\n'
    marker_bytes = len(marker.encode('utf-8'))
    if max_bytes <= marker_bytes + 8:
        truncated = _fit_utf8(content, max_bytes)
    else:
        allowance = max_bytes - marker_bytes
        encoded = content.encode('utf-8')
        head = encoded[: allowance // 2].decode('utf-8', errors='ignore')
        tail = encoded[-(allowance - (allowance // 2)):].decode('utf-8', errors='ignore')
        truncated = _fit_utf8(head + marker + tail, max_bytes)
    return truncated, {
        'truncated': True,
        'original_bytes': original_bytes,
        'stored_bytes': len(truncated.encode('utf-8')),
        'max_bytes': max_bytes,
    }
