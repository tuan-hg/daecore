"""Cross-store merge and per-repo → canonical migration helpers."""
from __future__ import annotations

import types
from pathlib import Path
from typing import TYPE_CHECKING

from daecore.memory.schema import (
    MemoryEvent,
    MemoryEventType,
    memory_edge_id,
    memory_id,
    utc_now,
)

if TYPE_CHECKING:
    from daecore.memory.store import MemoryStore


def merge_from(
    home: MemoryStore,
    other: MemoryStore,
    *,
    source_scope: str | None = None,
    now=None,
) -> dict[str, int]:
    """Merge another store's records / events / edges into *home*.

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
    b = home._backend

    with home._locked():
        own_records = b._read_records()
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
        for rid, record in other._backend._read_records().items():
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
        b._write_records(own_records)

        # Events: append-only across the merge. Tag each event with the
        # source_scope in its metadata so the migration trail is durable.
        for event in other._backend.list_events():
            event.metadata = dict(event.metadata or {})
            if source_scope is not None:
                event.metadata.setdefault('migrated_from_scope', source_scope)
            event.record_id = id_map.get(event.record_id, event.record_id)
            event.coactivated_ids = [
                id_map.get(record_id, record_id)
                for record_id in event.coactivated_ids
            ]
            b._append_event_unlocked(event)
            counters['events_appended'] += 1

        # Edges: dedup by edge_id; reinforce on collision rather than
        # overwrite so coactivation weights aggregate across repos.
        own_edges = b._read_edges()
        for eid, edge in other._backend._read_edges().items():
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
        b._write_edges(own_edges)

        # Migration provenance event on the destination store, keyed at
        # the store level (not per-record) so a future audit can answer
        # "which migrations have run into this user-home store?".
        b._append_event_unlocked(MemoryEvent(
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
    from daecore.memory.store import MemoryStore

    per_repo_root = Path(per_repo_root)
    per_repo_memory = per_repo_root / '.daecore' / 'memory'
    if home_memory_dir.resolve() == per_repo_memory.resolve():
        return None
    if not per_repo_memory.is_dir():
        return None
    if not (per_repo_memory / 'records.jsonl').exists():
        # An empty .daecore/memory dir is a no-op; rename so it does not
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
