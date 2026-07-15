"""One-time, backend-mediated content-rekey migration.

Re-keys an existing store onto the content-ONLY `memory_id`: the same insight
written under different scopes/workspaces no longer fragments into N records but
collapses onto ONE record that the distinct origins corroborate.

This is the data-migration half of the content-only identity change. The id
algorithm in `schema.memory_id` already dropped scope; this migration folds any
records that PREDATE that change and now share a content-only id into a single
surviving record, summing reinforce counters, taking the highest-trust pedigree,
and remapping every foreign-key id (events, edges, links, supersession) onto the
survivor.

Built + unit-tested against fixture stores ONLY. The operator runs it once
against the live store, downstream of the deploy, then reprojects the corpus
index (record ids feed corpus chunk ids at index_projection.py:75).

Modeled on `migration.merge_from`'s id_map / counter-fold / edge-reinforce shape.
Backend-mediated under `store._locked` so it works on BOTH the plaintext
JsonlBackend and the encrypted SqlcipherBackend — a raw records.jsonl rewrite
(migration_v2.py) would silently corrupt the encrypted store.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from daecore.memory.policy import TERMINAL_STATES
from daecore.memory.schema import (
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    MemoryState,
    memory_edge_id,
    memory_id,
    utc_now,
)

if TYPE_CHECKING:
    from daecore.memory.store import MemoryStore


# Distinct corroboration origins recorded on a survivor. Mirrors the live
# reinforce cap in engine.py (`_CORROBORATION_ORIGINS_CAP`): the count is the
# durable signal, the origin list a bounded sample.
_CORROBORATION_ORIGINS_CAP = 64

# Distinct recall queries cap on a survivor — mirrors engine._DISTINCT_QUERIES_CAP
# so a merge can't bloat a record past what the live path would allow.
_DISTINCT_QUERIES_CAP = 32

# Trust precedence for the epistemic_class merge: lowest index == highest trust.
# Grounded in the codebase's trust semantics, NOT enum declaration order:
#   - the Salience pedigree floor is {canonical, confirmed} (salience/gate.py:44)
#   - `epistemic_class_for_authority` puts `imported` OUTSIDE the floor
#     (fail-closed, low trust) even though the enum lists it 2nd
#   - `expertise_canonical` is canonical-grade though the enum lists it LAST
# A content-collapsed survivor must keep the HIGHEST-trust class across the
# group so a confirmed dup is never downgraded to a synthesis fallback.
_EPISTEMIC_TRUST_ORDER = (
    'canonical',
    'expertise_canonical',
    'confirmed',
    'observed_runtime',
    'imported',
    'agent_authored',
    'advisory_synth',
    'generated_synth',
    'derived_synthesis',
)

# Validation status: ascending trust IS the enum order here (coordinates.py:99),
# so a simple precedence list (highest first) is the inverse of that order.
_VALIDATION_TRUST_ORDER = (
    'canonical',
    'empirically_validated',
    'hypothesis',
    'unverified',
)

# lifecycle_state values the recall path suppresses (searcher.py:96
# `_TERMINAL_LIFECYCLE_STATES`): a record stuck in one of these is hidden from
# agent context. Treated as "dead" for the merge's most-restrictive rule.
_SUPPRESSED_LIFECYCLE_STATES = frozenset(
    {'superseded', 'refuted', 'deprecated', 'archived'}
)


def _is_dead(record: MemoryRecord) -> bool:
    """A record is 'dead' (unrecallable / unprojected) if its runtime ``state``
    is terminal (skipped at projection, index_projection.py:151) OR its
    ontological ``lifecycle_state`` is suppressed at recall (searcher.py:96).
    Pre content-only-id, same-content records under different scopes could
    independently reach different states, so a merge group can mix a live and a
    dead member."""
    return (
        record.state in TERMINAL_STATES
        or record.lifecycle_state in _SUPPRESSED_LIFECYCLE_STATES
    )


def _origin_of(record: MemoryRecord) -> str | None:
    """The single corroboration origin of a record: its active-workspace tag,
    or its scope when no workspace was active. IDENTICAL to the definition the
    live reinforce path uses (engine.py), so migrated counts and post-migration
    increments agree."""
    return record.workspace_id or record.scope


def _highest_trust(values: list[str | None], order: tuple[str, ...]) -> str | None:
    """Pick the highest-trust value present in *values* per *order*
    (lowest index wins). Unknown / None values rank below every known one so
    a confirmed dup is never downgraded to an unrecognized fallback."""
    best: str | None = None
    best_rank = len(order) + 1
    for v in values:
        if v is None:
            continue
        try:
            rank = order.index(v)
        except ValueError:
            rank = len(order)  # unknown: below every known class, above None
        if rank < best_rank:
            best_rank = rank
            best = v
    return best


def _census(records: dict[str, MemoryRecord]) -> dict[str, list[str]]:
    """Group existing record ids by their content-only id. A group with >1
    member is a merge group (records that predate the content-only id and now
    collide)."""
    groups: dict[str, list[str]] = {}
    for rid, rec in records.items():
        cid = memory_id(rec.content)
        groups.setdefault(cid, []).append(rid)
    return groups


def _resolve_liveness(
    group: list[MemoryRecord], survivor: MemoryRecord
) -> dict[str, Any]:
    """Pure (no-mutation) resolution of a merge group's terminal/suppressed
    outcome under the most-restrictive rule, with mixed-liveness detection.

    Returns the would-be final ``state``/``lifecycle_state`` and the member
    snapshot so the dry-run census can surface EXACTLY what apply will do -- a
    clean dry-run must never hide a live memory the apply would bury. ``survivor``
    supplies only the fallback state/lifecycle when the group has no terminal /
    suppressed member; no field on any record is mutated here. The apply path
    calls this same helper so preview and outcome cannot drift."""
    members = [
        {
            'id': r.id,
            'state': r.state.value,
            'lifecycle_state': r.lifecycle_state,
            'dead': _is_dead(r),
        }
        for r in group
    ]
    terminal_members = [r for r in group if r.state in TERMINAL_STATES]
    if terminal_members:
        final_state = sorted(terminal_members, key=lambda r: (r.created_at, r.id))[0].state
    elif any(r.state == MemoryState.ACTIVE for r in group):
        final_state = MemoryState.ACTIVE
    else:
        final_state = survivor.state
    suppressed_members = [
        r for r in group if r.lifecycle_state in _SUPPRESSED_LIFECYCLE_STATES
    ]
    if suppressed_members:
        final_lifecycle = sorted(
            suppressed_members, key=lambda r: (r.created_at, r.id)
        )[0].lifecycle_state
    else:
        final_lifecycle = survivor.lifecycle_state
    return {
        'mixed': len({_is_dead(r) for r in group}) > 1,
        'members': members,
        'final_state': final_state,
        'final_lifecycle_state': final_lifecycle,
    }


def content_rekey(
    store: MemoryStore,
    *,
    apply: bool = False,
    merge_collisions: bool = True,
    now=None,
) -> dict[str, Any]:
    """Census (default) or apply the content-rekey.

    Dry-run (``apply=False``) groups records by content-only id and reports how
    many groups would merge and how many records would be removed, WITHOUT
    touching the store. ``apply=True`` folds each multi-record group onto a
    deterministic survivor under the store lock and remaps all foreign-key ids.

    Singletons that merely predate the id change (a stale legacy id, no
    content-colliding sibling) are ALSO re-keyed to their content-only id so the
    whole store is uniform afterward -- otherwise a later ``remember`` of the
    same content cannot find the stranded record and creates a duplicate.

    ``merge_collisions=False`` restricts an apply to the SAFE subset: stranded
    singletons are re-keyed, but every multi-record collision group is left
    untouched (old ids, states, counters all preserved) and reported as
    deferred. This is the automated-drain mode (``daecore refresh``): a merge
    can bury a live record under a dead sibling's state or expose one scope's
    metadata through another, so the automated path never merges — collisions
    wait for the operator's explicit preview + ``daecore store rekey --apply``.

    Idempotent: a second ``apply`` run finds 0 merge groups AND 0 records needing
    re-key (every record is already at its content-only id) and returns cleanly.
    (With ``merge_collisions=False`` the deferred groups keep reappearing in the
    census until the operator merges them — visible debt, never silent.)

    Returns ``{merge_groups, records_removed, records_rekeyed, singleton_rekeys,
    manual_review, merge_groups_deferred, applied}``. ``records_rekeyed`` counts
    every record whose on-disk id differed from its content-only id (in a
    deferred-mode apply it counts only the singleton re-keys actually performed).
    ``singleton_rekeys`` counts stranded records with no content-colliding
    sibling — the subset a deferred-mode apply will touch. ``manual_review``
    lists merge groups that mixed live and dead members.
    """
    at = now or utc_now()
    b = store._backend

    with store._locked():
        # Crash recovery FIRST, before the census. A store crashed mid-migration
        # (JSONL: between the multi-file replaces) left a durable journal of the
        # full target state; replay it so the census sees a fully-migrated store,
        # not a half-written one. Without this, the census below would read the
        # already-content-keyed records, report zero work, and hit the early
        # no-op -- masking the orphaned events/edges permanently. The encrypted
        # backend's commit is atomic, so its recover is a no-op (nothing to do).
        recover = getattr(b, 'recover_pending_rekey', None)
        if callable(recover) and apply:
            recover()

        records = b._read_records()
        groups = _census(records)
        merge_groups = {cid: ids for cid, ids in groups.items() if len(ids) > 1}
        records_removed = sum(len(ids) - 1 for ids in merge_groups.values())
        # A singleton written before the id change still carries its stale
        # legacy id on disk (the legacy key was `f'{scope or ""}\n{content}'`, so
        # EVERY legacy id -- even scope=None -- differs from the content-only id).
        # Such a record must be re-keyed too, else a later `remember` of the same
        # content cannot find it (engine.py:435 is an exact content-only-id get,
        # no fallback) and CREATES A DUPLICATE -- exactly the fragmentation this
        # rekey exists to prevent.
        records_rekeyed = sum(
            1 for rid, rec in records.items() if rid != memory_id(rec.content)
        )
        # The safe subset a merge-deferring apply may touch: stranded records
        # with no content-colliding sibling. Reported on every census so the
        # refresh drain can decide whether an apply has any safe work at all.
        singleton_rekeys = sum(
            1 for cid, ids in groups.items() if len(ids) == 1 and ids[0] != cid
        )

        if not apply:
            # Preflight the mixed-liveness merges so a clean dry-run cannot hide
            # a bury the apply would perform -- the operator sees the SAME
            # manual_review BEFORE mutating, not as a post-facto warning. Sort
            # each group exactly as apply will (live-first, then created_at, id)
            # so the previewed survivor and resolved state match the apply
            # outcome. No record is mutated (`_resolve_liveness` is pure).
            preflight_review: list[dict[str, Any]] = []
            for cid, ids in merge_groups.items():
                group = sorted(
                    (records[i] for i in ids),
                    key=lambda r: (_is_dead(r), r.created_at, r.id),
                )
                liveness = _resolve_liveness(group, group[0])
                if liveness['mixed']:
                    preflight_review.append({
                        'survivor_id': cid,
                        'final_state': liveness['final_state'].value,
                        'final_lifecycle_state': liveness['final_lifecycle_state'],
                        'members': liveness['members'],
                    })
            return {
                'merge_groups': len(merge_groups),
                'records_removed': records_removed,
                'records_rekeyed': records_rekeyed,
                'singleton_rekeys': singleton_rekeys,
                'manual_review': preflight_review,
                'merge_groups_deferred': 0,
                'applied': False,
            }

        # Proceed whenever ANY record needs re-keying, not only when there are
        # multi-record collisions. On a normal single-repo store (legacy records,
        # no two-scope dups) merge_groups is empty but every record is stranded;
        # the singleton pass-through loop below re-keys them.
        if not merge_groups and not records_rekeyed:
            return {
                'merge_groups': 0,
                'records_removed': 0,
                'records_rekeyed': 0,
                'singleton_rekeys': 0,
                'manual_review': [],
                'merge_groups_deferred': 0,
                'applied': True,
            }

        manual_review: list[dict[str, Any]] = []
        merge_groups_deferred = 0
        id_map: dict[str, str] = {rid: rid for rid in records}
        new_records: dict[str, MemoryRecord] = {}
        merge_events: list[MemoryEvent] = []

        # Records NOT in any merge group pass through, re-keyed to their
        # content-only id (a singleton record written before the id change keeps
        # its old id on disk; re-key it so the store is uniform afterward).
        for cid, ids in groups.items():
            if len(ids) == 1:
                rec = records[ids[0]]
                old_id = rec.id
                rec.id = cid
                new_records[cid] = rec
                id_map[old_id] = cid
                continue

            if not merge_collisions:
                # Deferred collision: every member passes through UNCHANGED
                # (old id, state, counters, metadata) — the automated drain
                # must never bury a live record or fold cross-scope metadata
                # without an operator's explicit apply. The group's mixed-
                # liveness preview is still computed (pure, no mutation) so
                # the caller can message exactly what the operator will face.
                for rid in ids:
                    new_records[rid] = records[rid]
                merge_groups_deferred += 1
                group = sorted(
                    (records[i] for i in ids),
                    key=lambda r: (_is_dead(r), r.created_at, r.id),
                )
                liveness = _resolve_liveness(group, group[0])
                if liveness['mixed']:
                    manual_review.append({
                        'survivor_id': cid,
                        'final_state': liveness['final_state'].value,
                        'final_lifecycle_state': liveness['final_lifecycle_state'],
                        'members': liveness['members'],
                    })
                continue

            # Multi-record content collision: fold onto a deterministic survivor.
            # Prefer a LIVE member (non-terminal state, non-suppressed lifecycle)
            # so a corroborated insight is not buried under a dead member's
            # status, then lowest created_at, then id for determinism. The state
            # and lifecycle_state themselves are merged most-restrictively below
            # (a deliberately killed/quarantined member is sticky), so this only
            # governs which workspace_id is "primary" -- the rest of the locked
            # merge policy (min created_at, summed counters) is selection-blind.
            group = sorted(
                (records[i] for i in ids),
                key=lambda r: (_is_dead(r), r.created_at, r.id),
            )
            survivor = group[0]
            losers = group[1:]
            merged_from = [r.id for r in losers]

            for loser in group:
                id_map[loser.id] = cid

            # Counters: sum the reinforce-bearing counts; max the durability
            # signals; union the bounded collections.
            survivor.recall_count = sum(int(r.recall_count) for r in group)
            survivor.successful_use_count = sum(int(r.successful_use_count) for r in group)
            survivor.validated_use_count = sum(int(r.validated_use_count) for r in group)
            survivor.activation_count = sum(int(r.activation_count) for r in group)
            survivor.conflict_count = sum(int(r.conflict_count) for r in group)
            survivor.confidence = max(float(r.confidence) for r in group)
            survivor.strength = max(float(r.strength or 0.0) for r in group)
            survivor.created_at = min(r.created_at for r in group)
            survivor.last_activated_at = max(
                (r.last_activated_at for r in group if r.last_activated_at is not None),
                default=survivor.last_activated_at,
            )

            # Union types / tags / evidence (order-preserving for types).
            union_types = list(survivor.types)
            for r in losers:
                for t in r.types:
                    if t not in union_types:
                        union_types.append(t)
            survivor.types = union_types
            survivor.tags = sorted({t for r in group for t in r.tags})
            for r in losers:
                if r.evidence:
                    survivor.evidence.update(r.evidence)

            # distinct_recall_queries: union, capped FIFO like the live path.
            union_queries: list[str] = list(survivor.distinct_recall_queries)
            for r in losers:
                for q in r.distinct_recall_queries:
                    if q not in union_queries:
                        union_queries.append(q)
            if len(union_queries) > _DISTINCT_QUERIES_CAP:
                union_queries = union_queries[-_DISTINCT_QUERIES_CAP:]
            survivor.distinct_recall_queries = union_queries

            # linked_memory_ids: union (remapped to survivor ids after the loop).
            union_links: list[str] = list(survivor.linked_memory_ids)
            for r in losers:
                for lid in r.linked_memory_ids:
                    if lid not in union_links:
                        union_links.append(lid)
            survivor.linked_memory_ids = union_links

            # Highest-trust pedigree across the group — never downgrade a
            # confirmed dup to a synthesis fallback. memory_class is derived from
            # epistemic_class (index_projection.memory_class_for_record), so
            # taking the highest-trust epistemic_class also covers it.
            survivor.epistemic_class = _highest_trust(
                [r.epistemic_class for r in group], _EPISTEMIC_TRUST_ORDER,
            ) or survivor.epistemic_class
            survivor.validation_status = _highest_trust(
                [r.validation_status for r in group], _VALIDATION_TRUST_ORDER,
            ) or survivor.validation_status

            # Corroboration: distinct origins across the group (min 1). The
            # survivor keeps its own workspace_id; collided origins move to
            # provenance metadata.
            distinct_origins: list[str] = []
            for r in group:
                o = _origin_of(r)
                if o is not None and o not in distinct_origins:
                    distinct_origins.append(o)
            survivor.corroboration_count = max(1, len(distinct_origins))
            sample_origins = distinct_origins[:_CORROBORATION_ORIGINS_CAP]
            if sample_origins:
                survivor.metadata['corroboration_origins'] = sample_origins

            # Collided loser scopes go onto the SAME key both scope readers
            # consult -- search._scope_matches and forget._scope_matches read
            # ONLY metadata['migration_alternate_scopes'] (migration.py:96-99
            # is the canonical writer precedent). Merge with any existing list,
            # dedupe, sort -- so a record folded across repo-a/repo-b still
            # surfaces under either scope on scoped recall AND scoped forget. The
            # prior 'rekey_alternate_scopes' key was dead (no reader). The
            # workspace axis has NO reader anywhere; corroboration_origins
            # already captures workspace origins, so a separate workspace
            # alternates key is dropped rather than left dead.
            alt_scopes = [
                r.scope for r in losers
                if r.scope and r.scope != survivor.scope
            ]
            if alt_scopes:
                existing_alts = list(
                    survivor.metadata.get('migration_alternate_scopes') or []
                )
                for s in alt_scopes:
                    if s not in existing_alts:
                        existing_alts.append(s)
                survivor.metadata['migration_alternate_scopes'] = sorted(set(existing_alts))
            survivor.metadata['rekey_merged_from'] = merged_from

            # State / lifecycle: MOST-RESTRICTIVE wins, never inherit-from-group[0].
            # Resurrection (a deliberately killed -- quarantined/refuted/superseded
            # -- member silently revived as ACTIVE) is strictly worse than burial
            # (a live member's folded counters preserved on a survivor the operator
            # can reactivate). So if ANY member is dead, the survivor is dead, and
            # the specific terminal/suppressed status is carried forward. A
            # group mixing live and dead members is surfaced for manual review --
            # the buried-live case (corroborated counters now on an unprojected
            # record) must be visible, not silent.
            # Resolve the group's terminal/suppressed outcome and mixed-liveness
            # via the SAME pure helper the dry-run uses, then assign the resolved
            # values onto the survivor -- preview and apply cannot drift. The
            # helper reads liveness off the group members (the survivor is one of
            # them) BEFORE this assignment, so it is not self-poisoned.
            liveness = _resolve_liveness(group, survivor)
            survivor.state = liveness['final_state']
            survivor.lifecycle_state = liveness['final_lifecycle_state']
            mixed_liveness = liveness['mixed']
            if mixed_liveness:
                review = {
                    'survivor_id': cid,
                    'final_state': survivor.state.value,
                    'final_lifecycle_state': survivor.lifecycle_state,
                    'members': liveness['members'],
                }
                manual_review.append(review)
                survivor.metadata['rekey_mixed_liveness'] = review['members']

            survivor.id = cid
            survivor.updated_at = at
            new_records[cid] = survivor

            reason = (
                f'content-rekey merged {len(losers)} duplicate record(s) '
                f'across {len(distinct_origins)} origin(s)'
            )
            if mixed_liveness:
                reason += (
                    f' -- MIXED LIVENESS: survivor resolved to '
                    f'state={survivor.state.value}/'
                    f'lifecycle={survivor.lifecycle_state} (manual review)'
                )
            merge_events.append(MemoryEvent(
                record_id=cid,
                event_type=MemoryEventType.SYNTHESIZED,
                created_at=at,
                reason=reason,
                metadata={
                    'content_rekey_merged_from': merged_from,
                    'corroboration_count': survivor.corroboration_count,
                    'mixed_liveness': mixed_liveness,
                    'final_state': survivor.state.value,
                    'final_lifecycle_state': survivor.lifecycle_state,
                },
            ))

        # Merge-deferring apply with zero singleton work: every stranded record
        # is a member of a deferred collision group, so there is nothing safe
        # to change. Return the deferral report WITHOUT rewriting the store —
        # a byte-identical commit_rekey on every refresh would be a pointless
        # full-store rewrite while the collision debt awaits the operator.
        if not merge_collisions and singleton_rekeys == 0:
            return {
                'merge_groups': len(merge_groups),
                'records_removed': 0,
                'records_rekeyed': 0,
                'singleton_rekeys': 0,
                'manual_review': manual_review,
                'merge_groups_deferred': merge_groups_deferred,
                'applied': True,
            }

        # Remap survivor link ids onto the surviving id space (drop danglers).
        for rec in new_records.values():
            remapped: list[str] = []
            for lid in rec.linked_memory_ids:
                mapped = id_map.get(lid, lid)
                if mapped != rec.id and mapped not in remapped:
                    remapped.append(mapped)
            rec.linked_memory_ids = remapped
            if rec.superseded_by is not None:
                rec.superseded_by = id_map.get(rec.superseded_by, rec.superseded_by)

        # Compute the FULL target state of every reference table BEFORE any
        # write, then persist all of them ATOMICALLY via the backend's
        # commit_rekey. The four tables (records, events, edges, bindings) were
        # previously four independently-committed writes: a crash after the
        # records write but before the events/edges/bindings remaps left orphaned
        # foreign-key references at vanished old ids, and a rerun could not repair
        # them (records already content-keyed -> census reads zero work -> early
        # no-op). commit_rekey closes that window: the encrypted backend spans all
        # four in one DB transaction (crash rolls back to old ids); the JSONL
        # backend journals the full target then replaces (crash replays on rerun).

        # Events: repoint record_id + coactivated_ids onto survivors, then
        # concatenate the per-merge audit events (one SYNTHESIZED per merged
        # group). The whole log is bulk-replaced, so merge events are appended to
        # the remapped list rather than written separately.
        target_events = b.list_events()
        for event in target_events:
            event.record_id = id_map.get(event.record_id, event.record_id)
            event.coactivated_ids = [
                id_map.get(c, c) for c in event.coactivated_ids
            ]
        target_events = target_events + merge_events

        # Edges: remap endpoints, drop self-edges, reinforce on collision.
        edges = b._read_edges()
        target_edges: dict[str, Any] = {}
        for edge in edges.values():
            edge.source_id = id_map.get(edge.source_id, edge.source_id)
            edge.target_id = id_map.get(edge.target_id, edge.target_id)
            if edge.source_id == edge.target_id:
                continue
            edge.id = memory_edge_id(edge.source_id, edge.target_id, edge.edge_type)
            existing = target_edges.get(edge.id)
            if existing is None:
                target_edges[edge.id] = edge
            else:
                existing.weight += edge.weight
                existing.activation_count += edge.activation_count
                existing.updated_at = max(existing.updated_at, edge.updated_at)

        # Bindings (Memory Anchors): the encrypted backend persists
        # memory_source_bindings rows carrying a record_id FK onto record ids.
        # content_rekey changes EVERY record id, so a binding written pre-rekey
        # points at an old, now-deleted id -- an orphaned anchor that no
        # `daecore refresh` (it only rebuilds the corpus/retrieval index, never
        # bindings) would heal. Remap binding.record_id through id_map so the
        # anchor survives. A binding whose old record_id is absent from id_map (no
        # record at that id) is a pre-existing dangler -- left unchanged, out of
        # scope here. JsonlBackend has no bindings table, so target_bindings stays
        # None and commit_rekey skips the binding write.
        target_bindings: list[dict[str, Any]] | None = None
        read_bindings = getattr(b, 'read_bindings', None)
        if callable(read_bindings):
            target_bindings = read_bindings()
            for binding in target_bindings:
                old = binding.get('record_id')
                new = id_map.get(old, old)
                if new != old:
                    binding['record_id'] = new

        b.commit_rekey(
            records=new_records,
            events=target_events,
            edges=target_edges,
            bindings=target_bindings,
        )

        return {
            'merge_groups': len(merge_groups),
            # A deferred-mode apply merged nothing and re-keyed only the
            # stranded singletons; the census-wide numbers would overstate
            # what this run actually changed.
            'records_removed': records_removed if merge_collisions else 0,
            'records_rekeyed': (
                records_rekeyed if merge_collisions else singleton_rekeys
            ),
            'singleton_rekeys': singleton_rekeys,
            'manual_review': manual_review,
            'merge_groups_deferred': merge_groups_deferred,
            'applied': True,
        }


__all__ = ['content_rekey']
