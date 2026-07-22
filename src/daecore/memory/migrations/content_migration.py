"""Legacy memory content migration: rewrite → re-stamp → recompute.

Records written before free-form classification carry bracket-structured
bodies (`[TRAP] …`, `[trap-1:] … [fix] …`) with caller-declared type tags.
The migration rewrites them into coherent prose (one distinct insight per
record — splitting multi-insight bodies, merging facet-sections of one
insight), re-stamps the rewritten text with the comprehension classifier,
and recomputes tier/decay from the new stamps. Originals are preserved:
a full store backup is taken before any apply, and each migrated original
is superseded (never deleted), parent-linked from its replacements.

The rewrite itself is judgment work performed OUTSIDE this module (an
operator-driven editorial pass produces a rewrite plan); this module owns
the deterministic halves — export, apply, verification — so the pipeline
is idempotent and auditable:

  export_rewrite_batches(store, out_dir)   → batches of records to rewrite
  apply_rewrite_plan(store, plan_path)     → idempotent apply of one plan
  migration_report(store, out_dir)         → counts + manifest

Plan format (JSONL, one decision per original record):
  {"record_id": "...", "action": "rewrite",
   "rewrites": [{"content": "<coherent prose>"}, ...]}   # 1 = merge/clean, >1 = split
  {"record_id": "...", "action": "keep"}                 # already coherent → re-stamp only
  {"record_id": "...", "action": "skip", "reason": "…"}  # leave untouched
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from daecore.memory.schema import MemoryEventType, has_complete_facet_stamp
from daecore.time_utils import utc_now

# Bracket-structure tells: a leading [TAG] marker or section markers like
# [trap-1:] / [signal] / [fix] anywhere in the body. Records matching none
# of these are already prose and only need a re-stamp.
_LEAD_TAG_RE = re.compile(r'^\s*\[(?:TRAP|PATTERN|REVIEW_PATTERN|DECISION|OBS|STATE)\b', re.IGNORECASE)
_SECTION_RE = re.compile(r'\[(?:signal|cause|fix|ref|trap-\d+|pattern-\d+|impact|scope)[:\]]', re.IGNORECASE)

BATCH_SIZE = 25


def is_structured(content: str) -> bool:
    """True when the body carries the legacy bracket structure."""
    head = (content or '').lstrip()[:64]
    return bool(_LEAD_TAG_RE.match(head)) or bool(_SECTION_RE.search(content or ''))


def needs_migration(record) -> bool:
    """Return whether a record lacks a complete attributable classifier stamp."""
    return not has_complete_facet_stamp(
        record.types,
        record.facet_posteriors,
        record.classifier_version,
        record.tau_version,
    )


_STORE_META_FILENAME = 'meta.json'
"""Store-wide key/value sidecar for the JSONL backend, sibling to
records.jsonl/events.jsonl.

Currently carries exactly one key (`classifier_version`) — the reconcile
registry's anchor for `daecore update`'s fingerprint diff (the
self-reconciling reconcile registry). Values are release fingerprints (a
classifier bundle tag), never record content or PII, so plaintext-on-disk is
acceptable for the JSONL backend.

The SqlcipherBackend keeps the SAME anchor INSIDE `store.enc` rather than a
plaintext sidecar: `read_store_meta`/`write_store_meta` route through
`store.backend.get_meta`/`.set_meta` (the encrypted `daecore_meta` k/v table
`init_encrypted_schema` creates on every open). So the reconcile registry's
idempotency holds on the encrypted backend too — which, since
`load_config()` defaults `[security].encrypt_at_rest` to True, is the DEFAULT
install — with no plaintext residue, honoring the no-plaintext-canonical
invariant `EcsRequiredButUnavailableError` (memory/store.py) enforces.
"""


def read_store_meta(store) -> dict[str, Any]:
    """Store-wide meta k/v: the encrypted `daecore_meta` anchor for a
    sqlcipher store, the plaintext `meta.json` sidecar for a JSONL store, or
    ``{}`` when absent/unreadable (see the `_STORE_META_FILENAME` docstring)."""
    kind = getattr(store, 'backend_kind', 'jsonl')
    if kind == 'sqlcipher':
        get_meta = getattr(getattr(store, 'backend', None), 'get_meta', None)
        if get_meta is None:  # pragma: no cover - backend always exposes it
            return {}
        value = get_meta('classifier_version')
        return {'classifier_version': value} if value is not None else {}
    if kind != 'jsonl':
        return {}
    path = Path(store.memory_dir) / _STORE_META_FILENAME
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def write_store_meta(store, key: str, value: str) -> None:
    """Persist one store-wide meta key. Best-effort: a write failure must
    never fail an otherwise-successful reclassify -- it only forfeits the
    next run's idempotent skip. Encrypted `daecore_meta` for a sqlcipher
    store, plaintext `meta.json` for a JSONL store."""
    kind = getattr(store, 'backend_kind', 'jsonl')
    if kind == 'sqlcipher':
        set_meta = getattr(getattr(store, 'backend', None), 'set_meta', None)
        if set_meta is None:  # pragma: no cover - backend always exposes it
            return
        try:
            set_meta(key, value)
        except Exception:
            # Fail-safe: a forfeited anchor costs only an extra
            # reclassify on the next update, never correctness — mirrors the
            # JSONL path's OSError swallow below.
            pass
        return
    if kind != 'jsonl':
        return
    path = Path(store.memory_dir) / _STORE_META_FILENAME
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = read_store_meta(store)
        data[key] = value
        path.write_text(json.dumps(data, sort_keys=True), encoding='utf-8')
    except OSError:
        pass


def export_rewrite_batches(store, out_dir: str | Path) -> dict[str, Any]:
    """Write the rewrite work-list as JSONL batches. Read-only on the store.

    Each line carries everything an editor needs: id, content, declared
    types, workspace attribution, tags, structure flag. Returns the census
    used by the dry-run report.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = [r for r in store.list_records() if needs_migration(r)]
    structured = [r for r in records if is_structured(r.content)]
    prose = [r for r in records if not is_structured(r.content)]
    rows = [
        {
            'record_id': r.id,
            'content': r.content,
            'types': list(r.types),
            'workspace_id': r.workspace_id,
            'tags': list(r.tags or []),
            'tier': r.tier.value,
            'state': r.state.value,
            'epistemic_class': r.epistemic_class,
            'structured': is_structured(r.content),
        }
        for r in records
    ]
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i:i + BATCH_SIZE]
        path = out / f'rewrite_batch_{i // BATCH_SIZE:03d}.jsonl'
        with open(path, 'w', encoding='utf-8') as f:
            for row in batch:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    census = {
        'total_records': len(store.list_records()),
        'needing_migration': len(records),
        'structured': len(structured),
        'prose_restamp_only': len(prose),
        'batches': (len(rows) + BATCH_SIZE - 1) // BATCH_SIZE,
        'batch_size': BATCH_SIZE,
    }
    (out / 'census.json').write_text(
        json.dumps(census, indent=2), encoding='utf-8',
    )
    return census


def backup_store(store, out_dir: str | Path) -> list[Path]:
    """Copy the store's data files aside before any mutation.

    Backend-aware: the plaintext backend keeps one records.jsonl; the
    encrypted backend keeps store.enc plus its SQLite WAL sidecars — all of
    them must be captured or the backup is silently empty. Raises when
    nothing was copied: a migration must never proceed believing it has a
    backup it does not have.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time())
    copied: list[Path] = []
    mem_dir = Path(store.memory_dir)
    # Plaintext backend: records / events / edges are three separate JSONL files
    # and content_rekey rewrites ALL THREE -- capture every one or a rollback
    # cannot restore the append-only event log or the edge graph. (The encrypted
    # backend holds all three inside store.enc, captured below; its plaintext
    # sidecars do not exist on disk and are skipped by the exists() guard.)
    candidates = [
        Path(store.records_path),
        mem_dir / 'events.jsonl',
        mem_dir / 'edges.jsonl',
    ]
    enc = mem_dir / 'store.enc'
    candidates += [enc, enc.with_name(enc.name + '-wal'), enc.with_name(enc.name + '-shm')]
    for src in candidates:
        if src.exists():
            dst = out / f'pre-migration.{stamp}.{src.name}'
            shutil.copy2(src, dst)
            copied.append(dst)
    if not copied:
        raise RuntimeError(
            f'backup found no store data files under {store.memory_dir} — refusing to proceed'
        )
    return copied


def apply_rewrite_plan(
    store,
    plan_path: str | Path,
    *,
    classifier=None,
) -> dict[str, Any]:
    """Apply one rewrite plan. Idempotent: an original already superseded by
    this migration is skipped on re-run.

    Per 'rewrite' decision: each rewrite body is written as a NEW record
    through the standard write path — the classifier stamps it (stage 2)
    and tier/half-life derive from the stamps (stage 3) — with the
    original's declared types preserved as provenance and the original
    superseded + parent-linked, never deleted. Per 'keep' decision: the
    record is re-stamped in place on its existing content.
    """
    plan_rows = [
        json.loads(line)
        for line in Path(plan_path).read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    counters = {
        'rewritten': 0, 'split_children': 0, 'restamped': 0,
        'skipped': 0, 'already_applied': 0, 'missing': 0,
    }
    for row in plan_rows:
        record = store.get(row['record_id'])
        if record is None:
            counters['missing'] += 1
            continue
        action = row.get('action')
        if action == 'skip':
            counters['skipped'] += 1
            continue
        if record.lifecycle_state == 'superseded' and (
            record.metadata or {}
        ).get('content_migration'):
            counters['already_applied'] += 1
            continue
        if action == 'keep':
            if record.classifier_version is not None:
                counters['already_applied'] += 1
                continue
            restamp_record(store, record, classifier=classifier)
            counters['restamped'] += 1
            continue
        if action != 'rewrite':
            counters['skipped'] += 1
            continue
        rewrites = row.get('rewrites') or []
        if not rewrites:
            counters['skipped'] += 1
            continue
        child_ids: list[str] = []
        for part in rewrites:
            child = store.remember(
                content=part['content'],
                workspace_id=record.workspace_id,
                tags=list(record.tags or []),
                source=record.source,
                source_origin='migration',
                epistemic_class=record.epistemic_class,
                validation_status=record.validation_status,
                linked_memory_ids=[record.id],
                declared_types=list(record.types),
                metadata={'content_migration': {'parent': record.id}},
            )
            child_ids.append(child.id)
        _supersede_original(store, record, child_ids)
        counters['rewritten'] += 1
        counters['split_children'] += max(0, len(child_ids) - 1)
    return counters


def restamp_record(store, record, *, classifier=None) -> None:
    """Stage 2+3 for an already-coherent record: classify its existing
    content, replace the routing types (declared types preserved as
    provenance), recompute tier and the continuous half-life."""
    from daecore.memory.coordinates import primary_content_type
    from daecore.memory.schema import (
        TIER_DEFAULT_HALF_LIFE_HOURS,
        MemoryTier,
        derive_facet_confidence,
        tier_for_types,
    )

    if classifier is None:
        from daecore.inference import comprehension_classifier as cc
        classifier = cc.load_default()
    if classifier is None:
        raise RuntimeError(
            'comprehension classifier unavailable — set '
            'DAECORE_COMPREHENSION_CLASSIFIER_DIR before re-stamping'
        )
    # Classify outside the lock (it is the slow step); a re-stamp never changes
    # content, so the stamp stays valid for the live record.
    stamps = classifier.classify(record.content)
    soft = max(stamps.posteriors.values(), default=0.0)
    now = utc_now()
    # Apply under one lock hold against a fresh read so a concurrent activation
    # between the plan-read and the save is not clobbered by save_record
    # substituting this pass's stale copy.
    with store._locked():
        fresh = store.get(record.id) or record
        # Seed declared-type provenance only on the FIRST stamp of a
        # pre-classification record: its current `types` ARE the caller/legacy
        # declared tags. An already-classified record re-stamped by a full
        # `reclassify` keeps its existing declared_types verbatim — a
        # classify-on-write record legitimately has none, and copying the
        # inferred types into declared_types would fabricate provenance.
        if fresh.classifier_version is None and not fresh.declared_types:
            fresh.declared_types = list(fresh.types)
        else:
            fresh.declared_types = list(fresh.declared_types or [])
        fresh.types = list(stamps.content_types)
        fresh.facet_posteriors = dict(stamps.posteriors)
        fresh.classifier_version = stamps.classifier_version
        fresh.tau_version = stamps.tau_version
        fresh.facet_confidence = derive_facet_confidence(
            fresh.types,
            fresh.facet_posteriors,
            fresh.classifier_version,
            fresh.tau_version,
        )
        fresh.content_type = primary_content_type(fresh.types)
        fresh.tier = tier_for_types(fresh.types)
        fresh.base_half_life_hours = max(
            TIER_DEFAULT_HALF_LIFE_HOURS[MemoryTier.SHORT],
            soft * TIER_DEFAULT_HALF_LIFE_HOURS[MemoryTier.LONG],
        )
        fresh.updated_at = now
        store.save_record(
            fresh,
            event_type=MemoryEventType.RESTAMPED,
            reason='content migration: re-stamped in place',
        )


def restamp_records(store, records, *, classifier=None, on_progress=None) -> int:
    """Batched re-stamp of many records: ONE batched classifier pass over all
    contents + ONE store write, versus calling `restamp_record` in a loop —
    which classifies a batch of ONE per record (5 sequential forward passes
    each) AND rewrites the WHOLE store per record (`save_record` is a full
    read-modify-write, so a loop is O(N^2) I/O). Returns the number re-stamped.

    Same semantics as `restamp_record`: declared-type provenance seeded only on
    the FIRST stamp of a pre-classification record, tier + continuous half-life
    recomputed, a RESTAMPED event per record. Same under-lock safety — the patch
    re-reads each record fresh inside the store lock (via
    `patch_matching_under_lock`) so a concurrent writer's update to an unrelated
    field is never clobbered. Crash-safe: classification happens BEFORE the
    single write, so a mid-pass failure leaves every record's old stamp intact
    (all-or-nothing), unlike the loop which could half-apply."""
    from daecore.memory.coordinates import primary_content_type
    from daecore.memory.schema import (
        TIER_DEFAULT_HALF_LIFE_HOURS,
        MemoryTier,
        derive_facet_confidence,
        tier_for_types,
    )

    records = list(records)
    if not records:
        return 0
    if classifier is None:
        from daecore.inference import comprehension_classifier as cc
        classifier = cc.load_default()
    if classifier is None:
        raise RuntimeError(
            'comprehension classifier unavailable — set '
            'DAECORE_COMPREHENSION_CLASSIFIER_DIR before re-stamping'
        )

    n = len(records)

    # One batched pass over every content (the classifier batches internally to
    # BATCH_SIZE); map its facet x batch progress units back to a record count
    # for the caller's bar. Classified on the plan-read content, applied to the
    # fresh under-lock copy — identical to `restamp_record`'s classify-outside-
    # lock contract (a stored memory's content does not change under a re-stamp).
    def _clf_progress(done_units: int, total_units: int) -> None:
        if on_progress is not None and total_units:
            on_progress(min(n, int(done_units / total_units * n)))

    stamps_list = classifier.classify_batch(
        [(r.content or '') for r in records], on_progress=_clf_progress,
    )
    # strict: a classifier returning fewer stamps than records would otherwise
    # silently leave tail records on their old stamps — mispairing, not skipping.
    stamps_by_id = {r.id: s for r, s in zip(records, stamps_list, strict=True)}

    def _apply(fresh) -> None:
        stamps = stamps_by_id.get(fresh.id)
        if stamps is None:  # pragma: no cover - match() gates this
            return
        soft = max(stamps.posteriors.values(), default=0.0)
        if fresh.classifier_version is None and not fresh.declared_types:
            fresh.declared_types = list(fresh.types)
        else:
            fresh.declared_types = list(fresh.declared_types or [])
        fresh.types = list(stamps.content_types)
        fresh.facet_posteriors = dict(stamps.posteriors)
        fresh.classifier_version = stamps.classifier_version
        fresh.tau_version = stamps.tau_version
        fresh.facet_confidence = derive_facet_confidence(
            fresh.types,
            fresh.facet_posteriors,
            fresh.classifier_version,
            fresh.tau_version,
        )
        fresh.content_type = primary_content_type(fresh.types)
        fresh.tier = tier_for_types(fresh.types)
        fresh.base_half_life_hours = max(
            TIER_DEFAULT_HALF_LIFE_HOURS[MemoryTier.SHORT],
            soft * TIER_DEFAULT_HALF_LIFE_HOURS[MemoryTier.LONG],
        )

    # patch_matching_under_lock owns updated_at + the RESTAMPED event per match.
    store.patch_matching_under_lock(
        match=lambda rec: rec.id in stamps_by_id,
        patch=_apply,
        apply=True,
        event_type=MemoryEventType.RESTAMPED,
        reason='content migration: re-stamped in place (batched)',
        now=utc_now(),
    )
    if on_progress is not None:
        on_progress(n)
    return n


def _supersede_original(store, record, child_ids: list[str]) -> None:
    # Re-read + patch + save under one lock hold so a concurrent writer to the
    # original between the plan-read and the save is not clobbered by
    # save_record substituting this pass's stale, migration-only copy.
    now = utc_now()
    with store._locked():
        fresh = store.get(record.id) or record
        fresh.lifecycle_state = 'superseded'
        fresh.superseded_by = child_ids[0] if child_ids else None
        meta = dict(fresh.metadata or {})
        meta['content_migration'] = {'children': child_ids}
        fresh.metadata = meta
        fresh.updated_at = now
        store.save_record(
            fresh,
            event_type=MemoryEventType.SUPERSEDED,
            reason=f'content migration: superseded by {len(child_ids)} rewritten record(s)',
        )


def migration_report(store, out_dir: str | Path) -> dict[str, Any]:
    """Post-apply manifest: counts, facet-flip summary, content hash —
    the auditable record of the migration event."""
    records = store.list_records()
    migrated = [
        r for r in records
        if (r.metadata or {}).get('content_migration')
        or r.source_origin == 'migration'
    ]
    flips = sum(
        1 for r in migrated
        if r.declared_types and sorted(r.declared_types) != sorted(r.types)
    )
    manifest = {
        'ts': utc_now().isoformat(),
        'total_records': len(records),
        'migrated_or_created': len(migrated),
        'facet_flips_vs_declared': flips,
        'records_sha256': _records_hash(store),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'migration_manifest.json').write_text(
        json.dumps(manifest, indent=2), encoding='utf-8',
    )
    return manifest


def _records_hash(store) -> str | None:
    """Content hash over the canonical record dicts (backend-independent —
    hashing the encrypted container would change on every page rewrite)."""
    h = hashlib.sha256()
    for r in sorted(store.list_records(include_inactive=True), key=lambda x: x.id):
        h.update(json.dumps(r.to_dict(), sort_keys=True).encode('utf-8'))
    return h.hexdigest()


__all__ = [
    'apply_rewrite_plan', 'backup_store', 'export_rewrite_batches',
    'is_structured', 'migration_report', 'needs_migration', 'restamp_record',
    'restamp_records',
]
