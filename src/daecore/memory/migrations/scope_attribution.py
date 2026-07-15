"""One-time, backend-mediated scope -> workspace attribution backfill.

The free-text `scope` axis is retired: `workspace_id` (the machine-derived
`ws-<base32>` the workspace registry assigns) is the sole attribution axis.
Records written before the retirement carry an agent-supplied free-text scope
string, and many carry NO `workspace_id` at all -- once the field is gone those
records read as unattributed, so they never earn the local-origin ranking prior
and the install-wide `[scope] mode` containment cannot place them.

This migration recovers that attribution: it reads each record's RAW persisted
scope, maps it to a registered workspace, stamps `workspace_id`, and strips the
retired `scope` + `migration_alternate_scopes` keys so exactly one attribution
axis survives.

**Reads raw, never through `MemoryRecord.from_dict`.** The live schema already
dropped the `scope` field, so `from_dict` silently discards the very value this
migration exists to map -- a census built on it would report every record as
unattributed and map nothing. The read below goes to the persisted column
(encrypted backend) or line (JSONL backend) directly. This is the only
legacy-aware read in the codebase and exists solely for this one-time run.

Auto-resolution covers the two MACHINE-derived scope forms the retired
`_detect_scope` fallback used to emit: a git remote URL (matched against the
registry's normalized `git_remote`) and an absolute repo path (matched by
registry root containment). Every other value was free-text an agent supplied
verbatim -- unresolvable by construction. Those need an explicit operator
`--map`, or `--unmapped=unattribute` to drop the attribution honestly rather
than invent one. An apply REFUSES while unmapped values remain: silently
guessing a workspace would mis-attribute an operator's memory.

Stripping is universal (every record is rewritten, so a stale scope column /
payload key cannot survive on a record whose attribution was already correct),
while the attribution DECISION is per-record and never overwrites an existing
machine-derived `workspace_id`.

Built + unit-tested against fixture stores ONLY. The operator runs it once
against the live store; the dry-run census reports the real data state before
anything mutates.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore.memory.schema import (
    SCOPE_ATTRIBUTION_META_KEY,
    MemoryEvent,
    MemoryEventType,
    utc_now,
)

if TYPE_CHECKING:
    from daecore.memory.store import MemoryStore

# Marker key in the store's own meta table: presence means the backfill already
# ran, so a rerun is a reported no-op rather than a second full-store rewrite.
# Defined beside the record schema so the storage backends can consult it in
# their legacy-scope rewrite guard without importing this migration module.
MIGRATION_META_KEY = SCOPE_ATTRIBUTION_META_KEY

# Metadata key the retired cross-scope fold wrote. Stripped wholesale -- the
# surviving fold lives in metadata['corroboration_origins'] (workspace ids).
LEGACY_ALTERNATE_SCOPES_KEY = 'migration_alternate_scopes'

# Synthetic record id for the store-wide audit event (matches the
# `__migration_to_encrypted__` precedent: migration events are not tied to one
# record, and verify-events does not resolve event record_ids against records).
_MIGRATION_RECORD_ID = '__scope_attribution__'

# Sentinel: no auto-rule resolved this scope and no operator --map covered it.
# Distinct from None, which is a resolved decision ("attribute to nothing").
_UNMAPPED = object()


class ScopeAttributionError(RuntimeError):
    """Raised when an apply cannot proceed safely (unmapped values remain)."""


def _raw_scopes(store: MemoryStore) -> dict[str, str | None]:
    """record id -> RAW persisted free-text scope (None when absent).

    Deliberately bypasses ``MemoryRecord.from_dict``, which no longer reads the
    retired field. A store built after the column is dropped simply has nothing
    to migrate and reads as empty rather than raising.
    """
    backend = store._backend
    connect = getattr(backend, '_connection', None)
    if callable(connect):
        # Encrypted backend: the retired value survives as an explicit column.
        try:
            rows = connect().execute('SELECT id, scope FROM records').fetchall()
        except Exception:  # noqa: BLE001 -- no scope column => nothing to migrate
            return {}
        return {row['id']: row['scope'] for row in rows}
    # JSONL backend: the retired key survives on the raw line. Last write wins,
    # matching the backend's own replay order.
    out: dict[str, str | None] = {}
    path = Path(store.memory_dir) / 'records.jsonl'
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except OSError:
        return out
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid = payload.get('id')
        if rid:
            out[rid] = payload.get('scope')
    return out


def _looks_like_remote(value: str) -> bool:
    """True for the git-remote forms the retired `_detect_scope` emitted."""
    return '://' in value or value.endswith('.git') or ('@' in value and ':' in value)


def _propose_workspace(value: str, registry, mapping: dict[str, str]) -> Any:
    """Proposed workspace id for one NON-EMPTY raw scope value.

    Returns a workspace id, or :data:`_UNMAPPED` when nothing resolves it.
    An explicit operator mapping is authoritative over every auto-rule.
    """
    from daecore.workspace.identity import _normalize_remote

    if value in mapping:
        return mapping[value]
    if _looks_like_remote(value):
        normalized = _normalize_remote(value)
        for entry in registry.workspaces:
            # Normalize BOTH sides: the registry stores an already-normalized
            # remote, but a hand-edited config.toml may not.
            if entry.git_remote and _normalize_remote(entry.git_remote) == normalized:
                return entry.workspace_id
        return _UNMAPPED
    try:
        candidate = Path(value)
        if candidate.is_absolute():
            entry = registry.workspace_for_path(candidate)
            return entry.workspace_id if entry is not None else _UNMAPPED
    except (OSError, ValueError):
        pass
    return _UNMAPPED


def _empty_result(applied: bool, *, already_migrated: bool = False) -> dict[str, Any]:
    return {
        'already_migrated': already_migrated,
        'applied': applied,
        'census': [],
        'unmapped_values': [],
        'total_records': 0,
        'records_attributed': 0,
        'records_unattributed': 0,
        'records_kept_existing': 0,
        'records_unregistered_workspace': 0,
        'records_already_unattributed': 0,
        'alternate_scopes_stripped': 0,
    }


def scope_attribution(
    store: MemoryStore,
    *,
    apply: bool = False,
    mapping: dict[str, str] | None = None,
    unattribute_unmapped: bool = False,
    now=None,
) -> dict[str, Any]:
    """Census (default) or apply the scope -> workspace attribution backfill.

    Dry-run (``apply=False``) reports, per distinct raw scope value, how many
    unattributed records carry it and which workspace it would map to (or that
    it is unmapped), WITHOUT touching the store. ``apply=True`` stamps
    `workspace_id`, strips the retired keys, and commits atomically under the
    store lock.

    ``mapping`` maps a raw scope value to a registered workspace id and is
    authoritative over the auto-rules. ``unattribute_unmapped`` is the explicit
    opt-in that resolves every still-unmapped value to "no workspace"; without
    it an apply raises :class:`ScopeAttributionError` rather than guess.

    A record whose ``workspace_id`` is ALREADY set is never re-attributed (the
    existing value is machine-derived); it is counted and reported, and its
    stale scope is still stripped by the rewrite.

    Idempotent on every backend, by two different mechanisms: where the backend
    exposes a meta table (the encrypted store) the marker short-circuits a rerun
    outright; where it does not (the JSONL backend has no meta surface) the
    rerun's census simply finds no legacy scope left and performs no work.
    """
    at = now or utc_now()
    mapping = dict(mapping or {})
    backend = store._backend

    from daecore.workspace.registry import Registry, load_registry
    try:
        registry = load_registry() or Registry()
    except ValueError:
        # An unreadable registry resolves nothing; every value falls to the
        # operator's --map / --unmapped decision rather than a bad guess.
        registry = Registry()
    registered = {e.workspace_id for e in registry.workspaces}
    labels = {e.workspace_id: e.display_name for e in registry.workspaces}

    with store._locked():
        get_meta = getattr(backend, 'get_meta', None)
        if callable(get_meta) and get_meta(MIGRATION_META_KEY):
            return _empty_result(False, already_migrated=True)

        records = backend._read_records()
        raw = _raw_scopes(store)

        census: dict[str, dict[str, Any]] = {}
        plan: dict[str, Any] = {}  # record id -> workspace id | _UNMAPPED
        records_kept_existing = 0
        records_unregistered = 0
        records_already_unattributed = 0

        for rid, record in records.items():
            if record.workspace_id is not None:
                # Never overwrite a machine-derived attribution.
                if record.workspace_id in registered:
                    records_kept_existing += 1
                else:
                    records_unregistered += 1
                continue
            value = raw.get(rid)
            if not (isinstance(value, str) and value.strip()):
                # No workspace AND no scope: already correctly unattributed.
                records_already_unattributed += 1
                continue
            key = value.strip()
            proposed = _propose_workspace(key, registry, mapping)
            plan[rid] = proposed
            entry = census.get(key)
            if entry is None:
                unmapped = proposed is _UNMAPPED
                entry = {
                    'scope': key,
                    'count': 0,
                    'status': 'unmapped' if unmapped else 'workspace',
                    'workspace_id': None if unmapped else proposed,
                    'workspace_label': (
                        '' if unmapped else labels.get(proposed, proposed)
                    ),
                }
                census[key] = entry
            entry['count'] += 1

        unmapped_values = sorted(
            k for k, e in census.items() if e['status'] == 'unmapped'
        )
        if unattribute_unmapped:
            for key in unmapped_values:
                census[key]['status'] = 'unattribute'

        alternate_candidates = sum(
            1 for r in records.values() if LEGACY_ALTERNATE_SCOPES_KEY in r.metadata
        )
        census_rows = sorted(
            census.values(), key=lambda e: (-e['count'], e['scope'])
        )
        report: dict[str, Any] = {
            'already_migrated': False,
            'applied': False,
            'census': census_rows,
            'unmapped_values': unmapped_values,
            'total_records': len(records),
            'records_attributed': sum(
                e['count'] for e in census_rows if e['status'] == 'workspace'
            ),
            'records_unattributed': sum(
                e['count'] for e in census_rows if e['status'] != 'workspace'
            ),
            'records_kept_existing': records_kept_existing,
            'records_unregistered_workspace': records_unregistered,
            'records_already_unattributed': records_already_unattributed,
            'alternate_scopes_stripped': alternate_candidates,
        }

        if not apply:
            return report

        if unmapped_values and not unattribute_unmapped:
            raise ScopeAttributionError(
                f"{len(unmapped_values)} scope value(s) resolve to no registered "
                f"workspace: {', '.join(repr(v) for v in unmapped_values)}. "
                "Map each with --map \"<value>=<workspace>\", or pass "
                "--unmapped=unattribute to drop their attribution."
            )

        # Nothing legacy remains: skip a byte-identical full-store rewrite, but
        # still mark so later runs short-circuit on the marker.
        #
        # Keyed on ANY surviving legacy value, NOT on `plan`: a record whose
        # workspace_id is already set never enters the plan, yet its stale scope
        # still has to be stripped. Gating on the plan alone would leave the
        # retired field on disk forever for every already-attributed record.
        has_legacy = alternate_candidates > 0 or any(
            isinstance(v, str) and v.strip() for v in raw.values()
        )
        if not has_legacy:
            set_meta = getattr(backend, 'set_meta', None)
            if callable(set_meta):
                set_meta(MIGRATION_META_KEY, at.isoformat())
            report['applied'] = True
            return report

        attributed = 0
        for rid, proposed in plan.items():
            if proposed is _UNMAPPED:
                # Gated above: resolves to "no workspace"; already None.
                continue
            records[rid].workspace_id = proposed
            records[rid].updated_at = at
            attributed += 1

        stripped = 0
        for record in records.values():
            if record.metadata.pop(LEGACY_ALTERNATE_SCOPES_KEY, None) is not None:
                stripped += 1

        # Read the reference tables and pass them through UNCHANGED: this
        # migration never moves a record id, so events/edges/bindings need no
        # remap. They ride the same transaction so the audit event and the
        # rewritten records commit together.
        events = backend.list_events()
        edges = backend._read_edges()
        bindings = None
        read_bindings = getattr(backend, 'read_bindings', None)
        if callable(read_bindings):
            bindings = read_bindings()

        events = events + [MemoryEvent(
            record_id=_MIGRATION_RECORD_ID,
            event_type=MemoryEventType.WORKSPACE_ATTRIBUTED,
            created_at=at,
            reason='scope-to-workspace attribution backfill',
            metadata={
                'records_attributed': attributed,
                'records_unattributed': report['records_unattributed'],
                'records_kept_existing': records_kept_existing,
                'alternate_scopes_stripped': stripped,
                'mapped_values': sorted(mapping),
                'unattributed_values': list(unmapped_values),
            },
        )]

        # The retired `scope` is stripped implicitly and universally here:
        # to_dict() no longer emits it, so rewriting EVERY record NULLs the
        # explicit column and drops the payload key store-wide -- including on
        # records whose attribution was already correct.
        # `allow_unmigrated_scope` lifts the backends' legacy-scope rewrite
        # guard for exactly this commit: the guard exists to keep every OTHER
        # writer from stripping the field before this backfill has mapped it.
        backend.commit_rekey(
            records=records, events=events, edges=edges, bindings=bindings,
            allow_unmigrated_scope=True,
        )

        set_meta = getattr(backend, 'set_meta', None)
        if callable(set_meta):
            set_meta(MIGRATION_META_KEY, at.isoformat())

        report['applied'] = True
        report['records_attributed'] = attributed
        report['alternate_scopes_stripped'] = stripped
        return report


__all__ = [
    'LEGACY_ALTERNATE_SCOPES_KEY',
    'MIGRATION_META_KEY',
    'ScopeAttributionError',
    'scope_attribution',
]
