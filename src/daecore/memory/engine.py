"""Lifecycle engine: state transitions, scoring, confidence, and edge maintenance.

The Engine operates on a MemoryStore owner for locking and a backend adapter
for file I/O. All locking is acquired via ``store._locked()`` so that tests
can patch ``store._locked`` or ``store._acquire_file_lock_nonblocking``
and have the intercept fire correctly.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from typing import TYPE_CHECKING, Any

from daecore.memory.coordinates import (
    DEFAULT_ACTION_VECTOR as _DEFAULT_ACTION_VECTOR,
)
from daecore.memory.coordinates import (
    DEFAULT_MEMORY_KIND as _DEFAULT_MEMORY_KIND,
)
from daecore.memory.coordinates import (
    CodeAnchor as _CodeAnchor,
)
from daecore.memory.coordinates import (
    ContentType as _ContentType,
)
from daecore.memory.coordinates import (
    primary_content_type as _primary_content_type,
)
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
from daecore.memory.validation import validate_record as _validate_record
from daecore.memory.zone import derive_zone as _derive_zone

# Write-path comprehension classifier. Built once per process on the first
# free-form remember (no declared types); None when unconfigured or when the
# build failed — free-form writes then stamp the observation residual, the
# pre-classifier behavior. Never built on declared-type writes.
#
# Construction is serialized under _write_classifier_lock and the ONNX session
# is built eagerly while the lock is held (see _get_write_classifier). Two
# threads on the lockless lazy path could otherwise each construct an
# InferenceSession on the same instance concurrently. The embedder avoids this
# via its own singleton lock plus a startup warmup; this mirrors that proven path.
#
# The classifier is pinned to the CPU execution provider. DirectML is ~4x
# faster per classify, but this is a process-wide SINGLETON run from multiple
# threads — the startup warmup builds it on the daecore-warmup thread, the WAL
# drainer runs it, and the public store.remember() API runs it from caller
# threads. DML sessions are thread-affine + device-serialized, so a singleton
# built on one thread and run on another crashes the GPU (0xc0000374), and a
# lock cannot fix cross-thread affinity. CPU has neither constraint, the write
# path is async (its latency never reaches the caller), and CPU keeps the GPU
# free for the heavy index-build batch work. Output is bit-identical CPU vs DML.
_write_classifier = None
_write_classifier_loaded = False
_write_classifier_lock = threading.Lock()


class RememberDisposition(str, Enum):
    """Authoritative outcome of the in-lock duplicate/write decision."""

    CREATED = 'created'
    REINFORCED_EXACT = 'reinforced_exact'
    REINFORCED_NEAR = 'reinforced_near'


@dataclass(frozen=True)
class RememberWriteResult:
    """Typed remember result used by the agent-facing V3 preflight adapter."""

    record: MemoryRecord
    disposition: RememberDisposition
    degradation_codes: tuple[str, ...] = ()


def _remember_output(
    record: MemoryRecord,
    disposition: RememberDisposition,
    degradation_codes: tuple[str, ...],
    *,
    return_result: bool,
) -> MemoryRecord | RememberWriteResult:
    if return_result:
        return RememberWriteResult(
            record=record,
            disposition=disposition,
            degradation_codes=degradation_codes,
        )
    return record

# Sentinel distinguishing "caller supplied no workspace origin" (resolve it from
# the active-workspace pointer -- the legacy path for direct callers like the
# rewrite migration and tests) from "caller supplied an explicit origin, possibly
# None" (the WAL drain threading a per-request-resolved workspace_id, where None
# means 'no active workspace', not 'unknown'). Without this, a None from the
# drain would fall back to the pointer and re-introduce the async-drain
# cross-repo write-provenance contamination the per-request cwd resolution fixes.
_WORKSPACE_UNSET = object()


def _get_write_classifier():
    """The process-wide write classifier with its inference session already
    built, or None when classification is unavailable or its build failed.

    Construction is serialized and happens at most once. The ONNX session is
    built eagerly here under the lock (via a throwaway classify), so the WAL
    drainer that calls this on the hot write path always receives a ready
    session and never first-constructs one itself. A late caller racing the
    startup warmup blocks on the lock until the single build finishes rather
    than starting a second concurrent construction.

    Fail-soft: a build failure degrades to deterministic stamping for the life
    of the process (returns None) — it never blocks a write and never
    re-attempts a doomed native build on every subsequent write.
    """
    global _write_classifier, _write_classifier_loaded
    if _write_classifier_loaded:
        return _write_classifier
    with _write_classifier_lock:
        if _write_classifier_loaded:
            return _write_classifier
        from daecore.inference import comprehension_classifier as _cc
        from daecore.inference.providers import query_path_providers
        # Pin CPU. DML is ~4x faster per classify (≈25ms vs ≈103ms), but this
        # singleton is built on the warmup thread and run from the drainer / the
        # public store.remember() API on other threads; DML sessions are
        # thread-affine + device-serialized, so cross-thread run crashes the GPU
        # (0xc0000374) and a lock cannot fix affinity (empirically: DML here
        # segfaults, CPU does not). The write path is async so CPU's latency is
        # invisible, and CPU keeps the GPU free for the heavy index build.
        clf = None
        try:
            clf = _cc.load_default(providers=query_path_providers())
            if clf is not None:
                clf.classify('warmup')  # force the ONNX session build here,
                                        # under the lock, on the warming thread
        except Exception:  # noqa: BLE001 — build failure (resolve/detect/load
            # OR the warmup classify) must never block a write. Degrade to None
            # and cache it (loaded=True below) so the doomed build is not
            # re-attempted on every subsequent write.
            clf = None
        _write_classifier = clf
        _write_classifier_loaded = True
    return _write_classifier


def warm_write_classifier() -> None:
    """Pre-build the write classifier's inference session at daemon startup so
    the WAL drainer never first-constructs it on the hot path. Fail-soft —
    callers run this off the critical bind/readiness path."""
    try:
        _get_write_classifier()
    except Exception:  # noqa: BLE001 — startup warmup must never abort serve
        pass

if TYPE_CHECKING:
    from daecore.memory.store import MemoryStore

DEFAULT_OVERLOAD_THRESHOLD = 25
DEFAULT_OVERLOAD_WINDOW_HOURS = 1.0

# Soft caps so re-assertion loops cannot bloat per-record metadata. ADR
# `2026-05-08-daecore-memory-write-policy.md` 2026-05-09 amendment: producer
# history is durable but bounded; distinct-query history feeds the gate
# but doesn't need infinite history to satisfy the threshold of 2.
_PRODUCER_HISTORY_CAP = 32
_DISTINCT_QUERIES_CAP = 32
# Distinct corroboration origins tracked per record (workspace_id, or an
# unattributed producer origin when no workspace resolves). Capped FIFO so a
# record reinforced from many workspaces cannot bloat; once full, a never-seen
# origin still bumps corroboration_count but its tag may be evicted (count is the durable signal,
# the origin list is a bounded sample).
_CORROBORATION_ORIGINS_CAP = 64

# Distinct incoming phrasings preserved on a near-dup suppress. The
# incoming content is NEVER destroyed on a suppress-and-reinforce: it is kept
# verbatim as an alternate phrasing of the matched record, capped FIFO so a
# hot record reinforced from many reworded writes can't bloat its metadata.
_ALTERNATE_PHRASINGS_CAP = 32

# Promotion threshold for `candidate → active`: recall under at least two
# distinct normalized queries.
_PROMOTION_DISTINCT_QUERIES_THRESHOLD = 2

# Event types that bump `recall_count` and therefore admit a query string
# into the distinct-query gate. Matches the set enumerated inside `activate`.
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


class Engine:
    """Lifecycle engine.

    Receives the owning ``MemoryStore`` instance so all locking flows through
    ``store._locked()`` — preserving the invariant that test patches applied
    to ``store._locked`` or ``store._acquire_file_lock_nonblocking`` intercept
    every lock acquisition initiated by this engine.
    """

    def __init__(self, store: MemoryStore) -> None:
        self._store = store
        # Write-time near-duplicate dedup gate (shape A: suppress-and-
        # reinforce). The engine attributes default OFF/None here (fail-safe):
        # the engine never reads config itself (MemoryStore does not retain the
        # Config), so the daemon arms these when it builds the store/engine with
        # a hot searcher — driven by `[memory] near_dup_dedup` (now DEFAULT-ON)
        # and `near_dup_threshold`. Tests set them directly. Three independent
        # states so "disabled" and "enabled but no probe wired" stay distinct:
        #   _near_dup_enabled  — kill switch (False == insert-always, pre-dedup)
        #   _near_dup_threshold — cosine bar (calibrated 0.94; daemon overrides)
        #   _near_dup_probe    — Callable[[str], tuple[str, float] | None] that
        #                        embeds the incoming content + returns the
        #                        nearest PROJECTED memory's (record_id, cosine),
        #                        or None. None == fail-soft skip (insert as new).
        self._near_dup_enabled: bool = False
        self._near_dup_threshold: float = 0.94
        self._near_dup_probe = None

    @property
    def _b(self):
        """Shorthand accessor to the backend."""
        return self._store._backend

    # ------------------------------------------------------------------
    # Read-only accessors
    # ------------------------------------------------------------------

    def get(self, record_id: str) -> MemoryRecord | None:
        # Indexed single-row read (O(1) on the production backend), not a
        # full-store scan — keeps get-by-id constant-time as lossless
        # supersession tombstones accumulate. See backend.get_record.
        return self._b.get_record(record_id)

    def list_records(self, *, include_inactive: bool = False) -> list[MemoryRecord]:
        records = list(self._b._read_records().values())
        if include_inactive:
            return records
        inactive = {
            MemoryState.EXPIRED,
            MemoryState.ARCHIVED,
            MemoryState.SUPERSEDED,
            MemoryState.QUARANTINED,
        }
        return [r for r in records if r.state not in inactive]

    def iter_record_batches(
        self,
        *,
        include_inactive: bool = False,
        batch_size: int = 256,
    ):
        """Yield bounded record windows using the backend's streaming reader."""
        inactive = {
            MemoryState.EXPIRED,
            MemoryState.ARCHIVED,
            MemoryState.SUPERSEDED,
            MemoryState.QUARANTINED,
        }
        for batch in self._b.iter_record_batches(batch_size=batch_size):
            if not include_inactive:
                batch = [record for record in batch if record.state not in inactive]
            if batch:
                yield batch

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
            event for event in self._b._recent_events()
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

    # ------------------------------------------------------------------
    # Edge reinforcement
    # ------------------------------------------------------------------

    def reinforce_edges(
        self,
        record_ids: list[str],
        *,
        now=None,
        edge_type: MemoryEdgeType = MemoryEdgeType.COACTIVATED,
        weight_delta: float = 1.0,
    ) -> list[MemoryEdge]:
        with self._store._locked():
            records = self._b._read_records()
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
        edges, changed = self._prepare_reinforced_edges_locked(
            records,
            record_ids,
            now=now,
            edge_type=edge_type,
            weight_delta=weight_delta,
        )
        if changed:
            self._b._write_edges(edges)
        return changed

    def _prepare_reinforced_edges_locked(
        self,
        records: dict[str, MemoryRecord],
        record_ids: list[str],
        *,
        now=None,
        edge_type: MemoryEdgeType = MemoryEdgeType.COACTIVATED,
        weight_delta: float = 1.0,
    ) -> tuple[dict[str, MemoryEdge], list[MemoryEdge]]:
        """Calculate edge replacements without committing them."""
        at = now or utc_now()
        active_ids = sorted({
            record_id for record_id in record_ids
            if (record := records.get(record_id)) is not None
            and record.state in ACTIVATABLE_STATES
        })
        if len(active_ids) < 2:
            return self._b._read_edges(), []
        edges = self._b._read_edges()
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
        return edges, changed

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def save_record(
        self,
        record: MemoryRecord,
        *,
        event_type: MemoryEventType | None = None,
        reason: str | None = None,
    ) -> MemoryRecord:
        _validate_record(record)
        with self._store._locked():
            records = self._b._read_records()
            records[record.id] = record
            self._b._write_records(records)
            if event_type:
                self._b._append_event_unlocked(MemoryEvent(
                    record_id=record.id,
                    event_type=event_type,
                    created_at=record.updated_at,
                    reason=reason,
                ))
        return record

    def _reinforce_existing_locked(
        self,
        records: dict[str, MemoryRecord],
        target: MemoryRecord,
        *,
        tags: list[str] | None,
        evidence: dict[str, Any] | None,
        confidence: float,
        source: str,
        resolved_origin: str,
        resolved_types: list[str],
        created_at,
        reason: str,
        alternate_phrasing: str | None = None,
        workspace_id=_WORKSPACE_UNSET,
    ) -> MemoryRecord:
        """Reinforce an already-stored record instead of inserting a twin.

        The single reinforcement path shared by the exact-id-dup branch (the
        content-only memory_id collapse) and the near-duplicate suppress.
        Both must apply IDENTICAL corroboration / producer-history / confidence
        semantics so the two paths cannot drift — in particular the rule that
        a duplicate (exact OR near) can never RAISE confidence (held flat; only
        an `attempted`/`accepted` audit line is recorded).

        On the near-dup path the incoming wording differs from the matched
        record's stored content, so it is preserved verbatim as an alternate
        phrasing (``alternate_phrasing=``) — the write is suppressed, never
        destroyed. ``target`` may have an id different from the just-computed
        content id; all writes/activation key off ``target.id``.
        """
        if tags:
            target.tags = sorted(set(target.tags).union(tags))
        if evidence:
            target.evidence.update(evidence)
        # Corroboration: the content-only id collapses the same insight written
        # across workspaces onto this one record. Count DISTINCT origin
        # workspaces (workspace_id) that have
        # independently written it. Increment only on a genuinely NEW origin — a
        # same-origin re-remember must not bump it. This is an observed signal;
        # it does NOT touch confidence (held flat below) and nothing reads it for
        # ranking yet. The origin definition here is IDENTICAL to the one the
        # content-rekey migration uses, so a migrated count and live increments
        # agree.
        # Origin = the per-request workspace threaded from the write request
        # (resolved from the relay cwd at request time), so a re-remember from
        # repo B is attributed to B even while the daemon pointer rests on repo
        # A -- the SAME resolution the create path uses. Falls back to the live
        # pointer only for direct callers (sentinel unset).
        if workspace_id is _WORKSPACE_UNSET:
            from daecore.workspace.registry import resolve_active_workspace
            incoming_origin = resolve_active_workspace()
        else:
            incoming_origin = workspace_id
        if incoming_origin is not None:
            seen_origins = list(
                target.metadata.get('corroboration_origins') or []
            )
            if not seen_origins:
                # Seed with the record's own first-write origin so a same-origin
                # re-remember on a record that predates this tracking does not
                # get mis-counted as a new origin.
                first_origin = target.workspace_id
                if first_origin is not None:
                    seen_origins.append(first_origin)
            if incoming_origin not in seen_origins:
                target.corroboration_count = (
                    max(1, int(target.corroboration_count)) + 1
                )
                seen_origins.append(incoming_origin)
                if len(seen_origins) > _CORROBORATION_ORIGINS_CAP:
                    seen_origins = seen_origins[-_CORROBORATION_ORIGINS_CAP:]
                target.metadata['corroboration_origins'] = seen_origins
        attempted_confidence = max(0.0, min(1.0, float(confidence)))
        target.metadata.setdefault('confidence_sources', []).append({
            'source': source,
            'source_origin': resolved_origin,
            'attempted_confidence': attempted_confidence,
            'accepted_confidence': target.confidence,
            'reason': 'duplicate remember cannot raise confidence',
            'ts': created_at.isoformat(),
        })
        new_types = [t for t in resolved_types if t not in target.types]
        if new_types:
            target.types = list(target.types) + new_types
        history = list(target.metadata.get('producer_history', []))
        history.append({
            'source': source,
            'source_origin': resolved_origin,
            'ts': created_at.isoformat(),
        })
        if len(history) > _PRODUCER_HISTORY_CAP:
            history = history[-_PRODUCER_HISTORY_CAP:]
        target.metadata['producer_history'] = history
        if alternate_phrasing is not None:
            # Preserve the suppressed write's exact wording. De-duplicate so a
            # repeated near-dup write does not append the same phrasing twice;
            # cap FIFO so a hot record cannot bloat its metadata.
            phrasings = list(target.metadata.get('alternate_phrasings') or [])
            if alternate_phrasing not in phrasings:
                phrasings.append(alternate_phrasing)
                if len(phrasings) > _ALTERNATE_PHRASINGS_CAP:
                    phrasings = phrasings[-_ALTERNATE_PHRASINGS_CAP:]
                target.metadata['alternate_phrasings'] = phrasings
        records[target.id] = target
        return self._activate_locked(
            records,
            target.id,
            MemoryEventType.RECALLED,
            now=created_at,
            reason=reason,
        )

    def _near_dup_match(
        self,
        content: str,
        records: dict[str, MemoryRecord],
    ) -> tuple[MemoryRecord | None, str | None]:
        """Return a near-duplicate record and any fail-soft degradation code.

        Consults the injected probe (which embeds ``content`` and returns the
        nearest PROJECTED memory's ``(record_id, cosine)`` or None). The probe
        reads a SEPARATE searcher/index — never the store lock — so it cannot
        deadlock against the lock this runs inside. Returns the matched record
        ONLY when every fail-soft guard passes; otherwise None (-> INSERT):

          * probe raised, returned None, or returned no id      -> None
          * cosine below the configured threshold               -> None
          * matched id is not in this records snapshot (gone)   -> None
          * matched record is not activatable (terminal/dead)   -> None

        The last two re-validate UNDER the caller's lock against the live
        snapshot so a record that vanished or was superseded between the probe
        (outside the lock) and now is never reinforced against a tombstone.
        """
        try:
            hit = self._near_dup_probe(content)
            if not hit:
                return None, None
            # A malformed probe return (non-2-tuple, non-float cosine) must
            # fail soft to INSERT, never raise out of the write path — so the
            # unpack + validation stay INSIDE this guard, not after it.
            matched_id, cosine = hit
            if not matched_id or float(cosine) < float(self._near_dup_threshold):
                return None, None
        except Exception:  # noqa: BLE001 — a probe error must never block a write
            return None, 'near_duplicate_probe_unavailable'
        target = records.get(matched_id)
        if target is None:
            return None, None
        if target.state not in ACTIVATABLE_STATES or target.state in TERMINAL_STATES:
            return None, None
        return target, None

    def remember(
        self,
        content: str,
        *,
        tier: MemoryTier | str | None = None,
        source: str = 'agent',
        types: list[str] | None = None,
        confidence: float | None = None,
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
        # Multi-axis coordinate fields. Defaults are derived from
        # content_type / types[0] at write time so records are fully classified
        # on first commit without requiring callers to specify every axis.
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
        # Classifier stamp provenance. Callers that already classified the
        # content (the re-stamp migration, the index projector round-trip)
        # pass these through; free-form writes get them from the write-path
        # classifier below.
        facet_posteriors: dict[str, float] | None = None,
        classifier_version: str | None = None,
        tau_version: str | None = None,
        declared_types: list[str] | None = None,
        # Per-request origin workspace, resolved at request-handling time from the
        # relay-stamped cwd and threaded through the WAL (see the remember MCP
        # tool). Unset for direct callers -> resolve from the pointer below.
        workspace_id=_WORKSPACE_UNSET,
        _return_result: bool = False,
    ) -> MemoryRecord | RememberWriteResult:
        # Classify-only write policy: the
        # comprehension classifier is the SOLE source of a written record's
        # content_types. A precomputed stamp (facet_posteriors passed in — the
        # internal re-stamp / index-projector round-trip) is honored verbatim
        # with its paired `types`; every other write is classified from the
        # content. A bare `types=` WITHOUT precomputed posteriors is ignored:
        # an agent cannot declare a facet, and the classifier owns the routing.
        # An empty posterior map is treated as absent (→ classify), never a
        # posterior-less routed record.
        if facet_posteriors:
            resolved_types = list(types) if types else ['observation']
        else:
            # A bare `types=` (legacy WAL records, pre-classify-on-write
            # callers) never routes, but it IS caller provenance — preserve it
            # in declared_types instead of dropping it, unless the caller
            # supplied declared_types explicitly.
            if types and not declared_types:
                declared_types = list(types)
            # Free-form write: classify. Fail-soft — an unconfigured or failing
            # classifier degrades to the observation residual, never blocks
            # the write.
            resolved_types = ['observation']
            clf = _get_write_classifier()
            if clf is not None:
                try:
                    stamps = clf.classify(content)
                    resolved_types = list(stamps.content_types)
                    facet_posteriors = stamps.posteriors
                    classifier_version = stamps.classifier_version
                    tau_version = stamps.tau_version
                except Exception:  # noqa: BLE001 — classify must never block a write
                    resolved_types = ['observation']
        # Auto-tier from types when caller didn't pin one. Explicit `tier=`
        # always wins. Single source of truth for the mapping is
        # schema.tier_for_types — recall-side composers may need the same
        # rule to surface tier-aware bundles.
        if tier is None:
            tier = tier_for_types(resolved_types)
        # Confidence is system-driven: an explicitly pinned value (internal
        # callers carrying a prior record's confidence) wins; otherwise it tracks
        # the classifier — the primary asserted facet's posterior — so confidence
        # reflects how strongly the content classified, not a fixed default.
        # Neutral default when no facet is asserted (observation residual) or the
        # classifier was unavailable.
        if confidence is None:
            primary = _primary_content_type(resolved_types)
            if facet_posteriors and primary in facet_posteriors:
                confidence = round(float(facet_posteriors[primary]), 4)
            else:
                confidence = 0.70

        # Resolve `source` + `source_origin` across three provenance branches:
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
        record_id = memory_id(content)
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
        with self._store._locked():
            records = self._b._read_records()
            existing = records.get(record_id)
            if existing:
                reinforced = self._reinforce_existing_locked(
                    records,
                    existing,
                    tags=tags,
                    evidence=evidence,
                    confidence=confidence,
                    source=source,
                    resolved_origin=resolved_origin,
                    resolved_types=resolved_types,
                    created_at=created_at,
                    reason='duplicate remember reinforced existing memory',
                    workspace_id=workspace_id,
                )
                return _remember_output(
                    reinforced,
                    RememberDisposition.REINFORCED_EXACT,
                    (),
                    return_result=_return_result,
                )
            # Near-duplicate gate. Reached ONLY on an exact-id MISS (the
            # exact-dup path above already returned). DEFAULT-OFF and fail-soft:
            # inert unless an operator enabled it AND the daemon wired a probe.
            # On uncertainty / probe error / no hit / a dead matched record, fall
            # through to INSERT (bias-to-insert — a false suppress silently drops
            # a genuinely-new write). The probe consults a SEPARATE read index
            # (never the store lock held here) and is warmth-gated daemon-side so
            # it can't block on a cold model load; it returns the nearest match's
            # id which is re-fetched from THIS in-lock snapshot, so a record that
            # vanished or went terminal between projection and now is never
            # reinforced against a tombstone.
            degradation_codes: list[str] = []
            if self._near_dup_enabled and self._near_dup_probe is None:
                degradation_codes.append('near_duplicate_probe_unavailable')
            elif self._near_dup_enabled:
                matched, degradation = self._near_dup_match(content, records)
                if degradation is not None:
                    degradation_codes.append(degradation)
                if matched is not None:
                    reinforced = self._reinforce_existing_locked(
                        records,
                        matched,
                        tags=tags,
                        evidence=evidence,
                        confidence=confidence,
                        source=source,
                        resolved_origin=resolved_origin,
                        resolved_types=resolved_types,
                        created_at=created_at,
                        reason='near-duplicate remember reinforced existing memory',
                        alternate_phrasing=content,
                        workspace_id=workspace_id,
                    )
                    return _remember_output(
                        reinforced,
                        RememberDisposition.REINFORCED_NEAR,
                        tuple(degradation_codes),
                        return_result=_return_result,
                    )
            overload = self.intake_pressure(
                now=created_at,
                threshold=overload_threshold,
                window_hours=overload_window_hours,
            )
            strength = None
            half_life = None
            if facet_posteriors:
                # Continuous probability consumption: a classifier-stamped
                # record's durability scales with its strongest facet
                # posterior instead of jumping at the stamp threshold — a
                # sub-threshold 0.6-decision keeps 0.6 of evergreen
                # durability, floored at the observation (SHORT) base. The
                # discrete tier label keeps governing byte budgets and
                # display; decay consumes this continuous value.
                soft = max(facet_posteriors.values(), default=0.0)
                half_life = max(
                    TIER_DEFAULT_HALF_LIFE_HOURS[MemoryTier.SHORT],
                    soft * TIER_DEFAULT_HALF_LIFE_HOURS[MemoryTier.LONG],
                )
            if overload['overloaded']:
                pressure = overload['pressure']
                metadata['overload'] = overload
                if state == MemoryState.ACTIVE:
                    state = MemoryState.CANDIDATE
                strength = TIER_DEFAULT_STRENGTH[tier] * max(0.25, 1.0 - (0.75 * pressure))
                base_for_overload = half_life if half_life is not None else TIER_DEFAULT_HALF_LIFE_HOURS[tier]
                half_life = base_for_overload * max(0.10, 1.0 - (0.85 * pressure))
            # Resolve multi-axis coordinate defaults before construction so the
            # record is fully classified on first write. Explicit caller values
            # win; absent fields fall back to content_type-driven defaults
            # validate_record() then enforces enum membership
            # before any bytes reach disk.
            resolved_content_type = content_type or _primary_content_type(resolved_types)
            resolved_action_vector = action_vector
            resolved_memory_kind = memory_kind
            if resolved_content_type is not None:
                try:
                    ct_enum = _ContentType(resolved_content_type)
                    if resolved_action_vector is None:
                        av = _DEFAULT_ACTION_VECTOR.get(ct_enum)
                        if av is not None:
                            resolved_action_vector = av.value
                    if resolved_memory_kind is None:
                        mk = _DEFAULT_MEMORY_KIND.get(ct_enum)
                        if mk is not None:
                            resolved_memory_kind = mk.value
                except ValueError:
                    pass
            resolved_observed_at = observed_at if observed_at is not None else created_at
            # observed_at must not regress per daemon installation.
            # Clamp forward against the most-recent observed_at already on disk so
            # a backdated write (cross-machine restore, clock skew) cannot pull
            # the per-daemon time origin backwards.
            last_seen_observed_at = self._b.last_observed_at()
            if last_seen_observed_at is not None and resolved_observed_at < last_seen_observed_at:
                resolved_observed_at = last_seen_observed_at
            # Source-provided valid_at earlier than local observed_at is a
            # legitimate cross-machine restore signal — accept the write but
            # raise bi_temporal_skew_detected so an operator can review the
            # restored snapshot for drift. The flag rides on the CREATED event
            # metadata so it persists across daemon restarts via events.jsonl.
            skew_detected = valid_at is not None and valid_at < resolved_observed_at
            resolved_zone = zone or 'unanchored'
            resolved_code_anchors = list(code_anchors or [])
            if resolved_code_anchors and resolved_zone == 'unanchored':
                anchors = [_CodeAnchor.from_dict(a) for a in resolved_code_anchors]
                resolved_zone = _derive_zone(anchors)
            # Stamp the origin workspace at creation. NULL in single-repo /
            # no-active-workspace modes. Memory stays all-visible across
            # workspaces; this only tags the origin. A request-threaded value is
            # honored verbatim, including explicit None; only a truly-unset call
            # (direct callers) falls back to the live pointer.
            if workspace_id is _WORKSPACE_UNSET:
                from daecore.workspace.registry import resolve_active_workspace
                origin_workspace_id = resolve_active_workspace()
            else:
                origin_workspace_id = workspace_id
            record = MemoryRecord(
                id=record_id,
                content=content,
                tier=tier,
                state=state,
                source=source,
                source_origin=resolved_origin,
                types=list(resolved_types),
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
                content_type=resolved_content_type,
                epistemic_class=epistemic_class,
                lifecycle_state=lifecycle_state or 'active',
                validation_status=validation_status or 'unverified',
                action_vector=resolved_action_vector,
                memory_kind=resolved_memory_kind,
                zone=resolved_zone,
                code_anchors=resolved_code_anchors,
                valid_at=valid_at,
                invalid_at=invalid_at,
                observed_at=resolved_observed_at,
                superseded_at=superseded_at,
                facet_posteriors=dict(facet_posteriors) if facet_posteriors else None,
                classifier_version=classifier_version,
                tau_version=tau_version,
                declared_types=list(declared_types) if declared_types else None,
                workspace_id=origin_workspace_id,
            )
            _validate_record(record)
            records[record.id] = record
            created_event = MemoryEvent(
                record_id=record.id,
                event_type=MemoryEventType.CREATED,
                created_at=created_at,
                reason='memory created',
                metadata={
                    'content_bytes': len(record.content.encode('utf-8')),
                    **({'content_budget': content_budget} if content_budget else {}),
                    **({'overload': overload} if overload['overloaded'] else {}),
                    **({'bi_temporal_skew_detected': True} if skew_detected else {}),
                },
            )
            stamp_entry = (
                self._stamp_ledger_entry(record, created_at)
                if facet_posteriors and classifier_version
                else None
            )
            commit_remember = getattr(self._b, 'commit_remember', None)
            if callable(commit_remember):
                commit_remember(
                    record,
                    created_event,
                    stamp_entry=stamp_entry,
                )
            else:
                self._b._write_records(records)
                self._b._append_event_unlocked(created_event)
                if stamp_entry is not None:
                    self._append_stamp_ledger_entry(stamp_entry)
            return _remember_output(
                record,
                RememberDisposition.CREATED,
                tuple(degradation_codes),
                return_result=_return_result,
            )

    @staticmethod
    def _stamp_ledger_entry(record: MemoryRecord, created_at) -> dict[str, Any]:
        return {
            'ts': created_at.isoformat(),
            'record_id': record.id,
            'classifier_version': record.classifier_version,
            'tau_version': record.tau_version,
            'posteriors': record.facet_posteriors,
            'content_types': list(record.types),
            'content': record.content,
        }

    def _append_stamp_ledger_entry(self, entry: dict[str, Any]) -> None:
        """Append one classifier-stamp sample to the sealed-banking ledger.

        Every classifier stamp over live traffic is banked — text plus the
        full posterior map plus artifact/τ versions — so future sealed
        evaluation sets can be drawn from real ingest under a frozen judge
        protocol (judges see the text, never the stamps). Append-only JSONL
        next to the records file; failures are swallowed because banking
        must never block a write.
        """
        try:
            encrypted_append = getattr(self._b, 'append_stamp_ledger', None)
            if callable(encrypted_append):
                encrypted_append(entry)
                return
            import json as _json
            from pathlib import Path as _Path
            ledger = _Path(self._store.memory_dir) / 'stamp_ledger.jsonl'
            with open(ledger, 'a', encoding='utf-8') as f:
                f.write(_json.dumps(entry, ensure_ascii=False) + '\n')
        except Exception:  # noqa: BLE001 — banking must never block a write
            pass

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
        with self._store._locked():
            records = self._b._read_records()
            return self._activate_locked(
                records,
                record_id,
                event_type,
                now=now,
                reason=reason,
                coactivated_ids=coactivated_ids,
                metadata=metadata,
                query=query,
            )

    def _activate_locked(
        self,
        records: dict[str, MemoryRecord],
        record_id: str,
        event_type: MemoryEventType,
        *,
        now=None,
        reason: str | None = None,
        coactivated_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        query: str | None = None,
    ) -> MemoryRecord:
        """Apply one activation while the owner already holds the store lock."""
        at = now or utc_now()
        record = records[record_id]
        if record.state not in ACTIVATABLE_STATES or record.state in TERMINAL_STATES:
            self._b._append_event_unlocked(MemoryEvent(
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
            record.confidence = min(
                1.0,
                max(record.confidence, record.confidence + 0.05),
            )
        if event_type == MemoryEventType.CONTRADICTED:
            record.conflict_count += 1
        if coactivated_ids:
            record.linked_memory_ids = sorted(
                set(record.linked_memory_ids).union(coactivated_ids)
            )
        if metadata:
            record.metadata.update(metadata)

        promotion_metadata: dict[str, Any] | None = None
        if (
            event_type in _QUERY_BEARING_EVENT_TYPES
            and record.state == MemoryState.CANDIDATE
            and len(record.distinct_recall_queries)
            >= _PROMOTION_DISTINCT_QUERIES_THRESHOLD
        ):
            record.state = MemoryState.ACTIVE
            promotion_metadata = {
                'state_transition': 'candidate->active',
                'gate': 'distinct_queries',
                'distinct_query_count': len(record.distinct_recall_queries),
            }
        records[record_id] = record
        event_metadata = dict(metadata or {})
        if promotion_metadata:
            event_metadata.update(promotion_metadata)
        event = MemoryEvent(
            record_id=record.id,
            event_type=event_type,
            created_at=at,
            reason=reason,
            delta_strength=delta,
            half_life_multiplier=multiplier,
            coactivated_ids=list(coactivated_ids or []),
            metadata=event_metadata,
        )

        edges: dict[str, MemoryEdge] | None = None
        if coactivated_ids and event_type in {
            MemoryEventType.BRIEF,
            MemoryEventType.USED,
            MemoryEventType.VALIDATED,
        }:
            edges, changed = self._prepare_reinforced_edges_locked(
                records,
                [record.id, *coactivated_ids],
                now=at,
            )
            if not changed:
                # No edge was created or reinforced (e.g. every coactivated id
                # was stale or non-activatable); a non-None edges dict would
                # trigger a byte-identical full edges rewrite downstream.
                edges = None

        commit_activation = getattr(self._b, 'commit_activation', None)
        if callable(commit_activation):
            commit_activation(record, event, edges=edges)
        else:
            self._b._write_records(records)
            self._b._append_event_unlocked(event)
            if edges is not None:
                self._b._write_edges(edges)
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
        with self._store._locked():
            for record_id in unique_ids:
                if record_id not in self._b._read_records():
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

    def update_many(
        self,
        records_to_update: list[MemoryRecord],
        *,
        event_type: MemoryEventType | None = None,
        reason: str | None = None,
    ) -> None:
        for record in records_to_update:
            _validate_record(record)
        with self._store._locked():
            records = self._b._read_records()
            for record in records_to_update:
                records[record.id] = record
            self._b._write_records(records)
            if event_type:
                for record in records_to_update:
                    self._b._append_event_unlocked(MemoryEvent(
                        record_id=record.id,
                        event_type=event_type,
                        created_at=record.updated_at,
                        reason=reason,
                    ))

    def patch_matching_under_lock(
        self,
        *,
        match,
        patch,
        apply: bool,
        event_type: MemoryEventType,
        reason: str,
        now,
    ) -> dict:
        """Atomically re-stamp records matching ``match`` under the store lock.

        Re-reads every record INSIDE the lock and applies ``match`` to the fresh
        copy; for matches, runs ``patch`` (mutating only the intended field) +
        bumps ``updated_at`` + appends ``event_type``. Unlike ``update_many``
        (which overwrites whole records with caller-supplied objects), this never
        clobbers a concurrent writer's update to an unrelated field between the
        scan and the write.
        """
        with self._store._locked():
            records = self._b._read_records()
            matched = [record for record in records.values() if match(record)]
            if apply and matched:
                for record in matched:
                    patch(record)
                    record.updated_at = now
                self._b._write_records(records)
                for record in matched:
                    self._b._append_event_unlocked(MemoryEvent(
                        record_id=record.id,
                        event_type=event_type,
                        created_at=now,
                        reason=reason,
                    ))
        return {'scanned': len(records), 'matched': len(matched), 'applied': apply}
