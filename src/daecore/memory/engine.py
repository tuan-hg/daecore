"""Lifecycle engine: visibility, attention, scoring, stamps, and edges.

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

from daecore.memory.coordinate_runtime import (
    AttentionEvent,
    apply_attention_event,
    apply_strength_event,
    stamp_origin,
)
from daecore.memory.coordinates import (
    Attention,
)
from daecore.memory.coordinates import (
    CodeAnchor as _CodeAnchor,
)
from daecore.memory.coordinates import (
    primary_content_type as _primary_content_type,
)
from daecore.memory.decay import current_strength
from daecore.memory.policy import clamp_half_life, is_activatable
from daecore.memory.schema import (
    MAX_MEMORY_CONTENT_BYTES,
    TIER_DEFAULT_HALF_LIFE_HOURS,
    TIER_DEFAULT_STRENGTH,
    MemoryEdge,
    MemoryEdgeType,
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    MemoryTier,
    derive_facet_confidence,
    memory_edge_id,
    memory_id,
    normalize_query,
    tier_for_content_types,
    utc_now,
    validate_memory_content,
)
from daecore.memory.validation import validate_record as _validate_record
from daecore.memory.zone import derive_zone as _derive_zone
from daecore.observability import near_dup_shadow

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
# the active-workspace pointer for direct callers) from "caller supplied an explicit origin, possibly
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

# Event types that record delivery/query telemetry. Delivery is deliberately
# not an attention-promotion signal in the current policy.
_QUERY_BEARING_EVENT_TYPES = frozenset({
    MemoryEventType.RECALLED,
    MemoryEventType.BRIEF,
    MemoryEventType.USED,
    MemoryEventType.VALIDATED,
    MemoryEventType.SYNTHESIZED,
})

ACTIVATION_PROFILES: dict[MemoryEventType, tuple[float, float]] = {
    MemoryEventType.RECALLED: (0.0, 1.0),
    MemoryEventType.BRIEF: (0.0, 1.0),
    MemoryEventType.USED: (0.0, 1.0),
    MemoryEventType.VALIDATED: (0.0, 1.0),
    MemoryEventType.CONTRADICTED: (-0.20, 0.92),
    MemoryEventType.SYNTHESIZED: (0.0, 1.0),
    MemoryEventType.STRENGTH_DECAYED: (0.0, 1.0),
    MemoryEventType.DORMANCY: (0.0, 1.0),
    MemoryEventType.RESOLVED: (0.0, 1.0),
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
        return [
            record for record in records
            if record.is_current and record.attention is not Attention.DORMANT
        ]

    def iter_record_batches(
        self,
        *,
        include_inactive: bool = False,
        batch_size: int = 256,
    ):
        """Yield bounded record windows using the backend's streaming reader."""
        for batch in self._b.iter_record_batches(batch_size=batch_size):
            if not include_inactive:
                batch = [
                    record for record in batch
                    if record.is_current
                    and record.attention is not Attention.DORMANT
                ]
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
            and is_activatable(record)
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
        origin: str,
        origin_subtype: str | None,
        created_at,
        reason: str,
        alternate_phrasing: str | None = None,
        workspace_id=_WORKSPACE_UNSET,
    ) -> MemoryRecord:
        """Reinforce an already-stored record instead of inserting a twin.

        The single reinforcement path shared by the exact-id-dup branch (the
        content-only memory_id collapse) and the near-duplicate suppress.
        Both apply identical corroboration and producer-history semantics.
        Duplicate evidence never changes the target's classifier stamp or
        ``facet_confidence``; a later reclassification owns that transition.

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
        # it does NOT touch facet confidence and nothing reads it for
        # ranking yet. This is the canonical live-write attribution rule, so
        # duplicate detection and new-record creation count origins identically.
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
        history = list(target.metadata.get('producer_history', []))
        history.append({
            'origin': origin,
            'origin_subtype': origin_subtype,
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
    ) -> tuple[MemoryRecord | None, str | None, float | None]:
        """Return a near-duplicate record, a fail-soft degradation code, and the
        observed cosine.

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

        The cosine is reported even when the guards release the write, so
        threshold calibration can read the near-miss distribution and the
        supra-threshold releases instead of only the suppressions. It is None
        exactly when no comparable cosine existed.
        """
        try:
            hit = self._near_dup_probe(content)
            if not hit:
                return None, None, None
            # A malformed probe return (non-2-tuple, non-float cosine) must
            # fail soft to INSERT, never raise out of the write path — so the
            # unpack + validation stay INSIDE this guard, not after it.
            matched_id, cosine = hit
            # Keep the id check ahead of the cosine parse: an idless hit must
            # stay a plain no-match, not a parse failure reported as probe
            # unavailability.
            if not matched_id:
                return None, None, None
            observed = float(cosine)
            if observed < float(self._near_dup_threshold):
                return None, None, observed
        except Exception:  # noqa: BLE001 — a probe error must never block a write
            return None, 'near_duplicate_probe_unavailable', None
        target = records.get(matched_id)
        if target is None:
            return None, None, observed
        if not is_activatable(target):
            return None, None, observed
        return target, None, observed

    def remember(
        self,
        content: str,
        *,
        tier: MemoryTier | str | None = None,
        producer_kind: str = 'agent_write',
        producer_id: str = 'agent',
        content_types: list[str] | None = None,
        tags: list[str] | None = None,
        evidence: dict[str, Any] | None = None,
        now=None,
        attention: Attention | str = Attention.CANDIDATE,
        linked_memory_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        content_byte_limit: int | None = None,
        overload_threshold: int = DEFAULT_OVERLOAD_THRESHOLD,
        overload_window_hours: float = DEFAULT_OVERLOAD_WINDOW_HOURS,
        scanner_flagged: bool = False,
        scanner_unavailable: bool = False,
        content_type: str | None = None,
        zone: str | None = None,
        code_anchors: list[dict[str, Any]] | None = None,
        valid_at=None,
        invalid_at=None,
        observed_at=None,
        superseded_at=None,
        # Classifier stamp provenance. Callers that already classified the
        # content (restoration/import and the index projector round-trip)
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
        _defer_visibility: bool = False,
        _return_result: bool = False,
    ) -> MemoryRecord | RememberWriteResult:
        # A caller-supplied limit may only NARROW the global ceiling: it is a
        # test seam, never a way to widen the safety bound.
        content = validate_memory_content(
            content,
            (
                MAX_MEMORY_CONTENT_BYTES
                if content_byte_limit is None
                else min(MAX_MEMORY_CONTENT_BYTES, content_byte_limit)
            ),
        )
        # Classify-only write policy: the
        # comprehension classifier is the SOLE source of a written record's
        # content_types. A precomputed stamp (facet_posteriors passed in — the
        # internal re-stamp / index-projector round-trip) is honored verbatim
        # with its paired `content_types`; every other write is classified from
        # the content. A bare `content_types=` WITHOUT precomputed posteriors is ignored:
        # an agent cannot declare a facet, and the classifier owns the routing.
        # An empty posterior map is treated as absent (→ classify), never a
        # restamp-pending routed record.
        if facet_posteriors:
            resolved_content_types = (
                list(content_types) if content_types else ['observation']
            )
        else:
            # A caller-provided facet set without a classifier stamp never
            # routes, but it is provenance. Preserve it in declared_types unless
            # the caller supplied that provenance explicitly.
            if content_types and not declared_types:
                declared_types = list(content_types)
            # Free-form write: classify. Fail-soft — an unconfigured or failing
            # classifier degrades to the observation residual, never blocks
            # the write.
            resolved_content_types = ['observation']
            clf = _get_write_classifier()
            if clf is not None:
                try:
                    stamps = clf.classify(content)
                    resolved_content_types = list(stamps.content_types)
                    facet_posteriors = stamps.posteriors
                    classifier_version = stamps.classifier_version
                    tau_version = stamps.tau_version
                except Exception:  # noqa: BLE001 — classify must never block a write
                    resolved_content_types = ['observation']
        # Auto-tier from content types when caller didn't pin one. Explicit `tier=`
        # always wins. Single source of truth for the mapping is
        # schema.tier_for_content_types — recall-side composers may need the same
        # rule to surface tier-aware bundles.
        if tier is None:
            tier = tier_for_content_types(resolved_content_types)
        facet_confidence = derive_facet_confidence(
            resolved_content_types,
            facet_posteriors,
            classifier_version,
            tau_version,
        )

        tier = MemoryTier(tier)
        attention = Attention(attention)
        origin, origin_subtype = stamp_origin(
            producer_kind,
            producer=producer_id,
        )
        created_at = now or utc_now()
        metadata = dict(metadata or {})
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
        # Capture context first, store lock second: context managers exit in
        # reverse order, so the fsync'd shadow append always runs with the store
        # lock already released. Swapping them would move a disk write into the
        # write path's critical section.
        with near_dup_shadow.capture_scope() as shadow, self._store._locked():
            records = self._b._read_records()
            existing = records.get(record_id)
            if existing:
                reinforced = self._reinforce_existing_locked(
                    records,
                    existing,
                    tags=tags,
                    evidence=evidence,
                    origin=origin,
                    origin_subtype=origin_subtype,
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
            # Shadow capture observes only decisions the armed gate actually
            # made. A missing probe or a probe error means the bar never judged
            # this write, so it belongs in neither the suppressed sample nor the
            # accepted denominator.
            gate_evaluated = False
            nearest_cosine: float | None = None
            if self._near_dup_enabled and self._near_dup_probe is None:
                degradation_codes.append('near_duplicate_probe_unavailable')
            elif self._near_dup_enabled:
                matched, degradation, nearest_cosine = self._near_dup_match(
                    content, records,
                )
                if degradation is not None:
                    degradation_codes.append(degradation)
                gate_evaluated = degradation is None
                if matched is not None:
                    reinforced = self._reinforce_existing_locked(
                        records,
                        matched,
                        tags=tags,
                        evidence=evidence,
                        origin=origin,
                        origin_subtype=origin_subtype,
                        created_at=created_at,
                        reason='near-duplicate remember reinforced existing memory',
                        alternate_phrasing=content,
                        workspace_id=workspace_id,
                    )
                    # Same origin rule the reinforce path applies, resolved here
                    # so the evidence row carries the write's own attribution
                    # rather than whichever workspace the pointer last rested on.
                    if workspace_id is _WORKSPACE_UNSET:
                        from daecore.workspace.registry import (
                            resolve_active_workspace,
                        )
                        shadow_origin = resolve_active_workspace()
                    else:
                        shadow_origin = workspace_id
                    shadow['event'] = near_dup_shadow.suppressed_event(
                        candidate_content=content,
                        candidate_record_id=record_id,
                        matched_record_id=matched.id,
                        matched_content=matched.content,
                        cosine=nearest_cosine,
                        threshold=self._near_dup_threshold,
                        producer_kind=producer_kind,
                        producer_id=producer_id,
                        workspace_id=shadow_origin,
                        now=created_at,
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
                # discrete tier label keeps governing display and dormancy
                # thresholds; decay consumes this continuous value.
                soft = max(facet_posteriors.values(), default=0.0)
                half_life = max(
                    TIER_DEFAULT_HALF_LIFE_HOURS[MemoryTier.SHORT],
                    soft * TIER_DEFAULT_HALF_LIFE_HOURS[MemoryTier.LONG],
                )
            if overload['overloaded']:
                pressure = overload['pressure']
                metadata['overload'] = overload
                attention = Attention.CANDIDATE
                strength = TIER_DEFAULT_STRENGTH[tier] * max(0.25, 1.0 - (0.75 * pressure))
                base_for_overload = half_life if half_life is not None else TIER_DEFAULT_HALF_LIFE_HOURS[tier]
                half_life = base_for_overload * max(0.10, 1.0 - (0.85 * pressure))
            resolved_content_type = (
                content_type or _primary_content_type(resolved_content_types)
            )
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
            # metadata in the encrypted store, so it survives daemon restarts.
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
                attention=attention,
                origin=origin,
                origin_subtype=origin_subtype,
                content_types=list(resolved_content_types),
                facet_confidence=facet_confidence,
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
                zone=resolved_zone,
                code_anchors=resolved_code_anchors,
                valid_at=valid_at,
                invalid_at=(created_at if _defer_visibility else invalid_at),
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
                    **({'overload': overload} if overload['overloaded'] else {}),
                    **({'bi_temporal_skew_detected': True} if skew_detected else {}),
                },
            )
            stamp_entry = (
                self._stamp_ledger_entry(record, created_at)
                if facet_posteriors and classifier_version
                else None
            )
            self._b.commit_remember(
                record,
                created_event,
                stamp_entry=stamp_entry,
            )
            if gate_evaluated:
                # The eligible accepted population: writes the same armed gate
                # judged and released. Content-free — this is the denominator a
                # rejection rate needs, not a labeling sample.
                shadow['event'] = near_dup_shadow.accepted_event(
                    content=content,
                    record_id=record.id,
                    nearest_cosine=nearest_cosine,
                    threshold=self._near_dup_threshold,
                    producer_kind=producer_kind,
                    producer_id=producer_id,
                    workspace_id=origin_workspace_id,
                    now=created_at,
                )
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
            'content_types': list(record.content_types),
            'content': record.content,
        }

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
        operator_attributed: bool = False,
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
                operator_attributed=operator_attributed,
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
        operator_attributed: bool = False,
    ) -> MemoryRecord:
        """Apply one activation while the owner already holds the store lock."""
        at = now or utc_now()
        record = records[record_id]
        if not is_activatable(record):
            self._b._append_event_unlocked(MemoryEvent(
                record_id=record.id,
                event_type=MemoryEventType.BLOCKED,
                created_at=at,
                reason=reason or 'activation blocked for non-current or dormant memory',
                metadata={
                    'requested_event_type': event_type.value,
                    'attention': record.attention.value,
                    'is_current': record.is_current,
                    **dict(metadata or {}),
                },
            ))
            return record

        if (
            event_type in {MemoryEventType.USED, MemoryEventType.VALIDATED}
            and not operator_attributed
        ):
            raise ValueError(
                f'{event_type.value} activation requires explicit operator attribution'
            )

        delta, multiplier = ACTIVATION_PROFILES.get(event_type, (0.0, 1.0))
        record.strength = current_strength(record, now=at)
        if event_type in {MemoryEventType.USED, MemoryEventType.VALIDATED}:
            strength_transition = apply_strength_event(
                strength=record.strength,
                facet_confidence=record.facet_confidence,
                event_type=(
                    'operator_validated'
                    if event_type is MemoryEventType.VALIDATED
                    else 'operator_used'
                ),
                operator_attributed=operator_attributed,
            )
            delta = strength_transition.strength - record.strength
            record.strength = strength_transition.strength
            record.facet_confidence = strength_transition.facet_confidence
        else:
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
        if event_type in {MemoryEventType.USED, MemoryEventType.VALIDATED}:
            record.successful_use_count += 1
        if event_type == MemoryEventType.VALIDATED:
            record.validated_use_count += 1
        if event_type == MemoryEventType.CONTRADICTED:
            record.conflict_count += 1
        if coactivated_ids:
            record.linked_memory_ids = sorted(
                set(record.linked_memory_ids).union(coactivated_ids)
            )
        if metadata:
            record.metadata.update(metadata)

        attention_metadata: dict[str, Any] = {}
        if event_type in {MemoryEventType.RECALLED, MemoryEventType.BRIEF}:
            transition = apply_attention_event(
                record.attention.value,
                AttentionEvent(
                    event_type=(
                        'delivered_recall'
                        if event_type is MemoryEventType.RECALLED
                        else 'delivered_brief'
                    ),
                    created_at=at,
                ),
            )
            attention_metadata['attention_credit'] = transition.no_credit_reason
        elif event_type is MemoryEventType.VALIDATED:
            transition = apply_attention_event(
                record.attention.value,
                AttentionEvent(
                    event_type='operator_established',
                    created_at=at,
                    operator_authorized=True,
                ),
            )
            if transition.changed:
                attention_metadata['attention_transition'] = (
                    f'{record.attention.value}->{transition.attention}'
                )
                record.attention = Attention(transition.attention)
        records[record_id] = record
        event_metadata = dict(metadata or {})
        event_metadata.update(attention_metadata)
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
