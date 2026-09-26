"""Lifecycle engine: writes, typed lifecycle events, and stamps.

The Engine operates on a MemoryStore owner for locking and a backend adapter
for file I/O. All locking is acquired via ``store._locked()`` so that tests
can patch ``store._locked`` or ``store._acquire_file_lock_nonblocking``
and have the intercept fire correctly.

Owned-memory lifecycle is event- and deadline-based: every lifecycle-relevant
write appends one typed event and rematerializes the record's derived state
through the single pure derivation in ``memory/lifecycle.py``. There is no
strength, half-life, decay sweep, working-set cap, or budget-driven dormancy.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from daecore.memory.backend_errors import MemoryStoreLockTimeout, MemoryStoreWriteError
from daecore.memory.coordinate_runtime import authored_origin
from daecore.memory.coordinates import (
    primary_content_type as _primary_content_type,
)
from daecore.memory.lifecycle import (
    LIFECYCLE_CREDIT_RANK_MAX,
    OUTCOME_COMMITTED,
    RETURN_RANK_METADATA_KEY,
    TierMode,
    materialize_lifecycle,
)
from daecore.memory.policy import may_earn_lifecycle_events
from daecore.memory.remember import (
    ClassificationState,
    RememberDisposition,
    RememberWriteResult,
)
from daecore.memory.schema import (
    ALTERNATE_PHRASINGS_CAP,
    ALTERNATE_PHRASINGS_KEY,
    MAX_MEMORY_CONTENT_BYTES,
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    ProjectionObligation,
    derive_facet_confidence,
    format_time,
    has_complete_facet_stamp,
    memory_id,
    parse_time,
    utc_now,
    validate_memory_content,
)
from daecore.memory.validation import validate_record as _validate_record

# Write-path classifier. Built once per process on the first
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
# The write classifier follows the active profile's write-classification
# placement: CUDA under the CUDA profile (thread-safe sessions; about 20 ms a
# section against 331 ms on CPU), CPU under DirectML (its worker is
# thread-affine and serialises every caller) and on CPU-only hosts. Inference
# completes before the canonical writer lock is taken, so its latency is
# visible to this remember call but never blocks another store writer. The
# qualified accelerators agree with the CPU reference to 2e-6 in posterior; a
# restamp under the same profile runs the same realization.
_write_classifier = None
_write_classifier_loaded = False
_write_classifier_lock = threading.Lock()


def _get_write_classifier():
    """The process-wide write classifier with its inference session already
    built, or None when classification is unavailable or its build failed.

    Construction is serialized and happens at most once. The ONNX session is
    built eagerly here under the lock (via a throwaway classify), so the
    background drainer that calls this always receives a ready
    session and never first-constructs one itself. A late caller racing the
    startup warmup blocks on the lock until the single build finishes rather
    than starting a second concurrent construction.

    A build failure returns None for the life of the process, leaving memories
    without a classifier stamp. It never blocks a write and never
    re-attempts a doomed native build on every subsequent write.
    """
    global _write_classifier, _write_classifier_loaded
    if _write_classifier_loaded:
        return _write_classifier
    with _write_classifier_lock:
        if _write_classifier_loaded:
            return _write_classifier
        from daecore.inference import classifier as _cc
        from daecore.inference.model.registry import ModelStagingInProgress
        from daecore.inference.providers import write_classifier_providers
        # The role's placement chooses the provider. This singleton is built
        # on the warmup thread and run from the drainer / the public
        # store.remember() API on other threads, which is why only a
        # thread-safe provider is ever placed here: DirectML sessions are
        # thread-affine + device-serialized, so a cross-thread run crashes
        # the GPU (0xc0000374) and a lock cannot fix affinity (empirically:
        # DML here segfaults, CPU and CUDA do not).
        clf = None
        try:
            from daecore.inference.profile import ModelRole

            clf = _cc.load_default(
                providers=write_classifier_providers(),
                role=ModelRole.WRITE_CLASSIFICATION,
            )
            if clf is not None:
                clf.classify('warmup')  # force the ONNX session build here,
                                        # under the lock, on the warming thread
        except ModelStagingInProgress:
            # Another process is staging the bundle: not a failed build, so
            # nothing is cached and the next caller tries again once the
            # staging has finished. The outbox drainer treats this as a
            # store-wide wait that spends no record's attempt budget.
            raise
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


def write_classifier_resident() -> bool:
    """Observe a successfully prepared classifier without starting model work."""
    return _write_classifier_loaded and _write_classifier is not None

if TYPE_CHECKING:
    from daecore.memory.facet_restamp import FacetRestamp
    from daecore.memory.store import MemoryStore

DEFAULT_OVERLOAD_THRESHOLD = 25
DEFAULT_OVERLOAD_WINDOW_HOURS = 1.0

# Soft caps so re-assertion loops cannot bloat per-record metadata: producer
# history is durable but bounded.
_PRODUCER_HISTORY_CAP = 32
# Distinct corroboration origins tracked per record (workspace_id, or an
# unattributed producer origin when no workspace resolves). Capped FIFO so a
# record reinforced from many workspaces cannot bloat; once full, a never-seen
# origin still bumps corroboration_count but its tag may be evicted (count is the durable signal,
# the origin list is a bounded sample).
_CORROBORATION_ORIGINS_CAP = 64


def _apply_facet_restamp(record: MemoryRecord, change: FacetRestamp) -> None:
    """Rewrite exactly the classifier-owned fields of one authoritative record.

    Everything else — content, identity, lifecycle, correction, provenance,
    workspace, evidence — is left untouched. A record that never carried an
    attributable stamp keeps whatever facets it was written with as
    ``declared_types`` provenance before the classifier takes ownership.
    """
    if record.classifier_version is None and not record.declared_types:
        record.declared_types = list(record.content_types)
    else:
        record.declared_types = list(record.declared_types or [])
    record.content_types = list(change.content_types)
    record.facet_posteriors = dict(change.posteriors)
    record.classifier_version = change.classifier_version
    record.tau_version = change.tau_version
    record.facet_confidence = derive_facet_confidence(
        record.content_types,
        record.facet_posteriors,
        record.classifier_version,
        record.tau_version,
    )
    record.content_type = _primary_content_type(record.content_types)


def _facet_restamp_state(record: MemoryRecord) -> tuple[Any, ...]:
    """Every field the classifier re-stamp is allowed to change."""
    return (
        record.content_type,
        tuple(record.content_types),
        tuple(record.declared_types or ()),
        record.facet_confidence,
        dict(record.facet_posteriors or {}),
        record.classifier_version,
        record.tau_version,
    )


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
        """Stored records; the default view is every CURRENT revision.

        Reactive search is lossless across attention states, so dormancy does
        not narrow the default read — only retired correction revisions do.
        ``include_inactive=True`` adds those retired revisions.
        """
        records = list(self._b.read_records().values())
        if include_inactive:
            return records
        return [record for record in records if record.is_current]

    def iter_record_batches(
        self,
        *,
        include_inactive: bool = False,
        batch_size: int = 256,
    ):
        """Yield bounded record windows using the backend's streaming reader."""
        for batch in self._b.iter_record_batches(batch_size=batch_size):
            if not include_inactive:
                batch = [record for record in batch if record.is_current]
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
        if not isinstance(at, datetime) or at.tzinfo is None or at.utcoffset() is None:
            raise ValueError('intake-pressure time must be timezone-aware')
        at = at.astimezone(UTC)
        threshold = max(1, int(threshold))
        window_hours = max(0.01, float(window_hours))
        recent_created = self._b.created_event_count_between(
            at - timedelta(hours=window_hours),
            at,
        )
        projected_count = recent_created + 1
        pressure = max(0.0, (projected_count - threshold) / threshold)
        return {
            'overloaded': pressure > 0,
            'pressure': round(min(1.0, pressure), 4),
            'recent_created': recent_created,
            'projected_created': projected_count,
            'threshold': threshold,
            'window_hours': window_hours,
        }

    # ------------------------------------------------------------------
    # Lifecycle derivation
    # ------------------------------------------------------------------

    def _own_events(
        self,
        record_id: str,
        *,
        extra: list[MemoryEvent] | None = None,
    ) -> list[MemoryEvent]:
        """This revision's own committed events plus any not-yet-committed ones."""
        # Read this subject through its index before selecting the revision.
        events = [
            event
            for event in self._b.subject_events_for_record(record_id)
            if event.record_id == record_id
        ]
        if extra:
            events.extend(extra)
        return events

    def _materialize_lifecycle(
        self,
        record: MemoryRecord,
        *,
        pending_events: list[MemoryEvent],
        now: datetime,
    ) -> MemoryRecord:
        """Recompute and stamp the derived lifecycle state onto ``record``.

        The single derivation path: every lifecycle writer funnels through
        this before committing, so the materialized fields always equal the
        event-derived state at write time.
        """
        materialize_lifecycle(
            record,
            events=self._own_events(record.id, extra=pending_events),
            now=now,
        )
        return record

    def _commit_lifecycle_event(
        self,
        record: MemoryRecord,
        event: MemoryEvent,
        *,
        now: datetime,
        extra_events: list[MemoryEvent] | None = None,
    ) -> MemoryRecord:
        """Materialize the derived state and commit record+event atomically."""
        self._materialize_lifecycle(record, pending_events=[event], now=now)
        record.updated_at = now
        self._b.commit_record_events([record], [event, *(extra_events or [])])
        return record

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def _reinforce_existing_locked(
        self,
        target: MemoryRecord,
        *,
        evidence: dict[str, Any] | None,
        origin: str,
        origin_subtype: str | None,
        created_at,
        exact_duplicate: bool,
        alternate_phrasing: str | None = None,
        workspace_id: str | None = None,
        client: str | None = None,
        model: str | None = None,
        session: str | None = None,
        citations: tuple[Any, ...] = (),
        corpus_resolver: Any | None = None,
    ) -> MemoryRecord:
        """Reinforce an already-stored record instead of inserting a twin.

        The single reinforcement path shared by the exact-id-dup branch (the
        content-only memory_id collapse) and the near-duplicate suppress.
        Both apply identical corroboration and producer-history semantics.
        Duplicate evidence never changes the target's classifier stamp or
        ``facet_confidence``; a later reclassification owns that transition.

        Only the EXACT duplicate is a qualifying reaffirmation: it appends a
        ``REAFFIRMED`` lifecycle event that resets the dormancy timer (and
        thereby reactivates a dormant revision). A near-duplicate suppress
        preserves the incoming wording verbatim as an alternate phrasing
        (``alternate_phrasing=``) and records a non-qualifying ``REINFORCED``
        audit event — similarity is not reaffirmed identity, so it earns no
        lifecycle credit. ``target`` may have an id different from the
        just-computed content id; all writes key off ``target.id``.
        """
        if evidence:
            target.evidence.update(evidence)
        # Corroboration: the content-only id collapses the same insight written
        # across workspaces onto this one record. Count DISTINCT origin
        # workspaces (workspace_id) that have
        # independently written it. Increment only on a genuinely NEW origin — a
        # same-origin re-remember must not bump it. This is an observed signal;
        # it does NOT touch facet confidence and nothing reads it for
        # ranking. This is the canonical live-write attribution rule, so
        # duplicate detection and new-record creation count origins identically.
        # Origin = the workspace the writing request resolved to, threaded in
        # from that request, so a re-remember from repo B is attributed to B
        # while a concurrent write from repo A is attributed to A. A caller
        # with no workspace evidence leaves the origin unattributed rather than
        # inheriting one from elsewhere.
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
            phrasings = list(target.metadata.get(ALTERNATE_PHRASINGS_KEY) or [])
            if alternate_phrasing not in phrasings:
                phrasings.append(alternate_phrasing)
                if len(phrasings) > ALTERNATE_PHRASINGS_CAP:
                    phrasings = phrasings[-ALTERNATE_PHRASINGS_CAP:]
                target.metadata[ALTERNATE_PHRASINGS_KEY] = phrasings
        if citations and not may_earn_lifecycle_events(target):
            from daecore.memory.citations import CitationError

            # Only a current owned revision asserts citations; a superseded
            # one keeps the set it retired with.
            raise CitationError(
                'citation_source_retired',
                f'{target.id} is not a current owned revision, so its citations cannot change',
            )
        if exact_duplicate and may_earn_lifecycle_events(target):
            event = MemoryEvent(
                record_id=target.id,
                event_type=MemoryEventType.REAFFIRMED,
                created_at=created_at,
                reason='duplicate remember reaffirmed existing memory',
                metadata={'client': client, 'model': model, 'session': session},
            )
            extra: list[MemoryEvent] = []
            if citations:
                from daecore.memory.citations import (
                    apply_citation_delta,
                    resolve_citation_entries,
                )

                entries = resolve_citation_entries(
                    citations, source_record=target, store=self._store,
                    corpus_resolver=corpus_resolver, now=created_at,
                )
                extra.append(apply_citation_delta(
                    target, operation='reaffirm', added=entries,
                    client=client, model=model, session=session, now=created_at,
                ))
            return self._commit_lifecycle_event(
                target, event, now=created_at, extra_events=extra,
            )
        event = MemoryEvent(
            record_id=target.id,
            event_type=MemoryEventType.REINFORCED,
            created_at=created_at,
            reason=(
                'near-duplicate remember reinforced existing memory'
                if alternate_phrasing is not None
                else 'duplicate remember reinforced existing memory'
            ),
            metadata={'lifecycle_credit': False, 'client': client, 'model': model, 'session': session},
        )
        target.updated_at = created_at
        self._b.commit_record_events([target], [event])
        return target

    def _near_dup_probe_result(
        self,
        content: str,
    ) -> tuple[str | None, str | None]:
        """Return a projected candidate id and fail-soft degradation code.

        Consults the injected probe (which embeds ``content`` and returns the
        nearest projected memory's ``(record_id, cosine)`` or None). The caller
        invokes this before taking the canonical writer lock, then performs an
        indexed re-fetch under that lock before accepting the candidate.

          * probe raised, returned None, or returned no id      -> None
          * cosine below the configured threshold               -> None
        """
        try:
            hit = self._near_dup_probe(content)
            if not hit:
                return None, None
            # A malformed probe return (non-2-tuple, non-float cosine) must
            # fail soft to INSERT, never raise out of the write path — so the
            # unpack + validation stay INSIDE this guard, not after it.
            matched_id, cosine = hit
            # Keep the id check ahead of the cosine parse: an idless hit must
            # stay a plain no-match, not a parse failure reported as probe
            # unavailability.
            if not matched_id:
                return None, None
            observed = float(cosine)
            if observed < float(self._near_dup_threshold):
                return None, None
        except Exception:  # noqa: BLE001 — a probe error must never block a write
            return None, 'near_duplicate_probe_unavailable'
        return str(matched_id), None

    @contextmanager
    def _remember_write_state(
        self,
        record_id: str,
        candidate_id: str | None,
        *,
        created_at: datetime,
        overload_threshold: int,
        overload_window_hours: float,
    ):
        """Hold the writer lock with one stable creation observation.

        Exact and near-duplicate writes need only point lookups. A genuinely new
        record also needs intake-pressure telemetry, read before the lock.
        The record-only revision token
        ignores projection, delivery, and other unrelated commits. If records
        change between observation and admission, release the lock and retry a
        bounded number of times.
        """
        for _attempt in range(3):
            preflight_existing = self._b.get_record(record_id)
            preflight_matched = (
                self._b.get_record(candidate_id)
                if candidate_id is not None
                else None
            )
            preflight_match_eligible = (
                preflight_matched is not None
                and may_earn_lifecycle_events(preflight_matched)
            )
            creation_token = None
            intake_pressure = None
            if preflight_existing is None and not preflight_match_eligible:
                creation_token = self._b.record_revision()
                intake_pressure = self.intake_pressure(
                    now=created_at,
                    threshold=overload_threshold,
                    window_hours=overload_window_hours,
                )

            with self._store._locked():
                existing = self._b.get_record(record_id)
                matched = (
                    self._b.get_record(candidate_id)
                    if candidate_id is not None
                    else None
                )
                match_eligible = (
                    matched is not None
                    and may_earn_lifecycle_events(matched)
                )
                creation_needed = existing is None and not match_eligible
                if creation_needed and (
                    creation_token is None
                    or creation_token != self._b.record_revision()
                ):
                    continue
                yield existing, matched, intake_pressure
                return
        raise MemoryStoreLockTimeout(
            'memory records changed continuously while preparing a write; retry'
        )

    def remember(
        self,
        content: str,
        *,
        producer_id: str = 'agent',
        content_types: list[str] | None = None,
        evidence: dict[str, Any] | None = None,
        now=None,
        linked_memory_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        content_byte_limit: int | None = None,
        overload_threshold: int = DEFAULT_OVERLOAD_THRESHOLD,
        overload_window_hours: float = DEFAULT_OVERLOAD_WINDOW_HOURS,
        content_type: str | None = None,
        # Classifier stamp provenance. Callers that already classified the
        # content (restoration/import and the index projector round-trip)
        # pass these through; free-form writes get them from the write-path
        # classifier below.
        facet_posteriors: dict[str, float] | None = None,
        classifier_version: str | None = None,
        tau_version: str | None = None,
        declared_types: list[str] | None = None,
        # Origin workspace, resolved at request-handling time from the working
        # directory the request carried and threaded through the WAL (see the
        # remember MCP tool and the CLI verb). None means the caller had no
        # workspace evidence: the record is stored unattributed.
        workspace_id: str | None = None,
        # Write attribution: the MCP client the host declared, the authoring
        # model the caller declared, and the connection episode. Absent
        # evidence stays null; nothing here is inferred from the producer.
        client: str | None = None,
        model: str | None = None,
        session: str | None = None,
        # Citation requests for the authored body, resolved and minted under
        # the writer lock against the record actually committed.
        citations: tuple[Any, ...] = (),
        corpus_resolver: Any | None = None,
        _pending_winner_for: str | None = None,
    ) -> RememberWriteResult:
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
        # classifier is the SOLE source of a written record's
        # content_types. A precomputed stamp (facet_posteriors passed in — the
        # internal re-stamp / index-projector round-trip) is honored verbatim
        # with its paired `content_types`; every other write is classified from
        # the content after it commits, through its durable classification
        # stage. A bare `content_types=` WITHOUT precomputed posteriors is ignored:
        # an agent cannot declare a facet, and the classifier owns the routing.
        # An empty posterior map is treated as absent (→ classify later), never
        # a restamp-pending routed record.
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
            # Free-form write: the record commits with the observation residual
            # and no stamp, and its first classification is a durable stage
            # queued with the record. First classification runs after commit;
            # near-duplicate inference still resolves the final identity here.
            resolved_content_types = ['observation']
        deferred_classification = not facet_posteriors
        # Every new revision starts under automatic lifecycle policy. A rare
        # long-retention override is a separate, audited exact-record action,
        # never a creation-time shortcut.
        tier_mode = TierMode.AUTO
        facet_confidence = derive_facet_confidence(
            resolved_content_types,
            facet_posteriors,
            classifier_version,
            tau_version,
        )

        origin, origin_subtype = authored_origin(producer_id)
        created_at = now or utc_now()
        metadata = dict(metadata or {})
        record_id = memory_id(content)
        if _pending_winner_for is not None:
            from daecore.evidence_identity import EvidenceKind, require_canonical_kind

            require_canonical_kind(_pending_winner_for, EvidenceKind.MEMORY,
                                   operation='pending correction winner')
            if _pending_winner_for == record_id:
                raise ValueError('a pending winner must name another memory')
        candidate_id: str | None = None
        warnings: list[str] = []

        # Keep inference and bounded telemetry reads outside the writer lock.
        # An indexed exact-id read avoids paying near-duplicate inference for a
        # normal reaffirmation. Every decision is revalidated after the lock is
        # acquired, so a concurrent insert, forget, or correction cannot make
        # this optimistic preflight authoritative.
        if (
            _pending_winner_for is None
            and self._near_dup_enabled
            and self._b.get_record(record_id) is None
        ):
            if self._near_dup_enabled and self._near_dup_probe is None:
                warnings.append('near_duplicate_probe_unavailable')
            elif self._near_dup_enabled:
                candidate_id, degradation = self._near_dup_probe_result(content)
                if degradation is not None:
                    warnings.append(degradation)

        with self._remember_write_state(
            record_id,
            candidate_id,
            created_at=created_at,
            overload_threshold=overload_threshold,
            overload_window_hours=overload_window_hours,
        ) as (existing, matched, overload):
            # Admission, inference and lock waits can span another write. Use
            # the actual commit clock, while preserving an explicit test/import
            # timestamp verbatim for the chronological refusal below.
            created_at = now or utc_now()
            write_target = existing if existing is not None else matched
            if write_target is not None and (existing is not None or may_earn_lifecycle_events(write_target)):
                self._b.require_write_time((write_target.id,), created_at)
            if _pending_winner_for is not None:
                # The target may change after tool preflight. Stage only while
                # it can still own this correction, under the same writer lock.
                target = self._b.get_record(_pending_winner_for)
                if target is None or not target.is_current:
                    raise MemoryStoreWriteError(
                        f'pending correction target {_pending_winner_for!r} is no longer current; '
                        'read the target again before retrying'
                    )
                self._b.require_write_time((_pending_winner_for,), created_at)
            if existing:
                inactive_retry_owned = (
                    _pending_winner_for is not None
                    and existing.pending_winner_for == _pending_winner_for
                    and existing.invalid_at is None
                    and existing.superseded_by is None
                )
                if not existing.is_current and not inactive_retry_owned:
                    if existing.pending_winner_for is not None:
                        raise ValueError(
                            f'memory content matches inactive revision {existing.id!r} '
                            'pending for another correction; finish that correction or use different content'
                        )
                    raise ValueError(
                        f'memory content matches inactive revision {existing.id!r}; '
                        'inspect or revert its correction before remembering '
                        'that exact content again'
                    )
                reinforced = self._reinforce_existing_locked(
                    existing,
                    evidence=evidence,
                    origin=origin,
                    origin_subtype=origin_subtype,
                    created_at=created_at,
                    exact_duplicate=True,
                    workspace_id=workspace_id,
                    client=client,
                    model=model,
                    session=session,
                    citations=citations,
                    corpus_resolver=corpus_resolver,
                )
                return RememberWriteResult(
                    record=reinforced,
                    disposition=RememberDisposition.REAFFIRMED,
                    classification=self._classification_state(reinforced),
                    warnings=tuple(warnings),
                )
            # The projected candidate was selected outside the lock. Accept it
            # only after an indexed in-lock re-fetch proves it still exists and
            # is the current owned revision. Dormant current memory still owns
            # its identity, but near-duplicate suppression grants no lifecycle
            # credit and never revives it.
            if matched is not None and may_earn_lifecycle_events(matched):
                if citations:
                    from daecore.memory.citations import NearDuplicateCitationRefusal

                    # The new text would only reinforce a different body; its
                    # citations must not attach there. Refuse before any effect.
                    raise NearDuplicateCitationRefusal(matched.id)
                reinforced = self._reinforce_existing_locked(
                    matched,
                    evidence=evidence,
                    origin=origin,
                    origin_subtype=origin_subtype,
                    created_at=created_at,
                    exact_duplicate=False,
                    alternate_phrasing=content,
                    workspace_id=workspace_id,
                    client=client,
                    model=model,
                    session=session,
                )
                return RememberWriteResult(
                    record=reinforced,
                    disposition=RememberDisposition.NEAR_DUPLICATE,
                    classification=self._classification_state(reinforced),
                    warnings=tuple(warnings),
                )
            if overload is None:
                raise RuntimeError(
                    'new memory admission has no intake-pressure observation'
                )
            # Intake pressure is observational telemetry on the record and its
            # creation event. Storage pressure cannot change tier or attention
            # and cannot hide or delete memory.
            if overload['overloaded']:
                metadata['overload'] = overload
            resolved_content_type = (
                content_type or _primary_content_type(resolved_content_types)
            )
            # Stamp the origin workspace at creation from the writing
            # request's own evidence. NULL when that request resolved to no
            # workspace -- an unattributed memory is honest, an invented one is
            # not. Memory stays all-visible across workspaces either way; this
            # only tags the origin.
            origin_workspace_id = workspace_id
            created_event = MemoryEvent(
                record_id=record_id,
                event_type=MemoryEventType.CREATED,
                created_at=created_at,
                reason='memory created',
                metadata={
                    'content_bytes': len(content.encode('utf-8')),
                    'tier_mode': tier_mode.value,
                    'client': client,
                    'model': model,
                    'session': session,
                    **({'overload': overload} if overload['overloaded'] else {}),
                    # This birth fact survives cancellation. The mutable owner
                    # belongs only on the record; creation did not publish it.
                    **({'created_pending_correction': True} if _pending_winner_for is not None else {}),
                },
            )
            record = MemoryRecord(
                id=record_id,
                content=content,
                origin=origin,
                origin_subtype=origin_subtype,
                content_types=list(resolved_content_types),
                facet_confidence=facet_confidence,
                evidence=dict(evidence or {}),
                created_at=created_at,
                updated_at=created_at,
                linked_memory_ids=list(linked_memory_ids or []),
                metadata=metadata,
                content_type=resolved_content_type,
                pending_winner_for=_pending_winner_for,
                facet_posteriors=dict(facet_posteriors) if facet_posteriors else None,
                classifier_version=classifier_version,
                tau_version=tau_version,
                declared_types=list(declared_types) if declared_types else None,
                workspace_id=origin_workspace_id,
            )
            # Creation is the first qualifying anchor: materialize through the
            # shared helper so a new record's stored state is derived from its
            # own creation event, exactly like every later lifecycle write.
            materialize_lifecycle(
                record, events=[created_event], now=created_at,
            )
            citation_events: list[MemoryEvent] = []
            if citations:
                from daecore.memory.citations import (
                    apply_citation_delta,
                    resolve_citation_entries,
                )

                entries = resolve_citation_entries(
                    citations, source_record=record, store=self._store,
                    corpus_resolver=corpus_resolver, now=created_at,
                )
                citation_events.append(apply_citation_delta(
                    record, operation='create', added=entries,
                    client=client, model=model, session=session, now=created_at,
                ))
            _validate_record(record)
            stamp_entry = (
                self._stamp_ledger_entry(record, created_at)
                if facet_posteriors and classifier_version
                else None
            )
            self._b.commit_remember(
                record,
                created_event,
                stamp_entry=stamp_entry,
                extra_events=citation_events,
                classify=deferred_classification,
            )
            return RememberWriteResult(
                record=record,
                disposition=RememberDisposition.CREATED,
                classification=self._classification_state(record),
                warnings=tuple(warnings),
            )

    def _classification_state(self, record: MemoryRecord) -> ClassificationState:
        from daecore.memory.deferred_classification import classification_state

        return classification_state(record, pending=self._b.has_pending_classification)

    def complete_classification(
        self,
        item: ProjectionObligation,
        stamps: Any | None,
        *,
        now: datetime | None = None,
        worker_backend: Any | None = None,
    ) -> str:
        """Finish one queued classification stage under the writer lock.

        ``stamps`` is the classifier result produced outside the lock, or
        None when no classifier could run: the stage still completes and
        publication still follows, leaving the record for ``reclassify``.
        Fresh canonical state is loaded here; only the classifier-owned
        fields change, and only when the record is still the incarnation and
        content the stage was queued for and carries no complete stamp yet.
        A newer obligation that replaced this stage makes it stale, and a
        stale stage writes nothing. Returns the outcome name.
        """
        from daecore.memory.deferred_classification import ClassificationDeferred
        from daecore.memory.facet_restamp import restamp_from_stamps

        backend = self._b if worker_backend is None else worker_backend
        if backend.store_path != self._b.store_path:
            raise ValueError('classification worker belongs to a different canonical store')
        with self._store._locked():
            at = now or utc_now()
            # A held record is invisible to the reader below; ask first so
            # the stage waits for the hold to lift instead of retiring as
            # missing.
            if backend.is_record_held(item.record_id):
                raise ClassificationDeferred(f'memory {item.record_id} is held; classification waits')
            record = backend.get_record(item.record_id)
            if record is None:
                return 'missing' if backend.commit_classification(item.seq, None, []) else 'stale'
            bound = (
                str(record.incarnation_id) == str(item.incarnation_id)
                and str(record.correction_revision_identity) == str(item.content_revision)
            )
            already = has_complete_facet_stamp(
                record.content_types, record.facet_posteriors,
                record.classifier_version, record.tau_version,
            )
            events: list[MemoryEvent] = []
            stamp_entry = None
            outcome = 'unstamped'
            if already:
                outcome = 'preserved'
            elif stamps is not None and bound:
                backend.require_write_time((record.id,), at)
                change = restamp_from_stamps(record, stamps)
                declared = record.declared_types
                _apply_facet_restamp(record, change)
                # The residual a free-form write commits with is not a caller
                # declaration; only what the caller actually declared survives.
                record.declared_types = list(declared) if declared else None
                _validate_record(record)
                events.append(MemoryEvent(
                    record_id=record.id,
                    event_type=MemoryEventType.CLASSIFIED,
                    created_at=at,
                    reason='first classification',
                    metadata={
                        'classifier_version': record.classifier_version,
                        'tau_version': record.tau_version,
                    },
                ))
                stamp_entry = self._stamp_ledger_entry(record, at)
                outcome = 'stamped'
            if not backend.commit_classification(
                item.seq, record, events, stamp_entry=stamp_entry,
            ):
                return 'stale'
            return outcome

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

    # ------------------------------------------------------------------
    # Exact-record lifecycle recovery
    # ------------------------------------------------------------------

    def set_tier_mode(
        self,
        record_id: str,
        mode: TierMode | str,
        *,
        now=None,
        reason: str | None = None,
    ) -> MemoryRecord:
        """Change one exact current owned revision's tier mode, audited.

        ``auto`` removes a pin and immediately recomputes the effective tier
        from retained qualifying evidence. Changing tier never revives a
        dormant revision — the derivation latches dormancy across the change.
        """
        mode = TierMode(mode)
        with self._store._locked():
            at = now or utc_now()
            record = self._b.get_record(record_id)
            if record is None:
                raise ValueError(f'memory {record_id!r} does not exist')
            if not may_earn_lifecycle_events(record):
                raise ValueError(
                    f'memory {record_id!r} is not an exact current owned '
                    'revision; tier applies only to owned memory'
                )
            self._b.require_write_time((record_id,), at)
            before_materialization = record.to_dict()
            self._materialize_lifecycle(record, pending_events=[], now=at)
            if record.tier_mode is mode:
                if record.to_dict() != before_materialization:
                    # Refreshing a derived projection is not a new action.
                    self._b.commit_lifecycle_state(record)
                return record
            event = MemoryEvent(
                record_id=record.id,
                event_type=MemoryEventType.TIER_MODE_CHANGED,
                created_at=at,
                reason=reason or f'tier mode set to {mode.value}',
                metadata={
                    'tier_mode': mode.value,
                    'previous_tier_mode': (
                        record.tier_mode.value if record.tier_mode else None
                    ),
                },
            )
            self._materialize_lifecycle(record, pending_events=[event], now=at)
            record.updated_at = at
            self._b.commit_lifecycle_state(record, event)
            return record

    def record_return(
        self,
        *,
        response_id: str,
        occurrence: dict[str, Any],
        links: list[dict[str, Any]],
        withdrawn_source_ids: set[str] | None = None,
        now=None,
    ) -> dict[str, Any]:
        """Commit one completed response write as a single store transaction.

        The response id, encrypted occurrence, result
        links, qualifying ``RETURNED`` events, and the rematerialized
        records — lands together or not at all. Committing the evidence in
        one transaction and the lifecycle credit in another would let a
        crash leave a record credited for a delivery the store cannot
        produce, or an occurrence whose credit never landed.

        A link earns credit only when it names an exact owned CURRENT
        revision at commit time, the selector marked it confident, and its final rank is within
        ``LIFECYCLE_CREDIT_RANK_MAX``. Anything else — a source projection,
        a retired revision, a mirrored record, a rank past the cut — is
        recorded as delivered evidence with ``lifecycle_credit`` false.
        Credit is lost, never redirected.

        Returns ``{'outcome': 'committed'|'duplicate', 'credited': [...],
        'links': [...]}``; ``duplicate`` means this response was already recorded
        and the earlier commit stands untouched.
        """
        at = now or utc_now()
        delivered_at = parse_time(occurrence['created_at'])
        withdrawn_ids = set(withdrawn_source_ids or ())
        seen_withdrawn_ids: set[str] = set()
        from daecore.evidence_identity import EvidenceKind, parse_canonical
        from daecore.sync.consent import imported_record_is_eligible

        with self._store._locked(timeout_seconds=0.25):
            consent = None
            # Revalidate every selected memory incarnation with point reads.
            # Erasure or consent changes must not recreate withdrawn links.
            retained_links: list[dict[str, Any]] = []
            events: list[MemoryEvent] = []
            updated: list[MemoryRecord] = []
            credited_ids: list[str] = []
            for expected_rank, link in enumerate(links, start=1):
                memory_id = str(link['memory_id'])
                raw_rank = link.get('final_rank')
                # The issuer numbers links contiguously in delivered order.
                # Requiring that exact shape prevents ``True`` (an ``int``
                # subclass) or a duplicated/out-of-order rank from making the
                # response ledger claim credit the lifecycle derivation
                # correctly refuses.
                if type(raw_rank) is not int or raw_rank != expected_rank:
                    raise ValueError(
                        'delivery links must carry contiguous positive integer ranks'
                    )
                final_rank = raw_rank
                if memory_id in withdrawn_ids:
                    if str(link.get('kind')) != 'source_projection':
                        raise ValueError(
                            'only withdrawn source projections may be omitted '
                            'from response history'
                        )
                    seen_withdrawn_ids.add(memory_id)
                    continue
                revision_identity = str(
                    link.get('revision_identity') or ''
                ).strip()
                evidence_kind = parse_canonical(memory_id).kind
                record = None
                if evidence_kind in (EvidenceKind.MEMORY, EvidenceKind.IMPORTED):
                    record = self._b.get_record(memory_id)
                    if record is None or record.incarnation_id != link.get('incarnation_id'):
                        continue
                    if evidence_kind is EvidenceKind.IMPORTED:
                        if consent is None:
                            from daecore.memory.native_import import consent_state

                            consent = consent_state()
                        if not imported_record_is_eligible(record, consent):
                            continue
                could_earn = (
                    link.get('lifecycle_credit') is True
                    and str(link.get('kind')) == 'owned_memory'
                    and final_rank <= LIFECYCLE_CREDIT_RANK_MAX
                    and bool(revision_identity)
                )
                # Only top-five owned links need lifecycle event history.
                earns = (
                    could_earn
                    and record is not None
                    and may_earn_lifecycle_events(record)
                    # A revision identity captured at delivery must still be
                    # the identity in the store; otherwise the excerpt the
                    # caller saw is not the text this record now holds.
                    and revision_identity == record.correction_revision_identity
                )
                history = None
                if earns:
                    from daecore.memory.lifecycle import derive_lifecycle, return_credit_due

                    history = self._own_events(record.id)
                    current = derive_lifecycle(created_at=record.created_at, events=history, now=at)
                    earns = return_credit_due(current.last_credited_at, at)
                retained_links.append({**link, 'lifecycle_credit': bool(earns)})
                if not earns:
                    continue
                assert record is not None
                event = MemoryEvent(
                    record_id=record.id,
                    event_type=MemoryEventType.RETURNED,
                    created_at=delivered_at,
                    reason='recall response written',
                    metadata={
                        'response_id': response_id,
                        'incarnation_id': record.incarnation_id,
                        'occurrence_id': str(occurrence['occurrence_id']),
                        # `final_rank` is the link TABLE's column; the event
                        # metadata key the credit derivation reads is `rank`.
                        RETURN_RANK_METADATA_KEY: final_rank,
                        'score_kind': link.get('score_kind'),
                    },
                )
                materialize_lifecycle(record, events=[*history, event], now=at)
                record.updated_at = event.created_at
                events.append(event)
                updated.append(record)
                credited_ids.append(record.id)
            unknown_withdrawn_ids = withdrawn_ids - seen_withdrawn_ids
            if unknown_withdrawn_ids:
                raise ValueError(
                    'withdrawn source identities must name links in this response'
                )
            outcome = self._b.commit_return(
                response_id=response_id,
                committed_at=format_time(at),
                occurrence=occurrence,
                links=retained_links,
                records=updated,
                events=events,
            )
        return {
            'outcome': outcome,
            'credited': credited_ids if outcome == OUTCOME_COMMITTED else [],
            'links': retained_links,
        }

    def apply_facet_restamps(
        self,
        changes: list[FacetRestamp],
        *,
        now: datetime,
    ) -> int:
        """Commit one bulk classifier re-stamp as a single store transaction.

        Classification already happened outside the lock. Here the engine
        re-reads each authoritative record under the writer lock, rewrites
        only the classifier-owned fields plus ``updated_at``, validates the
        result, and commits every changed record with exactly one
        ``RESTAMPED`` event and one coalesced projection obligation apiece.

        A re-stamp is semantic evidence, not lifecycle evidence: ``RESTAMPED``
        is not a qualifying event, so the derived lifecycle state is
        deliberately NOT rematerialized. Tier mode, deadlines, dormancy basis,
        and attention carry through untouched, which is what makes an explicit
        tier pin re-stamp-safe.

        The surrounding offline fence keeps record content stable between
        classification and commit. The classified content digest makes that
        guarantee structural for every caller: a changed record refuses the
        whole batch. The in-lock re-read separately preserves every
        non-classifier field from the authoritative record. A missing or held
        requested record likewise refuses the batch rather than publishing a
        classifier anchor over silently skipped state. Records whose complete
        classifier state already matches are processed but not rewritten,
        re-evented, or re-projected.
        """
        by_id: dict[str, FacetRestamp] = {}
        for change in changes:
            if change.record_id in by_id:
                raise ValueError(
                    f'duplicate re-stamp for memory {change.record_id!r}'
                )
            by_id[change.record_id] = change
        if not by_id:
            return 0
        with self._store._locked():
            restamped: list[MemoryRecord] = []
            events: list[MemoryEvent] = []
            for record_id, change in by_id.items():
                record = self._b.get_record(record_id)
                if record is None:
                    raise ValueError(
                        f'memory {record_id!r} became unavailable during re-stamp'
                    )
                if not change.matches_content(record.content):
                    raise ValueError(
                        f'memory {record_id!r} content changed after classification'
                    )
                before = _facet_restamp_state(record)
                _apply_facet_restamp(record, change)
                if _facet_restamp_state(record) == before:
                    continue
                record.updated_at = now
                _validate_record(record)
                restamped.append(record)
                events.append(MemoryEvent(
                    record_id=record.id,
                    event_type=MemoryEventType.RESTAMPED,
                    created_at=now,
                    reason='classifier re-stamp',
                ))
            if not restamped:
                return 0
            self._b.commit_record_events(restamped, events)
        return len(restamped)

    def update_citations(
        self,
        record_id: str,
        *,
        citations_revision: str,
        add: tuple[Any, ...],
        remove: tuple[str, ...],
        corpus_resolver: Any | None,
        client: str | None,
        model: str | None,
        session: str | None,
        now=None,
    ) -> dict[str, Any]:
        """Change one current owned memory's citation set under its revision token.

        Everything is validated under the writer lock against the fresh
        record: ownership, currency, the token, every target and quote, and
        the add/remove sets. A stale token conflicts unless the retained
        events prove this exact delta already applied from that token and
        nothing changed since, in which case the earlier result is returned
        without a new event. The
        body, creator, classifier stamp, ``updated_at`` and lifecycle stay
        untouched; only the citation set, its token and its event change.
        """
        from daecore.evidence_identity import (
            EvidenceIdentityError,
            EvidenceKind,
            require_kind,
            resolve,
        )
        from daecore.memory.citations import (
            CitationError,
            CitationRevisionConflict,
            already_applied,
            apply_citation_delta,
            citation_deltas_from,
            citations_revision_for,
            resolve_citation_entries,
        )

        with self._store._locked():
            at = now or utc_now()
            record = self._b.get_record(record_id)
            if record is None or not record.is_current or not record.is_owned:
                raise CitationError(
                    'citation_source_unavailable',
                    f'{record_id} is not a current owned memory; only current owned bodies edit citations',
                )
            removed = list(dict.fromkeys(remove))
            if not add and not removed:
                raise CitationError('empty_request', 'update_citations needs at least one addition or removal')
            # Comparing the token is local, while resolving targets reads the
            # corpus index under the writer lock. A token that advanced
            # nothing can never prove a lost response applied, so it
            # conflicts before any of that work happens.
            current = citations_revision_for(record)
            stale = citations_revision != current
            stale_message = (f'citations_revision {citations_revision} is stale; '
                             f'inspect {record.id} for the current token and retry')
            deltas = (citation_deltas_from(self._own_events(record.id), previous_revision=citations_revision)
                      if stale else [])
            if stale and not deltas:
                raise CitationRevisionConflict(stale_message)
            # A fresh edit names active citations. A retry names the removals
            # recorded for its old token, even though those edges are no longer
            # active. The exact-delta proof below still requires the current
            # head, so later edits cannot be overwritten or reported as applied.
            candidates = ([edge for event in deltas for edge in (event.metadata or {}).get('removed', ())]
                          if stale else [entry['edge_id'] for entry in record.citations])
            resolved = []
            for edge in removed:
                try:
                    parsed = require_kind(edge, EvidenceKind.EDGE, operation='update_citations')
                    resolved.append(parsed.text if parsed.is_canonical else resolve(
                        parsed.text, candidates, operation='update_citations',
                    ))
                except EvidenceIdentityError as exc:
                    if stale:
                        raise CitationRevisionConflict(stale_message) from exc
                    raise CitationError('invalid_citation', str(exc)) from exc
            removed = list(dict.fromkeys(resolved))
            entries = resolve_citation_entries(
                add, source_record=record, store=self._store, corpus_resolver=corpus_resolver, now=at,
            )
            if stale:
                proven = already_applied(
                    deltas, added_entries=entries, current_entries=record.citations, removed=removed,
                )
                # A lost response is proven applied only while the delta it
                # produced is still the head of the chain. A proof naming a
                # superseded token would report a change as in force after a
                # later edit moved or reverted it, and hand back a token the
                # next write refuses.
                if proven is not None and proven == current:
                    return {'outcome': 'already_applied', 'revision': proven, 'added': [], 'removed': [], 'reasserted': []}
                raise CitationRevisionConflict(stale_message)
            self._b.require_write_time([record.id], at)
            event = apply_citation_delta(
                record, operation='update', added=entries, removed=removed,
                client=client, model=model, session=session, now=at,
            )
            _validate_record(record)
            self._b.commit_correction([record], [event], enqueue_projection=False)
            metadata = event.metadata
            return {
                'outcome': 'updated', 'revision': metadata['revision'],
                'added': [entry['edge_id'] for entry in metadata['added']
                          if entry['edge_id'] not in metadata['reasserted']],
                'removed': list(metadata['removed']), 'reasserted': list(metadata['reasserted']),
            }
