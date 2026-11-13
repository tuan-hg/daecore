"""Memory writes and their typed lifecycle events.

The writer operates on a MemoryStore owner for locking and a database adapter
for file I/O. All locking is acquired via ``store._locked()`` so that tests
can patch ``store._locked`` or ``store._acquire_file_lock_nonblocking``
and have the intercept fire correctly.

Owned-memory lifecycle is event- and deadline-based: every lifecycle-relevant
write appends one typed event and rematerializes the record's derived state
through the single pure derivation in ``memory/records/lifecycle.py``. There is no
strength, half-life, decay sweep, working-set cap, or budget-driven dormancy.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from typing import TYPE_CHECKING, Any

from daecore import exception_text
from daecore.evidence_identity import EvidenceKind, parse_canonical, require_canonical_kind
from daecore.memory.citation_resolution import cite_record
from daecore.memory.correction_errors import CorrectionTargetChangedError
from daecore.memory.policy import may_earn_lifecycle_events
from daecore.memory.records.authorship import UNATTRIBUTED, MemoryAuthor, reaffirm_provenance
from daecore.memory.records.citations import CitationError
from daecore.memory.records.contracts import (
    MAX_MEMORY_CONTENT_BYTES,
    MemoryEventType,
    memory_id,
)
from daecore.memory.records.lifecycle import (
    LIFECYCLE_CREDIT_RANK_MAX,
    OUTCOME_COMMITTED,
    RETURN_RANK_METADATA_KEY,
    TierMode,
    derive_lifecycle,
    materialize_lifecycle,
    return_credit_due,
)
from daecore.memory.records.origin_rights import authored_origin
from daecore.memory.records.remember import (
    RememberDisposition,
    RememberWriteResult,
)
from daecore.memory.records.revisions import ObservedMemory
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
    format_time,
    parse_time,
    utc_now,
    validate_memory_content,
)
from daecore.memory.records.validation import validate_record as _validate_record

if TYPE_CHECKING:
    from daecore.memory.store import MemoryStore

logger = logging.getLogger(__name__)

# A new memory's reply lists its closest current memories as candidates to
# compare. Calibrated 2026-10-15 on 54 known pairs (a replacement or a fix note
# beside the memory it updates): 49 ranked in the top three, and every one that
# did scored at least 0.44, while unrelated memories scored 0.27 at the median.
# The floor drops only clearly unrelated neighbors; a topically dense store
# leaves near-topic ones, which the agent judges.
NEIGHBORS_SHOWN = 3
NEIGHBOR_MIN_COSINE = 0.40
# The probe returns more than it shows: the index can still hold memories that
# are held, retired or forgotten, which the writer leaves out.
NEIGHBOR_CANDIDATES = 8

_Neighbors = tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class _RememberRequest:
    """One ``remember`` call, as each step of the write reads it."""

    content: str
    record_id: str
    author: MemoryAuthor
    origin: str
    origin_subtype: str
    evidence: dict[str, Any] | None
    linked_memory_ids: list[str] | None
    metadata: dict[str, Any]
    citations: tuple[Any, ...]
    corpus_resolver: Any | None
    pending_winner_for: str | None


def _retired_wording_error(database: Any, record_id: str) -> Exception:
    """The refusal for exact wording that is retired, naming the caller's way forward."""
    from daecore.memory.canonical.errors import MemoryRetiredError
    from daecore.memory.correction_state import review_retirement

    state = review_retirement(database, record_id).facts
    detail = f'memory content matches inactive revision {record_id!r}, which is retired.'
    if replacement := state.get('current_id'):
        detail += f' Current replacement: {replacement}. Supersede or merge that replacement explicitly.'
    if correction := state.get('correction_id'):
        detail += f" Retirement {correction}: {state.get('reason') or 'No retained reason.'}"
        detail += ' Revert that correction only if it was accidental.'
    if state.get('retirement_revision') is not None:
        detail += ' To deliberately adopt this wording again, review the retirement and supply readopt with its token and a new reason.'
    elif replacement is None:
        detail += ' The replacement path cannot establish safe readoption; inspect its history.'
    return MemoryRetiredError(detail + ' Nothing was written.', retirement=state)


def _require_delivered_rank(link: dict[str, Any], expected_rank: int) -> None:
    """Accept only the issuer's numbering: contiguous, in delivered order.

    Requiring that exact shape prevents ``True`` (an ``int`` subclass) or a
    duplicated or out-of-order rank from making the response ledger claim
    credit the lifecycle derivation correctly refuses.
    """
    raw_rank = link.get('final_rank')
    if type(raw_rank) is not int or raw_rank != expected_rank:
        raise ValueError('delivery links must carry contiguous positive integer ranks')


class MemoryWriter:
    """Commits memory writes and their lifecycle events.

    Receives the owning ``MemoryStore`` instance so all locking flows through
    ``store._locked()`` — preserving the invariant that test patches applied
    to ``store._locked`` or ``store._acquire_file_lock_nonblocking`` intercept
    every lock acquisition initiated by this writer.
    """

    def __init__(self, store: MemoryStore) -> None:
        self._store = store
        # The daemon supplies optional hints from its warm searcher. Similarity
        # never changes the saved body or mutates the suggested memory. Keep
        # deliberate disabling distinct from an unavailable configured probe.
        self._similar_memory_enabled: bool = False
        self._similar_memory_threshold: float = 0.94
        self._similar_memory_probe = None

    @property
    def _database(self):
        return self._store._database

    # ------------------------------------------------------------------
    # Remember
    # ------------------------------------------------------------------

    def _reaffirm_existing_locked(
        self,
        target: MemoryRecord,
        request: _RememberRequest,
        created_at: datetime,
    ) -> ObservedMemory:
        """Reaffirm an exact repeat without changing its body.

        A current record earns lifecycle credit. A retry of an uncommitted
        correction winner only records attribution; it cannot activate it.
        """
        author = request.author
        assertion = author.assertion
        reaffirm_provenance(target, evidence=request.evidence, created_at=created_at, **assertion)
        attribution = {**author.attribution, 'assertion': assertion}
        earns_credit = may_earn_lifecycle_events(target)
        if request.citations and not earns_credit:
            # Only a current owned revision asserts citations; a superseded
            # one keeps the set it retired with.
            raise CitationError(
                'target_retired',
                f'{target.id} is not a current owned revision, so its citations cannot change',
                memory_id=target.id,
            )
        citation_events: list[MemoryEvent] = []
        if earns_credit:
            event = MemoryEvent(
                record_id=target.id,
                event_type=MemoryEventType.REAFFIRMED,
                created_at=created_at,
                reason='duplicate remember reaffirmed existing memory',
                metadata=attribution,
            )
            citation_events = cite_record(
                target, request.citations, operation='reaffirm', author=author, store=self._store,
                corpus_resolver=request.corpus_resolver, now=created_at,
            )
            # The stored state always equals what the events derive at write time.
            materialize_lifecycle(
                target, events=[*self._database.subject_events_for_record(target.id), event], now=created_at,
            )
        else:
            event = MemoryEvent(
                record_id=target.id,
                event_type=MemoryEventType.REINFORCED,
                created_at=created_at,
                reason='pending correction creation retried',
                metadata={'lifecycle_credit': False, **attribution},
            )
        target.updated_at = created_at
        revisions = self._database.commit_record_events(
            [target], [event, *citation_events], revision_ids=(target.id,),
        )
        return ObservedMemory(target, revisions[target.id])

    def _similar_memory_probe_result(
        self,
        content: str,
    ) -> tuple[_Neighbors, str | None]:
        """Return projected neighbors and a fail-soft degradation code.

        Consults the injected probe, which embeds ``content`` and returns the
        nearest projected memories as ``(record_id, cosine)`` pairs, nearest
        first. The caller invokes this before taking the canonical writer
        lock, then re-fetches every candidate under that lock before using it.

          * probe raised, or returned any malformed pair          -> unavailable
          * no pairs, an idless pair, or a cosine below the floor -> skipped
        """
        neighbors: list[tuple[str, float]] = []
        try:
            # A malformed probe return (non-2-tuple, non-float cosine) must
            # fail soft to INSERT, never raise out of the write path — so the
            # unpack + validation stay INSIDE this guard, not after it.
            for matched_id, cosine in self._similar_memory_probe(content) or ():
                # Keep the id check ahead of the cosine parse: an idless hit must
                # stay a plain no-match, not a parse failure reported as probe
                # unavailability.
                if not matched_id:
                    continue
                matched_id = require_canonical_kind(
                    matched_id, EvidenceKind.MEMORY, operation='similar memory hint',
                ).text
                observed = float(cosine)
                if isinstance(cosine, bool) or not math.isfinite(observed) or not -1.0 <= observed <= 1.0:
                    raise ValueError('similarity probe returned an invalid cosine')
                if observed >= min(NEIGHBOR_MIN_COSINE, float(self._similar_memory_threshold)):
                    neighbors.append((matched_id, observed))
        except Exception as exc:  # noqa: BLE001 — a probe error must never block a write
            # The reply's notice cannot say why; the daemon log keeps the cause.
            logger.warning('similar-memory hint skipped (%s)', exception_text.diagnostic_text(exc))
            return (), 'similar_memory_probe_unavailable'
        return tuple(neighbors), None

    def _similar_memories(self, request: _RememberRequest) -> tuple[_Neighbors, list[str]]:
        """Neighbors for a new memory, and any notice about finding them.

        Inference stays outside the writer lock. An indexed exact-id read
        avoids paying for it on a normal reaffirmation. Every decision is
        revalidated after the lock is acquired, so a concurrent insert, forget,
        or correction cannot make this optimistic preflight authoritative.
        """
        if (
            request.pending_winner_for is not None
            or not self._similar_memory_enabled
            or self._database.get_record(request.record_id) is not None
        ):
            return (), []
        if self._similar_memory_probe is None:
            return (), ['similar_memory_probe_unavailable']
        neighbors, degradation = self._similar_memory_probe_result(request.content)
        return neighbors, [] if degradation is None else [degradation]

    @contextmanager
    def _remember_write_state(self, record_id: str, candidate_ids):
        """Hold the writer lock and read the exact record and suggested matches.

        All are read under the lock, so an insert, forget, or correction that
        landed after the unlocked preflight decides this write.
        """
        with self._store._locked():
            existing = self._database.get_record(record_id)
            yield existing, {candidate: self._database.observe_record(candidate) for candidate in candidate_ids}

    def _require_pending_target(self, target_id: str, created_at: datetime) -> None:
        """Stage a correction's winner only while its target can still own it.

        The target may change after tool preflight, so this reads it under the
        same writer lock.
        """
        target = self._database.get_record(target_id)
        if target is None:
            raise CorrectionTargetChangedError(f'correction target {target_id!r} no longer exists', code='not_found')
        if not target.is_current:
            raise CorrectionTargetChangedError(f'correction target {target_id!r} was retired by another correction',
                                               code='target_retired', memory_id=target_id)
        self._database.require_write_time((target_id,), created_at)

    def _refuse_inactive_match(self, existing: MemoryRecord, pending_winner_for: str | None) -> None:
        """Refuse wording held by an inactive revision this write does not own."""
        retry_owned = (
            pending_winner_for is not None
            and existing.pending_winner_for == pending_winner_for
            and existing.invalid_at is None
            and existing.superseded_by is None
        )
        if existing.is_current or retry_owned:
            return
        if existing.pending_winner_for is not None:
            from daecore.memory.correction_errors import PendingCorrectionCollisionError

            raise PendingCorrectionCollisionError(
                f'memory content matches inactive revision {existing.id!r} '
                'pending for another correction; finish that correction or use different content'
            )
        raise _retired_wording_error(self._database, existing.id)

    def _create_locked(
        self,
        request: _RememberRequest,
        neighbors: _Neighbors,
        matched: dict[str, ObservedMemory | None],
        warnings: list[str],
        created_at: datetime,
    ) -> RememberWriteResult:
        """Create the new record, listing the suggested matches the lock still confirms."""
        # Re-fetched under the lock, so a retired, held or erased candidate
        # never becomes a hint or a neighbor. Neither grants lifecycle credit.
        eligible = [(matched[candidate], cosine) for candidate, cosine in neighbors
                    if matched[candidate] is not None and may_earn_lifecycle_events(matched[candidate].record)]
        similar_memory_id = (
            eligible[0][0].record.id if eligible and eligible[0][1] >= float(self._similar_memory_threshold) else None
        )
        closest = tuple((record, cosine) for record, cosine in eligible
                        if cosine >= NEIGHBOR_MIN_COSINE)[:NEIGHBORS_SHOWN]
        author = request.author
        created_event = MemoryEvent(
            record_id=request.record_id,
            event_type=MemoryEventType.CREATED,
            created_at=created_at,
            reason='memory created',
            metadata={
                'content_bytes': len(request.content.encode('utf-8')),
                'tier_mode': TierMode.AUTO.value,
                **author.attribution,
                # This birth fact survives cancellation. The mutable owner
                # belongs only on the record; creation did not publish it.
                **({'created_pending_correction': True} if request.pending_winner_for is not None else {}),
            },
        )
        record = MemoryRecord(
            id=request.record_id,
            content=request.content,
            origin=request.origin,
            origin_subtype=request.origin_subtype,
            evidence=dict(request.evidence or {}),
            created_at=created_at,
            updated_at=created_at,
            linked_memory_ids=list(request.linked_memory_ids or []),
            metadata=request.metadata,
            pending_winner_for=request.pending_winner_for,
            # Stamp the origin workspace at creation from the writing
            # request's own evidence. NULL when that request resolved to no
            # workspace -- an unattributed memory is honest, an invented one is
            # not. Memory stays all-visible across workspaces either way; this
            # only tags the origin.
            workspace_id=author.workspace_id,
        )
        # Creation is the first qualifying anchor: materialize through the
        # shared helper so a new record's stored state is derived from its
        # own creation event, exactly like every later lifecycle write.
        materialize_lifecycle(record, events=[created_event], now=created_at)
        citation_events = cite_record(
            record, request.citations, operation='create', author=author, store=self._store,
            corpus_resolver=request.corpus_resolver, now=created_at,
        )
        _validate_record(record)
        revision = self._database.commit_remember(record, created_event, extra_events=citation_events)
        return RememberWriteResult(
            record=record,
            disposition=RememberDisposition.CREATED,
            memory_revision=revision,
            warnings=tuple(warnings),
            similar_memory_id=similar_memory_id,
            neighbors=tuple(record for record, _cosine in closest),
            neighbor_closeness=tuple(cosine for _record, cosine in closest),
        )

    def remember(
        self,
        content: str,
        *,
        author: MemoryAuthor = UNATTRIBUTED,
        evidence: dict[str, Any] | None = None,
        now=None,
        linked_memory_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        content_byte_limit: int | None = None,
        citations: tuple[Any, ...] = (),
        corpus_resolver: Any | None = None,
        _pending_winner_for: str | None = None,
    ) -> RememberWriteResult:
        """Create a memory, or reaffirm the one that already holds this exact text.

        ``author`` is what the request carried, resolved when it was handled.
        Absent evidence stays null: nothing is inferred from the producer, and
        a request with no workspace evidence stores the memory unattributed.
        ``citations`` are resolved and minted under the writer lock against the
        record actually committed.
        """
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
        origin, origin_subtype = authored_origin(author.producer_id)
        record_id = memory_id(content)
        if _pending_winner_for is not None:
            require_canonical_kind(_pending_winner_for, EvidenceKind.MEMORY,
                                   operation='pending correction winner')
            if _pending_winner_for == record_id:
                raise ValueError('a pending winner must name another memory')
        request = _RememberRequest(
            content=content, record_id=record_id, author=author, origin=origin, origin_subtype=origin_subtype,
            evidence=evidence, linked_memory_ids=linked_memory_ids, metadata=dict(metadata or {}),
            citations=citations, corpus_resolver=corpus_resolver, pending_winner_for=_pending_winner_for,
        )
        neighbors, warnings = self._similar_memories(request)

        with self._remember_write_state(record_id, [candidate for candidate, _cosine in neighbors]) as (
            existing, matched,
        ):
            # Admission, inference and lock waits can span another write. Use
            # the actual commit clock, while preserving an explicit test/import
            # timestamp verbatim for the chronological refusal below.
            created_at = now or utc_now()
            if existing is not None:
                self._database.require_write_time((existing.id,), created_at)
            if _pending_winner_for is not None:
                self._require_pending_target(_pending_winner_for, created_at)
            if not existing:
                return self._create_locked(request, neighbors, matched, warnings, created_at)
            self._refuse_inactive_match(existing, _pending_winner_for)
            reinforced = self._reaffirm_existing_locked(existing, request, created_at)
            return RememberWriteResult(
                record=reinforced.record,
                disposition=RememberDisposition.REAFFIRMED,
                memory_revision=reinforced.memory_revision,
                warnings=tuple(warnings),
            )

    # ------------------------------------------------------------------
    # Delivery returns
    # ------------------------------------------------------------------

    def _delivered_record(
        self, link: dict[str, Any], link_id: str, kind: EvidenceKind, consent: Callable[[], Any],
    ) -> MemoryRecord | None:
        """The record a delivered link names, unless erasure or consent has since withdrawn it."""
        from daecore.memory.consent import imported_record_is_eligible

        record = self._database.get_record(link_id)
        if record is None or record.incarnation_id != link.get('incarnation_id'):
            return None
        if kind is EvidenceKind.IMPORTED and not imported_record_is_eligible(record, consent()):
            return None
        return record

    def _credit_history(
        self, link: dict[str, Any], record: MemoryRecord | None, at: datetime,
    ) -> list[MemoryEvent] | None:
        """The record's events when this delivered link earns credit, otherwise None."""
        revision_identity = str(link.get('revision_identity') or '').strip()
        could_earn = (
            link.get('lifecycle_credit') is True
            and str(link.get('kind')) == 'owned_memory'
            and link['final_rank'] <= LIFECYCLE_CREDIT_RANK_MAX
            and bool(revision_identity)
        )
        # Only top-ten owned links need lifecycle event history.
        if not (
            could_earn
            and record is not None
            and may_earn_lifecycle_events(record)
            # A revision identity captured at delivery must still be
            # the identity in the store; otherwise the excerpt the
            # caller saw is not the text this record now holds.
            and revision_identity == record.correction_revision_identity
        ):
            return None
        history = self._database.subject_events_for_record(record.id)
        current = derive_lifecycle(created_at=record.created_at, events=history, now=at)
        return history if return_credit_due(current.last_credited_at, at) else None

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

        The response id, its occurrence, result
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
        from daecore.memory.consent import consent_state

        at = now or utc_now()
        delivered_at = parse_time(occurrence['created_at'])
        withdrawn_ids = set(withdrawn_source_ids or ())
        seen_withdrawn_ids: set[str] = set()

        with self._store._locked(timeout_seconds=0.25):
            # One ledger read at most, and only for an imported link.
            consent = cache(consent_state)
            # Revalidate every selected memory incarnation with point reads.
            # Erasure or consent changes must not recreate withdrawn links.
            retained_links: list[dict[str, Any]] = []
            events: list[MemoryEvent] = []
            updated: list[MemoryRecord] = []
            credited_ids: list[str] = []
            for expected_rank, link in enumerate(links, start=1):
                link_id = str(link['memory_id'])
                _require_delivered_rank(link, expected_rank)
                if link_id in withdrawn_ids:
                    if str(link.get('kind')) != 'source_projection':
                        raise ValueError(
                            'only withdrawn source projections may be omitted '
                            'from response history'
                        )
                    seen_withdrawn_ids.add(link_id)
                    continue
                kind = parse_canonical(link_id).kind
                record = None
                if kind in (EvidenceKind.MEMORY, EvidenceKind.IMPORTED):
                    record = self._delivered_record(link, link_id, kind, consent)
                    if record is None:
                        continue
                history = self._credit_history(link, record, at)
                retained_links.append({**link, 'lifecycle_credit': history is not None})
                if history is None:
                    continue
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
                        RETURN_RANK_METADATA_KEY: expected_rank,
                        'score_kind': link.get('score_kind'),
                    },
                )
                materialize_lifecycle(record, events=[*history, event], now=at)
                record.updated_at = event.created_at
                events.append(event)
                updated.append(record)
                credited_ids.append(record.id)
            if withdrawn_ids - seen_withdrawn_ids:
                raise ValueError(
                    'withdrawn source identities must name links in this response'
                )
            outcome = self._database.commit_return(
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
