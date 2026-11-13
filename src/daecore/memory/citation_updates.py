"""Change one current owned memory's citation set under its revision token."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

from daecore.evidence_identity import (
    EvidenceIdentityError,
    EvidenceKind,
    UnknownEvidenceReference,
    require_kind,
    resolve,
)
from daecore.memory.citation_resolution import resolve_citation_entries
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.citation_changes import apply_citation_delta, without_renewed
from daecore.memory.records.citations import (
    CitationError,
    CitationRevisionConflict,
    already_applied,
    citation_deltas_from,
    citations_revision_for,
)
from daecore.memory.records.revisions import require_revision_token
from daecore.memory.records.schema import MemoryEvent, MemoryRecord, utc_now
from daecore.memory.records.validation import validate_record


def _revision_conflict(record: MemoryRecord, current: str) -> CitationRevisionConflict:
    return CitationRevisionConflict(
        f'another change came first: the current citations_revision of {record.id} is '
        f'{current}; inspect it to see what changed, then decide again'
    )


@dataclass(frozen=True)
class _LostResponse:
    """A request from an older token, which only a retry of a lost response can justify."""

    record: MemoryRecord
    current: str
    deltas: list[MemoryEvent]

    @property
    def removed_edges(self) -> list[str]:
        """The removals recorded for the old token, though they are no longer active."""
        return [edge for event in self.deltas for edge in (event.metadata or {}).get('removed', ())]

    def earlier_result(self, store: Any, *, entries: list[dict[str, Any]], removed: list[str],
                       memory_revision: str) -> dict[str, Any]:
        """Return the earlier result when this exact delta already applied, or conflict.

        A lost response is proven applied only while the delta it produced is
        still the head of the chain. A proof naming a superseded token would
        report a change as in force after a later edit moved or reverted it,
        and hand back a token the next write refuses.
        """
        proven = already_applied(
            self.deltas, added_entries=entries, current_entries=self.record.citations,
            removed=without_renewed(removed, entries),
        )
        if proven is None or proven != self.current:
            raise _revision_conflict(self.record, self.current)
        record_id = self.record.id
        revisions = store.database.commit_correction(
            [], [], enqueue_projection=False,
            expected_revisions={record_id: memory_revision}, revision_ids=(record_id,),
        )
        return {'outcome': 'already_applied', 'revision': proven, 'added': [], 'removed': [], 'reasserted': [],
                'edited': [], 'memory_revision': revisions[record_id]}


def _lost_response(store: Any, record: MemoryRecord, citations_revision: str) -> _LostResponse | None:
    """What a stale token claims, or None for the current token.

    Comparing the token is local, while resolving targets reads the corpus
    index under the writer lock. A token that advanced nothing can never prove
    a lost response applied, so it conflicts before any of that work happens.
    """
    current = citations_revision_for(record)
    if citations_revision == current:
        return None
    deltas = citation_deltas_from(store.subject_events_for_record(record.id), previous_revision=citations_revision)
    if not deltas:
        raise _revision_conflict(record, current)
    return _LostResponse(record, current, deltas)


def _resolved_edge(edge: str, *, record: MemoryRecord, candidates: list[str], lost: _LostResponse | None) -> str:
    """The citation edge a caller's reference names among ``candidates``."""
    try:
        parsed = require_kind(edge, EvidenceKind.EDGE, operation='update_citations')
        return parsed.text if parsed.is_canonical else resolve(parsed.text, candidates, operation='update_citations')
    except EvidenceIdentityError as exc:
        if lost is not None:
            raise _revision_conflict(lost.record, lost.current) from exc
        if isinstance(exc, UnknownEvidenceReference):
            # Refused as a full id is, by the commit's own check.
            raise CitationError('citation_edge_unknown', f'{edge} is not an active citation of {record.id}') from exc
        raise CitationError(exc.code, str(exc)) from exc


def update_citations(
    store: Any,
    record_id: str,
    *,
    citations_revision: str,
    memory_revision: str,
    add: tuple[Any, ...],
    remove: tuple[str, ...],
    edit: tuple[tuple[str, Any], ...],
    corpus_resolver: Any | None,
    author: MemoryAuthor,
    now=None,
) -> dict[str, Any]:
    """Change one current owned memory's citation set under its revision token.

    Everything is validated under the writer lock against the fresh
    record: ownership, currency, the token, every target and quote, and
    the add/remove sets. An edit pairs one active citation's edge with its
    new form: it removes the one and adds the other, which renews the
    citation when nothing changed. A stale token conflicts unless the retained
    events prove this exact delta already applied from that token and
    nothing changed since, in which case the earlier result is returned
    without a new event. The
    body, creator, ``updated_at`` and lifecycle stay
    untouched; only the citation set, its token and its event change.
    """
    require_revision_token(memory_revision)
    with store._locked():
        at = now or utc_now()
        observation = store.database.observe_record(record_id)
        record = observation.record if observation is not None else None
        if record is None:
            raise CitationError('not_found', f'{record_id} is not a memory you can change')
        if not record.is_owned:
            raise CitationError('authority_denied', f'{record_id} is read from its source; its evidence changes there')
        if not record.is_current:
            raise CitationError('target_retired', f'{record_id} is retired; only a current memory edits its citations',
                                memory_id=record_id)
        if not add and not remove and not edit:
            raise CitationError('empty_request', 'update_citations needs at least one addition, removal or edit')
        lost = _lost_response(store, record, citations_revision)
        # A fresh edit names active citations. A retry names the removals
        # recorded for its old token. The exact-delta proof still requires the
        # current head, so later edits cannot be overwritten or reported as applied.
        candidates = lost.removed_edges if lost is not None else [entry['edge_id'] for entry in record.citations]
        edge_of = partial(_resolved_edge, record=record, candidates=candidates, lost=lost)
        resolved_entries = partial(
            resolve_citation_entries, source_record=record, store=store, corpus_resolver=corpus_resolver, now=at,
        )
        # Each edit resolves alone, so its new form stays paired with the
        # citation it replaces even when two edits produce the same one.
        edits = [(edge_of(edge), resolved_entries((change,))[0]) for edge, change in edit]
        removed = list(dict.fromkeys([*map(edge_of, dict.fromkeys(remove)), *(old for old, _ in edits)]))
        entries = [*resolved_entries(add), *(entry for _, entry in edits)]
        if lost is not None:
            return lost.earlier_result(store, entries=entries, removed=removed, memory_revision=memory_revision)
        store.database.require_write_time([record.id], at)
        event = apply_citation_delta(record, operation='update', added=entries, removed=removed, author=author, now=at)
        validate_record(record)
        revisions = store.database.commit_correction(
            [record], [event], enqueue_projection=False,
            expected_revisions={record_id: memory_revision}, revision_ids=(record_id,),
        )
        metadata = event.metadata
        return {
            'outcome': 'updated', 'revision': metadata['revision'],
            'memory_revision': revisions[record_id],
            'added': [entry['edge_id'] for entry in metadata['added']
                      if entry['edge_id'] not in metadata['reasserted']],
            'removed': list(metadata['removed']), 'reasserted': list(metadata['reasserted']),
            'edited': [{'from': old, 'to': entry['edge_id']} for old, entry in edits],
        }


__all__ = ['update_citations']
