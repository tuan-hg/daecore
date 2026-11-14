"""Change one current owned memory's citation set under its memory_revision."""
from __future__ import annotations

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
from daecore.memory.records.citation_changes import apply_citation_delta
from daecore.memory.records.citations import CitationError
from daecore.memory.records.revisions import require_observed_revision, require_revision_token
from daecore.memory.records.schema import MemoryRecord, utc_now
from daecore.memory.records.validation import validate_record


def _resolved_edge(edge: str, *, record: MemoryRecord, candidates: list[str]) -> str:
    """The active citation edge a caller's reference names among ``candidates``."""
    try:
        parsed = require_kind(edge, EvidenceKind.EDGE, operation='update_citations')
        return parsed.text if parsed.is_canonical else resolve(parsed.text, candidates, operation='update_citations')
    except EvidenceIdentityError as exc:
        if isinstance(exc, UnknownEvidenceReference):
            # Refused as a full id is, by the commit's own check.
            raise CitationError('citation_edge_unknown', f'{edge} is not an active citation of {record.id}') from exc
        raise CitationError(exc.code, str(exc)) from exc


def update_citations(
    store: Any,
    record_id: str,
    *,
    memory_revision: str,
    add: tuple[Any, ...],
    remove: tuple[str, ...],
    edit: tuple[tuple[str, Any], ...],
    corpus_resolver: Any | None,
    author: MemoryAuthor,
    now=None,
) -> dict[str, Any]:
    """Change one current owned memory's citation set under its memory_revision.

    Everything is validated under the writer lock against the fresh
    record: ownership, currency, the token, every target and quote, and
    the add/remove sets. A stale token refuses before any target is
    resolved, since resolving reads the source index under the lock. An
    edit pairs one active citation's edge with its new form: it removes the
    one and adds the other, which renews the citation when nothing changed.
    The body, creator, ``updated_at`` and lifecycle stay untouched; only the
    citation set, the memory's revision and its event change.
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
        require_observed_revision(observation.memory_revision, memory_revision)
        edge_of = partial(_resolved_edge, record=record, candidates=[entry['edge_id'] for entry in record.citations])
        resolved_entries = partial(
            resolve_citation_entries, source_record=record, store=store, corpus_resolver=corpus_resolver, now=at,
        )
        # Each edit resolves alone, so its new form stays paired with the
        # citation it replaces even when two edits produce the same one.
        edits = [(edge_of(edge), resolved_entries((change,))[0]) for edge, change in edit]
        removed = list(dict.fromkeys([*map(edge_of, dict.fromkeys(remove)), *(old for old, _ in edits)]))
        entries = [*resolved_entries(add), *(entry for _, entry in edits)]
        store.database.require_write_time([record.id], at)
        event = apply_citation_delta(record, operation='update', added=entries, removed=removed, author=author, now=at)
        validate_record(record)
        revisions = store.database.commit_correction(
            [record], [event], enqueue_projection=False,
            expected_revisions={record_id: memory_revision}, revision_ids=(record_id,),
        )
        metadata = event.metadata
        return {
            'outcome': 'updated',
            'memory_revision': revisions[record_id],
            'added': [entry['edge_id'] for entry in metadata['added']
                      if entry['edge_id'] not in metadata['reasserted']],
            'removed': list(metadata['removed']), 'reasserted': list(metadata['reasserted']),
            'edited': [{'from': old, 'to': entry['edge_id']} for old, entry in edits],
        }


__all__ = ['update_citations']
