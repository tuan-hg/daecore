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
from daecore.memory.records.citations import CitationError, CitationInput, cites_document
from daecore.memory.records.revisions import require_observed_revision, require_revision_token
from daecore.memory.records.schema import MemoryRecord, utc_now
from daecore.memory.records.validation import validate_record


def _resolved_edge(edge: str, *, record: MemoryRecord, candidates: list[str], field: str) -> str:
    """The active citation edge a caller's reference, written at ``field``, names among ``candidates``."""
    try:
        parsed = require_kind(edge, EvidenceKind.EDGE, operation='update_citations')
        found = parsed.text if parsed.is_canonical else resolve(parsed.text, candidates, operation='update_citations')
    except EvidenceIdentityError as exc:
        if isinstance(exc, UnknownEvidenceReference):
            raise CitationError('citation_edge_unknown',
                                f'{field}: {edge} is not an active citation of {record.id}') from exc
        raise CitationError(exc.code, f'{field}: {exc}') from exc
    if found not in candidates:
        raise CitationError('citation_edge_unknown', f'{field}: {edge} is not an active citation of {record.id}')
    return found


def renewal_sources(entry: dict[str, Any]) -> tuple[str, ...]:
    """The targets a renewal of this citation may read: its own, and for a quoted passage the section holding
    its words."""
    section = _passage_section(entry)
    return (entry['target_id'],) if section is None else (entry['target_id'], section)


def _passage_section(entry: dict[str, Any]) -> str | None:
    """The heading, or file, that holds a quoted passage citation's words.

    A passage id names one indexing of its text, so a re-indexed passage has a
    new one. Its words cited in the section that holds them are the same
    citation: a document citation is named by its file, section and words.
    """
    from daecore.documents.identity import heading_id

    if not (cites_document(entry) and entry['target_id'].startswith('corp_') and entry.get('target_quote')):
        return None
    binding = entry['target_binding']
    heading = binding.get('heading') or {}
    return heading_id(binding['scope'], binding['path'], tuple(heading.get('path') or ()), heading.get('duplicate') or 0)


def _renewal(record: MemoryRecord, edge: str, *, field: str) -> tuple[CitationInput, CitationInput | None]:
    """One active citation asked for again as it was made: its target and quotes, to bind as its source reads now,
    and for a quoted passage the same words in the section that holds them."""
    entry = next(entry for entry in record.citations if entry['edge_id'] == edge)
    quotes = dict(source_quote=entry.get('source_quote'), target_quote=entry.get('target_quote'), entry=field)
    section = _passage_section(entry)
    return CitationInput(entry['target_id'], **quotes), (None if section is None else CitationInput(section, **quotes))


def _bound(resolved_entries, change: CitationInput, section: CitationInput | None) -> dict[str, Any]:
    """The entry ``change`` resolves to; a quoted passage whose id no longer resolves binds in its section."""
    try:
        return resolved_entries((change,), watching=False)[0]
    except CitationError as exc:
        if section is None or exc.code not in {'stale_id', 'not_found'}:
            raise
        return resolved_entries((section,), watching=False)[0]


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
    renew: tuple[str, ...] = (),
    now=None,
) -> dict[str, Any]:
    """Change one current owned memory's citation set under its memory_revision.

    Everything is validated under the writer lock against the fresh
    record: ownership, currency, the token, every target and quote, and
    the add/remove sets. A stale token refuses before any target is
    resolved, since resolving reads the source index under the lock. An
    edit pairs one active citation's edge with its new form: it removes the
    one and adds the other, which renews the citation when nothing changed.
    A renewal names an active citation to bind again to its source as it
    reads now, with its target and quotes; a quote no longer found exactly
    once, or a source gone, refuses it. A citation is named once per call.
    A path to a file no index holds adds nothing, since the text keeps it
    watched, so a call that changes nothing else writes nothing.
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
        if not add and not remove and not edit and not renew:
            raise CitationError('empty_request', 'update_citations needs at least one addition, removal, edit or '
                                'renewal')
        require_observed_revision(observation.memory_revision, memory_revision)
        edge_of = partial(_resolved_edge, record=record, candidates=[entry['edge_id'] for entry in record.citations])
        resolved_entries = partial(
            resolve_citation_entries, source_record=record, store=store, corpus_resolver=corpus_resolver, now=at,
        )
        named: dict[str, str] = {}

        def named_once(edge: str, field: str) -> str:
            found = edge_of(edge, field=field)
            if named.setdefault(found, field) != field:
                raise CitationError('invalid_request', f'{field} names the citation {named[found]} already names; '
                                    'name each citation once', field=field)
            return found

        removals = [named_once(edge, f'remove[{index}]') for index, edge in enumerate(remove)]
        requested = [(named_once(edge, f'edit[{index}].edge_id'), change, None)
                     for index, (edge, change) in enumerate(edit)]
        for index, edge in enumerate(renew):
            old = named_once(edge, f'renew[{index}]')
            requested.append((old, *_renewal(record, old, field=f'renew[{index}]')))
        # Each edit and renewal resolves alone, so its new form stays paired
        # with the citation it replaces even when two produce the same one.
        changed = [(old, _bound(resolved_entries, change, section)) for old, change, section in requested]
        # A renewal keeps its id unless the document respaced the quoted words; then it is paired like an edit.
        edits = [pair for index, pair in enumerate(changed) if index < len(edit) or pair[0] != pair[1]['edge_id']]
        removed = list(dict.fromkeys([*removals, *(old for old, _ in changed)]))
        entries = [*resolved_entries(add), *(entry for _, entry in changed)]
        if not entries and not removed:
            # Only watched files, which the text already names: nothing changes, so nothing is written.
            return {'outcome': 'unchanged', 'memory_revision': memory_revision, 'added': [], 'removed': [],
                    'reasserted': [], 'edited': [], 'active_citations': len(record.citations)}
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
            'active_citations': len(record.citations),
        }


__all__ = ['renewal_sources', 'update_citations']
