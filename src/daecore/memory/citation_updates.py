"""Change one current owned memory's citation set under its memory_revision."""
from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    from daecore.documents.locators import DocumentLocator


class _Named:
    """The active citations one call names, each at most once."""

    def __init__(self, record: MemoryRecord) -> None:
        self._record_id = record.id
        self._active = [entry['edge_id'] for entry in record.citations]
        self._fields: dict[str, str] = {}

    def once(self, edge: str, field: str) -> str:
        """The edge a caller's reference, written at ``field``, names."""
        found = self._resolved(edge, field)
        if self._fields.setdefault(found, field) != field:
            raise CitationError('invalid_request', f'{field} names the citation {self._fields[found]} already names; '
                                'name each citation once', field=field)
        return found

    def _resolved(self, edge: str, field: str) -> str:
        try:
            parsed = require_kind(edge, EvidenceKind.EDGE, operation='update_citations')
            found = parsed.text if parsed.is_canonical else resolve(
                parsed.text, self._active, operation='update_citations')
        except EvidenceIdentityError as exc:
            if isinstance(exc, UnknownEvidenceReference):
                raise self._unknown(edge, field) from exc
            raise CitationError(exc.code, f'{field}: {exc}') from exc
        if found not in self._active:
            raise self._unknown(edge, field)
        return found

    def _unknown(self, edge: str, field: str) -> CitationError:
        return CitationError('citation_edge_unknown', f'{field}: {edge} is not an active citation of {self._record_id}')


def renewal_sources(entry: dict[str, Any]) -> tuple[str, ...]:
    """The targets a renewal of this citation may read: its own, and its file when that holds quoted words it must
    find again where they were bound, or a passage or heading the citation quotes nothing from."""
    sought = _bound_place(entry) is not None or _quotes_nothing_in_part(entry)
    return (entry['target_id'], _file_of(entry)) if sought else (entry['target_id'],)


def _in_document(entry: dict[str, Any]) -> bool:
    """Whether a citation names an indexed document, one of its headings or one of its passages."""
    return cites_document(entry) and entry['target_id'].startswith(('corp_', 'doc_'))


def _quotes_nothing_in_part(entry: dict[str, Any]) -> bool:
    """Whether a citation of a text file's passage or heading quotes nothing: a renewal seeks it through its file once
    its own id no longer resolves. A records file's passage, bound to the whole file, is not one."""
    if entry.get('target_quote') or not _in_document(entry):
        return False
    return entry['target_id'] != _file_of(entry) and entry['target_binding'].get('cited') != 'file'


def _file_of(entry: dict[str, Any]) -> str:
    from daecore.documents.identity import document_id

    return document_id(entry['target_binding']['scope'], entry['target_binding']['path'])


def _bound_place(entry: dict[str, Any]) -> DocumentLocator | None:
    """Where a quoted passage or heading citation's words were bound, which a renewal keeps them to, since after an edit
    its id can name other text; None for any other citation. A citation of the whole file whose words lay under a
    heading renews anywhere in the file; one whose words lay before the first heading is held to that text, since a
    passage renewed there names the file too."""
    from daecore.documents.locators import locator_from_binding

    if not entry.get('target_quote') or not _in_document(entry):
        return None
    place = locator_from_binding(entry['target_binding'], quote=entry['target_quote'], span=None)
    if entry['target_id'] == _file_of(entry) and place.heading is not None:
        return None
    return place


def _renewal(record: MemoryRecord, edge: str, *, field: str) -> tuple[CitationInput | None, CitationInput | None]:
    """One active citation asked for again: as it was made, and as it is sought when its id no longer resolves.

    A quoted heading citation is never asked for as made, since a heading binds a quote found anywhere in its file; a
    quoted passage is, since a passage binds only its own words.
    """
    entry = next(entry for entry in record.citations if entry['edge_id'] == edge)
    quotes = dict(source_quote=entry.get('source_quote'), target_quote=entry.get('target_quote'), entry=field)
    as_made = CitationInput(entry['target_id'], **quotes)
    place = _bound_place(entry)
    if place is None:
        return as_made, CitationInput(_file_of(entry), **quotes) if _quotes_nothing_in_part(entry) else None
    again = CitationInput(_file_of(entry), **quotes, renewing=place)
    return as_made if entry['target_id'].startswith('corp_') else None, again


def _bound(resolved_entries, change: CitationInput | None, again: CitationInput | None) -> dict[str, Any]:
    """The entry an edit or renewal resolves to: as asked, or ``again`` once a passage's own id no longer resolves."""
    if change is None:
        return resolved_entries((again,), watching=False)[0]
    try:
        return resolved_entries((change,), watching=False)[0]
    except CitationError as exc:
        if again is None or exc.code not in {'stale_id', 'not_found'}:
            raise
        return resolved_entries((again,), watching=False)[0]


def _changeable(observation, record_id: str) -> MemoryRecord:
    """The memory an observation holds, when its citations may be edited."""
    record = observation.record if observation is not None else None
    if record is None:
        raise CitationError('not_found', f'{record_id} is not a memory you can change')
    if not record.is_owned:
        raise CitationError('authority_denied', f'{record_id} is read from its source; its evidence changes there')
    if not record.is_current:
        raise CitationError('target_retired', f'{record_id} is retired; only a current memory edits its citations',
                            memory_id=record_id)
    return record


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
    """Change one current owned memory's citation set, and nothing else of it, under its memory_revision.

    Everything is validated under the writer lock against the fresh record, and a stale token refuses before any target
    is resolved, since resolving reads the source index under that lock. An edit pairs an active citation's edge with
    its new form. A renewal binds an active citation again to its source as it reads now.
    """
    require_revision_token(memory_revision)
    with store._locked():
        at = now or utc_now()
        observation = store.database.observe_record(record_id)
        record = _changeable(observation, record_id)
        if not any((add, remove, edit, renew)):
            raise CitationError('empty_request', 'update_citations needs at least one addition, removal, edit or '
                                'renewal')
        require_observed_revision(observation.memory_revision, memory_revision)
        resolved_entries = partial(
            resolve_citation_entries, source_record=record, store=store, corpus_resolver=corpus_resolver, now=at,
        )
        named = _Named(record)
        removals = [named.once(edge, f'remove[{index}]') for index, edge in enumerate(remove)]
        edits = [(named.once(edge, f'edit[{index}].edge_id'), change) for index, (edge, change) in enumerate(edit)]
        renewals = [named.once(edge, f'renew[{index}]') for index, edge in enumerate(renew)]
        # Each edit and renewal resolves alone, so its new form stays paired
        # with the citation it replaces even when two produce the same one.
        edited = [(old, _bound(resolved_entries, change, None)) for old, change in edits]
        renewed = [(old, _bound(resolved_entries, *_renewal(record, old, field=f'renew[{index}]')))
                   for index, old in enumerate(renewals)]
        # A renewal keeps its id unless the document respaced the quoted words; then it is paired like an edit.
        paired = [*edited, *((old, entry) for old, entry in renewed if old != entry['edge_id'])]
        changed = [*edited, *renewed]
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
        return _updated(event.metadata, revisions[record_id], paired, len(record.citations))


def _updated(change: dict[str, Any], memory_revision: str, paired, active: int) -> dict[str, Any]:
    """What one committed change did, as its reply states it."""
    return {
        'outcome': 'updated',
        'memory_revision': memory_revision,
        'added': [entry['edge_id'] for entry in change['added'] if entry['edge_id'] not in change['reasserted']],
        'removed': list(change['removed']), 'reasserted': list(change['reasserted']),
        'edited': [{'from': old, 'to': entry['edge_id']} for old, entry in paired],
        'active_citations': active,
    }


__all__ = ['renewal_sources', 'update_citations']
