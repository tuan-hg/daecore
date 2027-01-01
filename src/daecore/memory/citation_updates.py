"""Change one current owned memory's citation set under its memory_revision."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

from daecore.evidence_identity import (
    EvidenceIdentityError,
    EvidenceKind,
    UnknownEvidenceReference,
    require_kind,
    resolve,
)
from daecore.memory.citation_resolution import CitationsRefused, RefusedCitation, judge_citations
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.citation_changes import apply_citation_delta
from daecore.memory.records.citations import (
    CITATION_QUOTES,
    CitationError,
    CitationInput,
    cites_document,
    quoted_source,
)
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


def renewals(edges: Iterable[str]) -> tuple[tuple[str, CitationInput], ...]:
    """Each renewal as the edit that changes nothing."""
    return tuple((edge, CitationInput(None, entry=f'renew[{index}]', keeps=frozenset(CITATION_QUOTES)))
                 for index, edge in enumerate(edges))


def asked_again(entry: dict[str, Any], change: CitationInput) -> tuple[CitationInput, ...]:
    """A saved citation as an edit asks for it: the forms to try in turn while a target's own id no longer resolves.

    What ``change`` leaves out stays as the citation has it, except that a quote of the old target never follows to a
    cited memory, which needs none.
    """
    same_words = 'target_quote' in change.keeps and not (change.target_id or '').startswith('mem_')
    whole = replace(
        change,
        source_quote=entry.get('source_quote') if 'source_quote' in change.keeps else change.source_quote,
        target_quote=entry.get('target_quote') if same_words else change.target_quote,
    )
    if change.lookup is not None:
        return (whole,)
    if (source := quoted_source(entry)) is not None:
        return (replace(whole, source=source, renewing=_as_bound(entry) if same_words else None),)
    own = replace(whole, target_id=entry['target_id'])
    return _in_its_document(entry, own, same_words=same_words) if _in_document(entry) else (own,)


def _in_its_document(entry: dict[str, Any], own: CitationInput, *, same_words: bool) -> tuple[CitationInput, ...]:
    """Where a citation of an indexed document looks for its words. New ones may stand anywhere in the file. Kept ones
    stay with the place they were bound to: a heading binds a quote found anywhere in its file, so a quoted heading is
    never asked for as made, while a passage binds only its own words."""
    in_file, passage = replace(own, target_id=_file_of(entry)), entry['target_id'].startswith('corp_')
    if own.target_quote is None:
        return (own, in_file) if _quotes_nothing_in_part(entry) else (own,)
    if not same_words:
        return (in_file,) if passage else (own, in_file)
    if (place := _bound_place(entry)) is None:
        return (own,)
    again = replace(in_file, renewing=place)
    return (own, again) if passage else (again,)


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


def _as_bound(entry: dict[str, Any]) -> DocumentLocator:
    from daecore.documents.locators import locator_from_binding

    return locator_from_binding(entry['target_binding'], quote=entry['target_quote'], span=None)


def _bound_place(entry: dict[str, Any]) -> DocumentLocator | None:
    """Where a quoted passage or heading citation's words were bound, which keeps them there, since after an edit of the
    file its id can name other text; None for any other citation. A citation of the whole file whose words lay under a
    heading renews anywhere in the file; one whose words lay before the first heading is held to that text, since a
    passage renewed there names the file too."""
    if not entry.get('target_quote') or not _in_document(entry):
        return None
    place = _as_bound(entry)
    if entry['target_id'] == _file_of(entry) and place.heading is not None:
        return None
    return place


class _Judging:
    """The citations one call asks for, judged in turn, so that a refusal names every one at fault."""

    def __init__(self, record: MemoryRecord, **against: Any) -> None:
        self._judge = partial(judge_citations, source_record=record, **against)
        self._refused: list[RefusedCitation] = []

    def added(self, items: Iterable[CitationInput]) -> list[dict[str, Any]]:
        entries, refused = self._judge(tuple(items))
        self._refused += refused
        return entries

    def changed(
        self, changes: Iterable[tuple[str, CitationInput]], held: Mapping[str, dict[str, Any]],
    ) -> list[tuple[str, dict[str, Any]]]:
        """Each changed citation of ``held`` with its new form. Each is judged alone, so it stays paired with the citation
        it replaces even when two produce the same one."""
        formed = [(edge, self._first_found(edge, asked_again(held[edge], change))) for edge, change in changes]
        return [(edge, entry) for edge, entry in formed if entry is not None]

    def _first_found(self, edge: str, forms: tuple[CitationInput, ...]) -> dict[str, Any] | None:
        """The entry of the first form whose target still resolves."""
        refused: list[RefusedCitation] = []
        for form in forms:
            entries, refused = self._judge((form,))
            if entries:
                return entries[0]
            if refused[0].error.code not in {'stale_id', 'not_found'}:
                break
        self._refused += [replace(one, edge_id=edge) for one in refused]
        return None

    def require_all(self) -> None:
        if self._refused:
            raise CitationsRefused(self._refused) from self._refused[0].error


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
    what changes. A renewal binds an active citation again to its source as it reads now.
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
        named = _Named(record)
        removals = [named.once(edge, f'remove[{index}]') for index, edge in enumerate(remove)]
        edits = [(named.once(edge, f'edit[{index}].edge_id'), change) for index, (edge, change) in enumerate(edit)]
        again = [(named.once(edge, change.entry or ''), change) for edge, change in renewals(renew)]
        held = {entry['edge_id']: entry for entry in record.citations}
        judging = _Judging(record, store=store, corpus_resolver=corpus_resolver, now=at)
        edited, renewed, added = judging.changed(edits, held), judging.changed(again, held), judging.added(add)
        judging.require_all()
        # A renewal keeps its id unless the document respaced the quoted words; then it is paired like an edit.
        paired = [*edited, *((old, entry) for old, entry in renewed if old != entry['edge_id'])]
        changed = [*edited, *renewed]
        removed = list(dict.fromkeys([*removals, *(old for old, _ in changed)]))
        entries = [*added, *(entry for _, entry in changed)]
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


__all__ = ['asked_again', 'renewals', 'update_citations']
