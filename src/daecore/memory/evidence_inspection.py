"""One bounded, read-only inspection core serving both evidence lanes.

``inspect_evidence(id)`` resolves one exact returned id — an owned memory,
an imported memory, or a current source-projection occurrence — and returns
the retained evidence behind it. Owned memory exposes exact revision lineage, classifier
posteriors, its typed history events, and its retained delivered-query
occurrences. Source projections expose only the exact current occurrence plus
its current surrounding source context; Daecore keeps no source revision
chain, and a reference the serving index no longer carries fails explicitly
as stale — similar text is never substituted.

Inspection is strictly read-only: it records no delivery or use, counts as no
recall return, invokes no model, and generates no summary. The
MCP tool and the operator CLI share this one core.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from daecore.memory._correction_inspection import FROZEN_NOTE, dependents_shown, inspect_correction
from daecore.memory._inspection_contract import (
    DisconnectedSourceReference,
    InvalidContinuation,
    StaleEvidenceReference,
    decode_cursor,
    require_cursor_reference,
)
from daecore.memory._memory_inspection import (
    OWNED_ONLY_NOTE,
    OWNED_ONLY_SECTIONS,
    MemoryView,
    inspect_memory,
)
from daecore.memory._source_inspection import (
    SOURCE_CONTEXT_UNAVAILABLE,
    chunk_row,
    inspect_corpus_occurrence,
    inspect_document,
)

_EVENTS_PAGE_DEFAULT = 50
_QUERY_OCCURRENCE_LIMIT = 50


@dataclass(frozen=True, slots=True)
class InspectionOptions:
    """What one inspection shows beyond the evidence itself.

    ``cursor`` is one opaque continuation token this surface issued; it is the
    only pagination control, so no offsets or limits leak into the public
    call. A token that is unreadable, carries a different layout version, or
    was issued for another reference is refused rather than silently reset or
    applied to the wrong record's event list.

    ``selections`` names, per kind, the accessible evidence for both full and
    shortened references, so hidden evidence cannot be read or cause ambiguity.
    ``show`` renders the times named in its sentences; every time field keeps
    its stored form, which enrichment and duplicate checks compare.
    ``sections``, ``bodies_after`` and ``bodies_limit`` bound what a memory
    read covers, as :class:`MemoryView` describes; the defaults read it all.
    """

    include_bodies: bool = False
    cursor: str | None = None
    selections: Mapping | None = None
    show: Callable | None = None
    classifier_installed: bool | None = None
    lineage_after: int | str | None = None
    citations_factory: Callable | None = None
    names_factory: Callable | None = None
    sections: frozenset[str] | None = None
    bodies_after: str = ''
    bodies_limit: int | None = None
    delivery_cursor: str | None = None
    first_page: bool = True


_NO_OPTIONS = InspectionOptions()


def inspect_evidence(
    reference: str,
    *,
    store=None,
    index_conn=None,
    options: InspectionOptions = _NO_OPTIONS,
) -> dict[str, Any]:
    """Resolve one exact recall reference into its retained evidence.

    ``store`` (a MemoryStore) serves memory references; ``index_conn`` (the
    serving index connection) serves source-projection references. Either may
    be None when that lane is unavailable — resolution then covers only the
    supplied lane. A memory id is tried against the store first, everything
    else against the current source projection. Raises
    :class:`~daecore.evidence_identity.UnknownEvidenceReference` for a memory id
    the store does not hold, and :class:`StaleEvidenceReference` when neither
    lane carries any other reference.
    """
    reference = str(reference or '').strip()
    if not reference:
        raise StaleEvidenceReference('empty evidence reference')
    from daecore.memory.reference import resolve_evidence_reference

    reference = resolve_evidence_reference(
        reference,
        store=store,
        index_conn=index_conn,
        selections=options.selections,
    )
    page = decode_cursor(options.cursor)
    lanes = _Lanes(store, index_conn, page, _memory_view(page, options))
    payload = lanes.memory(reference) if reference.startswith(('mem_', 'imp_')) else None
    if payload is None:
        payload = lanes.indexed(reference)
    if payload is not None:
        return payload
    if store is not None and reference.startswith(('mem_', 'imp_')):
        from daecore.evidence_identity import UnknownEvidenceReference, parse_lookup

        # A store that holds no record by this id cannot tell an erased memory from a mistyped id, so it is not
        # found, as every other tool says; stale is left for an id that resolved but was gone when read.
        raise UnknownEvidenceReference(parse_lookup(reference),
                                       f'no memory has the id {reference!r}; it was erased or the id is wrong')
    raise StaleEvidenceReference(
        f'reference {reference!r} is not present in the current memory store '
        'or serving index. If it came from an earlier recall, the source was '
        'edited, re-chunked, or the record was removed — run recall again for '
        'a current reference; inspection never substitutes similar content.'
    )


def _memory_view(page: dict[str, Any], options: InspectionOptions) -> MemoryView:
    """The view a continuation may resume: its classifier capability cannot have changed."""
    from daecore.classifier.installation import installed
    from daecore.classifier.labels import current_contract

    classifier_installed = installed() if options.classifier_installed is None else options.classifier_installed
    delivery = decode_cursor(options.delivery_cursor) if options.delivery_cursor else (
        page if 'delivery_after' in page else {})
    if options.delivery_cursor and 'delivery_after' not in delivery:
        raise InvalidContinuation('invalid delivery position; call inspect again without a cursor')
    if any(token and token.get('classifier_installed') is not classifier_installed for token in (page, delivery)):
        raise InvalidContinuation('the available sections changed; call inspect again without a cursor')
    return MemoryView(
        contract=current_contract() if classifier_installed else None,
        classifier_installed=classifier_installed,
        events_limit=_EVENTS_PAGE_DEFAULT,
        events_offset=int(page.get('events_offset', 0) or 0),
        delivered_limit=_QUERY_OCCURRENCE_LIMIT,
        delivery_page=delivery,
        first_page=options.first_page and not page and not delivery,
        include_bodies=options.include_bodies,
        show=options.show,
        lineage_after=options.lineage_after,
        citations_factory=options.citations_factory,
        names_factory=options.names_factory,
        sections=frozenset({'delivered_queries'}) if delivery and options.sections is None else options.sections,
        bodies_after=options.bodies_after,
        bodies_limit=options.bodies_limit,
    )


@dataclass(frozen=True, slots=True)
class _Lanes:
    """The readers one inspection has, and the continuation it brought."""

    store: Any
    index_conn: Any
    page: dict[str, Any]
    view: MemoryView

    def memory(self, memory_id: str) -> dict[str, Any] | None:
        if self.store is None:
            return None
        with self.store.database.query_snapshot() as reader:
            observation = reader.observe_record(memory_id)
            if observation is None:
                return None
            _require_source_consent(observation.record)
            require_cursor_reference(self.page, observation.record.id)
            return inspect_memory(reader, observation, self.view)

    def indexed(self, reference: str) -> dict[str, Any] | None:
        if self.index_conn is None:
            return None
        if reference.startswith('doc_'):
            if self.page:
                raise InvalidContinuation('a memory cursor cannot continue document text')
            return inspect_document(self.index_conn, reference)
        row = chunk_row(self.index_conn, reference)
        return None if row is None else self._occurrence(reference, row)

    def _occurrence(self, reference: str, row) -> dict[str, Any]:
        if self.page:
            # A corpus occurrence has no paginated section, so it never
            # issued a token. Accepting one here would silently ignore it.
            raise InvalidContinuation(
                f'reference {reference!r} resolves to a source occurrence, '
                'which is not paginated; call inspect again without '
                'a cursor'
            )
        return inspect_corpus_occurrence(self.index_conn, row, store=self.store, contract=self.view.contract,
                                         classifier_installed=self.view.classifier_installed)


def _require_source_consent(record) -> None:
    from daecore.memory.consent import imported_record_is_eligible

    if not imported_record_is_eligible(record):
        raise DisconnectedSourceReference(
            f'reference {record.id!r} belongs to a disconnected native source; '
            'run `daecore sources` to inspect its source state'
        )


__all__ = [
    'FROZEN_NOTE',
    'OWNED_ONLY_NOTE',
    'OWNED_ONLY_SECTIONS',
    'SOURCE_CONTEXT_UNAVAILABLE',
    'InspectionOptions',
    'InvalidContinuation',
    'StaleEvidenceReference',
    'dependents_shown',
    'inspect_correction',
    'inspect_evidence',
]
