"""The closed shape a stored citation, its set and its change event must have wherever they are kept."""
from __future__ import annotations

from typing import Any

from daecore.documents.locators import locator_from_binding
from daecore.evidence_identity import EvidenceKind, require_canonical_kind
from daecore.memory.records.citations import (
    CITATION_QUOTE_MAX_CHARS,
    CITATIONS_PER_RECORD_MAX,
    CITED_KINDS,
    binds_memory,
)
from daecore.memory.records.contracts import is_revision_token
from daecore.time_utils import format_time, parse_time

CITATION_ENTRY_FIELDS = frozenset({
    'edge_id', 'target_id', 'target_binding', 'source_quote', 'source_span',
    'target_quote', 'target_span', 'at',
})
CITATIONS_EVENT_FIELDS = frozenset({
    'operation', 'added', 'removed', 'reasserted', 'client', 'model',
    'session', 'correction_id', 'previous_revision', 'revision',
})
# Every way a citation set changes: a write that supplies them, a
# reaffirmation, an explicit edit, a correction citing its winner, and the
# inverse a revert applies.
CITATION_OPERATIONS = frozenset({'create', 'reaffirm', 'readopt', 'update', 'correction', 'revert'})


def _valid_citation_quote(quote):
    return type(quote) is str and bool(quote.strip()) and len(quote) <= CITATION_QUOTE_MAX_CHARS


def _valid_byte_span(span):
    if not isinstance(span, list) or len(span) != 2:
        return False
    if any(type(value) is not int or value < 0 for value in span):
        return False
    return span[0] < span[1]


def _valid_record_binding(binding):
    return isinstance(binding, dict) and binds_memory(binding) and all(
        isinstance(value, str) and bool(value) for value in binding.values())


def _validate_quoted_span(quote, span, *, quote_key, span_key):
    if quote is None:
        if span is not None:
            raise ValueError(f'{span_key} requires {quote_key}')
        return
    if not _valid_citation_quote(quote):
        raise ValueError(f'{quote_key} must be non-empty text of at most {CITATION_QUOTE_MAX_CHARS} characters')
    if not _valid_byte_span(span):
        raise ValueError(f'{span_key} must be a half-open byte span [start, end]')


def _validate_target_binding(entry, target):
    binding = entry['target_binding']
    if target.kind is EvidenceKind.MEMORY:
        if not _valid_record_binding(binding):
            raise ValueError('citation target_binding does not match the target kind')
        return
    # Every other target is a document, bound by its locator.
    try:
        locator_from_binding(binding, quote=entry['target_quote'], span=entry['target_span'])
    except ValueError as exc:
        raise ValueError(f'citation target_binding is not a document locator: {exc}') from exc


def _require_citation_time(at):
    parsed_at = parse_time(at) if isinstance(at, str) and at else None
    if parsed_at is None or format_time(parsed_at) != at:
        raise ValueError('citation timestamp must use the canonical UTC format')


def _validate_citation_entry(entry, record_id: str):
    if not isinstance(entry, dict) or set(entry) != CITATION_ENTRY_FIELDS:
        raise ValueError(
            'citation entry must contain exactly edge_id, target_id, target_binding, '
            'source_quote, source_span, target_quote, target_span, and at'
        )
    require_canonical_kind(entry['edge_id'], EvidenceKind.EDGE, operation='durable citation storage')
    target = require_canonical_kind(
        entry['target_id'], CITED_KINDS, operation='durable citation storage',
    )
    if target.text == record_id:
        raise ValueError('a citation cannot target its own record')
    for quote_key, span_key in (('source_quote', 'source_span'), ('target_quote', 'target_span')):
        _validate_quoted_span(entry[quote_key], entry[span_key], quote_key=quote_key, span_key=span_key)
    _validate_target_binding(entry, target)
    _require_citation_time(entry['at'])


def validate_citation_entries(raw: object, *, record_id: str) -> list[dict[str, Any]]:
    """Enforce the closed citation entry shape. ``record_id`` names the citing body, which no entry may target."""
    if not isinstance(raw, list):
        raise ValueError('citations must be a list')
    if len(raw) > CITATIONS_PER_RECORD_MAX:
        raise ValueError(f'citations must contain at most {CITATIONS_PER_RECORD_MAX} entries')
    edge_ids: set[str] = set()
    for entry in raw:
        _validate_citation_entry(entry, record_id)
        if entry['edge_id'] in edge_ids:
            raise ValueError('one citation edge cannot appear more than once on a record')
        edge_ids.add(entry['edge_id'])
    return [dict(entry) for entry in raw]


def validate_citations_revision(raw: object) -> str | None:
    if raw is None:
        return None
    if not is_revision_token(raw):
        raise ValueError('citations_revision must be a 32-character hexadecimal token')
    return raw


def _validate_event_edges(raw: dict[str, Any]) -> None:
    for name in ('removed', 'reasserted'):
        if not isinstance(raw[name], list) or len(raw[name]) > CITATIONS_PER_RECORD_MAX:
            raise ValueError(
                f'citations_changed {name} must be a list of at most '
                f'{CITATIONS_PER_RECORD_MAX} citation identities'
            )
        for edge_id in raw[name]:
            require_canonical_kind(edge_id, EvidenceKind.EDGE, operation='durable citation storage')


def _validate_event_references(raw: dict[str, Any]) -> None:
    for name in ('previous_revision', 'revision'):
        if not is_revision_token(raw[name]):
            raise ValueError(f'citations_changed {name} must be a 32-character hexadecimal token')
    if raw['correction_id'] is not None:
        require_canonical_kind(
            raw['correction_id'], EvidenceKind.CORRECTION, operation='durable citation storage',
        )


def _validate_event_text(raw: dict[str, Any]) -> None:
    for name in ('client', 'model', 'session'):
        value = raw[name]
        if value is not None and (type(value) is not str or not value.strip()):
            raise ValueError(f'citations_changed {name} must be null or non-empty text')


def validate_citations_event_metadata(raw: object, *, record_id: str) -> dict[str, Any]:
    """Enforce the closed delta shape of one ``citations_changed`` event, since replay rebuilds the served set from it."""
    from daecore.memory.records.authoring import MODEL_ATTRIBUTION_KEY, validate_event_attribution

    if not isinstance(raw, dict) or set(raw) - {MODEL_ATTRIBUTION_KEY} != CITATIONS_EVENT_FIELDS:
        raise ValueError(
            'citations_changed event metadata must contain exactly '
            + ', '.join(sorted(CITATIONS_EVENT_FIELDS))
        )
    if raw['operation'] not in CITATION_OPERATIONS:
        raise ValueError(
            'citations_changed operation must be one of ' + ', '.join(sorted(CITATION_OPERATIONS))
        )
    validate_citation_entries(raw['added'], record_id=record_id)
    _validate_event_edges(raw)
    _validate_event_references(raw)
    _validate_event_text(raw)
    validate_event_attribution(raw)
    return dict(raw)


__all__ = [
    'CITATIONS_EVENT_FIELDS', 'CITATION_ENTRY_FIELDS', 'CITATION_OPERATIONS', 'validate_citation_entries',
    'validate_citations_event_metadata', 'validate_citations_revision',
]
