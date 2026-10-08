"""Validation of annotation and alternate-wording metadata."""
from __future__ import annotations

from typing import Any

from daecore.evidence_identity import EvidenceKind, require_canonical_kind
from daecore.memory.records.authoring import (
    MODEL_ATTRIBUTION_KEY,
    validate_event_attribution,
)
from daecore.memory.records.citations import validate_citation_entries
from daecore.memory.records.contracts import (
    ALTERNATE_PHRASINGS_CAP,
    ALTERNATE_PHRASINGS_KEY,
    ANNOTATION_CITATIONS_MAX,
    ANNOTATION_CONTENT_MAX,
    ANNOTATION_EDIT_EVENT_FIELDS,
    ANNOTATION_ENTRY_FIELDS,
    ANNOTATION_EVENT_FIELDS,
    ANNOTATION_WITHDRAW_EVENT_FIELDS,
    ANNOTATIONS_KEY,
    ANNOTATIONS_STALE_KEY,
    ANNOTATIONS_STORED_CAP,
    MAX_MEMORY_CONTENT_BYTES,
    REVISION_TOKEN_WIDTH,
    annotation_revision,
    is_revision_token,
)
from daecore.time_utils import format_time
from daecore.time_utils import parse_time as parse_canonical_time


def _validate_annotation_revision(raw: object, name: str = 'revision') -> str:
    if not is_revision_token(raw):
        raise ValueError(f'annotation {name} must be a {REVISION_TOKEN_WIDTH}-character hex token')
    return raw


def _validate_annotation_citations(raw: object) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or len(raw) > ANNOTATION_CITATIONS_MAX:
        raise ValueError(
            f'annotation citations must be a list of at most {ANNOTATION_CITATIONS_MAX} entries'
        )
    try:
        return validate_citation_entries(raw, record_id=None)
    except ValueError as exc:
        raise ValueError(f'annotation {exc}') from exc


def _validate_annotation_content(raw: object) -> str:
    if type(raw) is not str or not raw.strip():
        raise ValueError('annotation content must be a non-empty string')
    if raw != raw.strip() or len(raw) > ANNOTATION_CONTENT_MAX:
        raise ValueError(
            f'annotation content must be trimmed and at most '
            f'{ANNOTATION_CONTENT_MAX} characters'
        )
    return raw


def _validate_attribution(raw: object, name: str) -> str | None:
    """An observed client or declared model: exact trimmed text, or null."""
    if raw is None:
        return None
    if type(raw) is not str or not raw.strip() or raw != raw.strip():
        raise ValueError(f'annotation {name} must be null or trimmed non-empty text')
    return raw


def validate_annotation_entry(raw: object) -> dict[str, Any]:
    """Validate one denormalized annotation against the sole current shape."""

    if not isinstance(raw, dict) or set(raw) != ANNOTATION_ENTRY_FIELDS:
        raise ValueError(
            'annotation entry must contain exactly event_id, revision, content, '
            'citations, client, model, and at'
        )
    require_canonical_kind(
        raw['event_id'],
        EvidenceKind.EVENT,
        operation='durable annotation storage',
    )
    _validate_annotation_revision(raw['revision'])
    _validate_annotation_content(raw['content'])
    _validate_annotation_citations(raw['citations'])
    _validate_attribution(raw['client'], 'client')
    _validate_attribution(raw['model'], 'model')
    if (
        type(raw['at']) is not str
        or not raw['at']
        or raw['at'] != raw['at'].strip()
    ):
        raise ValueError('annotation timestamp must be a non-empty formatted string')
    parsed_at = parse_canonical_time(raw['at'])
    if parsed_at is None or format_time(parsed_at) != raw['at']:
        raise ValueError('annotation timestamp must use the canonical UTC format')
    return dict(raw)


def _validate_annotation_session(raw: object) -> None:
    if raw is not None and (type(raw) is not str or not raw.strip()):
        raise ValueError('annotation session must be null or a non-empty string')


def validate_annotation_event_metadata(raw: object, *, event_id: str) -> dict[str, Any]:
    """Validate the authoritative event metadata for one new note."""

    if not isinstance(raw, dict) or set(raw) - {MODEL_ATTRIBUTION_KEY} != ANNOTATION_EVENT_FIELDS:
        raise ValueError(
            'annotated event metadata must contain exactly content, citations, '
            'revision, client, model, and session'
        )
    _validate_annotation_content(raw['content'])
    _validate_annotation_citations(raw['citations'])
    if _validate_annotation_revision(raw['revision']) != annotation_revision(event_id):
        raise ValueError('annotated event revision must derive from its own event')
    _validate_attribution(raw['client'], 'client')
    _validate_attribution(raw['model'], 'model')
    _validate_annotation_session(raw['session'])
    validate_event_attribution(raw)
    return dict(raw)


def validate_annotation_change_metadata(
    raw: object, *, event_id: str, withdrawal: bool,
) -> dict[str, Any]:
    """Validate one edit or withdrawal of an existing note."""

    expected = ANNOTATION_WITHDRAW_EVENT_FIELDS if withdrawal else ANNOTATION_EDIT_EVENT_FIELDS
    kind = 'annotation_withdrawn' if withdrawal else 'annotation_edited'

    if not isinstance(raw, dict) or set(raw) - {MODEL_ATTRIBUTION_KEY} != expected:
        raise ValueError(f'{kind} event metadata must contain exactly ' + ', '.join(sorted(expected)))
    require_canonical_kind(
        raw['annotation_event_id'], EvidenceKind.EVENT, operation='annotation change',
    )
    if _validate_annotation_revision(raw['revision']) != annotation_revision(event_id):
        raise ValueError(f'{kind} event revision must derive from its own event')
    _validate_annotation_revision(raw['previous_revision'], 'previous_revision')
    if not withdrawal:
        _validate_annotation_content(raw['content'])
        _validate_annotation_citations(raw['citations'])
    _validate_attribution(raw['client'], 'client')
    _validate_attribution(raw['model'], 'model')
    _validate_annotation_session(raw['session'])
    validate_event_attribution(raw)
    return dict(raw)


def validate_annotation_collections(metadata: object) -> None:
    """Enforce the note shape anywhere record metadata is durably embedded."""

    if not isinstance(metadata, dict):
        raise ValueError('memory metadata must be an object')
    seen_event_ids: set[str] = set()
    for key in (ANNOTATIONS_KEY, ANNOTATIONS_STALE_KEY):
        raw_annotations = metadata.get(key, [])
        if not isinstance(raw_annotations, list):
            raise ValueError(f'{key} must be a list')
        if len(raw_annotations) > ANNOTATIONS_STORED_CAP:
            raise ValueError(f'{key} must contain at most {ANNOTATIONS_STORED_CAP} notes')
        for annotation in raw_annotations:
            validated = validate_annotation_entry(annotation)
            event_id = validated['event_id']
            if event_id in seen_event_ids:
                raise ValueError(
                    'one annotation event cannot appear more than once on a record'
                )
            seen_event_ids.add(event_id)


def validate_alternate_phrasings(metadata: object, *, content: str) -> None:
    """Enforce the alternate-phrasing shape anywhere record metadata is durably embedded.

    Every phrasing is one exact wording kept beside the canonical body: a
    non-empty string within the memory content limit, distinct from the body
    and from every other phrasing, at most ``ALTERNATE_PHRASINGS_CAP`` of them.
    """

    if not isinstance(metadata, dict):
        raise ValueError('memory metadata must be an object')
    raw_phrasings = metadata.get(ALTERNATE_PHRASINGS_KEY, [])
    if not isinstance(raw_phrasings, list):
        raise ValueError(f'{ALTERNATE_PHRASINGS_KEY} must be a list')
    if len(raw_phrasings) > ALTERNATE_PHRASINGS_CAP:
        raise ValueError(
            f'{ALTERNATE_PHRASINGS_KEY} must contain at most '
            f'{ALTERNATE_PHRASINGS_CAP} wordings'
        )
    seen: set[str] = set()
    for phrasing in raw_phrasings:
        if not isinstance(phrasing, str) or not phrasing.strip():
            raise ValueError(f'{ALTERNATE_PHRASINGS_KEY} entries must be non-empty strings')
        if (
            len(phrasing) > MAX_MEMORY_CONTENT_BYTES
            or len(phrasing.encode('utf-8')) > MAX_MEMORY_CONTENT_BYTES
        ):
            raise ValueError(
                f'{ALTERNATE_PHRASINGS_KEY} entries must fit the '
                f'{MAX_MEMORY_CONTENT_BYTES}-byte memory content limit'
            )
        if phrasing == content or phrasing in seen:
            raise ValueError(f'{ALTERNATE_PHRASINGS_KEY} entries must be distinct wordings')
        seen.add(phrasing)
