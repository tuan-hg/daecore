"""Validation of note and alternate-wording metadata."""
from __future__ import annotations

from typing import Any

from daecore.memory.records.contracts import (
    ALTERNATE_PHRASINGS_CAP,
    ALTERNATE_PHRASINGS_KEY,
    ANNOTATION_CONTENT_MAX,
    ANNOTATION_ENTRY_FIELDS,
    ANNOTATIONS_CAP,
    ANNOTATIONS_KEY,
    MAX_MEMORY_CONTENT_BYTES,
    is_note_id,
    note_revision,
)
from daecore.time_utils import format_time
from daecore.time_utils import parse_time as parse_canonical_time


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
    """Validate one note against the sole current shape; its revision must
    derive from its own state, so a note altered without one is refused."""

    if not isinstance(raw, dict) or set(raw) != ANNOTATION_ENTRY_FIELDS:
        raise ValueError('annotation entry must contain exactly note_id, revision, content, client, model, and at')
    if not is_note_id(raw['note_id']):
        raise ValueError('annotation note_id must be note_ followed by 16 lowercase hex characters')
    _validate_annotation_content(raw['content'])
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
    expected = note_revision(note_id=raw['note_id'], content=raw['content'], client=raw['client'],
                             model=raw['model'], at=raw['at'])
    if raw['revision'] != expected:
        raise ValueError('annotation revision must derive from the note as stored')
    return dict(raw)


def validate_annotation_collections(metadata: object) -> None:
    """Enforce the note shape anywhere record metadata is durably embedded."""

    if not isinstance(metadata, dict):
        raise ValueError('memory metadata must be an object')
    raw_annotations = metadata.get(ANNOTATIONS_KEY, [])
    if not isinstance(raw_annotations, list):
        raise ValueError(f'{ANNOTATIONS_KEY} must be a list')
    if len(raw_annotations) > ANNOTATIONS_CAP:
        raise ValueError(f'{ANNOTATIONS_KEY} must contain at most {ANNOTATIONS_CAP} notes')
    seen: set[str] = set()
    for annotation in raw_annotations:
        note_id = validate_annotation_entry(annotation)['note_id']
        if note_id in seen:
            raise ValueError('one note cannot appear more than once on a record')
        seen.add(note_id)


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
