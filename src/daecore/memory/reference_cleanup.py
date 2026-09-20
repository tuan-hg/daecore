"""One authority for finding and removing durable owned-memory references.

A record's BODIES are exact user evidence: the canonical ``content``, every
preserved alternate phrasing, and the exact text of an additive annotation. A
``mem_`` token that appears inside one is text the user wrote, not a durable
link, so it is neither collected as a reference nor rewritten when its referent
is erased. Annotation ``evidence_refs`` remain structural and are scrubbed.
Everything else on the record -- links, supersession, tags, evidence, event
reasons, and non-body event metadata -- is structural.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from daecore.memory.schema import (
    ALTERNATE_PHRASINGS_KEY,
    ANNOTATIONS_KEY,
    ANNOTATIONS_STALE_KEY,
)

OWNED_REFERENCE_TOKEN = re.compile(
    r'(?<![A-Za-z0-9_])mem_[0-9a-f]{64}(?![0-9a-f])'
)
DROP_REFERENCE_VALUE = object()
ERASED_REFERENCE_TEXT = '[erased-memory-reference]'
RECORD_BODY_FIELDS = ('id', 'incarnation_id', 'content')
"""Top-level payload fields excluded from reference collection and scrubbing."""


class _ExactBody:
    """Opaque placeholder ignored by generic reference walkers."""

    __slots__ = ('value',)

    def __init__(self, value: Any) -> None:
        self.value = value


def _restore_exact_bodies(value: Any) -> Any:
    if isinstance(value, _ExactBody):
        return value.value
    if isinstance(value, list):
        return [_restore_exact_bodies(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_restore_exact_bodies(item) for item in value)
    if isinstance(value, dict):
        return {
            key: _restore_exact_bodies(item)
            for key, item in value.items()
        }
    return value


def _protected_record_metadata(metadata: Any) -> Any:
    """Replace exact record-side bodies with opaque placeholders."""

    if not isinstance(metadata, dict):
        return metadata
    protected = dict(metadata)
    if ALTERNATE_PHRASINGS_KEY in protected:
        protected[ALTERNATE_PHRASINGS_KEY] = _ExactBody(
            protected[ALTERNATE_PHRASINGS_KEY]
        )
    for key in (ANNOTATIONS_KEY, ANNOTATIONS_STALE_KEY):
        entries = protected.get(key)
        if not isinstance(entries, list):
            continue
        copied: list[Any] = []
        for entry in entries:
            if isinstance(entry, dict) and 'content' in entry:
                item = dict(entry)
                item['content'] = _ExactBody(item['content'])
                copied.append(item)
            else:
                copied.append(entry)
        protected[key] = copied
    return protected


def _protected_event_metadata(event_type: object, metadata: Any) -> Any:
    """Protect the exact note body on an ANNOTATED event."""

    kind = getattr(event_type, 'value', event_type)
    if str(kind) != 'annotated' or not isinstance(metadata, dict) or 'content' not in metadata:
        return metadata
    protected = dict(metadata)
    protected['content'] = _ExactBody(protected['content'])
    return protected


def map_record_metadata_references(
    metadata: Any,
    transform: Callable[[Any], Any],
) -> Any:
    """Apply a reference transform while preserving every record-side body."""

    return _restore_exact_bodies(transform(_protected_record_metadata(metadata)))


def map_event_metadata_references(
    event_type: object,
    metadata: Any,
    transform: Callable[[Any], Any],
) -> Any:
    """Apply a reference transform while preserving an annotation event's note."""

    return _restore_exact_bodies(
        transform(_protected_event_metadata(event_type, metadata))
    )


def owned_references(value: Any) -> set[str]:
    """Collect owned-memory references from structured payload data."""

    found: set[str] = set()
    if isinstance(value, str):
        found.update(OWNED_REFERENCE_TOKEN.findall(value))
    elif isinstance(value, dict):
        for child in value.values():
            found.update(owned_references(child))
    elif isinstance(value, list | tuple | set):
        for child in value:
            found.update(owned_references(child))
    return found


def scrub_owned_references(value: Any, erased: set[str]) -> tuple[Any, bool]:
    """Remove exact structured refs and redact refs embedded in reason text."""

    if isinstance(value, str):
        if value in erased:
            return DROP_REFERENCE_VALUE, True
        changed = False

        def _replace(match: re.Match[str]) -> str:
            nonlocal changed
            if match.group(0) in erased:
                changed = True
                return ERASED_REFERENCE_TEXT
            return match.group(0)

        return OWNED_REFERENCE_TOKEN.sub(_replace, value), changed
    if isinstance(value, list):
        out: list[Any] = []
        changed = False
        for child in value:
            rewritten, child_changed = scrub_owned_references(child, erased)
            changed = changed or child_changed
            if rewritten is not DROP_REFERENCE_VALUE:
                out.append(rewritten)
        return out, changed
    if isinstance(value, tuple):
        rewritten, changed = scrub_owned_references(list(value), erased)
        return tuple(rewritten), changed
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        changed = False
        for key, child in value.items():
            rewritten, child_changed = scrub_owned_references(child, erased)
            changed = changed or child_changed
            if rewritten is not DROP_REFERENCE_VALUE:
                out[key] = rewritten
        return out, changed
    return value, False


def scrub_record_metadata(metadata: Any, erased: set[str]) -> tuple[Any, bool]:
    """Scrub structural metadata while exact record-side bodies stay verbatim."""

    rewritten, changed = scrub_owned_references(
        _protected_record_metadata(metadata),
        erased,
    )
    return _restore_exact_bodies(rewritten), changed


def _scrub_supersession(
    superseded_by: Any,
    superseded_at: Any,
    erased: set[str],
) -> tuple[Any, Any, bool]:
    """Keep the validated supersession pair together when its target is erased."""

    if isinstance(superseded_by, str) and superseded_by in erased:
        return None, None, True
    return superseded_by, superseded_at, False


def scrub_record_fields(record: Any, erased: set[str]) -> bool:
    """Scrub one decoded record in place; its bodies are never touched.

    This is the one rule for a live ``MemoryRecord``: erasure convergence in
    the store and admission on a transfer destination both apply it, so the
    body exemption cannot drift between callers.
    """

    changed = False
    if record.pending_winner_for in erased:
        # Cancellation retains the body as an empty interval, never publishing it.
        record.pending_winner_for = None
        record.invalid_at = record.valid_at
        changed = True
    superseded_by, superseded_at, supersession_changed = _scrub_supersession(
        record.superseded_by,
        record.superseded_at,
        erased,
    )
    if supersession_changed:
        record.superseded_by = superseded_by
        record.superseded_at = superseded_at
        changed = True
    for field_name in ('linked_memory_ids', 'tags', 'evidence', 'code_anchors'):
        value, field_changed = scrub_owned_references(getattr(record, field_name), erased)
        if field_changed:
            setattr(record, field_name, value)
            changed = True
    metadata, field_changed = scrub_record_metadata(record.metadata, erased)
    if field_changed:
        record.metadata = metadata
        changed = True
    return changed


def scrub_event_fields(event: Any, erased: set[str]) -> bool:
    """Scrub one decoded event in place: its reason text and its metadata.

    Erasure convergence in the store, admission on a transfer destination, and
    the source-side withholding of forgotten memory all apply this one rule.
    """

    changed = False
    reason, reason_changed = scrub_owned_references(event.reason, erased)
    if reason_changed:
        event.reason = None if reason is DROP_REFERENCE_VALUE else reason
        changed = True
    metadata_changed = False

    def _scrub_metadata(value: Any) -> Any:
        nonlocal metadata_changed
        rewritten, changed = scrub_owned_references(value, erased)
        metadata_changed = metadata_changed or changed
        return rewritten

    metadata = map_event_metadata_references(
        event.event_type,
        event.metadata,
        _scrub_metadata,
    )
    if metadata_changed:
        event.metadata = metadata
        changed = True
    return changed


def _structural_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the payload without any memory body, so bodies stay text."""

    structural = dict(payload)
    for field in RECORD_BODY_FIELDS:
        structural.pop(field, None)
    if 'metadata' in structural:
        structural['metadata'] = _protected_record_metadata(
            structural['metadata']
        )
    return structural


def owned_record_references(payload: dict[str, Any]) -> set[str]:
    """Collect durable references without treating a memory body as a link."""

    return owned_references(_structural_payload(payload))


def owned_event_references(payload: dict[str, Any]) -> set[str]:
    """Collect structural event references without treating a note as a link."""

    structural = dict(payload)
    structural.pop('event_id', None)
    structural.pop('record_id', None)
    if 'metadata' in structural:
        structural['metadata'] = _protected_event_metadata(
            structural.get('event_type'),
            structural['metadata'],
        )
    return owned_references(structural)


def scrub_record_references(
    payload: dict[str, Any],
    erased: set[str],
) -> tuple[dict[str, Any], bool]:
    """Scrub structural and annotation refs while preserving every body."""

    structural = dict(payload)
    preserved = {
        field: structural.pop(field)
        for field in RECORD_BODY_FIELDS
        if field in structural
    }
    has_metadata = 'metadata' in structural
    metadata = structural.pop('metadata', None)
    rewritten, changed = scrub_owned_references(structural, erased)
    if not isinstance(rewritten, dict):
        return dict(payload), False
    superseded_by, superseded_at, pair_changed = _scrub_supersession(
        payload.get('superseded_by'),
        payload.get('superseded_at'),
        erased,
    )
    if pair_changed:
        rewritten['superseded_by'] = superseded_by
        rewritten['superseded_at'] = superseded_at
        changed = True
    pending_target = payload.get('pending_winner_for')
    if isinstance(pending_target, str) and pending_target in erased:
        rewritten['pending_winner_for'] = None
        rewritten['invalid_at'] = payload['valid_at']
        changed = True
    if has_metadata:
        scrubbed, metadata_changed = scrub_record_metadata(metadata, erased)
        rewritten['metadata'] = scrubbed
        changed = changed or metadata_changed
    rewritten.update(preserved)
    return rewritten, changed


__all__ = [
    'DROP_REFERENCE_VALUE',
    'ERASED_REFERENCE_TEXT',
    'OWNED_REFERENCE_TOKEN',
    'RECORD_BODY_FIELDS',
    'owned_record_references',
    'owned_event_references',
    'owned_references',
    'map_event_metadata_references',
    'map_record_metadata_references',
    'scrub_event_fields',
    'scrub_owned_references',
    'scrub_record_fields',
    'scrub_record_metadata',
    'scrub_record_references',
]
