"""The annotation reducer: bounded, editable notes and their retained history.

A note is a separately attributable statement about its parent memory. It is
identified by its creation event and versioned by an opaque revision derived
from its latest version event; edits chain to the version they replace and a
withdrawal ends the chain. The record carries the active set as a bounded
projection of those events; every version stays retained history.
"""
from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime
from typing import Any

from daecore.memory.records.contracts import (
    ANNOTATIONS_KEY,
    ANNOTATIONS_STALE_KEY,
    MemoryEventType,
    annotation_revision,
    latest_arrival_index,
)
from daecore.memory.records.schema import format_time
from daecore.time_utils import parse_time

MORE_NOTES_HINT = 'More notes; inspect.'


class AnnotationError(ValueError):
    """A note request cannot be applied as asked; ``code`` is stable. ``notes``
    holds the memory's active notes when it is full, so editing or withdrawing
    one needs no read first."""

    def __init__(self, code: str, message: str, *, notes: list[dict[str, str]] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.notes = list(notes or ())


def _copied_notes(entries: Any) -> list[dict[str, Any]]:
    return deepcopy(entries or [])


def active_annotations(record: Any) -> list[dict[str, Any]]:
    """The record's active notes, copied so a caller cannot alter storage."""
    return _copied_notes((record.metadata or {}).get(ANNOTATIONS_KEY))


def annotation_previews(record: Any) -> list[dict[str, Any]]:
    """Copy only the scalar fields recall needs; citation detail belongs to inspection."""
    return [{key: note[key] for key in ('content', 'event_id', 'at')}
            for note in (record.metadata or {}).get(ANNOTATIONS_KEY) or []]


def stale_annotations(record: Any) -> list[dict[str, Any]]:
    """Notes archived because the body they described changed."""
    return _copied_notes((record.metadata or {}).get(ANNOTATIONS_STALE_KEY))


def citation_bindings(entries: list[dict[str, Any]]) -> frozenset[tuple[Any, ...]]:
    """What a citation set asserts, independent of the note version that minted it.

    A binding compares as canonical JSON: a locator nests a heading, and a
    stored note may hold its keys in a different order than a fresh one.
    """
    return frozenset(
        (
            str(entry.get('target_id')),
            json.dumps(entry.get('target_binding') or {}, sort_keys=True, separators=(',', ':')),
            entry.get('source_quote'),
            entry.get('target_quote'),
        )
        for entry in entries
    )


def build_note_entry(
    *,
    event_id: str,
    revision: str,
    content: str,
    citations: list[dict[str, Any]],
    at: Any,
    client: str | None,
    model: str | None,
) -> dict[str, Any]:
    return {
        'event_id': event_id,
        'revision': revision,
        'content': content,
        'citations': [dict(entry) for entry in citations],
        'client': client,
        'model': model,
        'at': format_time(at),
    }


def _version_from_event(pointer: str, revision: str, event: Any) -> dict[str, Any]:
    """The note version one creation or edit event wrote."""
    metadata = event.metadata or {}
    return build_note_entry(
        event_id=pointer, revision=revision, content=str(metadata.get('content') or ''),
        citations=list(metadata.get('citations') or []), at=event.created_at,
        client=metadata.get('client'), model=metadata.get('model'),
    )


def latest_change_order(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Presentation order: latest change first, creation event as the tie-break."""
    return sorted(entries, key=lambda entry: (parse_time(entry['at']), entry['event_id']), reverse=True)


def reduce_annotations(events: list[Any]) -> tuple[list[dict[str, Any]], bool]:
    """Replay note events into the active set they define.

    Each note is its own chain: the creation event opens it with the revision
    it carries, and every later edit or withdrawal must name the revision it
    replaces. Returns ``(active, consistent)``; ``consistent`` is false when a
    change does not chain, two changes claim one predecessor, or a change
    names a note that was never created here.
    """
    creations: dict[str, Any] = {}
    changes: dict[str, dict[str, list[Any]]] = {}
    consistent = True
    for event in events:
        metadata = event.metadata or {}
        if event.event_type is MemoryEventType.ANNOTATED:
            creations[event.event_id] = event
        elif event.event_type in (MemoryEventType.ANNOTATION_EDITED, MemoryEventType.ANNOTATION_WITHDRAWN):
            pointer = str(metadata.get('annotation_event_id'))
            changes.setdefault(pointer, {}).setdefault(str(metadata.get('previous_revision')), []).append(event)
    for pointer in changes:
        if pointer not in creations:
            consistent = False
    active: list[dict[str, Any]] = []
    for pointer, creation in sorted(creations.items(), key=lambda item: (item[1].created_at, item[0])):
        revision = creation.metadata['revision']
        version: dict[str, Any] | None = _version_from_event(pointer, revision, creation)
        by_previous = dict(changes.get(pointer, {}))
        total = sum(len(items) for items in by_previous.values())
        visited = {revision}
        seen = 0
        while True:
            # Each link is consumed once, so a chain that revisits a revision
            # ends here instead of being walked again, and is reported below.
            candidates = by_previous.pop(revision, [])
            if not candidates:
                break
            if len(candidates) > 1:
                consistent = False
                candidates = sorted(candidates, key=lambda event: (event.created_at, event.event_id))
            change = candidates[0]
            seen += 1
            revision = str((change.metadata or {}).get('revision'))
            if revision in visited:
                consistent = False
            visited.add(revision)
            if change.event_type is MemoryEventType.ANNOTATION_WITHDRAWN:
                version = None
                break
            version = _version_from_event(pointer, revision, change)
        if seen != total:
            consistent = False
        if version is not None:
            active.append(version)
    return active, consistent


def note_versions(events: list[Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """Every version a record's note events wrote, keyed by (note event id, revision).

    An archived note is one exact such version, so the validator checks it
    against the version its own events wrote rather than only the chain's end.
    """
    versions: dict[tuple[str, str], dict[str, Any]] = {}
    for event in events:
        metadata = event.metadata or {}
        if event.event_type is MemoryEventType.ANNOTATED:
            pointer = event.event_id
            revision = metadata['revision']
        elif event.event_type is MemoryEventType.ANNOTATION_EDITED:
            pointer = str(metadata.get('annotation_event_id'))
            revision = str(metadata.get('revision'))
        else:
            continue
        versions[(pointer, revision)] = _version_from_event(pointer, revision, event)
    return versions


def annotations_at(events: list[Any], *, at: datetime | None = None) -> tuple[list[dict[str, Any]], bool]:
    """Replay from the last received note membership, then apply local edits.

    A received note is already known at receipt even if its author's clock
    dates it later. Archived source notes stay historical. The receipt keeps
    only membership; content and exact versions still come from note events.
    Input events must retain durable append order across transfers.
    """
    index = latest_arrival_index(events, at=at)
    if index is None:
        return reduce_annotations([event for event in events if at is None or event.created_at <= at])
    receipt = events[index]
    active = set(receipt.metadata['active_annotation_ids'])
    prior = [event for event in events[:index]
             if (event.event_id if event.event_type is MemoryEventType.ANNOTATED
                 else (event.metadata or {}).get('annotation_event_id')) in active]
    baseline, consistent = reduce_annotations(prior)
    if not consistent or {note['event_id'] for note in baseline} != active:
        return [], False
    subsequent = [event for event in events[index + 1:] if at is None or event.created_at <= at]
    return reduce_annotations([*prior, *subsequent])


def annotations_match(materialized: list[dict[str, Any]], replayed: list[dict[str, Any]]) -> bool:
    """Whether a record's active set is exactly what its events replay to."""
    return sorted(materialized, key=lambda entry: entry['event_id']) == sorted(
        replayed, key=lambda entry: entry['event_id'],
    )


__all__ = [
    'MORE_NOTES_HINT',
    'AnnotationError',
    'active_annotations',
    'annotation_previews',
    'annotation_revision',
    'annotations_match',
    'annotations_at',
    'build_note_entry',
    'citation_bindings',
    'note_versions',
    'latest_change_order',
    'reduce_annotations',
    'stale_annotations',
]
