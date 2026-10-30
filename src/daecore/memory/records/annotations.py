"""Notes: bounded, editable remarks kept on a memory as its current state.

A note is a separately attributable statement about its parent memory, named
by its own id. An edit overwrites it and a withdrawal deletes it; no version
is retained, so a note is either there or gone.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from daecore.memory.records.contracts import ANNOTATIONS_KEY, note_revision
from daecore.memory.records.schema import format_time
from daecore.time_utils import parse_time

MORE_NOTES_HINT = 'More notes; inspect.'


class AnnotationError(ValueError):
    """A note request cannot be applied as asked; ``code`` is stable. ``notes``
    holds the memory's notes when it is full, so editing or withdrawing one
    needs no read first."""

    def __init__(self, code: str, message: str, *, notes: list[dict[str, str]] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.notes = list(notes or ())


def active_annotations(record: Any) -> list[dict[str, Any]]:
    """The record's notes, copied so a caller cannot alter storage."""
    return deepcopy((record.metadata or {}).get(ANNOTATIONS_KEY) or [])


def annotation_previews(record: Any) -> list[dict[str, Any]]:
    """Copy only the scalar fields recall needs."""
    return [{key: note[key] for key in ('content', 'note_id', 'at')}
            for note in (record.metadata or {}).get(ANNOTATIONS_KEY) or []]


def build_note_entry(*, note_id: str, content: str, at: Any, client: str | None, model: str | None) -> dict[str, Any]:
    """One note as stored, with the revision its state derives."""
    written = format_time(at)
    return {
        'note_id': note_id,
        'revision': note_revision(note_id=note_id, content=content, client=client, model=model, at=written),
        'content': content,
        'client': client,
        'model': model,
        'at': written,
    }


def latest_change_order(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Presentation order: latest write first, the note id as the tie-break."""
    return sorted(entries, key=lambda entry: (parse_time(entry['at']), entry['note_id']), reverse=True)


__all__ = [
    'MORE_NOTES_HINT',
    'AnnotationError',
    'active_annotations',
    'annotation_previews',
    'build_note_entry',
    'latest_change_order',
]
