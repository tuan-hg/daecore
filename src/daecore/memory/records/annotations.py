"""Notes: bounded, editable remarks kept on a memory as its current state.

A note is a separately attributable statement about its parent memory, named
by its own id. An edit overwrites it and a withdrawal deletes it; no version
is retained, so a note is either there or gone.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, NotRequired, TypedDict

from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.contracts import ANNOTATIONS_KEY, note_revision
from daecore.memory.records.schema import format_time
from daecore.time_utils import parse_time

MORE_NOTES_HINT = 'Not all notes shown; inspect for every note.'


class NotePreview(TypedDict):
    note_id: str
    content: str
    at: str


class NoteDisclosure(TypedDict):
    """One memory's notes as every reply that shows the memory discloses them.

    ``total`` counts its active notes and ``items`` holds the notes shown,
    latest change first; a reply leaves an empty ``items`` out. ``hint``
    appears exactly while some are not shown. A memory without notes carries
    no disclosure, so its absence means none.
    """

    total: int
    items: NotRequired[list[NotePreview]]
    hint: NotRequired[str]


def note_preview_block(notes, *, shown: int = 0) -> NoteDisclosure | None:
    """The disclosure for a memory holding ``notes``; ``shown`` counts notes
    its entry already shows outside ``items``."""
    if not notes:
        return None
    block: NoteDisclosure = {'total': len(notes), 'items': []}
    set_note_hint(block, shown)
    return block


def set_note_hint(block: NoteDisclosure, shown: int) -> None:
    """Keep the hint exactly while fewer than ``total`` notes are shown."""
    if shown < block['total']:
        block['hint'] = MORE_NOTES_HINT
    else:
        block.pop('hint', None)


class AnnotationError(ValueError):
    """A note request cannot be applied as asked; ``code`` is stable. ``notes``
    holds the memory's notes when it is full, so editing or withdrawing one
    needs no read first. ``memory_id`` names a retired memory the refusal
    describes."""

    def __init__(self, code: str, message: str, *, notes: list[dict[str, str]] | None = None,
                 memory_id: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.notes = list(notes or ())
        self.memory_id = memory_id


def active_annotations(record: Any) -> list[dict[str, Any]]:
    """The record's notes, copied so a caller cannot alter storage."""
    return deepcopy((record.metadata or {}).get(ANNOTATIONS_KEY) or [])


def annotation_count(record: Any) -> int:
    """Count active notes without copying their bodies or author metadata."""
    return len((record.metadata or {}).get(ANNOTATIONS_KEY) or ())


def annotation_previews(record: Any) -> list[dict[str, Any]]:
    """Copy only the scalar fields recall needs."""
    return [{key: note[key] for key in ('content', 'note_id', 'at')}
            for note in (record.metadata or {}).get(ANNOTATIONS_KEY) or []]


def build_note_entry(*, note_id: str, content: str, at: Any, author: MemoryAuthor) -> dict[str, Any]:
    """One note as stored, with the revision its state derives."""
    written = format_time(at)
    return {
        'note_id': note_id,
        'revision': note_revision(note_id=note_id, content=content, client=author.client, model=author.model,
                                  at=written),
        'content': content,
        'client': author.client,
        'model': author.model,
        'at': written,
    }


def latest_change_order(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Presentation order: latest write first, the note id as the tie-break."""
    return sorted(entries, key=lambda entry: (parse_time(entry['at']), entry['note_id']), reverse=True)


# A correction lists the notes its retired memories keep, latest first, up to this many in all.
NOTES_LEFT_SHOWN = 16


def notes_left(records) -> dict[str, NoteDisclosure]:
    """The notes each retired memory keeps, by its id. Notes describe a memory's own wording, so none moves
    to a replacement. Each memory with notes shows its count and, across all of them, up to
    ``NOTES_LEFT_SHOWN`` notes, latest first; one with notes left unshown carries the hint."""
    left: dict[str, NoteDisclosure] = {}
    room = NOTES_LEFT_SHOWN
    for record in records:
        notes = latest_change_order(annotation_previews(record))
        if not notes:
            continue
        shown = notes[:room]
        room -= len(shown)
        block: NoteDisclosure = {'total': len(notes)}
        if shown:
            block['items'] = shown
        set_note_hint(block, len(shown))
        left[record.id] = block
    return left


__all__ = [
    'MORE_NOTES_HINT',
    'NOTES_LEFT_SHOWN',
    'AnnotationError',
    'NoteDisclosure',
    'NotePreview',
    'active_annotations',
    'annotation_previews',
    'build_note_entry',
    'latest_change_order',
    'note_preview_block',
    'notes_left',
    'set_note_hint',
]
