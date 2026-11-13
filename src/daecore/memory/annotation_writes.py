"""Notes on a memory: additive context that leaves its words, lifecycle and ranking alone.

A note is current state on the record, named by its own id, and records no
event. Each write here reads its target under the commit lock and goes through
the commit step corrections use, without queueing projection work.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from daecore.memory.correction import commit_under_lock
from daecore.memory.correction_errors import CorrectionError
from daecore.memory.records.annotations import (
    AnnotationError,
    active_annotations,
    build_note_entry,
)
from daecore.memory.records.authorship import UNATTRIBUTED, MemoryAuthor
from daecore.memory.records.contracts import (
    ANNOTATION_CONTENT_MAX,
    ANNOTATIONS_CAP,
    ANNOTATIONS_KEY,
    new_note_id,
)
from daecore.memory.records.origin_rights import is_annotate_denied
from daecore.memory.records.schema import MemoryRecord


def _set_active_annotations(record: MemoryRecord, entries: list[dict[str, Any]]) -> None:
    meta = dict(record.metadata or {})
    if entries:
        meta[ANNOTATIONS_KEY] = entries
    else:
        meta.pop(ANNOTATIONS_KEY, None)
    record.metadata = meta


def _note_content(content: str | None) -> str:
    content = (content or '').strip()
    if not content:
        raise CorrectionError('annotate requires non-empty content')
    if len(content) > ANNOTATION_CONTENT_MAX:
        raise CorrectionError(
            f'annotation content exceeds {ANNOTATION_CONTENT_MAX} characters'
        )
    return content


def _annotation_target(get_record: Callable[[str], MemoryRecord | None], target_id: str) -> MemoryRecord:
    """The note's parent, read under the commit lock and checked for eligibility."""
    target = get_record(target_id)
    if target is None:
        raise CorrectionError(f'annotate target {target_id!r} not found')
    from daecore.memory.consent import imported_record_is_eligible

    if not imported_record_is_eligible(target):
        raise CorrectionError(
            f'{target_id!r} belongs to a disconnected native source'
        )
    if is_annotate_denied(target):
        raise CorrectionError(
            f'{target_id!r} is source-anchored ({target.origin.value}); its '
            'content re-syncs from a source document, so an annotation would be '
            'lost on reindex — cite the source from a note on owned memory instead'
        )
    return target


def _active_note(target: MemoryRecord, note_id: str, *, revision: str) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    """Locate one note by its id and check its revision."""
    active = active_annotations(target)
    for index, entry in enumerate(active):
        if entry['note_id'] == note_id:
            if entry['revision'] != revision:
                raise AnnotationError(
                    'annotation_revision_stale',
                    f'note {note_id} on {target.id} has changed; inspect the memory for the '
                    "note's current text and revision, then decide again",
                )
            return active, index, entry
    raise AnnotationError('annotation_unknown', f'{note_id} is not a note of {target.id}')


def _note_result(target: MemoryRecord, outcome: str, entry: dict[str, Any] | None, active_count: int) -> dict[str, Any]:
    return {
        'target_id': target.id,
        'outcome': outcome,
        'note_id': entry['note_id'] if entry else None,
        'note_revision': entry['revision'] if entry else None,
        'annotation_count': active_count,
    }


def _require_annotation_room(target: MemoryRecord, active: list[dict[str, Any]]) -> None:
    if len(active) >= ANNOTATIONS_CAP:
        raise AnnotationError(
            'annotation_capacity',
            f'{target.id} carries {len(active)} notes, the most a memory holds; '
            'edit or withdraw one of the notes listed before adding another',
            notes=[{'note_id': entry['note_id'], 'note_revision': entry['revision']} for entry in active],
        )


def annotate_record(
    store: Any,
    target_id: str,
    *,
    content: str,
    expected_revisions: dict[str, str],
    author: MemoryAuthor = UNATTRIBUTED,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Add one note to a coherent memory without rewriting its content.

    The note is current state on the record, named by its own id; no event
    records it. A note identical in text to one already there is reported
    ``unchanged``; a distinct addition at four notes is refused, never
    evicting an existing note. Content, lifecycle, facet confidence, and
    ranking are untouched.
    """
    content = _note_content(content)

    def _mutate(get_record, now):
        target = _annotation_target(get_record, target_id)
        active = active_annotations(target)
        for entry in active:
            if entry['content'] == content:
                return [], _note_result(target, 'unchanged', entry, len(active)), []
        _require_annotation_room(target, active)
        entry = build_note_entry(note_id=new_note_id(), content=content, at=now, author=author)
        active.append(entry)
        _set_active_annotations(target, active)
        # A note keeps its own timestamp, so annotating leaves ``updated_at``
        # unchanged; that also keeps annotation from reordering retrieval history.
        return [], _note_result(target, 'annotated', entry, len(active)), [target]

    return commit_under_lock(
        store,
        _mutate,
        now=now,
        enqueue_projection=False,
        reviewed_ids=(target_id,),
        expected_revisions=expected_revisions,
    )


def edit_annotation(
    store: Any,
    target_id: str,
    *,
    note_id: str,
    note_revision: str,
    content: str,
    expected_revisions: dict[str, str],
    author: MemoryAuthor = UNATTRIBUTED,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Overwrite one note's text under its revision; the earlier text is gone.

    A stale revision refuses without change. The editor becomes the note's
    writer, and the note keeps its id.
    """
    content = _note_content(content)

    def _mutate(get_record, now):
        target = _annotation_target(get_record, target_id)
        active, index, current = _active_note(target, note_id, revision=note_revision)
        if current['content'] == content:
            return [], _note_result(target, 'unchanged', current, len(active)), []
        entry = build_note_entry(note_id=current['note_id'], content=content, at=now, author=author)
        active[index] = entry
        _set_active_annotations(target, active)
        return [], _note_result(target, 'edited', entry, len(active)), [target]

    return commit_under_lock(
        store, _mutate, now=now, enqueue_projection=False,
        reviewed_ids=(target_id,), expected_revisions=expected_revisions,
    )


def withdraw_annotation(
    store: Any,
    target_id: str,
    *,
    note_id: str,
    note_revision: str,
    expected_revisions: dict[str, str],
    now: datetime | None = None,
) -> dict[str, Any]:
    """Delete one note under its revision; nothing of it is retained."""

    def _mutate(get_record, now):
        target = _annotation_target(get_record, target_id)
        active, index, current = _active_note(target, note_id, revision=note_revision)
        del active[index]
        _set_active_annotations(target, active)
        # A deleted note has no revision left to hand back.
        withdrawn = {'note_id': current['note_id'], 'revision': None}
        return [], _note_result(target, 'withdrawn', withdrawn, len(active)), [target]

    return commit_under_lock(
        store, _mutate, now=now, enqueue_projection=False,
        reviewed_ids=(target_id,), expected_revisions=expected_revisions,
    )


__all__ = ['annotate_record', 'edit_annotation', 'withdraw_annotation']
