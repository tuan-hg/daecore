"""Build current-shape annotation entries and their authoritative events for tests."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from daecore.memory.records.contracts import (
    MemoryEventType,
    annotation_revision,
    memory_event_id,
)
from daecore.memory.records.schema import (
    MemoryEvent,
    format_time,
    parse_time,
)


def make_annotation(
    content: str,
    *,
    event_id: str | None = None,
    citations: list[dict[str, Any]] | None = None,
    client: str | None = 'test',
    model: str | None = None,
    at: str = '2026-09-01T00:00:00Z',
) -> dict[str, Any]:
    """One active note entry as the record stores it; the revision follows its event."""
    pointer = event_id or memory_event_id()
    return {
        'event_id': pointer,
        'revision': annotation_revision(pointer),
        'content': content,
        'citations': [dict(entry) for entry in citations or []],
        'client': client,
        'model': model,
        'at': at,
    }


def make_annotated_event(record_id: str, entry: dict[str, Any], *, session: str | None = None) -> MemoryEvent:
    """The creation event a note entry denormalizes; identities and revisions agree."""
    created_at: datetime = parse_time(entry['at'])
    return MemoryEvent(
        record_id=record_id,
        event_type=MemoryEventType.ANNOTATED,
        created_at=created_at,
        reason='annotation added',
        event_id=entry['event_id'],
        metadata={
            'content': entry['content'],
            'citations': [dict(item) for item in entry['citations']],
            'revision': entry['revision'],
            'client': entry['client'],
            'model': entry['model'],
            'session': session,
        },
    )


def note_and_event(record_id: str, content: str, **overrides: Any) -> tuple[dict[str, Any], MemoryEvent]:
    """A matching note entry and creation event, stamped with one time."""
    entry = make_annotation(content, **overrides)
    if 'at' not in overrides:
        entry['at'] = format_time(parse_time(entry['at']))
    return entry, make_annotated_event(record_id, entry)


__all__ = ['make_annotated_event', 'make_annotation', 'note_and_event']
