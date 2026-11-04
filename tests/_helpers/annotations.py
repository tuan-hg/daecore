"""Build current-shape note entries for tests."""
from __future__ import annotations

from typing import Any

from daecore.memory.records.annotations import build_note_entry
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.contracts import new_note_id
from daecore.memory.records.schema import parse_time


def make_annotation(
    content: str,
    *,
    note_id: str | None = None,
    client: str | None = 'test',
    model: str | None = None,
    at: str = '2026-09-01T00:00:00Z',
) -> dict[str, Any]:
    """One note as the record stores it, with the revision its state derives."""
    return build_note_entry(note_id=note_id or new_note_id(), content=content, at=parse_time(at),
                            author=MemoryAuthor(client=client, model=model))


__all__ = ['make_annotation']
