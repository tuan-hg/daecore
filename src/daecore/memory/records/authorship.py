"""Reading a memory's authorship chain: who wrote, corrected and reverted it."""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryRecord

# Authorship chain lives in metadata: no current reader filters on it.
# — revert keys off `correction_id`, authority is trivial — so a first-class
# column would be blast-radius with no consumer. Promote to a column if a future
# reader needs to query by author.
AUTHORS_KEY = 'authors'


def author_chain(record: MemoryRecord) -> list[dict[str, Any]]:
    return list((record.metadata or {}).get(AUTHORS_KEY) or [])


def standing_correction_id(metadata: Mapping[str, Any]) -> str | None:
    """The last correction still retiring a record; a later revert clears it."""
    for entry in reversed(metadata.get(AUTHORS_KEY) or ()):
        if entry.get('action') in ('superseded', 'reverted'):
            return entry.get('correction_id') if entry['action'] == 'superseded' else None
    return None


__all__ = ['AUTHORS_KEY', 'author_chain', 'standing_correction_id']
