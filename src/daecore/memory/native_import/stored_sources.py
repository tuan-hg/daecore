"""What the store holds for one connected source, and moving it to another source identity."""
from __future__ import annotations

from daecore.memory.native_import.reconcile import _path_within_or_equal
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.origin_rights import SOURCE_ID_KEY, SOURCE_PATH_KEY
from daecore.memory.records.schema import MemoryEvent
from daecore.memory.store import MemoryStore
from daecore.time_utils import utc_now


def native_source_identities(store: MemoryStore, consent_key: str, *, held: bool = False) -> frozenset[str]:
    """The source identities one consent unit's readable mirrors carry, or with ``held`` its held ones."""
    return store.database.native_source_identities(consent_key, held=held)


def native_paths_outside(store: MemoryStore, consent_key: str, folders) -> tuple[str, ...]:
    """The stored files of one consent unit's readable mirrors that lie in none of ``folders``, sorted."""
    folders = tuple(folders)
    return tuple(sorted({
        path for record in store.database.read_native_source_records(consent_key).values()
        if isinstance(path := record.metadata.get(SOURCE_PATH_KEY), str)
        and not any(_path_within_or_equal(path, folder) for folder in folders)
    }))


def move_native_source(store: MemoryStore, consent_key: str, from_id: str, to_id: str) -> int:
    """Move a consent unit's mirrors recorded under ``from_id``, and their files, to ``to_id``; return how many.

    Each memory keeps its id, incarnation, words and notes; only the identity it names changes. A file both
    identities hold keeps its later version, and the other version's memories wait for withdrawal.
    """
    from daecore.memory.records.validation import validate_record

    with store._locked():
        now = utc_now()
        records = [record for record in store.database.read_native_source_records(consent_key).values()
                   if record.metadata.get(SOURCE_ID_KEY) == from_id]
        if not records:
            return 0  # A file record always lists a memory, so none is left to move either.
        for record in records:
            record.metadata[SOURCE_ID_KEY] = to_id
            record.updated_at = now
            validate_record(record)
        store.database.require_write_time([record.id for record in records], now)
        events = [MemoryEvent(record_id=record.id, event_type=MemoryEventType.CREATED, created_at=now,
                              reason='native external memory moved to its source identity') for record in records]
        store.database.commit_native_source_move(records, events, from_id=from_id, to_id=to_id)
    return len(records)
