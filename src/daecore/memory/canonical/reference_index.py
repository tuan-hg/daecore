"""The durable reference index: rows rebuilt from stored bodies when their meaning changes."""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any

from daecore.memory.canonical import _rows
from daecore.memory.canonical.citation_index import write_record_citations
from daecore.memory.canonical.correction_references import index_names
from daecore.memory.canonical.errors import MemoryStoreIntegrityError, MemoryStoreWriteError
from daecore.memory.canonical.reference_cleanup import indexed_reference_rows
from daecore.memory.records.schema import MemoryEvent, MemoryRecord
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES

_DIRECT_STORE_MUTATION = INTERNAL_OPERATION_TYPES["canonical-store-mutation"]
DURABLE_REFERENCE_INDEX_REVISION = 11
"""Semantic revision of the reconstructible durable-reference projection.

Revision 11 includes references in correction decisions and their participants."""
_REFERENCE_INDEX_STATE_KEY = 'durable_reference_index_revision'


def reference_index_revision(conn: Any) -> int:
    row = conn.execute(
        'SELECT value FROM runtime_state WHERE key = ?',
        (_REFERENCE_INDEX_STATE_KEY,),
    ).fetchone()
    if row is None:
        return 0
    try:
        revision = int(row[0])
    except (TypeError, ValueError) as exc:
        raise MemoryStoreIntegrityError(
            'durable reference-index revision is malformed'
        ) from exc
    if revision < 0:
        raise MemoryStoreIntegrityError(
            'durable reference-index revision cannot be negative'
        )
    if revision > DURABLE_REFERENCE_INDEX_REVISION:
        raise MemoryStoreIntegrityError(
            'the durable reference index was written by a newer runtime'
        )
    return revision


def stored_reference_rows(raw_payload: Any, *, event: bool = False) -> set[tuple[str, str, str]]:
    """The rows the index keeps for one stored payload, whether or not it still decodes.

    A held record's payload no longer decodes, but erasure and undo must still find
    the references its text and structure give, so they stay indexed; a payload too
    damaged to give any keeps none.
    """
    try:
        payload = json.loads(raw_payload)
        return indexed_reference_rows(payload, event=event) if isinstance(payload, dict) else set()
    except (KeyError, TypeError, ValueError, RecursionError):
        return set()


def _reindex(conn: Any, rows: Iterable[Any], *, owner_kind: str, owner_column: str, event: bool,
             decode: Callable, write: Callable | None = None) -> None:
    """Index each payload's references, and with ``write`` its citations."""
    for row in rows:
        references = stored_reference_rows(row['payload'], event=event)
        try:
            payload = json.loads(row['payload'])
            if isinstance(payload, dict):
                decode(payload)
                if write is not None:
                    write(conn, payload)
        except (KeyError, TypeError, ValueError, RecursionError):
            pass  # Malformed citations cannot be navigated; the references above stay indexed.
        _rows.replace_reference_index(
            conn,
            owner_kind=owner_kind,
            owner_id=str(row[owner_column]),
            references=references,
        )


def rebuild_reference_index(conn: Any) -> bool:
    """Rebuild the derived index under the caller's write transaction.

    The index is reconstructible state, so a semantic change advances one
    durable revision and rebuilds through this permanent mechanism. Invalid
    payloads contribute no rows: they are already withheld by their own
    hold/event integrity path and cannot be served as evidence.
    """

    if reference_index_revision(conn) == DURABLE_REFERENCE_INDEX_REVISION:
        return False
    conn.execute('DELETE FROM durable_reference_index')
    conn.execute('DELETE FROM canonical_citations')
    _reindex(conn, conn.execute('SELECT id, document AS payload FROM records ORDER BY id'), owner_kind='record', owner_column='id',
             event=False, decode=MemoryRecord.from_dict, write=write_record_citations)
    _reindex(conn, conn.execute('SELECT event_id, payload FROM events ORDER BY rowid'), owner_kind='event',
             owner_column='event_id', event=True, decode=MemoryEvent.from_dict)
    for (key,) in conn.execute('SELECT operation_key FROM correction_operations'):
        index_names(conn, key)
    conn.execute(
        'INSERT INTO runtime_state(key, value) VALUES (?, ?) '
        'ON CONFLICT(key) DO UPDATE SET value=excluded.value',
        (_REFERENCE_INDEX_STATE_KEY, str(DURABLE_REFERENCE_INDEX_REVISION)),
    )
    return True


def converge_reference_index(conn: Any) -> None:
    """Bring the derived index to the current body/reference policy once."""

    if reference_index_revision(conn) == DURABLE_REFERENCE_INDEX_REVISION:
        return
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=_DIRECT_STORE_MUTATION,
        authority=Authority.CANONICAL_STORE,
        effect=Effect.MUTATE,
    ):
        try:
            conn.execute('BEGIN IMMEDIATE')
        except Exception as exc:  # noqa: BLE001 - translate driver lock errors
            if 'locked' in str(exc).lower() or 'busy' in str(exc).lower():
                raise MemoryStoreWriteError(
                    'the durable reference index needs a one-time rebuild, '
                    'but another process is using the memory store; retry '
                    'after that operation finishes'
                ) from exc
            raise
        try:
            rebuild_reference_index(conn)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


__all__ = [
    'DURABLE_REFERENCE_INDEX_REVISION',
    'converge_reference_index',
    'rebuild_reference_index',
    'reference_index_revision',
]
