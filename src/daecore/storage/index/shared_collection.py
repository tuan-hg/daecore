"""Release of shared payloads that no retained root needs any more, in bounded steps."""
from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from heapq import nsmallest
from pathlib import Path

from daecore import file_probe
from daecore._atomic_file import publish_bytes
from daecore._exclusive_lock import acquire_lease
from daecore.file_read import read_bounded_regular
from daecore.storage.index.errors import SchemaMismatchError
from daecore.storage.index.shared_layout import BATCH_ROWS, bounded_window, root_id

_BATCH_BYTES = 8 << 20
_MAX_OBJECT_BYTES = 32 << 20
# One transaction over this many entries of a retired root takes well under a second on a cold disk.
RETIRED_BATCH_ROWS = 4096


@dataclass(frozen=True)
class CollectionStep:
    references_removed: int
    payload_bytes_removed: int
    root_removed: bool
    error: Exception | None = None


class CollectionDeferred(RuntimeError):
    """A payload cannot be retired inside the automatic work budget."""


def _affordable(connection, root, keys, *, retained=()):
    """Budget bodies actually eligible for deletion; retained references are cheap."""
    selected = []
    size = 0
    oversized = False
    for key in keys:
        row = None if key in retained else connection.execute(
            'SELECT length(data) FROM objects WHERE digest=? AND NOT EXISTS '
            '(SELECT 1 FROM root_objects WHERE digest=objects.digest AND root<>?)', (key, root),
        ).fetchone()
        length = int(row[0]) if row is not None else 0
        if length > _MAX_OBJECT_BYTES:
            oversized = True
            continue
        if selected and size + length > _BATCH_BYTES:
            break
        selected.append(key)
        size += length
    if not selected and oversized:
        raise CollectionDeferred('a shared payload exceeds the bounded automatic collection size')
    return selected


def _require_limit(limit: int, most: int) -> None:
    if type(limit) is not int or not 1 <= limit <= most:
        raise ValueError(f'collection limit must be between 1 and {most}')


def _owned_witness(catalog, root: str) -> Path:
    path = catalog.root_path(root)
    if file_probe.path_is_symlink(path):
        raise SchemaMismatchError('Shared retrieval root ownership is unsafe.')
    return path


def collect(catalog, root: str, *, limit: int = BATCH_ROWS) -> CollectionStep | None:
    """Release one bounded batch belonging to an explicitly retired root.

    The lifecycle selector owns fairness; this never selects a different root
    after a failure. Return None for a missing/live root. The inverse index
    checks remaining owners; no full-catalog mark scan runs per batch. A failed
    ownership-file deletion keeps the retired row as a retry anchor.
    """
    _require_limit(limit, RETIRED_BATCH_ROWS)
    with catalog._transaction() as conn:
        if conn.execute('SELECT 1 FROM roots WHERE id=? AND retired=1', (root_id(root),)).fetchone() is None:
            return None
    path = _owned_witness(catalog, root)
    if not file_probe.path_exists(path):
        return _drop_unwitnessed(catalog, root)
    keys, removed_bytes, committed = [], 0, False
    try:
        with acquire_lease(path, exclusive=True, create=False) as witness:
            if witness.read() != catalog._witness(root):
                raise SchemaMismatchError('Shared retrieval root ownership differs from its catalog.')
            keys, removed_bytes, finished = _release_batch(catalog, root, limit)
            committed = True
        if finished:
            # The retired state rejects new users after the lease closes.
            # Keep the retry row until witness and cursor removal succeed.
            path.unlink(missing_ok=True)
            remove_cursor(catalog, root)
            _delete_retired(catalog, root)
    except Exception as exc:  # noqa: BLE001 - late resource failures must retain confirmed committed progress
        if not committed:
            raise
        return CollectionStep(len(keys), removed_bytes, False, exc)
    return CollectionStep(len(keys), removed_bytes, finished)


def _drop_unwitnessed(catalog, root: str) -> CollectionStep:
    """A previous collection may have removed the witness then died before
    retiring its empty database row. Live references refuse it."""
    with catalog._transaction() as conn:
        if conn.execute('SELECT 1 FROM root_objects WHERE root=? LIMIT 1', (root,)).fetchone():
            raise SchemaMismatchError('Shared retrieval root ownership is missing.')
        remove_cursor(catalog, root)
        conn.execute('DELETE FROM roots WHERE id=? AND retired=1', (root,))
    return CollectionStep(0, 0, True)


def _delete_retired(catalog, root: str) -> None:
    with catalog._transaction() as conn:
        conn.execute('DELETE FROM roots WHERE id=? AND retired=1', (root,))


def _release_batch(catalog, root: str, limit: int) -> tuple[list[bytes], int, bool]:
    """Commit one batch. Returns its keys, the payload bytes it deleted and whether the root is now empty."""
    with catalog._lock:
        keys = _next_references(catalog, root, limit=limit)
        if keys:
            _advance_cursor(catalog, root, keys[-1])
    removed_bytes = 0
    with catalog._transaction() as conn:
        keys = _affordable(conn, root, keys)
        conn.executemany('DELETE FROM root_objects WHERE root=? AND digest=?', ((root, key) for key in keys))
        for key in keys:
            removed_bytes += _delete_unowned(conn, key)
        finished = conn.execute('SELECT 1 FROM root_objects WHERE root=? LIMIT 1', (root,)).fetchone() is None
    return keys, removed_bytes, finished


def _delete_unowned(conn, key: bytes) -> int:
    """Delete a payload that no root references any more. Returns the bytes it held."""
    if conn.execute('SELECT 1 FROM root_objects WHERE digest=? LIMIT 1', (key,)).fetchone() is not None:
        return 0
    payload = conn.execute('SELECT length(data) FROM objects WHERE digest=?', (key,)).fetchone()
    if payload is None:
        raise SchemaMismatchError('Shared retrieval reference points to missing data.')
    conn.execute('DELETE FROM objects WHERE digest=?', (key,))
    return payload[0]


def _cursor_path(catalog, root: str) -> Path:
    return catalog.root_path(root).with_suffix('.cursor')


def _stored_positions(path: Path) -> list[int]:
    """Two queue positions, never plaintext content fingerprints.

    Deleting/reusing that object can repeat or reorder inspection. The hint
    grants no deletion authority; each visit rechecks actual owners.
    """
    try:
        stored = read_bounded_regular(path, max_bytes=16)
        positions = [int.from_bytes(stored[start:start + 8], 'big') for start in (0, 8)]
        if len(stored) != 16 or any(position > 2**63 - 1 for position in positions):
            raise ValueError('invalid object position')
    except FileNotFoundError:
        return [0, 0]
    except (OSError, ValueError) as exc:
        raise SchemaMismatchError('Shared retrieval collection cursor is unreadable or malformed.') from exc
    return positions


def cursor(catalog, root: str, *, withdrawals: bool = False) -> bytes:
    """The payload the last inspection of this queue ended with, or nothing."""
    with catalog._lock:
        position = _stored_positions(_cursor_path(catalog, root))[int(withdrawals)]
        row = catalog._conn.execute('SELECT digest FROM objects WHERE object_id=?', (position,)).fetchone()
    return b'' if row is None else row[0]


def _advance_cursor(catalog, root: str, key: bytes, *, withdrawals: bool = False) -> None:
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError('collection cursor must be a payload digest')
    with catalog._lock:
        path = _cursor_path(catalog, root)
        positions = _stored_positions(path)
        row = catalog._conn.execute('SELECT object_id FROM objects WHERE digest=?', (key,)).fetchone()
        positions[int(withdrawals)] = row[0] if row is not None else 0
        if any(positions):
            publish_bytes(path, b''.join(int(position).to_bytes(8, 'big') for position in positions),
                          overwrite=True, owner_home=catalog.path.parent)
        else:
            path.unlink(missing_ok=True)


def remove_cursor(catalog, root: str) -> None:
    path = _cursor_path(catalog, root)
    _stored_positions(path)  # Unknown or linked bookkeeping is retained for review.
    path.unlink(missing_ok=True)


def _next_references(catalog, root: str, *, limit: int = BATCH_ROWS, pending: bool = False) -> list[bytes]:
    after = cursor(catalog, root)
    keys: list[bytes] = []
    for relation in ('>', '<='):
        keys.extend(row[0] for row in catalog._conn.execute(
            f'SELECT digest FROM root_objects WHERE root=? AND digest{relation}? '
            + ('AND pending=1 ' if pending else '') + 'ORDER BY digest LIMIT ?',
            (root, after, limit - len(keys)),
        ))
    return keys


def _idle_witnesses(directory: Path, after: str, limit: int) -> list[str]:
    """There is one witness per generation, never per payload. Bound each pass
    and use the same cursor for abandoned allocations so valid witnesses cannot
    permanently hide an orphan behind them."""
    with os.scandir(directory) as entries:
        return nsmallest(limit, (
            entry.name[:-5] for entry in entries
            if len(entry.name) == 37 and entry.name.endswith('.lock')
            and all(c in '0123456789abcdef' for c in entry.name[:-5])
            and entry.name[:-5] > after
        ))


def collection_candidates(catalog, *, limit: int = 8) -> list[str]:
    """The next bounded page of live, retired and unpublished root identities.

    The cursor commits before any root is inspected, so a busy or damaged
    root cannot starve later ones. Inspection belongs to the caller.
    """
    _require_limit(limit, BATCH_ROWS)
    with catalog._transaction() as conn:
        after = conn.execute('SELECT collection_cursor FROM catalog_identity WHERE id=1').fetchone()[0]
        roots = {row[0] for row in conn.execute('SELECT id FROM roots WHERE id>? ORDER BY id LIMIT ?', (after, limit))}
        candidates = sorted(roots.union(_idle_witnesses(catalog._root_directory, after, limit)))[:limit]
        conn.execute('UPDATE catalog_identity SET collection_cursor=? WHERE id=1',
                     (candidates[-1] if candidates else '',))
    # An empty page at the end is a cursor wrap, not proof that
    # cleanup has caught up. Revisit the first bounded window now.
    if not candidates and after:
        return collection_candidates(catalog, limit=limit)
    return candidates


def retire_orphan_witness(catalog, root: str) -> bool:
    """Give an idle unpublished witness the same durable retirement path."""
    if not file_probe.path_exists(catalog.root_path(root), follow_symlinks=False):
        return False
    with acquire_lease(_owned_witness(catalog, root), exclusive=True, create=False) as witness:
        if witness.read() != catalog._witness(root):
            raise SchemaMismatchError('Abandoned retrieval ownership differs from its catalog.')
        with catalog._transaction() as conn:
            if conn.execute('SELECT 1 FROM roots WHERE id=?', (root,)).fetchone():
                return False
            conn.execute('INSERT INTO roots(id,retired) VALUES(?,1)', (root,))
    return True


def pending_references(catalog, root: str) -> list[bytes]:
    with catalog._lock:
        return _next_references(catalog, root, pending=True)


def settle_references(catalog, root: str, references: Iterable[bytes], *, retained: set[bytes],
                      withdrawals: bool = False) -> tuple[int, list[bytes]]:
    """Budget, settle and return the exact keys safe to acknowledge.

    Selection shares the mutation transaction: another root cannot drop
    its reference between a cheap shared-body check and our deletion.
    """
    keys = bounded_window(references)
    if not retained.issubset(keys):
        raise ValueError('retained payloads must belong to the inspected batch')
    if keys:
        _advance_cursor(catalog, root, keys[-1], withdrawals=withdrawals)
    removed = 0
    with catalog._transaction() as conn:
        keys = _affordable(conn, root, keys, retained=retained)
        for key in keys:
            if key in retained:
                _keep_reference(conn, root, key)
            else:
                removed += _drop_reference(conn, root, key)
    return removed, keys


def _keep_reference(conn, root: str, key: bytes) -> None:
    if conn.execute('UPDATE root_objects SET pending=0 WHERE root=? AND digest=?', (root, key)).rowcount != 1:
        raise SchemaMismatchError('A retained generation is missing shared payload protection.')


def _drop_reference(conn, root: str, key: bytes) -> int:
    removed = conn.execute('DELETE FROM root_objects WHERE root=? AND digest=?', (root, key)).rowcount
    if conn.execute('SELECT 1 FROM root_objects WHERE digest=? LIMIT 1', (key,)).fetchone() is None:
        conn.execute('DELETE FROM objects WHERE digest=?', (key,))
    return removed
