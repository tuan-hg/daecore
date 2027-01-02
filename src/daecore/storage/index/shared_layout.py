"""The shared payload catalog's tables, and the names and limits that all of its parts use."""
from __future__ import annotations

import os
from collections.abc import Iterable
from functools import cache
from itertools import islice
from pathlib import Path

from daecore.storage.index.errors import SchemaMismatchError

BATCH_ROWS = 512
_DDL = (
    'CREATE TABLE catalog_identity (id INTEGER PRIMARY KEY CHECK(id=1), '
    "identity TEXT NOT NULL, collection_cursor TEXT NOT NULL DEFAULT '')",
    # Payloads are often larger than an index B-tree's inline cell limit.
    # A rowid table avoids an overflow page per ordinary passage/vector;
    # the narrow unique digest index still owns content-addressed lookup.
    'CREATE TABLE objects (object_id INTEGER PRIMARY KEY, '
    'digest BLOB NOT NULL UNIQUE CHECK(length(digest)=32), '
    "data BLOB NOT NULL CHECK(typeof(data)='blob'))",
    'CREATE TABLE roots (id TEXT PRIMARY KEY, retired INTEGER NOT NULL DEFAULT 0 '
    "CHECK(retired IN (0,1)), CHECK(length(id)=32 AND id NOT GLOB '*[^0-9a-f]*')) WITHOUT ROWID",
    'CREATE INDEX retired_roots ON roots(retired,id)',
    'CREATE TABLE root_objects (root TEXT NOT NULL REFERENCES roots(id), '
    'digest BLOB NOT NULL REFERENCES objects(digest), pending INTEGER NOT NULL DEFAULT 1 CHECK(pending IN (0,1)), '
    'PRIMARY KEY(root,digest)) WITHOUT ROWID',
    'CREATE INDEX object_roots ON root_objects(digest,root)',
    'CREATE INDEX pending_root_objects ON root_objects(root,digest) WHERE pending=1',
    'CREATE TABLE root_files (root TEXT NOT NULL REFERENCES roots(id), '
    'path TEXT NOT NULL, PRIMARY KEY(root,path)) WITHOUT ROWID',
    'CREATE TABLE text_atoms (atom_id INTEGER PRIMARY KEY AUTOINCREMENT, '
    'digest BLOB NOT NULL UNIQUE REFERENCES objects(digest) ON DELETE CASCADE)',
    'CREATE TRIGGER immutable_objects BEFORE UPDATE ON objects '
    'WHEN NEW.digest<>OLD.digest OR daecore_payload_hash(NEW.data)<>OLD.digest '
    'OR daecore_payload_hash(OLD.data)=OLD.digest BEGIN '
    "SELECT RAISE(ABORT,'shared payloads are immutable'); END",
)
# Present only while an operation owns undo work. Each row records an insertion
# that actually happened on the importing writer's connection.
ACQUISITIONS = ('CREATE TABLE publication_acquisitions (operation TEXT NOT NULL, root TEXT NOT NULL, '
                'kind TEXT NOT NULL, digest BLOB NOT NULL, PRIMARY KEY(operation,root,kind,digest)) WITHOUT ROWID')


@cache
def _definitions(with_acquisitions: bool) -> dict[str, str]:
    from daecore.sqlite_identity import sql_contract_tokens

    statements = (*_DDL, ACQUISITIONS) if with_acquisitions else _DDL
    return {sql_contract_tokens(statement)[2]: statement for statement in statements}


def has_tables(conn) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' LIMIT 1").fetchone() is not None


def create_tables(conn, identity: str) -> None:
    for statement in _DDL:
        conn.execute(statement)
    conn.execute('INSERT INTO catalog_identity(id,identity) VALUES(1,?)', (identity,))


def require_current_tables(conn) -> None:
    """Refuse a catalog whose tables differ from the ones this version creates."""
    rows = conn.execute("SELECT name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
    if not rows:
        raise SchemaMismatchError('Shared retrieval catalog is empty; rebuild the search index.')
    observed = dict(rows)
    expected = _definitions('publication_acquisitions' in observed)
    # A trigger and a table may share a name, so the number of rows counts too.
    if len(rows) != len(expected) or observed.keys() != expected.keys() or not all(
        _same_definition(actual, expected[name]) for name, actual in observed.items()
    ):
        raise SchemaMismatchError('Shared retrieval catalog layout is invalid; rebuild the search index.')
    if conn.execute('PRAGMA auto_vacuum').fetchone()[0] != 2:
        raise SchemaMismatchError('Shared retrieval catalog cannot reclaim freed pages; rebuild the search index.')


def _same_definition(actual: str, expected: str) -> bool:
    """The usual spelling is the one Daecore created, so only another one is compared by its tokens."""
    from daecore.sqlite_identity import sql_contract_tokens

    return actual == expected or sql_contract_tokens(actual) == sql_contract_tokens(expected)


def read_identity(conn) -> str:
    row = conn.execute('SELECT identity FROM catalog_identity WHERE id=1').fetchone()
    if row is None:
        raise SchemaMismatchError('Shared retrieval catalog identity is missing; rebuild the search index.')
    try:
        return root_id(row[0])
    except ValueError as exc:
        raise SchemaMismatchError('Shared retrieval catalog identity is invalid.') from exc


def root_id(value: str) -> str:
    if not isinstance(value, str) or len(value) != 32 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('invalid retrieval root identity')
    return value


def bounded_window(values: Iterable) -> list:
    result = list(islice(values, BATCH_ROWS + 1))
    if len(result) > BATCH_ROWS:
        raise ValueError(f'shared payload operations accept at most {BATCH_ROWS} entries per batch')
    return result


def reference_window(references: Iterable[bytes]) -> list[bytes]:
    keys = bounded_window(references)
    if any(type(key) is not bytes or len(key) != 32 for key in keys):
        raise ValueError('invalid shared retrieval payload reference')
    return keys


def path_locator(path: Path, parent: Path) -> str:
    """Keep a movable directory relative; different volumes need an absolute path."""
    try:
        return os.path.relpath(path.resolve(), parent.resolve())
    except ValueError:
        return str(path.resolve())
