"""Rollback and reclamation preserve descriptors across digest storage changes."""
import sqlite3
from contextlib import closing

import pytest

from daecore.storage.database.encrypted import open_encrypted_db
from daecore.storage.index import connections, errors
from daecore.storage.index import key as index_key
from daecore.storage.index.payloads import IndexPayloads, reference_batches, unreferenced_payloads
from daecore.storage.index.shared_generations import reconcile_files
from daecore.storage.index.shared_objects import SharedObjects

KEY = b'r' * 32


def test_recovery_refuses_ambiguous_digest_storage():
    with closing(sqlite3.connect(':memory:')) as conn:
        conn.execute('CREATE TABLE search_atoms (text_sha256 TEXT, text_sha256_bytes BLOB)')
        with pytest.raises(errors.SchemaMismatchError, match='unambiguous'):
            list(reference_batches(conn))
        with pytest.raises(errors.SchemaMismatchError, match='unambiguous'):
            unreferenced_payloads(conn, [b'x' * 32])


@pytest.mark.parametrize('stored_hex', [True, False])
def test_snapshot_and_reclamation_read_the_descriptors_own_digest_layout(tmp_path, monkeypatch, stored_hex):
    """A predecessor's physical TEXT columns and the current BLOB/hex-view
    layout both remain readable for recovery, without serving an old index."""
    source, snapshot = tmp_path / 'source.db', tmp_path / 'rollback.db'
    monkeypatch.setattr(index_key, 'key_for_open', lambda **_: KEY)
    tables = ('search_atoms', 'chunk_parents', 'lexical_pending', 'vec_chunks', 'lexical_pages')
    names = ('text_sha256', 'content_ref', 'text_sha256', 'embedding_ref', 'reference')
    bodies = [f'retained {table}'.encode() for table in tables]
    with closing(open_encrypted_db(source, KEY, durability='full')) as conn:
        with IndexPayloads(conn, source, KEY, initialize=True) as owner:
            keys = [owner.stage(body) for body in bodies]
            orphan = owner.stage(b'flushed but never referenced')
            owner.flush()
            catalog_path = owner.catalog.path
            for position, (table, name, key) in enumerate(zip(tables, names, keys, strict=True)):
                hexadecimal = position == 2 or position < 2 and stored_hex
                stored = name if hexadecimal or position >= 2 else name + '_bytes'
                ddl = f'{stored} {"TEXT" if hexadecimal else "BLOB"} PRIMARY KEY'
                if stored != name:
                    ddl += f', {name} TEXT GENERATED ALWAYS AS (lower(hex({stored}))) VIRTUAL'
                conn.execute(f'CREATE TABLE {table} ({ddl})')
                conn.execute(f'INSERT INTO {table} ({stored}) VALUES (?)', (key.hex() if hexadecimal else key,))
            conn.execute('CREATE TABLE payload_withdrawals (reference TEXT PRIMARY KEY)')
            conn.commit()
            assert {key for batch in reference_batches(conn) for key in batch} == set(keys)
            digest_column = 'text_sha256' if stored_hex else 'text_sha256_bytes'
            conn.execute(f'INSERT INTO search_atoms ({digest_column}) VALUES (NULL)')
            with pytest.raises(errors.SchemaMismatchError, match='invalid shared-payload reference'):
                list(reference_batches(conn))
            conn.rollback()
            statements = []
            conn.set_trace_callback(statements.append)
            assert unreferenced_payloads(conn, [*keys, orphan]) == {orphan}
            conn.set_trace_callback(None)
            query = next(sql for sql in statements if sql.startswith('WITH requested'))
            plan = [row[3] for row in conn.execute('EXPLAIN QUERY PLAN ' + query)]
            for table in tables[:2]:
                assert any(f'SEARCH {table} USING' in step for step in plan), plan

    connections.snapshot_index_copy(source, snapshot)
    source.unlink()
    with SharedObjects(catalog_path, KEY) as catalog:
        for _ in range(6):
            assert not reconcile_files(catalog, KEY).failures
            while catalog.collect() is not None:
                pass
        assert catalog._conn.execute('SELECT 1 FROM objects WHERE digest=?', (orphan,)).fetchone() is None
    with closing(connections.open_db_readonly(snapshot, encryption_key=KEY, allow_wal=True)) as copied:
        assert {key for batch in reference_batches(copied) for key in batch} == set(keys)
        assert copied.payloads.read(keys) == bodies
