"""Rollback and reclamation preserve current descriptors and refuse unknown layouts."""
import sqlite3
from contextlib import closing

import pytest

from daecore.storage.database import open_encrypted_db
from daecore.storage.index import connections, errors, shared_generations
from daecore.storage.index import key as index_key
from daecore.storage.index.payloads import IndexPayloads, reference_batches, unreferenced_payloads

KEY = b'r' * 32


def test_recovery_refuses_ambiguous_digest_storage():
    with closing(sqlite3.connect(':memory:')) as conn:
        conn.execute('CREATE TABLE search_atoms (text_sha256 TEXT, text_sha256_bytes BLOB)')
        with pytest.raises(errors.SchemaMismatchError, match='unambiguous'):
            list(reference_batches(conn))
        with pytest.raises(errors.SchemaMismatchError, match='unambiguous'):
            unreferenced_payloads(conn, [b'x' * 32])


@pytest.mark.usefixtures('artifact_prune_authority')
def test_snapshot_and_reclamation_preserve_every_current_reference(tmp_path, monkeypatch):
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
                hexadecimal = position == 2
                stored = name if hexadecimal or position >= 2 else name + '_bytes'
                ddl = f'{stored} {"TEXT" if hexadecimal else "BLOB"} PRIMARY KEY'
                if stored != name:
                    ddl += f', {name} TEXT GENERATED ALWAYS AS (lower(hex({stored}))) VIRTUAL'
                conn.execute(f'CREATE TABLE {table} ({ddl})')
                conn.execute(f'INSERT INTO {table} ({stored}) VALUES (?)', (key.hex() if hexadecimal else key,))
            conn.execute('CREATE TABLE documents(text_sha256_bytes BLOB)')
            conn.execute('INSERT INTO documents VALUES(NULL)')
            conn.execute('CREATE TABLE payload_withdrawals (reference TEXT PRIMARY KEY)')
            conn.commit()
            assert {key for batch in reference_batches(conn) for key in batch} == set(keys)
            conn.execute('INSERT INTO search_atoms (text_sha256_bytes) VALUES (NULL)')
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
    results = list(shared_generations.collect_shared_storage(source, seconds=60.0))
    assert [result.status for result in results] == ['changed'], results
    with closing(open_encrypted_db(catalog_path, KEY, mode='recovery-ro')) as catalog:
        assert catalog.execute('SELECT 1 FROM objects WHERE digest=?', (orphan,)).fetchone() is None
    with closing(connections.open_db_readonly(snapshot, encryption_key=KEY, allow_wal=True)) as copied:
        assert {key for batch in reference_batches(copied) for key in batch} == set(keys)
        assert copied.payloads.read(keys) == bodies


@pytest.mark.parametrize('layout', ['hex', 'missing_documents'])
def test_recovery_refuses_retired_descriptor_layouts(layout):
    with closing(sqlite3.connect(':memory:')) as conn:
        stored = 'text_sha256 TEXT' if layout == 'hex' else 'text_sha256_bytes BLOB'
        conn.execute(f'CREATE TABLE search_atoms ({stored})')
        conn.execute('CREATE TABLE chunk_parents(content_ref_bytes BLOB)')
        with pytest.raises(errors.SchemaMismatchError, match='current'):
            list(reference_batches(conn))
        with pytest.raises(errors.SchemaMismatchError, match='current'):
            unreferenced_payloads(conn, [b'x' * 32])
