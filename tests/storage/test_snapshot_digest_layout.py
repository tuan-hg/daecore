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
    tables = ('search_atoms', 'lexical_pending', 'vec_chunks', 'lexical_pages')
    names = ('text_sha256', 'text_sha256', 'embedding_ref', 'reference')
    bodies = [f'retained {table}'.encode() for table in tables]
    with closing(open_encrypted_db(source, KEY, durability='full')) as conn:
        with IndexPayloads(conn, source, KEY, initialize=True) as owner:
            keys = [owner.stage(body) for body in bodies]
            orphan = owner.stage(b'flushed but never referenced')
            owner.flush()
            catalog_path = owner.catalog.path
            for position, (table, name, key) in enumerate(zip(tables, names, keys, strict=True)):
                hexadecimal = position == 1
                stored = name if position >= 1 else name + '_bytes'
                ddl = f'{stored} {"TEXT" if hexadecimal else "BLOB"} PRIMARY KEY'
                if stored != name:
                    ddl += f', {name} TEXT GENERATED ALWAYS AS (lower(hex({stored}))) VIRTUAL'
                conn.execute(f'CREATE TABLE {table} ({ddl})')
                conn.execute(f'INSERT INTO {table} ({stored}) VALUES (?)', (key.hex() if hexadecimal else key,))
            conn.execute('CREATE TABLE documents(text_sha256_bytes BLOB, record_units_ref_bytes BLOB)')
            record_units = owner.stage(b'retained record units')
            owner.flush()
            keys.append(record_units)
            bodies.append(b'retained record units')
            conn.execute('INSERT INTO documents VALUES(NULL, ?)', (record_units,))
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
            assert any('SEARCH search_atoms USING' in step for step in plan), plan

    connections.snapshot_index_copy(source, snapshot)
    source.unlink()
    results = list(shared_generations.collect_shared_storage(source, seconds=60.0))
    assert [result.status for result in results] == ['changed'], results
    with closing(open_encrypted_db(catalog_path, KEY, mode='recovery-ro')) as catalog:
        assert catalog.execute('SELECT 1 FROM objects WHERE digest=?', (orphan,)).fetchone() is None
    with closing(connections.open_db_readonly(snapshot, encryption_key=KEY, allow_wal=True)) as copied:
        assert {key for batch in reference_batches(copied) for key in batch} == set(keys)
        assert copied.payloads.read(keys) == bodies


@pytest.mark.parametrize('layout', ['hex', 'missing_documents', 'parent_rows'])
def test_recovery_refuses_retired_descriptor_layouts(layout):
    with closing(sqlite3.connect(':memory:')) as conn:
        stored = 'text_sha256 TEXT' if layout == 'hex' else 'text_sha256_bytes BLOB'
        conn.execute(f'CREATE TABLE search_atoms ({stored})')
        if layout == 'parent_rows':
            # A predecessor's layout: every current reference column, and parent rows holding references of their own.
            conn.execute('CREATE TABLE documents(text_sha256_bytes BLOB, record_units_ref_bytes BLOB)')
            conn.execute('CREATE TABLE chunk_parents(content_ref_bytes BLOB)')
        with pytest.raises(errors.SchemaMismatchError, match='current'):
            list(reference_batches(conn))
        with pytest.raises(errors.SchemaMismatchError, match='current'):
            unreferenced_payloads(conn, [b'x' * 32])


def test_older_index_is_preserved_through_snapshot_sealing_and_rollback(tmp_path, monkeypatch):
    from daecore.storage.index.snapshots import (
        protect_snapshot_move,
        restore_families,
        snapshot_family,
    )

    source = tmp_path / 'index.db'
    monkeypatch.setattr(index_key, 'key_for_open', lambda **_: KEY)
    with closing(open_encrypted_db(source, KEY, durability='full')) as conn:
        with IndexPayloads(conn, source, KEY, initialize=True) as owner:
            reference = owner.stage(b'original indexed evidence')
            owner.flush()
            conn.execute('CREATE TABLE search_atoms(text_sha256_bytes BLOB)')
            conn.execute('INSERT INTO search_atoms VALUES(?)', (reference,))
            # The predecessor has document text, but no record-unit references.
            conn.execute('CREATE TABLE documents(text_sha256_bytes BLOB)')
            conn.commit()
    before = source.read_bytes()
    staging, sealed = tmp_path / '.preimage-stage', tmp_path / 'preimage'
    items = snapshot_family(source, staging / 'index')
    assert all(item['format'] == 'file' for item in items)
    assert (staging / 'index' / source.name).read_bytes() == before
    with protect_snapshot_move(staging, sealed, items=items):
        staging.rename(sealed)
    assert (sealed / 'index' / source.name).read_bytes() == before
    source.write_bytes(b'failed replacement')
    restore_families(items, sealed / 'index')
    assert source.read_bytes() == before
    with closing(connections.open_db_readonly(source, encryption_key=KEY, allow_wal=True)) as restored:
        assert restored.payloads.read([reference]) == [b'original indexed evidence']
