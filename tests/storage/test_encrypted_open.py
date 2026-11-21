"""Encrypted-storage coverage for open_encrypted_db / verify_page_integrity.

Every test works under pytest's ``tmp_path``; live ``~/.daecore`` is never
touched.
"""
from __future__ import annotations

import sqlite3
import sys
from collections import Counter
from contextlib import closing, contextmanager
from itertools import batched
from types import SimpleNamespace

import pytest

from tests._helpers.processes import PROCESS_START

pytestmark = pytest.mark.ci


def test_projection_writer_prepares_its_repeated_inserts_once(tmp_path):
    from daecore.memory.index_projection import project_selected
    from daecore.storage.index import chunk_projection, connections
    from tests._helpers.records import make_record

    inserts = ('chunks', 'chunk_search_atoms', 'vec_chunks')
    prepared = Counter()

    def authorize(action, table, column, database, trigger):
        if action == sqlite3.SQLITE_INSERT and trigger is None and table in inserts:
            prepared[table] += 1
        return sqlite3.SQLITE_OK

    def embed(texts, *, batch_size, parallel):
        return ([float(text.split()[-1]), 1.] for text in texts)

    embedder = SimpleNamespace(session=lambda: SimpleNamespace(embed=embed))
    with closing(connections.open_db(tmp_path / 'index.db', encryption_key=b'i' * 32)) as conn:
        conn.set_authorizer(authorize)
        chunk_projection.init_schema(conn, embed_dim=2)
        prepared.clear()
        records = (make_record(f'Memory {i}') for i in range(513))
        for batch in batched(records, 64):
            project_selected(conn, batch, embedder=embedder, citation_roots={})
        conn.commit()
        assert conn.execute('SELECT COUNT(DISTINCT embedding_ref) FROM vec_chunks').fetchone()[0] == 513
        assert prepared == dict.fromkeys(inserts, 1)


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('immutable', [False, True], ids=['recovery-ro', 'snapshot-ro'])
def test_validated_store_reader_prepares_each_batch_lookup_once(tmp_path, immutable):
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.canonical.store_schema import (
        open_store_snapshot,
        read_encrypted_store_identity,
    )
    from tests._helpers.records import make_created_event, make_record

    key = b'r' * 32
    record = make_record('A saved memory to look up.')
    with closing(CanonicalDatabase(tmp_path, key)) as writer:
        writer.commit_remember(record, make_created_event(record.id))
        path = writer.store_path

    prepared = 0

    def authorize(action, table, column, database, trigger):
        nonlocal prepared
        if action == sqlite3.SQLITE_READ and (table, column) == ('records', 'content'):
            prepared += 1
        return sqlite3.SQLITE_OK

    with open_store_snapshot(path, key, immutable=immutable) as reader:
        assert read_encrypted_store_identity(reader)['record_count'] == 1
        reader.set_authorizer(authorize)
        # Different batch lengths give SQLite different SQL to prepare.
        for _ in range(2):
            for width in range(1, 65):
                marks = ','.join('?' for _ in range(width))
                rows = reader.execute(f'SELECT content FROM records WHERE id IN ({marks})', [record.id] * width)
                assert [row[0] for row in rows] == [record.content]
        assert prepared == 64


@pytest.fixture(params=['canonical', 'assurance', 'erasure'])
def authoritative_store(request, tmp_path, canonical_store_authority):
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority, ErasureAuthorityError
    from daecore.memory.canonical.store_schema import EncryptedSchemaMismatchError
    from daecore.security.key_material import derive_erasure_ledger_key
    from daecore.storage.encrypted_meta_schema import EncryptedMetaSchemaMismatchError
    from daecore.storage.meta_store import MetaStore

    kind = request.param
    key = b'a' * 32
    if kind == 'canonical':
        path = tmp_path / 'store.enc'
        stamp = "UPDATE daecore_meta SET value='999' WHERE key='encrypted_schema_version'"
        error = EncryptedSchemaMismatchError
    elif kind == 'assurance':
        path = tmp_path / 'meta.enc'
        stamp = "UPDATE daecore_meta SET value='999' WHERE key='encrypted_meta_schema_version'"
        error = EncryptedMetaSchemaMismatchError
    else:
        path = tmp_path / 'erasure.enc'
        key = derive_erasure_ledger_key(key)
        stamp = "UPDATE erasure_meta SET value='999' WHERE key='schema_version'"
        error = ErasureAuthorityError

    @contextmanager
    def opened():
        if kind == 'canonical':
            owner = CanonicalDatabase(tmp_path, key)
        elif kind == 'assurance':
            owner = MetaStore(tmp_path, key)
        else:
            owner = ErasureAuthority.open(tmp_path, master_key=b'a' * 32, create=True)
        try:
            yield owner._conn if kind == 'erasure' else owner._connection()
        finally:
            owner.close()

    return path, key, opened, stamp, error


@pytest.mark.parametrize('defect', ['unsupported_version', 'partial_schema'])
def test_authoritative_refusal_preserves_file_and_journal(authoritative_store, defect):
    from daecore.storage.database import open_encrypted_db

    path, key, opened, stamp, error = authoritative_store
    if defect == 'unsupported_version':
        with opened() as connection:
            connection.execute(stamp)
            connection.commit()
            connection.execute('PRAGMA journal_mode=DELETE')
    else:
        connection = open_encrypted_db(path, key)
        try:
            # A view-only database is partial, not an empty container to create.
            connection.execute('CREATE VIEW unfinished AS SELECT 1')
            connection.commit()
            connection.execute('PRAGMA journal_mode=DELETE')
        finally:
            connection.close()
    before = {file.name: file.read_bytes() for file in path.parent.glob(path.name + '*')}
    with pytest.raises(error):
        with opened():
            pytest.fail('unsupported store was admitted')
    assert {file.name: file.read_bytes() for file in path.parent.glob(path.name + '*')} == before
    connection = open_encrypted_db(path, key, mode='recovery-ro')
    try:
        assert connection.execute('PRAGMA journal_mode').fetchone()[0] == 'delete'
    finally:
        connection.close()


def test_authoritative_open_checks_replacement_before_writable_setup(authoritative_store, monkeypatch):
    from daecore_core import sqlcipher

    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.storage import database

    path, key, opened, _, error = authoritative_store
    with opened() as connection:
        connection.execute('PRAGMA journal_mode=DELETE')
    replacement = path.with_name('replacement.enc')
    connection = database.open_encrypted_db(replacement, key)
    try:
        connection.execute('CREATE TABLE unsupported(value TEXT)')
        connection.commit()
        connection.execute('PRAGMA journal_mode=DELETE')
    finally:
        connection.close()
    before = replacement.read_bytes()
    connect = sqlcipher.connect
    replaced = []

    def replace_before_writer(target, **kwargs):
        if str(target) == str(path) and not kwargs.get('uri') and not replaced:
            replacement.replace(path)
            replaced.append(True)
        return connect(target, **kwargs)

    monkeypatch.setattr(sqlcipher, 'connect', replace_before_writer)
    with pytest.raises((error, MemoryQueryChanged)):
        with opened():
            pytest.fail('replacement escaped admission')
    assert replaced
    assert path.read_bytes() == before
    assert not path.with_name(path.name + '-wal').exists()


def test_interrupted_authority_creation_retries_atomically(authoritative_store):
    import subprocess

    from daecore.storage.database import open_encrypted_db

    path, key, opened, _, _ = authoritative_store
    child = subprocess.run([sys.executable, '-c', PROCESS_START + '''
import os, sys
from pathlib import Path
from daecore.memory.canonical.erasure_ledger import ErasureAuthority
from daecore.memory.canonical.database import CanonicalDatabase
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from daecore_core import sqlcipher
from daecore.storage.meta_store import MetaStore
path = Path(sys.argv[1])
connect = sqlcipher.connect
creates = []
def opened(*args, **kwargs):
    connection = connect(*args, **kwargs)
    def interrupt(sql):
        if sql.lstrip().startswith('CREATE TABLE'):
            creates.append(sql)
            if len(creates) == 2:
                os._exit(77)
    connection.set_trace_callback(interrupt)
    return connection
sqlcipher.connect = opened
with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
    if path.name == 'store.enc':
        CanonicalDatabase(path.parent, b'a' * 32)._connection()
    elif path.name == 'meta.enc':
        MetaStore(path.parent, b'a' * 32)._connection()
    else:
        ErasureAuthority.open(path.parent, master_key=b'a' * 32, create=True)
''', str(path)], capture_output=True, text=True, timeout=20)
    assert child.returncode == 77, child.stderr
    connection = open_encrypted_db(path, key, mode='recovery-ro')
    try:
        assert not connection.execute('SELECT 1 FROM sqlite_master').fetchall()
    finally:
        connection.close()
    with opened() as connection:
        assert connection.execute('SELECT COUNT(*) FROM sqlite_master').fetchone()[0] > 1
        assert connection.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
        assert connection.execute('PRAGMA synchronous').fetchone()[0] == 2


def test_a_runtime_missing_its_storage_driver_is_sent_to_update():
    # The driver ships in the compiled core, so a runtime that cannot import it is damaged.
    import subprocess

    child = subprocess.run([sys.executable, '-c', PROCESS_START + '''
import sys
sys.modules['daecore_core.sqlcipher'] = None
from daecore.storage.database import EncryptedDbUnavailable, require_storage_driver
try:
    require_storage_driver()
except EncryptedDbUnavailable as exc:
    print(exc)
'''], capture_output=True, text=True, timeout=20)
    assert child.returncode == 0, child.stderr
    assert 'missing its storage driver' in child.stdout
    assert 'run `daecore update`' in child.stdout


class OpenEncryptedDbTests:
    @pytest.fixture(autouse=True)
    def _tmp_dir(self, tmp_path) -> None:
        self._tmp = tmp_path

    def test_open_with_key_creates_encrypted_db(self) -> None:
        from daecore.storage.database import open_encrypted_db
        key = b'k' * 32
        path = self._tmp / 'first.enc'
        conn = open_encrypted_db(path, key)
        try:
            conn.execute('CREATE TABLE t(x)')
            conn.execute('INSERT INTO t VALUES (?)', (1,))
            conn.commit()
        finally:
            conn.close()
        # Plain sqlite3 must NOT be able to read the encrypted file —
        # SQLCipher writes encrypted pages even on the very first INSERT,
        # so opening without a key raises DatabaseError on the first query.
        plain = sqlite3.connect(str(path))
        try:
            with pytest.raises(sqlite3.DatabaseError):
                plain.execute('SELECT * FROM t').fetchall()
        finally:
            plain.close()

    def test_open_without_key_fails(self) -> None:
        # An encrypted db opened by sqlite3 (no key applied) raises on
        # the first real query — matches the canonical "file is not a
        # database" verdict SQLCipher emits.
        from daecore.storage.database import open_encrypted_db
        key = b'k' * 32
        path = self._tmp / 'noopen.enc'
        conn = open_encrypted_db(path, key)
        try:
            conn.execute('CREATE TABLE t(x INTEGER)')
            conn.commit()
        finally:
            conn.close()
        plain = sqlite3.connect(str(path))
        try:
            with pytest.raises(sqlite3.DatabaseError):
                plain.execute('SELECT * FROM t').fetchall()
        finally:
            plain.close()

    def test_open_wrong_key_fails(self) -> None:
        from daecore.storage.database import EncryptedDbUnavailable, open_encrypted_db
        good = b'g' * 32
        bad = b'b' * 32
        path = self._tmp / 'wrong.enc'
        conn = open_encrypted_db(path, good)
        try:
            conn.execute('CREATE TABLE t(x)')
            conn.commit()
        finally:
            conn.close()
        with pytest.raises(EncryptedDbUnavailable):
            open_encrypted_db(path, bad)

    def test_pragma_chain_applied(self) -> None:
        from daecore.storage.database import open_encrypted_db
        key = b'k' * 32
        path = self._tmp / 'pragma.enc'
        conn = open_encrypted_db(path, key)
        try:
            jmode = conn.execute('PRAGMA journal_mode').fetchone()[0]
            assert jmode.lower() == 'wal'
            sync = conn.execute('PRAGMA synchronous').fetchone()[0]
            # synchronous=NORMAL is integer code 1 per SQLite docs.
            assert int(sync) == 1
            checkpoint = conn.execute(
                'PRAGMA wal_autocheckpoint'
            ).fetchone()[0]
            assert int(checkpoint) == 1000
        finally:
            conn.close()

    def test_page_integrity_check_passes_on_clean(self) -> None:
        from daecore.storage.database import open_encrypted_db, verify_page_integrity
        key = b'k' * 32
        path = self._tmp / 'clean.enc'
        conn = open_encrypted_db(path, key)
        try:
            # Write a few pages so integrity_check has data to check.
            conn.execute('CREATE TABLE t(x BLOB)')
            for _i in range(20):
                conn.execute('INSERT INTO t VALUES (?)', (b'X' * 256,))
            conn.commit()
            assert verify_page_integrity(conn)
        finally:
            conn.close()

    def test_page_integrity_check_fails_on_corruption(self) -> None:
        from daecore.storage.database import open_encrypted_db, verify_page_integrity
        key = b'k' * 32
        path = self._tmp / 'corrupt.enc'
        conn = open_encrypted_db(path, key)
        try:
            conn.execute('CREATE TABLE t(x BLOB)')
            # Pad with enough rows to span multiple pages.
            for _i in range(200):
                conn.execute('INSERT INTO t VALUES (?)', (b'Y' * 512,))
            conn.commit()
        finally:
            conn.close()
        # Flip the last KB of the file — that lands in a data page, not
        # the SQLCipher header (the header is page-aligned at the start).
        size = path.stat().st_size
        flip_pos = max(size - 1024, 1024)
        with path.open('r+b') as fh:
            fh.seek(flip_pos)
            chunk = fh.read(64)
            fh.seek(flip_pos)
            # Bitwise-NOT each byte to guarantee a real flip.
            fh.write(bytes(b ^ 0xFF for b in chunk))
        # Re-open and run integrity check; expect either False (mismatch
        # detected) or the cipher_integrity_check raising — both count
        # as "corruption surfaced", not silently passed.
        from daecore.storage.database import EncryptedDbUnavailable
        try:
            conn = open_encrypted_db(path, key)
            try:
                result = verify_page_integrity(conn)
            finally:
                conn.close()
            assert not result
        except EncryptedDbUnavailable:
            # Acceptable — corruption was severe enough that the key
            # verification SELECT failed at open time.
            pass


def test_active_open_refuses_unsafe_home_before_creating_parent(tmp_path):
    from daecore.storage.database import StoreFsUnsafeError, open_encrypted_db

    home = tmp_path / 'unsafe-home'
    path = home / 'projects' / 'p' / 'store.enc'
    home.mkdir()
    (home / 'daecore.retired.json').write_text('{}', encoding='utf-8')

    with pytest.raises(StoreFsUnsafeError, match='retired-marker'):
        open_encrypted_db(path, b'k' * 32)

    assert not path.parent.exists()


def test_encrypted_index_refuses_before_creating_parent(tmp_path):
    from daecore.storage.database import StoreFsUnsafeError
    from daecore.storage.index import connections

    # A synced folder's name; the isolated test home holds no acknowledgement of it.
    path = tmp_path / 'OneDrive' / 'index.db'

    with pytest.raises(StoreFsUnsafeError):
        connections.open_db(path, encryption_key=b'k' * 32)

    assert not path.parent.exists()


@pytest.mark.parametrize('read_mode', ['recovery-ro', 'snapshot-ro'])
def test_read_only_open_rejects_writes(tmp_path, read_mode):
    from daecore_core import sqlcipher

    from daecore.storage import database

    path = tmp_path / 'recovery.enc'
    key = b'k' * 32
    conn = database.open_encrypted_db(path, key)
    try:
        conn.execute('CREATE TABLE t(x INTEGER)')
        conn.execute('INSERT INTO t VALUES (1)')
        conn.commit()
        mode = conn.execute('PRAGMA journal_mode=DELETE').fetchone()[0]
        assert mode.lower() == 'delete'
    finally:
        conn.close()

    conn = database.open_encrypted_db(path, key, mode=read_mode)
    try:
        assert int(conn.execute('PRAGMA query_only').fetchone()[0]) == 1
        assert conn.execute('PRAGMA journal_mode').fetchone()[0].lower() == 'delete'
        assert conn.execute('SELECT x FROM t').fetchone()[0] == 1
        with pytest.raises(sqlcipher.DatabaseError):
            conn.execute('INSERT INTO t VALUES (2)')
    finally:
        conn.close()


@pytest.mark.parametrize('read_mode', ['recovery-ro', 'snapshot-ro'])
def test_read_only_missing_file_never_creates(tmp_path, read_mode):
    from daecore.storage.database import EncryptedDbUnavailable, open_encrypted_db

    home = tmp_path / 'unsafe-home'
    home.mkdir()
    (home / 'daecore.retired.json').write_text('{}', encoding='utf-8')
    path = home / 'projects' / 'p' / 'store.enc'

    with pytest.raises(EncryptedDbUnavailable, match='cannot open encrypted database'):
        open_encrypted_db(path, b'k' * 32, mode=read_mode)

    assert not path.parent.exists()


def test_frozen_snapshot_refuses_committed_rows_still_in_wal(tmp_path):
    from daecore.storage import database

    path = tmp_path / 'unsettled.enc'
    key = b'k' * 32
    writer = database.open_encrypted_db(path, key)
    try:
        writer.execute('CREATE TABLE t(x INTEGER)')
        writer.commit()
        writer.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        writer.execute('INSERT INTO t VALUES (2)')
        writer.commit()
        with pytest.raises(database.EncryptedDbUnavailable, match='uncheckpointed WAL'):
            database.open_encrypted_db(path, key, mode='snapshot-ro')
        reader = database.open_encrypted_db(path, key, mode='recovery-ro')
        try:
            assert reader.execute('SELECT x FROM t').fetchone()[0] == 2
        finally:
            reader.close()
    finally:
        writer.close()
