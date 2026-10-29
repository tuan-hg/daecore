from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def _install_key(monkeypatch, home: Path, master: bytes) -> bytes:
    from daecore.security.key_material import derive_index_key
    from daecore.storage.index import key as index_key

    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setattr(
        'daecore.security.key_material.resolve_master',
        lambda **_kwargs: SimpleNamespace(
            key=master,
            provider=SimpleNamespace(value='test'),
            strong=True,
        ),
    )
    monkeypatch.setattr(
        'daecore.security.key_material.bootstrap_master',
        lambda **_kwargs: SimpleNamespace(
            key=master,
            provider=SimpleNamespace(value='test'),
            strong=True,
        ),
    )
    index_key.clear_index_key_cache()
    return derive_index_key(master)


def test_index_key_is_deterministic_and_domain_separated() -> None:
    from daecore.security.key_material import derive_index_key, derive_project_key

    master = bytes(range(32))
    assert derive_index_key(master) == derive_index_key(master)
    assert len(derive_index_key(master)) == 32
    assert derive_index_key(master) != derive_project_key(master, 'index')


@pytest.mark.parametrize('directory', ['home#1', 'home%231', 'home space'])
@pytest.mark.parametrize('encrypted', [True, False])
def test_plaintext_probe_uses_the_exact_path_without_creating_files(tmp_path, directory, encrypted):
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.index.key import plain_sqlite_can_read

    path = tmp_path / directory / 'index.db'
    path.parent.mkdir()
    conn = open_encrypted_db(path, b'p' * 32) if encrypted else sqlite3.connect(path)
    conn.execute('CREATE TABLE proof(value TEXT)')
    conn.commit()
    conn.close()
    before = {p.relative_to(tmp_path) for p in tmp_path.rglob('*')}
    assert plain_sqlite_can_read(path) is not encrypted
    assert {p.relative_to(tmp_path) for p in tmp_path.rglob('*')} == before
    with pytest.raises(sqlite3.OperationalError):
        plain_sqlite_can_read(path.with_name('missing.db'))
    assert {p.relative_to(tmp_path) for p in tmp_path.rglob('*')} == before


def test_new_index_is_sqlcipher(tmp_path, monkeypatch) -> None:
    from daecore.storage.index import connections

    home = tmp_path / 'home'
    expected_key = _install_key(monkeypatch, home, b'k' * 32)
    db = home / 'index.db.gen-0001'

    conn = connections.open_db(db)
    try:
        conn.execute('CREATE TABLE proof(value TEXT)')
        conn.execute('INSERT INTO proof(value) VALUES (?)', ('secret-body',))
        conn.commit()
    finally:
        conn.close()

    assert db.read_bytes()[:16] != b'SQLite format 3\x00'
    plain = sqlite3.connect(db)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            plain.execute('SELECT value FROM proof').fetchone()
    finally:
        plain.close()
    reopened = connections.open_db_readonly(db)
    try:
        assert reopened.execute('SELECT value FROM proof').fetchone()[0] == 'secret-body'
    finally:
        reopened.close()
    assert expected_key


def test_a_served_read_refuses_an_index_another_layout_version_wrote(tmp_path, monkeypatch) -> None:
    from daecore.storage.index import chunk_projection, connections, metadata
    from daecore.storage.index.errors import SchemaMismatchError
    from daecore.storage.index.schema import SCHEMA_VERSION

    home = tmp_path / 'home'
    _install_key(monkeypatch, home, b'k' * 32)
    db = home / 'index.db.gen-0001'
    conn = connections.open_db(db)
    try:
        chunk_projection.init_schema(conn, embed_dim=4)
    finally:
        conn.close()
    connections.open_db_readonly(db, metadata_only=True, require_current_schema=True).close()

    conn = connections.open_db(db)
    try:
        metadata.set_meta(conn, 'schema_version', str(SCHEMA_VERSION - 1))
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(SchemaMismatchError, match=f'expects v{SCHEMA_VERSION}'):
        connections.open_db_readonly(db, metadata_only=True, require_current_schema=True)
    # Diagnostics and rebuild planning still read any version.
    older = connections.open_db_readonly(db, metadata_only=True)
    try:
        assert metadata.get_meta(older, 'schema_version') == str(SCHEMA_VERSION - 1)
    finally:
        older.close()


def test_encryption_probe_accepts_committed_live_wal(tmp_path, monkeypatch) -> None:
    """A healthy serving generation may have committed work in its WAL."""
    from daecore.storage.index import connections
    from daecore.storage.integrity import serving_index_encryption_probe

    home = tmp_path / 'home'
    _install_key(monkeypatch, home, b'w' * 32)
    db = home / 'index.db.gen-0001'
    writer = connections.open_db(db)
    try:
        writer.execute('PRAGMA wal_autocheckpoint=0')
        writer.execute('CREATE TABLE proof(value TEXT)')
        writer.execute('INSERT INTO proof(value) VALUES (?)', ('committed',))
        writer.commit()
        wal = db.with_name(db.name + '-wal')
        assert wal.exists() and wal.stat().st_size > 0
        monkeypatch.setattr(
            'daecore.storage.index.pointer.resolve_index_path',
            lambda _base: db,
        )

        assert serving_index_encryption_probe(
            SimpleNamespace(index_path=home / 'index.db')
        ) == ('clean', None)
    finally:
        writer.close()


def test_plaintext_index_is_refused_even_readonly(tmp_path, monkeypatch) -> None:
    # Encryption is mandatory: a plaintext index is refused on every open
    # path, including read-only, whenever the home key is resolvable.
    from daecore.storage.index import connections
    from daecore.storage.index.key import PlaintextIndexAfterEncryptionError

    home = tmp_path / 'home'
    _install_key(monkeypatch, home, b'm' * 32)
    db = home / 'index.db'
    plain = sqlite3.connect(db)
    plain.execute('CREATE TABLE proof(value TEXT)')
    plain.execute('INSERT INTO proof(value) VALUES ("legacy")')
    plain.commit()
    plain.close()

    with pytest.raises(PlaintextIndexAfterEncryptionError):
        connections.open_db_readonly(db)


def test_generation_open_encrypts_outside_home_directory(
    tmp_path, monkeypatch,
) -> None:
    # A generation whose logical base lives outside DAECORE_HOME still
    # encrypts under the resolved home key — encryption follows the key,
    # not the directory layout.
    from daecore.storage.index import connections, pointer
    from daecore.storage.index import key as index_key

    system_home = tmp_path / 'system-home'
    system_home.mkdir()
    base = tmp_path / 'relocated-index' / 'index.db'
    base.parent.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(system_home))
    monkeypatch.setattr(
        'daecore.security.key_material.resolve_master',
        lambda **_kwargs: SimpleNamespace(
            key=b'g' * 32,
            provider=SimpleNamespace(value='test'),
            strong=True,
        ),
    )
    monkeypatch.setattr(
        'daecore.security.key_material.bootstrap_master',
        lambda **_kwargs: SimpleNamespace(
            key=b'g' * 32,
            provider=SimpleNamespace(value='test'),
            strong=True,
        ),
    )
    index_key.clear_index_key_cache()
    built = pointer.generation_path(base, 1)

    conn = connections.open_db(built)
    try:
        conn.execute('CREATE TABLE proof(value TEXT)')
        conn.execute('INSERT INTO proof VALUES ("encrypted-generation")')
        conn.commit()
    finally:
        conn.close()

    assert built.read_bytes()[:16] != b'SQLite format 3\x00'
    reopened = connections.open_db_readonly(built)
    try:
        assert reopened.execute('SELECT value FROM proof').fetchone()[0] == (
            'encrypted-generation'
        )
    finally:
        reopened.close()


def test_generation_activation_marker_forbids_legacy_fallback(
    tmp_path, monkeypatch,
) -> None:
    from daecore.storage.index import pointer

    base = tmp_path / 'index.db'
    base.write_bytes(b'legacy')
    pointer.generation_activation_marker(base).write_text(
        json.dumps({
            'schema': pointer._ACTIVATION_MARKER_SCHEMA,
            'activated_at': 1,
        }),
        encoding='utf-8',
    )

    with pytest.raises(pointer.GenerationActivationError):
        pointer.resolve_index_path(base)


def test_encrypted_generation_commit_publishes_activation_marker(
    tmp_path, monkeypatch,
) -> None:
    from daecore.storage.index import connections, pointer
    from daecore.storage.index import generations as gens

    home = tmp_path / 'home'
    _install_key(monkeypatch, home, b'p' * 32)
    base = home / 'index.db'
    built = pointer.generation_path(base, 1)
    conn = connections.open_db(built)
    try:
        conn.execute('CREATE TABLE proof(value TEXT)')
        conn.execute('INSERT INTO proof(value) VALUES ("encrypted")')
        conn.commit()
    finally:
        conn.close()

    ptr = gens.commit_generation(base, built)

    assert ptr.path == built
    marker = json.loads(
        pointer.generation_activation_marker(base).read_text(encoding='utf-8')
    )
    assert marker['schema'] == pointer._ACTIVATION_MARKER_SCHEMA
    logical = connections.open_db_readonly(base)
    try:
        assert logical.execute('SELECT value FROM proof').fetchone()[0] == 'encrypted'
    finally:
        logical.close()


def test_generation_commit_verifies_with_explicit_target_key(
    tmp_path, monkeypatch,
) -> None:
    """An explicit build key must reach the pre-publication integrity probe."""
    from daecore.storage.index import connections, pointer
    from daecore.storage.index import generations as gens

    home = tmp_path / 'home'
    ambient_key = _install_key(monkeypatch, home, b'a' * 32)
    target_key = b't' * 32
    assert target_key != ambient_key

    base = home / 'index.db'
    built = pointer.generation_path(base, 1)
    conn = connections.open_db(built, encryption_key=target_key)
    try:
        conn.execute('CREATE TABLE proof(value TEXT)')
        conn.execute('INSERT INTO proof(value) VALUES ("target-key")')
        conn.commit()
    finally:
        conn.close()

    ptr = gens.commit_generation(base, built, encryption_key=target_key)

    assert ptr.path == built
    reopened = connections.open_db_readonly(built, encryption_key=target_key)
    try:
        assert reopened.execute('SELECT value FROM proof').fetchone()[0] == 'target-key'
    finally:
        reopened.close()


def test_activation_marker_crash_forbids_pointer_publication(
    tmp_path,
    monkeypatch,
) -> None:
    # The activation marker publishes BEFORE the pointer; a crash inside the
    # marker write must leave the pointer unpublished (fail closed).
    from daecore.storage.index import connections, pointer
    from daecore.storage.index import generations as gens

    home = tmp_path / 'home'
    _install_key(monkeypatch, home, b'r' * 32)
    base = home / 'index.db'
    built = pointer.generation_path(base, 1)
    conn = connections.open_db(built)
    try:
        conn.execute('CREATE TABLE proof(value TEXT)')
        conn.commit()
    finally:
        conn.close()

    marker = pointer.generation_activation_marker(base)
    replace = gens.durable_replace

    def fail_before_pointer(source, destination):
        if destination == marker:
            raise RuntimeError('simulated crash before pointer publication')
        return replace(source, destination)

    monkeypatch.setattr(gens, 'durable_replace', fail_before_pointer)
    with pytest.raises(RuntimeError, match='simulated crash'):
        gens.commit_generation(base, built)

    assert not pointer.pointer_path(base).exists()


def test_plain_generation_commit_is_refused(tmp_path, monkeypatch) -> None:
    # Encrypted generations are mandatory: a plaintext build artifact must
    # never publish, and neither the activation marker nor the pointer may
    # appear after the refusal.
    from daecore.storage.index import generations as gens
    from daecore.storage.index import pointer

    home = tmp_path / 'home'
    _install_key(monkeypatch, home, b'q' * 32)
    base = home / 'index.db'
    built = pointer.generation_path(base, 1)
    conn = sqlite3.connect(built)
    conn.execute('CREATE TABLE proof(value TEXT)')
    conn.commit()
    conn.close()

    with pytest.raises((pointer.GenerationActivationError, gens.IndexIntegrityError)):
        gens.commit_generation(base, built)

    assert not pointer.generation_activation_marker(base).exists()
    assert not pointer.pointer_path(base).exists()


def test_snapshot_index_copy_refuses_plaintext_source(tmp_path, monkeypatch) -> None:
    from daecore.storage.index import connections
    from daecore.storage.index.key import PlaintextIndexAfterEncryptionError

    home = tmp_path / 'home'
    _install_key(monkeypatch, home, b'u' * 32)
    source = home / 'plain.db'
    target = home / 'plain-copy.db'
    conn = sqlite3.connect(source)
    conn.execute('CREATE TABLE proof(value TEXT)')
    conn.execute('INSERT INTO proof VALUES ("plain-snapshot")')
    conn.commit()
    conn.close()

    with pytest.raises(PlaintextIndexAfterEncryptionError):
        connections.snapshot_index_copy(source, target)

    assert not target.exists()


def test_snapshot_index_copy_preserves_committed_wal_and_ciphertext(
    tmp_path, monkeypatch,
) -> None:
    from daecore.storage.index import connections

    home = tmp_path / 'home'
    _install_key(monkeypatch, home, b's' * 32)
    source = home / 'encrypted.db'
    target = home / 'encrypted-copy.db'
    conn = connections.open_db(source)
    try:
        conn.execute('CREATE TABLE proof(value TEXT)')
        conn.commit()
        conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        conn.execute('INSERT INTO proof VALUES ("cipher-snapshot")')
        conn.commit()
        conn.execute('INSERT INTO proof VALUES ("uncommitted")')
        connections.snapshot_index_copy(source, target)
    finally:
        conn.rollback()
        conn.close()

    assert target.read_bytes()[:16] != b'SQLite format 3\x00'
    copied = connections.open_db_readonly(target)
    try:
        assert [row[0] for row in copied.execute('SELECT value FROM proof')] == ['cipher-snapshot']
    finally:
        copied.close()


def test_snapshot_index_copy_preserves_shared_text_eligibility(tmp_path, monkeypatch):
    from daecore.storage.index import chunk_projection, connections
    from daecore.storage.index.search_atoms import search_integrity_faults, search_schema_faults
    from tests.storage.test_search_atoms import _put

    home = tmp_path / 'home'
    _install_key(monkeypatch, home, b's' * 32)
    source, target = home / 'source.db', home / 'copy.db'
    conn = connections.open_db(source)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        first = _put(conn, 'first.md', 'anchor shared')
        _put(conn, 'second.md', 'anchor shared')
        _put(conn, 'third.md', 'anchor distinct', vector=(0., 1., 0.))
        conn.execute('DELETE FROM chunks WHERE rowid=?', (first,))
        conn.commit()
        before = [tuple(row) for row in conn.execute('SELECT * FROM search_occurrences ORDER BY id')]
        references = conn.execute('SELECT rowid,embedding_ref FROM vec_chunks ORDER BY rowid').fetchall()
        vectors = list(zip([row[0] for row in references], conn.payloads.read(row[1] for row in references), strict=True))
    finally:
        conn.close()
    connections.snapshot_index_copy(source, target)
    copied = connections.open_db(target)
    try:
        copied.execute('VACUUM')
        assert search_schema_faults(copied) == []
        assert search_integrity_faults(copied) == []
        assert [tuple(row) for row in copied.execute('SELECT * FROM search_occurrences ORDER BY id')] == before
        references = copied.execute('SELECT rowid,embedding_ref FROM vec_chunks ORDER BY rowid').fetchall()
        assert list(zip([row[0] for row in references], copied.payloads.read(row[1] for row in references), strict=True)) == vectors
        from daecore.retrieval.lexical import retrieve
        from daecore.retrieval.selection import ChunkSelection

        assert len(retrieve(lambda: copied, None, ['anchor'], ChunkSelection())[0]) == 2
    finally:
        copied.close()


def test_orphaned_plaintext_index_sidecars_survive_a_deleted_generation(
    tmp_path,
) -> None:
    from daecore.storage.index.key import orphaned_plaintext_index_sidecars

    base = tmp_path / 'index.db'
    # The database itself is already gone -- a crash between the database and
    # sidecar unlinks leaves exactly this state, which `is_plaintext_sqlite`
    # cannot see since the surviving files carry no SQLite header.
    wal = tmp_path / 'index.db.gen-0001-wal'
    shm = tmp_path / 'index.db.gen-0001-shm'
    wal.touch()
    shm.touch()
    active = tmp_path / 'index.db.gen-0002'

    residues = orphaned_plaintext_index_sidecars(base, active=active)

    assert set(residues) == {wal, shm}


def test_orphaned_plaintext_index_sidecars_excludes_the_active_generation(
    tmp_path,
) -> None:
    from daecore.storage.index.key import orphaned_plaintext_index_sidecars

    base = tmp_path / 'index.db'
    active = tmp_path / 'index.db.gen-0002'
    active.touch()
    (tmp_path / 'index.db.gen-0002-wal').touch()
    (tmp_path / 'index.db.gen-0002-shm').touch()

    residues = orphaned_plaintext_index_sidecars(base, active=active)

    assert residues == []


def test_sidecars_with_a_verified_encrypted_parent_are_not_plaintext_residue(
    tmp_path, monkeypatch,
) -> None:
    from daecore.storage.index import connections
    from daecore.storage.index.key import orphaned_plaintext_index_sidecars

    home = tmp_path / 'home'
    _install_key(monkeypatch, home, b'e' * 32)
    base = home / 'index.db'
    encrypted = home / 'index.db.gen-0001'
    conn = connections.open_db(encrypted)
    try:
        conn.execute('CREATE TABLE proof(value TEXT)')
        conn.execute("INSERT INTO proof VALUES ('ciphertext')")
        conn.commit()
    finally:
        conn.close()
    wal = Path(f'{encrypted}-wal')
    shm = Path(f'{encrypted}-shm')
    wal.write_bytes(b'encrypted runtime residue')
    shm.write_bytes(b'wal-index metadata')

    residues = orphaned_plaintext_index_sidecars(
        base,
        active=home / 'index.db.gen-0002',
    )

    assert wal not in residues
    assert shm not in residues
