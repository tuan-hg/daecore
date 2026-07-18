from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def _install_key(monkeypatch, home: Path, master: bytes) -> bytes:
    from daecore.security.keys import derive_index_key
    from daecore.storage import index_key

    home.mkdir(parents=True, exist_ok=True)
    (home / '.daecore_ecs_enabled').touch()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setattr(
        'daecore.security.sqlcipher_keystore.resolve_key',
        lambda **_kwargs: SimpleNamespace(
            key=master,
            backend=SimpleNamespace(value='test'),
            warning=None,
        ),
    )
    index_key.clear_index_key_cache()
    return derive_index_key(master)


def test_index_key_is_deterministic_and_domain_separated() -> None:
    from daecore.security.keys import derive_index_key, derive_project_key

    master = bytes(range(32))
    assert derive_index_key(master) == derive_index_key(master)
    assert len(derive_index_key(master)) == 32
    assert derive_index_key(master) != derive_project_key(master, 'index')


def test_new_index_is_sqlcipher_when_ecs_is_active(tmp_path, monkeypatch) -> None:
    from daecore import storage

    home = tmp_path / 'home'
    expected_key = _install_key(monkeypatch, home, b'k' * 32)
    db = home / 'index.db.gen-0001'

    conn = storage.open_db(db)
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
    reopened = storage.open_db_readonly(db)
    try:
        assert reopened.execute('SELECT value FROM proof').fetchone()[0] == 'secret-body'
    finally:
        reopened.close()
    assert expected_key


def test_plain_legacy_index_remains_readable_before_index_cutover(
    tmp_path, monkeypatch,
) -> None:
    from daecore import storage

    home = tmp_path / 'home'
    _install_key(monkeypatch, home, b'm' * 32)
    db = home / 'index.db'
    plain = sqlite3.connect(db)
    plain.execute('CREATE TABLE proof(value TEXT)')
    plain.execute('INSERT INTO proof(value) VALUES ("legacy")')
    plain.commit()
    plain.close()

    conn = storage.open_db_readonly(db)
    try:
        assert conn.execute('SELECT value FROM proof').fetchone()[0] == 'legacy'
    finally:
        conn.close()


def test_encryption_marker_forbids_plaintext_fallback(tmp_path, monkeypatch) -> None:
    from daecore import storage
    from daecore.storage.index_key import (
        PlaintextIndexAfterEncryptionError,
        index_activation_marker,
    )

    home = tmp_path / 'home'
    _install_key(monkeypatch, home, b'n' * 32)
    base = home / 'index.db'
    plain = sqlite3.connect(base)
    plain.execute('CREATE TABLE proof(value TEXT)')
    plain.commit()
    plain.close()
    index_activation_marker(base).write_text(
        json.dumps({'schema': 1, 'state': 'active'}), encoding='utf-8',
    )

    with pytest.raises(PlaintextIndexAfterEncryptionError):
        storage.open_db_readonly(base)


def test_generation_open_inherits_logical_base_encryption_marker(
    tmp_path, monkeypatch,
) -> None:
    from daecore import storage
    from daecore.storage import index_generations as gens
    from daecore.storage import index_key

    system_home = tmp_path / 'system-home-without-ecs-marker'
    system_home.mkdir()
    base = tmp_path / 'relocated-index' / 'index.db'
    base.parent.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(system_home))
    monkeypatch.setattr(
        'daecore.security.sqlcipher_keystore.resolve_key',
        lambda **_kwargs: SimpleNamespace(
            key=b'g' * 32,
            backend=SimpleNamespace(value='test'),
            warning=None,
        ),
    )
    index_key.clear_index_key_cache()
    index_key.mark_index_encrypted(base)
    built = gens.generation_path(base, 1)

    conn = storage.open_db(built)
    try:
        conn.execute('CREATE TABLE proof(value TEXT)')
        conn.execute('INSERT INTO proof VALUES ("encrypted-generation")')
        conn.commit()
    finally:
        conn.close()

    assert built.read_bytes()[:16] != b'SQLite format 3\x00'
    reopened = storage.open_db_readonly(built)
    try:
        assert reopened.execute('SELECT value FROM proof').fetchone()[0] == (
            'encrypted-generation'
        )
    finally:
        reopened.close()


def test_generation_activation_marker_forbids_legacy_fallback(
    tmp_path, monkeypatch,
) -> None:
    from daecore.storage import index_generations as gens

    base = tmp_path / 'index.db'
    base.write_bytes(b'legacy')
    gens.generation_activation_marker(base).write_text(
        json.dumps({'schema': 1, 'activated_at': 1}), encoding='utf-8',
    )

    with pytest.raises(gens.GenerationActivationError):
        gens.resolve_index_path(base)


def test_encrypted_generation_commit_publishes_both_markers(
    tmp_path, monkeypatch,
) -> None:
    from daecore import storage
    from daecore.storage import index_generations as gens
    from daecore.storage.index_key import index_activation_marker

    home = tmp_path / 'home'
    _install_key(monkeypatch, home, b'p' * 32)
    base = home / 'index.db'
    built = gens.generation_path(base, 1)
    conn = storage.open_db(built)
    try:
        conn.execute('CREATE TABLE proof(value TEXT)')
        conn.execute('INSERT INTO proof(value) VALUES ("encrypted")')
        conn.commit()
    finally:
        conn.close()

    ptr = gens.commit_generation(base, built)

    assert ptr.path == built
    assert gens.generation_activation_marker(base).is_file()
    assert index_activation_marker(base).is_file()
    logical = storage.open_db_readonly(base)
    try:
        assert logical.execute('SELECT value FROM proof').fetchone()[0] == 'encrypted'
    finally:
        logical.close()


def test_encryption_marker_precedes_generation_pointer_publication(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore import storage
    from daecore.storage import index_generations as gens
    from daecore.storage.index_key import index_activation_marker

    home = tmp_path / 'home'
    _install_key(monkeypatch, home, b'r' * 32)
    base = home / 'index.db'
    built = gens.generation_path(base, 1)
    conn = storage.open_db(built)
    try:
        conn.execute('CREATE TABLE proof(value TEXT)')
        conn.commit()
    finally:
        conn.close()

    def fail_before_pointer(_base):
        assert index_activation_marker(base).is_file()
        raise RuntimeError('simulated crash before pointer publication')

    monkeypatch.setattr(gens, '_write_activation_marker', fail_before_pointer)
    with pytest.raises(RuntimeError, match='simulated crash'):
        gens.commit_generation(base, built)

    assert index_activation_marker(base).is_file()
    assert not gens.pointer_path(base).exists()


def test_plain_generation_commit_does_not_claim_encryption(
    tmp_path, monkeypatch,
) -> None:
    from daecore.storage import index_generations as gens
    from daecore.storage.index_key import index_activation_marker

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'empty-home'))
    base = tmp_path / 'index.db'
    built = gens.generation_path(base, 1)
    conn = sqlite3.connect(built)
    conn.execute('CREATE TABLE proof(value TEXT)')
    conn.commit()
    conn.close()

    ptr = gens.commit_generation(base, built)

    assert ptr.path == built
    assert gens.generation_activation_marker(base).is_file()
    assert not index_activation_marker(base).exists()


def test_snapshot_index_copy_preserves_plaintext_layout(tmp_path, monkeypatch) -> None:
    from daecore import storage

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'empty-home'))
    source = tmp_path / 'plain.db'
    target = tmp_path / 'plain-copy.db'
    conn = sqlite3.connect(source)
    conn.execute('CREATE TABLE proof(value TEXT)')
    conn.execute('INSERT INTO proof VALUES ("plain-snapshot")')
    conn.commit()
    conn.close()

    storage.snapshot_index_copy(source, target)

    assert target.read_bytes()[:16] == b'SQLite format 3\x00'
    copied = sqlite3.connect(target)
    try:
        assert copied.execute('SELECT value FROM proof').fetchone()[0] == 'plain-snapshot'
    finally:
        copied.close()


def test_fresh_build_derives_encrypted_target_from_config(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from daecore.retrieval import indexer
    from daecore.security.keys import derive_index_key

    master = b's' * 32
    monkeypatch.setattr(
        'daecore.security.keys.bootstrap_master_key',
        lambda _config: master,
    )
    config = SimpleNamespace(
        security=SimpleNamespace(encrypt_at_rest=True),
    )

    assert indexer._target_encryption_key_for_build(
        config,
        serving_path=tmp_path / 'missing-index.db',
        explicit_key=None,
    ) == derive_index_key(master)


def test_existing_plaintext_index_requires_explicit_cutover(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from daecore.retrieval import indexer

    serving = tmp_path / 'index.db'
    conn = sqlite3.connect(serving)
    conn.execute('CREATE TABLE proof(value TEXT)')
    conn.commit()
    conn.close()
    monkeypatch.setattr(
        'daecore.security.keys.bootstrap_master_key',
        lambda _config: (_ for _ in ()).throw(
            AssertionError('ordinary refresh must not perform the one-time cutover')
        ),
    )
    config = SimpleNamespace(
        security=SimpleNamespace(encrypt_at_rest=True),
    )

    assert indexer._target_encryption_key_for_build(
        config,
        serving_path=serving,
        explicit_key=None,
    ) is None


def test_snapshot_index_copy_preserves_ciphertext_layout(
    tmp_path, monkeypatch,
) -> None:
    from daecore import storage

    home = tmp_path / 'home'
    _install_key(monkeypatch, home, b's' * 32)
    source = home / 'encrypted.db'
    target = home / 'encrypted-copy.db'
    conn = storage.open_db(source)
    try:
        conn.execute('CREATE TABLE proof(value TEXT)')
        conn.execute('INSERT INTO proof VALUES ("cipher-snapshot")')
        conn.commit()
    finally:
        conn.close()

    storage.snapshot_index_copy(source, target)

    assert target.read_bytes()[:16] != b'SQLite format 3\x00'
    copied = storage.open_db_readonly(target)
    try:
        assert copied.execute('SELECT value FROM proof').fetchone()[0] == 'cipher-snapshot'
    finally:
        copied.close()


def test_snapshot_index_copy_can_encrypt_plaintext_source(
    tmp_path, monkeypatch,
) -> None:
    from daecore import storage

    home = tmp_path / 'home'
    _install_key(monkeypatch, home, b't' * 32)
    source = home / 'legacy.db'
    target = home / 'encrypted-generation.db'
    plain = sqlite3.connect(source)
    plain.execute('CREATE TABLE proof(value TEXT)')
    plain.execute('INSERT INTO proof VALUES ("migrated-snapshot")')
    plain.commit()
    plain.close()

    storage.snapshot_index_copy(source, target, encrypt_target=True)

    assert target.read_bytes()[:16] != b'SQLite format 3\x00'
    copied = storage.open_db_readonly(target)
    try:
        assert copied.execute('SELECT value FROM proof').fetchone()[0] == (
            'migrated-snapshot'
        )
    finally:
        copied.close()


def test_orphaned_plaintext_index_sidecars_survive_a_deleted_generation(
    tmp_path,
) -> None:
    from daecore.storage.index_key import orphaned_plaintext_index_sidecars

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
    from daecore.storage.index_key import orphaned_plaintext_index_sidecars

    base = tmp_path / 'index.db'
    active = tmp_path / 'index.db.gen-0002'
    active.touch()
    (tmp_path / 'index.db.gen-0002-wal').touch()
    (tmp_path / 'index.db.gen-0002-shm').touch()

    residues = orphaned_plaintext_index_sidecars(base, active=active)

    assert residues == []


def test_orphaned_plaintext_index_sidecars_covers_bak_and_rebuild(tmp_path) -> None:
    from daecore.storage.index_key import orphaned_plaintext_index_sidecars

    base = tmp_path / 'index.db'
    bak_wal = tmp_path / 'index.db.bak-wal'
    rebuild_shm = tmp_path / 'index.db.rebuild-shm'
    bak_wal.touch()
    rebuild_shm.touch()
    active = tmp_path / 'index.db.gen-0001'

    residues = orphaned_plaintext_index_sidecars(base, active=active)

    assert set(residues) == {bak_wal, rebuild_shm}
