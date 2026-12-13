from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon.maintenance import identity as identity_module
from daecore.daemon.maintenance.identity import (
    capture_held_identity,
    capture_installation_identity,
)
from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
from daecore.memory.store import MemoryStore
from daecore.storage.index import chunk_projection, connections, metadata, schema
from daecore.storage.index.generations import commit_generation
from tests._helpers.crypto import TEST_KEY
from tests._helpers.memory_store import store_config


def test_capture_uses_workspace_signature_when_registry_signature_is_absent(tmp_path, monkeypatch):
    from daecore.daemon import identity

    config = SimpleNamespace(
        config_path=None, index_path=tmp_path / "index.db", memory_root=tmp_path / "home" / "memory",
        registry_signature=None, index_signature=lambda: "d" * 16,
    )
    monkeypatch.setattr(identity, "runtime_fingerprint", lambda: "a" * 32)
    captured = capture_installation_identity(config)
    assert captured.config_sha256 is None
    assert captured.config_index_signature == "d" * 16
    assert captured.store_schema_version == "absent"


def test_a_config_without_a_memory_root_refuses_identity_capture(tmp_path):
    config = SimpleNamespace(index_path=tmp_path / "index.db")
    with pytest.raises(identity_module.MaintenanceIdentityError, match="could not open the canonical store"):
        capture_installation_identity(config)


def test_missing_or_unreadable_configured_authority_refuses_identity_capture():
    from daecore.config import load_config
    from daecore.paths import home
    from tests._authority_fixtures import write_authority

    home().mkdir(parents=True, exist_ok=True)
    write_authority(home())
    config = load_config()
    before = capture_installation_identity(config)
    assert before.config_sha256 is not None
    config.config_path.unlink()
    with pytest.raises(identity_module.MaintenanceIdentityError, match='could not read'):
        capture_installation_identity(config)
    config.config_path.mkdir()
    with pytest.raises(identity_module.MaintenanceIdentityError, match='could not read'):
        capture_installation_identity(config)


def test_an_index_without_a_generation_pointer_refuses_identity_capture(tmp_path, monkeypatch):
    from daecore.daemon import identity

    # Every build publishes a generation; a bare base file is not one of them.
    (tmp_path / "index.db").write_bytes(b"bare base file")
    config = SimpleNamespace(
        config_path=None, index_path=tmp_path / "index.db", memory_root=tmp_path / "home" / "memory",
        registry_signature="d" * 16,
    )
    monkeypatch.setattr(identity, "runtime_fingerprint", lambda: "a" * 32)
    with pytest.raises(identity_module.MaintenanceIdentityError, match="no generation pointer"):
        capture_installation_identity(config)


def test_encrypted_store_snapshot_is_read_only_and_complete(tmp_path: Path) -> None:
    store = MemoryStore(store_config(tmp_path))
    try:
        snapshot = store.read_identity_snapshot()
    finally:
        store.close()

    assert snapshot["schema_version"] == str(ENCRYPTED_SCHEMA_VERSION)
    assert snapshot["record_count"] == 0
    assert snapshot["projection_outbox_count"] == 0
    assert snapshot["projection_outbox_max_seq"] == 0
    assert len(str(snapshot["semantic_sha256"])) == 64


def test_a_holder_of_the_store_keeps_the_whole_read_behind_its_identity(tmp_path: Path, monkeypatch) -> None:
    from daecore.daemon import identity

    config = SimpleNamespace(
        **vars(store_config(tmp_path)), config_path=None, index_path=tmp_path / "index.db", registry_signature="c",
    )
    monkeypatch.setattr(identity, "runtime_fingerprint", lambda: "a" * 32)
    store = MemoryStore(config)
    try:
        expected = store.read_identity_snapshot()
        path = store.database.store_path
    finally:
        store.close()

    captured, read = capture_held_identity(config)

    assert read.identity == expected
    assert read.path == path, "a read of another path is never reused"
    assert captured.store_semantic_sha256 == expected["semantic_sha256"]


def test_an_absent_store_leaves_no_read_to_reuse(tmp_path: Path, monkeypatch) -> None:
    from daecore.daemon import identity

    config = SimpleNamespace(
        **vars(store_config(tmp_path)), config_path=None, index_path=tmp_path / "index.db", registry_signature="c",
    )
    monkeypatch.setattr(identity, "runtime_fingerprint", lambda: "a" * 32)

    captured, read = capture_held_identity(config)

    assert captured.store_schema_version == "absent"
    assert read is None


@pytest.mark.usefixtures('generation_publication_authority')
def test_index_snapshot_binds_pointer_generation_rows_and_watermark(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from daecore.storage.index import key as index_key

    monkeypatch.setattr(
        index_key,
        "resolve_index_key",
        lambda **_kwargs: TEST_KEY,
    )
    base = tmp_path / "index.db"
    generation = tmp_path / "index.db.gen-0001"
    conn = connections.open_db(generation, encryption_key=TEST_KEY)
    try:
        chunk_projection.init_schema(conn, embed_dim=4)
        metadata.set_meta(conn, "schema_version", str(schema.SCHEMA_VERSION))
        metadata.set_meta(conn, "config_hash", "a" * 16)
        metadata.set_meta(conn, "indexed_at_micro", "1784300000.25")
        conn.commit()
    finally:
        conn.close()
    commit_generation(base, generation, encryption_key=TEST_KEY)

    from daecore.daemon import identity
    from daecore.memory import store as store_module

    config_path = tmp_path / "home with spaces" / "daecore.toml"
    config_path.parent.mkdir()
    config_path.write_bytes(b"schema_version = 1\n")
    config = SimpleNamespace(
        memory_root=tmp_path / "memory", config_path=config_path, index_path=base,
        registry_signature="c" * 16, index_signature=lambda: "d" * 16,
    )
    monkeypatch.setattr(identity, "runtime_fingerprint", lambda: "a" * 32)
    opened, closed = [], []

    def open_store(config, **kwargs):
        opened.append(kwargs)
        return SimpleNamespace(
            read_identity_snapshot=lambda: dict(
                semantic_sha256="b" * 64, schema_version="8", record_count=12,
                projection_outbox_count=2, projection_outbox_max_seq=19,
            ),
            close=lambda: closed.append(True),
        )

    monkeypatch.setattr(store_module, "MemoryStore", open_store)
    # Identity capture only reads, so the writable index opener stays unused.
    monkeypatch.setattr(connections, "open_db", lambda *_args, **_kwargs: pytest.fail(
        "identity capture opened the index for writing"))
    snapshot = capture_installation_identity(config)
    assert opened == [{"create": False, "recovery_ro": True}]
    assert closed == [True]
    assert snapshot.runtime_fingerprint == "a" * 32
    assert snapshot.store_semantic_sha256 == "b" * 64
    assert snapshot.store_schema_version == "8"
    assert snapshot.store_record_count == 12
    assert snapshot.projection_outbox_count == 2
    assert snapshot.projection_outbox_max_seq == 19
    assert snapshot.config_sha256 == hashlib.sha256(config_path.read_bytes()).hexdigest()
    assert snapshot.config_index_signature == "c" * 16
    assert str(tmp_path) not in repr(snapshot)
    assert snapshot.captured_at.endswith("Z")
    assert snapshot.index_generation == 1
    assert snapshot.index_schema_version == str(schema.SCHEMA_VERSION)
    assert snapshot.index_config_hash == "a" * 16
    assert snapshot.index_chunk_count == 0
    assert snapshot.source_indexed_at_micro == "1784300000.25"
    assert len(snapshot.index_pointer_sha256 or "") == 64
    assert len(snapshot.index_semantic_sha256 or "") == 64


@pytest.mark.usefixtures('generation_publication_authority')
@pytest.mark.parametrize('change', [
    'none', 'database', 'wal', 'key unavailable', 'hash unavailable', 'changed during hash', 'changed after read',
])
def test_only_an_unchanged_standalone_index_can_share_its_digest(tmp_path, monkeypatch, change):
    import os
    from contextlib import closing, contextmanager

    from daecore import sqlite_identity
    from daecore.daemon.maintenance.verification import installation_identity_sha256
    from daecore.storage.index import key as index_key

    monkeypatch.setattr(index_key, 'resolve_index_key', lambda **_kwargs: TEST_KEY)
    base = tmp_path / 'index.db'
    path = tmp_path / 'index.db.gen-0001'
    with closing(connections.open_db(path, encryption_key=TEST_KEY)) as conn:
        chunk_projection.init_schema(conn, embed_dim=4)
        metadata.set_meta(conn, 'proof_sample', 'old')
        conn.commit()
    commit_generation(base, path, encryption_key=TEST_KEY)
    proof = identity_module.IndexProof()
    config = SimpleNamespace(index_path=base, memory_root=tmp_path / 'memory', registry_signature='c' * 16)

    def capture(*, proof=None):
        current, _ = capture_held_identity(config, proof=proof)
        assert current.index_chunk_count == 0 and current.index_generation == 1
        assert current.index_schema_version not in ('locked', 'unreadable')
        return installation_identity_sha256(current)

    before = path.stat()
    original = capture()
    calls = []

    def observe(name):
        run = getattr(sqlite_identity, name)

        def counted(*args, **kwargs):
            calls.append(name)
            return run(*args, **kwargs)

        monkeypatch.setattr(sqlite_identity, name, counted)

    observe('semantic_database_digest')
    observe('require_database_integrity')
    assert capture(proof=proof) == original
    if change == 'key unavailable':
        from daecore.security.key_material import KeyMaterialUnavailableError

        def locked(**_kwargs):
            raise KeyMaterialUnavailableError('cannot deliver the key')

        monkeypatch.setattr(index_key, 'resolve_index_key', locked)
        denied, _ = capture_held_identity(config, proof=proof)
        assert denied.index_schema_version == 'locked'
        assert installation_identity_sha256(denied) != original
        return

    writer = None
    try:
        if change in ('database', 'wal'):
            writer = connections.open_db(path, encryption_key=TEST_KEY)
            metadata.set_meta(writer, 'proof_sample', 'new')
            writer.commit()
            if change == 'database':
                writer.close()
                writer = None
                assert path.stat().st_size == before.st_size
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            else:
                assert Path(str(path) + '-wal').stat().st_size
        elif change in ('hash unavailable', 'changed during hash'):
            def unstable(stream, algorithm):
                assert Path(stream.name) == path
                if change == 'hash unavailable':
                    raise PermissionError('cannot hash this file')
                result = hashlib.file_digest(stream, algorithm)
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 10**9))
                return result

            monkeypatch.setattr(identity_module, 'hashlib', SimpleNamespace(
                file_digest=unstable, sha256=hashlib.sha256,
            ))
        elif change == 'changed after read':
            snapshot = sqlite_identity.read_snapshot

            @contextmanager
            def change_after_read(reader):
                with snapshot(reader):
                    yield reader
                # The integrity check also joins the snapshot. Wait for the
                # outer transaction to end before changing the file once.
                if reader.in_transaction:
                    return
                monkeypatch.setattr(sqlite_identity, 'read_snapshot', snapshot)
                with closing(connections.open_db(path, encryption_key=TEST_KEY)) as update:
                    metadata.set_meta(update, 'proof_sample', 'new')
                    update.commit()

            monkeypatch.setattr(sqlite_identity, 'read_snapshot', change_after_read)

        observed = capture(proof=proof)
        assert calls.count('require_database_integrity') == (3 if change == 'changed after read' else 2)
        assert calls.count('semantic_database_digest') == (1 if change == 'none' else 2)
        assert observed == capture()
        assert (observed != original) == (change in ('database', 'wal', 'changed after read'))
        # A separate proof must start with a full read on the same file.
        calls.clear()
        assert capture(proof=identity_module.IndexProof()) == observed
        assert calls.count('semantic_database_digest') == 1
    finally:
        if writer is not None:
            writer.close()
