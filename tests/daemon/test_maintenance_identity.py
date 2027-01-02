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
from daecore.storage.index.generations.publication import commit_generation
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
            read_identity_snapshot=lambda **_: dict(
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
def test_an_index_with_a_broken_rule_is_attested_by_its_bytes(tmp_path, monkeypatch):
    """The rows read well, so only the check that runs beside that read can notice it."""
    from contextlib import closing

    from daecore.storage.index import key as index_key

    monkeypatch.setattr(index_key, 'resolve_index_key', lambda **_kwargs: TEST_KEY)
    base, path = tmp_path / 'index.db', tmp_path / 'index.db.gen-0001'
    with closing(connections.open_db(path, encryption_key=TEST_KEY)) as conn:
        chunk_projection.init_schema(conn, embed_dim=4)
        conn.commit()
    commit_generation(base, path, encryption_key=TEST_KEY)
    config = SimpleNamespace(index_path=base, memory_root=tmp_path / 'memory', registry_signature='c' * 16)
    assert capture_held_identity(config)[0].index_schema_version == str(schema.SCHEMA_VERSION)
    with closing(connections.open_db(path, encryption_key=TEST_KEY)) as conn:
        conn.execute('PRAGMA ignore_check_constraints=ON')
        conn.execute("INSERT INTO payload_withdrawals VALUES('not a reference')")
        conn.commit()
    held = identity_module.HeldReads()
    assert [capture_held_identity(config, held=held)[0].index_schema_version for _ in range(2)] == ['unreadable'] * 2


@pytest.mark.usefixtures('generation_publication_authority')
def test_pages_in_the_log_do_not_keep_a_read_from_being_shared(tmp_path, monkeypatch):
    """A running service leaves pages in the log, and only a file that holds everything can be recognized again."""
    from contextlib import closing

    from daecore import sqlite_identity
    from daecore.storage.index import key as index_key

    monkeypatch.setattr(index_key, 'resolve_index_key', lambda **_kwargs: TEST_KEY)
    monkeypatch.setattr(index_key, 'key_for_open', lambda **_kwargs: TEST_KEY)
    base, path = tmp_path / 'index.db', tmp_path / 'index.db.gen-0001'
    with closing(connections.open_db(path, encryption_key=TEST_KEY)) as conn:
        chunk_projection.init_schema(conn, embed_dim=4)
        conn.commit()
    commit_generation(base, path, encryption_key=TEST_KEY)
    config = SimpleNamespace(index_path=base, memory_root=tmp_path / 'memory', registry_signature='c' * 16)
    read, reads = sqlite_identity.semantic_database_digest, []
    monkeypatch.setattr(sqlite_identity, 'semantic_database_digest', lambda *args, **kwargs: reads.append(1) or read(*args, **kwargs))
    held = identity_module.HeldReads()
    with closing(connections.open_db(path, encryption_key=TEST_KEY)) as service:
        metadata.set_meta(service, 'proof_sample', 'in the log')
        service.commit()
        assert Path(str(path) + '-wal').stat().st_size
        identity_module.empty_index_log(config)
        first, second = (capture_held_identity(config, held=held)[0] for _ in range(2))
    assert len(reads) == 1 and first.index_semantic_sha256 == second.index_semantic_sha256
    identity_module.empty_index_log(SimpleNamespace(index_path=tmp_path / 'no such index.db'))


@pytest.mark.usefixtures('generation_publication_authority')
@pytest.mark.parametrize('change', [
    'none', 'database', 'wal', 'pointer', 'key unavailable', 'hash unavailable', 'changed during hash', 'changed after read',
])
def test_only_an_unchanged_standalone_index_can_share_its_read(tmp_path, monkeypatch, change):
    import os
    from contextlib import closing, contextmanager

    from daecore import sqlite_identity
    from daecore.daemon.maintenance.verification import installation_identity_sha256
    from daecore.storage.index import key as index_key
    from daecore.storage.index.pointer import pointer_path

    monkeypatch.setattr(index_key, 'resolve_index_key', lambda **_kwargs: TEST_KEY)
    base = tmp_path / 'index.db'
    path = tmp_path / 'index.db.gen-0001'
    with closing(connections.open_db(path, encryption_key=TEST_KEY)) as conn:
        chunk_projection.init_schema(conn, embed_dim=4)
        metadata.set_meta(conn, 'proof_sample', 'old')
        conn.commit()
    commit_generation(base, path, encryption_key=TEST_KEY)
    held = identity_module.HeldReads()
    config = SimpleNamespace(index_path=base, memory_root=tmp_path / 'memory', registry_signature='c' * 16)

    def capture(*, held=None):
        current, _ = capture_held_identity(config, held=held)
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
    assert capture(held=held) == original
    if change == 'key unavailable':
        from daecore.security.key_material import KeyMaterialUnavailableError

        def locked(**_kwargs):
            raise KeyMaterialUnavailableError('cannot deliver the key')

        monkeypatch.setattr(index_key, 'resolve_index_key', locked)
        denied, _ = capture_held_identity(config, held=held)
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
        elif change == 'pointer':
            with pointer_path(base).open('ab') as pointer:
                pointer.write(b'\n')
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

        observed = capture(held=held)
        # The same bytes pass the same integrity check, so a reused read repeats neither.
        reads = 1 if change == 'none' else 2
        assert (calls.count('require_database_integrity'), calls.count('semantic_database_digest')) == (reads, reads)
        assert observed == capture()
        assert (observed != original) == (change in ('database', 'wal', 'pointer', 'changed after read'))
        # Another operation must start with a full read of the same file.
        calls.clear()
        assert capture(held=identity_module.HeldReads()) == observed
        assert calls.count('semantic_database_digest') == 1
    finally:
        if writer is not None:
            writer.close()


@pytest.mark.parametrize('change', [
    'none', 'database', 'wal', 'damaged', 'key unavailable', 'hash unavailable', 'changed during hash', 'changed after read',
])
def test_only_an_unchanged_standalone_store_can_share_its_read(tmp_path, monkeypatch, change):
    import os
    from contextlib import closing, contextmanager

    from daecore import sqlite_identity
    from daecore.daemon import identity
    from daecore.daemon.maintenance.verification import installation_identity_sha256
    from daecore.memory import store as store_module
    from daecore.memory.canonical import store_schema
    from daecore.storage.database import open_encrypted_db

    monkeypatch.setattr(identity, 'runtime_fingerprint', lambda: 'a' * 32)
    config = SimpleNamespace(**vars(store_config(tmp_path)), config_path=None, index_path=tmp_path / 'index.db',
                             registry_signature='c')
    with closing(MemoryStore(config)) as store:
        store.read_identity_snapshot()
        path, key = store.database.store_path, store.database._key

    def edit_store(connection):
        connection.execute("UPDATE daecore_meta SET value='7' WHERE key='project_link_revision'")
        connection.commit()

    with closing(open_encrypted_db(path, key)) as settle:
        settle.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    before, held, calls = path.stat(), identity_module.HeldReads(), []

    def capture(held=None):
        current, read = capture_held_identity(config, held=held)
        return installation_identity_sha256(current), read and read.identity['whole_sha256'], current.store_schema_version

    original = capture()

    def observe(name):
        run = getattr(sqlite_identity, name)

        def counted(*args, **kwargs):
            calls.append(name)
            return run(*args, **kwargs)

        monkeypatch.setattr(sqlite_identity, name, counted)

    observe('semantic_database_digests')
    observe('require_database_integrity')
    assert capture(held) == original

    writer = None
    try:
        if change == 'key unavailable':
            monkeypatch.setattr(store_module.MemoryStore, '__init__', _refuse_key)
            assert capture(held)[2] == 'locked'
            return
        if change == 'database':
            with closing(open_encrypted_db(path, key)) as editor:
                edit_store(editor)
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            assert path.stat().st_size == before.st_size, 'size and time alone would not show this edit'
        elif change == 'wal':
            writer = open_encrypted_db(path, key)
            edit_store(writer)
            assert Path(str(path) + '-wal').stat().st_size
        elif change == 'damaged':
            data = bytearray(path.read_bytes())
            data[len(data) // 2] ^= 1
            path.write_bytes(data)
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        elif change in ('hash unavailable', 'changed during hash'):
            def unstable(stream, algorithm):
                assert Path(stream.name) == path
                if change == 'hash unavailable':
                    raise PermissionError('cannot hash this file')
                result = hashlib.file_digest(stream, algorithm)
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 10**9))
                return result

            monkeypatch.setattr(identity_module, 'hashlib', SimpleNamespace(file_digest=unstable, sha256=hashlib.sha256))
        elif change == 'changed after read':
            snapshot = store_schema.open_store_snapshot

            @contextmanager
            def change_after_read(*args, **kwargs):
                with snapshot(*args, **kwargs) as reader:
                    yield reader
                monkeypatch.setattr(store_schema, 'open_store_snapshot', snapshot)
                with closing(open_encrypted_db(path, key)) as editor:
                    edit_store(editor)

            monkeypatch.setattr(store_schema, 'open_store_snapshot', change_after_read)

        observed = capture(held)
        reads = 1 if change == 'none' else 2
        if change == 'damaged':
            assert observed[2] == 'unreadable' and observed != original
            return
        assert (calls.count('require_database_integrity'), calls.count('semantic_database_digests')) == (reads, reads)
        assert observed == capture()
        assert (observed != original) == (change in ('database', 'wal', 'changed after read'))
        calls.clear()
        assert capture(identity_module.HeldReads()) == observed
        assert calls.count('semantic_database_digests') == 1, 'another operation reads everything itself'
    finally:
        if writer is not None:
            writer.close()


def _refuse_key(*_args, **_kwargs):
    from daecore.memory.store import EcsRequiredButUnavailableError

    raise EcsRequiredButUnavailableError('cannot deliver the key')
