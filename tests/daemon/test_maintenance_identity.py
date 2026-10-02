from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon.maintenance import identity as identity_module
from daecore.daemon.maintenance.identity import (
    IndexIdentitySnapshot,
    StoreIdentitySnapshot,
    capture_installation_identity,
)
from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
from daecore.memory.store import MemoryStore
from daecore.storage.index import chunk_projection, connections, metadata, schema
from daecore.storage.index.generations import commit_generation
from tests._helpers.crypto import TEST_KEY


def test_capture_composes_path_free_stable_identity(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config_path = tmp_path / "home with spaces" / "daecore.toml"
    config_path.parent.mkdir(parents=True)
    config_path.write_bytes(b"schema_version = 1\n")
    config = SimpleNamespace(
        config_path=config_path,
        index_path=tmp_path / "index.db",
        registry_signature="c" * 16,
        index_signature=lambda: "d" * 16,
    )
    monkeypatch.setattr(
        identity_module,
        "_runtime_fingerprint",
        lambda: "a" * 32,
    )
    monkeypatch.setattr(
        identity_module,
        "_capture_store_identity",
        lambda _config: StoreIdentitySnapshot(
            semantic_sha256="b" * 64,
            schema_version="8",
            record_count=12,
            projection_outbox_count=2,
            projection_outbox_max_seq=19,
        ),
    )
    monkeypatch.setattr(
        identity_module,
        "_capture_index_identity",
        lambda _path: IndexIdentitySnapshot(
            generation=7,
            pointer_sha256="e" * 64,
            semantic_sha256="f" * 64,
            schema_version=str(schema.SCHEMA_VERSION),
            config_hash="c" * 16,
            chunk_count=120,
            indexed_at_micro="1784300000.25",
        ),
    )

    captured = capture_installation_identity(config)

    assert captured.runtime_fingerprint == "a" * 32
    assert captured.store_semantic_sha256 == "b" * 64
    assert captured.index_generation == 7
    assert captured.config_sha256 == hashlib.sha256(
        config_path.read_bytes()
    ).hexdigest()
    assert captured.config_index_signature == "c" * 16
    assert str(tmp_path) not in repr(captured)
    assert captured.captured_at.endswith("Z")


def test_capture_uses_workspace_signature_when_registry_signature_is_absent(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config = SimpleNamespace(
        config_path=None,
        index_path=tmp_path / "index.db",
        registry_signature=None,
        index_signature=lambda: "d" * 16,
    )
    monkeypatch.setattr(identity_module, "_runtime_fingerprint", lambda: "a" * 32)
    monkeypatch.setattr(
        identity_module,
        "_capture_store_identity",
        lambda _config: StoreIdentitySnapshot("b" * 64, "8", 1, 0, 0),
    )
    monkeypatch.setattr(
        identity_module,
        "_capture_index_identity",
        lambda _path: IndexIdentitySnapshot(
            1, None, None, str(schema.SCHEMA_VERSION), None, 0, None
        ),
    )

    captured = capture_installation_identity(config)

    assert captured.config_sha256 is None
    assert captured.config_index_signature == "d" * 16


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


def test_encrypted_store_snapshot_is_read_only_and_complete(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    try:
        snapshot = store.read_identity_snapshot()
    finally:
        store.close()

    assert snapshot["schema_version"] == str(ENCRYPTED_SCHEMA_VERSION)
    assert snapshot["record_count"] == 0
    assert snapshot["projection_outbox_count"] == 0
    assert snapshot["projection_outbox_max_seq"] == 0
    assert len(str(snapshot["semantic_sha256"])) == 64


@pytest.mark.usefixtures('generation_publication_authority')
def test_index_snapshot_binds_pointer_generation_rows_and_watermark(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from daecore.storage.index import key as index_key

    monkeypatch.setattr(
        index_key,
        "resolve_index_key",
        lambda *, index_path=None, home_dir=None: TEST_KEY,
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

    snapshot = identity_module._capture_index_identity(base)

    assert snapshot.generation == 1
    assert snapshot.schema_version == str(schema.SCHEMA_VERSION)
    assert snapshot.config_hash == "a" * 16
    assert snapshot.chunk_count == 0
    assert snapshot.indexed_at_micro == "1784300000.25"
    assert len(snapshot.pointer_sha256 or "") == 64
    assert len(snapshot.semantic_sha256 or "") == 64
