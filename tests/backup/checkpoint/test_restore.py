from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

MASTER_KEY = b"r" * 32


@pytest.fixture(autouse=True)
def _offline_restore_host(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "destination"))
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(
        mcp_launcher,
        "daemon_endpoint_alive",
        lambda *_args, **_kwargs: False,
    )


def _config(home):
    return SimpleNamespace(
        repo_root=home / "workspace",
        memory_root=home / "memory",
        index_path=home / "index.db",
    )


@contextmanager
def _canonical_mutation():
    """Seed fixtures under the ordinary canonical-store writer capability."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
        initiator=Initiator.INTERNAL,
    ):
        yield


def _record(record_id: str, content: str):
    from datetime import UTC, datetime

    from daecore.memory.coordinates import Attention, Origin
    from daecore.memory.schema import MemoryRecord, MemoryTier

    now = datetime(2026, 8, 14, tzinfo=UTC)
    return MemoryRecord(
        id=record_id,
        content=content,
        tier=MemoryTier.LONG,
        attention=Attention.ESTABLISHED,
        origin=Origin.AUTHORED,
        origin_subtype="test",
        content_types=["observation"],
        facet_posteriors={"observation": 1.0},
        classifier_version="checkpoint-restore-test",
        tau_version="checkpoint-restore-test",
        workspace_id="default",
        created_at=now,
        updated_at=now,
        observed_at=now,
        zone="unanchored",
    )


def _seed_project(home, record_id: str, content: str) -> None:
    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.security.keys import derive_project_key

    backend = SqlcipherBackend(
        home / "projects" / "default",
        derive_project_key(MASTER_KEY, "default"),
    )
    try:
        backend.write_records({record_id: _record(record_id, content)})
    finally:
        backend.close()


def _read_project(home):
    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.security.keys import derive_project_key

    backend = SqlcipherBackend(
        home / "projects" / "default",
        derive_project_key(MASTER_KEY, "default"),
        mode="recovery-ro",
    )
    try:
        return backend.read_records()
    finally:
        backend.close()


def _seed_governed_state(home) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.storage.meta_store import open_meta_store

    store = open_meta_store(home, MASTER_KEY)
    try:
        store.assurance_ledger().append(
            AssuranceEventType.DECISION_COMMITTED,
            {"decision_kind": "restore_fixture", "outcome": "accepted"},
            correlation_id="checkpoint-restore-test",
        )
    finally:
        store.close()


def test_checkpoint_restore_replaces_canonical_state_and_rebuilds_derived_index(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.backup.checkpoint import CanonicalCheckpointEngine
    from daecore.backup.checkpoint import restore as restore_module

    source_home = tmp_path / "source"
    destination_home = tmp_path / "destination"
    checkpoint = tmp_path / "checkpoint"
    with _canonical_mutation():
        _seed_project(source_home, "source-record", "from checkpoint")
        _seed_governed_state(source_home)
        CanonicalCheckpointEngine(source_home, MASTER_KEY).create_explicit(checkpoint)
        _seed_project(destination_home, "destination-record", "replace me")
        _seed_governed_state(destination_home)
    derived_index = destination_home / "index.db"
    derived_index.write_bytes(b"derived-index-is-not-a-checkpoint-member")

    def _rebuild(config, *, required):
        assert required is True
        Path(config.index_path).write_bytes(b"rebuilt-from-restored-canonical-state")
        return 7

    monkeypatch.setattr(restore_module, "_rebuild_derived_index", _rebuild)

    result = CanonicalCheckpointEngine(
        destination_home,
        MASTER_KEY,
    ).restore_explicit(
        _config(destination_home),
        checkpoint,
        force=True,
    )

    records = _read_project(destination_home)
    assert set(records) == {"source-record"}
    assert records["source-record"].content == "from checkpoint"
    assert derived_index.read_bytes() == b"rebuilt-from-restored-canonical-state"
    assert result.path == checkpoint
    assert result.project_count == 1
    assert result.record_count == 1
    assert result.replaced_existing is True
    assert result.index_rebuilt is True
    assert result.index_chunk_count == 7


def test_checkpoint_restore_requires_force_before_replacing_canonical_state(
    tmp_path,
) -> None:
    from daecore.backup.checkpoint import CanonicalCheckpointEngine, CheckpointError

    source_home = tmp_path / "source"
    destination_home = tmp_path / "destination"
    checkpoint = tmp_path / "checkpoint"
    with _canonical_mutation():
        _seed_project(source_home, "source-record", "from checkpoint")
        CanonicalCheckpointEngine(source_home, MASTER_KEY).create_explicit(checkpoint)
        _seed_project(destination_home, "destination-record", "keep me")

    with pytest.raises(CheckpointError, match="--force"):
        CanonicalCheckpointEngine(destination_home, MASTER_KEY).restore_explicit(
            _config(destination_home),
            checkpoint,
            force=False,
        )

    records = _read_project(destination_home)
    assert set(records) == {"destination-record"}
    assert records["destination-record"].content == "keep me"


def test_checkpoint_restore_rolls_back_canonical_and_index_when_rebuild_fails(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.backup.checkpoint import CanonicalCheckpointEngine, CheckpointError
    from daecore.backup.checkpoint import restore as restore_module

    source_home = tmp_path / "source"
    destination_home = tmp_path / "destination"
    checkpoint = tmp_path / "checkpoint"
    with _canonical_mutation():
        _seed_project(source_home, "source-record", "from checkpoint")
        CanonicalCheckpointEngine(source_home, MASTER_KEY).create_explicit(checkpoint)
        _seed_project(destination_home, "destination-record", "keep me")
    derived_index = destination_home / "index.db"
    derived_index.write_bytes(b"original-derived-index")

    def _fail_rebuild(_config, *, required):
        assert required is True
        derived_index.write_bytes(b"partial-rebuild")
        raise RuntimeError("rebuild failed")

    monkeypatch.setattr(restore_module, "_rebuild_derived_index", _fail_rebuild)

    with pytest.raises(CheckpointError, match="rebuild failed"):
        CanonicalCheckpointEngine(destination_home, MASTER_KEY).restore_explicit(
            _config(destination_home),
            checkpoint,
            force=True,
        )

    records = _read_project(destination_home)
    assert set(records) == {"destination-record"}
    assert records["destination-record"].content == "keep me"
    assert derived_index.read_bytes() == b"original-derived-index"


def test_empty_checkpoint_restore_needs_no_registry_or_derived_index(tmp_path) -> None:
    from daecore.backup.checkpoint import CanonicalCheckpointEngine

    source_home = tmp_path / "source"
    destination_home = tmp_path / "destination"
    checkpoint = tmp_path / "checkpoint"
    CanonicalCheckpointEngine(source_home, MASTER_KEY).create_explicit(checkpoint)

    result = CanonicalCheckpointEngine(
        destination_home,
        MASTER_KEY,
    ).restore_explicit(
        _config(destination_home),
        checkpoint,
    )

    assert result.project_count == 0
    assert result.record_count == 0
    assert result.replaced_existing is False
    assert result.index_rebuilt is False
    assert result.index_chunk_count == 0


def test_empty_checkpoint_cannot_erase_existing_state_without_force(tmp_path) -> None:
    from daecore.backup.checkpoint import CanonicalCheckpointEngine, CheckpointError

    source_home = tmp_path / "empty-source"
    destination_home = tmp_path / "destination"
    checkpoint = tmp_path / "empty-checkpoint"
    CanonicalCheckpointEngine(source_home, MASTER_KEY).create_explicit(checkpoint)
    with _canonical_mutation():
        _seed_project(destination_home, "destination-record", "keep me")

    with pytest.raises(CheckpointError, match="--force"):
        CanonicalCheckpointEngine(destination_home, MASTER_KEY).restore_explicit(
            _config(destination_home),
            checkpoint,
            force=False,
        )

    records = _read_project(destination_home)
    assert set(records) == {"destination-record"}
    assert records["destination-record"].content == "keep me"


def test_restore_recovery_adapter_restores_only_its_bound_snapshot(tmp_path) -> None:
    from daecore.backup import core as backup_core
    from daecore.operations.recovery import OperationRecoveryRequest

    config = _config(tmp_path / "adapter")
    records = config.memory_root.parent / "projects" / "default" / "store.enc"
    records.parent.mkdir(parents=True)
    records.write_text("before\n", encoding="utf-8")
    journal_id = "a" * 32
    rollback = backup_core._restore_rollback_dir(config, journal_id)
    backup_core._snapshot_restore_targets(
        config,
        rollback,
        journal_id=journal_id,
    )
    request = OperationRecoveryRequest(
        operation_type="daecore.cli.store.restore",
        journal_kind="store-restore-v1",
        journal_id=journal_id,
        manifest_hash="b" * 64,
        manifest_phase="cutover",
        frozen_identity_sha256="c" * 64,
    )
    plan = backup_core.STORE_RESTORE_RECOVERY_ADAPTER.inspect(config, request)
    records.write_text("after\n", encoding="utf-8")

    from daecore.operations.admission import admit_operation
    from daecore.operations.context import activate_operation_context
    from daecore.operations.contract import Initiator
    from daecore.operations.lease import acquire_operation_admission_lease

    operation = admit_operation(
        "daecore.cli.store.restore",
        initiator=Initiator.RECOVERY,
    )
    lease = acquire_operation_admission_lease(exclusive=True)
    assert lease is not None
    operation.bind_admission_lease(lease)
    operation._set_offline_phase("rollback")
    try:
        with activate_operation_context(operation):
            backup_core.STORE_RESTORE_RECOVERY_ADAPTER.apply(
                config,
                plan,
                operation_context=operation,
            )
            assert records.read_text(encoding="utf-8") == "before\n"
            backup_core.STORE_RESTORE_RECOVERY_ADAPTER.finalize(
                config,
                plan,
                operation_context=operation,
            )
    finally:
        operation.close()
    assert not rollback.exists()
