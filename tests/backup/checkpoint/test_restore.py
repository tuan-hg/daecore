"""Offline restore replaces canonical state or rolls the whole home back."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.backup.checkpoint._restore_fixtures import (  # noqa: F401
    MASTER_KEY,
    _canonical_mutation,
    _config,
    _offline_restore_host,
    _read_project,
    _seed_governed_state,
    _seed_project,
    seeded_reference,
)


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
    assert set(records) == {seeded_reference("from checkpoint")}
    assert records[seeded_reference("from checkpoint")].content == "from checkpoint"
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
    assert set(records) == {seeded_reference("keep me")}
    assert records[seeded_reference("keep me")].content == "keep me"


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
    assert set(records) == {seeded_reference("keep me")}
    assert records[seeded_reference("keep me")].content == "keep me"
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
    assert set(records) == {seeded_reference("keep me")}
    assert records[seeded_reference("keep me")].content == "keep me"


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
