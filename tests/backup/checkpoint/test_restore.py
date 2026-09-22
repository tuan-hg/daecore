"""Offline restore replaces canonical state or rolls the whole home back."""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.backup.checkpoint._restore_fixtures import (  # noqa: F401
    MASTER_KEY,
    _canonical_mutation,
    _config,
    _offline_restore_host,
    _read_project,
    _restore,
    _seed_governed_state,
    _seed_project,
    _share_home_identity,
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
        _share_home_identity(source_home, destination_home)
        _seed_project(destination_home, "destination-record", "replace me")
        _seed_governed_state(destination_home)
    derived_index = destination_home / "index.db"
    derived_index.write_bytes(b"derived-index-is-not-a-checkpoint-member")

    def _rebuild(config, *, required):
        assert required is True
        Path(config.index_path).write_bytes(b"rebuilt-from-restored-canonical-state")
        return 7

    monkeypatch.setattr(restore_module, "_rebuild_derived_index", _rebuild)

    engine = CanonicalCheckpointEngine(destination_home, MASTER_KEY)
    checkpoint_bytes = {p.relative_to(checkpoint): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in checkpoint.rglob('*') if p.is_file()}
    result = _restore(
        engine, _config(destination_home), checkpoint,
    )
    assert {p.relative_to(checkpoint): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in checkpoint.rglob('*') if p.is_file()} == checkpoint_bytes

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
        _share_home_identity(source_home, destination_home)
        _seed_project(destination_home, "destination-record", "keep me")
    derived_index = destination_home / "index.db"
    derived_index.write_bytes(b"original-derived-index")

    def _fail_rebuild(_config, *, required):
        assert required is True
        derived_index.write_bytes(b"partial-rebuild")
        raise RuntimeError("rebuild failed")

    monkeypatch.setattr(restore_module, "_rebuild_derived_index", _fail_rebuild)

    with pytest.raises(CheckpointError, match="rebuild failed"):
        engine = CanonicalCheckpointEngine(destination_home, MASTER_KEY)
        _restore(
            engine, _config(destination_home), checkpoint,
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
    _share_home_identity(source_home, destination_home)

    engine = CanonicalCheckpointEngine(destination_home, MASTER_KEY)
    result = _restore(
        engine, _config(destination_home), checkpoint,
    )

    assert result.project_count == 0
    assert result.record_count == 0
    assert result.replaced_existing is False
    assert result.index_rebuilt is False
    assert result.index_chunk_count == 0


@pytest.mark.parametrize('empty_checkpoint', [False, True])
def test_restore_fences_requests_newer_than_the_checkpoint_even_with_a_backward_clock(
    tmp_path, monkeypatch, empty_checkpoint,
):
    from contextlib import closing

    from daecore.backup.checkpoint import CanonicalCheckpointEngine
    from daecore.backup.checkpoint import restore as restore_module
    from daecore.memory.invocations import MutationInvocation, MutationRetryError, new_mutation_key
    from daecore.memory.store import MemoryStore
    from daecore.security.key_material import derive_memory_key

    source, destination, checkpoint = (tmp_path / name for name in ('source', 'destination', 'checkpoint'))
    config = _config(destination)
    with _canonical_mutation():
        if not empty_checkpoint:
            _seed_project(source, 'checkpoint', 'The retained checkpoint claim.')
        CanonicalCheckpointEngine(source, MASTER_KEY).create_explicit(checkpoint)
        _share_home_identity(source, destination)
        _seed_governed_state(destination)
        monkeypatch.setattr('time.time_ns', lambda: (1_800_000_000_100) * 1_000_000)
        old_key = new_mutation_key()
        arguments = {'content': 'The request that committed after the checkpoint.'}
        with closing(MemoryStore(config, encryption_key=derive_memory_key(MASTER_KEY))) as store:
            with MutationInvocation(store, old_key, 'remember', arguments) as invocation:
                record = store.remember(arguments['content']).record
                invocation.complete({'tool': 'remember', 'outcome': 'created', 'ok': True,
                                     'duration_ms': 0.0, 'id': record.id}, [record.id])

    monkeypatch.setattr('time.time_ns', lambda: (1_800_000_000_050) * 1_000_000)
    # Derived-index rebuilding has its own existing restore proofs; this test
    # keeps the actual plan, replacement, retry fence and reopen verification.
    monkeypatch.setattr(restore_module, '_rebuild_derived_index', lambda *_args, **_kw: 0)
    _restore(CanonicalCheckpointEngine(destination, MASTER_KEY), config, checkpoint)

    with _canonical_mutation(), closing(MemoryStore(config, encryption_key=derive_memory_key(MASTER_KEY), create=False)) as store:
        assert store.get(record.id) is None
        assert store.backend.mutation_retry_watermark() == 1_800_000_000_100
        monkeypatch.setattr('time.time_ns', lambda: (1_800_000_000_101) * 1_000_000)
        with pytest.raises(MutationRetryError) as refused:
            with MutationInvocation(store, old_key, 'remember', arguments):
                pytest.fail('a restored older ledger cannot readmit the old request')
        assert refused.value.code == 'idempotency_key_invalidated'
        with MutationInvocation(store, new_mutation_key(), 'remember', arguments) as fresh:
            assert fresh.replay is None


def test_an_empty_checkpoint_declares_that_it_would_leave_nothing(tmp_path) -> None:
    """The one case where "replace" and "erase" are the same act, said plainly.

    An empty checkpoint restores to an empty installation. Nothing in the
    engine forbids that -- a person may legitimately want it -- so the
    disclosure has to reach them before they approve, in the plan the command
    surface renders.
    """
    from daecore.backup.checkpoint import CanonicalCheckpointEngine
    from daecore.cli.backup_commands import _restore_plan_lines

    source_home = tmp_path / "empty-source"
    destination_home = tmp_path / "destination"
    checkpoint = tmp_path / "empty-checkpoint"
    CanonicalCheckpointEngine(source_home, MASTER_KEY).create_explicit(checkpoint)
    _share_home_identity(source_home, destination_home)
    with _canonical_mutation():
        _seed_project(destination_home, "destination-record", "about to go")

    engine = CanonicalCheckpointEngine(destination_home, MASTER_KEY)
    restore_plan = engine.plan_explicit_restore(_config(destination_home), checkpoint)
    plan = _restore_plan_lines(restore_plan)

    contents = [line for line in plan if line.startswith("contains:")]
    assert len(contents) == 1
    assert "records=0" in contents[0]
    assert "leaves this installation empty" in contents[0]


def test_restore_refuses_if_the_approved_checkpoint_is_replaced(
    tmp_path,
) -> None:
    from daecore.backup.checkpoint import CanonicalCheckpointEngine, CheckpointError

    home = tmp_path / 'home'
    approved = tmp_path / 'approved'
    replacement = tmp_path / 'replacement'
    with _canonical_mutation():
        _seed_project(home, 'first', 'approved checkpoint')
        engine = CanonicalCheckpointEngine(home, MASTER_KEY)
        engine.create_explicit(approved)
        _seed_project(home, 'second', 'replacement checkpoint')
        engine.create_explicit(replacement)
    config = _config(home)
    plan = engine.plan_explicit_restore(config, approved)
    shutil.rmtree(approved)
    shutil.copytree(replacement, approved)

    with pytest.raises(CheckpointError, match='changed after.*approved'):
        engine.restore_explicit(config, plan)


def test_restore_refuses_if_the_live_preimage_changes_after_approval(
    tmp_path,
) -> None:
    from daecore.backup.checkpoint import CanonicalCheckpointEngine, CheckpointError

    home = tmp_path / 'home'
    checkpoint = tmp_path / 'checkpoint'
    with _canonical_mutation():
        _seed_project(home, 'first', 'checkpoint body')
        engine = CanonicalCheckpointEngine(home, MASTER_KEY)
        engine.create_explicit(checkpoint)
    config = _config(home)
    plan = engine.plan_explicit_restore(config, checkpoint)
    with _canonical_mutation():
        _seed_project(home, 'second', 'arrived after approval')

    with pytest.raises(CheckpointError, match='live installation changed'):
        engine.restore_explicit(config, plan)


def test_empty_home_recovers_key_custody_from_the_checkpoint_identity(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.backup.checkpoint import CanonicalCheckpointEngine
    from daecore.backup.checkpoint import restore as restore_module
    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.security import key_material as km
    from daecore.security.key_material import _dpapi
    from tests._helpers.records import make_created_event, make_record

    entries: dict[tuple[str, str], str] = {}
    fake_keyring = SimpleNamespace(
        get_password=lambda service, account: entries.get((service, account)),
        set_password=lambda service, account, value: entries.__setitem__(
            (service, account), value,
        ),
        delete_password=lambda service, account: entries.pop(
            (service, account), None,
        ),
    )
    monkeypatch.setitem(sys.modules, 'keyring', fake_keyring)
    monkeypatch.setattr(_dpapi, 'available', lambda: False)
    monkeypatch.setattr(
        km, 'provisioning_order', lambda: (km.ProviderId.OS_KEYCHAIN,),
    )

    source = tmp_path / 'source'
    monkeypatch.setenv('DAECORE_HOME', str(source))
    master = km.bootstrap_master(home=source)
    checkpoint = tmp_path / 'checkpoint'
    with _canonical_mutation():
        backend = SqlcipherBackend(
            source / 'projects' / 'default',
            km.derive_memory_key(master.key),
        )
        record = make_record('checkpoint custody recovery')
        try:
            backend.commit_remember(record, make_created_event(record.id))
        finally:
            backend.close()
        CanonicalCheckpointEngine(source, master.key).create_explicit(checkpoint)

    destination = tmp_path / 'restored-home'
    config = _config(destination)
    monkeypatch.setenv('DAECORE_HOME', str(destination))
    monkeypatch.setattr(
        restore_module, '_rebuild_derived_index', lambda *_a, **_k: 0,
    )
    engine = CanonicalCheckpointEngine(destination, None)
    plan = engine.plan_explicit_restore(config, checkpoint)
    result = engine.restore_explicit(config, plan)

    assert result.record_count == 1
    assert km.provider_record_path(destination).is_file()
    assert km.resolve_master(config=config, home=destination).key == master.key


def test_restore_recovery_adapter_restores_only_its_bound_snapshot(tmp_path) -> None:
    from daecore.backup import core as backup_core
    from daecore.operations.recovery import OperationRecoveryRequest

    config = _config(tmp_path / "adapter")
    records = config.memory_root.parent / "projects" / "default" / "store.enc"
    records.parent.mkdir(parents=True)
    records.write_text("before\n", encoding="utf-8")
    journal_id = "a" * 32
    with backup_core._RESTORE_ROLLBACK_FAMILY.allocate(config.memory_root.parent, journal_id) as work:
        rollback = work.payload
        rollback.mkdir()
        backup_core._snapshot_restore_targets(config, rollback, journal_id=journal_id)
        work.retain('resumable', reason='restore recovery is pending', reference=journal_id)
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
            assert rollback.exists()  # Verification must finish before release.
            backup_core.STORE_RESTORE_RECOVERY_ADAPTER.release_verified_work(config.memory_root.parent, journal_id)
    finally:
        operation.close()
    assert not rollback.exists()


def test_checkpoint_restore_cannot_resurrect_completed_erasures(
    tmp_path,
    monkeypatch,
) -> None:
    """Checkpoint history predating a completed erasure is withheld on restore.

    A record deliberately re-created with a new incarnation is restored
    normally.
    """
    from datetime import UTC, datetime

    from daecore.backup.checkpoint import CanonicalCheckpointEngine
    from daecore.backup.checkpoint import restore as restore_module
    from daecore.memory.erasure_ledger import ErasureAuthority, ErasureTarget
    from tests._helpers.erasure import seal_erasure

    destination_home = tmp_path / "destination"
    checkpoint = tmp_path / "checkpoint"
    erased = seeded_reference("erased before checkpoint restore")
    recreated = seeded_reference("re-created after its erasure")
    with _canonical_mutation():
        _seed_project(destination_home, "erased", "erased before checkpoint restore")
        _seed_project(destination_home, "recreated", "re-created after its erasure")
        _seed_project(destination_home, "kept", "never erased")
        _seed_governed_state(destination_home)
        CanonicalCheckpointEngine(
            destination_home, MASTER_KEY,
        ).create_explicit(checkpoint)
        checkpoint_records = _read_project(destination_home)
        # Completed erasures after the checkpoint: markers + generation,
        # exactly as the executor commits them. The `recreated` marker belongs
        # to a different incarnation of the same content identity.
        with ErasureAuthority.open(
            destination_home, master_key=MASTER_KEY, create=True,
        ) as authority:
            seal_erasure(
                authority,
                [ErasureTarget(
                    erased, checkpoint_records[erased].incarnation_id,
                )],
                request_id='fg_' + 'a' * 32,
                at=datetime(2026, 8, 20, tzinfo=UTC),
            )
            seal_erasure(
                authority,
                [ErasureTarget(recreated, 'f' * 64)],
                request_id='fg_' + 'b' * 32,
                at=datetime(2026, 8, 1, tzinfo=UTC),
            )
    monkeypatch.setattr(
        restore_module, "_rebuild_derived_index", lambda *_a, **_k: 0,
    )

    engine = CanonicalCheckpointEngine(destination_home, MASTER_KEY)
    result = _restore(
        engine, _config(destination_home), checkpoint,
    )

    records = _read_project(destination_home)
    assert erased not in records
    assert recreated in records
    assert seeded_reference("never erased") in records
    assert result.erasure_refused_count == 1
    assert result.record_count == 2

    # The checkpoint's projects/ replacement reverted the store's meta, so
    # the enforcement pass must re-arm the monotone floor from the ledger —
    # otherwise deleting the ledger afterwards would read as a fresh
    # installation and disarm the rollback detector.
    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.security.key_material import derive_project_key

    backend = SqlcipherBackend(
        destination_home / "projects" / "default",
        derive_project_key(MASTER_KEY, "default"),
        mode="recovery-ro",
    )
    try:
        assert backend.erasure_generation_floor() == 2
    finally:
        backend.close()


def test_restore_uses_incarnation_identity_not_creation_time(
    tmp_path,
) -> None:
    """A matching historical incarnation is refused even with a bad clock."""
    from datetime import UTC, datetime

    from daecore.backup.checkpoint.restore import _enforce_erasure_authority
    from daecore.memory.erasure_ledger import ErasureAuthority, ErasureTarget
    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.security.key_material import derive_project_key
    from tests._helpers.erasure import seal_erasure

    home = tmp_path / "home"
    blank_time = seeded_reference("blank creation time")
    with _canonical_mutation():
        _seed_project(home, "blank", "blank creation time")
        _seed_project(home, "kept", "unmarked stays regardless")
        marked = _read_project(home)[blank_time]
        with ErasureAuthority.open(
            home, master_key=MASTER_KEY, create=True,
        ) as authority:
            seal_erasure(
                authority,
                [ErasureTarget(blank_time, marked.incarnation_id)],
                request_id='fg_' + 'c' * 32,
                at=datetime(2026, 8, 20, tzinfo=UTC),
            )
        backend = SqlcipherBackend(
            home / "projects" / "default",
            derive_project_key(MASTER_KEY, "default"),
        )
        try:
            conn = backend._connection()
            conn.execute(
                "UPDATE records SET created_at = '' WHERE id = ?",
                (blank_time,),
            )
            conn.commit()
        finally:
            backend.close()

        refused = _enforce_erasure_authority(
            _config(home), home, MASTER_KEY,
        )

    assert refused == 1
    records = _read_project(home)
    assert blank_time not in records
    assert seeded_reference("unmarked stays regardless") in records


def test_checkpoint_restore_fails_closed_when_the_erasure_ledger_is_unreadable(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.backup.checkpoint import CanonicalCheckpointEngine, CheckpointError
    from daecore.backup.checkpoint import restore as restore_module
    from daecore.memory.erasure_ledger import erasure_ledger_path

    destination_home = tmp_path / "destination"
    checkpoint = tmp_path / "checkpoint"
    with _canonical_mutation():
        _seed_project(destination_home, "seed", "restore fail closed")
        _seed_governed_state(destination_home)
        CanonicalCheckpointEngine(
            destination_home, MASTER_KEY,
        ).create_explicit(checkpoint)
    erasure_ledger_path(destination_home).write_bytes(b"not an encrypted ledger")
    monkeypatch.setattr(
        restore_module, "_rebuild_derived_index", lambda *_a, **_k: 0,
    )

    with pytest.raises(CheckpointError, match="erasure authority"):
        engine = CanonicalCheckpointEngine(destination_home, MASTER_KEY)
        _restore(
            engine, _config(destination_home), checkpoint,
        )

    # Planning refused before mutation, so the predecessor remains coherent.
    records = _read_project(destination_home)
    assert seeded_reference("restore fail closed") in records


def test_trusted_restore_boundary_clears_a_stale_external_breach(tmp_path) -> None:
    from daecore.assurance.integrity.breach import BreachWatcher
    from daecore.backup.checkpoint.restore import _clear_breach_after_trusted_restore
    from daecore.storage.meta_store import open_meta_store

    home = tmp_path / "home"
    with _canonical_mutation():
        from daecore.assurance.events import AssuranceEventType
        from daecore.assurance.integrity.transparency import (
            derive_signing_seed,
            write_signed_checkpoint,
        )

        store = open_meta_store(home, MASTER_KEY)
        ledger = store.assurance_ledger()
        ledger.append(
            AssuranceEventType.DECISION_COMMITTED,
            {"decision_kind": "restore-test", "outcome": "accepted"},
            correlation_id="restore-test",
        )
        write_signed_checkpoint(
            meta_store=store,
            ledger=ledger,
            signing_seed=derive_signing_seed(MASTER_KEY),
            checkpoint_id="restore-test",
        )
        store.close()
    watcher = BreachWatcher(home)
    watcher.record_integrity_failure("assurance_integrity_failed")
    (home / "mcp_events.jsonl").write_text("{not-json", encoding="utf-8")

    _clear_breach_after_trusted_restore(home, MASTER_KEY)

    assert watcher.current_state().active is False
