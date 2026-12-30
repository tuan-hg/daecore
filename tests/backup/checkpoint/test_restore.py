"""Offline restore replaces canonical state or rolls the whole home back."""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.storage.index.pointer import pointer_path, resolve_index_path
from tests._helpers.scanner import only_windows_refuses
from tests.backup.checkpoint._restore_fixtures import (  # noqa: F401
    MASTER_KEY,
    _canonical_mutation,
    _config,
    _offline_restore_host,
    _project_with,
    _publish_index_bytes,
    _read_project,
    _restore,
    _seed_governed_state,
    _seed_project,
    _share_home_identity,
    seeded_reference,
)


def test_restore_refuses_a_checkpoint_taken_with_the_previous_store_layout(tmp_path, monkeypatch):
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.memory.canonical import store_schema

    source, destination, checkpoint = (tmp_path / name for name in ('source', 'destination', 'checkpoint'))
    with _canonical_mutation():
        # Only the layout can be faked: the table definitions carry the payload version from import.
        with monkeypatch.context() as writer:
            writer.setattr(store_schema, 'ENCRYPTED_SCHEMA_VERSION', 39)
            _seed_project(source, 'old-record', 'From the previous layout.')
            CanonicalCheckpointEngine(source, MASTER_KEY).create_explicit(checkpoint)
        _share_home_identity(source, destination)
        _seed_project(destination, 'current-record', 'Keep this record.')
    with pytest.raises(CheckpointError, match='store=39'):
        CanonicalCheckpointEngine(destination, MASTER_KEY).plan_explicit_restore(checkpoint)
    assert set(_read_project(destination)) == {seeded_reference('Keep this record.')}


def test_checkpoint_restore_replaces_canonical_state_and_rebuilds_derived_index(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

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
    derived_index = _publish_index_bytes(
        destination_home / "index.db", b"derived-index-is-not-a-checkpoint-member", 1,
    )

    def _rebuild(config):
        _publish_index_bytes(config.index_path, b"rebuilt-from-restored-canonical-state", 2)
        return 7

    _project_with(monkeypatch, tmp_path, _rebuild)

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
    assert resolve_index_path(derived_index).read_bytes() == b"rebuilt-from-restored-canonical-state"
    assert result.path == checkpoint
    assert result.project_count == 1
    assert result.record_count == 1
    assert result.replaced_existing is True
    assert result.index_rebuilt is True
    assert result.index_chunk_count == 7


@only_windows_refuses
@pytest.mark.parametrize('live', ['meta.enc', 'projects/*/store.enc'], ids=['settings', 'memories'])
def test_a_program_that_reads_a_live_store_only_delays_the_restore(tmp_path, monkeypatch, scanner, live):
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    source, destination, checkpoint = (tmp_path / name for name in ('source', 'destination', 'checkpoint'))
    with _canonical_mutation():
        _seed_project(source, 'source-record', 'from checkpoint')
        _seed_governed_state(source)
        CanonicalCheckpointEngine(source, MASTER_KEY).create_explicit(checkpoint)
        _share_home_identity(source, destination)
        _seed_project(destination, 'destination-record', 'replace me')
        _seed_governed_state(destination)
    _project_with(monkeypatch, tmp_path, lambda _config: 7)
    [store] = destination.glob(live)
    scanner.open(store, lets='read write')

    _restore(CanonicalCheckpointEngine(destination, MASTER_KEY), _config(destination), checkpoint)

    assert scanner.waited > 0
    assert set(_read_project(destination)) == {seeded_reference('from checkpoint')}


def test_restore_leaves_the_checkpoint_unchanged(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.security.key_material import derive_project_key

    def project(home, **kwargs):
        return CanonicalDatabase(home / "projects" / "default", derive_project_key(MASTER_KEY, "default"), **kwargs)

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
    _project_with(monkeypatch, tmp_path, lambda config: 1)
    checkpoint_bytes = {p.relative_to(checkpoint): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in checkpoint.rglob('*') if p.is_file()}

    result = _restore(CanonicalCheckpointEngine(destination_home, MASTER_KEY), _config(destination_home), checkpoint)

    assert result.record_count == 1
    assert {p.relative_to(checkpoint): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in checkpoint.rglob('*') if p.is_file()} == checkpoint_bytes
    restored = project(destination_home, mode="recovery-ro")
    try:
        assert set(restored.read_records()) == {seeded_reference("from checkpoint")}
    finally:
        restored.close()


@pytest.mark.parametrize("workspaces", [True, False], ids=["workspace", "memory-only"])
def test_checkpoint_restore_rolls_back_canonical_and_index_when_rebuild_fails(
    tmp_path,
    monkeypatch,
    workspaces,
) -> None:
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.backup.checkpoint.inspection import inspect_project

    source_home = tmp_path / "source"
    destination_home = tmp_path / "destination"
    checkpoint = tmp_path / "checkpoint"
    with _canonical_mutation():
        _seed_project(source_home, "source-record", "from checkpoint")
        CanonicalCheckpointEngine(source_home, MASTER_KEY).create_explicit(checkpoint)
        _share_home_identity(source_home, destination_home)
        _seed_project(destination_home, "destination-record", "keep me")
    derived_index = _publish_index_bytes(destination_home / "index.db", b"original-derived-index", 1)
    store_file = destination_home / "projects/default/store.enc"
    original_store = inspect_project(store_file, "default", MASTER_KEY).whole_sha256
    original_pointer = pointer_path(derived_index).read_bytes()
    original_generation = resolve_index_path(derived_index)

    def _fail_rebuild(config):
        assert set(_read_project(destination_home)) == {seeded_reference("from checkpoint")}
        original_generation.write_bytes(b"damaged index")
        _publish_index_bytes(config.index_path, b"partial-rebuild", 2)
        assert resolve_index_path(derived_index).read_bytes() == b"partial-rebuild"
        raise RuntimeError("rebuild failed")

    _project_with(monkeypatch, tmp_path, _fail_rebuild, workspaces=workspaces)

    with pytest.raises(CheckpointError, match="rebuild failed"):
        engine = CanonicalCheckpointEngine(destination_home, MASTER_KEY)
        _restore(
            engine, _config(destination_home), checkpoint,
        )

    records = _read_project(destination_home)
    assert set(records) == {seeded_reference("keep me")}
    assert records[seeded_reference("keep me")].content == "keep me"
    assert inspect_project(store_file, "default", MASTER_KEY).whole_sha256 == original_store
    assert pointer_path(derived_index).read_bytes() == original_pointer
    assert resolve_index_path(derived_index) == original_generation
    assert original_generation.read_bytes() == b"original-derived-index"


def test_empty_checkpoint_restore_needs_no_registry_or_derived_index(tmp_path) -> None:
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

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
def test_restore_runs_a_request_newer_than_the_checkpoint_as_a_new_action(
    tmp_path, monkeypatch, empty_checkpoint,
):
    from contextlib import closing

    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.memory.canonical.retry_outcomes import MutationInvocation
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
        arguments = {'content': 'The request that committed after the checkpoint.'}
        with closing(MemoryStore(config, encryption_key=derive_memory_key(MASTER_KEY))) as store:
            with MutationInvocation(store, 'remember', arguments) as invocation:
                record = store.remember(arguments['content']).record
                invocation.complete({'tool': 'remember', 'outcome': 'created', 'ok': True,
                                     'duration_ms': 0.0, 'id': record.id}, [record.id])

    # Derived-index rebuilding has its own existing restore proofs; this test
    # keeps the actual plan, replacement and reopen verification.
    _project_with(monkeypatch, tmp_path)
    _restore(CanonicalCheckpointEngine(destination, MASTER_KEY), config, checkpoint)

    # An empty checkpoint restores to an empty installation; the retry provisions it.
    with _canonical_mutation(), closing(MemoryStore(config, encryption_key=derive_memory_key(MASTER_KEY),
                                                    create=empty_checkpoint)) as store:
        assert store.get(record.id) is None
        # The restored ledger predates the request, so repeating it applies it again.
        with MutationInvocation(store, 'remember', arguments) as retried:
            assert retried.replay is None


def test_an_empty_checkpoint_declares_that_it_would_leave_nothing(tmp_path) -> None:
    """The one case where "replace" and "erase" are the same act, said plainly.

    An empty checkpoint restores to an empty installation. Nothing in the
    engine forbids that -- a person may legitimately want it -- so the
    disclosure has to reach them before they approve, in the plan the command
    surface renders.
    """
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.cli.commands.memory.backup import _restore_review

    source_home = tmp_path / "empty-source"
    destination_home = tmp_path / "destination"
    checkpoint = tmp_path / "empty-checkpoint"
    CanonicalCheckpointEngine(source_home, MASTER_KEY).create_explicit(checkpoint)
    _share_home_identity(source_home, destination_home)
    with _canonical_mutation():
        _seed_project(destination_home, "destination-record", "about to go")

    engine = CanonicalCheckpointEngine(destination_home, MASTER_KEY)
    restore_plan = engine.plan_explicit_restore(checkpoint)
    rows, attention = _restore_review(restore_plan)

    assert dict(rows)["Holds"] == "no memory or health records"
    assert attention == ["This checkpoint holds no memory: restoring it leaves this installation empty."]


def test_restore_refuses_if_the_approved_checkpoint_is_replaced(
    tmp_path,
) -> None:
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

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
    plan = engine.plan_explicit_restore(approved)
    shutil.rmtree(approved)
    shutil.copytree(replacement, approved)

    with pytest.raises(CheckpointError, match='changed after.*approved'):
        engine.restore_explicit(config, plan)


def test_restore_refuses_if_the_live_preimage_changes_after_approval(
    tmp_path,
) -> None:
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    home = tmp_path / 'home'
    checkpoint = tmp_path / 'checkpoint'
    with _canonical_mutation():
        _seed_project(home, 'first', 'checkpoint body')
        engine = CanonicalCheckpointEngine(home, MASTER_KEY)
        engine.create_explicit(checkpoint)
    config = _config(home)
    plan = engine.plan_explicit_restore(checkpoint)
    with _canonical_mutation():
        _seed_project(home, 'second', 'arrived after approval')

    with pytest.raises(CheckpointError, match='live installation changed'):
        engine.restore_explicit(config, plan)


def _damage_live_store(live_store, damage) -> None:
    """Make the live project store fail verification the way a real fault would."""
    if damage == 'schema':
        from daecore.security.key_material import derive_project_key
        from daecore.storage.database import open_encrypted_db

        conn = open_encrypted_db(live_store, derive_project_key(MASTER_KEY, 'default'))
        try:
            conn.execute("UPDATE daecore_meta SET value='999' WHERE key='encrypted_schema_version'")
            conn.commit()
        finally:
            conn.close()
    elif damage == 'unreadable':
        live_store.write_bytes(b'not an encrypted database')


@pytest.mark.parametrize('damage', [None, 'schema', 'unreadable'])
def test_cli_restore_preview_verifies_real_backup_without_changing_home_or_fencing(tmp_path, monkeypatch, capsys, damage):
    import json

    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.cli.commands.memory import backup
    from daecore.cli.entry import main

    home, checkpoint = tmp_path / 'destination', tmp_path / 'preview-checkpoint'
    with _canonical_mutation():
        _seed_project(home, 'first', 'backed up memory')
        engine = CanonicalCheckpointEngine(home, MASTER_KEY)
        engine.create_explicit(checkpoint)
        _seed_project(home, 'later', 'keep until approval')
        _damage_live_store(home / 'projects' / 'default' / 'store.enc', damage)
    monkeypatch.setattr(backup, 'load_config', lambda: _config(home))
    monkeypatch.setattr(backup, '_checkpoint_engine', lambda _config: engine)
    before = {p.relative_to(tmp_path): p.read_bytes() for parent in (home, checkpoint)
              for p in parent.rglob('*') if p.is_file() and not p.name.endswith('-shm')}
    monkeypatch.setattr(sys, 'argv', ['daecore', 'memory', 'restore', str(checkpoint), '--dry-run', '--json'])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert not payload['approved']
    assert payload['ok'] and payload['action'] == 'preview'
    assert 'schema_version' not in payload
    assert payload['contains']['records'] == 1
    assert payload['checkpoint_id'] and payload['manifest_digest']
    # A damaged store is what restore repairs: the preview names it and why, before approval.
    damaged = payload['damaged_live_stores']
    if damage:
        assert [entry['path'] for entry in damaged] == ['projects/default/store.enc']
        assert ('store=999' if damage == 'schema' else 'not a database') in damaged[0]['reason']
        # Schema damage still discloses the erasure floor; an unreadable store cannot, and the
        # preview says that only the erasure ledger then keeps later erasures erased.
        assert damaged[0]['erasure_floor_unknown'] is (damage == 'unreadable')
    else:
        assert damaged == []
    assert payload['permanent_erasure_preserved'] is (damage != 'unreadable')
    after = {p.relative_to(tmp_path): p.read_bytes() for parent in (home, checkpoint)
             for p in parent.rglob('*') if p.is_file() and not p.name.endswith('-shm')}
    # Read-only SQLite coordinates with live writers through empty WAL sidecars.
    created = {path: data for path, data in after.items() if path not in before}
    allowed = {path.with_name(path.name + '-wal') for path in before if path.suffix == '.enc' and path.parts[0] == 'destination'}
    assert set(created) <= allowed and all(data == b'' for data in created.values())
    assert after == {**before, **created}
    if not damage:
        assert set(_read_project(home)) == {seeded_reference('backed up memory'), seeded_reference('keep until approval')}


def _damaged_home(tmp_path, damage):
    """One installation whose live store broke after its checkpoint was taken."""
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    home, checkpoint = tmp_path / 'destination', tmp_path / 'checkpoint'
    with _canonical_mutation():
        _seed_project(home, 'first', 'backed up memory')
        engine = CanonicalCheckpointEngine(home, MASTER_KEY)
        engine.create_explicit(checkpoint)
        live_store = home / 'projects' / 'default' / 'store.enc'
        _damage_live_store(live_store, damage)
    return home, checkpoint, engine, live_store


@pytest.mark.parametrize('damage', ['schema', 'unreadable'])
def test_restore_replaces_a_damaged_store_and_keeps_its_exact_bytes(tmp_path, monkeypatch, damage):
    """Repairing a damaged store is what restore is for; the damaged bytes are not deleted."""
    home, checkpoint, engine, live_store = _damaged_home(tmp_path, damage)
    damaged_bytes = live_store.read_bytes()
    _project_with(monkeypatch, tmp_path)

    plan = engine.plan_explicit_restore(checkpoint)
    assert [store.path for store in plan.damaged_live_stores] == ['projects/default/store.enc']
    result = engine.restore_explicit(_config(home), plan)

    assert set(_read_project(home)) == {seeded_reference('backed up memory')}
    assert result.kept_aside is not None and result.kept_aside.parent == home / 'recovery'
    assert (result.kept_aside / 'projects' / 'default' / 'store.enc').read_bytes() == damaged_bytes


def test_a_damaged_store_written_after_approval_is_kept_aside_as_replaced(tmp_path, monkeypatch):
    """Damage can still let Daecore write until restore stops it; those bytes are kept, not refused."""
    home, checkpoint, engine, live_store = _damaged_home(tmp_path, 'unreadable')
    plan = engine.plan_explicit_restore(checkpoint)
    live_store.write_bytes(b'damaged differently after approval')
    _project_with(monkeypatch, tmp_path)

    result = engine.restore_explicit(_config(home), plan)

    assert set(_read_project(home)) == {seeded_reference('backed up memory')}
    kept = result.kept_aside / 'projects' / 'default' / 'store.enc'
    assert kept.read_bytes() == b'damaged differently after approval'


def test_restore_refuses_if_a_damaged_store_recovers_after_approval(tmp_path):
    """Approval covered replacing a damaged store, not one that verifies again."""
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    home, checkpoint = tmp_path / 'destination', tmp_path / 'checkpoint'
    with _canonical_mutation():
        _seed_project(home, 'first', 'backed up memory')
        engine = CanonicalCheckpointEngine(home, MASTER_KEY)
        engine.create_explicit(checkpoint)
    live_store = home / 'projects' / 'default' / 'store.enc'
    healthy = live_store.read_bytes()
    live_store.write_bytes(b'not an encrypted database')
    plan = engine.plan_explicit_restore(checkpoint)
    assert [store.path for store in plan.damaged_live_stores] == ['projects/default/store.enc']
    live_store.write_bytes(healthy)

    with pytest.raises(CheckpointError, match='live installation changed'):
        engine.restore_explicit(_config(home), plan)
    assert live_store.read_bytes() == healthy


def test_restore_refuses_if_a_damaged_store_stops_disclosing_its_erasure_floor(tmp_path):
    """Approval promised erasure on a floor that still read; once it no longer reads, that promise changed."""
    from daecore.backup.checkpoint.contracts import CheckpointError

    home, checkpoint, engine, live_store = _damaged_home(tmp_path, 'schema')
    plan = engine.plan_explicit_restore(checkpoint)
    assert [store.erasure_floor_unknown for store in plan.damaged_live_stores] == [False]
    live_store.write_bytes(b'not an encrypted database')

    with pytest.raises(CheckpointError, match='live installation changed'):
        engine.restore_explicit(_config(home), plan)
    assert live_store.read_bytes() == b'not an encrypted database'


def test_a_failed_restore_returns_the_exact_damaged_store(tmp_path, monkeypatch):
    from daecore.backup.checkpoint.contracts import CheckpointError

    home, checkpoint, engine, live_store = _damaged_home(tmp_path, 'unreadable')

    def _fail_rebuild(_config):
        raise RuntimeError('rebuild failed')

    _project_with(monkeypatch, tmp_path, _fail_rebuild)
    with pytest.raises(CheckpointError, match='rebuild failed'):
        _restore(engine, _config(home), checkpoint)

    assert live_store.read_bytes() == b'not an encrypted database'
    assert not list(home.glob('recovery/damaged-*'))


def test_a_failed_copy_aside_leaves_an_active_breach_gate_in_place(tmp_path, monkeypatch):
    """A rollback restores the damaged store but not the breach gate, so nothing may fail after the gate clears."""
    from daecore import private_files
    from daecore.assurance.integrity.breach import BreachWatcher
    from daecore.backup.checkpoint.contracts import CheckpointError

    home, checkpoint, engine, live_store = _damaged_home(tmp_path, 'unreadable')
    watcher = BreachWatcher(home)
    watcher.record_integrity_failure('assurance_integrity_failed')
    _project_with(monkeypatch, tmp_path)
    open_private = private_files.open_private

    def _disk_full(path, *args, **kwargs):
        if 'recovery' in Path(path).parts:
            raise OSError(28, 'No space left on device')
        return open_private(path, *args, **kwargs)

    monkeypatch.setattr(private_files, 'open_private', _disk_full)
    with pytest.raises(CheckpointError, match='No space left'):
        _restore(engine, _config(home), checkpoint)

    assert watcher.current_state().active
    assert live_store.read_bytes() == b'not an encrypted database'
    assert not list(home.glob('recovery/damaged-*'))


def test_a_restore_failing_after_the_copy_aside_keeps_no_second_copy(tmp_path, monkeypatch):
    """The rollback puts the damaged store itself back, so its kept copy is removed."""
    from daecore.assurance.integrity.breach import BreachWatcher
    from daecore.backup.checkpoint.contracts import CheckpointError

    home, checkpoint, engine, live_store = _damaged_home(tmp_path, 'unreadable')
    # This checkpoint carries no signed assurance boundary, so the gate cannot
    # clear: restore fails right after the copy aside.
    BreachWatcher(home).record_integrity_failure('assurance_integrity_failed')
    _project_with(monkeypatch, tmp_path)
    with pytest.raises(CheckpointError, match='complete integrity proof'):
        _restore(engine, _config(home), checkpoint)

    assert BreachWatcher(home).current_state().active
    assert live_store.read_bytes() == b'not an encrypted database'
    assert not list(home.glob('recovery/damaged-*'))


@pytest.mark.parametrize('read', ['inspection', 'floor'])
@pytest.mark.parametrize('failure', ['busy', 'wrapped-busy', 'memory'])
def test_contention_or_exhausted_memory_refuses_the_plan_rather_than_reading_as_damage(
    tmp_path, monkeypatch, failure, read,
):
    """A busy, interrupted or memory-starved read says nothing about the database's content."""
    import sqlite3

    from daecore.backup.checkpoint import inspection, restore
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.storage.database import EncryptedDbUnavailable

    class Busy(Exception):
        sqlite_errorcode = sqlite3.SQLITE_BUSY

    message = 'out of memory' if failure == 'memory' else 'database is locked'

    def _unreadable(*_args, **_kwargs):
        if failure == 'memory':
            raise MemoryError(message)
        if failure == 'wrapped-busy':
            # The driver wraps some failures, such as the cipher integrity check's.
            raise EncryptedDbUnavailable(f'cipher_integrity_check failed: {message}') from Busy(message)
        raise Busy(message)

    def _damaged(*_args, **_kwargs):
        raise ValueError('content damaged')

    home, checkpoint, engine, _live_store = _damaged_home(tmp_path, None)
    monkeypatch.setattr(inspection, 'inspect_project', _unreadable if read == 'inspection' else _damaged)
    if read == 'floor':
        monkeypatch.setattr(restore, 'open_encrypted_db', _unreadable)
    with pytest.raises(CheckpointError, match=f'could not be verified: .*{message}'):
        engine.plan_explicit_restore(checkpoint)


def test_a_damaged_store_does_not_relax_the_installation_identity_check(tmp_path):
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    foreign, checkpoint = tmp_path / 'other-installation', tmp_path / 'foreign-checkpoint'
    with _canonical_mutation():
        _seed_project(foreign, 'foreign', 'another installation')
        CanonicalCheckpointEngine(foreign, MASTER_KEY).create_explicit(checkpoint)
    home, _own_checkpoint, engine, _live_store = _damaged_home(tmp_path, 'unreadable')

    with pytest.raises(CheckpointError, match='different installation identity'):
        engine.plan_explicit_restore(checkpoint)


def test_restore_preview_refuses_damaged_custody_on_a_partial_home(tmp_path, monkeypatch, capsys):
    import json

    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.cli.entry import main
    from tests._authority_fixtures import write_authority

    home, checkpoint = tmp_path / 'destination', tmp_path / 'empty-backup'
    CanonicalCheckpointEngine(home, MASTER_KEY).create_explicit(checkpoint)
    write_authority(home)
    (home / '.keystore' / 'provider.json').write_bytes(b'\xff')
    before = {p.relative_to(tmp_path): p.read_bytes() for parent in (home, checkpoint)
              for p in parent.rglob('*') if p.is_file()}
    monkeypatch.setattr(sys, 'argv', ['daecore', 'memory', 'restore', str(checkpoint), '--dry-run', '--json'])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert not result['ok'] and not result['approved']
    assert 'could not be verified' in result['detail']
    assert {p.relative_to(tmp_path): p.read_bytes() for parent in (home, checkpoint)
            for p in parent.rglob('*') if p.is_file()} == before


def test_empty_home_recovers_key_custody_from_the_checkpoint_identity(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.security import key_material as km
    from daecore.security.key_material import _bootstrap, _dpapi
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
        _bootstrap, 'provisioning_order', lambda: (km.ProviderId.OS_KEYCHAIN,),
    )

    source = tmp_path / 'source'
    monkeypatch.setenv('DAECORE_HOME', str(source))
    master = km.bootstrap_master(home=source)
    checkpoint = tmp_path / 'checkpoint'
    with _canonical_mutation():
        database = CanonicalDatabase(
            source / 'projects' / 'default',
            km.derive_memory_key(master.key),
        )
        record = make_record('checkpoint custody recovery')
        try:
            database.commit_remember(record, make_created_event(record.id))
        finally:
            database.close()
        CanonicalCheckpointEngine(source, master.key).create_explicit(checkpoint)

    destination = tmp_path / 'restored-home'
    config = _config(destination)
    monkeypatch.setenv('DAECORE_HOME', str(destination))
    _project_with(monkeypatch, tmp_path)
    engine = CanonicalCheckpointEngine(destination, None)
    plan = engine.plan_explicit_restore(checkpoint)
    result = engine.restore_explicit(config, plan)

    assert result.record_count == 1
    assert km.provider_record_path(destination).is_file()
    assert km.resolve_master(config=config, home=destination).key == master.key


def test_rollback_replaces_a_linked_store_file_without_writing_through_it(tmp_path) -> None:
    from daecore.backup import core as backup_core

    config = _config(tmp_path / "linked")
    home = config.memory_root.parent
    home.mkdir(parents=True, exist_ok=True)
    meta = home / "meta.enc"
    meta.write_bytes(b"meta before")
    journal_id = "c" * 32
    with backup_core.RESTORE_ROLLBACK_FAMILY.allocate(home, journal_id) as work:
        rollback = work.payload
        backup_core.snapshot_restore_targets(config, rollback, journal_id=journal_id)
        work.retain('resumable', reason='restore recovery is pending', reference=journal_id)
    protected = tmp_path / "protected"
    protected.write_bytes(b"protected original")
    meta.unlink()
    meta.hardlink_to(protected)

    backup_core.restore_rollback(config, rollback, journal_id=journal_id)

    assert meta.read_bytes() == b"meta before"
    assert protected.read_bytes() == b"protected original"


def test_rollback_of_a_configured_home_needs_nothing_outside_it(tmp_path, monkeypatch) -> None:
    """A configured home need not be the environment's, and recovery must not depend on another directory."""
    from daecore.backup import core as backup_core

    not_a_directory = tmp_path / "not-a-directory"
    not_a_directory.write_bytes(b"")
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "environment-home"))
    monkeypatch.setenv("LOCALAPPDATA", str(not_a_directory))
    monkeypatch.setenv("XDG_STATE_HOME", str(not_a_directory))
    config = _config(tmp_path / "configured")
    home = config.memory_root.parent
    home.mkdir(parents=True)
    meta = home / "meta.enc"
    meta.write_bytes(b"meta before")
    journal_id = "e" * 32
    with backup_core.RESTORE_ROLLBACK_FAMILY.allocate(home, journal_id) as work:
        rollback = work.payload
        backup_core.snapshot_restore_targets(config, rollback, journal_id=journal_id)
        work.retain('resumable', reason='restore recovery is pending', reference=journal_id)
    meta.write_bytes(b"meta after")

    backup_core.restore_rollback(config, rollback, journal_id=journal_id)

    assert meta.read_bytes() == b"meta before"


def test_restore_recovery_adapter_restores_only_its_bound_snapshot(tmp_path) -> None:
    from daecore.backup import core as backup_core
    from daecore.operations.recovery_contracts import OperationRecoveryRequest

    config = _config(tmp_path / "adapter")
    records = config.memory_root.parent / "projects" / "default" / "store.enc"
    records.parent.mkdir(parents=True)
    records.write_text("before\n", encoding="utf-8")
    journal_id = "a" * 32
    with backup_core.RESTORE_ROLLBACK_FAMILY.allocate(config.memory_root.parent, journal_id) as work:
        rollback = work.payload
        backup_core.snapshot_restore_targets(config, rollback, journal_id=journal_id)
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
            backup_core.STORE_RESTORE_RECOVERY_ADAPTER.release_verified_work(
                config.memory_root.parent, SimpleNamespace(operation_journal_id=journal_id),
            )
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

    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority, ErasureTarget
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
    _project_with(monkeypatch, tmp_path)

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
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.security.key_material import derive_project_key

    database = CanonicalDatabase(
        destination_home / "projects" / "default",
        derive_project_key(MASTER_KEY, "default"),
        mode="recovery-ro",
    )
    try:
        assert database.erasure_generation_floor() == 2
    finally:
        database.close()


@pytest.mark.parametrize('ledger_damage', ['missing', 'older'])
def test_empty_restore_preserves_erasure_floor_for_later_restores(
    tmp_path, monkeypatch, ledger_damage,
) -> None:
    from contextlib import closing
    from datetime import UTC, datetime

    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority, ErasureTarget
    from daecore.memory.store import MemoryStore
    from daecore.security.key_material import bootstrap_master, derive_memory_key
    from tests._helpers.erasure import seal_erasure

    home = tmp_path / 'destination'
    master_key = bootstrap_master(home=home).key
    monkeypatch.setattr('tests.backup.checkpoint._restore_fixtures.MASTER_KEY', master_key)
    config = _config(home)
    engine = CanonicalCheckpointEngine(home, master_key)
    empty, historical = tmp_path / 'empty', tmp_path / 'historical'
    engine.create_explicit(empty)
    with _canonical_mutation():
        _seed_project(home, 'erased', 'must stay erased')
        engine.create_explicit(historical)
        record = _read_project(home)[seeded_reference('must stay erased')]
        with ErasureAuthority.open(home, master_key=master_key, create=True):
            pass
        ledger = home / 'erasure.enc'
        older_ledger = ledger.read_bytes()
        with ErasureAuthority.open(home, master_key=master_key) as authority:
            generation = seal_erasure(
                authority, [ErasureTarget(record.id, record.incarnation_id)],
                request_id='fg_' + 'd' * 32, at=datetime(2026, 8, 20, tzinfo=UTC),
            )
        with closing(MemoryStore(config, encryption_key=derive_memory_key(master_key))) as store:
            store.database.commit_erasure(
                {record.id: record.incarnation_id}, erasure_generation=generation,
            )

    _project_with(monkeypatch, tmp_path)
    result = _restore(engine, config, empty)
    assert result.record_count == 0
    assert result.erasure_refused_count == 0
    if ledger_damage == 'missing':
        ledger.unlink()
    else:
        ledger.write_bytes(older_ledger)
    with pytest.raises(CheckpointError, match='erasure authority'):
        _restore(engine, config, historical)
    assert _read_project(home) == {}


def test_restore_uses_incarnation_identity_not_creation_time(
    tmp_path,
    monkeypatch,
) -> None:
    """A matching historical incarnation is refused even with a bad clock."""
    from datetime import UTC, datetime

    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority, ErasureTarget
    from daecore.security.key_material import derive_project_key
    from tests._helpers.erasure import seal_erasure

    home = tmp_path / "destination"
    checkpoint = tmp_path / "checkpoint"
    blank_time = seeded_reference("blank creation time")
    with _canonical_mutation():
        _seed_project(home, "blank", "blank creation time")
        _seed_project(home, "kept", "unmarked stays regardless")
        marked = _read_project(home)[blank_time]
        database = CanonicalDatabase(
            home / "projects" / "default",
            derive_project_key(MASTER_KEY, "default"),
        )
        try:
            conn = database._connection()
            conn.execute(
                "UPDATE records SET created_at = '' WHERE id = ?",
                (blank_time,),
            )
            conn.commit()
        finally:
            database.close()
        engine = CanonicalCheckpointEngine(home, MASTER_KEY)
        engine.create_explicit(checkpoint)
        with ErasureAuthority.open(
            home, master_key=MASTER_KEY, create=True,
        ) as authority:
            seal_erasure(
                authority,
                [ErasureTarget(blank_time, marked.incarnation_id)],
                request_id='fg_' + 'c' * 32,
                at=datetime(2026, 8, 20, tzinfo=UTC),
            )

    _project_with(monkeypatch, tmp_path)
    result = _restore(engine, _config(home), checkpoint)
    assert result.erasure_refused_count == 1
    assert result.record_count == 1
    records = _read_project(home)
    assert blank_time not in records
    assert seeded_reference("unmarked stays regardless") in records


def test_checkpoint_restore_fails_closed_when_the_erasure_ledger_is_unreadable(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.memory.canonical.erasure_ledger import erasure_ledger_path

    destination_home = tmp_path / "destination"
    checkpoint = tmp_path / "checkpoint"
    with _canonical_mutation():
        _seed_project(destination_home, "seed", "restore fail closed")
        _seed_governed_state(destination_home)
        CanonicalCheckpointEngine(
            destination_home, MASTER_KEY,
        ).create_explicit(checkpoint)
    erasure_ledger_path(destination_home).write_bytes(b"not an encrypted ledger")
    _project_with(monkeypatch, tmp_path)

    with pytest.raises(CheckpointError, match="erasure authority"):
        engine = CanonicalCheckpointEngine(destination_home, MASTER_KEY)
        _restore(
            engine, _config(destination_home), checkpoint,
        )

    # Planning refused before mutation, so the predecessor remains coherent.
    records = _read_project(destination_home)
    assert seeded_reference("restore fail closed") in records


@pytest.mark.parametrize('damage', [None, 'schema'])
@pytest.mark.parametrize('ledger_present', [False, True])
def test_restore_refuses_authority_older_than_the_live_store_floor(tmp_path, ledger_present, damage):
    """A store damaged elsewhere still bounds the ledger with the floor it can disclose."""
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.backup.checkpoint.restore import plan_restore
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority
    from daecore.security.key_material import derive_project_key

    home, checkpoint = tmp_path / 'home', tmp_path / 'checkpoint'
    with _canonical_mutation():
        _seed_project(home, 'old', 'historical memory')
        CanonicalCheckpointEngine(home, MASTER_KEY).create_explicit(checkpoint)
        database = CanonicalDatabase(home / 'projects' / 'default', derive_project_key(MASTER_KEY, 'default'))
        try:
            database.commit_erasure({}, erasure_generation=2)
        finally:
            database.close()
        if ledger_present:
            with ErasureAuthority.open(home, master_key=MASTER_KEY, create=True):
                pass
        _damage_live_store(home / 'projects' / 'default' / 'store.enc', damage)
    with pytest.raises(CheckpointError, match='erasure'):
        plan_restore(checkpoint, home=home, master_key=MASTER_KEY)
    if damage is None:
        assert seeded_reference('historical memory') in _read_project(home)


def test_trusted_restore_boundary_clears_a_stale_external_breach(
    tmp_path, monkeypatch,
) -> None:
    from daecore.assurance.integrity.breach import BreachWatcher
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.security.key_material import resolve_master
    from daecore.storage.meta_store import open_meta_store
    from daecore.workspace.project_membership import read_projects
    from daecore.workspace.registry import load_registry

    home = tmp_path / "destination"
    checkpoint = tmp_path / "checkpoint"
    with _canonical_mutation():
        from daecore.assurance.events import AssuranceEventType
        from daecore.assurance.integrity.transparency import (
            derive_signing_seed,
            write_signed_checkpoint,
        )

        master = resolve_master(home=home).key
        store = open_meta_store(home, master)
        ledger = store.assurance_ledger()
        ledger.append(
            AssuranceEventType.DECISION_COMMITTED,
            {"decision_kind": "restore-test", "outcome": "accepted"},
            correlation_id="restore-test",
        )
        write_signed_checkpoint(
            meta_store=store,
            ledger=ledger,
            signing_seed=derive_signing_seed(master),
            checkpoint_id="restore-test",
        )
        store.close()
        engine = CanonicalCheckpointEngine(home, master)
        engine.create_explicit(checkpoint)
    watcher = BreachWatcher(home)
    watcher.record_integrity_failure("assurance_integrity_failed")
    (home / "mcp_events.jsonl").write_text("{not-json", encoding="utf-8")

    _project_with(monkeypatch, tmp_path)
    _restore(engine, _config(home), checkpoint)

    assert watcher.current_state().active is False
    assert read_projects(load_registry(), config=_config(home)).descriptors['ws-restore'].minted_here


def test_rollback_restores_keys_before_it_reads_the_index_snapshot(tmp_path, monkeypatch) -> None:
    """The encrypted index descriptor in a rollback snapshot opens with the keys restored just before it."""
    from daecore.backup import core as backup_core
    from daecore.storage.index import snapshots

    config = _config(tmp_path / "ordered")
    home = config.memory_root.parent
    key = home / ".keystore" / "key"
    key.parent.mkdir(parents=True)
    key.write_bytes(b"key before")
    journal_id = "d" * 32
    with backup_core.RESTORE_ROLLBACK_FAMILY.allocate(home, journal_id) as work:
        rollback = work.payload
        backup_core.snapshot_restore_targets(config, rollback, journal_id=journal_id)
        work.retain('resumable', reason='restore recovery is pending', reference=journal_id)
    key.write_bytes(b"key after")
    seen = []
    monkeypatch.setattr(snapshots, "restore_families", lambda _rows, _directory: seen.append(key.read_bytes()))

    backup_core.restore_rollback(config, rollback, journal_id=journal_id)

    assert seen == [b"key before"]
