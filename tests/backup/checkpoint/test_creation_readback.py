"""Creation verifies its owned destination once, before checkpoint publication."""
from pathlib import Path

import pytest

from daecore.backup.checkpoint import engine, inspection, verify
from daecore.backup.checkpoint.contracts import CheckpointError
from daecore.file_replace import LONG_WAIT_S
from daecore.storage import database
from tests._helpers.checkpoints import MASTER_KEY, seed_governed_state
from tests._helpers.scanner import only_windows_refuses
from tests.backup.checkpoint.test_engine import _seed_project

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _prepared(home):
    seed_governed_state(home)
    _seed_project(home).close()
    owner = engine.CanonicalCheckpointEngine(home, MASTER_KEY)
    assert owner.refresh_applicability()
    return owner


def test_creation_reuses_source_metadata_and_reads_the_destination_once(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    owner = _prepared(home)
    inspected, opened, hashed = [], [], []
    inspect = inspection.inspect_project
    db_open = database.open_encrypted_db
    sha256_file = verify.sha256_file

    def inspect_once(path, *args, **kwargs):
        inspected.append(Path(path))
        return inspect(path, *args, **kwargs)

    def observe_open(path, *args, **kwargs):
        if kwargs.get('mode') == 'snapshot-ro':
            opened.append(Path(path))
        return db_open(path, *args, **kwargs)

    def observe_hash(path):
        hashed.append(Path(path))
        return sha256_file(path)

    copy = verify.shutil.copy2
    def no_database_copy(source, *args, **kwargs):
        if Path(source).name in {'store.enc', 'meta.enc'}:
            pytest.fail('creation verification copied an already owned database')
        return copy(source, *args, **kwargs)

    monkeypatch.setattr(inspection, 'inspect_project', inspect_once)
    monkeypatch.setattr(database, 'open_encrypted_db', observe_open)
    monkeypatch.setattr(verify, 'open_encrypted_db', observe_open)
    monkeypatch.setattr(verify, 'sha256_file', observe_hash)
    monkeypatch.setattr(verify.shutil, 'copy2', no_database_copy)
    result = owner.ensure_pre_mutation()
    assert result.record_count == 1
    assert inspected == [home / 'projects' / 'ws-checkpoint' / 'store.enc']
    assert sorted(path.name for path in opened) == ['meta.enc', 'store.enc']
    assert sorted(path.name for path in hashed if path.suffix == '.enc') == ['meta.enc', 'store.enc']
    assert all('canonical' in path.parts for path in opened)
    assert not list(result.path.rglob('*-wal')) and not list(result.path.rglob('*-shm'))


def test_update_checkpoint_accounts_for_each_part_of_a_real_copy(tmp_path, monkeypatch):
    from itertools import count
    from types import SimpleNamespace

    from daecore import stage_timings
    from daecore.daemon.maintenance import events

    owner = _prepared(tmp_path / 'home')
    observed = {}

    def collect(kind, *, step, duration_ms, update_id):
        assert kind == 'update.step_duration' and update_id == 'trial'
        assert step not in observed
        observed[step] = duration_ms

    monkeypatch.setattr(events, 'emit_maintenance_event', collect)
    # Count timing boundaries deterministically without depending on machine speed.
    ticks = count()
    timer = SimpleNamespace(perf_counter=lambda: next(ticks))
    monkeypatch.setattr(events, 'time', timer)
    monkeypatch.setattr(stage_timings, 'time', timer)
    with events.measure_update_step('checkpoint', update_id='trial'):
        result = owner.ensure_pre_mutation()
    assert result.record_count == 1
    total = observed.pop('checkpoint')
    assert set(observed) == {'checkpoint_copy', 'checkpoint_database', 'checkpoint_pages',
                             'checkpoint_digests', 'checkpoint_ledger', 'checkpoint_other'}
    assert all(duration > 0 for duration in observed.values())
    assert sum(observed.values()) == total
    assert stage_timings.current_timings() is None


def _count_ledger_proofs(monkeypatch) -> list[str]:
    from daecore.assurance.ledger import AssuranceLedger

    proofs: list[str] = []

    def counting(name):
        method = getattr(AssuranceLedger, name)

        def counted(self, *args, **kwargs):
            proofs.append(name)
            return method(self, *args, **kwargs)

        return counted

    for name in ('verify_integrity', 'verify_projection_consistency_boundary'):
        monkeypatch.setattr(AssuranceLedger, name, counting(name))
    return proofs


def _main_file(conn) -> str:
    return Path(next(row[2] for row in conn.execute('PRAGMA database_list') if row[1] == 'main')).name


def _count_row_reads(monkeypatch) -> list[str]:
    """Which database each pass over a database's rows reads."""
    from daecore import sqlite_identity

    reads: list[str] = []
    digests = sqlite_identity.semantic_database_digests

    def count(conn, views):
        reads.append(_main_file(conn))
        return digests(conn, views)

    monkeypatch.setattr(sqlite_identity, 'semantic_database_digests', count)
    return reads


def test_update_checkpoint_proves_the_ledger_once_and_reads_each_store_and_copy_once(
    tmp_path, monkeypatch,
):
    home = tmp_path / 'home'
    owner = _prepared(home)
    proofs = _count_ledger_proofs(monkeypatch)
    reads = _count_row_reads(monkeypatch)
    owner.ensure_pre_mutation()
    # The live meta store's inspection proves the ledger chain together with
    # the projection replay. The copy must match that state's semantic digest,
    # so its verification does not replay the same history again.
    assert proofs == ['verify_projection_consistency_boundary']
    # Each source is read while it is inspected, and each copy while it is verified.
    assert sorted(reads) == ['meta.enc', 'meta.enc', 'store.enc', 'store.enc']


def test_a_held_store_leaves_only_its_copy_to_read(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    owner = _prepared(home)
    held = _held_read(home)
    reads = _count_row_reads(monkeypatch)
    owner.ensure_pre_mutation(held_store=held)
    assert sorted(reads) == ['meta.enc', 'meta.enc', 'store.enc']


def test_a_copy_differing_only_in_derived_tables_refuses_the_checkpoint(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    owner = _prepared(home)
    backup = engine.backup_encrypted_store
    changed = []

    def change_derived_rows(source, destination, key, **kwargs):
        copied = backup(source, destination, key, **kwargs)
        if Path(source).name == 'store.enc':
            conn = database.open_encrypted_db(copied, key)
            changed.append(conn.execute('DELETE FROM record_queries').rowcount)
            conn.commit()
            conn.close()
        return copied

    monkeypatch.setattr(engine, 'backup_encrypted_store', change_derived_rows)
    with pytest.raises(CheckpointError, match='project ws-checkpoint semantic identity differs'):
        owner.ensure_pre_mutation()
    assert changed and changed[0] > 0, 'the fixture must hold a derived row to change'
    assert not list(owner.managed_root.glob('cp-*'))


def test_a_project_copy_failing_its_page_check_refuses_the_checkpoint(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    owner = _prepared(home)
    check = verify.verify_page_integrity
    monkeypatch.setattr(verify, 'verify_page_integrity',
                        lambda conn: _main_file(conn) != 'store.enc' and check(conn))
    with pytest.raises(CheckpointError, match='project ws-checkpoint cipher integrity failed'):
        owner.ensure_pre_mutation()
    assert not list(owner.managed_root.glob('cp-*'))


@pytest.mark.parametrize('trigger', ['explicit', 'managed'])
def test_explicit_and_managed_checkpoints_prove_their_copy_independently(
    tmp_path, monkeypatch, trigger,
):
    home = tmp_path / 'home'
    owner = _prepared(home)
    proofs = _count_ledger_proofs(monkeypatch)
    if trigger == 'explicit':
        result = owner.create_explicit(tmp_path / 'explicit-checkpoint')
    else:
        result = owner.maybe_create_managed(idle=True)
    assert result is not None
    # The private source snapshot's inspection and the copy's verification
    # each prove the ledger chain with its projection replay.
    assert proofs == ['verify_projection_consistency_boundary'] * 2


def test_meta_changed_after_inspection_refuses_the_checkpoint(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    owner = _prepared(home)
    backup = engine.backup_encrypted_store
    changed = []

    def change_after_inspection(source, *args, **kwargs):
        if Path(source).name == 'meta.enc':
            seed_governed_state(home)
            changed.append(True)
        return backup(source, *args, **kwargs)

    monkeypatch.setattr(engine, 'backup_encrypted_store', change_after_inspection)
    with pytest.raises(CheckpointError, match='differs'):
        owner.ensure_pre_mutation()
    assert changed == [True]
    assert not list(owner.managed_root.glob('cp-*'))


def test_changed_source_cannot_be_certified_by_an_old_inspection(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    owner = _prepared(home)
    backup = engine.backup_encrypted_store
    changed = []

    def change_after_inspection(source, *args, **kwargs):
        if Path(source).name == 'store.enc':
            _seed_project(home, 'arrived-after-inspection').close()
            changed.append(True)
        return backup(source, *args, **kwargs)

    monkeypatch.setattr(engine, 'backup_encrypted_store', change_after_inspection)
    with pytest.raises(CheckpointError, match='changed|differs'):
        owner.ensure_pre_mutation()
    assert changed == [True]
    assert not list(owner.managed_root.glob('cp-*'))


def _held_read(home):
    from daecore.memory.canonical.store_schema import (
        StoreRead,
        open_store_snapshot,
        read_encrypted_store_identity,
    )
    from daecore.security.key_material import derive_project_key

    path = home / 'projects' / 'ws-checkpoint' / 'store.enc'
    with open_store_snapshot(path, derive_project_key(MASTER_KEY, 'ws-checkpoint')) as conn:
        return StoreRead(path, read_encrypted_store_identity(conn))


def test_a_held_store_is_not_read_again_and_seals_what_a_fresh_read_would(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    owner = _prepared(home)
    fresh = inspection.inspect_source(home, MASTER_KEY)
    held = _held_read(home)
    monkeypatch.setattr(inspection, 'inspect_project', lambda *_a: pytest.fail('the held store was read again'))

    result = owner.ensure_pre_mutation(held_store=held)

    manifest, _digest = verify.load_manifest(result.path)
    [project] = manifest['canonical']['projects']
    assert result.source_digest == fresh.source_digest
    assert project['semantic_sha256'] == fresh.projects[0].semantic_sha256
    assert project['canonical_row_count'] == fresh.projects[0].canonical_row_count
    assert project['record_count'] == fresh.projects[0].record_count == result.record_count


def test_a_store_changed_since_the_held_read_refuses_the_checkpoint(tmp_path):
    home = tmp_path / 'home'
    owner = _prepared(home)
    held = _held_read(home)
    _seed_project(home, 'arrived-after-the-read').close()

    with pytest.raises(CheckpointError, match='differs'):
        owner.ensure_pre_mutation(held_store=held)
    assert not list(owner.managed_root.glob('cp-*'))


def test_a_read_of_another_store_is_never_reused(tmp_path):
    from daecore.memory.canonical.store_schema import StoreRead

    home = tmp_path / 'home'
    owner = _prepared(home)
    elsewhere = StoreRead(home / 'projects' / 'elsewhere' / 'store.enc', {'semantic_sha256': 'f' * 64})

    assert owner.ensure_pre_mutation(held_store=elsewhere).record_count == 1


def test_ciphertext_tampered_after_manifest_sealing_refuses_publication(tmp_path):
    home = tmp_path / 'home'
    _prepared(home)
    changed = []

    def tamper():
        [path] = home.glob('work/checkpoint-*/payload/canonical/projects/*/store.enc')
        with path.open('r+b') as stream:
            stream.seek(5000)
            byte = stream.read(1)
            stream.seek(5000)
            stream.write(bytes([byte[0] ^ 1]))
        changed.append(True)

    owner = engine.CanonicalCheckpointEngine(home, MASTER_KEY, on_manifest_sealed=tamper)
    with pytest.raises(CheckpointError, match='file identity differs'):
        owner.ensure_pre_mutation()
    assert changed == [True]
    assert not list(owner.managed_root.glob('cp-*'))


def _scanned(home, scanner):
    """An engine whose finished checkpoint another program reads before it gets its place."""
    _prepared(home)

    def scan():
        [manifest] = home.glob('work/checkpoint-*/payload/manifest.json')
        scanner.open(manifest)

    return engine.CanonicalCheckpointEngine(home, MASTER_KEY, on_manifest_sealed=scan)


@only_windows_refuses
def test_a_program_that_reads_the_new_checkpoint_only_delays_it(tmp_path, scanner):
    owner = _scanned(tmp_path / 'home', scanner)
    assert owner.ensure_pre_mutation().record_count == 1
    assert scanner.waited > 0


@only_windows_refuses
def test_a_checkpoint_that_another_program_keeps_open_fails_with_that_reason(tmp_path, scanner):
    scanner.stuck = True
    owner = _scanned(tmp_path / 'home', scanner)
    with pytest.raises(CheckpointError, match='could not be published.*Another program, such as a virus scanner'):
        owner.ensure_pre_mutation()
    assert scanner.waited == pytest.approx(LONG_WAIT_S)
    assert not list(owner.managed_root.glob('cp-*'))
    assert not list((tmp_path / 'home' / 'work').glob('checkpoint-*'))


def test_destination_changed_after_its_readback_is_not_published(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    owner = _prepared(home)
    db_open = verify.open_encrypted_db
    changed = []

    class ChangingReader:
        def __init__(self, conn, path):
            self.conn, self.path = conn, path
        def __getattr__(self, name):
            return getattr(self.conn, name)
        def close(self):
            self.conn.close()
            with self.path.open('r+b') as stream:
                stream.seek(5000)
                byte = stream.read(1)
                stream.seek(5000)
                stream.write(bytes([byte[0] ^ 1]))
            changed.append(True)

    def change_after_read(path, *args, **kwargs):
        conn = db_open(path, *args, **kwargs)
        if kwargs.get('mode') == 'snapshot-ro':
            return ChangingReader(conn, Path(path))
        return conn

    monkeypatch.setattr(verify, 'open_encrypted_db', change_after_read)
    with pytest.raises(CheckpointError, match='files changed during verification'):
        owner.ensure_pre_mutation()
    assert changed == [True]
    assert not list(owner.managed_root.glob('cp-*'))


def test_a_manifest_observer_failure_cannot_refuse_the_checkpoint(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    _prepared(home)
    seen = []

    def unavailable():
        seen.append(True)
        raise OSError('telemetry unavailable')

    owner = engine.CanonicalCheckpointEngine(home, MASTER_KEY, on_manifest_sealed=unavailable)
    result = owner.ensure_pre_mutation()
    assert seen == [True] and result.record_count == 1
    # The public, untrusted-artifact route retains independent scratch
    # restoration and its cleanup proof; only the held creator avoids it.
    copied = []
    copy = verify.shutil.copy2

    def observe_copy(source, destination, *args, **kwargs):
        copied.append((Path(source), Path(destination)))
        return copy(source, destination, *args, **kwargs)

    monkeypatch.setattr(verify.shutil, 'copy2', observe_copy)
    assert verify.verify_checkpoint(result.path, master_key=MASTER_KEY).scratch_removed
    assert sorted(source.name for source, _ in copied) == ['meta.enc', 'store.enc']
    assert all(source.is_relative_to(result.path) and not destination.exists()
               for source, destination in copied)


def test_public_verification_rechecks_home_identity_after_copying(tmp_path, monkeypatch):
    import json

    home = tmp_path / 'home'
    owner = _prepared(home)
    result = owner.ensure_pre_mutation()
    identity = result.path / 'identity' / 'home-id.json'
    assert identity.is_file()
    copy = verify.shutil.copy2
    changed = []

    def change_identity(source, destination, *args, **kwargs):
        value = copy(source, destination, *args, **kwargs)
        if not changed:
            payload = json.loads(identity.read_bytes())
            payload['home_id'] = 'f' * 32 if payload['home_id'] != 'f' * 32 else 'e' * 32
            identity.write_text(json.dumps(payload), encoding='utf-8')
            changed.append(True)
        return value

    monkeypatch.setattr(verify.shutil, 'copy2', change_identity)
    with pytest.raises(CheckpointError, match='home identity payload differs'):
        verify.verify_checkpoint(result.path, master_key=MASTER_KEY)
    assert changed == [True]
