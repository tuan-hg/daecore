"""An authenticated export becomes local work only for its publication lifetime."""
from contextlib import ExitStack, closing

import pytest

from daecore.operation_files.results import WorkError
from daecore.operation_files.work_area import WorkArea
from daecore.paths import import_job_directory
from daecore.storage.database import open_encrypted_db
from daecore.transfer.contracts import TransferRefusal
from daecore.transfer.import_job import ImportJob
from daecore.transfer.receipt import publication_identity_sha256
from tests.transfer._job_inputs import (
    empty_verified_result,
    record_and_event,
    stage_export,
    unlocked_export,
)

KEY = b'k' * 32
EXPORT = 'a' * 32
OPERATION = dict(operation_id='b' * 32, journal_id='c' * 32)


def test_authenticated_lines_have_one_writer_and_are_disposable_until_publication(tmp_path):
    lines = record_and_event()
    reader = unlocked_export(lines, records=1, events=1, preserved_records=1)
    payload = import_job_directory(tmp_path, EXPORT)
    with stage_export(tmp_path, KEY, reader) as job:
        assert job.phase == 'validated'
        assert len(job.validation.incarnations) == len(job.validation.timeline) == 1
        assert job.verified_publication() is None
        assert list(job.member_lines()) == lines
        marker = ('界' * 12).encode()
        assert marker in lines[0]
        for path in (payload / 'state.enc', payload / 'state.enc-wal'):
            if path.exists():
                assert marker not in path.read_bytes()
        with ImportJob.open(tmp_path, KEY, export_id=EXPORT, manifest_digest=job.manifest_digest) as observer:
            assert list(observer.member_lines()) == lines
        with pytest.raises(TransferRefusal, match='another import is active'):
            with stage_export(tmp_path, KEY, unlocked_export(export_id='d' * 32)):
                pytest.fail('concurrent job admitted')
    assert not payload.exists()


def test_failed_job_setup_closes_the_database_before_releasing_work(tmp_path, monkeypatch):
    from daecore.storage import database

    opened = []

    def open_read_only(*args, **kwargs):
        connection = open_encrypted_db(*args, **kwargs)
        opened.append(connection)
        connection.execute('PRAGMA query_only=ON')
        return connection

    monkeypatch.setattr(database, 'open_encrypted_db', open_read_only)
    with pytest.raises(database.DB_OPERATIONAL_ERRORS, match='readonly'), stage_export(tmp_path, KEY, unlocked_export()):
        pytest.fail('job setup succeeded on a read-only connection')

    connection, = opened
    with pytest.raises(database.DB_ERRORS, match='closed'):
        connection.execute('SELECT 1')
    # The allocation lock belongs to the work area and outlives every job.
    assert {entry.name for entry in WorkArea(tmp_path).root.iterdir()} == {'.allocation.lock'}


def test_failed_intake_exposes_no_job_and_the_complete_file_can_retry(tmp_path):
    lines = record_and_event()
    counts = dict(records=1, events=1, preserved_records=1)
    with pytest.raises(TransferRefusal) as refused:
        with stage_export(tmp_path, KEY, unlocked_export(lines, cut=True, **counts)):
            pytest.fail('a partial export was exposed')
    assert refused.value.code == 'export_file_damaged'
    assert not import_job_directory(tmp_path, EXPORT).exists()
    with stage_export(tmp_path, KEY, unlocked_export(lines, **counts)) as job:
        assert list(job.member_lines()) == lines


def test_abandoned_job_restarts_only_from_the_same_manifest(tmp_path):
    import subprocess
    import sys

    child = """
import os, sys
from pathlib import Path
from daecore.transfer.import_job import ImportJob
from tests.transfer._job_inputs import stage_export, unlocked_export
with stage_export(Path(sys.argv[1]), b'k' * 32, unlocked_export()):
    os._exit(75)
"""
    result = subprocess.run([sys.executable, '-c', child, str(tmp_path)], capture_output=True, timeout=60)
    assert result.returncode == 75, result.stderr
    payload = import_job_directory(tmp_path, EXPORT)
    before = (payload / 'state.enc').read_bytes()
    with pytest.raises(TransferRefusal):
        with stage_export(tmp_path, KEY, unlocked_export(label='different')):
            pytest.fail('a different manifest replaced existing staging')
    assert (payload / 'state.enc').read_bytes() == before
    with stage_export(tmp_path, KEY, unlocked_export()) as job:
        assert job.phase == 'validated'
        assert job.manifest.device_label == 'home'
    assert not payload.exists()


def test_a_job_folder_without_a_record_is_no_earlier_import(tmp_path):
    """A process can die before it wrote the record or after it removed it, and then the same file was refused."""
    with stage_export(tmp_path, KEY, unlocked_export()):
        folder = import_job_directory(tmp_path, EXPORT).parent
    folder.mkdir(mode=0o700)
    (folder / '.lease.lock').touch()
    with stage_export(tmp_path, KEY, unlocked_export()) as job:
        assert job.phase == 'validated'
    assert not folder.exists()


def test_verified_result_requires_its_original_manifest_operation_and_journal(tmp_path):
    with stage_export(tmp_path, KEY, unlocked_export()) as job:
        binding = dict(export_id=EXPORT, manifest_digest=job.manifest_digest)
        result = empty_verified_result(job)
        job.bind_publication(**OPERATION)
        for changed in ({'verified': False}, {'export_id': 'd' * 32}, {'manifest_digest': 'f' * 64}):
            with pytest.raises(TransferRefusal):
                job.record_verified(**OPERATION, journal_sha256="d" * 64, result=result | changed)
            assert job.verified_publication() is None
        job.record_verified(**OPERATION, journal_sha256="d" * 64, result=result)
        with pytest.raises(TransferRefusal):
            job.record_verified(**OPERATION, journal_sha256="d" * 64, result=result)

    with pytest.raises(TransferRefusal):
        with stage_export(tmp_path, KEY, unlocked_export(label='different')):
            pytest.fail('a retained job was replaced')
    with pytest.raises(TransferRefusal):
        with ImportJob.open(tmp_path, KEY, **(binding | {'manifest_digest': 'f' * 64}), read_only=False):
            pytest.fail('a foreign manifest obtained the owner')

    payload = import_job_directory(tmp_path, EXPORT)
    with ExitStack() as readers:
        observer = readers.enter_context(ImportJob.open(tmp_path, KEY, **binding))
        with ImportJob.open(tmp_path, KEY, **binding, read_only=False) as owner:
            sealed = owner.verified_publication()
            assert (sealed.operation_id, sealed.journal_id) == tuple(OPERATION.values())
            assert sealed.journal_sha256 == "d" * 64
            assert sealed.result == result
            assert sealed.identity_sha256 == publication_identity_sha256(result['publication_identity'])
            for wrong in ({'journal_id': 'f' * 32}, {'operation_id': 'f' * 32}):
                with pytest.raises(TransferRefusal):
                    owner.release(**(OPERATION | wrong))
            with pytest.raises(TransferRefusal):
                observer.release(**OPERATION)
            owner.release(**OPERATION)
        assert observer.phase == 'verified'
        assert (payload / 'state.enc').exists()
    assert not payload.exists()


@pytest.mark.parametrize('version', [0, 1, 2, 4])
def test_unknown_job_version_is_preserved_by_readers_and_owners(tmp_path, version):
    with stage_export(tmp_path, KEY, unlocked_export()) as job:
        binding = dict(export_id=EXPORT, manifest_digest=job.manifest_digest)
        job.bind_publication(**OPERATION)
        job.record_verified(**OPERATION, journal_sha256="d" * 64, result=empty_verified_result(job))
    payload = import_job_directory(tmp_path, EXPORT)
    with WorkArea(tmp_path).open(payload.parent), closing(open_encrypted_db(payload / 'state.enc', KEY)) as db:
        db.execute(f'PRAGMA user_version={version}')
    before = (payload / 'state.enc').read_bytes()
    for read_only in (False, True):
        with pytest.raises(TransferRefusal) as refused:
            with ImportJob.open(tmp_path, KEY, **binding, read_only=read_only):
                pytest.fail('unknown job version opened')
        assert refused.value.code == 'import_job_version_unsupported'
    assert (payload / 'state.enc').read_bytes() == before


def test_interrupted_seal_retains_only_the_exact_rollback_dependency(tmp_path):
    from daecore.storage.database import DB_DATABASE_ERRORS

    payload = import_job_directory(tmp_path, EXPORT)
    with stage_export(tmp_path, KEY, unlocked_export()) as job:
        binding = dict(export_id=EXPORT, manifest_digest=job.manifest_digest)
        with closing(open_encrypted_db(payload / 'state.enc', KEY)) as fault:
            fault.execute("CREATE TRIGGER interrupt BEFORE UPDATE ON job BEGIN SELECT RAISE(ABORT, 'seal failed'); END")
            fault.commit()
        job.bind_publication(**OPERATION)
        with pytest.raises(DB_DATABASE_ERRORS, match='seal failed'):
            job.record_verified(**OPERATION, journal_sha256="d" * 64, result=empty_verified_result(job))
    assert WorkArea(tmp_path).retention(payload.parent) == 'retained'
    with pytest.raises(WorkError, match='another operation'), ImportJob.open(
        tmp_path, KEY, **binding, publication=(OPERATION['operation_id'], 'e' * 32),
    ):
        pytest.fail('another operation could use this unsealed job to authorize rollback')
    with ImportJob.open(tmp_path, KEY, **binding, read_only=False) as owner:
        assert owner.phase == 'validated'
        assert owner.verified_publication() is None
        with pytest.raises(TransferRefusal):
            owner.release(**(OPERATION | {'journal_id': 'e' * 32}))
        owner.release(**OPERATION)
    assert not payload.exists()


def test_a_different_manifest_cannot_replace_a_completed_export(homes):
    import hashlib

    from daecore.paths import import_job_directory
    from daecore.security.key_material import derive_transfer_key
    from daecore.transfer.completion import result_path

    homes.seed_source()
    homes.prepare_destination()
    exported, code = homes.export()
    assert homes.import_file(exported.path, code).verified
    path = result_path(homes.destination, exported.export_id)
    original = hashlib.sha256(path.read_bytes()).digest()
    with homes.as_destination(), pytest.raises(TransferRefusal) as refused:
        reader = unlocked_export(export_id=exported.export_id, label='Another device')
        with stage_export(homes.destination, derive_transfer_key(homes.destination_master()), reader):
            pytest.fail('a conflicting manifest acquired the completed identity')
    assert refused.value.code == 'import_binding_invalid'
    assert hashlib.sha256(path.read_bytes()).digest() == original
    assert not import_job_directory(homes.destination, exported.export_id).exists()


def test_a_database_close_failure_releases_the_import_lock(tmp_path, monkeypatch):
    from daecore.storage import database

    original = database.open_encrypted_db

    class InterruptedClose:
        def __init__(self, connection):
            self.connection = connection

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def __enter__(self):
            return self.connection.__enter__()

        def __exit__(self, *args):
            return self.connection.__exit__(*args)

        def close(self):
            self.connection.close()
            raise OSError('staging close failed')

    with monkeypatch.context() as fault:
        fault.setattr(database, 'open_encrypted_db', lambda *args, **kwargs: InterruptedClose(original(*args, **kwargs)))
        with pytest.raises(OSError, match='staging close failed'), stage_export(tmp_path, KEY, unlocked_export()) as job:
            assert job.phase == 'validated'
    with stage_export(tmp_path, KEY, unlocked_export()) as job:
        assert job.phase == 'validated'
