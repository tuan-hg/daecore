"""Terminal import proof, historical results and dependency release."""
import hashlib
import json
import os
from contextlib import closing

import pytest

from daecore.daemon.maintenance.completion import (
    collect_completed_operation_work,
    open_completed_work,
)
from daecore.operations.contract import Initiator
from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from daecore.paths import import_job_directory
from daecore.security.key_material import derive_transfer_key
from daecore.testing.crashpoints import CRASH_EXIT_CODE
from daecore.transfer.completion import result_path
from daecore.transfer.import_job import ImportJob
from tests.transfer._harness import DESTINATION_USER


def _published(homes, crash_at='import-reopened-pre-result', *, recovered=False):
    homes.seed_source()
    homes.prepare_destination()
    previews = []
    exported, code = homes.export(approve=lambda preview: previews.append(preview) or True)
    assert exported.ok
    killed = homes.import_child(exported.path, code, crash_at='transfer-sealed-pre-reopen' if recovered else crash_at)
    assert killed.returncode == CRASH_EXIT_CODE, killed.stderr
    if recovered:
        from tests.transfer.test_populated_recovery import child
        finish = child(homes, exported.path, code, crash=crash_at, mode='recover')
        assert finish.returncode == CRASH_EXIT_CODE, (finish.stderr, finish.stdout)
        assert finish.stderr.count('entered the fresh verifier') == 1
    path = import_job_directory(homes.destination, exported.export_id) / 'state.enc'
    key = derive_transfer_key(homes.destination_master())
    digest = hashlib.sha256(previews[0].manifest.line()).hexdigest()
    binding = dict(export_id=exported.export_id, manifest_digest=digest)
    with homes.as_destination(), ImportJob.open(homes.destination, key, **binding) as job:
        seal = job.verified_publication()
        with open_completed_work(homes.destination, operation_id=seal.operation_id,
                                 journal_id=seal.journal_id) as (group, _):
            proof = group.payload
    return exported, code, key, binding, seal, path, proof


def _collect(homes):
    with homes.as_destination(), operation_scope(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER,
    ):
        return collect_completed_operation_work(homes.destination)


def _population(homes):
    current = homes.read_store(homes.destination, DESTINATION_USER)
    return ({key: value.to_dict() for key, value in current['records'].items()},
            [event.to_dict() for event in current['event_list']])


def test_a_missing_journal_retains_only_its_own_job(homes):
    from dataclasses import replace

    from daecore.transfer.journal import ROLLBACK_FAMILY
    from daecore.transfer.recovery import TRANSFER_PUBLICATION_RECOVERY_ADAPTER

    _, _, _, _, seal, state, proof = _published(homes)
    with homes.as_destination(), operation_scope(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER,
    ):
        assert ROLLBACK_FAMILY.release(homes.destination, seal.journal_id).status == 'removed'
        with open_completed_work(homes.destination, operation_id=seal.operation_id,
                                 journal_id=seal.journal_id) as (_, completion):
            release = TRANSFER_PUBLICATION_RECOVERY_ADAPTER.release_verified_work
            for unrelated in (replace(completion, operation_id='f' * 32),
                              replace(completion, operation_journal_id='e' * 32)):
                result, = release(homes.destination, unrelated)
                assert result.status == 'absent', result
            result, = release(homes.destination, completion)
            assert result.status == 'retained', result
    assert state.exists() and proof.exists()


@pytest.mark.parametrize('crash_at', ['import-reopened-pre-result', 'transfer-reopened-pre-consume'])
def test_background_completion_releases_the_job_after_later_writes(homes, crash_at):
    exported, _, _, _, seal, path, proof = _published(homes, crash_at)
    later = homes.seed_destination_record('Preserve this later write.')
    population = _population(homes)
    exported.path.unlink()
    assert all(item.status in {'absent', 'removed'} for item in _collect(homes))
    assert not path.exists() and not proof.exists()
    assert later in population[0] and population == _population(homes)
    assert json.loads(result_path(homes.destination, exported.export_id).read_bytes()) == seal.result


@pytest.mark.parametrize('damage', ['missing', 'unsupported', 'journal', 'operation'])
def test_missing_or_changed_completion_cannot_release_a_verified_job(homes, damage):
    exported, code, _, _, _, state, proof = _published(homes)
    if damage == 'missing':
        proof.unlink()
    else:
        doc = json.loads(proof.read_bytes())
        if damage == 'unsupported':
            doc['schema_version'] += 1
        else:
            doc['operation_journal_id' if damage == 'journal' else 'operation_id'] = 'e' * 32
        proof.write_text(json.dumps(doc), encoding='utf-8')
    before = state.read_bytes()
    homes.seed_destination_record('This later write cannot repair the damaged proof.')
    population = _population(homes)
    outcome = homes.import_file(exported.path, code)
    assert outcome.refusal_code == 'completion_missing'
    assert state.read_bytes() == before and _population(homes) == population


@pytest.mark.parametrize('damage', ['seal', 'journal'])
@pytest.mark.parametrize('recovered', [False, True])
def test_after_reopen_cleanup_requires_the_original_seal_and_journal(homes, damage, recovered):
    from daecore.storage.database import open_encrypted_db
    from daecore.transfer.journal import ROLLBACK_FAMILY

    exported, _, key, _, seal, state, proof = _published(homes, recovered=recovered)
    if damage == 'journal':
        journal = ROLLBACK_FAMILY.rollback_dir_path(homes.destination, seal.journal_id)
        (journal / 'additional-evidence').write_bytes(b'changed after reopening')
    else:
        with homes.as_destination(), closing(open_encrypted_db(state, key)) as db:
            result = json.loads(db.execute('SELECT result FROM job WHERE id=1').fetchone()[0])
            result['index_chunk_count'] += 1
            db.execute('UPDATE job SET result=? WHERE id=1', (json.dumps(result),))
            db.commit()
    collected = _collect(homes)
    assert not result_path(homes.destination, exported.export_id).exists()
    assert state.exists() and proof.exists()
    assert any(item.status == 'retained' for item in collected)


def test_a_staging_reader_defers_release_after_the_result_is_sealed(homes):
    exported, _, key, binding, seal, path, _ = _published(homes)
    with homes.as_destination(), ImportJob.open(homes.destination, key, **binding) as reader:
        lines = list(reader.member_lines())
        assert lines and any(item.status == 'deferred' for item in _collect(homes))
        assert path.exists() and list(reader.member_lines()) == lines
        assert json.loads(result_path(homes.destination, exported.export_id).read_bytes()) == seal.result
    assert all(item.status in {'removed', 'absent'} for item in _collect(homes))
    assert not path.exists()


def test_an_unwritable_import_record_keeps_the_job_for_retry(homes, monkeypatch):
    exported, code, _, _, _, state, proof = _published(homes)
    from daecore.operation_files import publication

    original = publication.publish_bytes
    def interrupted(area, path, data, **options):
        if path == result_path(homes.destination, exported.export_id):
            raise OSError('simulated unavailable result folder')
        return original(area, path, data, **options)

    with monkeypatch.context() as fault:
        fault.setattr(publication, 'publish_bytes', interrupted)
        assert not homes.import_file(exported.path, code).ok
    assert state.exists() and proof.exists()
    assert homes.import_file(exported.path, code).verified
    assert not state.exists() and not proof.exists()


def test_result_readback_failure_keeps_the_verified_job(homes, monkeypatch):
    from daecore.operation_files import publication

    exported, code, _, _, _, state, proof = _published(homes)
    homes.seed_destination_record('A later save must survive an unreadable result.')
    before, staged = _population(homes), state.read_bytes()
    original = publication.publish_bytes

    def lost_write(area, path, data, **options):
        if path != result_path(homes.destination, exported.export_id):
            return original(area, path, data, **options)

    with monkeypatch.context() as fault:
        fault.setattr(publication, 'publish_bytes', lost_write)
        outcome = homes.import_file(exported.path, code)
    assert outcome.refusal_code == 'result_unsealed'
    assert state.read_bytes() == staged and proof.exists()
    assert _population(homes) == before
    assert all(item.status in {'absent', 'removed'} for item in _collect(homes))
    assert not state.exists() and _population(homes) == before


@pytest.mark.skipif(os.name != 'nt', reason='Windows file deletion sharing')
def test_locked_completion_proof_reports_and_retries_cleanup(homes):
    import win32con
    import win32file

    exported, code, _, _, _, state, proof = _published(homes)
    handle = win32file.CreateFile(str(proof), win32con.GENERIC_READ, win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE,
                                  None, win32con.OPEN_EXISTING, win32con.FILE_ATTRIBUTE_NORMAL, None)
    try:
        outcome = homes.import_file(exported.path, code)
    finally:
        handle.Close()
    assert outcome.ok and outcome.verified
    assert not state.exists() and proof.exists()
    assert str(proof.parent) in outcome.cleanup_incomplete
    assert all(item.status in {'absent', 'removed'} for item in _collect(homes))
    assert not proof.exists()


def test_a_shared_import_record_cannot_release_the_private_job(homes):
    exported, code, _, _, _, state, proof = _published(homes, 'transfer-reopened-pre-consume')
    path = result_path(homes.destination, exported.export_id)
    other = homes.exchange / 'shared.json'
    other.hardlink_to(path)
    before = other.read_bytes()
    assert not homes.import_file(exported.path, code).ok
    assert other.read_bytes() == before and state.exists() and proof.exists()
    other.unlink()
    assert homes.import_file(exported.path, code).verified


def test_the_encrypted_seal_restores_a_changed_import_record(homes):
    exported, code, _, _, seal, state, proof = _published(homes, 'transfer-reopened-pre-consume')
    path = result_path(homes.destination, exported.export_id)
    path.write_bytes(b'incomplete result')
    assert homes.import_file(exported.path, code).verified
    assert json.loads(path.read_bytes()) == seal.result
    assert not state.exists() and not proof.exists()


def test_missing_preimage_preserves_the_exact_terminal_proof(homes):
    from daecore.transfer.journal import ROLLBACK_FAMILY

    exported, code, _, _, seal, state, proof = _published(homes)
    with homes.as_destination(), operation_scope(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER,
    ):
        assert ROLLBACK_FAMILY.release(homes.destination, seal.journal_id).status == 'removed'
    assert any(item.status == 'retained' for item in _collect(homes))
    assert state.exists() and proof.exists()
    assert homes.import_file(exported.path, code).verified
    assert not state.exists() and not proof.exists()


def test_unavailable_master_preserves_retained_job_and_preimage(homes, monkeypatch):
    from daecore.security import key_material

    _, _, _, _, _, state, proof = _published(homes)
    def unavailable(**options):
        raise key_material.KeyMaterialUnavailableError('key unavailable')
    monkeypatch.setattr(key_material, 'resolve_master', unavailable)
    assert any(item.status == 'retained' for item in _collect(homes))
    assert state.exists() and proof.exists()
    assert list((homes.destination / 'work').glob('transfer-rollback-*'))


@pytest.mark.parametrize('surface', ['event', 'served-index'])
def test_historical_completion_does_not_rewrite_later_store_or_index_changes(homes, surface) -> None:
    import json
    from pathlib import Path

    exported, code, _, _, _, _, _ = _published(homes)

    if surface == 'event':
        from daecore.security.key_material import derive_memory_key
        from daecore.storage.database import open_encrypted_db

        with homes.as_destination():
            path = homes.destination / 'projects' / 'default' / 'store.enc'
            with closing(open_encrypted_db(path, derive_memory_key(homes.destination_master()))) as conn:
                row = conn.execute('SELECT rowid, payload FROM events ORDER BY rowid LIMIT 1').fetchone()
                payload = json.loads(row['payload'])
                payload['reason'] = 'changed after publication'
                conn.execute(
                    'UPDATE events SET reason = ?, payload = ? WHERE rowid = ?',
                    (payload['reason'], json.dumps(payload, sort_keys=True), row['rowid']),
                )
                conn.commit()
    else:
        from daecore.config import load_config
        from daecore.security.key_material import derive_index_key, resolve_master
        from daecore.storage.index.connections import open_db
        from daecore.storage.index.pointer import resolve_index_path

        with homes.as_destination():
            config = load_config()
            master = resolve_master(config=config, home=homes.destination)
            conn = open_db(
                resolve_index_path(Path(config.index_path)),
                encryption_key=derive_index_key(bytes(master.key)),
            )
            try:
                conn.execute(
                    'DELETE FROM chunks WHERE rowid = ('
                    'SELECT rowid FROM chunks WHERE memory_id IS NOT NULL LIMIT 1)'
                )
                conn.commit()
            finally:
                conn.close()

    before = {path: path.read_bytes() for pattern in ('projects/**/store.enc', 'index.db.gen-*')
              for path in homes.destination.glob(pattern) if path.is_file()}
    outcome = homes.import_file(exported.path, code)

    assert outcome.ok and outcome.verified, outcome.to_dict()
    assert homes.pending_imports() == []
    assert {path: path.read_bytes() for path in before} == before


def test_a_later_record_hold_does_not_revoke_completed_cleanup(homes):
    exported, code, _, _, _, _, _ = _published(homes, 'transfer-reopened-pre-consume')
    record = next(iter(homes.read_store(homes.destination, DESTINATION_USER)['records']))
    homes.hold_destination_record(record)
    before = homes.store_sha256(homes.destination)
    assert homes.import_file(exported.path, code).verified
    assert not homes.pending_imports()
    assert homes.store_sha256(homes.destination) == before


def test_job_and_import_record_never_retain_export_secrets(homes):
    from daecore.storage.database import open_encrypted_db

    exported, code, key, _, _, state, _ = _published(homes)
    with closing(open_encrypted_db(state, key, mode='recovery-ro')) as db:
        assert [row[1] for row in db.execute('PRAGMA table_info(job)')] == [
            'id', 'manifest', 'digest', 'phase', 'operation_id', 'journal_id', 'identity_sha256', 'result', 'journal_sha256', 'scopes',
        ]
        row = db.execute('SELECT manifest, result, scopes FROM job').fetchone()
        assert json.loads(row[2]) == []
        assert all(code.reveal().encode() not in value for value in row)
    assert code.reveal().encode() not in state.read_bytes()
    assert homes.files_containing(code.reveal().encode(), under=homes.destination) == []
    result = homes.import_file(exported.path, code)
    assert result.verified
    assert code.reveal() not in json.dumps(result.to_dict())
    assert set(json.loads(result.path.read_bytes())) == {
        'export_id', 'manifest_digest', 'verified', 'publication_identity', 'erasure_withheld', 'index_chunk_count',
        'already_here', 'skipped_records', 'removed_links',
    }
