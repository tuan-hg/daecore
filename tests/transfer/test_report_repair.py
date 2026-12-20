"""Recover reports without repeating a publication or trusting its plaintext copy."""
import hashlib
import json
from contextlib import closing

import pytest

from daecore.security.key_material import derive_memory_key
from daecore.storage.database import open_encrypted_db
from daecore.testing.crashpoints import CRASH_EXIT_CODE
from daecore.transfer.contracts import canonical_json
from tests.transfer._harness import DESTINATION_USER


@pytest.fixture
def published(homes):
    homes.seed_source(owned=1, imported=False)
    homes.prepare_destination()
    exported, code = homes.export()
    first = homes.import_file(exported.path, code)
    assert first.verified and not homes.pending_imports()
    return exported, code, first.path


def _replace_version(db, identity, version):
    key = 'import_result:' + identity
    raw, = db.execute('SELECT value FROM daecore_meta WHERE key=?', (key,)).fetchone()
    document = json.loads(raw)
    assert type(document['version']) is int and document['version'] == 1
    payload = canonical_json(dict(document, version=version))
    # Keep the checksum valid so only the version check can reject this result.
    proof = hashlib.sha256(payload).hexdigest()
    for name, value in ((key, payload.decode('utf-8')), ('import_proof:' + identity, proof)):
        assert db.execute('UPDATE daecore_meta SET value=? WHERE key=?', (value, name)).rowcount == 1


def _damage_evidence(homes, identity, *, legacy, version):
    path = homes.destination / 'projects' / 'default' / 'store.enc'
    with closing(open_encrypted_db(path, derive_memory_key(homes.destination_master()))) as db:
        if version is None:
            keys = ('import_result:', 'import_proof:') if legacy else ('import_result:',)
            for prefix in keys:
                assert db.execute('DELETE FROM daecore_meta WHERE key=?', (prefix + identity,)).rowcount == 1
        else:
            _replace_version(db, identity, version)
        db.commit()


@pytest.mark.parametrize(('legacy', 'version'), [
    pytest.param(False, None, id='missing-result'),
    pytest.param(True, None, id='legacy'),
    pytest.param(False, 2, id='unknown-version'),
    pytest.param(False, True, id='boolean-version'),
    pytest.param(False, 1.0, id='float-version'),
])
def test_no_deletion_or_verification_without_a_trusted_result(homes, published, legacy, version):
    exported, code, path = published
    _damage_evidence(homes, exported.export_id, legacy=legacy, version=version)
    original = path.read_bytes()
    before = homes.store_sha256(homes.destination)
    result = homes.import_file(exported.path, code, approve=lambda _: pytest.fail('approved twice'),
                               offer_delete=lambda *_: pytest.fail('offered deletion'))
    assert not result.verified and result.application == 'already_applied'
    if legacy:
        assert result.ok and result.report == 'history_unavailable'
        assert 'do not need to import' in result.detail
    else:
        assert not result.ok and result.refusal_code == 'import_proof_invalid'
    assert not result.recovery_command
    assert homes.store_sha256(homes.destination) == before
    assert exported.path.exists() and path.read_bytes() == original


@pytest.mark.parametrize('contents', [None, b'{'])
def test_recover_the_exact_report_after_later_writes(homes, published, contents):
    exported, code, path = published
    original = path.read_bytes()
    if contents is None:
        path.unlink()
    else:
        path.write_bytes(contents)
    later = homes.seed_destination_record('Keep the later local work.')
    before = homes.store_sha256(homes.destination)
    result = homes.import_file(exported.path, code)
    assert result.verified and result.report == 'repaired'
    assert result.counts['records'] == 0
    assert path.read_bytes() == original
    assert homes.store_sha256(homes.destination) == before
    assert later in homes.read_store(homes.destination, DESTINATION_USER)['records']


def test_a_conflicting_export_identity_cannot_be_repaired_over(homes, published):
    exported, code, path = published
    changed = json.dumps({'export_id': '1' * 32}).encode()
    path.write_bytes(changed)
    result = homes.import_file(exported.path, code, offer_delete=lambda *_: pytest.fail('offered deletion'))
    assert not result.ok and result.refusal_code == 'import_binding_invalid'
    assert path.read_bytes() == changed and exported.path.exists()


def test_protected_result_before_the_job_seal_still_rolls_back(homes):
    homes.seed_source(owned=1, imported=False)
    homes.prepare_destination()
    kept = homes.seed_destination_record()
    exported, code = homes.export()
    child = homes.import_child(exported.path, code, crash_at='import-protected-pre-seal')
    assert child.returncode == CRASH_EXIT_CODE, child.stderr
    rejected = homes.import_file(exported.path, code, approve=lambda _: False)
    assert rejected.refusal_code == 'declined', rejected.to_dict()
    assert set(homes.read_store(homes.destination, DESTINATION_USER)['records']) == {kept}
    retry = homes.import_file(exported.path, code)
    assert retry.verified and retry.counts['records'] == 1
