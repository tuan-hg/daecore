"""What a running daemon can read of a pause, whichever release started it."""
from __future__ import annotations

import json

import pytest

from daecore.daemon.maintenance import pause_fields
from daecore.daemon.maintenance.intent import (
    MaintenanceIntent,
    MaintenanceIntentIntegrityError,
    maintenance_intent_path,
)
from daecore.daemon.maintenance.manifest import (
    MaintenanceManifestIntegrityError,
    maintenance_manifest_path,
)
from daecore.daemon.maintenance.records import MaintenanceManifest
from daecore.daemon.maintenance.verification import (
    identity_fields_sha256,
    installation_identity_sha256,
)
from daecore.private_files import control_directory
from tests.architecture._version_contracts import RUNNING_DAEMON_PAUSE_FIELDS
from tests.daemon._recovery_support import installation_identity

_INTENT = {'schema_version': 99, 'operation': 'daecore.internal.runtime.update', 'correlation_id': 'c' * 32,
           'intent_hash': 'a' * 64, 'added_later': {'any': 'shape'}}
_MANIFEST = {
    'schema_version': 99, 'operation_id': 'operation', 'operation_type': 'daecore.internal.runtime.update',
    'manifest_hash': 'm' * 64, 'intent_hash': 'a' * 64, 'intent_correlation_id': 'c' * 32,
    'phase': 'a_phase_added_later', 'recovery_lineage': [], 'original_owner_pid': 7,
    'original_owner_start_identity': 'start', 'frozen_identity': None, 'added_later': 1,
}


@pytest.fixture
def records(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))

    def write(path, record):
        with control_directory(path.parent, create=True, trusted=True):
            path.write_text(json.dumps(record), encoding='utf-8')

    return write


def test_a_newer_schema_with_added_fields_reads(records):
    records(maintenance_intent_path(), _INTENT)
    records(maintenance_manifest_path(), _MANIFEST)
    assert pause_fields.read_intent_fields().correlation_id == 'c' * 32
    manifest = pause_fields.read_manifest_fields()
    assert manifest.phase == 'a_phase_added_later'
    assert manifest.frozen_identity is None


def test_no_pause_reads_as_none(records):
    assert pause_fields.read_intent_fields() is None
    assert pause_fields.read_manifest_fields() is None


@pytest.mark.parametrize('name', ['operation', 'correlation_id', 'intent_hash'])
def test_an_intent_without_a_field_the_daemon_needs_is_refused(records, name):
    records(maintenance_intent_path(), {key: value for key, value in _INTENT.items() if key != name})
    with pytest.raises(MaintenanceIntentIntegrityError, match=name):
        pause_fields.read_intent_fields()


@pytest.mark.parametrize('name', sorted(set(_MANIFEST) - {'schema_version', 'added_later', 'frozen_identity'}))
def test_a_manifest_without_a_field_the_daemon_needs_is_refused(records, name):
    records(maintenance_manifest_path(), {key: value for key, value in _MANIFEST.items() if key != name})
    with pytest.raises(MaintenanceManifestIntegrityError, match=name):
        pause_fields.read_manifest_fields()


def test_a_field_of_the_wrong_type_is_refused(records):
    records(maintenance_manifest_path(), {**_MANIFEST, 'phase': 3})
    with pytest.raises(MaintenanceManifestIntegrityError, match='phase'):
        pause_fields.read_manifest_fields()


def test_a_record_that_is_not_json_is_refused(records):
    path = maintenance_intent_path()
    with control_directory(path.parent, create=True, trusted=True):
        path.write_bytes(b'not json')
    with pytest.raises(MaintenanceIntentIntegrityError, match='not valid JSON'):
        pause_fields.read_intent_fields()


def _fields(record) -> set[str]:
    return set(record.__dataclass_fields__)


def test_the_frozen_list_is_what_the_daemon_reads():
    assert _fields(pause_fields.IntentFields) == set(RUNNING_DAEMON_PAUSE_FIELDS['intent'])
    assert _fields(pause_fields.ManifestFields) == set(RUNNING_DAEMON_PAUSE_FIELDS['manifest'])


def test_this_release_writes_every_field_on_the_frozen_list():
    assert set(RUNNING_DAEMON_PAUSE_FIELDS['intent']) <= _fields(MaintenanceIntent)
    assert set(RUNNING_DAEMON_PAUSE_FIELDS['manifest']) <= _fields(MaintenanceManifest)


def test_an_identity_hashes_the_same_as_a_record_and_as_stored_fields():
    identity = installation_identity()
    assert identity_fields_sha256(identity.as_dict()) == installation_identity_sha256(identity)
    assert identity_fields_sha256({**identity.as_dict(), 'captured_at': 'another time'}) == (
        installation_identity_sha256(identity))
