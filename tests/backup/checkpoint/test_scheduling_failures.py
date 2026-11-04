"""Bad historical copies cannot suppress new verified recovery protection."""
import hashlib
import json
from datetime import UTC, datetime, timedelta

import pytest

from daecore.assurance.events import AssuranceEventType
from daecore.backup.checkpoint import engine as checkpoint_engine
from daecore.backup.checkpoint.contracts import CheckpointError, canonical_json_bytes
from daecore.backup.checkpoint.provider import RecoveryCheckpointProvider
from daecore.storage.database import EncryptedDbUnavailable
from daecore.storage.meta_store import open_meta_store
from tests._helpers.checkpoints import (
    MASTER_KEY,
    seed_governed_state,
    write_empty_managed_checkpoint,
)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture
def history(tmp_path):
    home = tmp_path / 'home'
    seed_governed_state(home)
    clock = [datetime(2026, 1, 1, tzinfo=UTC)]
    engine = checkpoint_engine.CanonicalCheckpointEngine(home, MASTER_KEY, clock=lambda: clock[0])
    return engine, clock


@pytest.mark.parametrize('fault', ['malformed', 'unsupported', 'wrong-authentication', 'unrecorded'])
def test_new_backup_survives_an_unusable_historical_neighbor(history, fault):
    engine, clock = history
    previous = engine.managed_root / 'cp-old'
    write_empty_managed_checkpoint(previous, previous.name, clock[0], 'a' * 64,
                                   master_key=b'x' * 32 if fault == 'wrong-authentication' else MASTER_KEY)
    if fault == 'malformed':
        (previous / 'manifest.json').write_bytes(b'not JSON')
    elif fault == 'unsupported':
        (previous / 'manifest.json').write_bytes(b'{"schema_version":0}')
    before = {path: path.read_bytes() for path in previous.iterdir()}

    created = engine.maybe_create_managed(idle=True)

    assert created is not None and created.meta_included
    assert all(path.read_bytes() == body for path, body in before.items())
    store = open_meta_store(engine.home, MASTER_KEY, read_only=True)
    try:
        result = RecoveryCheckpointProvider(store.assurance_ledger(), engine, clock=lambda: clock[0]).observe(None)
        assert result.verdict.value == 'pass'
        assert result.counts == {'verified_checkpoints': 1, 'failed_attempts': 0}
    finally:
        store.close()
    clock[0] += timedelta(minutes=1)
    assert engine.maybe_create_managed(idle=True) is None
    assert all(path.read_bytes() == body for path, body in before.items())


def test_an_open_breach_takes_no_new_checkpoint(history):
    from daecore.assurance.integrity.breach import BreachWatcher

    engine, clock = history
    clean = engine.maybe_create_managed(idle=True)
    assert clean is not None
    BreachWatcher(engine.home).record_page_integrity_failure('storage_breach_detected')
    clock[0] += timedelta(days=30)

    assert engine.maybe_create_managed(idle=True) is None
    assert [path.name for path in engine.managed_root.iterdir()] == [clean.path.name]


@pytest.mark.parametrize(('field', 'value'), [
    ('trigger', []), ('trigger', {}),
    ('created_at', '0001-01-01T00:00:00+14:00'),
    ('expires_at', '9999-12-31T23:59:59-14:00'),
])
def test_invalid_manifest_fields_are_isolated_before_authentication(history, field, value):
    engine, clock = history
    old = engine.managed_root / 'cp-malformed'
    write_empty_managed_checkpoint(old, old.name, clock[0], 'a' * 64)
    manifest = json.loads((old / 'manifest.json').read_bytes())
    manifest[field] = value
    body = canonical_json_bytes(manifest)
    (old / 'manifest.json').write_bytes(body)
    (old / 'manifest.sha256').write_text(hashlib.sha256(body).hexdigest(), encoding='ascii')

    assert engine.maybe_create_managed(idle=True) is not None
    assert (old / 'manifest.json').read_bytes() == body
    census = engine.artifact_census()
    assert any(item.path == old and item.status == 'failed' for item in census.outcomes)
    assert any(item.path == str(old) and item.cleanup == 'protected' for item in census.artifacts)


def test_known_failed_copy_is_replaced_inside_the_interval_even_when_data_is_unchanged(history):
    engine, clock = history
    first = engine.maybe_create_managed(idle=True)
    before = (first.path / 'manifest.json').read_bytes()
    engine._append_checkpoint_event(AssuranceEventType.CHECKPOINT_FAILED,
                                   checkpoint_id=first.checkpoint_id, state='failed', reason_code='checkpoint_restore_failed')
    clock[0] += timedelta(minutes=1)

    replacement = engine.maybe_create_managed(idle=True)

    assert replacement is not None and replacement.checkpoint_id != first.checkpoint_id
    assert replacement.source_digest == first.source_digest
    assert (first.path / 'manifest.json').read_bytes() == before
    assert engine.maybe_create_managed(idle=True) is None


def test_bounded_inventory_does_not_guess_the_creation_interval(history, monkeypatch):
    engine, clock = history
    first = engine.maybe_create_managed(idle=True)
    before = (first.path / 'manifest.json').read_bytes()
    monkeypatch.setattr(checkpoint_engine, '_MAX_CHECKPOINT_CENSUS', 0)
    clock[0] += timedelta(hours=7)
    with pytest.raises(CheckpointError, match='census budget exhausted'):
        engine.maybe_create_managed(idle=True)
    assert (first.path / 'manifest.json').read_bytes() == before
    assert tuple(engine.managed_root.iterdir()) == (first.path,)


def test_unsafe_managed_root_still_refuses_creation(history):
    engine, _clock = history
    engine.managed_root.parent.mkdir(parents=True)
    engine.managed_root.write_bytes(b'not a managed directory')
    with pytest.raises(CheckpointError, match='boundary is linked or not a directory'):
        engine.maybe_create_managed(idle=True)
    assert engine.managed_root.read_bytes() == b'not a managed directory'


def test_wrong_live_key_cannot_turn_unreadable_history_into_a_new_backup(history):
    engine, clock = history
    first = engine.maybe_create_managed(idle=True)
    before = (first.path / 'manifest.json').read_bytes()
    owner = checkpoint_engine.CanonicalCheckpointEngine(engine.home, b'x' * 32, clock=lambda: clock[0])
    with pytest.raises(EncryptedDbUnavailable):
        owner.maybe_create_managed(idle=True)
    assert tuple(engine.managed_root.iterdir()) == (first.path,)
    assert (first.path / 'manifest.json').read_bytes() == before


@pytest.mark.parametrize(('key', 'error', 'message'), [
    (None, CheckpointError, 'initialized key custody'),
    (b'short', ValueError, 'exactly 32 bytes'),
])
def test_missing_key_custody_is_a_scope_failure(history, key, error, message):
    engine, clock = history
    old = engine.managed_root / 'cp-old'
    write_empty_managed_checkpoint(old, old.name, clock[0], 'a' * 64)
    before = (old / 'manifest.json').read_bytes()
    with pytest.raises(error, match=message):
        owner = checkpoint_engine.CanonicalCheckpointEngine(engine.home, key)
        owner.managed_inventory()
    assert (old / 'manifest.json').read_bytes() == before
