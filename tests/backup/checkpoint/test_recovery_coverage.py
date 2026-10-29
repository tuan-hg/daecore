"""Recovery coverage is current retained evidence, not lifetime success counts."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.assurance.events import AssuranceEventType as Event
from daecore.assurance.ledger import LedgerIntegrityError
from daecore.backup.checkpoint.contracts import CheckpointInventoryEntry
from daecore.backup.checkpoint.provider import RecoveryCheckpointProvider
from daecore.security.key_material import derive_meta_key
from daecore.storage.database import open_encrypted_db
from daecore.storage.meta_store import open_meta_store

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 10, 24, tzinfo=UTC)
KEY = b'p' * 32
DIGEST = 'a' * 64


def _append(ledger, kind, checkpoint_id, **changes):
    payload = {'checkpoint_id': checkpoint_id, 'state': kind.value.split('.')[-1], 'manifest_digest': DIGEST}
    payload.update(changes)
    return ledger.append(kind, payload, correlation_id='coverage', timestamp=NOW.isoformat())


@pytest.fixture
def ledger(tmp_path):
    store = open_meta_store(tmp_path, KEY)
    value = store.assurance_ledger()
    value.append(Event.RECOVERY_APPLICABILITY_LATCHED, {'state': 'applicable', 'evidence_digest': DIGEST},
                 correlation_id='coverage', timestamp=NOW.isoformat())
    try:
        yield value
    finally:
        store.close()


def test_coverage_counts_each_current_verified_manifest_once(ledger):
    for checkpoint_id in ('cp-kept', 'cp-kept', 'cp-removed', 'cp-changed', 'cp-failed'):
        _append(ledger, Event.CHECKPOINT_VERIFIED, checkpoint_id)
    _append(ledger, Event.CHECKPOINT_FAILED, 'cp-failed')

    proof = ledger.checkpoint_status({'cp-kept': DIGEST, 'cp-changed': 'b' * 64, 'cp-failed': DIGEST})

    assert proof.verified_count == 1
    assert [event.payload['checkpoint_id'] for event in proof.verified] == ['cp-kept']
    assert proof.failed_count == 1 and proof.latest_failed.payload['checkpoint_id'] == 'cp-failed'


def test_a_success_event_with_a_failed_state_is_not_usable_proof(ledger):
    _append(ledger, Event.CHECKPOINT_VERIFIED, 'cp-bad-state', state='failed')
    assert ledger.checkpoint_status({'cp-bad-state': DIGEST}).verified_count == 0


@pytest.mark.parametrize(('column', 'value'), [
    ('state', 'failed'), ('manifest_digest', 'b' * 64),
    ('verified_at', '2026-10-23T00:00:00Z'), ('last_event_sequence', 999999),
])
def test_a_projection_cannot_forge_or_detach_its_verification(ledger, tmp_path, column, value):
    _append(ledger, Event.CHECKPOINT_VERIFIED, 'cp-kept')
    conn = open_encrypted_db(tmp_path / 'meta.enc', derive_meta_key(KEY))
    try:
        conn.execute(f'UPDATE assurance_recovery_state SET {column}=?', (value,))
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(LedgerIntegrityError):
        ledger.checkpoint_status({'cp-kept': DIGEST})


def test_an_authentic_old_projection_cannot_hide_a_later_failure(ledger, tmp_path):
    _append(ledger, Event.CHECKPOINT_VERIFIED, 'cp-failed')
    previous, = ledger.recovery_states()
    _append(ledger, Event.CHECKPOINT_FAILED, 'cp-failed')
    _append(ledger, Event.CHECKPOINT_VERIFIED, 'cp-good')
    conn = open_encrypted_db(tmp_path / 'meta.enc', derive_meta_key(KEY))
    try:
        columns = ('state', 'verified_at', 'manifest_digest', 'last_event_sequence', 'payload')
        conn.execute('UPDATE assurance_recovery_state SET ' + ','.join(f'{column}=?' for column in columns)
                     + ' WHERE checkpoint_id=?', (*[previous[column] for column in columns], 'cp-failed'))
        conn.commit()
    finally:
        conn.close()
    entries = tuple(CheckpointInventoryEntry(name, None, NOW, DIGEST, 'c' * 64, None, True)
                    for name in ('cp-failed', 'cp-good'))
    provider = RecoveryCheckpointProvider(ledger, SimpleNamespace(managed_inventory=lambda: entries), clock=lambda: NOW)
    with pytest.raises(LedgerIntegrityError, match='projection differs'):
        provider.observe(None)


@pytest.mark.parametrize('unusable', ['absent', 'mismatched', 'incompatible', 'expired', 'unverified', 'failed'])
def test_routine_health_cannot_pass_on_unusable_or_unproved_history(ledger, unusable):
    _append(ledger, Event.CHECKPOINT_CREATED if unusable == 'unverified' else Event.CHECKPOINT_VERIFIED, 'cp-kept')
    if unusable == 'failed':
        _append(ledger, Event.CHECKPOINT_FAILED, 'cp-kept')
    entry = CheckpointInventoryEntry('cp-kept', None, NOW, DIGEST, 'c' * 64, None, True)
    if unusable == 'mismatched':
        entry = replace(entry, manifest_digest='b' * 64)
    elif unusable == 'incompatible':
        entry = replace(entry, declared_compatible=False)
    elif unusable == 'expired':
        entry = replace(entry, expires_at=NOW)
    engine = SimpleNamespace(managed_inventory=lambda: () if unusable == 'absent' else (entry,))

    result = RecoveryCheckpointProvider(ledger, engine, clock=lambda: NOW).observe(None)

    assert result.verdict.value == 'fail'
    assert result.counts['verified_checkpoints'] == 0


def test_recent_reverification_does_not_make_an_old_capture_fresh(ledger):
    _append(ledger, Event.CHECKPOINT_VERIFIED, 'cp-old')
    entry = CheckpointInventoryEntry('cp-old', None, NOW - timedelta(days=38), DIGEST, 'c' * 64, None, True)
    engine = SimpleNamespace(managed_inventory=lambda: (entry,))
    result = RecoveryCheckpointProvider(ledger, engine, clock=lambda: NOW).observe(None)
    assert result.verdict.value == 'fail' and result.reason_code == 'recovery_checkpoint_stale'
    assert result.counts['verified_checkpoints'] == 1


def test_routine_evidence_binds_the_retained_copy_even_when_counts_match(ledger):
    first = CheckpointInventoryEntry('cp-first', None, NOW, DIGEST, 'c' * 64, None, True)
    second = replace(first, checkpoint_id='cp-second', manifest_digest='b' * 64)
    _append(ledger, Event.CHECKPOINT_VERIFIED, first.checkpoint_id)
    _append(ledger, Event.CHECKPOINT_VERIFIED, second.checkpoint_id, manifest_digest=second.manifest_digest)
    results = [RecoveryCheckpointProvider(ledger, SimpleNamespace(managed_inventory=lambda entry=entry: (entry,)),
                                          clock=lambda: NOW).observe(None) for entry in (first, second)]
    assert results[0].counts == results[1].counts == {'verified_checkpoints': 1, 'failed_attempts': 0}
    assert results[0].evidence_digest != results[1].evidence_digest


def test_verification_lookup_batches_a_pin_expanded_inventory(ledger):
    candidates = {f'cp-{index}': DIGEST for index in range(251)}
    for checkpoint_id in candidates:
        _append(ledger, Event.CHECKPOINT_VERIFIED, checkpoint_id)
    proof = ledger.checkpoint_status(candidates)
    assert proof.verified_count == 251
    assert {event.payload['checkpoint_id'] for event in proof.verified} == set(candidates)


def test_current_proof_lookup_does_not_rescan_retired_checkpoint_history(ledger):
    import daecore.assurance.ledger._chain as event_chain

    conn = ledger._connection()
    previous = 0
    steps = []
    for total in (100, 10000):
        # Build a large valid history in batches through the real append/hash/
        # projection owner; only fixture transaction overhead is reduced.
        conn.execute('BEGIN IMMEDIATE')
        try:
            for index in range(previous, total):
                event_chain.append_event(
                    conn, event_chain.EventDraft(
                        kind=Event.CHECKPOINT_VERIFIED,
                        clean_payload={'checkpoint_id': f'cp-retired-{index}', 'state': 'verified', 'manifest_digest': DIGEST},
                        scope='global',
                        correlation='coverage',
                        identity=f'retired-{index}',
                        event_time=NOW.isoformat().replace('+00:00', 'Z'),
                        timestamp_was_supplied=True,
                    ),
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        _append(ledger, Event.CHECKPOINT_VERIFIED, 'cp-current')
        previous = total
        count = [0]

        def progress(counter=count):
            counter[0] += 1
            return 0

        conn.set_progress_handler(progress, 100)
        try:
            assert ledger.checkpoint_status({'cp-current': DIGEST}).verified_count == 1
        finally:
            conn.set_progress_handler(None, 0)
        steps.append(count[0] * 100)
    ledger.verify_projection_consistency_boundary()
    assert steps[1] <= steps[0] + 2000, f'lookup work grew with retired history: {steps}'
