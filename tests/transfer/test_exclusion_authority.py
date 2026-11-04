"""Accepted exclusion decisions travel and survive interrupted publication."""
from contextlib import closing

import pytest

from daecore.config import load_config
from daecore.memory.canonical.erasure_ledger import (
    ErasureAuthority,
    ErasureTarget,
    erasure_admission,
)
from daecore.memory.store import MemoryStore
from daecore.testing.crashpoints import CRASH_EXIT_CODE
from daecore.time_utils import utc_now
from tests._helpers.erasure import seal_erasure
from tests.transfer._harness import DESTINATION_USER, TransferHomes

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _forget_source(homes, record):
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        with ErasureAuthority.open(homes.source, key_config=load_config(), create=True) as authority:
            generation = seal_erasure(authority, [ErasureTarget(record.id, record.incarnation_id)],
                                      request_id='fg_' + 'a' * 32, at=utc_now())
            assert not authority.targets('fg_' + 'a' * 32)
        store.database.commit_erasure({record.id: record.incarnation_id}, erasure_generation=generation)


def _assert_authority(homes, forgotten):
    with homes.as_destination():
        snapshot = erasure_admission(homes.destination, generation_floor=1, key_config=load_config())
        assert snapshot.is_refused(forgotten.id, forgotten.incarnation_id)
        assert snapshot.is_identity_refused(forgotten.id)
        assert not snapshot.is_refused(forgotten.id, 'f' * 64)
        return snapshot.exclusions.inventory()


def test_transfer_carries_historical_forget_then_withholds_an_old_copy(homes, tmp_path):
    import shutil

    seeded = homes.seed_source(imported=False, owned=1)
    forgotten = seeded['records'][0]
    older_home = tmp_path / 'older-source'
    shutil.copytree(homes.source, older_home)
    homes.prepare_destination()
    _forget_source(homes, forgotten)
    first, sent = homes.receive()
    assert first.ok and sent['ok'], first.to_dict()
    assert first.offered_counts['exclusion_markers'] == 2
    expected = _assert_authority(homes, forgotten)
    assert homes.read_store(homes.destination, DESTINATION_USER)['records'] == {}

    second = TransferHomes(tmp_path / 'older-transfer')
    second.source, second.destination = older_home, homes.destination
    outcome, sent = second.receive()
    assert outcome.ok and sent['ok'], outcome.to_dict()
    assert outcome.erasure_withheld == 1
    assert _assert_authority(second, forgotten) == expected
    assert second.read_store(second.destination, DESTINATION_USER)['records'] == {}
    with second.as_destination(), closing(MemoryStore(load_config())) as store:
        intentional = store.remember(forgotten.content).record
        assert intentional.id == forgotten.id
        assert intentional.incarnation_id != forgotten.incarnation_id


@pytest.mark.parametrize('crash_at', [
    'transfer-authority-accepted', 'transfer-authority-imported',
    'memory-before-initial-schema', 'erasure-before-initial-schema',
    'transfer-published-pre-index', 'transfer-verified-pre-seal',
])
def test_accepted_authority_recovers_forward_at_every_persistence_boundary(homes, crash_at):
    seeded = homes.seed_source(imported=False)
    forgotten = seeded['records'][1]
    homes.prepare_destination()
    _forget_source(homes, forgotten)
    receiver = homes.start_receiver_process(crash_at=crash_at)
    homes.wait_for_receive_file()
    sender = homes.start_sender(homes.receive_file)
    stdout, stderr = receiver.communicate(timeout=120)
    homes.finish_sender(sender)
    assert receiver.returncode == CRASH_EXIT_CODE, (stdout + stderr).decode(errors='replace')
    assert homes.maintenance_status().recovery_required

    resumed, _ = homes.receive(start_sender=False)
    assert resumed.ok and resumed.verified and resumed.request_consumed, resumed.to_dict()
    assert not homes.maintenance_status().active
    _assert_authority(homes, forgotten)
    records = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert forgotten.id not in records
    assert set(records) == set(seeded['record_ids']) - {forgotten.id}
    assert homes.pending_requests() == []


@pytest.mark.parametrize('shared_family', [False, True])
def test_request_identity_is_checked_before_acceptance(homes, shared_family):
    from tests._helpers.records import make_record

    if shared_family:
        # A copied comparison key plus conflicting facts is an inconsistent
        # copy of one decision, unlike independent installations' same IDs.
        homes.source_user = DESTINATION_USER
    source = homes.seed_source(imported=False)['records'][0]
    homes.prepare_destination()
    _forget_source(homes, source)
    local = make_record('A different previously forgotten local statement.')
    with homes.as_destination(), ErasureAuthority.open(homes.destination, key_config=load_config(), create=True) as authority:
        seal_erasure(authority, [ErasureTarget(local.id, local.incarnation_id)],
                      request_id='fg_' + 'a' * 32, at=utc_now())
        before = authority.exclusions().inventory()
    outcome, _sent = homes.receive()
    if shared_family:
        assert not outcome.ok and outcome.refusal_code == 'source_state_inconsistent', outcome.to_dict()
        assert not homes.maintenance_status().active
        with homes.as_destination(), ErasureAuthority.open(homes.destination, key_config=load_config(),
                                                         read_only=True) as authority:
            assert authority.exclusions().inventory() == before
            assert not authority.exclusions().matching(source.id, source.incarnation_id)
    else:
        assert outcome.ok and outcome.verified and outcome.request_consumed, outcome.to_dict()
        _assert_authority(homes, source)
        with homes.as_destination():
            admission = erasure_admission(homes.destination, generation_floor=1, key_config=load_config())
            assert admission.is_refused(local.id, local.incarnation_id)


def test_recovery_never_recreates_an_authority_that_existed_before_acceptance(homes):
    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery
    from daecore.memory.canonical.erasure_ledger import erasure_ledger_path
    from tests._helpers.records import make_record

    source = homes.seed_source(imported=False)['records'][0]
    homes.prepare_destination()
    _forget_source(homes, source)
    local = make_record('A local forget decision that the sender cannot reconstruct.')
    homes.seal_destination_erasure(local.id, local.incarnation_id)
    receiver = homes.start_receiver_process(crash_at='transfer-authority-accepted')
    homes.wait_for_receive_file()
    sender = homes.start_sender(homes.receive_file)
    receiver.communicate(timeout=120)
    homes.finish_sender(sender)
    assert receiver.returncode == CRASH_EXIT_CODE
    ledger = erasure_ledger_path(homes.destination)
    preserved = ledger.with_suffix('.preserved')
    ledger.rename(preserved)
    try:
        with homes.receiving() as config:
            recovery = attempt_automatic_maintenance_recovery(config_override=config, restart_daemon=False)
        assert not recovery.recovered
        assert homes.maintenance_status().active
        assert not ledger.exists()
    finally:
        preserved.rename(ledger)
    resumed, _ = homes.receive(start_sender=False)
    assert resumed.ok and resumed.verified, resumed.to_dict()
    with homes.as_destination():
        restored = erasure_admission(homes.destination, generation_floor=1, key_config=load_config())
        assert restored.is_refused(local.id, local.incarnation_id)
        assert restored.is_refused(source.id, source.incarnation_id)
