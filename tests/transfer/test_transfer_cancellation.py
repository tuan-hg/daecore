"""Canceled corrections converge before transferred memory can become visible."""
import shutil
from contextlib import closing
from datetime import timedelta

import pytest

from daecore.config import load_config
from daecore.memory.canonical.erasure_ledger import ErasureAuthority
from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.store import MemoryStore
from daecore.time_utils import utc_now
from tests._helpers.memory_revisions import reviewed_revisions
from tests.transfer._harness import DESTINATION_USER

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _canceled_source(homes, tmp_path, *, disposition='created'):
    homes.seed_source(imported=False, owned=1)
    at = utc_now() - timedelta(minutes=2)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        a = store.remember('Use port 3001.', now=at).record
        created = disposition in {'created', 'nested'}
        b = (store.remember('Use port 3002.', _pending_winner_for=a.id if created else None, now=at).record
             if disposition != 'none' else None)
        first = supersede_record(store, a.id, CorrectionRequest(
            reason='An accidental change.', now=at,
            expected_revisions=reviewed_revisions(store, a.id, winner=b, winner_created=created),
        ), replacement=Replacement(b, created=created, activate=created) if b is not None else None)
        changes, removed = [first], [b] if created else []
        if disposition == 'reopened':
            changes = [supersede_record(store, b.id, CorrectionRequest(
                reason='An accidental return.', now=at,
                expected_revisions=reviewed_revisions(store, b.id, winner=store.get(a.id)),
            ), replacement=Replacement(store.get(a.id)))]
            a = b
        elif disposition == 'nested':
            d = store.remember('Use port 3003.', _pending_winner_for=b.id, now=at).record
            changes.append(supersede_record(store, b.id, CorrectionRequest(
                reason='Another accidental change.', now=at,
                expected_revisions=reviewed_revisions(store, b.id, winner=d, winner_created=True),
            ), replacement=Replacement(d, created=True, activate=True)))
            removed.append(d)
    old = tmp_path / 'older-source'
    shutil.copytree(homes.source, old)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        for offset, change in enumerate(reversed(changes)):
            revert_correction(store, change['correction_id'], now=at + timedelta(seconds=offset + 1))
        with ErasureAuthority.open(homes.source, key_config=load_config(), read_only=True) as authority:
            exclusions = authority.exclusions()
    return a, removed, old, exclusions


@pytest.mark.parametrize('disposition', ['created', 'reused', 'reopened', 'none', 'nested'])
def test_destination_cancellations_restore_old_targets_and_remove_only_canceled_instances(homes, tmp_path, disposition):
    a, removed, old, exclusions = _canceled_source(homes, tmp_path, disposition=disposition)
    expected = homes.read_store(homes.source, homes.source_user)['records']
    homes.prepare_destination()
    with homes.as_destination(), ErasureAuthority.open(homes.destination, key_config=load_config(), create=True) as authority:
        authority.import_exclusions(exclusions)
    homes.source = old
    outcome, sent = homes.receive()
    assert outcome.ok and sent['ok'], (outcome.to_dict(), sent)
    published = homes.read_store(homes.destination, DESTINATION_USER)
    records = published['records']
    assert {key: (row.incarnation_id, row.is_current) for key, row in records.items()} == {
        key: (row.incarnation_id, row.is_current) for key, row in expected.items()}
    assert records[a.id].is_current
    assert all(item.id not in records for item in removed)
    canceled = [event for event in published['event_list']
                if event.metadata.get('correction_id') in exclusions.cancellations
                and event.event_type in {MemoryEventType.SUPERSEDED, MemoryEventType.CANCELED_CORRECTION}]
    assert canceled and all(event.event_type is MemoryEventType.CANCELED_CORRECTION for event in canceled)
    assert all(event.reason is None and 'reason_citations' not in event.metadata for event in canceled)
    assert outcome.erasure_withheld == len(removed)
    with homes.as_destination(), ErasureAuthority.open(homes.destination, key_config=load_config(), read_only=True) as authority:
        assert authority.pending_cancellations() == ()
        assert len(authority.exclusions().cancellations) == (2 if disposition == 'nested' else 1)


def test_agreeing_independent_undos_keep_both_audits_after_a_real_transfer(homes, tmp_path):
    a, removed, old, first = _canceled_source(homes, tmp_path)
    homes.prepare_destination()
    with homes.as_destination(), ErasureAuthority.open(homes.destination, key_config=load_config(), create=True) as authority:
        authority.import_exclusions(first)
    homes.source = old
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        revert_correction(store, next(iter(first.cancellations)), author=MemoryAuthor(client='another-device'), now=utc_now())
    outcome, sent = homes.receive()
    assert outcome.ok and sent['ok'], (outcome.to_dict(), sent)
    with homes.as_destination(), ErasureAuthority.open(homes.destination, key_config=load_config(), read_only=True) as authority:
        (decision,) = authority.exclusions().cancellations.values()
        assert len(decision.audits) == 2
    records = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert records[a.id].is_current and removed[0].id not in records


def test_conflicting_saved_work_refuses_before_acceptance(homes, tmp_path):
    _a, removed, old, exclusions = _canceled_source(homes, tmp_path)
    homes.prepare_destination()
    with homes.as_destination(), ErasureAuthority.open(homes.destination, key_config=load_config(), create=True) as authority:
        authority.import_exclusions(exclusions)
        before = authority.exclusions().inventory()
    homes.source = old
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        store.remember('A later saved instruction depends on ' + removed[0].id + '.')
    outcome, _sent = homes.receive()
    assert not outcome.ok and not homes.maintenance_status().active, outcome.to_dict()
    with homes.as_destination(), ErasureAuthority.open(homes.destination, key_config=load_config(), read_only=True) as authority:
        assert authority.exclusions().inventory() == before
    assert homes.read_store(homes.destination, DESTINATION_USER)['records'] == {}


def test_normal_export_completes_a_pending_local_cancellation(homes, monkeypatch):
    from daecore.memory.canonical.errors import CancellationRecoveryPending

    homes.seed_source(imported=False, owned=1)
    homes.prepare_destination()
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        a = store.remember('Use the established port.').record
        b = store.remember('An accidental port.', _pending_winner_for=a.id).record
        correction = supersede_record(store, a.id, CorrectionRequest(
            reason='An accident.',
            expected_revisions=reviewed_revisions(store, a.id, winner=b, winner_created=True),
        ), replacement=Replacement(b, created=True, activate=True) if b is not None else None)

        def fail(name):
            if name == 'correction-cancel-intent-committed':
                raise OSError('interrupted cancellation')

        with monkeypatch.context() as fault:
            fault.setattr('daecore.testing.crashpoints.crashpoint', fail)
            with pytest.raises(CancellationRecoveryPending):
                revert_correction(store, correction['correction_id'])
    outcome, sent = homes.receive()
    assert outcome.ok and sent['ok'], (outcome.to_dict(), sent)
    for home, user in ((homes.source, homes.source_user), (homes.destination, DESTINATION_USER)):
        records = homes.read_store(home, user)['records']
        assert records[a.id].is_current and b.id not in records


@pytest.mark.parametrize('crash_at', ['transfer-authority-accepted', 'transfer-authority-imported',
                                     'transfer-published-pre-index'])
def test_accepted_cancellation_resumes_with_the_checked_source_bytes(homes, tmp_path, crash_at):
    from daecore.storage.index.connections import open_db_readonly
    from daecore.storage.index.document_reads import retained_document_texts
    from daecore.testing.crashpoints import CRASH_EXIT_CODE

    a, removed, _old, _exclusions = _canceled_source(homes, tmp_path)
    homes.prepare_destination()
    guide = homes.workspace / 'docs' / 'guide.md'
    guide.write_text('# Guidance\n\nThe checked file does not refer to the accident.', encoding='utf-8')
    receiver = homes.start_receiver_process(crash_at=crash_at)
    homes.wait_for_receive_file()
    sender = homes.start_sender(homes.receive_file)
    stdout, stderr = receiver.communicate(timeout=120)
    homes.finish_sender(sender)
    assert receiver.returncode == CRASH_EXIT_CODE, (stdout + stderr).decode(errors='replace')
    guide.write_text('# Guidance\n\nA later edit cites ' + removed[0].id, encoding='utf-8')
    outcome, _ = homes.receive(start_sender=False)
    assert outcome.ok and outcome.verified, outcome.to_dict()
    records = homes.read_store(homes.destination, DESTINATION_USER)['records']
    assert records[a.id].is_current and removed[0].id not in records
    with homes.as_destination(), closing(open_db_readonly(load_config().index_path, allow_wal=True)) as connection:
        texts = list(retained_document_texts(connection))
        assert texts and all(removed[0].id not in text for *_metadata, text in texts)
