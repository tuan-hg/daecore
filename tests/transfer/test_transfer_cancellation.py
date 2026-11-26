"""Canceled corrections converge before transferred memory can become visible.

Each installation's undone corrections stay in its own ledger: the source's
never travel, and the destination's apply to the incoming copy without being
written again.
"""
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
from daecore.time_utils import parse_time, utc_now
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


def _undone_here(homes, exclusions, *, complete=True):
    """Give the destination these undone corrections as its own, completed unless asked otherwise."""
    with homes.as_destination(), ErasureAuthority.open(homes.destination, key_config=load_config(),
                                                     create=True) as authority:
        authority.import_exclusions(exclusions)
        if complete:
            for identity in authority.pending_cancellations():
                decision = authority.exclusions().cancellations[identity]
                authority.complete_cancellation(identity, at=max(utc_now(), parse_time(decision.canceled_at)))
        return authority.generation(), authority.exclusions().inventory(), authority.pending_cancellations()


def _ledger_here(homes):
    with homes.as_destination(), ErasureAuthority.open(homes.destination, key_config=load_config(),
                                                     read_only=True) as authority:
        return authority.generation(), authority.exclusions().inventory(), authority.pending_cancellations()


@pytest.mark.parametrize('disposition', ['created', 'reused', 'reopened', 'none', 'nested'])
def test_destination_cancellations_restore_old_targets_and_remove_only_canceled_instances(homes, tmp_path, disposition):
    a, removed, old, exclusions = _canceled_source(homes, tmp_path, disposition=disposition)
    expected = homes.read_store(homes.source, homes.source_user)['records']
    homes.prepare_destination()
    ledger = _undone_here(homes, exclusions)
    homes.source = old
    exported, outcome = homes.move()
    assert outcome.ok and exported.ok, (outcome.to_dict(), exported)
    published = homes.read_store(homes.destination, DESTINATION_USER)
    records = published['records']
    assert {key: (row.incarnation_id, row.is_current) for key, row in records.items()} == {
        key: (row.incarnation_id, row.is_current) for key, row in expected.items()}
    assert records[a.id].is_current
    assert all(item.id not in records for item in removed)
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        canceled = [event for correction_id in exclusions.cancellations
                    for event in store.database.correction_events(correction_id)
                    if event.event_type in {MemoryEventType.SUPERSEDED, MemoryEventType.CANCELED_CORRECTION}]
    assert canceled and all(event.event_type is MemoryEventType.CANCELED_CORRECTION for event in canceled)
    assert all(event.reason is None for event in canceled)
    assert outcome.erasure_withheld == len(removed)
    assert _ledger_here(homes) == ledger
    assert ledger[1]['cancellations'] == (2 if disposition == 'nested' else 1)


@pytest.mark.parametrize('disposition', ['created', 'reused', 'reopened', 'none'])
def test_an_equivalent_independent_undo_can_reopen_with_the_local_ledger(homes, tmp_path, disposition):
    from daecore.memory.forget import ensure_erasure_ready

    target, removed, old, first = _canceled_source(homes, tmp_path, disposition=disposition)
    homes.prepare_destination()
    ledger = _undone_here(homes, first)
    homes.source = old
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        revert_correction(store, next(iter(first.cancellations)), author=MemoryAuthor(client='another-device'), now=utc_now())
    exported, outcome = homes.move()
    assert outcome.ok and exported.ok, (outcome.to_dict(), exported)
    assert not homes.maintenance_status().active
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        ensure_erasure_ready(load_config(), store=store)
        assert store.get(target.id).is_current
        assert all(store.get(record.id) is None for record in removed)
    assert _ledger_here(homes) == ledger


def test_readopted_target_conflicts_with_a_sealed_undo_before_publication(homes, tmp_path):
    from daecore.memory.correction_state import review_retirement
    from daecore.memory.records.remember import ReadoptionIntent

    target, _, old, exclusions = _canceled_source(homes, tmp_path, disposition='reused')
    homes.prepare_destination()
    ledger = _undone_here(homes, exclusions)
    homes.source = old
    correction_id, = exclusions.cancellations
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        winner = store.get(target.id).superseded_by
        supersede_record(store, winner, CorrectionRequest(
            reason='The replacement expired.', expected_revisions=reviewed_revisions(store, winner)))
        review = review_retirement(store.database, target.id)
        store.remember(target.content, readopt=ReadoptionIntent(review.token, 'Use the earlier wording again.'))
    _exported, outcome = homes.move()
    assert not outcome.ok and correction_id in str(outcome.to_dict()), outcome.to_dict()
    assert not homes.maintenance_status().active
    assert _ledger_here(homes) == ledger
    assert homes.read_store(homes.destination, DESTINATION_USER)['records'] == {}


def test_matching_undo_identity_still_requires_the_state_the_device_sealed(homes, tmp_path):
    target, _removed, _old, exclusions = _canceled_source(homes, tmp_path, disposition='reused')
    correction_id, = exclusions.cancellations
    homes.prepare_destination()
    ledger = _undone_here(homes, exclusions)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        conn = store.database._connection()
        conn.execute("UPDATE correction_participants SET preimage=json_set(preimage,'$.authors',"
                     "json_array(json_object('model','different writer'))) WHERE role='target' AND memory_id=?",
                     (target.id,))
        conn.commit()
    _exported, outcome = homes.move()
    assert not outcome.ok and correction_id in str(outcome.to_dict()), outcome.to_dict()
    assert _ledger_here(homes) == ledger
    assert homes.read_store(homes.destination, DESTINATION_USER)['records'] == {}


def test_conflicting_saved_work_refuses_and_leaves_the_destination_unchanged(homes, tmp_path):
    _a, removed, old, exclusions = _canceled_source(homes, tmp_path)
    homes.prepare_destination()
    ledger = _undone_here(homes, exclusions)
    homes.source = old
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        store.remember('A later saved instruction depends on ' + removed[0].id + '.')
    _exported, outcome = homes.move()
    assert not outcome.ok and not homes.maintenance_status().active, outcome.to_dict()
    assert _ledger_here(homes) == ledger
    assert homes.read_store(homes.destination, DESTINATION_USER)['records'] == {}


def test_indexed_document_can_change_the_undo_proof_for_the_same_file_and_ledger(homes, tmp_path):
    from daecore.retrieval.rebuild import rebuild_index
    from daecore.transfer.contracts import PUBLICATION_OPERATION_TYPE
    from daecore.workspace.registry import load_registry
    from tests._helpers.operation_authority import offline_store_operation

    target, (winner,), old, exclusions = _canceled_source(homes, tmp_path)
    homes.prepare_destination()
    homes.seed_destination_record(target.content)
    ledger = _undone_here(homes, exclusions)
    kept = homes.read_store(homes.destination, DESTINATION_USER)
    homes.source = old
    exported, code = homes.export()
    assert exported.ok
    first = homes.import_file(exported.path, code, approve=lambda _: False)
    assert first.refusal_code == 'declined', first.to_dict()

    (homes.workspace / 'docs' / 'guide.md').write_text(f'# Deployment\n\nFollow {winner.id}.\n', encoding='utf-8')
    with homes.receiving() as config, offline_store_operation(PUBLICATION_OPERATION_TYPE):
        rebuild_index(config, load_registry(), cold=True, persist_workspace_availability=False)
    second = homes.import_file(exported.path, code, approve=lambda _: pytest.fail('unsafe undo reached approval'))
    assert second.refusal_code == 'sealed_undo_conflict', second.to_dict()
    assert f'saved work relies on the replacement {winner.id}' in second.detail
    assert _ledger_here(homes) == ledger
    assert homes.read_store(homes.destination, DESTINATION_USER) == kept


def test_a_document_found_relying_on_the_replacement_after_approval_refuses_as_a_sealed_undo_conflict(homes, tmp_path):
    _target, (winner,), old, exclusions = _canceled_source(homes, tmp_path)
    homes.prepare_destination()
    ledger = _undone_here(homes, exclusions)
    homes.source = old
    exported, code = homes.export()
    # The search index holds no document, so the preview passes; the file itself relies on the replacement.
    guide = homes.workspace / 'docs' / 'guide.md'
    guide.write_text(f'# Deployment\n\nFollow {winner.id}.\n', encoding='utf-8')
    approved = []
    refused = homes.import_file(exported.path, code, approve=lambda _: approved.append(True) or True)
    assert approved and refused.refusal_code == 'sealed_undo_conflict', refused.to_dict()
    assert f'saved work relies on the replacement {winner.id}' in refused.detail
    assert not homes.maintenance_status().active
    assert _ledger_here(homes) == ledger
    assert homes.read_store(homes.destination, DESTINATION_USER)['records'] == {}

    # The proof reads the document as it is now: once nothing relies on the replacement, the same import is taken.
    guide.write_text('# Deployment\n\nNothing here relies on a saved memory.\n', encoding='utf-8')
    added = homes.import_file(exported.path, code)
    assert added.ok, added.to_dict()


def test_the_undo_proof_reads_each_document_once_and_indexes_none(homes, tmp_path):
    from daecore.storage.index import connections
    from tests._helpers.opens import counted_opens

    _target, _removed, old, exclusions = _canceled_source(homes, tmp_path)
    homes.prepare_destination()
    _undone_here(homes, exclusions)
    homes.source = old
    guide = homes.workspace / 'docs' / 'guide.md'
    with counted_opens(guide) as opens:
        _exported, outcome = homes.move()
    assert outcome.ok, outcome.to_dict()
    assert opens[guide] == 1
    with homes.as_destination(), closing(connections.open_db_readonly(load_config().index_path)) as conn:
        assert conn.execute('SELECT count(*) FROM chunks WHERE memory_id IS NULL').fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM documents WHERE origin = 'corpus'").fetchone()[0] == 0
        assert conn.execute('SELECT count(*) FROM ledger_files').fetchone()[0] == 0


def test_a_document_the_undo_proof_cannot_read_refuses_before_publication(homes, tmp_path):
    from tests._helpers.held_files import held_open

    _a, _removed, old, exclusions = _canceled_source(homes, tmp_path)
    homes.prepare_destination()
    ledger = _undone_here(homes, exclusions)
    homes.source = old
    exported, code = homes.export()
    with held_open(homes.workspace / 'docs' / 'guide.md'):
        refused = homes.import_file(exported.path, code)
    assert not refused.ok and 'permission denied' in refused.detail, refused.to_dict()
    assert not homes.maintenance_status().active
    assert _ledger_here(homes) == ledger
    assert homes.read_store(homes.destination, DESTINATION_USER)['records'] == {}

    added = homes.import_file(exported.path, code)
    assert added.ok, added.to_dict()


def test_an_import_with_no_undone_correction_here_reads_no_document(homes, tmp_path):
    from tests._helpers.opens import counted_opens

    _a, _removed, old, _exclusions = _canceled_source(homes, tmp_path)
    homes.prepare_destination()
    homes.source = old
    guide = homes.workspace / 'docs' / 'guide.md'
    with counted_opens(guide) as opens:
        _exported, outcome = homes.move()
    assert outcome.ok, outcome.to_dict()
    assert opens[guide] == 0


def test_an_unfinished_undo_here_refuses_before_anything_changes(homes, tmp_path):
    """Memory is not served while an undo is pending, and publication never finishes one."""
    _a, _removed, old, exclusions = _canceled_source(homes, tmp_path)
    homes.prepare_destination()
    ledger = _undone_here(homes, exclusions, complete=False)
    assert ledger[2], 'the seeded undo must still be pending'
    homes.source = old
    _exported, outcome = homes.move()
    assert not outcome.ok and outcome.refusal_code == 'destination_not_ready', outcome.to_dict()
    assert not homes.maintenance_status().active
    assert _ledger_here(homes) == ledger
    assert homes.read_store(homes.destination, DESTINATION_USER)['records'] == {}


@pytest.fixture
def interrupted_undo(homes, monkeypatch):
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
    return a.id, b.id, correction['correction_id']


def test_disabled_export_preserves_a_pending_local_cancellation(homes, interrupted_undo):
    (homes.source / 'disabled').write_text('{}', encoding='utf-8')
    exported, code = homes.export()
    assert exported.refusal_code == 'source_erasure_pending'
    assert code is None and not list(homes.exchange.glob('*.daecore'))
    with homes.as_source(), ErasureAuthority.open(homes.source, key_config=load_config(), read_only=True) as authority:
        assert interrupted_undo[2] in authority.pending_cancellations()


def test_normal_export_completes_a_pending_local_cancellation(homes, interrupted_undo):
    restored, removed, _ = interrupted_undo
    exported, outcome = homes.move()
    assert outcome.ok and exported.ok, (outcome.to_dict(), exported)
    for home, user in ((homes.source, homes.source_user), (homes.destination, DESTINATION_USER)):
        records = homes.read_store(home, user)['records']
        assert records[restored].is_current and removed not in records
