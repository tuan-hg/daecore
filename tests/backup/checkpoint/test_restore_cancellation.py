"""Checkpoint publication composes cancellations against its checked sources."""
from contextlib import closing
from datetime import timedelta

import pytest

from daecore.backup.checkpoint.contracts import CheckpointError
from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.config import load_config
from daecore.memory.canonical.erasure_ledger import ErasureAuthority, ErasureTarget
from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.citations import CitationInput
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.store import MemoryStore
from daecore.security.key_material import bootstrap_master
from daecore.storage.index.connections import open_db_readonly
from daecore.storage.index.document_reads import retained_document_texts
from daecore.time_utils import utc_now
from daecore.workspace.registry import WorkspaceEntry
from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry
from tests._helpers.erasure import seal_erasure
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.workspace_registry import register_workspace
from tests.backup.checkpoint._restore_fixtures import (  # noqa: F401
    _canonical_mutation,
    _offline_restore_host,
    _restore,
)

pytestmark = pytest.mark.usefixtures('model_free_release')


@pytest.fixture
def installation(tmp_path):
    root = tmp_path / 'workspace'
    (root / 'docs').mkdir(parents=True)
    source = root / 'docs' / 'source.md'
    source.write_text('# Source\n\nThe originally checked statement.', encoding='utf-8')
    register_workspace(WorkspaceEntry(workspace_id='ws-restore', display_name='restore', root_path=str(root)))
    sync_authority_with_registry({'ws-restore': docs_source_stanza('ws-restore')})
    config = load_config()
    master = bootstrap_master(home=config.memory_root.parent).key
    return config, CanonicalCheckpointEngine(config.memory_root.parent, master), source


@pytest.mark.parametrize('boundary', ['ledger-publication-handed-over', 'ledger-publication-switched'])
def test_restore_rolls_back_both_memory_and_the_pointer_if_publication_stops(
        installation, tmp_path, monkeypatch, boundary):
    from daecore.retrieval import rebuild
    from daecore.storage.index.pointer import read_pointer
    from daecore.testing import crashpoints
    from daecore.workspace.registry import load_registry

    config, engine, _source = installation
    checkpoint = tmp_path / 'checkpoint'
    with _canonical_mutation(), closing(MemoryStore(config)) as store:
        store.remember('A memory in the checkpoint.')
        engine.create_explicit(checkpoint)
        later = store.remember('A second memory written after the checkpoint.').record
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import REFRESH_OPERATION_TYPE
    from daecore.operations.runtime import operation_scope

    with operation_scope(REFRESH_OPERATION_TYPE, initiator=Initiator.CLI):
        rebuild.rebuild_index(config, load_registry())
    serving = read_pointer(config.index_path)
    observed = []

    def stop(point):
        if point == boundary:
            observed.append(read_pointer(config.index_path).generation)
            raise RuntimeError('interrupted checkpoint publication')

    monkeypatch.setattr(crashpoints, 'crashpoint', stop)
    with pytest.raises(CheckpointError, match='interrupted checkpoint publication'):
        _restore(engine, config, checkpoint)
    assert observed == [serving.generation + (boundary == 'ledger-publication-switched')]
    assert read_pointer(config.index_path) == serving
    with closing(MemoryStore(config)) as store:
        assert store.get(later.id).is_current


def _checkpointed_accident(config, engine, checkpoint, disposition):
    at = utc_now() - timedelta(minutes=2)
    with _canonical_mutation(), closing(MemoryStore(config)) as store:
        a = store.remember('Use port 3001.', now=at).record
        b = None
        if disposition != 'none':
            b = store.remember('Use port 3002.', now=at,
                               _pending_winner_for=a.id if disposition in {'created', 'nested'} else None).record
        created = disposition in {'created', 'nested'}
        first = supersede_record(store, a.id, CorrectionRequest(
            reason='A correction.', now=at,
            expected_revisions=reviewed_revisions(store, a.id, winner=b, winner_created=created),
        ), replacement=Replacement(b, created=created, activate=created) if b is not None else None)
        changes = [first]
        removed = [b.id] if created else []
        expected_current, expected_superseded = {a.id}, set()
        if disposition == 'reopened':
            changes = [supersede_record(store, b.id, CorrectionRequest(
                reason='An accidental return.', now=at + timedelta(seconds=1),
                expected_revisions=reviewed_revisions(store, b.id, winner=store.get(a.id)),
            ), replacement=Replacement(store.get(a.id)))]
            expected_current, expected_superseded = {b.id}, {a.id}
        elif disposition == 'reused':
            expected_current.add(b.id)
        elif disposition == 'nested':
            d = store.remember('Use port 3003.', now=at, _pending_winner_for=b.id).record
            changes.append(supersede_record(store, b.id, CorrectionRequest(
                reason='Another accident.', now=at,
                expected_revisions=reviewed_revisions(store, b.id, winner=d, winner_created=True),
            ), replacement=Replacement(d, created=True, activate=True)))
            removed.append(d.id)
        engine.create_explicit(checkpoint)
        for offset, change in enumerate(reversed(changes)):
            revert_correction(store, change['correction_id'], now=at + timedelta(seconds=offset + 2))
    return expected_current, expected_superseded, removed


@pytest.mark.parametrize('disposition', ['created', 'reused', 'reopened', 'none', 'nested'])
def test_restore_applies_the_complete_inverse_before_index_publication(installation, tmp_path, disposition):
    config, engine, _source = installation
    checkpoint = tmp_path / 'historical'
    current, superseded, removed = _checkpointed_accident(config, engine, checkpoint, disposition)
    _restore(engine, config, checkpoint)
    with closing(MemoryStore(config)) as store:
        assert all(store.get(identity).is_current for identity in current)
        assert all(not store.get(identity).is_current for identity in superseded)
        assert all(store.get(identity) is None for identity in removed)
    with closing(open_db_readonly(config.index_path, allow_wal=True)) as connection:
        projected = {row[0] for row in connection.execute('SELECT memory_id FROM chunks WHERE memory_id IS NOT NULL')}
        assert projected == current


def test_restoring_an_undo_whose_target_was_forgotten_keeps_the_history_readable(installation, tmp_path):
    config, engine, _source = installation
    checkpoint = tmp_path / 'historical'
    at = utc_now() - timedelta(minutes=2)
    with _canonical_mutation(), closing(MemoryStore(config)) as store:
        evidence = store.remember('Ports are assigned by the network team.', now=at).record
        a = store.remember('Use port 3001.', now=at).record
        b = store.remember('Use port 3002.', now=at).record
        correction = supersede_record(store, a.id, CorrectionRequest(
            reason='A correction.', now=at, citations=(CitationInput(evidence.id),),
            expected_revisions=reviewed_revisions(store, a.id, winner=b),
        ), replacement=Replacement(b))
        engine.create_explicit(checkpoint)
        revert_correction(store, correction['correction_id'], now=at + timedelta(seconds=2))
        target = store.get(a.id)
    with _canonical_mutation(), ErasureAuthority.open(config.memory_root.parent, key_config=config) as authority:
        seal_erasure(authority, [ErasureTarget(target.id, target.incarnation_id)],
                     request_id='fg_' + '1' * 32, at=at + timedelta(seconds=3))
    # The checkpoint predates the undo and the forget: restoring it removes the forgotten target first, so the
    # undo it reapplies restores no target and takes back only the replacement's citation.
    _restore(engine, config, checkpoint)
    with closing(MemoryStore(config)) as store:
        events = store.list_events()
        assert store.get(a.id) is None and store.get(b.id).is_current and store.get(b.id).citations == []
        retained, = store.database.undone_effects_for_record(b.id).undone
        assert retained.correction_id == correction['correction_id']
        compensating = [event for event in events if event.event_id == retained.undo_entry_id]
        assert [event.event_type for event in compensating] == [MemoryEventType.CORRECTION_REVERTED]
        reversals = [event.event_id for event in events if event.event_type is MemoryEventType.CITATIONS_CHANGED
                     and event.metadata.get('correction_id') == correction['correction_id']
                     and event.metadata.get('operation') == 'revert']
        assert len(reversals) == 1 and list(retained.compensating) == reversals
        # The restore reapplies the undo as it was decided, at its own time rather than the restore's.
        assert compensating[0].created_at == at + timedelta(seconds=2)


@pytest.mark.parametrize('edit_after_proof', [False, True])
def test_restore_checks_one_source_snapshot_and_preserves_the_previous_state_on_conflict(
    installation, tmp_path, monkeypatch, edit_after_proof,
):
    config, engine, source = installation
    checkpoint = tmp_path / 'historical'
    current, _superseded, removed = _checkpointed_accident(config, engine, checkpoint, 'created')

    def edit():
        source.write_text('# Source\n\nThis edited file cites ' + removed[0], encoding='utf-8')

    if edit_after_proof:
        monkeypatch.setattr('daecore.testing.crashpoints.crashpoint',
                            lambda name: edit() if name == 'restore-converged-pre-index' else None)
        _restore(engine, config, checkpoint)
        with closing(open_db_readonly(config.index_path, allow_wal=True)) as connection:
            texts = list(retained_document_texts(connection))
            assert texts and all(removed[0] not in text for *_metadata, text in texts)
    else:
        edit()
        with pytest.raises(CheckpointError, match='relies on the replacement'):
            _restore(engine, config, checkpoint)
    with closing(MemoryStore(config)) as store:
        assert all(store.get(identity).is_current for identity in current)
        assert store.get(removed[0]) is None


def test_restore_refuses_a_readoption_that_contradicts_a_sealed_undo(installation, tmp_path):
    from daecore.memory.correction_state import review_retirement
    from daecore.memory.records.remember import ReadoptionIntent

    config, engine, _source = installation
    original, readopted = tmp_path / 'original', tmp_path / 'readopted'
    with _canonical_mutation(), closing(MemoryStore(config)) as store:
        target = store.remember('Use the original address.').record
        winner = store.remember('Use the second address.').record
        change = supersede_record(store, target.id, CorrectionRequest(reason='Address changed.',
            expected_revisions=reviewed_revisions(store, target.id, winner=winner)), replacement=Replacement(winner))
        engine.create_explicit(original)
        supersede_record(store, winner.id, CorrectionRequest(reason='No address applies.',
            expected_revisions=reviewed_revisions(store, winner.id)))
        review = review_retirement(store.database, target.id)
        store.remember(target.content, readopt=ReadoptionIntent(review.token, 'Use the original address again.'))
        engine.create_explicit(readopted)
    _restore(engine, config, original)
    correction = change['correction_id']
    with _canonical_mutation(), closing(MemoryStore(config)) as store:
        revert_correction(store, correction)
        before = [event.to_dict() for event in store.list_events()]
    with ErasureAuthority.open(config.memory_root.parent, key_config=config, read_only=True) as authority:
        ledger = authority.generation(), authority.exclusions().inventory()
    with pytest.raises(CheckpointError, match=correction):
        _restore(engine, config, readopted)
    with closing(MemoryStore(config)) as store:
        assert store.get(target.id).is_current and store.get(winner.id).is_current
        assert [event.to_dict() for event in store.list_events()] == before
    with ErasureAuthority.open(config.memory_root.parent, key_config=config, read_only=True) as authority:
        assert (authority.generation(), authority.exclusions().inventory()) == ledger
