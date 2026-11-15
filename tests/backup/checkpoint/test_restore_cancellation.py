"""Checkpoint publication composes cancellations against its checked sources."""
from contextlib import closing
from datetime import timedelta

import pytest

from daecore.backup.checkpoint.contracts import CheckpointError
from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.config import load_config
from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.store import MemoryStore
from daecore.security.key_material import bootstrap_master
from daecore.storage.index.connections import open_db_readonly
from daecore.storage.index.document_reads import retained_document_texts
from daecore.time_utils import utc_now
from daecore.workspace.registry import WorkspaceEntry, register_workspace
from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry
from tests._helpers.memory_revisions import reviewed_revisions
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
