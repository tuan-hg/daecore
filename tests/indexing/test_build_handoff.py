"""A build owns its private generation until the requested publication switches the pointer."""
from contextlib import closing
from dataclasses import replace

import pytest

from daecore.config import load_config
from daecore.retrieval import rebuild
from daecore.retrieval.build import state
from daecore.storage.index import connections, generations
from daecore.storage.index.pointer import read_pointer
from daecore.testing import crashpoints
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
)
from tests._authority_fixtures import sync_authority_with_registry
from tests._helpers.workspace_registry import register_workspace, save_registry

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')


def _project(tmp_path):
    folder = tmp_path / 'project'
    folder.mkdir()
    (folder / 'guide.md').write_text('# Guide\n\nThe guide has a searchable passage.')
    register_workspace(WorkspaceEntry('ws-a', 'project', str(folder)))
    sync_authority_with_registry()
    return load_config(repo_root=folder)


@pytest.mark.parametrize('stop', [False, True], ids=['continuous', 'stopped-before-switch'])
def test_a_served_withdrawal_at_handover_is_journaled_in_the_generation_that_takes_it(tmp_path, stop):
    import subprocess
    import sys

    from daecore.memory.projection_outbox import IndexQueryWithdrawalJournal
    from daecore.server.lifecycle import ServingContext
    from tests.indexing.test_ledger_candidate import _passage_ids
    from tests.indexing.test_sweep import _NOTE, _embed, _Workspace

    key = 'docs/removed.md'
    workspace = _Workspace(tmp_path, {key: _NOTE, 'docs/keep.md': _NOTE + b'keep'})
    config = load_config(repo_root=workspace.root)
    predecessor = read_pointer(config.index_path)
    removed = _passage_ids(predecessor.path, 'ws-a', key)
    journal = IndexQueryWithdrawalJournal(config.index_path)
    assert removed and not journal.pending()
    handed_over = []

    class Stopped(Exception):
        pass

    with ServingContext(workspace.config) as serving:
        def delete_before_switch(path):
            assert read_pointer(config.index_path) == predecessor
            with closing(connections.open_db_readonly(path, allow_wal=True)) as conn:
                assert state.read_ledger_handoff(conn).phase == 'handed_over'
                handed_over.append(state.read_finalized_build_receipt(conn).build_id)
            (workspace.root / key).unlink()
            assert serving.file_turns.observe(workspace.config, key, embed=_embed) == 'deferred'
            if stop:
                raise Stopped()
            # A daemon in a separate process has its own Python locks. It must see the same lease.
            probe = """
import sys
from daecore.storage.index.generations import generation_lease, GenerationLeaseHeldError
try:
    with generation_lease(sys.argv[1]):
        sys.exit('the generation was writable during handover')
except GenerationLeaseHeldError:
    pass
"""
            subprocess.run([sys.executable, '-c', probe, str(config.index_path)], check=True, timeout=15)

        if stop:
            with pytest.raises(Stopped):
                rebuild.rebuild_index(config, load_registry(), precommit_validator=delete_before_switch)
            assert read_pointer(config.index_path) == predecessor
        else:
            result = rebuild.rebuild_index(config, load_registry(), precommit_validator=delete_before_switch)
            assert handed_over == [result['build_id']]
            assert read_pointer(config.index_path) != predecessor

        assert not journal.pending()
        assert _passage_ids(read_pointer(config.index_path).path, 'ws-a', key) == removed
        assert serving.file_turns.observe(workspace.config, key, embed=_embed) == 'withdrawn'
        assert not _passage_ids(read_pointer(config.index_path).path, 'ws-a', key)
        assert [set(batch.result_ids) for batch in journal.pending()] == [removed]

    if stop:
        # The predecessor now differs from the fork. A fresh build must keep the committed withdrawal.
        result = rebuild.rebuild_index(config, load_registry())
        assert len(handed_over) == 1 and result['build_id'] != handed_over[0]
        assert read_pointer(config.index_path) != predecessor
        assert not _passage_ids(read_pointer(config.index_path).path, 'ws-a', key)
        assert [set(batch.result_ids) for batch in journal.pending()] == [removed]


@pytest.mark.parametrize('registered', [False, True], ids=['unregistered', 'disabled'])
def test_a_scoped_refresh_requires_an_enabled_registration(tmp_path, registered):
    config = _project(tmp_path)
    rebuild.rebuild_index(config, load_registry())
    served = read_pointer(config.index_path)
    registry = load_registry()
    if registered:
        save_registry(replace(registry, workspaces=(replace(registry.get('ws-a'), disabled=True),)))
    with pytest.raises(ValueError, match='daecore enable' if registered else 'not registered|no longer registered'):
        rebuild.rebuild_index(config, load_registry(), workspace_id='ws-a' if registered else 'unknown')
    assert read_pointer(config.index_path) == served


@pytest.mark.parametrize('scope', [None, 'ws-a'], ids=['full', 'scoped'])
@pytest.mark.parametrize('after_switch', [False, True], ids=['before-switch', 'after-switch'])
def test_only_the_switch_moves_the_pointer_and_recovery_keeps_the_built_generation(
        tmp_path, monkeypatch, scope, after_switch):
    config = _project(tmp_path)
    rebuild.rebuild_index(config, load_registry())
    before = read_pointer(config.index_path)
    if scope:
        from daecore.workspace.availability import record_observation
        from daecore.workspace.filesystem import RootObservation

        entry = load_registry().get(scope)
        missing = record_observation(entry, RootObservation('missing', entry.root_path), now=100)
        returned = record_observation(missing, RootObservation('present', entry.root_path, entry.root_identity), now=101)
        assert returned.availability == 'catchup'
    stop = 'ledger-publication-switched' if after_switch else 'ledger-publication-handed-over'

    class Stopped(BaseException):
        pass

    def interrupt(point):
        if point == stop:
            raise Stopped()

    with monkeypatch.context() as patch:
        patch.setattr(crashpoints, 'crashpoint', interrupt)
        with pytest.raises(Stopped):
            rebuild.rebuild_index(config, load_registry(), workspace_id=scope)
    pointer = read_pointer(config.index_path)
    if scope:
        assert load_registry().get(scope).availability == 'catchup'
    if after_switch:
        assert pointer.generation == before.generation + 1
        assert rebuild.complete_interrupted_publication(config, load_registry()).complete
        assert read_pointer(config.index_path) == pointer
        assert rebuild.complete_interrupted_publication(config, load_registry()) is None
    else:
        assert pointer == before
        candidate = generations.next_generation_candidate(config.index_path)
        with closing(connections.open_db_readonly(candidate, allow_wal=True)) as conn:
            receipt = state.read_finalized_build_receipt(conn)
        result = rebuild.rebuild_index(config, load_registry(), workspace_id=scope)
        assert result['generation'] == before.generation + 1
        assert read_pointer(config.index_path).path == candidate
        assert result['build_id'] == receipt.build_id
        assert result['embedded'] == 0 and result['cached'] == result['workspace_chunks']['ws-a']
    if scope:
        assert load_registry().get(scope).availability == 'available'


@pytest.mark.parametrize('scope', ['ws-a', None], ids=['scoped', 'full'])
def test_a_published_build_clears_only_the_watcher_pauses_it_repaired(tmp_path, scope):
    from daecore import corpus_pause

    config = _project(tmp_path)
    rebuild.rebuild_index(config, load_registry())
    for paused in ('ws-a', 'ws-b'):
        assert corpus_pause.latch_corpus_pause(scope=paused, reason='stopped', detail='a write failed',
                                               required_action='daecore refresh')

    def veto(_target):
        raise RuntimeError('interrupted before publication')

    with pytest.raises(RuntimeError, match='interrupted before publication'):
        rebuild.rebuild_index(config, load_registry(), workspace_id=scope, precommit_validator=veto)
    assert [pause.scope for pause in corpus_pause.read_corpus_pauses()] == ['ws-a', 'ws-b']
    rebuild.rebuild_index(config, load_registry(), workspace_id=scope)
    assert [pause.scope for pause in corpus_pause.read_corpus_pauses()] == (['ws-b'] if scope else [])


@pytest.mark.parametrize('mode', ['full', 'scoped', 'cold', 'approved'])
def test_empty_publication_requires_the_override_in_each_build_mode(tmp_path, monkeypatch, mode):
    from daecore.config import load_authority_document, resolve_workspace_policy
    from daecore.retrieval.build.loss_checks import EmptyRebuildError
    from daecore.retrieval.build.workspaces import CandidateWorkspace
    from daecore.workspace.intake import WorkspaceApproval

    config = _project(tmp_path)
    registry = load_registry()
    rebuild.rebuild_index(config, registry)
    before = read_pointer(config.index_path)
    (config.repo_root / 'guide.md').unlink()
    options = {'cold': mode == 'cold', 'workspace_id': 'ws-a' if mode == 'scoped' else None}
    if mode == 'approved':
        policy = resolve_workspace_policy(load_authority_document(), 'ws-a')
        workspace = CandidateWorkspace.from_policy(config, registry.get('ws-a'), policy)
        options['workspace_config_overrides'] = {'ws-a': WorkspaceApproval.listed(workspace)}
    with pytest.raises(EmptyRebuildError, match='DAECORE_ALLOW_EMPTY_REBUILD'):
        rebuild.rebuild_index(config, registry, **options)
    assert read_pointer(config.index_path) == before
    monkeypatch.setenv('DAECORE_ALLOW_EMPTY_REBUILD', '1')
    result = rebuild.rebuild_index(config, registry, **options)
    assert result['chunk_count'] == 0
    assert result['generation'] == before.generation + 1


@pytest.mark.parametrize('same_scope', [True, False], ids=['same-request', 'other-request'])
def test_a_second_request_can_adopt_only_a_matching_private_build(tmp_path, same_scope, capsys):
    config = _project(tmp_path)
    registry = load_registry()
    original = rebuild.rebuild_index(config, registry)
    before = read_pointer(config.index_path)

    def veto(_target):
        raise RuntimeError('interrupted before publication')

    with pytest.raises(RuntimeError, match='interrupted before publication'):
        rebuild.rebuild_index(config, registry, workspace_id='ws-a', precommit_validator=veto)
    assert read_pointer(config.index_path) == before
    target = generations.next_generation_candidate(config.index_path)
    with closing(connections.open_db_readonly(target, allow_wal=True)) as conn:
        private = state.read_finalized_build_receipt(conn).build_id
    assert private != original['build_id']
    result = rebuild.rebuild_index(config, registry, workspace_id='ws-a' if same_scope else None)
    assert result['generation'] == before.generation + 1
    assert (private == result['build_id']) == same_scope
    if not same_scope:
        assert 'kept aside' in capsys.readouterr().err


@pytest.mark.parametrize('same_scope', [True, False], ids=['same-request', 'other-request'])
def test_a_refresh_the_settings_require_starts_cold_unless_it_continues_a_stopped_build(tmp_path, same_scope):
    from daecore.config import hard_refresh_required
    from daecore.storage.index import metadata

    config = _project(tmp_path)
    registry = load_registry()
    rebuild.rebuild_index(config, registry)
    with closing(connections.open_db(read_pointer(config.index_path).path)) as conn:
        metadata.set_meta(conn, 'authority_geometry_hash', 'settings the index was built under before')
        conn.commit()
    assert hard_refresh_required(config)

    def veto(_target):
        raise RuntimeError('interrupted before publication')

    with pytest.raises(RuntimeError, match='interrupted before publication'):
        rebuild.rebuild_index(config, registry, workspace_id=None if same_scope else 'ws-a', precommit_validator=veto)
    with closing(connections.open_db_readonly(generations.next_generation_candidate(config.index_path),
                                              allow_wal=True)) as conn:
        private = state.read_finalized_build_receipt(conn).build_id
    result = rebuild.rebuild_index(config, registry, refresh_request=rebuild.RefreshRequest(None, cold=False))
    assert (result['build_id'] == private) == same_scope
    assert (result['mode'], result['start']) == (('full', 'copy') if same_scope else ('cold', 'cold'))


def test_maintenance_rechecks_the_approved_rules_after_its_precommit_hook(tmp_path):
    from daecore.config import load_authority_document, resolve_workspace_policy
    from daecore.retrieval.build.workspaces import ApprovalStale, CandidateWorkspace
    from daecore.workspace.intake import WorkspaceApproval

    config = _project(tmp_path)
    from tests._helpers.git import run_git

    run_git(config.repo_root, 'init', '-q')
    registry = load_registry()
    entry = registry.get('ws-a')
    rebuild.rebuild_index(config, registry)
    before = read_pointer(config.index_path)
    policy = resolve_workspace_policy(load_authority_document(), entry.workspace_id)
    approved = WorkspaceApproval.listed(CandidateWorkspace.from_policy(config, entry, policy))

    def change_rules(_target):
        (config.repo_root / '.gitignore').write_text('guide.md\n')

    with pytest.raises(ApprovalStale, match='ignore file changed'):
        rebuild.rebuild_in_maintenance(config, before_publish=change_rules, registry_override=registry,
                                       workspace_config_overrides={'ws-a': approved})
    assert read_pointer(config.index_path) == before


def test_a_returning_file_can_repair_a_previously_withheld_empty_refresh(tmp_path):
    from daecore.retrieval.build.loss_checks import EmptyRebuildError

    config = _project(tmp_path)
    registry = load_registry()
    rebuild.rebuild_index(config, registry)
    before = read_pointer(config.index_path)
    guide = config.repo_root / 'guide.md'
    guide.unlink()
    with pytest.raises(EmptyRebuildError):
        rebuild.rebuild_index(config, registry)
    assert read_pointer(config.index_path) == before
    assert generations.next_generation_candidate(config.index_path).is_file()
    guide.write_text('# Returned\n\nThe file that a refresh was waiting for is back.')
    repaired = rebuild.rebuild_index(config, registry)
    assert repaired['generation'] == before.generation + 1
    assert repaired['workspace_chunks']['ws-a'] > 0


def test_an_unverifiable_served_handoff_refuses_recovery_and_a_new_build(tmp_path, monkeypatch):
    config = _project(tmp_path)
    registry = load_registry()
    rebuild.rebuild_index(config, registry)

    def interrupt(point):
        if point == 'ledger-publication-switched':
            raise RuntimeError('interrupted after switch')

    with monkeypatch.context() as patch:
        patch.setattr(crashpoints, 'crashpoint', interrupt)
        with pytest.raises(RuntimeError, match='after switch'):
            rebuild.rebuild_index(config, registry)
    pointer = read_pointer(config.index_path)
    with closing(connections.open_db(pointer.path)) as conn:
        conn.execute('DELETE FROM build_handoff')
        conn.commit()
    recovery = rebuild.complete_interrupted_publication(config, registry)
    assert not recovery.complete and 'lost the handoff' in recovery.reason
    result = rebuild.rebuild_index(config, registry, cold=True)
    assert 'lost the handoff' in result['publication_incomplete']
    assert read_pointer(config.index_path) == pointer


def test_a_scoped_request_selects_the_predecessor_after_it_acquires_the_lease(tmp_path, monkeypatch):
    from contextlib import contextmanager

    config = _project(tmp_path)
    registry = load_registry()
    assert read_pointer(config.index_path) is None
    lease = generations.generation_lease
    arrivals = []

    @contextmanager
    def acquire(base):
        if not arrivals:
            arrivals.append('competing publication')
            rebuild.rebuild_index(config, registry)
        with lease(base):
            yield

    monkeypatch.setattr(generations, 'generation_lease', acquire)
    result = rebuild.rebuild_index(config, registry, workspace_id='ws-a')
    assert result['scoped'] and result['start'] == 'copy'
    assert result['generation'] == 2


def test_an_approval_from_another_root_cannot_authorize_a_build(tmp_path):
    from daecore.config import load_authority_document, resolve_workspace_policy
    from daecore.retrieval.build.workspaces import ApprovalStale, CandidateWorkspace
    from daecore.workspace.intake import WorkspaceApproval

    config = _project(tmp_path)
    other = tmp_path / 'other'
    other.mkdir()
    (other / 'private.md').write_text('Private document in the other registration.')
    register_workspace(WorkspaceEntry('ws-b', 'other', str(other)))
    sync_authority_with_registry()
    registry = load_registry()
    rebuild.rebuild_index(config, registry)
    pointer = read_pointer(config.index_path)
    workspace = CandidateWorkspace.from_policy(config, registry.get('ws-b'), resolve_workspace_policy(load_authority_document(), 'ws-b'))
    foreign = WorkspaceApproval.listed(workspace)
    with pytest.raises(ApprovalStale, match='identity does not match'):
        rebuild.rebuild_index(config, registry, workspace_id='ws-a', workspace_config_overrides={'ws-a': foreign})
    assert read_pointer(config.index_path) == pointer


def test_an_approved_build_leaves_a_workspace_without_an_approval_as_it_is(tmp_path):
    from daecore.config import load_authority_document, resolve_workspace_policy
    from daecore.retrieval.build.workspaces import CandidateWorkspace
    from daecore.workspace.intake import WorkspaceApproval
    from tests.indexing.test_ledger_candidate import _passage_ids

    config = _project(tmp_path)
    other = tmp_path / 'other'
    other.mkdir()
    (other / 'private.md').write_text('A document in the workspace nobody approved.')
    register_workspace(WorkspaceEntry('ws-b', 'other', str(other)))
    sync_authority_with_registry()
    registry = load_registry()
    rebuild.rebuild_index(config, registry)
    before = _passage_ids(read_pointer(config.index_path).path, 'ws-b', 'private.md')
    (config.repo_root / 'guide.md').write_text('# Guide\n\nThe approved workspace has a new passage.')
    (other / 'private.md').write_text('An edit in the workspace nobody approved.')
    workspace = CandidateWorkspace.from_policy(config, registry.get('ws-a'),
                                               resolve_workspace_policy(load_authority_document(), 'ws-a'))

    result = rebuild.rebuild_index(config, registry,
                                   workspace_config_overrides={'ws-a': WorkspaceApproval.listed(workspace)})

    assert result['unavailable_workspaces'] == {'ws-b': 'unavailable when sources were approved'}
    assert result['embedded'] == 1
    assert before and _passage_ids(read_pointer(config.index_path).path, 'ws-b', 'private.md') == before


@pytest.mark.parametrize('all_workspaces', [False, True], ids=['scoped', 'full'])
def test_refresh_reports_the_empty_guard_and_publishes_only_with_the_override(tmp_path, monkeypatch, capsys, all_workspaces):
    import sys

    from daecore.cli.entry import main

    config = _project(tmp_path)
    rebuild.rebuild_index(config, load_registry())
    before = read_pointer(config.index_path)
    (config.repo_root / 'guide.md').unlink()
    monkeypatch.chdir(config.repo_root)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'refresh', *(['--all'] if all_workspaces else [])])
    with pytest.raises(SystemExit) as refused:
        main()
    assert refused.value.code == 1
    assert 'DAECORE_ALLOW_EMPTY_REBUILD' in capsys.readouterr().err
    assert read_pointer(config.index_path) == before
    monkeypatch.setenv('DAECORE_ALLOW_EMPTY_REBUILD', '1')
    with pytest.raises(SystemExit) as published:
        main()
    assert published.value.code == 0, capsys.readouterr().err
    after = read_pointer(config.index_path)
    assert after.generation == before.generation + 1
    with closing(connections.open_db_readonly(after.path, allow_wal=True)) as conn:
        assert not conn.execute('SELECT 1 FROM chunks WHERE memory_id IS NULL LIMIT 1').fetchone()


def test_a_first_build_stopped_after_one_file_survives_bare_refresh_and_resumes_with_all(tmp_path, monkeypatch, capsys):
    import sys

    from daecore.cli.entry import main

    config = _project(tmp_path)
    (config.repo_root / 'other.md').write_text('# Other\n\nAnother document follows the first one.')

    def stop(point):
        if point == 'ledger-file-committed':
            raise InterruptedError('stopped after the first file')

    with monkeypatch.context() as patch:
        patch.setattr(crashpoints, 'crashpoint', stop)
        with pytest.raises(InterruptedError, match='after the first file'):
            rebuild.rebuild_index(config, load_registry(), yield_to_manual_priority=True)
    candidate = generations.next_generation_candidate(config.index_path)
    with closing(connections.open_db_readonly(candidate, allow_wal=True)) as conn:
        original = state.read_build_manifest(conn).build_id
    monkeypatch.chdir(config.repo_root)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'refresh'])
    with pytest.raises(SystemExit) as bare:
        main()
    assert bare.value.code == 1
    assert 'daecore refresh --all' in capsys.readouterr().err
    assert read_pointer(config.index_path) is None
    with closing(connections.open_db_readonly(candidate, allow_wal=True)) as conn:
        assert state.read_build_manifest(conn).build_id == original
    monkeypatch.setattr(sys, 'argv', ['daecore', 'refresh', '--all'])
    with pytest.raises(SystemExit) as whole:
        main()
    assert whole.value.code == 0
    assert 'kept aside' not in capsys.readouterr().err
    with closing(connections.open_db_readonly(read_pointer(config.index_path).path, allow_wal=True)) as conn:
        assert state.read_ledger_handoff(conn).resumed
        assert conn.execute('SELECT count(DISTINCT source_path) FROM chunks').fetchone()[0] == 2


def test_a_refresh_preview_counts_what_a_stopped_build_already_holds(tmp_path, monkeypatch):
    from daecore.retrieval.rebuild_preflight import inspect_rebuild

    config = _project(tmp_path)
    (config.repo_root / 'other.md').write_text('# Other\n\nAnother document follows the first one.')

    def stop(point):
        if point == 'ledger-file-committed':
            raise InterruptedError('stopped after the first file')

    assert inspect_rebuild(config).candidate_name is None
    with monkeypatch.context() as patch:
        patch.setattr(crashpoints, 'crashpoint', stop)
        with pytest.raises(InterruptedError, match='after the first file'):
            rebuild.rebuild_index(config, load_registry())
    preview = inspect_rebuild(config)
    assert preview.candidate_name == generations.next_generation_candidate(config.index_path).name
    assert (preview.candidate_chunks, preview.candidate_vectors) == (1, 1)
    assert preview.candidate_top_sources == (('guide.md', 1),)
    assert (preview.served_chunks, preview.inspection_error) == (None, None)


@pytest.mark.parametrize('registrations', ['none', 'disabled'])
@pytest.mark.parametrize('cold', [False, True], ids=['warm', 'cold'])
def test_a_full_repair_with_no_enabled_workspace_preserves_its_document_index(tmp_path, monkeypatch, cold, registrations):
    from daecore.retrieval.build.loss_checks import EmptyRebuildError

    config = _project(tmp_path)
    rebuild.rebuild_index(config, load_registry())
    before = read_pointer(config.index_path)
    registry = load_registry()
    entries = () if registrations == 'none' else (replace(registry.get('ws-a'), disabled=True),)
    save_registry(replace(registry, workspaces=entries))
    sync_authority_with_registry()
    monkeypatch.setenv('DAECORE_ALLOW_EMPTY_REBUILD', '1')
    with pytest.raises(EmptyRebuildError, match='may contain documents' if not entries else 'daecore enable'):
        rebuild.rebuild_index(load_config(), load_registry(), cold=cold)
    assert read_pointer(config.index_path) == before
    with closing(connections.open_db_readonly(before.path, allow_wal=True)) as conn:
        assert conn.execute("SELECT 1 FROM chunks WHERE workspace_id='ws-a' AND memory_id IS NULL").fetchone()
