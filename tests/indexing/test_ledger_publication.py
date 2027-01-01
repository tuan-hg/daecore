"""Publishing a sealed ledger candidate through the real generation switch."""
from __future__ import annotations

from contextlib import closing
from datetime import timedelta

import pytest

from daecore.memory.projection_outbox import (
    IndexQueryWithdrawalJournal,
    enqueue_query_result_withdrawals,
)
from daecore.retrieval.build import candidate_seal, global_build, state
from daecore.retrieval.build.candidate import CandidateCompatibility
from daecore.retrieval.build.candidate_start import CannotContinue
from daecore.retrieval.build.ledger_publication import (
    CannotPublish,
    can_adopt,
    complete_ledger_publication,
    publish_ledger_candidate,
)
from daecore.retrieval.build.loss_checks import EmptyRebuildError, LossNotProven
from daecore.retrieval.build.state import BuildStateIntegrityError
from daecore.storage.index import connections, file_ledger
from daecore.storage.index.generations.publication import IndexIntegrityError
from tests._helpers.held_files import held_open
from tests.indexing.test_ledger_candidate import (
    _NOW,
    _assess_current,
    _build_id,
    _change_policy,
    _forced_fresh,
    _handoff,
    _note,
    _passage_ids,
    _Stopped,
    _stopped,
    _unlistable,
    _Workspaces,
)

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


def _publish(workspaces: _Workspaces, *, built: str | None = None, quiet=(), candidate=None, **options) -> dict:
    return publish_ledger_candidate(workspaces.config, candidate_path=candidate or workspaces.target,
                                    target_encryption_key=None, now=_NOW, built=built, watched_quiet=quiet, **options)


def _served(workspaces: _Workspaces):
    return global_build.resolve_rebuild_source(workspaces.config.index_path)[0]


def test_the_refresh_receipt_identifies_a_handoff_that_failed_after_publication(tmp_path):
    from daecore.retrieval.build.results import PublicationStatus, publication_result

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    _, build = workspaces.candidate('ws-a')

    def fail_handoff(_basis, _outcomes):
        raise OSError('cannot finish recording workspace availability')

    receipt = _publish(workspaces, built=build['build_id'], after_switch=fail_handoff)
    status = PublicationStatus.from_result(publication_result(build, **receipt))
    assert status.serving_incomplete and 'workspace availability' in status.incomplete


@pytest.mark.parametrize('withheld', [False, True], ids=['switched', 'withheld'])
def test_ledger_switch_receipt_composes_with_the_candidates_build_facts(tmp_path, withheld):
    from daecore.retrieval.build.results import publication_result

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    before = _served(workspaces)
    _, build = workspaces.candidate('ws-a')
    if withheld:
        workspaces.add('ws-b', {'b.md': _note('b.md')})
    switch = _publish(workspaces, built=build['build_id'])

    combined = publication_result(build, **switch)

    assert combined['chunk_count'] == 1
    assert combined['workspace_chunks'] == {'ws-a': 1}
    assert combined['memory_projection_degraded'] is False
    assert combined == {**build, **switch, 'skipped': [], 'unavailable_workspaces': {}}
    if withheld:
        assert switch == {'publication_incomplete': 'config-revision-advanced'}
        assert _served(workspaces) == before
    else:
        assert switch == {'generation': 2, 'owed': ['ws-a'], 'dropped': []}
        assert _served(workspaces) == workspaces.target


def test_a_ledger_publication_reports_the_unavailable_workspace_even_when_its_passages_are_carried(tmp_path):
    from daecore.retrieval.build.results import publication_result

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})
    prepared = (workspaces.workspace('ws-a'), workspaces.workspace('ws-b'))
    workspaces.roots['ws-b'].rename(tmp_path / 'away')
    _, build = workspaces.candidate(prepared=prepared)
    switch = _publish(workspaces, built=build['build_id'])

    combined = publication_result(build, **switch)

    assert _served(workspaces) == workspaces.target
    assert combined['workspace_chunks'] == {'ws-a': 1, 'ws-b': 1}
    assert combined['skipped'] == []
    assert combined['unavailable_workspaces'] == {'ws-b': 'unavailable'}


def test_a_partial_policy_publishes_and_keeps_its_workspace_available(tmp_path):
    from daecore.retrieval.build.results import publication_result

    workspaces = _Workspaces(tmp_path, {'ws-a': {'private/a.md': _note('a.md')}})
    # Start with the predecessor caught up. The new generation owes a look after publication.
    from daecore.retrieval import sweep

    workspace = workspaces.workspace('ws-a')
    with closing(connections.open_db(_served(workspaces))) as conn:
        assert sweep.sweep_workspace(conn, workspace.rules, workspace.survey, now=_NOW).complete
    requested, covered, _ = _owes(_served(workspaces), 'ws-a')
    assert requested == covered
    _change_policy('ws-a')
    with _unlistable(workspaces.roots['ws-a'] / 'docs' / 'private'):
        _, build = workspaces.candidate('ws-a')
    switch = _publish(workspaces, built=build['build_id'])

    combined = publication_result(build, **switch)

    assert _served(workspaces) == workspaces.target
    assert combined['skipped'] == []
    assert combined['unavailable_workspaces'] == {}
    assert combined['owed'] == ['ws-a']


def test_publication_withholds_a_sealed_candidate_after_registration_changes(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    predecessor = _served(workspaces)
    workspaces.candidate('ws-a')
    workspaces.add('ws-b', {'b.md': _note('b.md')})

    published = _publish(workspaces)

    assert published.get('publication_incomplete') == 'config-revision-advanced'
    assert _served(workspaces) == predecessor
    assert workspaces.target.is_file()


@pytest.mark.parametrize('root_source', ['authority', 'source payload'])
def test_a_sealed_candidate_is_withheld_after_a_workspace_declaration_changes(tmp_path, root_source):
    import json

    from daecore.config import config_from_source_payload
    from daecore.paths import home
    from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    predecessor = _served(workspaces)
    root = workspaces.config
    authority = root.config_path
    original = authority.read_bytes()
    if root_source == 'source payload':
        root = config_from_source_payload({'sources': [{'name': 'docs', 'path': 'docs'}]}, repo_root=root.repo_root)
        assert root.authority_geometry_hash is None
    # The workspace resolves after the root. Restoring the original declaration after the seal makes even
    # the authority-backed root current again. Only the policy the workspace built under is stale.
    sync_authority_with_registry({'ws-a': docs_source_stanza('ws-a', files=('*.md',))})
    workspaces.candidate('ws-a', root_config=root)
    authority.write_bytes(original)

    published = _publish(workspaces)

    assert published.get('publication_incomplete') == 'config-revision-advanced'
    assert _served(workspaces) == predecessor
    events = (json.loads(line) for line in (home() / 'reindex_events.jsonl').read_text(encoding='utf-8').splitlines())
    assert [event['scope'] for event in events if event['kind'] == 'config_publication_withheld'] == ['ws-a']


def test_a_registry_revision_rejects_a_stopped_candidate_and_a_new_build_publishes(tmp_path, monkeypatch):
    from dataclasses import replace

    from daecore.retrieval.build.candidate import CandidateCompatibility
    from daecore.workspace.registry import load_registry
    from daecore.workspace.registry_changes import replace_workspace_if_current

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    predecessor = _served(workspaces)
    stopped_id = _build_id(_stopped(workspaces, monkeypatch, 'ws-a'))
    assert _assess_current(workspaces, 'ws-a') is CandidateCompatibility.EXACT

    # A later availability revision changes the build's registry evidence while keeping the same files and policy.
    entry = load_registry().get('ws-a')
    assert replace_workspace_if_current(entry, replace(entry, availability_revision=entry.availability_revision + 1))
    assert _assess_current(workspaces, 'ws-a') is CandidateCompatibility.REJECT
    assert _served(workspaces) == predecessor

    _, result = workspaces.candidate('ws-a')
    assert result['build_id'] != stopped_id
    published = _publish(workspaces, built=result['build_id'])
    assert 'generation' in published
    assert _served(workspaces) == workspaces.target


@pytest.mark.parametrize('when', ['before publication', 'during validation'])
def test_publication_refuses_after_the_sealed_models_bytes_change(tmp_path, when):
    from daecore.inference import passage_geometry
    from daecore.retrieval.build import identity

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    predecessor = _served(workspaces)
    workspaces.candidate('ws-a')
    bundle = passage_geometry.resolve_staged_embedder_bundle(workspaces.config.embedder_model)

    def change_bytes(_candidate):
        (bundle / 'model.onnx').write_bytes(b'different model contents')

    options = {}
    if when == 'before publication':
        change_bytes(workspaces.target)
    else:
        options['precommit_validator'] = change_bytes
    with pytest.raises(identity.BuildIdentityError, match='semantic inputs changed'):
        _publish(workspaces, **options)

    assert _served(workspaces) == predecessor


def test_a_later_publication_rechecks_the_geometry_a_sealed_candidate_used(tmp_path, monkeypatch):
    from daecore.inference import passage_geometry
    from daecore.retrieval.build import identity
    from tests._helpers.chunk_geometry import character_geometry

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    predecessor = _served(workspaces)
    workspaces.candidate('ws-a')
    monkeypatch.setattr(passage_geometry, 'passage_geometry_for_config', lambda *args, **kwargs: character_geometry(limit=512))

    with pytest.raises(identity.BuildIdentityError, match='semantic inputs changed'):
        _publish(workspaces)

    assert _served(workspaces) == predecessor


def test_publication_rechecks_workspace_availability_after_the_caller_accepts(tmp_path):
    from dataclasses import replace

    from daecore.workspace.registry import load_registry
    from daecore.workspace.registry_changes import replace_workspace_if_current

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    predecessor = _served(workspaces)
    _, result = workspaces.candidate('ws-a')

    def accept(_candidate):
        entry = load_registry().get('ws-a')
        assert replace_workspace_if_current(entry, replace(entry, availability='catchup',
                                                          availability_revision=entry.availability_revision + 1))

    published = _publish(workspaces, built=result['build_id'], precommit_validator=accept)

    assert published.get('publication_incomplete') == 'workspace-availability-changed'
    assert _served(workspaces) == predecessor


def test_caller_can_veto_a_handed_over_candidate_and_publish_it_on_retry(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    predecessor = _served(workspaces)
    _, result = workspaces.candidate('ws-a')
    veto = ValueError('caller withheld the switch')

    def validate(path):
        assert path == workspaces.target
        assert _handoff(path).phase == 'handed_over'
        assert _served(workspaces) == predecessor
        raise veto

    with pytest.raises(ValueError) as stopped:
        _publish(workspaces, built=result['build_id'], precommit_validator=validate)
    assert stopped.value is veto
    assert _served(workspaces) == predecessor

    _publish(workspaces)
    assert _served(workspaces) == workspaces.target


def _owes(path, workspace_id: str) -> tuple[int, int, str | None]:
    with closing(connections.open_db(path)) as conn:
        record = file_ledger.read_workspace(conn, workspace_id)
    return record.sweep_requested, record.sweep_covered, record.sweep_owed_reason


def _stop_at(monkeypatch, name: str) -> None:
    from daecore.testing import crashpoints

    def call(boundary):
        if boundary == name:
            raise _Stopped

    monkeypatch.setattr(crashpoints, 'crashpoint', call)


@pytest.mark.parametrize('start', ['copy', 'fresh', 'cold'])
def test_a_published_candidate_is_served_and_its_publication_complete(tmp_path, start):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'b.md': _note('b.md')}})
    if start == 'fresh':
        _forced_fresh(workspaces)
    candidate, result = workspaces.candidate('ws-a', cold=start == 'cold')

    published = _publish(workspaces, built=result['build_id'], quiet={'ws-a'})

    served = _served(workspaces)
    assert (served.name, published['owed'], published['dropped']) == (workspaces.target.name, [], [])
    assert _passage_ids(served, 'ws-a') == _passage_ids(candidate, 'ws-a')
    assert _handoff(served).phase == 'complete'
    with closing(connections.open_db(served)) as conn:
        assert candidate_seal.read_finalized_build_receipt(conn) is None
    assert complete_ledger_publication(workspaces.config) is False


@pytest.mark.parametrize(('sealed', 'reads'), [('now', 1), ('earlier', 2)])
def test_a_build_reads_all_its_stored_data_once_and_a_candidate_that_waited_is_proved_again(
        tmp_path, monkeypatch, sealed, reads):
    """That read takes as long as the whole index is large, so a run that seals and publishes does not repeat it."""
    from daecore.storage.index import payloads

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    read, full_read = [], payloads.verify_payloads
    monkeypatch.setattr(payloads, 'verify_payloads', lambda conn: read.append(conn) or full_read(conn))
    _, result = workspaces.candidate('ws-a')
    _publish(workspaces, built=result['build_id'] if sealed == 'now' else None)
    assert _served(workspaces) == workspaces.target
    assert len(read) == reads


def test_a_candidate_damaged_after_its_seal_is_neither_served_nor_continued(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    predecessor = _served(workspaces)
    _, result = workspaces.candidate('ws-a')
    with closing(connections.open_db(workspaces.target)) as conn:
        conn.execute('UPDATE lexical_pages SET length=length+1')
        conn.commit()

    with pytest.raises(IndexIntegrityError, match='keyword page length'):
        _publish(workspaces, built=result['build_id'])

    assert _served(workspaces) == predecessor
    assert _assess_current(workspaces, 'ws-a') is CandidateCompatibility.REJECT


@pytest.mark.parametrize('case, owed', [
    ('nothing watched', ['ws-a', 'ws-b']),
    ('one workspace watched quiet', ['ws-b']),
    ('sealed by an earlier run', ['ws-a', 'ws-b']),
], ids=['nothing watched', 'one workspace watched quiet', 'sealed by an earlier run'])
def test_a_publication_owes_a_sweep_in_each_workspace_it_cannot_vouch_for(tmp_path, case, owed):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})
    _candidate, result = workspaces.candidate('ws-a', 'ws-b')
    built = None if case == 'sealed by an earlier run' else result['build_id']
    quiet = () if case == 'nothing watched' else ({'ws-a'} if case == 'one workspace watched quiet'
                                                   else {'ws-a', 'ws-b'})

    published = _publish(workspaces, built=built, quiet=quiet)

    assert published['owed'] == owed
    served = _served(workspaces)
    for workspace_id in ('ws-a', 'ws-b'):
        requested, covered, reason = _owes(served, workspace_id)
        assert (requested > covered, reason) == ((True, 'changes the build may not have seen') if workspace_id in owed
                                                 else (False, None))


def test_a_resumed_build_owes_every_workspace_a_sweep_however_quiet(tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    _stopped(workspaces, monkeypatch, 'ws-a')
    _candidate, result = workspaces.resume('ws-a')

    assert _publish(workspaces, built=result['build_id'], quiet={'ws-a'})['owed'] == ['ws-a']


def test_a_file_created_after_the_build_compared_its_folder_is_queued_once_published(tmp_path, monkeypatch):
    from daecore.retrieval.build import vectors

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    real = vectors.embed_missing_vectors

    def embed_missing_vectors(conn, *args, **kwargs):
        # After the last look at the folders, with no daemon watching them.
        workspaces.write('ws-a', 'late.md', _note('late.md'))
        return real(conn, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(vectors, 'embed_missing_vectors', embed_missing_vectors)
        _candidate, result = workspaces.candidate('ws-a')

    _publish(workspaces, built=result['build_id'])

    served = _served(workspaces)
    assert not _passage_ids(served, 'ws-a', 'docs/late.md')
    requested, covered, _reason = _owes(served, 'ws-a')
    assert requested > covered


def test_a_publication_stopped_before_the_switch_leaves_the_predecessor_served_until_it_is_retried(
        tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    predecessor = _served(workspaces)
    _candidate, result = workspaces.candidate('ws-a')
    with monkeypatch.context() as patch:
        _stop_at(patch, 'ledger-publication-handed-over')
        with pytest.raises(_Stopped):
            _publish(workspaces, built=result['build_id'])
    assert _served(workspaces) == predecessor
    assert _handoff(workspaces.target).phase == 'handed_over'
    owed_once = _owes(workspaces.target, 'ws-a')

    # The retry is a later run: it owes every workspace, but a sweep already owed is not requested twice.
    assert _publish(workspaces)['owed'] == []

    assert _served(workspaces).name == workspaces.target.name
    assert _owes(workspaces.target, 'ws-a') == owed_once


def _withdrawals(path) -> int:
    with closing(connections.open_db_readonly(path, allow_wal=True)) as conn:
        return conn.execute('SELECT count(*) FROM payload_withdrawals').fetchone()[0]


def _clean_shared_storage(workspaces: _Workspaces) -> None:
    """Run enough of the service's cleanup passes to reach every index."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from daecore.storage.index.shared_generations import collect_shared_storage

    base = workspaces.config.index_path
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        results = [result for _ in range(6) for result in collect_shared_storage(base, seconds=30)]
    assert not [result for result in results if result.status == 'failed']


def test_storage_cleanup_leaves_a_finished_candidate_to_its_builder_until_it_is_published(tmp_path, monkeypatch):
    """The service cleans while a refresh runs. Opening the candidate between its build and its check
    would leave write-log data there, and the refresh would refuse the index it had just built."""
    from daecore.storage import database
    from daecore.testing import crashpoints

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'b.md': _note('b.md')}})
    _candidate, result = workspaces.candidate('ws-a')
    waiting = _withdrawals(workspaces.target)
    assert waiting
    opened = []
    real_open, real_crashpoint = database.open_encrypted_db, crashpoints.crashpoint

    def clean_before_the_check(name, *args, **options):
        if name == 'ledger-publication-handed-over':
            with monkeypatch.context() as patch:
                patch.setattr(database, 'open_encrypted_db',
                              lambda path, *rest, **how: opened.append(path.name) or real_open(path, *rest, **how))
                _clean_shared_storage(workspaces)
            assert opened and workspaces.target.name not in opened
            assert _withdrawals(workspaces.target) == waiting
        return real_crashpoint(name, *args, **options)

    monkeypatch.setattr(crashpoints, 'crashpoint', clean_before_the_check)
    _publish(workspaces, built=result['build_id'])

    assert _served(workspaces) == workspaces.target and opened
    _clean_shared_storage(workspaces)
    assert not _withdrawals(workspaces.target)


def test_storage_cleanup_releases_what_a_deleted_candidate_held(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    workspaces.candidate('ws-a')
    with closing(connections.open_db_readonly(workspaces.target, allow_wal=True)) as conn:
        held = conn.payloads.root.identity

    def still_held() -> bool:
        with closing(connections.open_db_readonly(_served(workspaces), allow_wal=True)) as conn:
            return conn.payloads.catalog.root_retired(held) is not None

    _clean_shared_storage(workspaces)
    assert still_held()
    for suffix in ('-wal', '-shm', ''):
        workspaces.target.with_name(workspaces.target.name + suffix).unlink(missing_ok=True)
    _clean_shared_storage(workspaces)
    assert not still_held()


def test_a_publication_stopped_inside_its_handoff_leaves_the_candidate_as_sealed(tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    _candidate, result = workspaces.candidate('ws-a')
    sealed = _owes(workspaces.target, 'ws-a')
    with monkeypatch.context() as patch:
        def stop(_conn):
            raise _Stopped

        patch.setattr(state, 'record_ledger_handed_over', stop)
        with pytest.raises(_Stopped):
            _publish(workspaces, built=result['build_id'])
    assert (_handoff(workspaces.target).phase, _owes(workspaces.target, 'ws-a')) == ('sealed', sealed)

    _publish(workspaces)

    assert _served(workspaces).name == workspaces.target.name


def test_a_publication_stopped_after_the_switch_is_completed_by_recovery(tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    _candidate, result = workspaces.candidate('ws-a')
    with monkeypatch.context() as patch:
        _stop_at(patch, 'ledger-publication-switched')
        with pytest.raises(_Stopped):
            _publish(workspaces, built=result['build_id'])
    served = _served(workspaces)
    assert served.name == workspaces.target.name and _handoff(served).phase == 'handed_over'
    # The debt was written before the switch, so the served ledger already owes it.
    requested, covered, _reason = _owes(served, 'ws-a')
    assert requested > covered
    # Served already, it is not published over itself: its publication is completed instead.
    with pytest.raises(CannotPublish):
        _publish(workspaces)

    assert complete_ledger_publication(workspaces.config) is True

    assert _handoff(served).phase == 'complete'
    assert complete_ledger_publication(workspaces.config) is False
    with pytest.raises(ValueError, match='only a sealed ledger candidate is published'):
        _publish(workspaces)


@pytest.mark.parametrize('phase', ['sealed', 'unreadable', 'missing'])
def test_a_served_generation_whose_handoff_did_not_finish_is_not_taken_for_a_complete_one(tmp_path, monkeypatch,
                                                                                           phase):
    from daecore.storage.index.generations import publication

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    workspaces.candidate('ws-a')
    # Switched to without the publisher's handoff, with a handoff no one can read, or with none left while its
    # receipt still binds one.
    publication.commit_generation(workspaces.config.index_path, workspaces.target)
    damage = {'unreadable': "UPDATE build_handoff SET dropped_json = 'not json'",
              'missing': 'DELETE FROM build_handoff'}.get(phase)
    if damage is not None:
        with closing(connections.open_db(workspaces.target)) as conn:
            conn.execute(damage)
            conn.commit()

    with pytest.raises(BuildStateIntegrityError):
        complete_ledger_publication(workspaces.config)


def test_a_candidate_built_from_a_generation_no_longer_served_is_set_aside(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    earlier, _result = workspaces.candidate('ws-a')
    global_build.discard_generation(workspaces.target)
    _later, result = workspaces.candidate('ws-a')
    _publish(workspaces, built=result['build_id'])
    served = _served(workspaces)

    with pytest.raises(CannotPublish):
        _publish(workspaces, candidate=earlier)

    assert _served(workspaces) == served
    assert _handoff(earlier).phase == 'sealed'


def test_a_candidate_that_dropped_what_it_could_not_see_needs_the_operators_leave_again(tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})
    predecessor = _served(workspaces)
    monkeypatch.setenv('DAECORE_ALLOW_EMPTY_REBUILD', '1')
    workspaces.candidate('ws-a', cold=True)
    monkeypatch.delenv('DAECORE_ALLOW_EMPTY_REBUILD')

    with pytest.raises(LossNotProven, match='ws-b'):
        _publish(workspaces)
    assert _served(workspaces) == predecessor

    monkeypatch.setenv('DAECORE_ALLOW_EMPTY_REBUILD', '1')
    published = _publish(workspaces)

    assert published['dropped'] == ['ws-b (not in this build)']
    assert not _passage_ids(_served(workspaces), 'ws-b')


@pytest.mark.parametrize('allowed', [False, True], ids=['refused', 'allowed by the operator'])
def test_a_candidate_holding_nothing_does_not_replace_an_index_that_holds_passages(tmp_path, monkeypatch, allowed):
    from tests._authority_fixtures import sync_authority_with_registry

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    # Found by discovery, not declared: a declared source that suddenly matches nothing keeps its passages.
    sync_authority_with_registry({})
    workspaces.full_build()
    predecessor = _served(workspaces)
    (workspaces.roots['ws-a'] / 'docs' / 'a.md').unlink()
    candidate, _result = workspaces.candidate('ws-a')
    assert not _passage_ids(candidate, 'ws-a')
    if not allowed:
        with pytest.raises(EmptyRebuildError):
            _publish(workspaces)
        assert _served(workspaces) == predecessor
        return
    monkeypatch.setenv('DAECORE_ALLOW_EMPTY_REBUILD', '1')

    _publish(workspaces)

    assert _served(workspaces).name == workspaces.target.name


def test_a_candidate_whose_only_file_was_left_out_replaces_the_passages_it_held(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    workspaces.write('ws-a', 'a.md', b'')
    candidate, _result = workspaces.candidate('ws-a')
    assert not _passage_ids(candidate, 'ws-a')

    _publish(workspaces)

    assert _served(workspaces).name == workspaces.target.name


def test_an_empty_start_journals_what_the_switch_withdraws_and_carries_what_is_pending(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {name: _note(name) for name in ('a.md', 'b.md', 'c.md')}})
    predecessor = _served(workspaces)
    gone = _passage_ids(predecessor, 'ws-a', 'docs/b.md')
    # A withdrawal the served generation journaled earlier and the memory service has not taken yet.
    pending = sorted(_passage_ids(predecessor, 'ws-a', 'docs/c.md'))
    with closing(connections.open_db(predecessor)) as conn:
        enqueue_query_result_withdrawals(conn, pending)
        conn.commit()
    (workspaces.roots['ws-a'] / 'docs' / 'b.md').unlink()
    _forced_fresh(workspaces)
    candidate, _result = workspaces.candidate('ws-a')
    assert gone and not IndexQueryWithdrawalJournal(candidate).pending()

    _publish(workspaces)

    journaled = {result_id for item in IndexQueryWithdrawalJournal(_served(workspaces)).pending()
                 for result_id in item.result_ids}
    assert gone | set(pending) <= journaled
    assert not journaled & _passage_ids(_served(workspaces), 'ws-a') - set(pending)


def _served_takes(workspaces, change: str) -> None:
    """What the served generation takes in while a build is stopped or its sealed candidate waits."""
    from dataclasses import replace

    from daecore.retrieval import file_ingest, sweep

    workspace = workspaces.workspace('ws-a')
    path = workspaces.roots['ws-a'] / 'docs' / 'a.md'
    source = workspace.rules.sources['docs']
    with closing(connections.open_db(_served(workspaces))) as conn:
        if change == 'a sweep that finds nothing':
            assert not sweep.sweep_workspace(conn, workspace.rules, workspace.survey, now=_NOW).due
        elif change == 'an edit it read':
            workspaces.write('ws-a', 'a.md', _note('a.md') + b'edited while the build waited')
            assert file_ingest.ingest_file(workspace.config, source, path, conn=conn, embed=workspaces.embed,
                                           now=_NOW).action == 'indexed'
        elif change == 'a file waiting for a read':
            file_ledger.mark(conn, 'ws-a', {'docs/a.md': 'read'}, '2026-11-25T12:00:00Z')
        elif change == 'a read that failed':
            # Its file held open: only the failed read's record and its retry time change.
            with held_open(path):
                assert file_ingest.ingest_file(workspace.config, source, path, conn=conn, embed=workspaces.embed,
                                               now=_NOW).action == 'attempt'
        elif change == 'a policy pass owed':
            file_ledger.write_workspace(conn, replace(file_ledger.read_workspace(conn, 'ws-a'),
                                                      policy_owed=workspace.policy.policy_hash))
        else:
            # As a memory saved meanwhile is projected into it.
            conn.execute("UPDATE daecore_meta SET value=value+1 WHERE key='search_revision'")
        conn.commit()


def _settle_served(workspaces, workspace_id='ws-a') -> None:
    """Bring the served generation's rows up to the files, as its daemon would, so its next sweep finds nothing."""
    from daecore.retrieval import due_files, sweep
    from daecore.retrieval.due_files import Reading

    workspace = workspaces.workspace(workspace_id)
    with closing(connections.open_db(_served(workspaces))) as conn:
        while sweep.sweep_workspace(conn, workspace.rules, workspace.survey, now=_NOW).due:
            due_files.drain(conn, workspace.rules, workspace.ignore_rules(),
                            Reading(workspace.config, workspaces.embed, _NOW))


_GAP_CHANGES = ['a sweep that finds nothing', 'an edit it read', 'a file waiting for a read', 'a read that failed',
                'a policy pass owed', 'a memory projected']


@pytest.mark.parametrize('ending', ['stopped', 'sealed'])
@pytest.mark.parametrize('change', ['request', 'ordinary sweep', 'retry'])
def test_a_scoped_build_cannot_lose_its_neighbors_work(tmp_path, monkeypatch, ending, change):
    from daecore.retrieval import file_ingest, sweep

    work = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})
    before = _served(work)
    neighbor = work.workspace('ws-b')
    source = neighbor.rules.sources['docs']
    path = neighbor.root / 'docs' / 'b.md'

    def failed_read(now):
        with closing(connections.open_db(before)) as conn, held_open(path):
            result = file_ingest.ingest_file(neighbor.config, source, path, conn=conn, embed=work.embed, now=now)
            assert result.action == 'attempt'
            return result.row

    if change == 'retry':
        first = failed_read(_NOW)
    elif change == 'ordinary sweep':
        _settle_served(work, 'ws-b')
    if ending == 'stopped':
        _stopped(work, monkeypatch, 'ws-a', scope='ws-a')
    else:
        work.candidate('ws-a', scope='ws-a')
    if change == 'request':
        with closing(connections.open_db(before)) as conn:
            sweep.owe_sweep(conn, 'ws-b', 'events lost', _NOW)
    elif change == 'ordinary sweep':
        with closing(connections.open_db(before)) as conn:
            found = sweep.sweep_workspace(conn, neighbor.rules, neighbor.survey, now=_NOW + timedelta(minutes=1))
            assert found.complete and not found.due
    else:
        later = failed_read(_NOW + timedelta(minutes=15))
        assert later.attempt_count == first.attempt_count + 1
        assert later.next_attempt_at > first.next_attempt_at
    with closing(connections.open_db(before)) as conn:
        row = file_ledger.read_file(conn, 'ws-b', 'docs/b.md')
        record = file_ledger.read_workspace(conn, 'ws-b')
        with closing(connections.open_db(work.target)) as target:
            assert not can_adopt(target, conn, finalized=ending == 'sealed')
    if ending == 'stopped':
        with pytest.raises(CannotContinue, match='while the build was stopped'):
            work.resume('ws-a', scope='ws-a')
    else:
        with pytest.raises(CannotPublish, match='changed since the candidate was built'):
            _publish(work)
    assert _served(work) == before
    work.candidate('ws-a', scope='ws-a')
    _publish(work)
    with closing(connections.open_db(_served(work))) as conn:
        assert file_ledger.read_file(conn, 'ws-b', 'docs/b.md') == row
        assert file_ledger.read_workspace(conn, 'ws-b') == record


@pytest.mark.parametrize('change', _GAP_CHANGES)
def test_a_sealed_candidate_is_set_aside_when_the_served_index_took_in_changes_while_it_waited(tmp_path, change):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    _settle_served(workspaces)
    workspaces.candidate('ws-a')
    _served_takes(workspaces, change)
    predecessor = _served(workspaces)

    if change == 'a sweep that finds nothing':
        assert _publish(workspaces)['owed'] == ['ws-a']
        return
    with pytest.raises(CannotPublish, match='changed since the candidate was built'):
        _publish(workspaces)
    assert _served(workspaces) == predecessor


@pytest.mark.parametrize('change', _GAP_CHANGES)
def test_a_stopped_build_starts_new_when_the_served_index_took_in_changes_to_files_while_it_was_stopped(
        tmp_path, monkeypatch, change):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    _settle_served(workspaces)
    _stopped(workspaces, monkeypatch, 'ws-a')
    _served_takes(workspaces, change)

    if change in ('a sweep that finds nothing', 'a memory projected'):
        # Nothing about the files changed, and the continued run projects the memories itself.
        _candidate, result = workspaces.resume('ws-a')
        assert _publish(workspaces, built=result['build_id'], quiet={'ws-a'})['owed'] == ['ws-a']
        return
    with pytest.raises(CannotContinue, match='while the build was stopped'):
        workspaces.resume('ws-a')


@pytest.mark.parametrize('ending', ['sealed', 'stopped'])
def test_a_file_marked_again_while_it_waits_sets_the_candidate_aside(tmp_path, monkeypatch, ending):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    _settle_served(workspaces)

    def marked(at: str) -> None:
        with closing(connections.open_db(_served(workspaces))) as conn:
            file_ledger.mark(conn, 'ws-a', {'docs/a.md': 'read'}, at)
            conn.commit()

    # The build forks while the file waits for a read, and takes that read itself.
    marked('2026-11-25T12:00:00Z')
    if ending == 'sealed':
        workspaces.candidate('ws-a')
    else:
        _stopped(workspaces, monkeypatch, 'ws-a')
    # An edit that kept the file's size, time and identity reaches only the served generation, as a second mark.
    marked('2026-11-25T12:00:01Z')
    predecessor = _served(workspaces)

    if ending == 'sealed':
        with pytest.raises(CannotPublish, match='changed since the candidate was built'):
            _publish(workspaces)
    else:
        with pytest.raises(CannotContinue, match='while the build was stopped'):
            workspaces.resume('ws-a')
    assert _served(workspaces) == predecessor
