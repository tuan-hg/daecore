"""Automatic name-state recovery through real scans, canonical history and reads."""
import os
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import ANY

import pytest

from daecore.config import SourceConfig, load_authority, resolve_workspace_policy
from daecore.daemon_process.name_observation import observe_names
from daecore.memory import name_state
from daecore.memory.name_state import ABSENCE_SECONDS
from daecore.memory.store import MemoryStore
from daecore.operations.contract import Initiator
from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from daecore.retrieval.name_history import (
    current_name_support,
    read_names_upkeep,
    reconcile_name_history,
)
from daecore.storage.index.connections import open_db, open_db_readonly
from daecore.storage.index.metadata import get_meta, set_meta
from daecore.workspace.filesystem import root_identity
from daecore.workspace.registry import Registry, WorkspaceEntry, load_registry, save_registry
from tests._authority_fixtures import write_authority
from tests._helpers.name_rounds import histories
from tests.retrieval._workspace_manifest_support import persist_workspace_manifest

pytest_plugins = ('tests.daemon.test_name_observation',)
NOW = datetime(2026, 10, 20, tzinfo=UTC)


@pytest.fixture
def prepared_workspace(installed_workspace):
    config, home, entry = installed_workspace
    # The producer fixture intentionally omits admission identity. The real
    # read path requires the root identity that workspace publication records.
    entry = replace(entry, root_identity=root_identity(config.repo_root))
    save_registry(Registry((entry,)))
    return config, home, entry


def round_events(home, kind):
    """The daemon's records of one kind, oldest first."""
    import json

    path = home / 'daemon_events.jsonl'
    lines = path.read_text(encoding='utf-8').splitlines() if path.exists() else ()
    return [event for event in map(json.loads, lines) if event['kind'] == kind]


def git_root(root):
    (root / '.git').mkdir(exist_ok=True)
    (root / '.git/HEAD').write_text('ref: refs/heads/main\n')
    (root / '.git/config').write_text('[core]\nignorecase = false\n')


def roundtrip(config, store, record, offset, *, incomplete=(), unchecked=None):
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
        registry = load_registry()
        scans = observe_names(config, boot_id='scan-boot', registry=registry,
                              clock=lambda: NOW.timestamp() + offset)
        assert {scan.workspace_id for scan in scans if not scan.complete} == set(incomplete)
        report = reconcile_name_history(store, config, scans, registry=registry, boot_id='scan-boot',
                                        unchecked=unchecked)
        assert report.published, report
    with store.database.query_snapshot() as reader:
        return [item.name for item in current_name_support(reader).missing(reader.get_record(record.id))]


@pytest.mark.parametrize('own_ignore', (False, True), ids=('plain-deletion-control', 'deleted-folder-ignore'))
def test_deleted_folder_should_report_its_missing_name(prepared_workspace, canonical_store_authority, own_ignore):
    config, _, entry = prepared_workspace
    root = Path(entry.root_path)
    git_root(root)
    folder = root / 'package'
    folder.mkdir()
    target = folder / 'source.py'
    target.write_text('old_name = True\n')
    if own_ignore:
        (folder / '.gitignore').write_text('*.cache\n')
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `old_name`.', now=NOW).record
        assert not roundtrip(config, store, record, 1)
        target.unlink()
        if own_ignore:
            (folder / '.gitignore').unlink()
        folder.rmdir()
        assert not roundtrip(config, store, record, 100)
        assert roundtrip(config, store, record, 100 + ABSENCE_SECONDS) == ['old_name']


@pytest.mark.parametrize('narrow', (False, True), ids=('broader-coverage', 'narrowed-coverage-control'))
def test_changed_coverage_must_distinguish_loss_from_gain(prepared_workspace, canonical_store_authority, narrow):
    config, _, entry = prepared_workspace
    root = Path(entry.root_path)
    git_root(root)
    (root / 'other').mkdir()
    (root / 'other/unrelated.py').write_text('unrelated_name = True\n')
    (root / '.gitignore').write_text('other/\n')
    target = root / 'code.py'
    target.write_text('old_name = True\n')
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `old_name`.', now=NOW).record
        assert not roundtrip(config, store, record, 1)
        if narrow:
            (root / '.gitignore').write_text('other/\ncode.py\n')
        else:
            target.write_text('new_name = True\n')
            (root / '.gitignore').write_text('!other/\n')
        assert not roundtrip(config, store, record, 100)
        actual = roundtrip(config, store, record, 100 + ABSENCE_SECONDS)
        assert actual == ([] if narrow else ['old_name'])


@pytest.mark.parametrize('preserve_timestamp', (False, True), ids=('changed-metadata-control', 'preserved-metadata'))
def test_a_returning_name_clears_the_warning(prepared_workspace, canonical_store_authority, preserve_timestamp):
    config, _, entry = prepared_workspace
    target = Path(entry.root_path) / 'code.py'
    target.write_text('old_name = True\n')
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `old_name`.', now=NOW).record
        assert not roundtrip(config, store, record, 1)
        target.write_text('new_name = True\n')
        assert not roundtrip(config, store, record, 100)
        assert roundtrip(config, store, record, 100 + ABSENCE_SECONDS) == ['old_name']
        saved = target.stat()
        target.write_text('old_name = True\n')
        if preserve_timestamp:
            os.utime(target, ns=(saved.st_atime_ns, saved.st_mtime_ns))
        assert 'old_name' in target.read_text()
        assert not roundtrip(config, store, record, 200 + ABSENCE_SECONDS)


def second_workspace(config, home, entry, tmp_path):
    """Register an unrelated second workspace beside the prepared one, and return its root."""
    from daecore.retrieval.workspace_resolution import ws_source_manifest_key

    other = tmp_path / 'other-project'
    (other / 'docs').mkdir(parents=True)
    (other / 'docs/guide.md').write_text('Unrelated project notes.')
    (other / 'unused').mkdir()
    (other / 'unused/file.py').write_text('unrelated_name = True\n')
    git_root(other)
    (other / '.gitignore').write_text('unused/\n')
    second = WorkspaceEntry(workspace_id='ws-other', display_name='Other', root_path=str(other),
                            root_identity=root_identity(other))
    save_registry(Registry((entry, second)))
    write_authority(home, workspace_ids=(entry.workspace_id, second.workspace_id))
    policy = resolve_workspace_policy(load_authority('ordinary'), second.workspace_id)
    other_index = persist_workspace_manifest(other, second.workspace_id,
        (SourceConfig(name='docs', path='docs', files=('*.md',)),), ignore_sha256=policy.policy_hash)
    key = ws_source_manifest_key(second.workspace_id)
    with closing(open_db(other_index)) as source, closing(open_db(config.index_path)) as target:
        set_meta(target, key, get_meta(source, key))
        target.commit()
    return other


@pytest.mark.parametrize('change_other', (False, True), ids=('two-workspace-control', 'unrelated-workspace-change'))
def test_other_workspace_cannot_permanently_poison_absence(prepared_workspace, canonical_store_authority, tmp_path, change_other):
    config, home, entry = prepared_workspace
    other = second_workspace(config, home, entry, tmp_path)
    code = config.repo_root / 'code.py'
    code.write_text('old_name = True\n')
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `old_name`.', now=NOW).record
        assert not roundtrip(config, store, record, 1)
        code.write_text('new_name = True\n')
        if change_other:
            (other / '.gitignore').write_text('!unused/\n')
        assert not roundtrip(config, store, record, 100)
        # A second day of complete scans cannot cure the mismatch either.
        roundtrip(config, store, record, 100 + ABSENCE_SECONDS)
        assert roundtrip(config, store, record, 100 + 2 * ABSENCE_SECONDS) == ['old_name']



def test_a_path_no_enabled_project_holds_is_set_aside_until_one_does(prepared_workspace, canonical_store_authority,
                                                                     tmp_path):
    config, home, entry = prepared_workspace
    (config.repo_root / 'local.py').write_text('local_name = True\n')
    guide = (tmp_path / 'other-project' / 'docs' / 'guide.md').as_posix()
    with closing(MemoryStore(config)) as store:
        record = store.remember(f'Read `{guide}` beside `local.py`.', now=NOW).record
        roundtrip(config, store, record, 1)
        # No check could find the guide, so it gets no row and counts nowhere, not even as never seen. It is
        # captured with the memory's other names all the same, so a round checks it once a project could hold it.
        stored = {target.reference.value: target.key for target in store.capture_name_targets().targets}
        assert set(stored) == {guide, 'local.py'}
        assert {key[2] for key in histories(store, (record.id,))} == {stored['local.py']}
        quiet = {'flagged_memories': 0, 'recently_missing': 0, 'awaiting_check': 0, 'inconclusive': 0,
                 'not_tracked': 0, 'out_of_view': 0, 'published_at': ANY}
        assert read_names_upkeep(store, config=config) == quiet
        second_workspace(config, home, entry, tmp_path)
        # Until the next round decides, the published result stands: the guide is still set aside.
        assert read_names_upkeep(store, config=config) == quiet
        roundtrip(config, store, record, 100)
        rows = next(rows for key, rows in histories(store, (record.id,)).items() if key[2] == stored[guide])
        assert rows['ws-other'].state == 'present'


def test_a_round_that_must_run_again_still_says_which_workspaces_it_could_not_check(
        prepared_workspace, canonical_store_authority, monkeypatch):

    from daecore.daemon_process import name_observation
    from daecore.memory.name_state import RoundReport
    from daecore.retrieval import name_history

    config, home, entry = prepared_workspace
    with closing(MemoryStore(config)):
        pass

    def registry_changed(*_args, unchecked, **_kwargs):
        unchecked.append((entry.workspace_id, 'registry_changed', None))
        return RoundReport(False)  # The round published nothing and asks to run again.

    monkeypatch.setattr(name_observation, 'observe_names', lambda *_args, **_kwargs: ())
    monkeypatch.setattr(name_history, 'reconcile_name_history', registry_changed)
    task = name_observation.name_observation_task(config)
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
        assert task() == 300.0
    # The round did not finish, and its one record says so and why it could not check the workspace.
    (recorded,) = round_events(home, 'code_references.round_unfinished')
    assert (recorded['reason'], recorded['unchecked']) == (
        'must_run_again', {entry.workspace_id: {'reason': 'registry_changed'}})
    assert round_events(home, 'code_references.round_checked') == []


def test_a_finished_round_records_what_it_did_with_every_name_it_observed(prepared_workspace,
                                                                          canonical_store_authority):
    from daecore.daemon_process import name_observation

    config, home, entry = prepared_workspace
    git_root(config.repo_root)
    (config.repo_root / 'code.py').write_text('old_name = True\n')
    with closing(MemoryStore(config)) as store:
        store.remember('Use `old_name` and `gone_name`.', now=NOW)
    task = name_observation.name_observation_task(config)
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
        assert task() is None
    (checked,) = round_events(home, 'code_references.round_checked')
    assert checked['workspaces'] == {entry.workspace_id: {'eligible': 2, 'concluded': 2}}
    assert checked['level'] == 'info' and 'unaccounted' not in checked and checked['stuck_unstable'] == {}
    assert round_events(home, 'code_references.round_unfinished') == []


def test_a_refused_publication_is_recorded_and_waits_for_the_next_hourly_check(
        prepared_workspace, canonical_store_authority, monkeypatch):
    from daecore.daemon_process import name_observation
    from daecore.memory.canonical.database import CanonicalDatabase

    config, home, _entry = prepared_workspace
    git_root(config.repo_root)
    (config.repo_root / 'code.py').write_text('old_name = True\n')
    with closing(MemoryStore(config)) as store:
        store.remember('Use `old_name`.', now=NOW)
    staged = CanonicalDatabase.name_staged_round

    def unexpected(reader, round_id):
        found = staged(reader, round_id)
        return found._replace(results=found.results | {('mem_' + 'f' * 64, 'f' * 64, 'f' * 64)})

    monkeypatch.setattr(CanonicalDatabase, 'name_staged_round', unexpected)
    task = name_observation.name_observation_task(config)
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
        # An immediate rerun would repeat a defect: the next try is the ordinary hourly one.
        assert task() is None
    (refused,) = round_events(home, 'code_references.round_unfinished')
    assert (refused['reason'], refused['missing'], refused['unexpected'], refused['level']) == (
        'unaccounted', 0, 1, 'warn')
    assert round_events(home, 'code_references.round_checked') == []
    with closing(MemoryStore(config)) as store:
        assert store.database.name_published_round() is None


def test_a_scan_that_began_before_the_latest_check_waits_for_the_clock(prepared_workspace, canonical_store_authority):
    """A clock set back: the project's new scan began before the check its rows record. The round leaves the
    project unchecked, so its rows keep their dates in order, and checks it again once the clock passes."""
    config, _, entry = prepared_workspace
    git_root(config.repo_root)
    code = config.repo_root / 'code.py'
    code.write_text('old_name = True\n')
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `old_name`.', now=NOW).record
        assert not roundtrip(config, store, record, 1000)
        code.write_text('new_name = True\n')
        unchecked = []
        assert not roundtrip(config, store, record, 500, unchecked=unchecked)
        assert unchecked == [(entry.workspace_id, 'clock_set_back', None)]
        ((row,),) = (rows.values() for rows in histories(store, (record.id,)).values())
        assert (row.state, row.checked_start) == ('present', NOW.timestamp() + 1000)
        assert not roundtrip(config, store, record, 2000)
        ((row,),) = (rows.values() for rows in histories(store, (record.id,)).values())
        assert (row.state, row.missing_since) == ('absent', NOW.timestamp() + 2000)


def test_a_round_that_ends_unfinished_says_why(prepared_workspace, canonical_store_authority, monkeypatch):
    import threading

    from daecore.daemon_process import name_observation

    config, home, _entry = prepared_workspace

    def attempt(**options):
        task = name_observation.name_observation_task(config, **options)
        with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'],
                             initiator=Initiator.SCHEDULER):
            return task()

    stopped = threading.Event()
    stopped.set()
    # A cancelled round tries again soon, and leaves the workspace's scans as they were.
    assert attempt(stop_event=stopped) == 300.0
    with closing(open_db_readonly(config.index_path, allow_wal=True, metadata_only=True,
                                  require_current_schema=True)) as index:
        assert index.execute('SELECT COUNT(*) FROM name_scans').fetchone()[0] == 0
    from daecore.retrieval import name_scan

    stop, walk = threading.Event(), name_scan.walk_shared

    def stop_once_walking(*args, **kwargs):
        stop.set()
        return walk(*args, **kwargs)

    with monkeypatch.context() as patched:
        # Stopped in the middle of its only workspace: still a cancelled round, not a finished one.
        patched.setattr(name_scan, 'walk_shared', stop_once_walking)
        assert attempt(stop_event=stop) == 300.0
    with monkeypatch.context() as patched:
        patched.setattr(name_observation, 'observe_names', lambda *_args, **_kwargs: None)
        assert attempt() == 300.0

    def broken(*_args, **_kwargs):
        raise OSError('the index could not be read')

    with monkeypatch.context() as patched:
        patched.setattr(name_observation, 'observe_names', broken)
        with pytest.raises(OSError):
            attempt()

    def unopenable(*_args, **_kwargs):
        raise PermissionError('the store is locked')

    # A store that cannot be opened is a failed round too, and says so.
    monkeypatch.setattr('daecore.memory.store.MemoryStore', unopenable)
    with pytest.raises(PermissionError):
        attempt()
    assert [(event['reason'], event.get('detail'), event['level'])
            for event in round_events(home, 'code_references.round_unfinished')] == [
        ('cancelled', None, 'info'), ('cancelled', None, 'info'), ('index_unavailable', None, 'info'),
        ('failed', 'OSError', 'warn'), ('failed', 'PermissionError', 'warn')]
    assert round_events(home, 'code_references.round_checked') == []


def test_one_workspace_failing_for_an_hour_keeps_every_flag(prepared_workspace, canonical_store_authority,
                                                            tmp_path, monkeypatch):
    """A scan that fails in one workspace must not restart anyone's 24 hours.

    Observed on 2026-11-11: one unfinished scan made that hour's check write
    every name of the workspace as unknown, each interval restarted, and every
    flag in the installation was gone for a day with nothing saying so.
    """
    import json

    from daecore import filesystem_walk
    from daecore.daemon_process import name_observation

    config, home, entry = prepared_workspace
    other = second_workspace(config, home, entry, tmp_path)
    git_root(config.repo_root)
    code = config.repo_root / 'code.py'
    code.write_text('old_name = True\n')
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `old_name`.', now=NOW).record
        assert not roundtrip(config, store, record, 1)
        code.write_text('new_name = True\n')
        assert not roundtrip(config, store, record, 100)
        assert roundtrip(config, store, record, 100 + ABSENCE_SECONDS) == ['old_name']
        before = histories(store, (record.id,))

        scandir = filesystem_walk.os.scandir

        def other_unreadable(path):
            if str(path).rstrip('\\/').endswith(other.name):
                raise PermissionError(str(path))
            return scandir(path)

        unchecked = []
        with monkeypatch.context() as hour:
            hour.setattr(filesystem_walk.os, 'scandir', other_unreadable)
            # While one workspace is unchecked no new loss can be proved, and the published flag stands.
            assert roundtrip(config, store, record, 3700 + ABSENCE_SECONDS, incomplete={'ws-other'},
                             unchecked=unchecked) == ['old_name']
            assert unchecked == [('ws-other', 'scan_incomplete', 'TraversalIncompleteError')]
            # Its rows are exactly as the last check that concluded about them left them.
            during = histories(store, (record.id,))
            assert {key: rows['ws-other'] for key, rows in during.items()} == {
                key: rows['ws-other'] for key, rows in before.items()}

        # The next good hour finds the name still missing: its interval resumes, and the flag is back at once.
        assert roundtrip(config, store, record, 7300 + ABSENCE_SECONDS) == ['old_name']
        (rows,) = histories(store, (record.id,)).values()
        (earlier,) = before.values()
        assert {key: row.missing_since for key, row in rows.items()} == {
            key: row.missing_since for key, row in earlier.items()}

        # The scheduled task records the workspace it could not check. It runs on the real clock, so it comes last.
        with monkeypatch.context() as hour:
            hour.setattr(filesystem_walk.os, 'scandir', other_unreadable)
            task = name_observation.name_observation_task(config)
            with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
                assert task() is None
        events = [json.loads(line) for line in (home / 'daemon_events.jsonl').read_text(encoding='utf-8').splitlines()]
        (recorded,) = [event for event in events if event['kind'] == 'code_references.round_checked']
        assert recorded['unchecked'] == {'ws-other': {'reason': 'scan_incomplete', 'detail': 'TraversalIncompleteError'}}


def test_an_out_of_view_name_is_shown_and_leaves_health_green(prepared_workspace, canonical_store_authority):
    import copy

    from daecore.cli.commands.memory.health import render_memory_health
    from daecore.retrieval.name_history import read_names_upkeep
    from tests.cli.test_memory_health import REPORT
    from tests.term.streams import Utf8Pipe

    config, _, _ = prepared_workspace
    root = config.repo_root
    git_root(root)
    (root / 'other').mkdir()
    (root / 'other/unrelated.py').write_text('unrelated_name = True\n')
    (root / '.gitignore').write_text('other/\n')
    (root / 'code.py').write_text('old_name = True\n')
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `old_name`.', now=NOW).record
        roundtrip(config, store, record, 1)
        (root / 'code.py').write_text('new_name = True\n')
        (root / '.gitignore').write_text('other/\ncode.py\n')
        roundtrip(config, store, record, 100)
        roundtrip(config, store, record, 100 + ABSENCE_SECONDS)
        # The scans that could no longer see the file left the name out of view, last seen by the first one.
        assert all(item.state == 'out_of_view' and item.last_seen == NOW.timestamp() + 1
                   for rows in histories(store, (record.id,)).values() for item in rows.values())
        names = read_names_upkeep(store, config=config)
        assert names == {'flagged_memories': 0, 'recently_missing': 0, 'awaiting_check': 0, 'inconclusive': 0,
                         'not_tracked': 0, 'out_of_view': 1, 'published_at': ANY}
        # The remaining report sections are benign renderer inputs. The name
        # count above came from the real store/index path, not a mocked result.
        report = copy.deepcopy(REPORT)
        report['code_references'] = {'state': 'available', **names}
        report['citations'] = {'state': 'available', 'memories': [],
                              'counts': dict.fromkeys(REPORT['citations']['counts'], 0)}
        screen = Utf8Pipe()
        render_memory_health(report, stream=screen)
        lines = screen.getvalue().splitlines()
        # A name a check can no longer see says so, and leaves its memory as good as it was.
        assert any('1 code reference out of view' in line for line in lines)
        assert 'nothing to recheck' in lines[-1]


def flagged_memory(config, store):
    """One memory whose written name a real scan saw and then saw disappear."""
    root = config.repo_root
    git_root(root)
    (root / 'code.py').write_text('old_name = True\n')
    record = store.remember('Use `old_name`.', now=NOW).record
    assert roundtrip(config, store, record, 100) == []
    (root / 'code.py').write_text('new_name = True\n')
    assert roundtrip(config, store, record, 200) == []
    assert roundtrip(config, store, record, 300 + ABSENCE_SECONDS) == ['old_name']
    return record


def test_a_scanned_memory_is_assessed_without_extracting_its_names_again(
    prepared_workspace, canonical_store_authority, monkeypatch,
):
    config, _, _ = prepared_workspace
    with closing(MemoryStore(config)) as store:
        flagged_memory(config, store)
        monkeypatch.setattr(name_state, 'extract_names', lambda _text: pytest.fail('stored names were extracted again'))
        names = read_names_upkeep(store, config=config)
    assert names == {'flagged_memories': 1, 'recently_missing': 0, 'awaiting_check': 0, 'inconclusive': 0,
                     'not_tracked': 0, 'out_of_view': 0, 'published_at': ANY}


def test_a_memory_saved_after_the_last_scan_is_unresolved_not_clean(prepared_workspace, canonical_store_authority):
    config, _, _ = prepared_workspace
    with closing(MemoryStore(config)) as store:
        flagged_memory(config, store)
        store.remember('Use `later_name`.', now=NOW)
        names = read_names_upkeep(store, config=config)
    assert names == {'flagged_memories': 1, 'recently_missing': 0, 'awaiting_check': 1, 'inconclusive': 0,
                     'not_tracked': 0, 'out_of_view': 0, 'published_at': ANY}


def test_a_name_the_rules_no_longer_find_leaves_with_the_next_scan(
    prepared_workspace, canonical_store_authority, monkeypatch,
):
    config, _, _ = prepared_workspace
    with closing(MemoryStore(config)) as store:
        record = flagged_memory(config, store)
        assert histories(store, (record.id,))
        monkeypatch.setattr(name_state, 'extract_names', lambda _text: ())
        assert roundtrip(config, store, record, 400 + ABSENCE_SECONDS) == []
        assert histories(store, (record.id,)) == {}
        staged = store.database.name_staged_round(store.database.name_published_round())
        # The memory's text was captured whole, with no names left in it.
        assert (staged.fresh, staged.results) == (set(), set())
        assert {record_id for record_id, _assertion in staged.headers} == {record.id}
