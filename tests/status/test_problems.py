"""Status has one list of problems, so its state row, closing mark and JSON cannot disagree."""
from __future__ import annotations

import io
import json
import sys
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.cli.commands.status.screen import render_status
from daecore.doctor.findings import FINDINGS
from daecore.status.problems import PROBLEMS, find_problems
from daecore.status.snapshot import build_status_snapshot
from tests._helpers.status import status_snapshot


class _Utf8(io.StringIO):
    encoding = 'utf-8'


def _screen(snapshot) -> tuple[str, str]:
    """The whole screen on one line, and its closing line."""
    stream = _Utf8()
    render_status(snapshot, stream=stream)
    lines = [line.strip() for line in stream.getvalue().splitlines() if line.strip()]
    return ' '.join(stream.getvalue().split()), lines[-1]


def _killed_service(home):
    """What a service that was killed leaves: its record, with no process holding the lock."""
    from daecore.daemon.pidfile import running_record, write_pidfile

    write_pidfile(home / 'daemon.pid', running_record(
        pid=999_999, host='127.0.0.1', port=7424, started_at=time.time(), version='0.3.8', runtime_fingerprint='test',
        python_executable=sys.executable, config=None, attach_token='test', tls_certificate='test'))


def _interrupted_uninstall(_home):
    from daecore.daemon.uninstall_transaction import commit_uninstall_transaction
    from tests.setup.test_install_liveness import staged_uninstall

    record = staged_uninstall()
    commit_uninstall_transaction(record)
    return record


def _finished_uninstall(home):
    from daecore.daemon.uninstall_transaction import complete_uninstall_transaction

    complete_uninstall_transaction(_interrupted_uninstall(home).transaction_id, disposition='uninstalled')


def _disabled(_home):
    from daecore.enablement import sentinel_path

    sentinel_path('user').parent.mkdir(parents=True, exist_ok=True)
    sentinel_path('user').touch()


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """An installed machine whose service is stopped and whose other readings are healthy."""
    from daecore.config import packaged_authority_template_bytes

    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('COLUMNS', '200')
    home.mkdir()
    (home / 'daecore.toml').write_bytes(packaged_authority_template_bytes())
    daemon = {'alive': False, 'maintenance': {'active': False, 'integrity': 'ok', 'operation': None, 'phase': 'open',
                                              'recovery_required': False, 'action': None}}
    monkeypatch.setattr('daecore.daemon.status.build_snapshot', lambda: daemon)
    monkeypatch.setattr('daecore.inference.model_status.serving_summary',
                        lambda: SimpleNamespace(posture='ready', detail='', roles=()))
    totals = SimpleNamespace(sample=lambda **_: status_snapshot().inventory)
    return SimpleNamespace(home=home, daemon=daemon,
                           status=lambda: build_status_snapshot(requested_root=tmp_path, inventory_reader=totals))


@pytest.mark.parametrize(('plant', 'code', 'state', 'fix'), [
    (_killed_service, 'runtime_ownership_unresolved', 'runtime ownership unresolved', 'fix: daecore restart'),
    (_interrupted_uninstall, 'startup_blocked', 'startup blocked by an uninstall', 'retry when it is done'),
    (_finished_uninstall, 'startup_blocked', 'startup blocked by an uninstall', 'run `daecore setup`'),
])
def test_a_stopped_service_that_needs_attention_closes_on_a_warning(installed, plant, code, state, fix):
    healthy = installed.status()
    text, closing = _screen(healthy)
    assert healthy.degradation == () and closing.startswith('✓') and 'needs attention' not in text

    plant(installed.home)

    snapshot = installed.status()
    text, closing = _screen(snapshot)
    assert f'needs attention · {state}' in text and fix in text
    assert closing.startswith('▲') and snapshot.as_dict()['degradation'] == [code]
    # The state row already gives the reason and its fix, so neither is repeated or sent to Doctor.
    assert 'Needs attention' not in text and 'daecore doctor' not in text


def test_a_service_whose_setup_never_finished_closes_on_a_warning(installed, monkeypatch):
    from daecore.daemon import runtime

    monkeypatch.setattr(runtime, 'health', lambda: SimpleNamespace(state=runtime.RuntimeState.UP, rollback_error=None))
    installed.daemon.update(alive=True, readiness={'phase': 'ready', 'posture': 'model-free'})
    snapshot = installed.status()
    text, closing = _screen(snapshot)
    assert 'needs attention · setup not finished' in text and 'fix: daecore setup' in text
    assert closing.startswith('▲') and snapshot.degradation == ('setup_unfinished',)


@pytest.mark.parametrize('owner_lives', [True, False])
def test_an_operation_that_stopped_part_way_closes_on_a_warning(installed, owner_lives):
    from daecore.daemon.maintenance.intent import begin_maintenance_intent
    from daecore.daemon.maintenance.status import read_maintenance_status
    from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease

    lease = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='daecore.cli.store.restore').lease
    with lease:
        begin_maintenance_intent(lease=lease)
        running = read_maintenance_status().as_dict()
    installed.daemon['maintenance'] = running if owner_lives else read_maintenance_status().as_dict()

    snapshot = installed.status()
    text, closing = _screen(snapshot)
    if owner_lives:
        assert 'owned by the running operation' in text
        assert closing.startswith('✓') and snapshot.degradation == ()
        return
    assert 'Recovery needs attention' in text and 'Retry the same `daecore memory restore` command' in text
    assert closing.startswith('▲') and snapshot.as_dict()['degradation'] == ['maintenance_recovery_required']
    # The rows above already say what stopped and how to finish it.
    assert 'Needs attention' not in text and 'daecore doctor' not in text


@pytest.mark.parametrize(('cause', 'codes'), [(_finished_uninstall, ('startup_blocked',)), (_disabled, ())])
def test_a_leftover_service_record_is_no_problem_of_its_own_while_daecore_cannot_run(installed, cause, codes):
    """A blocked or disabled Daecore starts no service that could replace the record."""
    _killed_service(installed.home)
    cause(installed.home)
    snapshot = installed.status()
    assert snapshot.runtime.state == 'orphan' and snapshot.degradation == codes


def _damaged_sync_setting(_home):
    from daecore.daemon.sync_policy import sync_policy_path

    sync_policy_path().parent.mkdir(parents=True, exist_ok=True)
    sync_policy_path().write_text('{', encoding='utf-8')


def _choose_sync_again(_installed):
    from daecore.cli.commands.sync import cmd_sync

    assert cmd_sync(SimpleNamespace(sync_mode='off', json=True)) == 0


def _deferred_rebuild(_home):
    from daecore.retrieval.resource_posture import record_daemon_residency_skip

    record_daemon_residency_skip(None, SimpleNamespace(to_payload=lambda: {'mode': 'offline_required'}))


def _damaged_rollback_marker(home):
    (home / 'runtime').mkdir()
    (home / 'runtime' / 'current.rollback').write_bytes(b'')


def _index_without_its_pointer(_home):
    from daecore.storage.index.generations import observed_index_base
    from daecore.storage.index.pointer import (
        _ACTIVATION_MARKER_SCHEMA,
        generation_activation_marker,
    )

    generation_activation_marker(observed_index_base()).write_text(
        json.dumps({'schema': _ACTIVATION_MARKER_SCHEMA, 'activated_at': 0.0}), encoding='utf-8')


@pytest.mark.parametrize(('plant', 'code', 'words', 'fix', 'follow'), [
    (_damaged_sync_setting, 'sync_policy_unreadable', 'The sync setting cannot be read', '`daecore sync --auto`',
     _choose_sync_again),
    # The update tests show that installing a version replaces this record.
    (_damaged_rollback_marker, 'runtime_rollback_unreadable', 'Rollback evidence unavailable',
     'until you install a newer version', None),
    # test_index_repair runs the rebuild.
    (_index_without_its_pointer, 'index_generation_unreadable', 'The index cannot be read',
     '`daecore refresh --all`', None),
    (_deferred_rebuild, 'index_rebuild_deferred', 'An index rebuild is pending', 'daecore refresh --all', None),
])
def test_a_problem_doctor_never_checks_names_its_own_fix(installed, plant, code, words, fix, follow):
    """Doctor reads none of these, so sending the reader there would end with nothing to do."""
    plant(installed.home)
    snapshot = installed.status()
    text, closing = _screen(snapshot)
    assert code in snapshot.degradation and closing.startswith('▲')
    assert words in text and fix in text
    assert 'Needs attention' not in text and 'daecore doctor' not in text
    if follow is not None:
        follow(installed)
        assert code not in installed.status().degradation


@pytest.mark.parametrize(('scope', 'code', 'where'), [
    ({'user_sentinel_state': 'indeterminate'}, 'user_disable_state_unreadable', '`disabled`'),
    ({'workspace_sentinel_state': 'indeterminate'}, 'workspace_disable_state_unreadable', '`disabled-workspaces`'),
])
def test_an_unreadable_switch_says_which_file_to_open(monkeypatch, scope, code, where):
    """Commands that refuse for it send the reader to status, so status has to say what to do."""
    monkeypatch.setenv('COLUMNS', '200')
    snapshot = status_snapshot()
    snapshot = replace(snapshot, workspace=replace(snapshot.workspace, **scope))
    assert code in find_problems(snapshot, ())
    text, closing = _screen(replace(snapshot, degradation=(code,)))
    assert where in text and 'daecore doctor' not in text and closing.startswith('▲')


def test_a_failed_background_task_is_not_sent_round_to_doctor(monkeypatch):
    """Doctor's fix for one is to run status, whose own row names the task and its retry."""
    monkeypatch.setenv('COLUMNS', '200')
    snapshot = status_snapshot()
    snapshot = replace(snapshot, background_tasks={
        **snapshot.background_tasks, 'failed_tasks': {'artifact_prune': {'failed_at': 1, 'retry_at': 2}}})
    snapshot = replace(snapshot, degradation=find_problems(snapshot, ()))
    text, closing = _screen(snapshot)
    assert 'Artifact prune' in text and 'automatic retry planned' in text and closing.startswith('▲')
    assert 'Needs attention' not in text and 'daecore doctor' not in text


def _damaged_schedule(home):
    (home / 'scheduler_state.json').write_text('{', encoding='utf-8')


def _damaged_location(home, content=b'damaged'):
    from daecore.relay_support.home_location import home_pointer_path

    pointer = home_pointer_path()
    assert pointer.is_relative_to(home.parent.parent.resolve()), 'this test must not touch the real record'
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_bytes(content)


def _runtime_without_its_programs(home):
    root = home / 'runtime' / 'daecore-1'
    root.mkdir(parents=True)
    (home / 'runtime' / 'current').write_text(str(root), encoding='utf-8')


def _damaged_workspace_list(home):
    (home / 'workspaces.toml').write_text('[', encoding='utf-8')


def _retired_workspace_list(home):
    (home / 'config.toml').write_text('', encoding='utf-8')


def _location_named_twice(home):
    from daecore.relay_support.home_location import encode_home_pointer

    _damaged_location(home, encode_home_pointer(home.parent / 'elsewhere'))


@pytest.mark.parametrize(('plant', 'code', 'reason'), [
    (_damaged_schedule, 'background_task_status_unreadable', 'background_state_invalid'),
    (_damaged_location, 'home_location_record_damaged', 'home_location_record_damaged'),
    (_location_named_twice, 'home_location_override_disagrees', 'home_location_override_disagrees'),
    (_runtime_without_its_programs, 'runtime_pointer_broken', 'runtime_pointer_broken'),
    (_damaged_workspace_list, 'workspace_registry_unreadable', 'code_reference_records_unavailable'),
    (_retired_workspace_list, 'workspace_registry_unreadable', 'workspace_registry_rename_required'),
])
def test_doctor_reports_what_status_sends_its_reader_there_for(installed, monkeypatch, plant, code, reason):
    """One damaged file, read by the real status and by a whole Doctor run."""
    from daecore.doctor.session import run_doctor

    monkeypatch.setattr('daecore.private_files.control_refusal', lambda _path: None)
    # This Python must not pass for a managed runtime of its own.
    monkeypatch.delenv('DAECORE_SEED_VENV', raising=False)
    monkeypatch.setattr(sys, 'executable', str(installed.home.parent / 'plain' / 'python'))
    healthy = {record.reason_code for record in run_doctor(home_dir=installed.home).scan.providers}
    assert reason not in healthy
    plant(installed.home)
    snapshot = installed.status()
    assert snapshot.degradation == (code,) and 'daecore doctor' in _screen(snapshot)[0]
    reported = {record.reason_code for record in run_doctor(home_dir=installed.home).scan.providers}
    assert reason in reported and reason in PROBLEMS[code].doctor


@pytest.mark.parametrize('code', PROBLEMS)
def test_every_problem_names_one_next_step(code):
    """Its own fix, a row of the screen that gives one, or Doctor, which must then have something to report."""
    problem = PROBLEMS[code]
    assert (problem.fix is not None) + bool(problem.doctor) + problem.own_row == 1
    assert set(problem.doctor) <= FINDINGS.keys()
    assert all(FINDINGS[reason].fix for reason in problem.doctor)


@pytest.mark.parametrize('code', PROBLEMS)
def test_every_problem_closes_on_a_warning_in_words(monkeypatch, code):
    monkeypatch.setenv('COLUMNS', '200')
    snapshot = replace(status_snapshot(), degradation=(code,),
                       startup_block={'status': 'uninstalled', 'detail': 'Daecore is uninstalled.'})
    text, closing = _screen(snapshot)
    problem = PROBLEMS[code]
    assert closing.startswith('▲') and code not in text
    assert problem.own_row or problem.words in text or problem.words[:1].upper() + problem.words[1:] in text
    assert ('daecore doctor' in text) == bool(problem.doctor)
