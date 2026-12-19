"""Bounded CLI outcome evidence from actual dispatch and log readers."""
import json
import sys

import pytest

from daecore.observability.operation_status import read_operation_status


@pytest.mark.parametrize('code,outcome', [(0, 'succeeded'), (1, 'failed'), (4, 'partial')])
def test_dispatch_records_the_actual_command_result(monkeypatch, code, outcome):
    from daecore.cli.dispatch import _dispatch

    monkeypatch.setattr(sys, 'argv', ['daecore', 'sync', '--off'])
    # The command result is the input to the real dispatch/trace mechanism.
    # No event writer or reader is replaced.
    monkeypatch.setattr('daecore.cli.commands.sync.cmd_sync', lambda args: code)
    monkeypatch.setattr('daecore.cli.dispatch._maybe_release_notice', lambda args: None)
    monkeypatch.setattr('daecore.cli.dispatch._maybe_capture_drift', lambda args: None)
    assert _dispatch() == code
    recent = read_operation_status()['recent']
    assert recent[-1]['operation'] == 'daecore.cli.sync.off'
    assert recent[-1]['outcome'] == outcome and recent[-1]['exit_code'] == code


@pytest.mark.parametrize('body,cleanup,code', [
    (0, OSError, 1), (4, OSError, 1), (ValueError, OSError, 1),
    (KeyboardInterrupt, OSError, 1), (KeyboardInterrupt, None, 130),
    (ValueError, None, 1), (0, KeyboardInterrupt, 130),
])
def test_terminal_outcome_includes_cleanup_and_the_next_command_can_run(monkeypatch, body, cleanup, code):
    from daecore.cli.entry import main
    from daecore.observability.event_log import DAEMON_EVENTS_FILENAME
    from daecore.operations.context import current_operation_context
    from daecore.operations.lease import acquire_operation_admission_lease
    from daecore.operations.runtime import active_operations_snapshot
    from daecore.paths import home

    observed = []

    def handler(args):
        context = current_operation_context()
        lease = context._lease
        assert lease is not None
        unlock = lease._unlock

        def release(fd):
            unlock(fd)
            observed.append('unlocked')
            if cleanup is not None:
                raise cleanup('release failed')

        lease._unlock = release
        if isinstance(body, type):
            raise body('execution failed')
        return body

    monkeypatch.setattr(sys, 'argv', ['daecore', 'sync'])
    monkeypatch.setattr('daecore.cli.commands.sync.cmd_sync', handler)
    monkeypatch.setattr('daecore.cli.dispatch._maybe_release_notice', lambda args: None)
    monkeypatch.setattr('daecore.cli.dispatch._maybe_capture_drift', lambda args: None)
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == code and observed == ['unlocked']
    recent = read_operation_status()['recent'][-1]
    assert recent['exit_code'] == code
    assert recent['outcome'] == ('interrupted' if code == 130 else 'failed')
    events = [json.loads(line) for line in (home() / DAEMON_EVENTS_FILENAME).read_text(encoding='utf-8').splitlines()]
    terminal = [event for event in events if event.get('operation_correlation_id') == recent['correlation_id']
                and event['kind'] in {'operation.completed', 'operation.failed'}]
    # A later correction cannot undo a false success already shown by watch.
    assert len(terminal) == 1 and terminal[0]['kind'] == 'operation.failed'
    assert terminal[0]['error_type'] == (cleanup or body).__name__
    assert current_operation_context() is None and not active_operations_snapshot()
    lease = acquire_operation_admission_lease(exclusive=True)
    assert lease is not None
    lease.release()
    monkeypatch.setattr('daecore.cli.commands.sync.cmd_sync', lambda args: 0)
    with pytest.raises(SystemExit) as recovered:
        main()
    assert recovered.value.code == 0
    assert read_operation_status()['recent'][-1]['outcome'] == 'succeeded'


def test_lost_terminal_log_permission_keeps_the_result_unproven(monkeypatch):
    from daecore.cli.dispatch import _dispatch
    from daecore.operations.context import current_operation_context
    from daecore.operations.lease import acquire_operation_admission_lease

    barriers = []

    def handler(args):
        context = current_operation_context()
        close = context.close

        def close_then_exclude_writes():
            close()
            lease = acquire_operation_admission_lease(exclusive=True)
            assert lease is not None
            barriers.append(lease)

        monkeypatch.setattr(context, 'close', close_then_exclude_writes)
        return 0

    monkeypatch.setattr(sys, 'argv', ['daecore', 'sync'])
    monkeypatch.setattr('daecore.cli.commands.sync.cmd_sync', handler)
    monkeypatch.setattr('daecore.cli.dispatch._maybe_release_notice', lambda args: None)
    monkeypatch.setattr('daecore.cli.dispatch._maybe_capture_drift', lambda args: None)
    try:
        assert _dispatch() == 0
        recent = read_operation_status()['recent'][-1]
        assert recent['exit_code'] is None and recent['outcome'] != 'succeeded'
    finally:
        for lease in barriers:
            lease.release()
    monkeypatch.setattr('daecore.cli.commands.sync.cmd_sync', lambda args: 0)
    assert _dispatch() == 0
    assert read_operation_status()['recent'][-1]['outcome'] == 'succeeded'


def test_command_record_survives_rotation_and_never_promotes_an_unproven_completion(tmp_path, monkeypatch):
    from daecore.observability.event_log import append_daemon_event
    from daecore.observability.operation_status import COMMAND_HISTORY_FILENAME

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    fields = {'operation_type': 'daecore.cli.sync.manual', 'operation_initiator': 'cli',
              'operation_posture': 'live', 'operation_correlation_id': 'unproven',
              'duration_ms': 10, 'outcome': 'completed'}
    assert append_daemon_event('operation.completed', 'info', **fields)
    path = tmp_path / COMMAND_HISTORY_FILENAME
    path.rename(path.with_name(path.name + '.1'))
    assert append_daemon_event('operation.completed', 'info', **{**fields, 'operation_correlation_id': 'new', 'exit_code': 4})
    with path.open('ab') as handle:
        handle.write(b'{incomplete')
    result = read_operation_status()
    assert [(row['correlation_id'], row['outcome']) for row in result['recent']] == [('unproven', 'unknown'), ('new', 'partial')]
    assert result['last']['daecore.cli.sync.manual']['outcome'] == 'partial'
    assert result['gaps'] is True


def test_repairing_only_models_does_not_settle_a_failed_runtime_update(monkeypatch):
    from daecore.cli.dispatch import _dispatch
    from daecore.observability.operation_status import runtime_settled_at

    monkeypatch.setattr(sys, 'argv', ['daecore', 'update', '--models'])
    monkeypatch.setattr('daecore.cli.commands.update.command.cmd_update', lambda args: 0)
    assert _dispatch() == 0
    operations = read_operation_status()
    assert operations['recent'][-1]['outcome'] == 'succeeded'
    assert operations['last']['daecore.cli.update']['succeeded_at'] == operations['recent'][-1]['recorded_at']
    assert runtime_settled_at(operations) is None


def test_a_runtime_check_survives_both_command_history_files(tmp_path, monkeypatch):
    from daecore.observability.operation_status import (
        COMMAND_HISTORY_FILENAME,
        record_command_event,
        runtime_settled_at,
    )

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    event = dict(kind='operation.completed', operation_type='daecore.cli.install', exit_code=0,
                 timestamp='2026-12-10T00:00:00+00:00', operation_correlation_id='verified')
    record_command_event(tmp_path, event)
    verified = runtime_settled_at(read_operation_status())
    assert verified is not None
    for i in range(4):
        with (tmp_path / COMMAND_HISTORY_FILENAME).open('ab') as history:
            history.write((json.dumps({**event, 'exit_code': 4, 'operation_correlation_id': 'partial'})
                           + '\n').encode() * 1024)
        record_command_event(tmp_path, {**event, 'operation_correlation_id': str(i), 'exit_code': 4,
                                        'timestamp': '2026-12-11T00:00:00+00:00'})
    result = read_operation_status()
    assert all(row['correlation_id'] != 'verified' for row in result['recent'])
    assert not result['gaps']
    assert runtime_settled_at(result) == verified


def test_a_busy_daemon_log_cannot_push_the_last_update_out(tmp_path, monkeypatch):
    from daecore.observability.event_log import append_daemon_event

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    assert append_daemon_event('operation.completed', 'info', operation_type='daecore.cli.update',
                               operation_initiator='cli', operation_posture='live',
                               operation_correlation_id='update', duration_ms=10, outcome='completed', exit_code=0)
    # Two megabytes of daemon activity after the update, far past any tail window.
    with (tmp_path / 'daemon_events.jsonl').open('a', encoding='utf-8') as handle:
        handle.writelines(json.dumps({'kind': 'daemon.tick', 'n': n, 'pad': 'x' * 400}) + chr(10)
                          for n in range(5000))
    result = read_operation_status()
    assert result['last']['daecore.cli.update']['outcome'] == 'succeeded'
    assert [row['operation'] for row in result['recent']] == ['daecore.cli.update']


@pytest.mark.parametrize('bad', [
    '[' * 12000 + ']' * 12000,
    {'kind': []}, {'operation_correlation_id': []}, {'operation_type': {}}, {'exit_code': '0'},
])
def test_malformed_records_preserve_later_evidence_and_recover(tmp_path, monkeypatch, bad):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    event = {'kind': 'operation.completed', 'operation_initiator': 'cli',
             'operation_correlation_id': 'bad', 'operation_type': 'daecore.cli.sync.manual', 'exit_code': 0}
    malformed = bad if isinstance(bad, str) else json.dumps({**event, **bad})
    valid = json.dumps({**event, 'operation_correlation_id': 'good'}) + '\n'
    path = tmp_path / 'command-history.jsonl'
    path.write_text(malformed + '\n' + valid, encoding='utf-8')
    result = read_operation_status()
    assert result['gaps'] is True
    assert result['recent'][-1]['correlation_id'] == 'good'
    assert result['recent'][-1]['outcome'] == 'succeeded'
    assert all(row['outcome'] != 'succeeded' for row in result['recent'][:-1])
    path.write_text(valid, encoding='utf-8')
    assert read_operation_status()['gaps'] is False
