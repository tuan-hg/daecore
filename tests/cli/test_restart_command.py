"""`daecore restart`: prove which process it is, stop it, start a fresh one, and tell the result once."""
from __future__ import annotations

import sys
from argparse import Namespace
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore import exit_codes
from daecore.cli.commands import restart as restart_commands
from daecore.cli.commands.lifecycle import cmd_enable
from tests.term.shape import closing_verdicts, shape

_ADDRESS = ('127.0.0.1', 7424)
_PID = 4242
_START = 'start-token-read-with-the-proof'
_HEALTH = {'pid': _PID, 'version': '0.2.0', 'runtime_fingerprint': 'aaaa1111', 'drain': {'state': 'active'}}
_RECONNECT = 'open agent sessions reconnect by themselves'

# What the command asks around it, with the answers of a Daecore that runs and lets itself be replaced.
_ANSWERS = {
    'running': ('daecore.relay_support.identity.tcp_alive', True),
    'health': ('daecore.daemon.trust.daemon_health', _HEALTH),
    'owned': ('daecore.daemon.trust.owned_daemon_pid', _PID),
    'start_token': ('daecore.daemon.trust.published_start_token', _START),
    # A checkout has no installed distribution, so the real answer would be None.
    'version': ('daecore.daemon.trust.serving_version', '0.3.0'),
    'settled': ('daecore.daemon.spawning.settle_abandoned_start', False),
    'replaces': ('daecore.daemon.replacement.request_replacement', 'accepted'),
    'terminated': ('daecore.daemon.replacement.terminate', True),
    'port_freed': ('daecore.daemon.replacement.wait_for_endpoint_down', True),
    'exited': ('daecore.relay_support.processes.wait_for_process_exit', True),
    'started': ('daecore.daemon.spawning.spawn_and_wait', True),
    'refusal': ('daecore.daemon.spawn_guard.daemon_spawn_refusal', None),
}


@pytest.fixture
def restart(tmp_path, monkeypatch, capsys):
    """Run the real command against these answers: its exit code, its closing line, its problem rows and what it called."""
    def run(handler=restart_commands.cmd_restart, *, start=None, refuse=None, **answers):
        calls = {name: mock.Mock(return_value=answers.get(name, usual)) for name, (_target, usual) in _ANSWERS.items()}
        calls['started'].side_effect, calls['refusal'].side_effect = start, refuse
        for name, (target, _usual) in _ANSWERS.items():
            monkeypatch.setattr(target, calls[name])
        monkeypatch.setattr('daecore.daemon.trust.resolve_endpoint', lambda: ('http://127.0.0.1:7424/mcp', *_ADDRESS, False))
        monkeypatch.setattr('daecore.daemon.trust.pidfile_path', lambda: tmp_path / 'daemon.pid')
        code = handler(Namespace())
        out, err = capsys.readouterr()
        [closing] = closing_verdicts(out)
        return SimpleNamespace(code=code, closing=closing, problems=shape(err), out=out, **calls)

    return run


def _left_alone(done) -> bool:
    """Nothing was stopped, and nothing was started."""
    return not (done.terminated.called or done.port_freed.called or done.started.called)


def test_a_running_daecore_is_replaced_and_one_line_tells_it(restart):
    done = restart()

    assert (done.code, done.closing, done.problems) == (exit_codes.OK, f'Daecore restarted — {_RECONNECT}', [])
    assert 'aaaa1111' not in done.out
    # The pidfile must name the process that answered, and the answer decides which one that is.
    done.owned.assert_called_once_with(*_ADDRESS, health=_HEALTH)
    # The replacement carries the version that will start, so the running one can refuse a step back.
    done.replaces.assert_called_once_with(*_ADDRESS, expected_pid=_PID, target_version='0.3.0')
    done.terminated.assert_called_once_with(_PID, _START)
    # A confirmed exit needs no longer wait and no second look at the process.
    done.port_freed.assert_called_once_with(*_ADDRESS)
    done.exited.assert_not_called()
    done.started.assert_called_once()


def test_a_stopped_daecore_is_simply_started(restart):
    done = restart(running=False)

    assert (done.code, done.closing, done.problems) == (exit_codes.OK, f'Daecore started — {_RECONNECT}', [])
    # Asking a closed port who it is takes seconds on Windows and ends in no answer.
    done.running.assert_called_once()
    done.health.assert_not_called()
    done.replaces.assert_not_called()
    done.terminated.assert_not_called()
    done.started.assert_called_once()


@pytest.mark.parametrize(('answers', 'row', 'fix'), [
    ({'replaces': 'refused'}, 'The running Daecore is newer than the installed one', 'daecore update'),
    ({'replaces': 'unproven'}, 'The running Daecore did not prove its identity', 'daecore status'),
    ({'version': None}, 'The installed version could not be read', 'daecore update'),
    ({'owned': None}, 'The Daecore at 127.0.0.1:7424 could not be proven to be this one',
     'run `daecore disable`, then `daecore enable`'),
    # A stale pidfile beside a recycled process ID must not end an unrelated program.
    ({'health': {'version': 'x'}}, 'Another program uses 127.0.0.1:7424',
     'stop that program, or set a free [setup.daemon] port in daecore.toml and run `daecore setup`'),
])
def test_without_proof_nothing_is_stopped_and_one_row_says_what_to_do(restart, answers, row, fix):
    done = restart(**answers)

    assert (done.code, done.closing) == (exit_codes.FAILED, 'Daecore did not restart')
    assert done.problems == [f'FAIL {row} — nothing was stopped', f'fix: {fix}']
    assert _left_alone(done)
    assert done.owned.called is ('health' not in answers)


def test_what_an_abandoned_start_left_on_the_port_is_settled_then_replaced(restart):
    # No pidfile names that process, so this command may not end it; the settlement of the start election may.
    done = restart(owned=None, settled=True)

    assert done.code == exit_codes.OK
    done.settled.assert_called_once_with(*_ADDRESS)
    done.replaces.assert_not_called()
    done.terminated.assert_not_called()
    done.started.assert_called_once()


def test_a_slow_exit_gets_more_time_and_is_told_with_the_result(restart):
    done = restart(terminated=False)

    assert (done.code, done.problems) == (exit_codes.OK, [])
    assert done.closing == f'Daecore restarted — {_RECONNECT}; the old process {_PID} was slow to exit'
    done.port_freed.assert_called_once_with(*_ADDRESS, restart_commands.PORT_SECONDS)
    # A free port proves that the listener ended, not the process.
    done.exited.assert_called_once_with(_PID, restart_commands.EXIT_SECONDS)
    done.started.assert_called_once()


@pytest.mark.parametrize(('answers', 'row', 'fix'), [
    ({'port_freed': False}, '127.0.0.1:7424 is still in use', 'stop the program that uses it, then run `daecore restart`'),
    ({'port_freed': False, 'terminated': False, 'exited': False},
     f'127.0.0.1:7424 is still in use, and process {_PID} did not exit',
     'stop the program that uses it, then run `daecore restart`'),
    # Port free, process stuck: a second Daecore would open the same store.
    ({'terminated': False, 'exited': False}, f'Daecore stopped answering, but its process {_PID} did not exit',
     f'stop process {_PID}, then run `daecore restart`'),
])
def test_what_did_not_end_keeps_its_pidfile_and_blocks_the_start(restart, monkeypatch, answers, row, fix):
    remove = mock.Mock()
    monkeypatch.setattr('daecore.daemon.pidfile.remove_pidfile', remove)
    monkeypatch.setattr('daecore.daemon.trust.daemon_trusted', lambda *_a, **_k: False)

    done = restart(**answers)

    assert (done.code, done.closing) == (exit_codes.FAILED, 'Daecore did not restart')
    assert done.problems == [f'FAIL {row} — no new Daecore was started', f'fix: {fix}']
    done.started.assert_not_called()
    # The pidfile is the only handle that is left on that process.
    remove.assert_not_called()


@pytest.mark.parametrize(('removed', 'row'), [
    (PermissionError('access denied'), 'Daecore stopped, but its pidfile could not be removed — access denied'),
    ([False], 'Daecore stopped, but another process wrote its pidfile — no new Daecore was started'),
])
def test_a_pidfile_that_stays_blocks_the_start(restart, monkeypatch, removed, row):
    monkeypatch.setattr('daecore.daemon.pidfile.remove_pidfile', mock.Mock(side_effect=removed))
    monkeypatch.setattr('daecore.daemon.trust.daemon_trusted', lambda *_a, **_k: False)

    done = restart()

    assert (done.code, done.closing) == (exit_codes.FAILED, 'Daecore did not restart')
    assert done.problems == [f'FAIL {row}', 'fix: daecore restart']
    done.started.assert_not_called()


@pytest.mark.parametrize(('refresh_waits', 'cause', 'fix'), [
    (True, 'the index does not match the settings yet; the last good one is kept', 'daecore refresh'),
    (False, 'its log is ~/.daecore/daemon-boot.log', 'read the last error there, then run `daecore restart`'),
])
def test_a_failed_start_names_what_keeps_daecore_down(restart, monkeypatch, refresh_waits, cause, fix):
    monkeypatch.setattr('daecore.config.inspect_config_application',
                        lambda **_kwargs: SimpleNamespace(hard_refresh_required=refresh_waits))

    def start(*_endpoint):
        # What the start writes for a log stays off the screen, where the row tells it.
        print('daecore:attempt 1 timed out after 60s; giving up.', file=sys.stderr)
        return False

    done = restart(start=start)

    assert (done.code, done.closing) == (exit_codes.FAILED, 'Daecore did not restart')
    assert done.problems == [f'FAIL Daecore did not start — {cause}', f'fix: {fix}']


def test_maintenance_that_begins_during_the_start_is_its_cause(restart, monkeypatch):
    from daecore.lifecycle_gate import LifecycleMode, MaintenanceDecision

    begun = MaintenanceDecision(active=True, mode=LifecycleMode.MAINTENANCE, operation='update', reason='an update began')
    refusals = iter([None, begun])
    done = restart(started=False, refuse=lambda: next(refusals))

    [row] = done.problems
    assert row.startswith('FAIL Daecore did not start — Daecore is busy with maintenance')


def test_maintenance_refuses_the_restart_in_one_row(restart):
    from daecore.lifecycle_gate import LifecycleMode, MaintenanceDecision

    done = restart(refusal=MaintenanceDecision(active=True, mode=LifecycleMode.MAINTENANCE, operation='update',
                                               reason='an update owns the lease'))

    assert (done.code, done.closing) == (exit_codes.FAILED, 'Daecore did not restart')
    [row] = done.problems
    assert row.startswith('FAIL Daecore cannot start now — Daecore is busy with maintenance')
    assert _left_alone(done)


def test_a_restart_behind_an_uninstall_names_setup_as_the_fix(restart):
    """Setup lifts the block that an uninstall leaves. A second restart never does."""
    from daecore.daemon.uninstall_transaction import RecoveryResult, RecoveryStatus

    done = restart(refusal=RecoveryResult(RecoveryStatus.UNINSTALLED, False, 'uninstalled', disposition='uninstalled'))

    assert done.code == exit_codes.FAILED and _left_alone(done)
    assert 'run `daecore setup` to install it again' in ' '.join(done.problems)


def test_a_restart_inside_an_update_never_asks_the_gate_for_agents(restart, monkeypatch):
    """The update holds its lock until the new Daecore answers. A restart that asked for that lock would wait for itself."""
    monkeypatch.setattr('daecore.relay_support.startup.update_in_progress', mock.Mock(side_effect=AssertionError('asked')))
    done = restart(running=False)

    assert done.code == exit_codes.OK
    done.started.assert_called_once()


@pytest.mark.parametrize(('answers', 'ends', 'starts'), [
    ({}, True, True),
    ({'running': False}, False, True),
    ({'replaces': 'unproven'}, False, False),
    ({'replaces': 'refused'}, False, False),
    ({'started': False}, True, True),
])
def test_enable_runs_the_same_restart_with_the_same_refusals(restart, monkeypatch, answers, ends, starts):
    monkeypatch.setattr('daecore.enablement.enable', lambda **_kwargs: [SimpleNamespace(scope='user', status='noop')])
    done = restart(cmd_enable, **answers)

    assert (done.terminated.called, done.started.called) == (ends, starts)
    enabled = starts and answers.get('started', True)
    assert done.code == (exit_codes.OK if enabled else exit_codes.FAILED)
    assert done.closing.startswith('Daecore enabled — ' if enabled else 'Daecore did not start — it is turned on')
