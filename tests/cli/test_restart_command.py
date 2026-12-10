"""`daecore restart` — drain, terminate, respawn, fingerprint verification."""
from __future__ import annotations

import io
import tempfile
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import pytest

from daecore.cli.commands import restart as rc

# Glyph assertions ride the shared status-token canon instead of raw styling bytes.
from tests.term.shape import closing_verdicts, shape

_IDENTITY = 'daecore.relay_support.identity'
_STARTUP = 'daecore.relay_support.startup'
_START = 'start-token-read-with-the-proof'


def _statuses_for(shaped: list[str], label: str) -> set[str]:
    """Status tokens (OK/FAIL/…) shape() assigned to ``label``'s step line(s)."""
    tokens = set()
    for line in shaped:
        head, _, rest = line.partition(' ')
        if rest.startswith(label):
            tokens.add(head)
    return tokens


def _health(fingerprint, version='0.2.0'):
    return {
        'pid': 4242,
        'version': version,
        'runtime_fingerprint': fingerprint,
        'drain': {'state': 'active'},
    }


class RestartFlowTests:
    def _patches(self, tmp, *, alive=True, old_fp='aaaa1111', new_fp='bbbb2222',
                 pid=4242, terminate_ok=True, tcp_down_ok=True, spawn_ok=True,
                 daecore_health=True, process_exit_ok=True, drain='accepted',
                 candidate_version='0.3.0'):
        old_payload = (
            _health(old_fp) if daecore_health else {'version': 'x'}  # no drain → not daecore
        )
        health_sequence = iter([old_payload if alive else None, _health(new_fp)])
        return {
            '_resolve_daemon_url': mock.patch(
                'daecore.daemon.trust.resolve_endpoint',
                return_value=('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
            ),
            '_read_daemon_health': mock.patch(
                'daecore.daemon.trust.daemon_health',
                side_effect=lambda *a, **k: next(health_sequence, _health(new_fp)),
            ),
            '_tcp_alive': mock.patch(f'{_IDENTITY}.tcp_alive', return_value=alive),
            '_request_daemon_replace': mock.patch(
                'daecore.daemon.replacement.request_replacement', return_value=drain,
            ),
            # The dev environment has no installed distribution, so the real
            # probe would send None; pin it so the version claim is asserted
            # against a value the runtime actually produces.
            '_launcher_package_version': mock.patch(
                'daecore.daemon.trust.serving_version', return_value=candidate_version,
            ),
            '_pidfile_daemon_pid': mock.patch(
                'daecore.daemon.trust.owned_daemon_pid', return_value=pid,
            ),
            '_published_start_token': mock.patch(
                'daecore.daemon.trust.published_start_token', return_value=_START,
            ),
            '_terminate_pid': mock.patch(
                'daecore.daemon.replacement.terminate', return_value=terminate_ok,
            ),
            '_wait_for_tcp_down': mock.patch(
                'daecore.daemon.replacement.wait_for_endpoint_down', return_value=tcp_down_ok,
            ),
            '_wait_for_process_down': mock.patch(
                'daecore.relay_support.processes.wait_for_process_exit',
                return_value=process_exit_ok,
            ),
            '_pidfile_path': mock.patch(
                'daecore.daemon.trust.pidfile_path',
                return_value=Path(tmp) / 'daemon.pid',
            ),
            '_spawn_and_wait_with_backoff': mock.patch(
                'daecore.daemon.spawning.spawn_and_wait', return_value=spawn_ok,
            ),
        }

    def _patches_with_settlement(self, tmp, *, settled=None, **kw):
        patches = self._patches(tmp, **kw)
        if settled is not None:
            patches['_settle_abandoned_start'] = mock.patch(
                'daecore.daemon.spawning.settle_abandoned_start', return_value=settled,
            )
        return patches

    def _run(self, *, handler=rc.cmd_restart, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            patches = self._patches_with_settlement(tmp, **kw)
            mocks = {name: p.start() for name, p in patches.items()}
            try:
                code = handler(Namespace())
            finally:
                for p in patches.values():
                    p.stop()
        return code, mocks

    def _run_captured(self, **kw):
        """Like ``_run`` but captures stdout so a test can assert the rendered
        step glyph. The exit code alone never caught a false success line —
        the failure paths returned 1 while still printing ✓."""
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            patches = self._patches(tmp, **kw)
            for p in patches.values():
                p.start()
            try:
                with redirect_stdout(buf):
                    code = rc.cmd_restart(Namespace())
            finally:
                for p in patches.values():
                    p.stop()
        return code, buf.getvalue()

    def _run_streams(self, **kw):
        """Like ``_run_captured`` but also returns stderr.

        The failure guidance lines are routed to stderr on purpose, so a test
        asserting on them has to read the stream they actually land on.
        """
        out, err = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            patches = self._patches_with_settlement(tmp, **kw)
            for p in patches.values():
                p.start()
            try:
                with redirect_stdout(out), redirect_stderr(err):
                    code = rc.cmd_restart(Namespace())
            finally:
                for p in patches.values():
                    p.stop()
        return code, out.getvalue(), err.getvalue()

    def test_running_daemon_is_drained_terminated_and_respawned(self):
        code, mocks = self._run()
        assert code == 0
        # The replacement carries the candidate runtime's version so the
        # daemon can refuse a downgrade before any drain begins.
        mocks['_request_daemon_replace'].assert_called_once_with(
            '127.0.0.1', 7424, expected_pid=4242, target_version='0.3.0',
        )
        mocks['_terminate_pid'].assert_called_once_with(4242, _START)
        mocks['_spawn_and_wait_with_backoff'].assert_called_once()

    @pytest.mark.parametrize(
        ('alive', 'drain', 'spawn_ok'),
        [
            (True, 'accepted', True),
            (False, 'accepted', True),
            (True, 'unproven', True),
            (True, 'refused', True),
            (True, 'accepted', False),
        ],
    )
    def test_enable_composes_the_real_restart_and_preserves_its_refusals(
        self, alive, drain, spawn_ok,
    ):
        from types import SimpleNamespace

        from daecore.cli.commands.lifecycle import cmd_enable

        with mock.patch(
            'daecore.enablement.enable',
            return_value=[SimpleNamespace(scope='user', status='noop')],
        ):
            code, calls = self._run(
                handler=cmd_enable, alive=alive, drain=drain, spawn_ok=spawn_ok,
            )
        assert code == (0 if drain == 'accepted' and spawn_ok else 1)
        if alive and drain == 'accepted':
            calls['_terminate_pid'].assert_called_once_with(4242, _START)
        else:
            calls['_terminate_pid'].assert_not_called()
        if drain == 'accepted':
            calls['_spawn_and_wait_with_backoff'].assert_called_once()
        else:
            calls['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_a_refused_replacement_leaves_the_newer_daemon_running(self):
        # The live daemon proved it is ahead of the runtime this restart would
        # spawn. Terminating it would downgrade the serving code, so the
        # command stops at the refusal and names the verb that converges them.
        code, _out, err = self._run_streams(drain='refused')
        assert code == 1
        assert 'newer than the active runtime' in err
        assert 'daecore update' in err

    def test_a_refused_replacement_never_terminates_or_respawns(self):
        code, mocks = self._run(drain='refused')
        assert code == 1
        mocks['_terminate_pid'].assert_not_called()
        mocks['_wait_for_tcp_down'].assert_not_called()
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_unverified_candidate_version_never_terminates_or_respawns(self):
        code, mocks = self._run(candidate_version=None)
        assert code == 1
        mocks['_request_daemon_replace'].assert_not_called()
        mocks['_terminate_pid'].assert_not_called()
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_unproven_identity_never_terminates_or_respawns(self):
        code, mocks = self._run(drain='unproven')
        assert code == 1
        mocks['_terminate_pid'].assert_not_called()
        mocks['_wait_for_tcp_down'].assert_not_called()
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_success_has_one_connected_lifecycle_verdict(self):
        code, out = self._run_captured()

        assert code == 0
        closing = closing_verdicts(out)
        assert len(closing) == 1
        assert closing[0].startswith('Ready -- Daecore restarted and verified'), closing
        assert 'connected agents reconnect' in closing[0]
        assert 'restart complete' not in out

    def test_success_output_hides_internal_runtime_fingerprints(self):
        code, out = self._run_captured()

        assert code == 0
        assert 'aaaa1111' not in out
        assert 'bbbb2222' not in out
        assert ('Daecore restarted and verified') in out

    def test_stopped_daemon_is_simply_started(self):
        code, mocks = self._run(alive=False)
        assert code == 0
        mocks['_request_daemon_replace'].assert_not_called()
        mocks['_terminate_pid'].assert_not_called()
        mocks['_spawn_and_wait_with_backoff'].assert_called_once()

    def test_a_stopped_daemon_costs_no_identity_proof(self):
        # Asking a closed port who it is takes seconds on Windows and can only
        # end in no answer, so nothing listening ends the question.
        code, mocks = self._run(alive=False)
        assert code == 0
        mocks['_tcp_alive'].assert_called_once()
        mocks['_read_daemon_health'].assert_not_called()

    def test_transaction_restart_bypasses_the_mcp_update_gate(self):
        # The activation owner keeps update.lock through daemon verification.
        # Only the MCP launcher refuses demand-spawn while that lock is held;
        # the explicit restart command must still reach its lifecycle-guarded
        # spawn path or every running-daemon update deadlocks itself.
        with mock.patch(
            f'{_STARTUP}.update_in_progress',
            side_effect=AssertionError('restart consulted the MCP update gate'),
        ):
            code, mocks = self._run(alive=False)

        assert code == 0
        mocks['_spawn_and_wait_with_backoff'].assert_called_once()

    def test_lifecycle_maintenance_refuses_restart_without_deferred_claim(self):
        from daecore.lifecycle_gate import LifecycleMode, MaintenanceDecision

        refusal = MaintenanceDecision(active=True, mode=LifecycleMode.MAINTENANCE, operation='update',
                                      reason='an update owns the lease')
        output = io.StringIO()
        with mock.patch(
            'daecore.daemon.trust.resolve_endpoint',
            return_value=('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
        ), mock.patch(
            'daecore.daemon.spawn_guard.daemon_spawn_refusal',
            return_value=refusal,
        ), mock.patch(
            'daecore.daemon.spawn_guard.render_daemon_spawn_refusal',
        ) as render, redirect_stdout(output):
            code = rc.cmd_restart(Namespace())

        assert code == 1
        render.assert_called_once_with(refusal)
        rendered = output.getvalue()
        assert 'Daecore is busy with maintenance' in rendered
        assert 'deferred' not in rendered
        assert 'apply:' not in rendered

    def test_restart_behind_an_uninstall_names_setup_as_the_fix(self):
        """The block a keep-memory uninstall leaves is lifted by setup, never by a retried restart."""
        from daecore.daemon.uninstall_transaction import RecoveryResult, RecoveryStatus

        refusal = RecoveryResult(RecoveryStatus.UNINSTALLED, False, 'uninstalled', disposition='uninstalled')
        output = io.StringIO()
        with mock.patch(
            'daecore.daemon.trust.resolve_endpoint',
            return_value=('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
        ), mock.patch(
            'daecore.daemon.spawn_guard.daemon_spawn_refusal', return_value=refusal,
        ), mock.patch('daecore.daemon.spawn_guard.render_daemon_spawn_refusal'), redirect_stdout(output):
            code = rc.cmd_restart(Namespace())

        assert code == 1
        assert 'run `daecore setup` to install it again' in output.getvalue()

    def test_unconfirmed_termination_still_restarts_once_the_port_frees(self):
        # Rebinding needs the port free, not a witnessed process exit. A
        # loaded host can release the listener well before the process
        # finishes tearing down, so an unconfirmed terminate whose port DID
        # reach the stopped state must not abandon the restart.
        code, mocks = self._run(terminate_ok=False)
        assert code == 0
        mocks['_terminate_pid'].assert_called_once_with(4242, _START)
        mocks['_spawn_and_wait_with_backoff'].assert_called_once()

    def test_unconfirmed_termination_widens_the_port_wait_budget(self):
        # Kills a mutant that drops the degraded branch and reuses the window
        # that just lost the process-exit race.
        _code, mocks = self._run(terminate_ok=False)
        mocks['_wait_for_tcp_down'].assert_called_once_with(
            '127.0.0.1', 7424, rc._DEGRADED_TCP_DOWN_TIMEOUT_SEC,
        )

    def test_confirmed_termination_keeps_the_default_port_wait_budget(self):
        _code, mocks = self._run()
        mocks['_wait_for_tcp_down'].assert_called_once_with('127.0.0.1', 7424)

    def test_unconfirmed_termination_reports_the_process_was_slow_to_exit(self):
        # The flow collapses its intermediate lines on success, so a caveat
        # left on a transient step would never reach the operator. It has to
        # survive on the closing verdict.
        code, out = self._run_captured(terminate_ok=False)
        assert code == 0
        closing = [verdict for verdict in closing_verdicts(out) if verdict.startswith('Ready')]
        assert len(closing) == 1
        assert 'old pid 4242 was slow to exit' in closing[0]
        assert 'exit confirmed' in closing[0]

    def test_unconfirmed_termination_requires_a_confirmed_process_exit(self):
        # The port going down proves the LISTENER died, not the process. The
        # exit poll after the port settles is what licenses the pidfile
        # unlink and the spawn.
        _code, mocks = self._run(terminate_ok=False)
        mocks['_wait_for_process_down'].assert_called_once_with(
            4242, rc._DEGRADED_PROCESS_EXIT_TIMEOUT_SEC,
        )

    def test_confirmed_termination_skips_the_process_exit_poll(self):
        _code, mocks = self._run()
        mocks['_wait_for_process_down'].assert_not_called()

    def test_still_alive_process_after_port_release_aborts_without_spawn(self):
        # The one shape that used to create two daemons against the same
        # store: port freed, process stuck. No spawn, and the pid the
        # operator must stop is named on stderr.
        code, _out, err = self._run_streams(
            terminate_ok=False, process_exit_ok=False,
        )
        assert code == 1
        assert 'pid 4242' in err
        assert ('did not exit') in err
        assert 'pidfile was kept' in err

    def test_still_alive_process_keeps_the_pidfile_and_never_spawns(self):
        # The pidfile is the only remaining handle on the survivor; clearing
        # it would make the live process undiscoverable to every later
        # ownership check.
        with mock.patch('daecore.daemon.pidfile.remove_pidfile') as remove:
            code, mocks = self._run(terminate_ok=False, process_exit_ok=False)
        assert code == 1
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()
        remove.assert_not_called()

    def test_confirmed_termination_verdict_carries_no_lingering_caveat(self):
        # Kills a mutant that appends the caveat unconditionally and teaches
        # every clean restart to look suspicious.
        code, out = self._run_captured()
        assert code == 0
        assert 'slow to exit' not in out

    def test_port_still_bound_after_kill_aborts(self):
        code, mocks = self._run(tcp_down_ok=False)
        assert code == 1
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_unconfirmed_terminate_and_bound_port_is_the_genuine_failure(self):
        # The only remaining failure: neither fact went the right way. The
        # message must name BOTH so an operator is not sent chasing one.
        code, _out, err = self._run_streams(
            terminate_ok=False, tcp_down_ok=False, process_exit_ok=False,
        )
        assert code == 1
        assert 'is still bound after termination' in err
        assert ('did not exit') in err

    def test_unconfirmed_terminate_and_bound_port_never_spawns(self):
        code, mocks = self._run(terminate_ok=False, tcp_down_ok=False)
        assert code == 1
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_spawn_failure_exits_nonzero(self):
        code, _mocks = self._run(spawn_ok=False)
        assert code == 1

    def test_spawn_failure_names_a_pending_refresh(self):
        from daecore.config import ConfigApplicationStatus

        status = ConfigApplicationStatus(
            valid=True,
            error=None,
            authority_revision='authority-revision',
            corpus_pending=True,
            hard_refresh_required=True,
            restart_required=False,
            setup_required=False,
            actions=('daecore refresh',),
        )
        with mock.patch(
            'daecore.config.inspect_config_application',
            return_value=status,
        ):
            code, _out, err = self._run_streams(spawn_ok=False)

        assert code == 1
        assert ('Requested index/model configuration is not published') in err
        assert 'daecore refresh' in err
        assert 're-run `daecore restart`' not in err

    def test_unconfirmed_terminate_with_bound_port_renders_fail_not_false_ok(self):
        # Regression: a bare `return 1` inside `with term.task(...) as step:`
        # left __exit__ to fire the implicit stop('ok'), stamping ✓ on exactly
        # the failure path an operator most needs to read correctly. Exit code
        # was always 1; only the rendered glyph lied. The input moved when the
        # stop leg became port-authoritative -- an unconfirmed terminate alone
        # is no longer a failure -- so the guard rides the case that still is.
        code, out = self._run_captured(terminate_ok=False, tcp_down_ok=False)
        assert code == 1
        statuses = _statuses_for(shape(out), 'Draining and stopping Daecore')
        assert 'FAIL' in statuses
        assert 'OK' not in statuses

    def test_unconfirmed_terminate_with_free_port_renders_no_failure_glyph(self):
        # The mirror image of the guard above: this path now succeeds, so no
        # ✗ may be stamped on it — that would send an operator chasing a
        # restart that actually completed.
        code, out = self._run_captured(terminate_ok=False)
        assert code == 0
        assert 'FAIL' not in (_statuses_for(shape(out), 'Draining and stopping Daecore'))
        assert 'FAIL' not in _statuses_for(shape(out), 'Starting Daecore')

    def test_port_still_bound_renders_fail_not_false_ok(self):
        code, out = self._run_captured(tcp_down_ok=False)
        assert code == 1
        statuses = _statuses_for(shape(out), 'Draining and stopping Daecore')
        assert 'FAIL' in statuses
        assert 'OK' not in statuses

    def test_spawn_failure_renders_fail_not_false_ok(self):
        # Drain succeeds here, so 'Draining and stopping Daecore' is legitimately ✓;
        # the spawn step is the one that must render ✗.
        code, out = self._run_captured(spawn_ok=False)
        assert code == 1
        statuses = _statuses_for(shape(out), 'Starting Daecore')
        assert 'FAIL' in statuses
        assert 'OK' not in statuses

    def test_identity_lost_before_pid_capture_aborts_without_drain_or_spawn(self):
        code, mocks = self._run(pid=None)
        assert code == 1
        mocks['_request_daemon_replace'].assert_not_called()
        mocks['_terminate_pid'].assert_not_called()
        mocks['_wait_for_tcp_down'].assert_not_called()
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_identity_lost_never_uses_port_down_as_process_exit_proof(self):
        code, mocks = self._run(pid=None, tcp_down_ok=False)
        assert code == 1
        mocks['_terminate_pid'].assert_not_called()
        mocks['_wait_for_tcp_down'].assert_not_called()
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_untrusted_port_is_never_terminated(self):
        # Port bound, health does not answer as daecore, pidfile fails the
        # launcher's identity check: a stale pidfile plus a recycled PID
        # must not get an unrelated process killed.
        code, mocks = self._run(daecore_health=False)
        assert code == 1
        mocks['_request_daemon_replace'].assert_not_called()
        mocks['_terminate_pid'].assert_not_called()
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_an_abandoned_start_holding_the_port_is_settled_then_started(self):
        # No pidfile names the listener, so no signal is licensed; the spawn
        # election's settlement stopped the process an abandoned start left.
        code, mocks = self._run(pid=None, settled=True)
        assert code == 0
        mocks['_settle_abandoned_start'].assert_called_once_with('127.0.0.1', 7424)
        mocks['_request_daemon_replace'].assert_not_called()
        mocks['_terminate_pid'].assert_not_called()
        mocks['_spawn_and_wait_with_backoff'].assert_called_once()

    def test_an_unowned_daecore_listener_is_refused_with_the_repair_that_works(self):
        code, _out, err = self._run_streams(pid=None, settled=False)
        text = ' '.join(err.split())
        assert code == 1
        assert 'no abandoned Daecore start holds it' in text
        assert 'run `daecore disable`, then `daecore enable`' in text
        assert 'daecore setup' not in text

    def test_a_foreign_listener_is_refused_with_the_port_advice(self):
        code, _out, err = self._run_streams(daecore_health=False, settled=False)
        text = ' '.join(err.split())
        assert code == 1
        assert 'Stop the program using it' in text
        assert 'daecore disable' not in text

    def test_pidfile_identity_alone_never_licenses_a_signal(self):
        code, mocks = self._run(daecore_health=False)
        assert code == 1
        mocks['_pidfile_daemon_pid'].assert_not_called()
        mocks['_request_daemon_replace'].assert_not_called()
        mocks['_terminate_pid'].assert_not_called()
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()
    def test_pidfile_ownership_is_bound_to_the_observed_health_pid(self):
        code, mocks = self._run()

        assert code == 0
        mocks['_pidfile_daemon_pid'].assert_called_once_with(
            '127.0.0.1', 7424, health=_health('aaaa1111'),
        )
