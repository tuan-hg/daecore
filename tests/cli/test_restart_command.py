"""`daecore restart` — drain, terminate, respawn, fingerprint verification."""
from __future__ import annotations

import io
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from daecore.cli import restart_commands as rc

# The shape harness lives under tests/term/; make the `tests` package importable
# from this (package-less) tests/cli module so glyph assertions ride the shared
# status-token canon instead of raw styling bytes.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from tests.term.shape import shape  # noqa: E402

_LAUNCHER = 'daecore.scripts.mcp_launcher'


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
        'version': version,
        'runtime_fingerprint': fingerprint,
        'drain': {'state': 'active'},
    }


class RestartFlowTests(unittest.TestCase):
    def _patches(self, tmp, *, alive=True, old_fp='aaaa1111', new_fp='bbbb2222',
                 pid=4242, terminate_ok=True, tcp_down_ok=True, spawn_ok=True,
                 daecore_health=True, pidfile_claims=True, process_exit_ok=True):
        old_payload = (
            _health(old_fp) if daecore_health else {'version': 'x'}  # no drain → not daecore
        )
        health_sequence = iter([old_payload if alive else None, _health(new_fp)])
        return {
            '_resolve_daemon_url': mock.patch(
                f'{_LAUNCHER}._resolve_daemon_url',
                return_value=('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
            ),
            '_read_daemon_health': mock.patch(
                f'{_LAUNCHER}._read_daemon_health',
                side_effect=lambda *a, **k: next(health_sequence, _health(new_fp)),
            ),
            '_pidfile_claims_daemon': mock.patch(
                f'{_LAUNCHER}._pidfile_claims_daemon', return_value=pidfile_claims,
            ),
            '_tcp_alive': mock.patch(f'{_LAUNCHER}._tcp_alive', return_value=alive),
            '_request_daemon_replace': mock.patch(
                f'{_LAUNCHER}._request_daemon_replace', return_value=True,
            ),
            '_pidfile_daemon_pid': mock.patch(
                f'{_LAUNCHER}._pidfile_daemon_pid', return_value=pid,
            ),
            '_terminate_pid': mock.patch(
                f'{_LAUNCHER}._terminate_pid', return_value=terminate_ok,
            ),
            '_wait_for_tcp_down': mock.patch(
                f'{_LAUNCHER}._wait_for_tcp_down', return_value=tcp_down_ok,
            ),
            '_wait_for_process_down': mock.patch(
                f'{_LAUNCHER}._wait_for_process_down',
                return_value=process_exit_ok,
            ),
            '_pidfile_path': mock.patch(
                f'{_LAUNCHER}._pidfile_path',
                return_value=Path(tmp) / 'daemon.pid',
            ),
            '_spawn_and_wait_with_backoff': mock.patch(
                f'{_LAUNCHER}._spawn_and_wait_with_backoff', return_value=spawn_ok,
            ),
        }

    def _run(self, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            patches = self._patches(tmp, **kw)
            mocks = {name: p.start() for name, p in patches.items()}
            try:
                code = rc.cmd_restart(Namespace())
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
            patches = self._patches(tmp, **kw)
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
        self.assertEqual(code, 0)
        mocks['_request_daemon_replace'].assert_called_once()
        mocks['_terminate_pid'].assert_called_once_with(4242)
        mocks['_spawn_and_wait_with_backoff'].assert_called_once()

    def test_success_has_one_connected_lifecycle_verdict(self):
        code, out = self._run_captured()

        self.assertEqual(code, 0)
        closing = [
            line.strip()
            for line in out.splitlines()
            if line.startswith((
                '  Ready', '  Success!', '  Needs attention', '  Failed',
            ))
        ]
        self.assertEqual(len(closing), 1)
        self.assertTrue(
            closing[0].startswith('Ready -- daemon restarted and verified in '),
            closing,
        )
        self.assertIn('connected relays reattach', closing[0])
        self.assertNotIn('restart complete', out)

    def test_success_output_hides_internal_runtime_fingerprints(self):
        code, out = self._run_captured()

        self.assertEqual(code, 0)
        self.assertNotIn('aaaa1111', out)
        self.assertNotIn('bbbb2222', out)
        self.assertIn('daemon restarted and verified', out)

    def test_stopped_daemon_is_simply_started(self):
        code, mocks = self._run(alive=False)
        self.assertEqual(code, 0)
        mocks['_request_daemon_replace'].assert_not_called()
        mocks['_terminate_pid'].assert_not_called()
        mocks['_spawn_and_wait_with_backoff'].assert_called_once()

    def test_lifecycle_maintenance_refuses_restart_without_deferred_claim(self):
        refusal = object()
        output = io.StringIO()
        with mock.patch(
            f'{_LAUNCHER}._resolve_daemon_url',
            return_value=('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
        ), mock.patch(
            'daecore.daemon.spawn_guard.daemon_spawn_refusal',
            return_value=refusal,
        ), mock.patch(
            'daecore.daemon.spawn_guard.render_daemon_spawn_refusal',
        ) as render, redirect_stdout(output):
            code = rc.cmd_restart(Namespace())

        self.assertEqual(code, 1)
        render.assert_called_once_with(refusal)
        rendered = output.getvalue()
        self.assertIn('restart refused while lifecycle maintenance is active', rendered)
        self.assertNotIn('deferred', rendered)
        self.assertNotIn('apply:', rendered)

    def test_unconfirmed_termination_still_restarts_once_the_port_frees(self):
        # Rebinding needs the port free, not a witnessed process exit. A
        # loaded host can release the listener well before the process
        # finishes tearing down, so an unconfirmed terminate whose port DID
        # reach the stopped state must not abandon the restart.
        code, mocks = self._run(terminate_ok=False)
        self.assertEqual(code, 0)
        mocks['_terminate_pid'].assert_called_once_with(4242)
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
        # The rail collapses its intermediate lines on success, so a caveat
        # left on a transient step would never reach the operator. It has to
        # survive on the closing verdict.
        code, out = self._run_captured(terminate_ok=False)
        self.assertEqual(code, 0)
        closing = [line for line in out.splitlines() if line.startswith('  Ready')]
        self.assertEqual(len(closing), 1)
        self.assertIn('old pid 4242 was slow to exit', closing[0])
        self.assertIn('exit confirmed', closing[0])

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
        self.assertEqual(code, 1)
        self.assertIn('pid 4242', err)
        self.assertIn('did not exit', err)
        self.assertIn('pidfile was kept', err)

    def test_still_alive_process_keeps_the_pidfile_and_never_spawns(self):
        # The pidfile is the only remaining handle on the survivor; clearing
        # it would make the live process undiscoverable to every later
        # ownership check.
        code, mocks = self._run(terminate_ok=False, process_exit_ok=False)
        self.assertEqual(code, 1)
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()
        mocks['_pidfile_path'].assert_not_called()

    def test_confirmed_termination_verdict_carries_no_lingering_caveat(self):
        # Kills a mutant that appends the caveat unconditionally and teaches
        # every clean restart to look suspicious.
        code, out = self._run_captured()
        self.assertEqual(code, 0)
        self.assertNotIn('slow to exit', out)

    def test_port_still_bound_after_kill_aborts(self):
        code, mocks = self._run(tcp_down_ok=False)
        self.assertEqual(code, 1)
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_unconfirmed_terminate_and_bound_port_is_the_genuine_failure(self):
        # The only remaining failure: neither fact went the right way. The
        # message must name BOTH so an operator is not sent chasing one.
        code, _out, err = self._run_streams(terminate_ok=False, tcp_down_ok=False)
        self.assertEqual(code, 1)
        self.assertIn('is still bound after termination', err)
        self.assertIn('did not terminate', err)

    def test_unconfirmed_terminate_and_bound_port_never_spawns(self):
        code, mocks = self._run(terminate_ok=False, tcp_down_ok=False)
        self.assertEqual(code, 1)
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_spawn_failure_exits_nonzero(self):
        code, _mocks = self._run(spawn_ok=False)
        self.assertEqual(code, 1)

    def test_spawn_failure_names_a_pending_refresh(self):
        from daecore.config.application import ConfigApplicationStatus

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
            'daecore.config.application.inspect_config_application',
            return_value=status,
        ):
            code, _out, err = self._run_streams(spawn_ok=False)

        self.assertEqual(code, 1)
        self.assertIn('requested index/model configuration is not published', err)
        self.assertIn('daecore refresh', err)
        self.assertNotIn('re-run `daecore restart`', err)

    def test_unconfirmed_terminate_with_bound_port_renders_fail_not_false_ok(self):
        # Regression: a bare `return 1` inside `with term.task(...) as step:`
        # left __exit__ to fire the implicit stop('ok'), stamping ✓ on exactly
        # the failure path an operator most needs to read correctly. Exit code
        # was always 1; only the rendered glyph lied. The input moved when the
        # stop leg became port-authoritative -- an unconfirmed terminate alone
        # is no longer a failure -- so the guard rides the case that still is.
        code, out = self._run_captured(terminate_ok=False, tcp_down_ok=False)
        self.assertEqual(code, 1)
        statuses = _statuses_for(shape(out), 'Draining and stopping daemon')
        self.assertIn('FAIL', statuses)
        self.assertNotIn('OK', statuses)

    def test_unconfirmed_terminate_with_free_port_renders_no_failure_glyph(self):
        # The mirror image of the guard above: this path now succeeds, so no
        # ✗ may be stamped on it — that would send an operator chasing a
        # restart that actually completed.
        code, out = self._run_captured(terminate_ok=False)
        self.assertEqual(code, 0)
        self.assertNotIn('FAIL', _statuses_for(shape(out), 'Draining and stopping daemon'))
        self.assertNotIn('FAIL', _statuses_for(shape(out), 'Spawning daemon'))

    def test_port_still_bound_renders_fail_not_false_ok(self):
        code, out = self._run_captured(tcp_down_ok=False)
        self.assertEqual(code, 1)
        statuses = _statuses_for(shape(out), 'Draining and stopping daemon')
        self.assertIn('FAIL', statuses)
        self.assertNotIn('OK', statuses)

    def test_spawn_failure_renders_fail_not_false_ok(self):
        # Drain succeeds here, so 'Draining and stopping daemon' is legitimately ✓;
        # the spawn step is the one that must render ✗.
        code, out = self._run_captured(spawn_ok=False)
        self.assertEqual(code, 1)
        statuses = _statuses_for(shape(out), 'Spawning daemon')
        self.assertIn('FAIL', statuses)
        self.assertNotIn('OK', statuses)

    def test_no_live_pidfile_skips_terminate_and_falls_through_to_wait(self):
        # Kills: cmd_restart's `if pid is not None and not
        # _terminate_pid(pid)` guard regressing to call _terminate_pid(None)
        # or to skip the wait-for-tcp-down fall-through entirely when no
        # live pidfile claims the port. Every other fixture hardcodes
        # pid=4242; this is the only test driving the pid=None branch.
        code, mocks = self._run(pid=None)
        self.assertEqual(code, 0)
        mocks['_terminate_pid'].assert_not_called()
        mocks['_wait_for_tcp_down'].assert_called_once_with('127.0.0.1', 7424)
        mocks['_spawn_and_wait_with_backoff'].assert_called_once()

    def test_no_live_pidfile_and_port_still_bound_aborts(self):
        # Kills: a mutant that ignores _wait_for_tcp_down's return value on
        # the pid=None path specifically (e.g. always falls through to
        # spawn once pid is None, instead of aborting when the port never
        # frees). Distinct from test_port_still_bound_after_kill_aborts,
        # which covers the same guard on the pid-known/_terminate_pid path.
        code, mocks = self._run(pid=None, tcp_down_ok=False)
        self.assertEqual(code, 1)
        mocks['_terminate_pid'].assert_not_called()
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_untrusted_port_is_never_terminated(self):
        # Port bound, health does not answer as daecore, pidfile fails the
        # launcher's identity check: a stale pidfile plus a recycled PID
        # must not get an unrelated process killed.
        code, mocks = self._run(daecore_health=False, pidfile_claims=False)
        self.assertEqual(code, 1)
        mocks['_request_daemon_replace'].assert_not_called()
        mocks['_terminate_pid'].assert_not_called()
        mocks['_spawn_and_wait_with_backoff'].assert_not_called()

    def test_trusted_pidfile_allows_restart_when_health_is_not_daecore(self):
        # Health unreadable/foreign but the pidfile passes the full identity
        # check (interpreter, config, fingerprint) — the launcher's own
        # recovery trust gate — so the restart may proceed.
        code, mocks = self._run(daecore_health=False, pidfile_claims=True)
        self.assertEqual(code, 0)
        mocks['_request_daemon_replace'].assert_not_called()  # no daecore health → no drain
        mocks['_terminate_pid'].assert_called_once_with(4242)
        mocks['_spawn_and_wait_with_backoff'].assert_called_once()


if __name__ == '__main__':
    unittest.main()
