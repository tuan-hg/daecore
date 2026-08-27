"""Stale-daemon replacement action behavior.

Stopping the proven stale listener is the whole repair: demand-start
relaunches from ``runtime/current`` through the stable relay, and
host-configuration drift belongs to the setup drift checks and `daecore
setup` — this action rewrites no host file.
"""
from __future__ import annotations


class DaemonHealthActionTests:
    def test_action_dry_run_resolves_the_listener_without_terminating_it(
        self, monkeypatch, tmp_path,
    ):
        from daecore.assurance.repair.actions.contracts import RemediationContext
        from daecore.assurance.repair.actions.daemon import (
            _remediate_daemon_health_stale_fp,
        )

        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon._current_stale_daemon_pid',
            lambda: 4321,
        )
        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon._terminate_pid',
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError('dry-run must not terminate a process'),
            ),
        )
        ctx = RemediationContext(project_root=tmp_path, yes=True, dry_run=True)
        outcome = _remediate_daemon_health_stale_fp(ctx)
        assert outcome.status == 'fixed'
        assert 'dry-run' in outcome.detail
        assert 'PID 4321' in outcome.detail

    def test_action_dry_run_does_not_claim_an_absent_listener_was_repaired(
        self, monkeypatch, tmp_path,
    ):
        from daecore.assurance.repair.actions.contracts import RemediationContext
        from daecore.assurance.repair.actions.daemon import (
            _remediate_daemon_health_stale_fp,
        )

        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon._current_stale_daemon_pid',
            lambda: None,
        )
        ctx = RemediationContext(project_root=tmp_path, yes=True, dry_run=True)
        outcome = _remediate_daemon_health_stale_fp(ctx)
        assert outcome.status == 'noop'

    def test_action_stops_the_proven_stale_daemon_and_nothing_else(
        self, monkeypatch, tmp_path,
    ):
        from daecore.assurance.repair.actions.contracts import RemediationContext
        from daecore.assurance.repair.actions.daemon import (
            _remediate_daemon_health_stale_fp,
        )

        terminated: list[int] = []
        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon._current_stale_daemon_pid',
            lambda: 4321,
            raising=False,
        )
        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon._terminate_pid',
            lambda pid, timeout=5.0: terminated.append(pid),
            raising=False,
        )
        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon._daemon_port',
            lambda: 7424,
        )
        replacement_requests: list[tuple[str, int]] = []
        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon.'
            '_request_versioned_daemon_replacement',
            lambda host, port: replacement_requests.append((host, port)),
        )

        ctx = RemediationContext(project_root=tmp_path, yes=True, dry_run=False)
        outcome = _remediate_daemon_health_stale_fp(ctx)
        assert outcome.status == 'fixed'
        assert replacement_requests == [('127.0.0.1', 7424)]
        assert terminated == [4321]
        assert 'stopped stale daemon PID 4321' in outcome.detail

    def test_action_does_not_terminate_when_a_newer_daemon_refuses_replacement(
        self, monkeypatch, tmp_path,
    ):
        from daecore.assurance.repair.actions.contracts import (
            RemediationContext,
            RemediationOutcome,
        )
        from daecore.assurance.repair.actions.daemon import (
            _remediate_daemon_health_stale_fp,
        )

        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon._current_stale_daemon_pid',
            lambda: 4321,
        )
        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon.'
            '_request_versioned_daemon_replacement',
            lambda _host, _port: RemediationOutcome(
                'error', 'newer daemon refused replacement',
            ),
        )
        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon._terminate_pid',
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError('a refused replacement must not terminate'),
            ),
        )

        ctx = RemediationContext(project_root=tmp_path, yes=True, dry_run=False)
        outcome = _remediate_daemon_health_stale_fp(ctx)
        assert outcome.status == 'error'
        assert 'refused replacement' in outcome.detail

    def test_action_reports_a_replacement_request_failure_without_terminating(
        self, monkeypatch, tmp_path,
    ):
        from daecore.assurance.repair.actions.contracts import RemediationContext
        from daecore.assurance.repair.actions.daemon import (
            _remediate_daemon_health_stale_fp,
        )

        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon._current_stale_daemon_pid',
            lambda: 4321,
        )
        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon.'
            '_request_versioned_daemon_replacement',
            lambda _host, _port: (_ for _ in ()).throw(
                OSError('administrative boundary unavailable'),
            ),
        )
        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon._terminate_pid',
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError('a failed request must not terminate'),
            ),
        )

        ctx = RemediationContext(project_root=tmp_path, yes=True, dry_run=False)
        outcome = _remediate_daemon_health_stale_fp(ctx)
        assert outcome.status == 'error'
        assert 'administrative boundary unavailable' in outcome.detail

    def test_action_noops_when_no_stale_daemon_is_listening(
        self, monkeypatch, tmp_path,
    ):
        from daecore.assurance.repair.actions.contracts import RemediationContext
        from daecore.assurance.repair.actions.daemon import (
            _remediate_daemon_health_stale_fp,
        )

        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon._current_stale_daemon_pid',
            lambda: None,
            raising=False,
        )

        ctx = RemediationContext(project_root=tmp_path, yes=True, dry_run=False)
        outcome = _remediate_daemon_health_stale_fp(ctx)
        assert outcome.status == 'noop'
        assert 'nothing to replace' in outcome.detail

    def test_action_prompts_when_stale_daemon_pid_is_unknown(
        self, monkeypatch, tmp_path,
    ):
        """A stale listener without PID evidence must not be reported fixed."""
        from daecore.assurance.repair.actions.contracts import RemediationContext
        from daecore.assurance.repair.actions.daemon import (
            StaleDaemonPidUnavailable,
            _remediate_daemon_health_stale_fp,
        )

        def _raise_no_pid():
            raise StaleDaemonPidUnavailable('no pid for stale daemon')

        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon._current_stale_daemon_pid',
            _raise_no_pid,
        )

        ctx = RemediationContext(project_root=tmp_path, yes=True, dry_run=False)
        outcome = _remediate_daemon_health_stale_fp(ctx)
        assert outcome.status == 'prompt-required'
        assert 'no pid for stale daemon' in outcome.detail

    def test_action_refuses_when_the_listener_changed_after_planning(
        self, monkeypatch, tmp_path,
    ):
        """A different PID at apply time means the plan's preimage is stale."""
        from daecore.assurance.repair.actions.contracts import RemediationContext
        from daecore.assurance.repair.actions.daemon import (
            _remediate_daemon_health_stale_fp,
        )

        pids = iter([4321, 9999])
        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon._current_stale_daemon_pid',
            lambda: next(pids),
            raising=False,
        )
        monkeypatch.setattr(
            'daecore.assurance.repair.actions.daemon._terminate_pid',
            lambda pid, timeout=5.0: (_ for _ in ()).throw(
                AssertionError('must not terminate an unplanned pid'),
            ),
            raising=False,
        )

        ctx = RemediationContext(project_root=tmp_path, yes=True, dry_run=False)
        outcome = _remediate_daemon_health_stale_fp(ctx)
        assert outcome.status == 'error'
        assert 'changed after remediation planning' in outcome.detail

    def test_stale_probe_refuses_bound_listener_without_health_payload(
        self, monkeypatch,
    ):
        """A bound daemon port without parseable health cannot be marker-fixed."""
        from daecore.assurance.repair.actions import daemon as actions
        from daecore.assurance.repair.actions.daemon import StaleDaemonPidUnavailable

        monkeypatch.setattr(actions, '_daemon_port', lambda: 7424)
        monkeypatch.setattr(actions, '_daemon_port_bound', lambda host, port: True)
        monkeypatch.setattr(actions, '_daemon_health_payload', lambda host, port: None)

        try:
            actions._current_stale_daemon_pid()
        except StaleDaemonPidUnavailable as exc:
            assert 'refusing marker-only remediation' in str(exc)
        else:
            raise AssertionError('bound unhealthy listener must not look remediated')


__all__ = []
