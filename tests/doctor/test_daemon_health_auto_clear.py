"""B4d coverage — daemon-health stale-runtime remediation.

Two surfaces under test:

1.  Host-align markers remain readable as operator evidence, but they do
    not mask a still-running stale daemon.
2.  ``_remediate_daemon_health_stale_fp`` is registered at
    ``SafetyTier.AUTO`` (no longer UNFIXABLE) and stops stale listeners
    before refreshing host alignment state.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _seed_marker(home: Path, fingerprint: str, epoch: int) -> Path:
    state = home / 'state'
    state.mkdir(parents=True, exist_ok=True)
    marker = state / 'last-host-align.json'
    marker.write_text(
        json.dumps(
            {
                'timestamp': '2026-05-26T00:00:00+00:00',
                'epoch': epoch,
                'fingerprint': fingerprint,
                'changed': 1,
            },
            sort_keys=True,
        ),
        encoding='utf-8',
    )
    return marker


class DaemonHealthAutoClearTests:
    def test_marker_fresh_and_pinned_is_detectable(
        self, monkeypatch, tmp_path,
    ):
        """Fresh marker pinned to current fp is still readable."""
        from daecore.doctor import checks as doctor_checks

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        (tmp_path / 'home').mkdir()
        monkeypatch.setattr(doctor_checks, 'runtime_fingerprint', lambda: 'fp-current')
        _seed_marker(tmp_path / 'home', 'fp-current', 1748131200)
        # Pin time.time inside the checks module so the marker reads fresh.
        monkeypatch.setattr(
            doctor_checks.time, 'time', lambda: 1748131260.0,
        )

        assert doctor_checks._host_align_marker_fresh('fp-current') is True

    def test_fresh_marker_does_not_mask_stale_live_daemon(
        self, monkeypatch, tmp_path,
    ):
        """A fresh marker is not a substitute for stopping the stale process."""
        from daecore.doctor import checks as doctor_checks

        class _Socket:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class _Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, _limit):
                return json.dumps({
                    'version': '0.1.0',
                    'runtime_fingerprint': 'fp-old',
                    'drain': {'state': 'active'},
                }).encode('utf-8')

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        monkeypatch.setenv('DAECORE_DAEMON_PORT', '7424')
        (tmp_path / 'home').mkdir()
        _seed_marker(tmp_path / 'home', 'fp-current', 1748131200)
        monkeypatch.setattr(doctor_checks, 'runtime_fingerprint', lambda: 'fp-current')
        monkeypatch.setattr(doctor_checks.time, 'time', lambda: 1748131260.0)
        monkeypatch.setattr('socket.create_connection', lambda *args, **kwargs: _Socket())
        monkeypatch.setattr('urllib.request.urlopen', lambda *args, **kwargs: _Response())

        _finding = doctor_checks._check_daemon_http_health()
        name, status, message = _finding.name, _finding.status, _finding.message
        assert name == 'daemon-health'
        # A running-but-stale daemon is the daemon's applicable-but-DEGRADED
        # case: loud ACTIVATION, not a non-blocking WARN.
        assert status == 'ACTIVATION'
        assert 'stale runtime fingerprint' in message

    def test_marker_with_wrong_fingerprint_does_not_clear(
        self, monkeypatch, tmp_path,
    ):
        """Marker fingerprint != current → stale WARN should stick."""
        from daecore.doctor import checks as doctor_checks

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        (tmp_path / 'home').mkdir()
        _seed_marker(tmp_path / 'home', 'fp-old', 1748131200)
        monkeypatch.setattr(
            doctor_checks.time, 'time', lambda: 1748131260.0,
        )

        assert doctor_checks._host_align_marker_fresh('fp-current') is False

    def test_marker_beyond_ttl_does_not_clear(self, monkeypatch, tmp_path):
        """Marker older than 24h ttl → no auto-clear."""
        from daecore.doctor import checks as doctor_checks

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        (tmp_path / 'home').mkdir()
        # epoch is 25h before "now" → outside the 24h TTL window.
        _seed_marker(tmp_path / 'home', 'fp-current', 1748131200)
        monkeypatch.setattr(
            doctor_checks.time, 'time', lambda: 1748131200 + (25 * 3600),
        )

        assert doctor_checks._host_align_marker_fresh('fp-current') is False

    def test_absent_marker_returns_false(self, monkeypatch, tmp_path):
        from daecore.doctor import checks as doctor_checks

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'no-home'))
        assert doctor_checks._host_align_marker_fresh('fp-current') is False


class DaemonHealthRemediationTierTests:
    def test_remediation_tier_is_auto_not_unfixable(self):
        """Tier flip from UNFIXABLE → AUTO is the contract for B4d."""
        from daecore.doctor.remediation import REMEDIATION_REGISTRY, SafetyTier

        entry = REMEDIATION_REGISTRY['daemon-health']
        assert entry.tier is SafetyTier.AUTO
        assert entry.fn is not None
        assert 'unfixable' not in entry.description.lower()

    def test_remediation_dry_run_returns_fixed(self, tmp_path):
        from daecore.doctor.remediation import (
            RemediationContext,
            _remediate_daemon_health_stale_fp,
        )

        ctx = RemediationContext(project_root=tmp_path, yes=True, dry_run=True)
        outcome = _remediate_daemon_health_stale_fp(ctx)
        assert outcome.status == 'fixed'
        assert 'dry-run' in outcome.detail

    def test_remediation_stops_stale_daemon_even_when_marker_already_pinned(
        self, monkeypatch, tmp_path,
    ):
        """Pinned marker must not short-circuit killing a still-running stale daemon."""
        from daecore.doctor.remediation import (
            RemediationContext,
            _remediate_daemon_health_stale_fp,
        )
        from daecore.operations.host_align import HostAlignReport

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        (tmp_path / 'home').mkdir()
        from daecore.daemon import identity as ident_mod

        monkeypatch.setattr(ident_mod, 'runtime_fingerprint', lambda: 'fp-current')
        _seed_marker(tmp_path / 'home', 'fp-current', 1748131200)

        terminated: list[int] = []
        align_calls: list[object] = []

        monkeypatch.setattr(
            'daecore.doctor.remediation._current_stale_daemon_pid',
            lambda: 4321,
            raising=False,
        )
        monkeypatch.setattr(
            'daecore.doctor.remediation._terminate_pid',
            lambda pid, timeout=5.0: terminated.append(pid),
            raising=False,
        )
        monkeypatch.setattr(
            'daecore.operations.host_align.default_host_config_paths',
            lambda project_root: [project_root / 'host.json'],
        )

        def _align(paths, *, apply, **_kwargs):  # noqa: A002
            align_calls.append((tuple(paths), apply))
            return HostAlignReport(hosts=[])

        monkeypatch.setattr('daecore.operations.host_align.align_hosts', _align)

        marker_writes: list[tuple[int, str]] = []
        monkeypatch.setattr(
            'daecore.operations.host_align._write_align_marker',
            lambda changed, fingerprint: marker_writes.append((changed, fingerprint)),
        )

        ctx = RemediationContext(project_root=tmp_path, yes=True, dry_run=False)
        outcome = _remediate_daemon_health_stale_fp(ctx)
        assert outcome.status == 'fixed'
        assert terminated == [4321]
        assert align_calls == [((tmp_path / 'host.json',), True)]
        assert marker_writes == [(0, 'fp-current')]

    def test_remediation_prompts_when_stale_daemon_pid_is_unknown(
        self, monkeypatch, tmp_path,
    ):
        """A stale listener without PID evidence must not be reported fixed."""
        from daecore.doctor.remediation import (
            RemediationContext,
            StaleDaemonPidUnavailable,
            _remediate_daemon_health_stale_fp,
        )

        def _raise_no_pid():
            raise StaleDaemonPidUnavailable('no pid for stale daemon')

        monkeypatch.setattr(
            'daecore.doctor.remediation._current_stale_daemon_pid',
            _raise_no_pid,
        )

        ctx = RemediationContext(project_root=tmp_path, yes=True, dry_run=False)
        outcome = _remediate_daemon_health_stale_fp(ctx)
        assert outcome.status == 'prompt-required'
        assert 'no pid for stale daemon' in outcome.detail

    def test_stale_probe_refuses_bound_listener_without_health_payload(
        self, monkeypatch,
    ):
        """A bound daemon port without parseable health cannot be marker-fixed."""
        from daecore.doctor import remediation
        from daecore.doctor.remediation import StaleDaemonPidUnavailable

        monkeypatch.setattr(remediation, '_daemon_port', lambda: 7424)
        monkeypatch.setattr(remediation, '_daemon_port_bound', lambda host, port: True)
        monkeypatch.setattr(remediation, '_daemon_health_payload', lambda host, port: None)

        try:
            remediation._current_stale_daemon_pid()
        except StaleDaemonPidUnavailable as exc:
            assert 'refusing marker-only remediation' in str(exc)
        else:
            raise AssertionError('bound unhealthy listener must not look remediated')


__all__ = []
