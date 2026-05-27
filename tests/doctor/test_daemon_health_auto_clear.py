"""B4d coverage — host-align marker auto-clears `daemon-health` stale WARN.

Two surfaces under test:

1.  ``_check_daemon_http_health`` short-circuits stale-fingerprint WARN
    to OK when a fresh marker pinned to the current fingerprint exists.
2.  ``_remediate_daemon_health_stale_fp`` is registered at
    ``SafetyTier.AUTO`` (no longer UNFIXABLE) and runs the marker /
    align flow when invoked by ``daecore doctor --fix``.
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
                'timestamp': '2026-05-26T00:00:00Z',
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
    def test_marker_fresh_and_pinned_clears_stale_fingerprint(
        self, monkeypatch, tmp_path,
    ):
        """Fresh marker pinned to current fp → WARN auto-clears to OK."""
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

    def test_remediation_noop_when_marker_already_pinned(
        self, monkeypatch, tmp_path,
    ):
        """Fresh, fingerprint-matched marker → fn is a no-op (no spurious align run)."""
        from daecore.doctor.remediation import (
            RemediationContext,
            _remediate_daemon_health_stale_fp,
        )

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        (tmp_path / 'home').mkdir()
        # Force a known fingerprint and seed the marker.
        from daecore.daemon import identity as ident_mod

        monkeypatch.setattr(ident_mod, 'runtime_fingerprint', lambda: 'fp-current')
        _seed_marker(tmp_path / 'home', 'fp-current', 1748131200)

        # Trap any attempt to actually call align_hosts so the noop path is proven.
        called = []

        def _explode_align(*args, **kwargs):  # noqa: ARG001
            called.append(1)
            raise AssertionError('align_hosts must not be called on noop path')

        monkeypatch.setattr(
            'daecore.operations.host_align.align_hosts', _explode_align,
        )

        ctx = RemediationContext(project_root=tmp_path, yes=True, dry_run=False)
        outcome = _remediate_daemon_health_stale_fp(ctx)
        assert outcome.status == 'noop'
        assert called == []


__all__ = []
