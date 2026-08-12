"""`seed-drift` doctor check: WARN when the pipx seed and the active runtime
carry different base versions (an external install changed the seed behind
the pointer redirect); SKIP when not launched through the pipx entry or the
seed is unreadable; OK when they agree. Pure filesystem probe — no network.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.daemon import update  # noqa: E402
from daecore.doctor import checks  # noqa: E402


def _seed_venv(tmp_path: Path, version: str) -> Path:
    venv = tmp_path / 'seed'
    site = venv / 'Lib' / 'site-packages'
    (site / f'daecore-{version}.dist-info').mkdir(parents=True)
    (site / '_daecore_entry.py').write_text(
        'LAUNCHER_PROTOCOL_VERSION = 2\n', encoding='utf-8',
    )
    return venv


def test_not_stub_launched_is_skip(monkeypatch):
    monkeypatch.delenv(update.SEED_ENV_VAR, raising=False)
    finding = checks._check_seed_drift()
    assert finding.status == 'SKIP'
    assert 'seed unknown' in finding.message


def test_drift_is_warn_with_versions_and_fix(monkeypatch, tmp_path):
    monkeypatch.setenv(update.SEED_ENV_VAR, str(_seed_venv(tmp_path, '2.0.0')))
    with patch.object(update, '_current_package_version', return_value='1.0.0'):
        finding = checks._check_seed_drift()
    assert finding.status == 'WARN'
    assert '2.0.0' in finding.message
    assert '1.0.0' in finding.message
    assert 'newer than' in finding.message
    assert 'daecore update' in finding.message


def test_older_seed_is_ok_steady_state(monkeypatch, tmp_path):
    # A seed trailing the runtime is the designed steady state of
    # side-by-side updates (the updater never touches the seed venv) —
    # it must read OK, never a permanent unresolvable WARN.
    monkeypatch.setenv(update.SEED_ENV_VAR, str(_seed_venv(tmp_path, '0.9.0')))
    with patch.object(update, '_current_package_version', return_value='1.0.0'):
        finding = checks._check_seed_drift()
    assert finding.status == 'OK'
    assert 'not a second Daecore runtime' in finding.message


def test_outdated_launcher_protocol_is_warn_even_when_seed_version_matches(
    monkeypatch, tmp_path,
):
    venv = _seed_venv(tmp_path, '1.0.0')
    (venv / 'Lib' / 'site-packages' / '_daecore_entry.py').write_text(
        'LAUNCHER_PROTOCOL_VERSION = 1\n', encoding='utf-8',
    )
    monkeypatch.setenv(update.SEED_ENV_VAR, str(venv))

    with patch.object(update, '_current_package_version', return_value='1.0.0'):
        finding = checks._check_seed_drift()

    assert finding.status == 'WARN'
    assert 'protocol 1' in finding.message
    assert 'daecore update' in finding.message


def test_matching_seed_is_ok(monkeypatch, tmp_path):
    monkeypatch.setenv(update.SEED_ENV_VAR, str(_seed_venv(tmp_path, '1.0.0')))
    with patch.object(update, '_current_package_version', return_value='1.0.0'):
        finding = checks._check_seed_drift()
    assert finding.status == 'OK'


def test_source_build_of_same_release_is_ok(monkeypatch, tmp_path):
    # `+src<hash>` local label = a variant of the same release, not drift.
    monkeypatch.setenv(update.SEED_ENV_VAR, str(_seed_venv(tmp_path, '1.0.0')))
    with patch.object(
        update, '_current_package_version', return_value='1.0.0+srcdeadbeef',
    ):
        finding = checks._check_seed_drift()
    assert finding.status == 'OK'


def test_unreadable_seed_is_skip(monkeypatch, tmp_path):
    venv = tmp_path / 'seed'
    (venv / 'Lib' / 'site-packages').mkdir(parents=True)
    monkeypatch.setenv(update.SEED_ENV_VAR, str(venv))
    finding = checks._check_seed_drift()
    assert finding.status == 'SKIP'
    assert 'could not read' in finding.message
