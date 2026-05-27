"""Coverage for the `daecore-on-path` doctor check.

Three branches: shim on PATH (OK), shim on disk but not on PATH (WARN with
remediation command), shim not installed anywhere (SKIP).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.checks import _check_daecore_on_path  # noqa: E402


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    """Redirect `Path.home()` so the disk lookup is sandboxed per test."""
    home = tmp_path / '_home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    return home


class DaecoreOnPathTests:
    """Three branches of the PATH check."""

    def test_shim_on_path_returns_ok(self, monkeypatch, tmp_path):
        fake_shim = tmp_path / 'daecore-fake-on-path'
        fake_shim.touch()
        monkeypatch.setattr(
            shutil, 'which',
            lambda cmd: str(fake_shim) if cmd == 'daecore' else None,
        )
        _finding_1 = _check_daecore_on_path()
        name, status, detail = _finding_1.name, _finding_1.status, _finding_1.message
        assert name == 'daecore-on-path'
        assert status == 'OK'
        assert str(fake_shim) in detail

    def test_shim_on_disk_but_not_on_path_returns_warn(
        self, monkeypatch, fake_home,
    ):
        monkeypatch.setattr(shutil, 'which', lambda cmd: None)
        if sys.platform == 'win32':
            shim = fake_home / '.local' / 'bin' / 'daecore.exe'
        else:
            shim = fake_home / '.local' / 'bin' / 'daecore'
        shim.parent.mkdir(parents=True)
        shim.touch()

        _finding = _check_daecore_on_path()
        name, status, detail = _finding.name, _finding.status, _finding.message
        assert name == 'daecore-on-path'
        assert status == 'WARN'
        assert str(shim) in detail
        assert 'not on PATH' in detail
        if sys.platform == 'win32':
            assert 'SetEnvironmentVariable' in detail
            assert str(shim.parent) in detail
        else:
            assert 'pipx ensurepath' in detail or 'shell PATH' in detail

    def test_shim_on_appdata_python_scripts_returns_warn_windows_only(
        self, monkeypatch, fake_home,
    ):
        """Windows fallback path: `AppData/Roaming/Python/Scripts/daecore.exe`."""
        if sys.platform != 'win32':
            pytest.skip('Windows-only fallback path')
        monkeypatch.setattr(shutil, 'which', lambda cmd: None)
        shim = (
            fake_home / 'AppData' / 'Roaming' / 'Python' / 'Scripts'
            / 'daecore.exe'
        )
        shim.parent.mkdir(parents=True)
        shim.touch()

        _finding = _check_daecore_on_path()
        status, detail = _finding.status, _finding.message
        assert status == 'WARN'
        assert str(shim) in detail

    def test_shim_missing_everywhere_returns_skip(
        self, monkeypatch, fake_home,
    ):
        monkeypatch.setattr(shutil, 'which', lambda cmd: None)
        # No shim files created under fake_home.
        _finding = _check_daecore_on_path()
        name, status, detail = _finding.name, _finding.status, _finding.message
        assert name == 'daecore-on-path'
        assert status == 'SKIP'
        assert 'not found' in detail.lower()
        assert 'pipx' in detail.lower()
