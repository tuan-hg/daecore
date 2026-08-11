"""Coverage for the `daecore-on-path` doctor check.

Branches: shim on session PATH AND persisted (OK), shim resolvable in the
session only — never persisted to the registry PATH (WARN: the
ensurepath-no-op trap), shim embedding the pre-redirect entry point (WARN:
the stale pipx bin-copy trap), shim on disk but not on PATH (WARN with
remediation, including custom PIPX_BIN_DIR locations), shim not installed
anywhere (SKIP).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from daecore.doctor.checks import setup_drift as checks_mod  # noqa: E402
from daecore.doctor.checks.setup_drift import _check_daecore_on_path  # noqa: E402


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    """Redirect `Path.home()` so the disk lookup is sandboxed per test.
    PIPX_BIN_DIR is cleared — the operator machine may persist a real one,
    and a unit test must not find the real shim through it."""
    home = tmp_path / '_home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    monkeypatch.delenv('PIPX_BIN_DIR', raising=False)
    return home


def _persisted(*dirs):
    return {str(d).rstrip('\\').lower() for d in dirs}


class DaecoreOnPathTests:
    """Branches of the PATH check."""

    def test_shim_on_path_and_persisted_returns_ok(self, monkeypatch, tmp_path):
        fake_shim = tmp_path / 'daecore-fake-on-path'
        fake_shim.touch()
        monkeypatch.setattr(
            shutil, 'which',
            lambda cmd: str(fake_shim) if cmd == 'daecore' else None,
        )
        monkeypatch.setattr(
            checks_mod, '_persisted_windows_path_entries',
            lambda: _persisted(fake_shim.parent),
        )
        finding = _check_daecore_on_path()
        assert finding.name == 'daecore-on-path'
        assert finding.status == 'OK'
        assert str(fake_shim) in finding.message

    def test_session_only_path_warns_about_fresh_shells(self, monkeypatch, tmp_path):
        # The exact ensurepath-no-op trap: the running session resolves the
        # shim, but the registry PATH never got the directory — every fresh
        # shell reports "daecore is not recognized".
        fake_shim = tmp_path / 'bin' / 'daecore.exe'
        fake_shim.parent.mkdir()
        fake_shim.touch()
        monkeypatch.setattr(
            shutil, 'which',
            lambda cmd: str(fake_shim) if cmd == 'daecore' else None,
        )
        monkeypatch.setattr(
            checks_mod, '_persisted_windows_path_entries',
            lambda: _persisted(tmp_path / 'somewhere-else'),
        )
        finding = _check_daecore_on_path()
        assert finding.status == 'WARN'
        assert 'fresh shell' in finding.message
        assert str(fake_shim.parent) in finding.message
        # The registry command rides in verbose/JSON detail.
        assert 'SetEnvironmentVariable' not in finding.message
        assert 'SetEnvironmentVariable' in finding.detail
        assert str(fake_shim.parent) in finding.detail

    def test_unreadable_registry_does_not_block_ok(self, monkeypatch, tmp_path):
        # POSIX (or an unreadable registry) returns None — the persistence
        # probe is advisory and must never turn a working PATH into a WARN.
        fake_shim = tmp_path / 'daecore'
        fake_shim.touch()
        monkeypatch.setattr(
            shutil, 'which',
            lambda cmd: str(fake_shim) if cmd == 'daecore' else None,
        )
        monkeypatch.setattr(
            checks_mod, '_persisted_windows_path_entries', lambda: None,
        )
        assert _check_daecore_on_path().status == 'OK'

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

        finding = _check_daecore_on_path()
        assert finding.name == 'daecore-on-path'
        assert finding.status == 'WARN'
        assert str(shim) in finding.message
        assert 'not on PATH' in finding.message
        if sys.platform == 'win32':
            assert 'SetEnvironmentVariable' not in finding.message
            assert 'SetEnvironmentVariable' in finding.detail and str(shim.parent) in finding.detail
        else:
            assert 'pipx ensurepath' in finding.message or 'shell PATH' in finding.message

    def test_custom_pipx_bin_dir_is_probed(self, monkeypatch, fake_home, tmp_path):
        # Operators relocate PIPX_BIN_DIR (e.g. to a space-free path); the
        # disk probe must follow the env var, not just the default layout.
        monkeypatch.setattr(shutil, 'which', lambda cmd: None)
        custom = tmp_path / 'custom-bin'
        custom.mkdir()
        exe = 'daecore.exe' if sys.platform == 'win32' else 'daecore'
        shim = custom / exe
        shim.touch()
        monkeypatch.setenv('PIPX_BIN_DIR', str(custom))

        finding = _check_daecore_on_path()
        assert finding.status == 'WARN'
        assert str(shim) in finding.message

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

        finding = _check_daecore_on_path()
        assert finding.status == 'WARN'
        assert str(shim) in finding.message

    def test_shim_missing_everywhere_returns_skip(
        self, monkeypatch, fake_home,
    ):
        monkeypatch.setattr(shutil, 'which', lambda cmd: None)
        # No shim files created under fake_home.
        finding = _check_daecore_on_path()
        assert finding.name == 'daecore-on-path'
        assert finding.status == 'SKIP'
        assert 'not found' in finding.message.lower()
        assert 'pipx' in finding.message.lower()

    def _on_path(self, monkeypatch, shim):
        monkeypatch.setattr(
            shutil, 'which',
            lambda cmd: str(shim) if cmd == 'daecore' else None,
        )
        monkeypatch.setattr(
            checks_mod, '_persisted_windows_path_entries',
            lambda: _persisted(shim.parent),
        )

    def test_legacy_entry_shim_on_path_warns_to_refresh(self, monkeypatch, tmp_path):
        # A pipx bin COPY made before the runtime-redirect entry existed keeps
        # executing its install venv directly — updates flip runtime/current
        # while the PATH shim never follows (live-smoke finding). The byte scan
        # spots the legacy entry and names the one-time refresh.
        shim = tmp_path / 'daecore.exe'
        shim.write_bytes(b'launcher-blob\x00from daecore.cli import main\x00')
        self._on_path(monkeypatch, shim)
        finding = _check_daecore_on_path()
        assert finding.status == 'WARN'
        assert 'pipx install --force' in finding.message
        assert 'runtime/current' in finding.message

    def test_redirect_stub_shim_on_path_is_ok(self, monkeypatch, tmp_path):
        # The stub marker wins even when the legacy string is also visible in
        # the launcher blob.
        shim = tmp_path / 'daecore.exe'
        shim.write_bytes(b'blob\x00from _daecore_entry import main\x00daecore.cli\x00')
        self._on_path(monkeypatch, shim)
        assert _check_daecore_on_path().status == 'OK'

    def test_opaque_shim_stays_ok(self, monkeypatch, tmp_path):
        # Neither marker readable (compressed or unknown launcher): stay
        # silent rather than guess — an unreadable binary must never turn a
        # working PATH into a WARN.
        shim = tmp_path / 'daecore.exe'
        shim.write_bytes(b'\x01\x02\x03opaque-launcher')
        self._on_path(monkeypatch, shim)
        assert _check_daecore_on_path().status == 'OK'
