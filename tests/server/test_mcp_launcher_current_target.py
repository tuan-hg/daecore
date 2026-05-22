"""Verify _daemon_python_executable consumes runtime/current pointer.

The auto_update layer's whole purpose is to install a side-by-side venv
and flip ``runtime/current`` so the next daemon spawn uses the new
interpreter. Without launcher consumption of that pointer, upgrades
silently keep using the launcher's own interpreter and the live daemon
version diverges from doctor/upgrade reports.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _stub_sqlite_vec():
    if 'sqlite_vec' not in sys.modules:
        mod = types.ModuleType('sqlite_vec')
        mod.load = lambda _conn: None
        mod.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = mod


_stub_sqlite_vec()


def _make_target_with_interpreter(
    tmp_path: Path,
    label: str = 'daecore-99.99.99',
    *,
    with_daecore: bool = True,
) -> tuple[Path, Path]:
    """Create a fake runtime target dir with a placeholder interpreter file.

    When ``with_daecore`` is True (default), also creates the
    ``site-packages/daecore/__init__.py`` marker that ``_target_has_daecore``
    requires for defense-in-depth validation.
    """
    target = tmp_path / 'runtime' / label
    target.mkdir(parents=True)
    interp_subpath = 'Scripts/python.exe' if os.name == 'nt' else 'bin/python'
    interp = target / interp_subpath
    interp.parent.mkdir(parents=True, exist_ok=True)
    interp.write_text('#!fake-python\n')
    if with_daecore:
        if os.name == 'nt':
            sp = target / 'Lib' / 'site-packages' / 'daecore'
        else:
            sp = target / 'lib' / 'python3.12' / 'site-packages' / 'daecore'
        sp.mkdir(parents=True)
        (sp / '__init__.py').write_text('# fake daecore package\n')
    return target, interp


def _write_pointer(tmp_path: Path, target: Path) -> None:
    """Write runtime/current as a text-marker file (Windows-compatible mode)."""
    pointer = tmp_path / 'runtime' / 'current'
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(str(target) + '\n')


class InstalledLauncherCurrentTargetTests:
    """`daecore.scripts.mcp_launcher` (the installed-package entrypoint)."""

    def test_returns_current_target_interpreter_when_pointer_valid(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        target, interp = _make_target_with_interpreter(tmp_path)
        _write_pointer(tmp_path, target)

        from daecore.scripts import mcp_launcher
        result = mcp_launcher._daemon_python_executable()

        assert Path(result) == interp

    def test_falls_back_to_sys_executable_when_no_pointer(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

        from daecore.scripts import mcp_launcher
        result = mcp_launcher._daemon_python_executable()

        # No pointer → fallback path. Result must be a real file on disk
        # (sys.executable, or pythonw.exe on Windows).
        assert Path(result).is_file(), f"fallback returned non-existent path: {result}"

    def test_falls_back_when_pointer_target_missing(self, monkeypatch, tmp_path):
        """Broken pointer (target dir gone) → fallback, NOT the missing path."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        _write_pointer(tmp_path, tmp_path / 'does-not-exist')

        from daecore.scripts import mcp_launcher
        result = mcp_launcher._daemon_python_executable()

        assert 'does-not-exist' not in result
        assert Path(result).is_file()

    def test_falls_back_when_target_has_no_interpreter(self, monkeypatch, tmp_path):
        """Target dir exists but interpreter file is missing → fallback."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        target = tmp_path / 'runtime' / 'daecore-99.99.99'
        target.mkdir(parents=True)
        # NO Scripts/python.exe or bin/python written.
        _write_pointer(tmp_path, target)

        from daecore.scripts import mcp_launcher
        result = mcp_launcher._daemon_python_executable()

        assert str(target) not in result
        assert Path(result).is_file()

    def test_falls_back_when_target_lacks_daecore(self, monkeypatch, tmp_path):
        """Interpreter present but no daecore in site-packages → fallback.

        Defense-in-depth: covers operator edits / partial restores / third-
        party flips that bypass ``install_side_by_side``'s pip-then-flip
        ordering. Spawning ``python -m daecore.cli serve`` against such a
        target would crash with ModuleNotFoundError; better to fall back.
        """
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        target, interp = _make_target_with_interpreter(tmp_path, with_daecore=False)
        _write_pointer(tmp_path, target)

        from daecore.scripts import mcp_launcher
        result = mcp_launcher._daemon_python_executable()

        assert Path(result) != interp
        assert Path(result).is_file()


class StandaloneLauncherCurrentTargetTests:
    """`<repo>/scripts/mcp_launcher.py` (the dev-checkout repo-root copy)."""

    @pytest.fixture
    def standalone_launcher(self):
        """Load the repo-root copy via importlib so the in-process module
        cache for `daecore.scripts.mcp_launcher` doesn't interfere."""
        import importlib.util
        path = ROOT / 'scripts' / 'mcp_launcher.py'
        spec = importlib.util.spec_from_file_location('_dev_mcp_launcher', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_returns_current_target_interpreter_when_pointer_valid(
        self, monkeypatch, tmp_path, standalone_launcher,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        target, interp = _make_target_with_interpreter(tmp_path)
        _write_pointer(tmp_path, target)

        result = standalone_launcher._daemon_python_executable()

        assert Path(result) == interp

    def test_spawn_env_strips_source_pythonpath_for_runtime_target(
        self, monkeypatch, tmp_path, standalone_launcher,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        source_root = ROOT / 'src'
        monkeypatch.setattr(standalone_launcher, 'SRC_ROOT', source_root, raising=False)
        monkeypatch.setenv(
            'PYTHONPATH',
            os.pathsep.join([str(source_root), 'keep-me']),
        )
        target, interp = _make_target_with_interpreter(tmp_path)
        _write_pointer(tmp_path, target)

        env = standalone_launcher._daemon_spawn_env(str(interp))

        parts = env.get('PYTHONPATH', '').split(os.pathsep)
        assert str(source_root) not in parts
        assert 'keep-me' in parts

    def test_spawn_env_keeps_source_pythonpath_for_dev_fallback(
        self, monkeypatch, tmp_path, standalone_launcher,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        source_root = ROOT / 'src'
        monkeypatch.setattr(standalone_launcher, 'SRC_ROOT', source_root, raising=False)
        monkeypatch.setenv(
            'PYTHONPATH',
            os.pathsep.join([str(source_root), 'keep-me']),
        )

        env = standalone_launcher._daemon_spawn_env(sys.executable)

        parts = env.get('PYTHONPATH', '').split(os.pathsep)
        assert str(source_root) in parts
        assert 'keep-me' in parts

    def test_falls_back_when_no_pointer(self, monkeypatch, tmp_path, standalone_launcher):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

        result = standalone_launcher._daemon_python_executable()

        assert Path(result).is_file()

    def test_falls_back_when_target_lacks_daecore(self, monkeypatch, tmp_path, standalone_launcher):
        """Defense-in-depth check applies to the standalone copy too."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        target, interp = _make_target_with_interpreter(tmp_path, with_daecore=False)
        _write_pointer(tmp_path, target)

        result = standalone_launcher._daemon_python_executable()

        assert Path(result) != interp
        assert Path(result).is_file()
