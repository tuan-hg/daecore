"""The stdlib entry stub selects before importing package code.

Pointer semantics and process handoff live here; the shared fixture matrix in
``test_runtime_selection`` checks selection parity with the standalone relay.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import _daecore_entry  # noqa: E402
from tests._helpers.runtime_targets import (  # noqa: E402
    entry_python,
    make_runtime_target,
    run_entry,
)

# === Import-weight pin =========================================================


def test_importing_stub_does_not_pull_in_daecore():
    """A fresh interpreter that imports `_daecore_entry` alone must not load
    the `daecore` package or its memory subsystem. Run in a subprocess so
    the check reflects a clean interpreter rather than whatever earlier
    tests in this same session have already imported."""
    script = (
        "import sys\n"
        "import _daecore_entry\n"
        "assert 'daecore' not in sys.modules, 'daecore package loaded at import time'\n"
        "assert 'daecore.memory' not in sys.modules, 'daecore.memory loaded at import time'\n"
        "print('IMPORT_LIGHT_OK')\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        env=env,
    )
    assert result.returncode == 0, f"stderr={result.stderr!r}"
    assert "IMPORT_LIGHT_OK" in result.stdout


def test_stub_publishes_a_launcher_protocol_version():
    """The managed updater can verify the seed without importing Daecore."""
    assert _daecore_entry.LAUNCHER_PROTOCOL_VERSION >= 1


# === Pointer-parity against daecore.daemon.runtime.pointer_target ===========


def _real_read_pointer(pointer: Path):
    from daecore.daemon.runtime import pointer_target
    return pointer_target(pointer.parent)


def test_resolver_matches_runtime_read_pointer_for_text_marker(tmp_path):
    """Windows form: a plain file whose body is the target path."""
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    target = runtime_dir / "daecore-1.2.3"
    target.mkdir()
    pointer = runtime_dir / "current"
    pointer.write_text(str(target) + "\n")

    assert _daecore_entry.read_runtime_pointer(pointer) == target
    assert _daecore_entry.read_runtime_pointer(pointer) == _real_read_pointer(pointer)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows runtime pointers are always text markers")
def test_resolver_matches_runtime_read_pointer_for_symlink(tmp_path):
    """POSIX symlink form, skipped where symlink creation is not permitted."""
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    target = runtime_dir / "daecore-1.2.3"
    target.mkdir()
    pointer = runtime_dir / "current"
    try:
        os.symlink(str(target), str(pointer))
    except OSError:
        pytest.skip("symlink creation not permitted in this environment")

    assert _daecore_entry.read_runtime_pointer(pointer) == target
    assert _daecore_entry.read_runtime_pointer(pointer) == _real_read_pointer(pointer)


def test_resolver_matches_runtime_read_pointer_for_missing_pointer(tmp_path):
    """No pointer at all -- neither a symlink nor a text-marker file."""
    pointer = tmp_path / "runtime" / "current"

    assert _daecore_entry.read_runtime_pointer(pointer) is None
    assert _real_read_pointer(pointer) is None


# === Re-exec decision ==========================================================


def _write_text_pointer(home: Path, target: Path) -> None:
    pointer = home / "runtime" / "current"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(str(target) + "\n")


def test_reexec_target_still_isolates_the_selected_venv(tmp_path, monkeypatch):
    """The selected interpreter's prefix does not establish import provenance."""
    own_venv = make_runtime_target(tmp_path)
    exe_dir = own_venv / ("Scripts" if os.name == "nt" else "bin")
    _write_text_pointer(tmp_path, own_venv)

    fake_python = exe_dir / ("python.exe" if os.name == "nt" else "python")
    monkeypatch.setattr(sys, "executable", str(fake_python))
    monkeypatch.setattr(sys, "prefix", str(own_venv))
    monkeypatch.delenv("DAECORE_REEXEC", raising=False)
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))

    assert run_entry(_daecore_entry) == ("exec", entry_python(own_venv))


@pytest.mark.parametrize("command", ["daecore", "daecore-mcp"])
@pytest.mark.parametrize("source", ["current", "receipt", "scan"])
@pytest.mark.parametrize('same_prefix', [False, True])
def test_main_reexecs_into_selected_runtime(tmp_path, monkeypatch, command, source, same_prefix):
    """Every selected runtime is entered through its isolated interpreter with
    the original argv forwarded, and the child's
    exit code is propagated. On Windows this goes through subprocess.run
    (never os.execve -- see the module docstring for why); on other
    platforms it replaces the process image via os.execve."""
    monkeypatch.delenv("DAECORE_REEXEC", raising=False)
    monkeypatch.delenv('DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH', raising=False)
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", [command, "status"])
    target = make_runtime_target(tmp_path)
    _write_text_pointer(tmp_path, target if source == 'current' else tmp_path / 'runtime/daecore-missing')
    if source == 'receipt':
        (tmp_path / 'update-state.json').write_text(json.dumps({'runtime_target': str(target)}))
    select = mock.Mock(wraps=_daecore_entry.select_runtime)
    monkeypatch.setattr(_daecore_entry, 'select_runtime', select)
    seed = tmp_path / "pipx" / "venvs" / "daecore"
    seed_python = seed / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    seed.mkdir(parents=True)
    (seed / "pipx_metadata.json").write_text(json.dumps({
        "main_package": {"apps": ["daecore.exe"]},
    }), encoding="utf-8")
    monkeypatch.setattr(sys, "executable", str(seed_python))
    monkeypatch.setattr(sys, "prefix", str(target if same_prefix else seed))

    expected_exe = str(target / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    expected_module = "daecore.scripts.mcp_launcher" if command == "daecore-mcp" else "daecore.cli"

    if os.name == "nt":
        fake_completed = mock.Mock(returncode=0)
        with mock.patch("subprocess.run", return_value=fake_completed) as run_mock:
            with pytest.raises(SystemExit) as exc:
                _daecore_entry.main()
        assert exc.value.code == 0
        run_mock.assert_called_once()
        cmd = run_mock.call_args.args[0]
        call_env = run_mock.call_args.kwargs["env"]
    # The seed identity travels with the redirect so the runtime can detect an
    # external pipx upgrade that changed the seed behind the pointer.
    expected_seed = None if same_prefix else str(seed)

    if os.name == "nt":
        assert cmd[:3] == [expected_exe, "-I", "-c"]
        assert f"from {expected_module} import main" in cmd[3]
        assert f"sys.argv[0] = {command!r}" in cmd[3]
        assert cmd[4:] == ["status"]
        assert "DAECORE_REEXEC" not in call_env
        assert call_env["DAECORE_HOME"] == str(tmp_path)
        assert call_env.get("DAECORE_SEED_VENV") == expected_seed
        assert call_env.get('DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH') is None
    else:
        with mock.patch("os.execve") as execve_mock:
            _daecore_entry.main()
        execve_mock.assert_called_once()
        exe_arg, argv_arg, env_arg = execve_mock.call_args.args
        assert exe_arg == expected_exe
        assert argv_arg[:3] == [expected_exe, "-I", "-c"]
        assert f"from {expected_module} import main" in argv_arg[3]
        assert f"sys.argv[0] = {command!r}" in argv_arg[3]
        assert argv_arg[4:] == ["status"]
        assert "DAECORE_REEXEC" not in env_arg
        assert env_arg["DAECORE_HOME"] == str(tmp_path)
        assert env_arg.get("DAECORE_SEED_VENV") == expected_seed
        assert env_arg.get('DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH') is None
    select.assert_called_once_with(tmp_path)


def test_direct_module_redirect_does_not_claim_its_venv_is_the_pipx_seed(
    tmp_path, monkeypatch,
):
    monkeypatch.delenv("DAECORE_REEXEC", raising=False)
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    monkeypatch.setenv("DAECORE_SEED_VENV", "C:/stale-seed")
    monkeypatch.setattr(sys, "argv", ["python", "-m", "daecore", "status"])
    target = make_runtime_target(tmp_path)
    _write_text_pointer(tmp_path, target)
    direct = tmp_path / "dev-venv" / (
        "Scripts/python.exe" if os.name == "nt" else "bin/python"
    )
    monkeypatch.setattr(sys, "executable", str(direct))
    monkeypatch.setattr(sys, "prefix", str(direct.parent.parent))

    if os.name == "nt":
        with mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)) as run:
            with pytest.raises(SystemExit):
                _daecore_entry.main()
        child_env = run.call_args.kwargs["env"]
    else:
        with mock.patch("os.execve") as execve:
            _daecore_entry.main()
        child_env = execve.call_args.args[2]

    assert "DAECORE_SEED_VENV" not in child_env


def test_reexec_flag_cannot_bypass_managed_selection(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_REEXEC", "1")
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    target = make_runtime_target(tmp_path)
    _write_text_pointer(tmp_path, target)
    assert run_entry(_daecore_entry) == ("exec", entry_python(target))


@pytest.mark.parametrize('command', ['daecore', 'daecore-mcp'])
def test_a_fresh_home_runs_nothing_and_asks_for_setup(tmp_path, monkeypatch, capsys, command):
    """The launcher holds no Daecore to fall back on, so it never imports the package."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(sys, 'argv', [command, 'status'])
    with mock.patch('subprocess.run') as spawn, mock.patch('os.execve') as execve, \
         pytest.raises(SystemExit) as stopped:
        _daecore_entry.main()
    assert stopped.value.code == 1
    assert _daecore_entry.NOT_SET_UP in capsys.readouterr().err
    spawn.assert_not_called()
    execve.assert_not_called()


# === Home pointer ==============================================================


def _moved_installation(tmp_path: Path) -> Path:
    """A set-up installation the pointer names, as a relocation leaves it; the variable is unset."""
    home = tmp_path / 'moved'
    target = make_runtime_target(home)
    _write_text_pointer(home, target)
    pointer = _daecore_entry.home_pointer_path()
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_bytes(_daecore_entry.encode_home_pointer(home))
    return target


@pytest.mark.parametrize('argv', [('daecore', 'status'), ('daecore', 'setup'), ('daecore-mcp',)])
def test_a_terminal_opened_before_a_move_runs_the_moved_installation(tmp_path, argv):
    """Without the pointer this terminal resolves `~/.daecore`, finds nothing there, and `setup`
    provisions a second, empty installation."""
    target = _moved_installation(tmp_path)
    with mock.patch.object(_daecore_entry, 'hand_over') as provision:
        assert run_entry(_daecore_entry, *argv) == ('exec', entry_python(target))
    provision.assert_not_called()


def test_a_damaged_pointer_stops_the_launcher_and_names_the_repair(tmp_path, monkeypatch, capsys):
    _moved_installation(tmp_path)
    _daecore_entry.home_pointer_path().write_bytes(b'damaged')
    monkeypatch.setattr(sys, 'argv', ['daecore', 'status'])
    with mock.patch.object(_daecore_entry, 'hand_over') as provision, mock.patch('subprocess.run') as spawn, \
         mock.patch('os.execve') as execve, pytest.raises(SystemExit) as stopped:
        _daecore_entry.main()
    assert stopped.value.code == 1
    assert 'daecore setup' in capsys.readouterr().err
    for call in (provision, spawn, execve):
        call.assert_not_called()
