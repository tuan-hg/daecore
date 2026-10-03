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
from tests._helpers.runtime_targets import make_runtime_target  # noqa: E402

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


# === Pointer-parity against daecore.daemon.runtime._read_pointer ===========


def _real_read_pointer(pointer: Path):
    from daecore.daemon.runtime import _read_pointer
    return _read_pointer(pointer)


def test_resolver_matches_runtime_read_pointer_for_text_marker(tmp_path):
    """Windows fallback form: a plain file whose body is the target path."""
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    target = runtime_dir / "daecore-1.2.3"
    target.mkdir()
    pointer = runtime_dir / "current"
    pointer.write_text(str(target) + "\n")

    assert _daecore_entry._resolve_pointer(pointer) == target
    assert _daecore_entry._resolve_pointer(pointer) == _real_read_pointer(pointer)


def test_resolver_matches_runtime_read_pointer_for_symlink(tmp_path):
    """POSIX (or Windows with Developer Mode / elevation) real-symlink form.

    Skipped where symlink creation is not permitted -- the parity claim
    for this form is exercised on platforms where it is actually reachable
    (the text-marker test above already covers the Windows fallback)."""
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    target = runtime_dir / "daecore-1.2.3"
    target.mkdir()
    pointer = runtime_dir / "current"
    try:
        os.symlink(str(target), str(pointer))
    except OSError:
        pytest.skip("symlink creation not permitted in this environment")

    assert _daecore_entry._resolve_pointer(pointer) == target
    assert _daecore_entry._resolve_pointer(pointer) == _real_read_pointer(pointer)


def test_resolver_matches_runtime_read_pointer_for_missing_pointer(tmp_path):
    """No pointer at all -- neither a symlink nor a text-marker file."""
    pointer = tmp_path / "runtime" / "current"

    assert _daecore_entry._resolve_pointer(pointer) is None
    assert _real_read_pointer(pointer) is None


# === Re-exec decision ==========================================================


def _write_text_pointer(home: Path, target: Path) -> None:
    pointer = home / "runtime" / "current"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(str(target) + "\n")


def test_reexec_target_is_none_when_pointer_names_own_venv(tmp_path, monkeypatch):
    """A pointer that resolves to the venv this process is already running
    from must not trigger a redirect -- otherwise a runtime's own console
    script, invoked directly, would spawn a copy of itself."""
    own_venv = make_runtime_target(tmp_path)
    exe_dir = own_venv / ("Scripts" if os.name == "nt" else "bin")
    _write_text_pointer(tmp_path, own_venv)

    fake_python = exe_dir / ("python.exe" if os.name == "nt" else "python")
    monkeypatch.setattr(sys, "executable", str(fake_python))
    monkeypatch.setattr(sys, "prefix", str(own_venv))

    assert _daecore_entry._reexec_target(tmp_path) is None


@pytest.mark.parametrize("command", ["daecore", "daecore-mcp"])
@pytest.mark.parametrize("source", ["current", "receipt", "scan"])
def test_main_reexecs_into_selected_runtime(tmp_path, monkeypatch, command, source):
    """A selected runtime other than the one currently running
    must be redirected to: the target's interpreter is invoked with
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
    monkeypatch.setattr(sys, "prefix", str(seed))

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
    expected_seed = str(seed)

    if os.name == "nt":
        assert cmd[:3] == [expected_exe, "-I", "-c"]
        assert f"from {expected_module} import main" in cmd[3]
        assert f"sys.argv[0] = {command!r}" in cmd[3]
        assert cmd[4:] == ["status"]
        assert "DAECORE_REEXEC" not in call_env
        assert call_env["DAECORE_HOME"] == str(tmp_path)
        assert call_env["DAECORE_SEED_VENV"] == expected_seed
        assert call_env.get('DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH') == (None if source == 'current' else '1')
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
        assert env_arg["DAECORE_SEED_VENV"] == expected_seed
        assert env_arg.get('DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH') == (None if source == 'current' else '1')
    select.assert_called_once_with(tmp_path)


@pytest.mark.parametrize('source', ['current', 'receipt', 'scan'])
def test_own_venv_cli_keeps_the_fallback_marker_for_its_daemon_child(tmp_path, monkeypatch, source):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.delenv('DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH', raising=False)
    monkeypatch.setenv('PYTHONPATH', 'deliberate-developer-override')
    monkeypatch.setattr(sys, 'argv', ['daecore', 'restart'])
    target = make_runtime_target(tmp_path)
    _write_text_pointer(tmp_path, target if source == 'current' else tmp_path / 'runtime/daecore-missing')
    if source == 'receipt':
        (tmp_path / 'update-state.json').write_text(json.dumps({'runtime_target': str(target)}))
    monkeypatch.setattr(sys, 'prefix', str(target))
    inherited = {}
    monkeypatch.setattr(_daecore_entry, '_run_real_cli', lambda: inherited.update(os.environ))
    monkeypatch.setattr(subprocess, 'run', lambda *_a, **_k: pytest.fail('own venv reexecuted'))
    monkeypatch.setattr(os, 'execve', lambda *_a, **_k: pytest.fail('own venv reexecuted'))

    _daecore_entry.main()

    assert inherited.get('DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH') == (None if source == 'current' else '1')
    assert inherited['PYTHONPATH'] == 'deliberate-developer-override'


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
    assert _daecore_entry._reexec_target(tmp_path) == target


def test_main_falls_through_when_no_pointer_exists(tmp_path, monkeypatch):
    """A fresh installation has no committed managed evidence and runs its CLI."""
    monkeypatch.delenv("DAECORE_REEXEC", raising=False)
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    # No runtime/current written at all.

    with mock.patch.object(_daecore_entry, "_run_real_cli", return_value=0) as fallthrough, \
         mock.patch("subprocess.run") as run_mock, \
         mock.patch("os.execve") as execve_mock:
        _daecore_entry.main()

    fallthrough.assert_called_once()
    run_mock.assert_not_called()
    execve_mock.assert_not_called()


@pytest.mark.parametrize("redirected", [False, True])
def test_mcp_falls_through_to_its_launcher_without_importing_the_cli(
    tmp_path, monkeypatch, redirected,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    monkeypatch.setenv("DAECORE_REEXEC", "1" if redirected else "0")
    monkeypatch.setattr(sys, "argv", ["daecore-mcp.exe"])
    with mock.patch.object(_daecore_entry, "_run_real_mcp") as mcp, \
         mock.patch.object(_daecore_entry, "_run_real_cli") as cli, \
         mock.patch("subprocess.run") as spawn:
        _daecore_entry.main()
    mcp.assert_called_once_with()
    cli.assert_not_called()
    spawn.assert_not_called()
