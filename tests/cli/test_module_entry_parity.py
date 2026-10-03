"""Real-process parity between `daecore` and `python -m daecore`.

The installed console script targets ``_daecore_entry:main`` and
``daecore.__main__`` delegates to the same function, so the two public
spellings must select the same runtime, home, output, exit code, disabled
posture, and repair fallback. These drills run genuine child processes for
both spellings against the same isolated ``DAECORE_HOME`` and compare the
observable results — no in-process mocking of the decision under test.

The redirect drill fabricates a runtime with a real interpreter and a small
installed CLI that reports which process ran, which environment it inherited,
the forwarded arguments, and its exit code.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests._helpers.runtime_targets import make_runtime_target

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

_CONSOLE_STUB = "import _daecore_entry as _e; _e.main()"


def _spellings(argv):
    """The two public invocations, as real child-process command lines."""
    return {
        # The console script is a tiny generated wrapper around
        # `_daecore_entry:main`; `-c` reproduces exactly that call with the
        # same argv tail (sys.argv[1:] after `-c` is the tail).
        "console": [sys.executable, "-c", _CONSOLE_STUB, *argv],
        "module": [sys.executable, "-m", "daecore", *argv],
    }


def _run_both(argv, home: Path, extra_env=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    env["DAECORE_HOME"] = str(home)
    env.pop("DAECORE_REEXEC", None)
    env["NO_COLOR"] = "1"
    env.update(extra_env or {})
    results = {}
    for name, cmd in _spellings(argv).items():
        results[name] = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=180, env=env, cwd=str(home),
        )
    return results["console"], results["module"]


def _write_pointer(home: Path, target: Path) -> None:
    pointer = home / "runtime" / "current"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(str(target) + "\n", encoding="utf-8")


def _fake_runtime(home: Path) -> Path:
    """A bootable runtime with an installed probe CLI."""
    target = make_runtime_target(home, "daecore-9.9.9")
    exe_dir = target / ("Scripts" if os.name == "nt" else "bin")
    own_venv = Path(sys.prefix)
    cfg = own_venv / "pyvenv.cfg"
    if not cfg.is_file():
        pytest.skip("test interpreter is not a venv; cannot fabricate a bootable runtime")
    shutil.copy2(cfg, target / "pyvenv.cfg")
    exe_name = "python.exe" if os.name == "nt" else "python"
    shutil.copy2(sys.executable, exe_dir / exe_name)
    site = target / (
        'Lib/site-packages' if os.name == 'nt'
        else f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'
    )
    (site / 'daecore/cli.py').write_text('def main():\n    ' + _PROBE + '\n', encoding='utf-8')
    return target


_PROBE = (
    "import json, os, sys;"
    "print(json.dumps({"
    "'marker': 'REDIRECTED',"
    "'exe': sys.executable,"
    "'reexec': os.environ.get('DAECORE_REEXEC'),"
    "'seed_set': bool(os.environ.get('DAECORE_SEED_VENV')),"
    "'home': os.environ.get('DAECORE_HOME'),"
    "'tail': sys.argv[1:],"
    "}));"
    "sys.exit(7)"
)


def test_both_spellings_redirect_to_the_same_runtime_with_the_same_exit_code(tmp_path):
    import json

    home = tmp_path / "home"
    home.mkdir()
    target = _fake_runtime(home)
    _write_pointer(home, target)

    console, module = _run_both(["status", "extra-arg"], home)

    for result in (console, module):
        assert result.returncode == 7, result.stderr
    console_seen = json.loads(console.stdout)
    module_seen = json.loads(module.stdout)
    for seen in (console_seen, module_seen):
        assert seen["marker"] == "REDIRECTED"
        assert seen["reexec"] is None
        # A direct module/venv invocation is not the stable pipx seed. Both
        # spellings must omit that identity rather than inventing a launcher.
        assert seen["seed_set"] is False
        assert seen["home"] == str(home)
        assert seen["tail"] == ["status", "extra-arg"]
    assert Path(console_seen["exe"]).parent == Path(module_seen["exe"]).parent
    assert Path(console_seen["exe"]).parent.parent == target


def test_both_spellings_fall_through_identically_without_a_pointer(tmp_path):
    home = tmp_path / "home"
    home.mkdir()

    console, module = _run_both(["--version"], home)

    assert console.returncode == 0, console.stderr
    assert module.returncode == 0, module.stderr
    assert console.stdout == module.stdout
    assert console.stdout.startswith("daecore ")


def test_broken_pointer_refuses_in_both_spellings(tmp_path):
    # A broken committed installation cannot execute the old seed's CLI.
    home = tmp_path / "home"
    home.mkdir()
    _write_pointer(home, home / "runtime" / "daecore-gone")

    console, module = _run_both(["--version"], home)

    assert console.returncode == module.returncode == 1
    assert console.stdout == module.stdout == ''
    assert console.stderr == module.stderr
    assert 'reinstall' in console.stderr


def test_unreadable_pointer_refuses_identically(tmp_path):
    home = tmp_path / "home"
    (home / "runtime" / "current").mkdir(parents=True)  # a directory, not a pointer

    console, module = _run_both(["--version"], home)

    assert console.returncode == module.returncode == 1
    assert console.stdout == module.stdout == ''
    assert console.stderr == module.stderr
    assert 'invalid pointer' in console.stderr


def test_disabled_posture_is_identical_across_spellings(tmp_path):
    from daecore.cli import exit_codes

    home = tmp_path / "home"
    home.mkdir()
    (home / "disabled").write_text("{}", encoding="utf-8")

    console, module = _run_both(["search", "anything"], home)

    assert console.returncode == exit_codes.DISABLED, console.stderr
    assert module.returncode == exit_codes.DISABLED, module.stderr
    assert "disabled" in (console.stderr + console.stdout).lower()
    assert console.stdout == module.stdout
