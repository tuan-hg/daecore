"""Real-process parity between `daecore` and `python -m daecore`.

The installed console script targets ``_daecore_entry:main`` and
``daecore.__main__`` delegates to the same function, so the two public
spellings must select the same runtime, home, output, exit code, disabled
posture, and repair fallback. These drills run genuine child processes for
both spellings against the same isolated ``DAECORE_HOME`` and compare the
observable results — no in-process mocking of the decision under test.

The redirect drill fabricates a "runtime" whose ``daecore.exe`` is a copy of
this venv's own Python launcher (with its ``pyvenv.cfg`` beside it, so the
copy boots): the argv tail both spellings forward becomes a ``-c`` program
that proves which process ran, which environment it inherited, and that the
exit code travels back unchanged.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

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
    """A runtime dir whose `daecore` executable is a bootable Python copy."""
    target = home / "runtime" / "daecore-9.9.9"
    exe_dir = target / ("Scripts" if os.name == "nt" else "bin")
    exe_dir.mkdir(parents=True)
    own_venv = Path(sys.executable).resolve().parent.parent
    cfg = own_venv / "pyvenv.cfg"
    if not cfg.is_file():
        pytest.skip("test interpreter is not a venv; cannot fabricate a bootable runtime")
    shutil.copy2(cfg, target / "pyvenv.cfg")
    exe_name = "daecore.exe" if os.name == "nt" else "daecore"
    shutil.copy2(sys.executable, exe_dir / exe_name)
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

    console, module = _run_both(["-c", _PROBE, "extra-arg"], home)

    for result in (console, module):
        assert result.returncode == 7, result.stderr
    console_seen = json.loads(console.stdout)
    module_seen = json.loads(module.stdout)
    for seen in (console_seen, module_seen):
        assert seen["marker"] == "REDIRECTED"
        assert seen["reexec"] == "1"
        # A direct module/venv invocation is not the stable pipx seed. Both
        # spellings must omit that identity rather than inventing a launcher.
        assert seen["seed_set"] is False
        assert seen["home"] == str(home)
        # The redirected copy consumed `-c <program>`; the surviving tail
        # proves the whole argv reached the target executable in order.
        assert seen["tail"] == ["extra-arg"]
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


def test_broken_pointer_falls_back_to_the_seed_repair_path_in_both_spellings(tmp_path):
    # A pointer whose target has no executable is the too-damaged-to-import
    # shape: both spellings must fall back to the seed's own CLI (the outer
    # bootstrap that can run `daecore update` to repair) rather than crash.
    home = tmp_path / "home"
    home.mkdir()
    _write_pointer(home, home / "runtime" / "daecore-gone")

    console, module = _run_both(["--version"], home)

    assert console.returncode == 0, console.stderr
    assert module.returncode == 0, module.stderr
    assert console.stdout == module.stdout


def test_unreadable_pointer_falls_back_identically(tmp_path):
    home = tmp_path / "home"
    (home / "runtime" / "current").mkdir(parents=True)  # a directory, not a pointer

    console, module = _run_both(["--version"], home)

    assert console.returncode == 0, console.stderr
    assert module.returncode == 0, module.stderr
    assert console.stdout == module.stdout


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
