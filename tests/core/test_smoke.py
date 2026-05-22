"""Smoke gate for daecore's real CLI, init, doctor, lock, and import surfaces.

Unlike unit tests (which mock integration seams), these tests exercise
the actual subprocess CLI, TOML generation, OS lock primitives, and module
import paths. Each class names the invariant it defends and which regression
finding it guards, so a failure message is self-contained.

Run:
    pytest tests/test_smoke.py -v --basetemp=C:\\tmp\\pytest-daecore
    pytest -m smoke

Target runtime: <=120s end-to-end.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SRC = str(_ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

PYTHON = sys.executable


def _run(*args, timeout: int = 30, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    """Invoke `python -m daecore.cli <args>` and return the CompletedProcess.

    daecore.cli has a package __main__.py for direct module invocation,
    while the console script still targets daecore.cli:main.

    DAECORE_CONFIG is unset on the subprocess: unit tests in the same session
    may have set it to a now-deleted tmp file via _server_test_helpers; passing
    that stale value to a fresh subprocess would crash with a confusing
    "$DAECORE_CONFIG points at missing file" error unrelated to what the
    smoke test is verifying.
    """
    env = os.environ.copy()
    env.pop("DAECORE_CONFIG", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [PYTHON, "-m", "daecore.cli", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


@pytest.mark.smoke
class CliEntryPointSmokeTests(unittest.TestCase):
    """Guards the CLI entry point: every subcommand help must resolve without crash.

    Invariants:
      - Module-level imports in daecore.cli must not raise on import.
      - argparse registrations for every major subcommand must be intact.
      - cmd_evaluate's lazy import must point to `daecore.eval.retrieval`,
        not a deleted path (regression #3: ImportError on eval subcommand).
    """

    def test_version_exits_zero(self):
        """--version exits 0 and emits a semver-shaped string."""
        result = _run("--version", timeout=15)
        self.assertEqual(
            result.returncode, 0,
            f"expected exit 0, got {result.returncode}. stderr={result.stderr!r}",
        )
        self.assertRegex(
            result.stdout + result.stderr,
            r"daecore\s+\d+\.\d+",
            "version output must match 'daecore <major>.<minor>'",
        )

    def test_help_exits_zero(self):
        """--help exits 0 and lists the doctor subcommand."""
        result = _run("--help", timeout=15)
        self.assertEqual(result.returncode, 0)
        combined = result.stdout + result.stderr
        self.assertIn("usage:", combined.lower())
        self.assertIn("doctor", combined)

    def test_eval_help_no_import_error(self):
        """eval --help must not produce ImportError in stderr.

        Before the import-path fix, cmd_evaluate imported from a deleted
        module (`daecore.eval.run_eval`). An ImportError here means the
        regression has returned. The test also directly verifies cmd_evaluate
        is importable as a secondary check, because argparse does not execute
        the handler on --help for lazy-imported subcommands.
        """
        result = _run("eval", "--help", timeout=15)
        stderr = result.stderr
        self.assertNotIn(
            "ImportError", stderr,
            f"ImportError in stderr means cmd_evaluate points at a missing module. stderr={stderr!r}",
        )
        self.assertNotIn(
            "ModuleNotFoundError", stderr,
            f"ModuleNotFoundError in stderr. stderr={stderr!r}",
        )
        probe = subprocess.run(
            [PYTHON, "-c", "from daecore.cli import cmd_evaluate; print('OK')"],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(
            probe.returncode, 0,
            f"cmd_evaluate must be importable without error. stderr={probe.stderr!r}",
        )
        self.assertIn("OK", probe.stdout)

    def test_doctor_help_exits_zero(self):
        """doctor --help exits 0."""
        result = _run("doctor", "--help", timeout=15)
        self.assertEqual(result.returncode, 0)

    def test_init_help_exits_zero(self):
        """init --help exits 0."""
        result = _run("init", "--help", timeout=15)
        self.assertEqual(result.returncode, 0)

    def test_stats_help_exits_zero(self):
        """stats --help exits 0."""
        result = _run("stats", "--help", timeout=15)
        self.assertEqual(result.returncode, 0)


@pytest.mark.smoke
class InitAndDoctorSmokeTests(unittest.TestCase):
    """Guards real init + doctor against AttributeError crashes from envconf booleans.

    Invariant: doctor must exit with structured check output and no AttributeError.

    Before the lifecycle fix, `envconf.get()` returned bool but lifecycle.py
    called `.lower()` on it, producing AttributeError on default env vars.
    doctor exercises that path through: cmd_doctor → run_all_checks →
    _check_runtime_current → runtime.health() → lifecycle imports.
    """

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="daecore-smoke-init-"))
        docs = self.tmpdir / "docs"
        docs.mkdir()
        (docs / "lessons.md").write_text(
            "# Lessons\n\n- example lesson for smoke test\n", encoding="utf-8"
        )

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_init_no_prompt_produces_valid_toml(self):
        """init --no-prompt writes a parseable daecore.toml.

        `--no-prompt` selects the 'default' template without stdin interaction,
        making this safe for non-TTY environments.
        """
        result = _run(
            "init", "--no-prompt", "--no-golden", "--dir", str(self.tmpdir),
            timeout=30,
        )
        self.assertEqual(
            result.returncode, 0,
            f"init --no-prompt exited {result.returncode}. "
            f"stdout={result.stdout!r} stderr={result.stderr!r}",
        )
        toml_path = self.tmpdir / "daecore.toml"
        self.assertTrue(toml_path.exists(), "daecore.toml must be written by init")
        content = toml_path.read_text(encoding="utf-8")
        try:
            import tomllib
            tomllib.loads(content)
        except ImportError:
            try:
                import tomli  # type: ignore[import]
                tomli.loads(content)
            except ImportError:
                import tomlkit  # type: ignore[import]
                tomlkit.loads(content)

    def test_doctor_no_attribute_error(self):
        """doctor must not crash with AttributeError or ImportError.

        doctor may exit 1 (FAIL findings on a fresh install), but the output
        must contain structured check markers and no crash traceback.

        The AttributeError regression: envconf.get() returns bool; lifecycle.py
        called .lower() on it. Fixing this required removing the .lower() call
        and using the bool return directly.
        """
        _run(
            "init", "--no-prompt", "--no-golden", "--dir", str(self.tmpdir),
            timeout=30,
        )
        toml_path = self.tmpdir / "daecore.toml"
        if not toml_path.exists():
            self.skipTest("init did not produce daecore.toml")

        result = _run(
            "--config", str(toml_path),
            "doctor",
            timeout=30,
            env_extra={"DAECORE_HOME": str(self.tmpdir / ".daecore-smoke")},
        )
        stderr = result.stderr
        self.assertNotIn(
            "AttributeError", stderr,
            f"AttributeError means lifecycle envconf bool regression. stderr={stderr!r}",
        )
        self.assertNotIn(
            "ImportError", stderr,
            f"ImportError in doctor. stderr={stderr!r}",
        )
        combined = result.stdout + result.stderr
        has_marker = any(
            marker in combined
            for marker in ("[ OK]", "[WARN]", "[FAIL]", "[SKIP]", "[INFO]",
                           "OK  ", "WARN", "FAIL", "SKIP", "summary:")
        )
        self.assertTrue(
            has_marker,
            f"doctor output must contain structured check markers. combined={combined!r}",
        )


@pytest.mark.smoke
class DaemonLockReleaseSmokeTests(unittest.TestCase):
    """Guards the daemon.lock post-release invariant: read_lock_owner returns None.

    Invariant: after acquire_exclusive exits its context, read_lock_owner must
    return None even though the lock file remains on disk.

    The pre-fix bug: read_lock_owner only checked file existence and read the
    file body, returning stale (pid, ts) content after clean shutdown. This
    caused runtime.health() to misreport STARTING or UP for a dead daemon.

    The fix: read_lock_owner probes the OS lock (non-blocking). If no process
    holds the OS lock, the file content is treated as stale and None is returned.

    Uses in-process acquire_exclusive rather than spawning a real daemon because
    a full daemon startup requires ONNX model loading (~minutes cold on Windows
    + OneDrive). The acquire/release contract is identical. The cross-process
    variant lives in test_daemon_lock_stale.py.
    """

    def test_read_lock_owner_returns_none_after_clean_release(self):
        """read_lock_owner returns None once acquire_exclusive's context exits.

        The lock file persists on disk after release; the test explicitly checks
        this to confirm we are exercising the stale-content scenario, not a
        missing-file scenario.
        """
        from daecore.daemon.lock import acquire_exclusive, read_lock_owner

        with tempfile.TemporaryDirectory(prefix="daecore-smoke-lock-") as td:
            lock_path = Path(td) / "daemon.lock"

            with acquire_exclusive(lock_path):
                owner_while_held = read_lock_owner(lock_path)
                self.assertIsNotNone(
                    owner_while_held,
                    "read_lock_owner must return (pid, ts) while the OS lock is held",
                )

            self.assertTrue(
                lock_path.exists(),
                "lock file must remain on disk after release (this is the stale-content scenario)",
            )

            owner_after = read_lock_owner(lock_path)
            self.assertIsNone(
                owner_after,
                f"read_lock_owner must return None after clean release; "
                f"got {owner_after!r}. Stale file content must not be treated as a live owner.",
            )

    def test_stale_lock_file_content_is_ignored(self):
        """A lock file with a valid PID+timestamp but no OS lock returns None.

        Simulates the on-disk state after clean daemon shutdown: the file body
        was written during the previous acquire, but no process holds the lock.
        """
        from daecore.daemon.lock import read_lock_owner

        with tempfile.TemporaryDirectory(prefix="daecore-smoke-stale-") as td:
            lock_path = Path(td) / "daemon.lock"
            lock_path.write_text("99999\n2026-01-01T00:00:00+00:00\n", encoding="utf-8")
            result = read_lock_owner(lock_path)
            self.assertIsNone(
                result,
                f"stale lock file with no OS lock must return None; got {result!r}",
            )


@pytest.mark.smoke
@unittest.skipIf(
    sys.platform == "win32",
    "Symlink creation requires Developer Mode or elevated privileges on Windows. "
    "The runtime.py _read_pointer fix (is_symlink before exists) is exercised "
    "on Windows via the text-marker fallback in test_runtime_broken_symlink.py.",
)
class BrokenSymlinkSmokeTests(unittest.TestCase):
    """POSIX-only: a broken runtime/current symlink must classify as BROKEN, not DOWN.

    Invariant: health() returns RuntimeState.BROKEN when runtime/current is a
    symlink whose target no longer exists.

    Pre-fix bug: _read_pointer called link.exists() first. Path.exists() follows
    symlinks; a broken symlink returns False, so _read_pointer returned None.
    health() then saw no pointer and reported DOWN instead of BROKEN, causing
    doctor to skip the repair path entirely.

    Fix: _read_pointer checks is_symlink() before exists(). A broken symlink
    returns True from is_symlink() and os.readlink() returns the dead target
    path. health() sees a non-None path that does not exist and sets BROKEN.
    """

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="daecore-smoke-symlink-"))
        self.daecore_home = self.tmpdir / ".daecore"
        self.daecore_home.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_health_reports_broken_for_dangling_symlink(self):
        """health() returns BROKEN when runtime/current points at a deleted target.

        A DOWN result here means _read_pointer still returns None for broken
        symlinks, i.e. the exists()-before-is_symlink() bug has returned.
        """
        runtime_dir = self.daecore_home / "runtime"
        runtime_dir.mkdir(parents=True)
        target = runtime_dir / "daecore-1.0.0"
        current_link = runtime_dir / "current"

        target.mkdir()
        os.symlink(str(target), str(current_link))
        target.rmdir()

        self.assertTrue(current_link.is_symlink(), "precondition: current must be a symlink")
        self.assertFalse(current_link.exists(), "precondition: symlink target must be gone")

        with patch.dict(os.environ, {"DAECORE_HOME": str(self.daecore_home)}):
            from daecore.daemon import runtime as _runtime
            from daecore.daemon.runtime import RuntimeState
            h = _runtime.health()

        self.assertEqual(
            h.state, RuntimeState.BROKEN,
            f"health() must return BROKEN for a dangling symlink; got {h.state}. "
            f"A DOWN result means _read_pointer still treats broken symlinks as absent.",
        )


@pytest.mark.smoke
class McpStdioSmokeTests(unittest.TestCase):
    """Guards the MCP server and launcher against import-time crashes.

    Invariant: daecore.server, daecore.server.lifecycle, and
    daecore.scripts.mcp_launcher must all import without AttributeError or
    ImportError. These are the first two code paths that break when either
    of the two import-path regressions is present.

    A full stdio JSON-RPC round-trip (initialize + tools/list) is deferred
    because ONNX model warmup costs minutes cold on this Windows machine.
    The import-smoke catches the same class of regressions at minimal cost.
    """

    def test_server_and_cli_imports_are_clean(self):
        """daecore.server, lifecycle, and cmd_evaluate import without crash.

        An ImportError here means cmd_evaluate's module path is wrong.
        An AttributeError here means lifecycle.py called .lower() on a bool.
        Both regression classes surface at import time in a fresh subprocess.
        """
        probe = subprocess.run(
            [
                PYTHON, "-c",
                (
                    "import sys; sys.path.insert(0, r'" + _SRC + "'); "
                    "import daecore.server; "
                    "import daecore.server.lifecycle; "
                    "from daecore.cli import cmd_evaluate; "
                    "print('OK')"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            env={**{k: v for k, v in os.environ.items() if k != "DAECORE_CONFIG"}, "DAECORE_DISABLE_MIGRATION": "1"},
        )
        self.assertEqual(
            probe.returncode, 0,
            f"server/lifecycle/cmd_evaluate import failed. stderr={probe.stderr!r}",
        )
        self.assertIn("OK", probe.stdout)
        self.assertNotIn(
            "AttributeError", probe.stderr,
            f"AttributeError means lifecycle bool regression is back. stderr={probe.stderr!r}",
        )
        self.assertNotIn(
            "ImportError", probe.stderr,
            f"ImportError means cmd_evaluate module path is wrong. stderr={probe.stderr!r}",
        )

    def test_mcp_launcher_imports_cleanly(self):
        """daecore.scripts.mcp_launcher imports without error.

        The launcher is the module behind the daecore-mcp console script;
        an import failure here breaks all MCP-host integrations silently.
        """
        probe = subprocess.run(
            [
                PYTHON, "-c",
                (
                    "import sys; sys.path.insert(0, r'" + _SRC + "'); "
                    "import daecore.scripts.mcp_launcher; "
                    "print('OK')"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            env={k: v for k, v in os.environ.items() if k != "DAECORE_CONFIG"},
        )
        self.assertEqual(
            probe.returncode, 0,
            f"mcp_launcher import failed. stderr={probe.stderr!r}",
        )
        self.assertIn("OK", probe.stdout)
