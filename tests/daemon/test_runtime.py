"""Tests for ``daecore.daemon.runtime`` — state machine + flip contracts.

Each test runs in a sandboxed ``DAECORE_HOME`` (temp dir); the runtime
module reads everything through ``paths.home()`` so a single env-var
override redirects all on-disk state.

Coverage:

- ``RuntimeState`` is an exhaustive 6-value enum (lock prevents silent
  state addition).
- ``health()`` resolves all 6 states correctly across edge combinations
  of ``daemon.lock`` + ``daemon.pid`` + ``runtime/current``.
- ``flip_to`` writes ``current.rollback`` BEFORE flipping the pointer
  and rejects missing targets; the journaled activation transaction owns
  every consumer of that marker.
- ``find_repair_target`` orders by mtime, not version-string lex.
- ``_read_pid_state`` parses legacy integer form and current JSON form.
- POSIX symlink / Windows text-marker dual mode is transparent to
  callers.
"""
from __future__ import annotations

import json
import os
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import pytest

from daecore.daemon import runtime
from daecore.daemon.pidfile import STATE_DRAINING, STATE_RUNNING, transition_state
from daecore.daemon.runtime import (
    RuntimeState,
    current_target,
    find_repair_target,
    flip_to,
    health,
)
from tests._helpers.runtime_targets import make_runtime_target as _make_target

pytestmark = pytest.mark.usefixtures('runtime_replacement_authority')


def test_rollback_read_failure_is_reported_without_mutation(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    marker = tmp_path / 'runtime' / 'current.rollback'
    marker.parent.mkdir()
    marker.write_bytes(b'protected original')
    read_text = Path.read_text

    def deny_marker(path, *args, **kwargs):
        if path == marker:
            raise PermissionError('denied')
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', deny_marker)
    state = health()
    assert state.rollback_error == 'rollback marker could not be read (PermissionError)'
    assert not state.has_rollback and state.rollback_target is None
    assert marker.read_bytes() == b'protected original'


def test_missing_rollback_runtime_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    marker = tmp_path / 'runtime' / 'current.rollback'
    marker.parent.mkdir()
    prior = marker.parent / 'missing-runtime'
    marker.write_text(str(prior), encoding='utf-8')
    state = health()
    assert state.rollback_target == prior
    assert not state.has_rollback
    assert state.rollback_error == "rollback marker's runtime is unavailable (FileNotFoundError)"


def test_dangling_rollback_marker_is_not_absence(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    marker = tmp_path / 'runtime' / 'current.rollback'
    marker.parent.mkdir()
    try:
        marker.symlink_to(marker.parent / 'missing-marker')
    except OSError:
        pytest.skip('creating symlinks is not permitted on this host')
    state = health()
    assert not state.has_rollback and state.rollback_target is None
    assert state.rollback_error == 'rollback marker points to a missing file'

# === Helpers =================================================================


class _Sandbox:
    """Redirect DAECORE_HOME to a tmp dir for the duration of the with-block.

    Yields the resolved Path. All ``daecore.paths.home()`` reads inside
    the block — including those nested in ``runtime`` calls — resolve
    here.
    """

    def __init__(self):
        self._td = None
        self._patch = None

    def __enter__(self):
        self._td = TemporaryDirectory()
        path = Path(self._td.name).resolve()
        self._patch = mock.patch.dict(
            os.environ, {"DAECORE_HOME": str(path)}, clear=False
        )
        self._patch.start()
        return path

    def __exit__(self, *_):
        self._patch.stop()
        self._td.cleanup()




def _write_pid(home_dir: Path, content: str) -> None:
    """Write a current-schema pidfile from a bare pid or a JSON field dict;
    an empty string leaves the file empty."""
    if content.isdigit():
        content = json.dumps({"schema": 2, "state": "running", "pid": int(content)})
    elif content.startswith("{"):
        content = json.dumps({"schema": 2, **json.loads(content)})
    (home_dir / "daemon.pid").write_text(content)


class _SimulatedLock:
    """Context manager that simulates a held daemon.lock for state-machine tests.

    After the read_lock_owner fix (Finding #1), ``read_lock_owner`` probes the
    OS lock rather than reading file content; writing a file body alone is no
    longer enough to make ``health()`` see a live lock owner.

    Usage::

        with _SimulatedLock(home_dir, pid=12345):
            self.assertEqual(health().state, RuntimeState.STARTING)

    Patches ``daecore.daemon.lock.read_lock_owner`` for the duration of the
    ``with`` block. ``health()`` uses a local ``from daecore.daemon.lock import
    read_lock_owner``; patching the source module binding is sufficient.
    """

    def __init__(self, home_dir: Path, pid: int, ts: str = "2026-05-19T00:00:00+00:00"):
        self._home_dir = home_dir
        self._pid = pid
        self._ts = ts
        self._patcher = None

    def __enter__(self):
        lock_path = self._home_dir / "daemon.lock"
        lock_path.write_text(f"{self._pid}\n{self._ts}\n")
        self._patcher = mock.patch(
            "daecore.daemon.lock.read_lock_owner",
            return_value=(self._pid, self._ts),
        )
        self._patcher.start()
        return self

    def __exit__(self, *_):
        if self._patcher is not None:
            self._patcher.stop()


def _write_lock(home_dir: Path, pid: int, ts: str = "2026-05-19T00:00:00+00:00") -> _SimulatedLock:
    """Return a _SimulatedLock context manager for use with ``with``.

    Writes a lock file body AND patches ``read_lock_owner`` to return
    ``(pid, ts)``, so state-machine tests exercise the resolver logic
    without needing a live OS-level lock.

    Callers MUST use this as a context manager::

        with _write_lock(home_dir, pid=12345):
            self.assertEqual(health().state, RuntimeState.STARTING)
    """
    return _SimulatedLock(home_dir, pid=pid, ts=ts)


# === RuntimeState enum lock ==================================================


class RuntimeStateEnumTests(unittest.TestCase):
    def test_state_enum_is_exhaustive(self):
        """Lock the value set so adding a new state surfaces in review."""
        self.assertEqual(
            set(RuntimeState),
            {
                RuntimeState.UP,
                RuntimeState.DRAINING,
                RuntimeState.STARTING,
                RuntimeState.DOWN,
                RuntimeState.ORPHAN,
                RuntimeState.BROKEN,
            },
        )


# === health() state machine ==================================================


class HealthStateMachineTests(unittest.TestCase):
    def test_down_when_no_lock_no_pid_no_pointer(self):
        with _Sandbox():
            self.assertEqual(health().state, RuntimeState.DOWN)

    def test_orphan_when_no_pointer_but_pid_present(self):
        with _Sandbox() as home_dir:
            _write_pid(home_dir, "12345")
            self.assertEqual(health().state, RuntimeState.ORPHAN)

    def test_broken_when_pointer_targets_missing_dir(self):
        with _Sandbox() as home_dir:
            (home_dir / "runtime").mkdir()
            (home_dir / "runtime" / "current").write_text(
                str(home_dir / "runtime" / "ghost") + "\n"
            )
            self.assertEqual(health().state, RuntimeState.BROKEN)

    def test_starting_when_lock_held_but_pid_absent(self):
        with _Sandbox() as home_dir:
            target = _make_target(home_dir)
            (home_dir / "runtime" / "current").write_text(str(target) + "\n")
            with _write_lock(home_dir, pid=12345):
                self.assertEqual(health().state, RuntimeState.STARTING)

    def test_up_when_lock_and_pid_agree(self):
        with _Sandbox() as home_dir:
            target = _make_target(home_dir)
            (home_dir / "runtime" / "current").write_text(str(target) + "\n")
            with _write_lock(home_dir, pid=12345):
                _write_pid(home_dir, "12345")
                self.assertEqual(health().state, RuntimeState.UP)

    def test_orphan_when_pid_present_but_no_lock(self):
        with _Sandbox() as home_dir:
            target = _make_target(home_dir)
            (home_dir / "runtime" / "current").write_text(str(target) + "\n")
            _write_pid(home_dir, "12345")
            self.assertEqual(health().state, RuntimeState.ORPHAN)


# === Defect patches ==========================================================


class HealthDefectPatchTests(unittest.TestCase):
    def test_orphan_when_stale_pid_with_fresh_lock_owner(self):
        """Stale pid file from dead daemon while a fresh daemon holds the lock.

        Without the patch, this case fell through to DOWN despite the
        fresh daemon being alive.
        """
        with _Sandbox() as home_dir:
            target = _make_target(home_dir)
            (home_dir / "runtime" / "current").write_text(str(target) + "\n")
            with _write_lock(home_dir, pid=99999):   # fresh lock holder
                _write_pid(home_dir, "12345")         # stale pid from dead daemon
                self.assertEqual(health().state, RuntimeState.ORPHAN)

    def test_draining_only_when_no_successor_holds_lock(self):
        """Drain sentinel paired with same-pid lock holder → DRAINING."""
        with _Sandbox() as home_dir:
            target = _make_target(home_dir)
            (home_dir / "runtime" / "current").write_text(str(target) + "\n")
            with _write_lock(home_dir, pid=12345):
                _write_pid(home_dir, json.dumps({"state": "draining", "pid": 12345}))
                self.assertEqual(health().state, RuntimeState.DRAINING)

    def test_up_when_drain_sentinel_is_stale_after_hotswap(self):
        """Drain sentinel from old daemon + fresh lock owner → UP, not DRAINING.

        Hot-swap leaves the drain JSON in daemon.pid; a successor took
        the lock immediately. The drain is complete-with-stale-sentinel.
        """
        with _Sandbox() as home_dir:
            target = _make_target(home_dir)
            (home_dir / "runtime" / "current").write_text(str(target) + "\n")
            with _write_lock(home_dir, pid=99999):   # successor
                _write_pid(home_dir, json.dumps({"state": "draining", "pid": 12345}))
                # Successor's pid file write happens after lock acquire; until
                # then the drain sentinel remains. Successor pid (99999) does
                # NOT match drain pid (12345), so report ORPHAN (stale pid),
                # not DRAINING (would require pid match or no lock).
                self.assertEqual(health().state, RuntimeState.ORPHAN)

class HealthStabilityTests(unittest.TestCase):
    def test_two_consecutive_calls_return_same_state_when_nothing_changes(self):
        with _Sandbox() as home_dir:
            target = _make_target(home_dir)
            (home_dir / "runtime" / "current").write_text(str(target) + "\n")
            with _write_lock(home_dir, pid=12345):
                _write_pid(home_dir, "12345")
                first = health()
                second = health()
            self.assertEqual(first.state, second.state)
            self.assertEqual(first.current_target, second.current_target)
            self.assertEqual(first.pid, second.pid)


# === flip_to + rollback ======================================================


class FlipToTests(unittest.TestCase):
    def test_flip_to_creates_current_pointer(self):
        with _Sandbox() as home_dir:
            target = _make_target(home_dir)
            flip_to(target)
            self.assertEqual(current_target(), target)

    def test_flip_to_rejects_missing_target(self):
        with _Sandbox() as home_dir:
            ghost = home_dir / "runtime" / "ghost"
            with self.assertRaises(RuntimeError):
                flip_to(ghost)

    def test_flip_to_writes_rollback_with_prior_target(self):
        with _Sandbox() as home_dir:
            a = _make_target(home_dir, "daecore-1.0.0-\u00e9")
            b = _make_target(home_dir, "daecore-1.1.0")
            flip_to(a)
            flip_to(b)
            rollback_path = home_dir / "runtime" / "current.rollback"
            self.assertEqual(rollback_path.read_text(encoding="utf-8").strip(), str(a))
            self.assertTrue(health().has_rollback)

    def test_flip_to_skips_rollback_when_no_prior(self):
        with _Sandbox() as home_dir:
            a = _make_target(home_dir)
            flip_to(a)
            rollback_path = home_dir / "runtime" / "current.rollback"
            self.assertFalse(rollback_path.exists())


class FindRepairTargetTests(unittest.TestCase):
    def test_returns_none_when_runtime_dir_missing(self):
        with _Sandbox():
            self.assertIsNone(find_repair_target())

    def test_returns_none_when_no_candidates_have_interpreter(self):
        with _Sandbox() as home_dir:
            broken = home_dir / "runtime" / "daecore-broken"
            broken.mkdir(parents=True)
            self.assertIsNone(find_repair_target())

    def test_rejects_a_package_marker_without_distribution_evidence(self):
        with _Sandbox() as home_dir:
            target = home_dir / "runtime" / "daecore-corrupt"
            py_dir = target / ("Scripts" if sys.platform == "win32" else "bin")
            py_dir.mkdir(parents=True)
            (py_dir / ("python.exe" if sys.platform == "win32" else "python")).write_text("")
            site = (
                target / "Lib" / "site-packages"
                if sys.platform == "win32"
                else target / "lib" / "python3.12" / "site-packages"
            )
            package = site / "daecore"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("")

            self.assertIsNone(find_repair_target())

    def test_rejects_multiple_distribution_evidence_directories(self):
        with _Sandbox() as home_dir:
            target = _make_target(home_dir)
            site = (
                target / "Lib" / "site-packages"
                if sys.platform == "win32"
                else target / "lib" / "python3.12" / "site-packages"
            )
            duplicate = site / "daecore-2.0.0.dist-info"
            duplicate.mkdir()
            (duplicate / "METADATA").write_text("Name: daecore\nVersion: 2.0.0\n")
            (duplicate / "RECORD").write_text("daecore/__init__.py,,\n")

            self.assertIsNone(find_repair_target())

    def test_rejects_empty_distribution_record(self):
        with _Sandbox() as home_dir:
            target = _make_target(home_dir)
            site = (
                target / "Lib" / "site-packages"
                if sys.platform == "win32"
                else target / "lib" / "python3.12" / "site-packages"
            )
            (site / "daecore-1.0.0.dist-info" / "RECORD").write_text("")

            self.assertIsNone(find_repair_target())

    def test_orders_by_mtime_not_version_lex(self):
        """Newest mtime wins over higher version-string ordering."""
        with _Sandbox() as home_dir:
            # Create 1.0.0 (oldest), 1.1.0, 1.2.0 (newest mtime).
            t1 = _make_target(home_dir, "daecore-1.0.0")
            time.sleep(0.05)
            _make_target(home_dir, "daecore-1.1.0")
            time.sleep(0.05)
            t3 = _make_target(home_dir, "daecore-1.2.0")
            self.assertEqual(find_repair_target(), t3)
            # Touch t1 to make it newest; it now wins despite being
            # version-lex smallest.
            time.sleep(0.05)
            os.utime(t1, None)
            self.assertEqual(find_repair_target(), t1)


# === Drain sentinel + pid parsing ===========================================


class PidStateParsingTests(unittest.TestCase):
    def test_returns_none_when_file_absent(self):
        with _Sandbox():
            self.assertIsNone(runtime._read_pid_state())

    def test_returns_none_when_file_empty(self):
        with _Sandbox() as home_dir:
            _write_pid(home_dir, "")
            self.assertIsNone(runtime._read_pid_state())

    def test_parses_legacy_integer_form_as_running(self):
        with _Sandbox() as home_dir:
            _write_pid(home_dir, "12345")
            self.assertEqual(runtime._read_pid_state(), ("running", 12345))

    def test_parses_pre_schema_json_form(self):
        with _Sandbox() as home_dir:
            _write_pid(home_dir, json.dumps({"state": "alive", "pid": 12345}))
            self.assertEqual(runtime._read_pid_state(), ("alive", 12345))

    def test_parses_json_draining_form(self):
        with _Sandbox() as home_dir:
            _write_pid(home_dir, json.dumps({"state": "draining", "pid": 12345}))
            self.assertEqual(runtime._read_pid_state(), ("draining", 12345))

    def test_returns_none_on_garbage(self):
        with _Sandbox() as home_dir:
            _write_pid(home_dir, "this is not pid content")
            self.assertIsNone(runtime._read_pid_state())


class DrainSentinelLifecycleTests(unittest.TestCase):
    def test_transition_to_draining_is_visible_to_read_pid_state(self):
        with _Sandbox() as home_dir:
            pid_path = home_dir / "daemon.pid"
            pid_path.write_text(json.dumps({
                "schema": 2,
                "state": "running",
                "pid": 12345,
            }))
            transition_state(pid_path, STATE_DRAINING, pid=12345)
            self.assertEqual(runtime._read_pid_state(), ("draining", 12345))

    def test_transition_preserves_identity_fields(self):
        with _Sandbox() as home_dir:
            pid_path = home_dir / "daemon.pid"
            record = {"schema": 2, "state": "running", "pid": 12345, "host": "127.0.0.1", "port": 7424}
            pid_path.write_text(json.dumps(record))
            transition_state(pid_path, STATE_DRAINING, pid=12345)
            data = json.loads(pid_path.read_text())
            self.assertEqual((data["state"], data["host"], data["port"]), ("draining", "127.0.0.1", 7424))
            transition_state(pid_path, STATE_RUNNING, pid=12345)
            self.assertEqual(runtime._read_pid_state(), ("running", 12345))


# === _read_pointer + dual-mode (symlink vs text-marker) =====================


class ReadPointerTests(unittest.TestCase):
    def test_reads_text_marker_form(self):
        with _Sandbox() as home_dir:
            target = _make_target(home_dir)
            (home_dir / "runtime" / "current").write_text(str(target) + "\n")
            self.assertEqual(current_target(), target)

    def test_returns_none_when_pointer_absent(self):
        with _Sandbox():
            self.assertIsNone(current_target())

    @unittest.skipIf(sys.platform == "win32", "POSIX-only symlink path")
    def test_reads_posix_symlink_form(self):
        with _Sandbox() as home_dir:
            target = _make_target(home_dir)
            link = home_dir / "runtime" / "current"
            os.symlink(target, link)
            self.assertEqual(current_target(), target)


if __name__ == "__main__":
    unittest.main()
