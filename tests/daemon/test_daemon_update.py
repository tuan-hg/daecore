"""Explicit update primitives and passive release-notice coverage."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.usefixtures("runtime_replacement_authority")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.daemon import update  # noqa: E402
from daecore.daemon.update import (  # noqa: E402
    DEFAULT_POLL_INTERVAL_SEC,
    UpdateState,
    UpdateStateError,
    committed_revision,
    install_side_by_side,
    parse_version_tuple,
    poll_pypi_latest,
    remove_runtime_tree,
)


class _FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _pypi_response(releases, *, info_version=None):
    body = {
        "info": {"version": info_version},
        "releases": releases,
    }
    return _FakeResp(json.dumps(body).encode("utf-8"))


def test_passive_local_revision_probes_do_not_allocate_a_console(monkeypatch) -> None:
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout="a" * 40, stderr="")

    monkeypatch.setattr(
        update,
        "no_window_kwargs",
        lambda: {"creationflags": 77},
        raising=False,
    )
    monkeypatch.setattr(update.subprocess, "run", fake_run)

    assert update.committed_revision("C:/source") == "a" * 40
    assert calls[0][1]["creationflags"] == 77


class PyPIPollerTests:
    def test_selects_newest_non_yanked_stable_release(self):
        response = _pypi_response({
            "1.9.0": [{"yanked": False}],
            "1.10.0": [{"yanked": False}],
            "2.0.0rc1": [{"yanked": False}],
            "2.0.0": [{"yanked": True}],
        })

        result = poll_pypi_latest(urlopen=lambda *_a, **_k: response)

        assert result.latest_version == "1.10.0"
        assert result.error is None
    def test_yanked_info_version_is_not_used_as_a_fallback(self):
        response = _pypi_response(
            {"2.0.0": [{"yanked": True}]},
            info_version="2.0.0",
        )

        result = poll_pypi_latest(urlopen=lambda *_a, **_k: response)

        assert result.latest_version is None
        assert result.error == "pypi-shape: no stable release"

    def test_post_release_orders_after_its_base_release(self):
        assert update.version_is_newer("1.2.0.post1", "1.2.0") is True

    def test_uses_stable_info_version_when_release_rows_are_absent(self):
        response = _pypi_response({}, info_version="2.1.0")

        result = poll_pypi_latest(urlopen=lambda *_a, **_k: response)

        assert result.latest_version == "2.1.0"

    def test_network_failure_is_data(self):
        def unavailable(*_args, **_kwargs):
            raise OSError("offline")

        result = poll_pypi_latest(urlopen=unavailable)

        assert result.latest_version is None
        assert result.error is not None
        assert "pypi-unreachable" in result.error

    @pytest.mark.parametrize("payload", [b"not-json", b"{}", b'{"releases": {}}'])
    def test_malformed_or_empty_payload_has_no_candidate(self, payload):
        result = poll_pypi_latest(
            urlopen=lambda *_a, **_k: _FakeResp(payload),
        )

        assert result.latest_version is None
        assert result.error is not None


class UpdateStateTests:
    def test_round_trip_preserves_one_strict_state_record(self, tmp_path):
        path = tmp_path / "update-state.json"
        state = UpdateState(
            source_kind="local",
            installed_version="0.2.0",
            runtime_target=str(tmp_path / "runtime"),
            source_path=str(tmp_path / "source"),
            source_hash="a" * 64,
            source_revision="b" * 40,
            checked_at=10.5,
            latest_revision="c" * 40,
        )

        update.write_update_state(state, path)

        assert update.read_update_state(path) == state
        assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 1

    def test_notice_fields_do_not_change_installed_provenance(self, tmp_path):
        state = UpdateState(
            source_kind="published", installed_version="1.0.0",
            runtime_target=str(tmp_path / "runtime"), checked_at=1.0,
        )
        refreshed = replace(
            state, checked_at=2.0, latest_version="1.1.0",
            human_notified_at=3.0, human_notified_target="1.1.0",
        )

        assert update.same_update_provenance(state, refreshed)

    def test_legacy_or_partial_shapes_are_rejected(self, tmp_path):
        path = tmp_path / "update-state.json"
        path.write_text(
            json.dumps({"source_hash": "a" * 64, "version": "0.1.0"}),
            encoding="utf-8",
        )

        with pytest.raises(UpdateStateError, match="unsupported shape"):
            update.read_update_state(path)

    def test_local_state_requires_exact_source_provenance(self, tmp_path):
        with pytest.raises(UpdateStateError, match="requires source_path and source_hash"):
            update.write_update_state(
                UpdateState(
                    source_kind="local",
                    installed_version="0.2.0",
                    runtime_target=str(tmp_path / "runtime"),
                ),
                tmp_path / "update-state.json",
            )

    def test_committed_revision_ignores_dirty_worktree_bytes(self, tmp_path):
        source = tmp_path / "source"
        source.mkdir()
        subprocess.run(["git", "init", "-q", str(source)], check=True)
        subprocess.run(
            ["git", "-C", str(source), "config", "user.email", "test@example.invalid"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(source), "config", "user.name", "Daecore Test"],
            check=True,
        )
        tracked = source / "tracked.txt"
        tracked.write_text("committed", encoding="utf-8")
        subprocess.run(["git", "-C", str(source), "add", "tracked.txt"], check=True)
        subprocess.run(["git", "-C", str(source), "commit", "-q", "-m", "base"], check=True)
        before = committed_revision(source)
        tracked.write_text("dirty", encoding="utf-8")

        assert before is not None
        assert committed_revision(source) == before

    def test_local_notice_requires_a_descendant_commit(self, tmp_path):
        source = tmp_path / "source"
        source.mkdir()
        subprocess.run(["git", "init", "-q", str(source)], check=True)
        subprocess.run(
            ["git", "-C", str(source), "config", "user.email", "test@example.invalid"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(source), "config", "user.name", "Daecore Test"],
            check=True,
        )
        tracked = source / "tracked.txt"
        tracked.write_text("base", encoding="utf-8")
        subprocess.run(["git", "-C", str(source), "add", "tracked.txt"], check=True)
        subprocess.run(["git", "-C", str(source), "commit", "-q", "-m", "base"], check=True)
        base = committed_revision(source)
        tracked.write_text("next", encoding="utf-8")
        subprocess.run(["git", "-C", str(source), "commit", "-q", "-am", "next"], check=True)
        descendant = committed_revision(source)

        assert base is not None and descendant is not None
        assert update._newer_committed_revision(source, base) == (descendant, None)

        subprocess.run(["git", "-C", str(source), "checkout", "-q", "--detach", base], check=True)
        assert update._newer_committed_revision(source, descendant) == (None, None)

    def test_passive_refresh_records_notice_and_never_installs(self, tmp_path, monkeypatch):
        path = tmp_path / "update-state.json"
        monkeypatch.setattr(update, "update_state_path", lambda: path)
        monkeypatch.setattr(update, "passive_update_checks_enabled", lambda: True)
        monkeypatch.setattr("daecore.paths.home", lambda: tmp_path)
        monkeypatch.setattr(
            update,
            "_initial_published_state",
            lambda: UpdateState(
                source_kind="published",
                installed_version="1.0.0",
                runtime_target=str(tmp_path / "runtime"),
            ),
        )
        monkeypatch.setattr(
            update,
            "install_side_by_side",
            lambda **_kwargs: pytest.fail("passive refresh must not install"),
        )
        response = _pypi_response({"1.1.0": [{"yanked": False}]})

        assert update.refresh_release_notice(
            now=100.0,
            urlopen=lambda *_a, **_k: response,
        ) is True

        state = update.read_update_state(path)
        assert state is not None
        assert state.latest_version == "1.1.0"
        assert state.checked_at == 100.0

    def test_passive_opt_out_skips_even_the_probe(self, monkeypatch):
        monkeypatch.setattr(update, "passive_update_checks_enabled", lambda: False)

        assert update.refresh_release_notice(
            urlopen=lambda *_a, **_k: pytest.fail("network probe must not run"),
        ) is False

    def test_in_flight_probe_cannot_overwrite_new_provenance(self, tmp_path, monkeypatch):
        path = tmp_path / "update-state.json"
        monkeypatch.setattr(update, "update_state_path", lambda: path)
        monkeypatch.setattr(update, "passive_update_checks_enabled", lambda: True)
        monkeypatch.setattr("daecore.paths.home", lambda: tmp_path)
        original = UpdateState(
            source_kind="published",
            installed_version="1.0.0",
            runtime_target=str(tmp_path / "runtime-1"),
        )
        replacement = UpdateState(
            source_kind="published",
            installed_version="1.1.0",
            runtime_target=str(tmp_path / "runtime-2"),
        )
        update.write_update_state(original, path)

        def poll_then_replace(*_args, **_kwargs):
            update.write_update_state(replacement, path)
            return _pypi_response({"2.0.0": [{"yanked": False}]})

        assert update.refresh_release_notice(
            now=200.0,
            urlopen=poll_then_replace,
        ) is False
        assert update.read_update_state(path) == replacement


class SeedLauncherTests:
    @staticmethod
    def _site(venv: Path) -> Path:
        site = venv / "Lib" / "site-packages"
        site.mkdir(parents=True)
        return site

    def test_refresh_copies_and_verifies_only_the_entry_module(self, tmp_path):
        seed = tmp_path / "seed"
        target = tmp_path / "runtime" / "daecore-2"
        seed_site = self._site(seed)
        target_site = self._site(target)
        (seed_site / "_daecore_entry.py").write_text(
            "LAUNCHER_PROTOCOL_VERSION = 1\n", encoding="utf-8",
        )
        (target_site / "_daecore_entry.py").write_text(
            "LAUNCHER_PROTOCOL_VERSION = 2\n", encoding="utf-8",
        )
        launcher = tmp_path / "daecore.exe"
        launcher.write_bytes(
            b"binary-prefix#!" + str(seed / "Scripts" / "python.exe").encode()
            + b"\nPK\x03\x04from _daecore_entry import main\n"
        )

        before = update.inspect_seed_launcher(launcher_executable=launcher)
        assert before.seed_venv == seed
        assert before.protocol_version == 1
        assert before.current is False

        result = update.refresh_seed_launcher(
            target, launcher_executable=launcher,
        )

        assert result.current is True
        assert result.protocol_version == 2
        assert (seed_site / "_daecore_entry.py").read_text(encoding="utf-8") == (
            target_site / "_daecore_entry.py"
        ).read_text(encoding="utf-8")

    def test_refresh_refuses_a_wrapper_owned_by_the_old_cli(self, tmp_path):
        seed = tmp_path / "seed"
        target = tmp_path / "runtime" / "daecore-2"
        seed_site = self._site(seed)
        target_site = self._site(target)
        old = "LAUNCHER_PROTOCOL_VERSION = 1\n"
        (seed_site / "_daecore_entry.py").write_text(old, encoding="utf-8")
        (target_site / "_daecore_entry.py").write_text(
            "LAUNCHER_PROTOCOL_VERSION = 2\n", encoding="utf-8",
        )
        launcher = tmp_path / "daecore.exe"
        launcher.write_bytes(
            b"binary-prefix#!" + str(seed / "Scripts" / "python.exe").encode()
            + b"\nPK\x03\x04from daecore.cli import main\n"
        )

        with pytest.raises(RuntimeError, match="does not target _daecore_entry"):
            update.refresh_seed_launcher(target, launcher_executable=launcher)

        assert (seed_site / "_daecore_entry.py").read_text(encoding="utf-8") == old

    def test_update_refreshes_target_protocol_even_when_predecessor_is_current(
        self, tmp_path, monkeypatch,
    ):
        from daecore.cli.update_commands import _refresh_stable_launcher

        seed, target = tmp_path / "seed", tmp_path / "target"
        seed_entry = self._site(seed) / "_daecore_entry.py"
        target_entry = self._site(target) / "_daecore_entry.py"
        protocol = update._expected_launcher_protocol()
        seed_entry.write_text(f"LAUNCHER_PROTOCOL_VERSION = {protocol}\n", encoding="utf-8")
        target_entry.write_text(f"LAUNCHER_PROTOCOL_VERSION = {protocol + 1}\n", encoding="utf-8")
        launcher = seed / "Scripts" / "daecore.exe"
        launcher.parent.mkdir()
        launcher.write_bytes(
            b"binary-prefix#!" + str(seed / "Scripts" / "python.exe").encode()
            + b"\nPK\x03\x04from _daecore_entry import main\n"
        )
        monkeypatch.setenv(update.SEED_ENV_VAR, str(seed))
        assert update.inspect_seed_launcher().current

        assert _refresh_stable_launcher(target) is None

        assert seed_entry.read_bytes() == target_entry.read_bytes()
        assert update.inspect_seed_launcher(expected_protocol=protocol + 1).current

    def test_inspection_uses_the_recorded_seed_not_ambient_path(
        self, tmp_path, monkeypatch,
    ):
        seed = tmp_path / "seed"
        seed_site = self._site(seed)
        (seed_site / "_daecore_entry.py").write_text(
            f"LAUNCHER_PROTOCOL_VERSION = {update._expected_launcher_protocol()}\n", encoding="utf-8",
        )
        launcher = seed / "Scripts" / "daecore.exe"
        launcher.parent.mkdir(parents=True, exist_ok=True)
        launcher.write_bytes(
            b"binary-prefix#!" + str(seed / "Scripts" / "python.exe").encode()
            + b"\nPK\x03\x04from _daecore_entry import main\n"
        )
        foreign = tmp_path / "foreign" / "daecore.exe"
        foreign.parent.mkdir()
        foreign.write_bytes(b"not the managed launcher")
        monkeypatch.setenv(update.SEED_ENV_VAR, str(seed))
        monkeypatch.setattr("shutil.which", lambda _name: str(foreign))

        status = update.inspect_seed_launcher()

        assert status.launcher_executable == launcher
        assert status.seed_venv == seed
        assert status.current is True

    def test_inspection_does_not_hide_a_missing_recorded_seed_launcher(
        self, tmp_path, monkeypatch,
    ):
        seed = tmp_path / "seed"
        monkeypatch.setenv(update.SEED_ENV_VAR, str(seed))
        monkeypatch.setattr("shutil.which", lambda _name: None)

        status = update.inspect_seed_launcher()

        assert status.launcher_executable == seed / "Scripts" / "daecore.exe"
        assert status.current is False
        assert "unreadable" in status.detail

    def test_first_managed_update_recognizes_its_own_pipx_seed(
        self, tmp_path, monkeypatch,
    ):
        seed = tmp_path / "seed"
        seed_site = self._site(seed)
        (seed_site / "_daecore_entry.py").write_text(
            f"LAUNCHER_PROTOCOL_VERSION = {update._expected_launcher_protocol()}\n", encoding="utf-8",
        )
        launcher = seed / "Scripts" / "daecore.exe"
        launcher.parent.mkdir(parents=True, exist_ok=True)
        launcher.write_bytes(
            b"binary-prefix#!" + str(seed / "Scripts" / "python.exe").encode()
            + b"\nPK\x03\x04from _daecore_entry import main\n"
        )
        (seed / "pipx_metadata.json").write_text(json.dumps({
            "main_package": {"apps": ["daecore.exe"]},
        }), encoding="utf-8")
        monkeypatch.delenv(update.SEED_ENV_VAR, raising=False)
        monkeypatch.setattr(sys, "executable", str(seed / "Scripts" / "python.exe"))
        monkeypatch.setattr("shutil.which", lambda _name: None)

        status = update.inspect_seed_launcher()

        assert status.launcher_executable == launcher
        assert status.seed_venv == seed
        assert status.current is True

    @pytest.mark.parametrize('line_ending', [b'\n', b'\r\n', b'\n\r\n'])
    def test_distlib_parser_ignores_shebang_bytes_inside_the_zip(self, tmp_path, line_ending):
        seed = tmp_path / "seed"
        seed_site = self._site(seed)
        (seed_site / "_daecore_entry.py").write_text(
            f"LAUNCHER_PROTOCOL_VERSION = {update._expected_launcher_protocol()}\n", encoding="utf-8",
        )
        launcher = tmp_path / "daecore.exe"
        launcher.write_bytes(
            b"binary-prefix#!" + str(seed / "Scripts" / "python.exe").encode()
            + line_ending + b"PK\x03\x04from _daecore_entry import main\n"
            + b"zip-metadata#!not-an-interpreter\n"
        )

        status = update.inspect_seed_launcher(launcher_executable=launcher)

        assert status.seed_venv == seed
        assert status.current is True

    def test_protocol_mismatch_does_not_claim_a_newer_seed_is_older(self, tmp_path):
        seed = tmp_path / "seed"
        seed_site = self._site(seed)
        (seed_site / "_daecore_entry.py").write_text(
            "LAUNCHER_PROTOCOL_VERSION = 3\n", encoding="utf-8",
        )
        launcher = tmp_path / "daecore.exe"
        launcher.write_bytes(
            b"binary-prefix#!" + str(seed / "Scripts" / "python.exe").encode()
            + b"\nPK\x03\x04from _daecore_entry import main\n"
        )

        status = update.inspect_seed_launcher(
            launcher_executable=launcher, expected_protocol=2,
        )

        assert status.current is False
        assert "does not match required 2" in status.detail
        assert "older" not in status.detail

    @pytest.mark.parametrize('separator', [b'', b'\nintervening-content\n'])
    def test_distlib_parser_requires_only_line_endings_before_the_zip(self, tmp_path, separator):
        launcher = tmp_path / 'daecore.exe'
        launcher.write_bytes(
            b'binary-prefix#!' + str(tmp_path / 'seed/Scripts/python.exe').encode()
            + separator + b'PK\x03\x04from _daecore_entry import main\n'
        )

        status = update.inspect_seed_launcher(launcher_executable=launcher)

        assert status.seed_venv is None
        assert not status.current


class UpdateNoticeTests:
    @pytest.mark.parametrize("action", ["refresh", "claim"])
    def test_notice_writes_exclude_other_writers_without_blocking_mcp(
        self, tmp_path, monkeypatch, action,
    ):
        path = tmp_path / "update-state.json"
        monkeypatch.setattr(update, "update_state_path", lambda: path)
        monkeypatch.setattr(update, "passive_update_checks_enabled", lambda: True)
        monkeypatch.setattr("daecore.paths.home", lambda: tmp_path)
        update.write_update_state(UpdateState(
            source_kind="published", installed_version="1.0.0",
            runtime_target=str(tmp_path / "runtime"), latest_version="1.1.0",
        ), path)
        write = update.write_update_state
        observed = []

        def guarded_write(*args, **kwargs):
            from daecore.daemon.filelock import lock_is_fresh

            assert lock_is_fresh(tmp_path / "update.lock")
            assert not update.update_in_progress()
            assert update.acquire_update_lock(tmp_path / "update.lock") is None
            observed.append(True)
            return write(*args, **kwargs)

        monkeypatch.setattr(update, "write_update_state", guarded_write)
        if action == "refresh":
            response = _pypi_response({"1.1.0": [{"yanked": False}]})
            assert update.refresh_release_notice(
                now=100.0, urlopen=lambda *_a, **_k: response,
            )
        else:
            assert update.claim_human_release_notice(now=100.0)
        assert observed == [True]

    def test_human_notice_is_claimed_at_most_daily(self, tmp_path, monkeypatch):
        path = tmp_path / "update-state.json"
        monkeypatch.setattr(update, "update_state_path", lambda: path)
        monkeypatch.setattr(update, "passive_update_checks_enabled", lambda: True)
        monkeypatch.setattr("daecore.paths.home", lambda: tmp_path)
        update.write_update_state(
            UpdateState(
                source_kind="published",
                installed_version="1.0.0",
                runtime_target=str(tmp_path / "runtime"),
                latest_version="1.1.0",
            ),
            path,
        )

        first = update.claim_human_release_notice(now=100.0)
        second = update.claim_human_release_notice(now=101.0)
        next_day = update.claim_human_release_notice(
            now=100.0 + DEFAULT_POLL_INTERVAL_SEC + 1,
        )

        assert first is not None and "1.1.0" in first
        assert second is None
        assert next_day is not None

    def test_async_refresh_returns_before_probe_finishes(self, monkeypatch):
        started = threading.Event()
        release = threading.Event()
        monkeypatch.setattr(update, "passive_update_checks_enabled", lambda: True)

        def slow_refresh():
            started.set()
            assert release.wait(timeout=5)

        monkeypatch.setattr(update, "refresh_release_notice", slow_refresh)

        thread = update.start_release_notice_refresh()

        assert thread is not None
        assert started.wait(timeout=2)
        assert thread.is_alive()
        release.set()
        thread.join(timeout=2)
        assert not thread.is_alive()


class UpdateLockTests:
    def test_second_handle_contends_and_release_allows_reacquire(self, tmp_path):
        path = tmp_path / "update.lock"
        first = update.acquire_update_lock(path)
        assert first is not None
        try:
            assert update.acquire_update_lock(path) is None
        finally:
            first.release()

        second = update.acquire_update_lock(path)
        assert second is not None
        second.release()

    def test_live_lock_state_is_reported_without_mtime_heuristics(self, tmp_path, monkeypatch):
        monkeypatch.setattr("daecore.paths.home", lambda: tmp_path)
        lock = update.acquire_update_lock(tmp_path / "update.lock")
        assert lock is not None
        try:
            os.utime(lock.path, (1, 1))
            assert update.update_in_progress() is True
        finally:
            lock.release()
        assert update.update_in_progress() is False




class RemoveRuntimeTreeTests:
    """The remover leaves nothing behind that a later install could trip over."""

    def test_read_only_entries_are_removed(self, tmp_path):
        import stat

        root = tmp_path / 'daecore-0.2.0+srcabc.cuda'
        (root / 'Lib').mkdir(parents=True)
        locked = root / 'Lib' / 'locked.pyc'
        locked.write_text('x', encoding='utf-8')
        locked.chmod(stat.S_IREAD)

        assert remove_runtime_tree(root) is True
        assert not root.exists()

    @pytest.mark.skipif(os.name != 'nt', reason='classic Windows path limit')
    def test_paths_past_the_windows_limit_are_removed(self, tmp_path):
        # pip creates such files through the extended-length prefix and then
        # fails; a plain rmtree cannot see them, and the residue kept the next
        # update from reusing the directory name.
        root = tmp_path / 'daecore-0.2.0+srcabc.cuda'
        deep = root / ('a' * 120) / ('b' * 120)
        os.makedirs('\\\\?\\' + os.path.abspath(str(deep)), exist_ok=True)
        with open('\\\\?\\' + os.path.abspath(str(deep / 'f.py')), 'w', encoding='utf-8') as h:
            h.write('x')
        assert len(str(deep / 'f.py')) > 260

        assert remove_runtime_tree(root) is True
        assert not root.exists()

    def test_missing_directory_counts_as_removed(self, tmp_path):
        assert remove_runtime_tree(tmp_path / 'absent') is True


class InstallPrimitiveTests:
    """The install primitive stages a candidate; it never moves the pointer.

    Activation -- the journaled pointer/record swap and its `update.installed`
    event -- belongs to `daecore.daemon.activation`, so every case here also
    pins that `current` is exactly where it was before the call.
    """

    @staticmethod
    def _make_complete_runtime(target_dir):
        """Populate `target_dir` so `_runtime_is_complete` sees a finished
        runtime: a daecore console script + a python interpreter."""
        import sys as _sys
        sub = 'Scripts' if _sys.platform == 'win32' else 'bin'
        suffix = '.exe' if _sys.platform == 'win32' else ''
        scripts = target_dir / sub
        scripts.mkdir(parents=True, exist_ok=True)
        (scripts / f'daecore{suffix}').write_text('', encoding='utf-8')
        (scripts / f'python{suffix}').write_text('', encoding='utf-8')

    def test_side_by_side_install_does_not_touch_running_venv(self, tmp_path):
        runtime_root = tmp_path / 'runtime'
        running = runtime_root / 'daecore-0.1.0'
        running.mkdir(parents=True)
        sentinel = running / 'sentinel.txt'
        sentinel.write_text('do-not-touch', encoding='utf-8')
        (runtime_root / 'current').write_text(str(running), encoding='utf-8')

        def fake_create(target):
            target.mkdir(parents=True, exist_ok=True)
            (target / 'pyvenv.cfg').write_text('fake', encoding='utf-8')

        def fake_pip(v, t):
            (v / 'installed.txt').write_text(t, encoding='utf-8')

        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=runtime_root,
            create_venv=fake_create, pip_install=fake_pip,
        )
        assert outcome.status == 'staged'
        assert outcome.reused_existing is False
        assert outcome.target_dir == runtime_root / 'daecore-0.2.0'
        assert sentinel.read_text(encoding='utf-8') == 'do-not-touch'
        assert (runtime_root / 'daecore-0.2.0' / 'installed.txt').read_text(encoding='utf-8') == '0.2.0'
        assert (runtime_root / 'current').read_text(encoding='utf-8') == str(running)

    def test_install_failed_leaves_no_halfbuilt_dir(self, tmp_path):
        runtime_root = tmp_path / 'runtime'

        def create(target):
            target.mkdir(parents=True, exist_ok=True)
            (target / 'pyvenv.cfg').write_text('fake', encoding='utf-8')

        def boom(v, t):
            raise RuntimeError('pip install failed mid-stream')

        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=runtime_root,
            create_venv=create, pip_install=boom,
        )
        assert outcome.status == 'error'
        assert 'pip install failed' in outcome.detail
        assert outcome.target_dir is None
        assert not (runtime_root / 'daecore-0.2.0').exists()
        assert not (runtime_root / 'current').exists()

    def test_failed_validation_discards_a_fresh_candidate(self, tmp_path):
        """A fully installed but unloadable runtime is not eligible to stage.
        Fresh invalid candidates are removed so a later update cannot reuse
        one based only on console-script presence.
        """
        runtime_root = tmp_path / 'runtime'
        old = runtime_root / 'daecore-0.1.0'
        old.mkdir(parents=True)
        (runtime_root / 'current').write_text(str(old), encoding='utf-8')

        def create(target):
            target.mkdir(parents=True, exist_ok=True)

        outcome = install_side_by_side(
            target_version='0.2.0',
            runtime_root=runtime_root,
            create_venv=create,
            pip_install=lambda _venv, _version: None,
            validate=lambda _venv: (_ for _ in ()).throw(
                RuntimeError('daecore.server import failed'),
            ),
        )

        assert outcome.status == 'error'
        assert 'candidate validation failed' in outcome.detail
        assert 'daecore.server import failed' in outcome.detail
        assert outcome.target_dir is None, 'a discarded fresh candidate has no staged dir'
        assert not (runtime_root / 'daecore-0.2.0').exists()
        assert (runtime_root / 'current').read_text(encoding='utf-8') == str(old)

    def test_existing_candidate_is_revalidated_before_reuse(
        self, tmp_path, monkeypatch,
    ):
        """A complete-looking directory may still have broken dependencies.
        Reuse must apply the same readiness gate as a fresh build -- and,
        unlike a fresh build, must leave the existing dir on disk.
        """
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        runtime_root = tmp_path / 'runtime'
        old = runtime_root / 'daecore-0.1.0'
        target = runtime_root / 'daecore-0.2.0'
        old.mkdir(parents=True)
        self._make_complete_runtime(target)
        (runtime_root / 'current').write_text(str(old), encoding='utf-8')

        outcome = install_side_by_side(
            target_version='0.2.0',
            runtime_root=runtime_root,
            validate=lambda _venv: (_ for _ in ()).throw(
                RuntimeError('dependency check failed'),
            ),
        )

        assert outcome.status == 'error'
        assert 'dependency check failed' in outcome.detail
        assert outcome.target_dir == target
        assert target.exists(), 'a reusable rollback candidate is not disposable'
        assert (runtime_root / 'current').read_text(encoding='utf-8') == str(old)

    def test_existing_complete_dir_already_current_is_noop(self, tmp_path, monkeypatch):
        """A complete runtime dir that `current` already points at is a true
        no-op -- no rebuild, and nothing left to stage."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        runtime_root = tmp_path / 'runtime'
        target = runtime_root / 'daecore-0.2.0'
        self._make_complete_runtime(target)
        (runtime_root / 'current').write_text(str(target), encoding='utf-8')
        create_called = []
        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=runtime_root,
            create_venv=lambda p: create_called.append(True),
            pip_install=lambda v, t: None,
        )
        assert outcome.status == 'noop'
        assert outcome.reused_existing is False
        assert create_called == []
        assert (runtime_root / 'current').read_text(encoding='utf-8') == str(target)

    def test_existing_complete_dir_not_current_is_staged_for_reuse(
        self, tmp_path, monkeypatch,
    ):
        """A complete runtime dir that `current` does NOT point at is REUSED:
        the build is not rebuilt and not discarded, it is staged so activation
        can adopt it. This is the update->rollback->re-update path, which must
        be neither a bare no-op nor a wasted rebuild."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        runtime_root = tmp_path / 'runtime'
        target = runtime_root / 'daecore-0.2.0'
        self._make_complete_runtime(target)
        # `current` points at a DIFFERENT runtime (the rolled-back one).
        rolled_back = runtime_root / 'daecore-0.1.0'
        (runtime_root / 'current').write_text(str(rolled_back), encoding='utf-8')
        create_called = []
        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=runtime_root,
            create_venv=lambda p: create_called.append(True),
            pip_install=lambda v, t: None,
        )
        assert outcome.status == 'staged'
        assert outcome.reused_existing is True
        assert outcome.target_dir == target
        assert create_called == []          # reused, not rebuilt
        # Staging alone never promotes the reused build.
        assert (runtime_root / 'current').read_text(encoding='utf-8') == str(rolled_back)

    def test_existing_incomplete_dir_is_rebuilt(self, tmp_path, monkeypatch):
        """A dir that exists but is INCOMPLETE (venv skeleton, no daecore
        console script) is removed and rebuilt rather than reused -- staging a
        half-built runtime would hand activation a broken CLI."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        runtime_root = tmp_path / 'runtime'
        target = runtime_root / 'daecore-0.2.0'
        target.mkdir(parents=True)
        (target / 'pyvenv.cfg').write_text('skeleton', encoding='utf-8')  # exists but incomplete
        create_called = []

        def _create(p):
            create_called.append(True)
            self._make_complete_runtime(p)  # a real create would finish the venv

        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=runtime_root,
            create_venv=_create,
            pip_install=lambda v, t: None,
        )
        assert outcome.status == 'staged'
        assert outcome.reused_existing is False
        assert outcome.target_dir == target
        assert create_called == [True]      # rebuilt
        assert not (runtime_root / 'current').exists()


class StableRelayRefreshTests:
    """Activation publishes the candidate relay before switching runtimes.

    The publication primitive is called directly: staging does not publish,
    and the activation owner invokes `refresh_stable_relay` itself.
    """

    @staticmethod
    def _build_runtime_with_relay(target_dir, relay_body: bytes) -> None:
        """Populate `target_dir` with a complete runtime (daecore console
        script + python interpreter) PLUS a `daecore/relay.py`
        under its site-packages."""
        import sys as _sys
        sub = 'Scripts' if _sys.platform == 'win32' else 'bin'
        suffix = '.exe' if _sys.platform == 'win32' else ''
        scripts = target_dir / sub
        scripts.mkdir(parents=True, exist_ok=True)
        (scripts / f'daecore{suffix}').write_text('', encoding='utf-8')
        (scripts / f'python{suffix}').write_text('', encoding='utf-8')
        site = (
            target_dir / 'Lib' / 'site-packages' if _sys.platform == 'win32'
            else target_dir / 'lib' / 'python3.12' / 'site-packages'
        )
        relay_dir = site / 'daecore'
        relay_dir.mkdir(parents=True, exist_ok=True)
        (relay_dir / 'relay.py').write_bytes(relay_body)

    def test_refresh_publishes_the_candidate_relay(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        candidate = tmp_path / 'runtime' / 'daecore-0.2.0'
        relay_body = b'# relay v2 -- stdlib-only\n'
        self._build_runtime_with_relay(candidate, relay_body)

        update.refresh_stable_relay(candidate)

        from daecore.paths import relay_script_path
        stable = relay_script_path()
        assert stable.is_file(), 'activation must refresh the stable relay copy'
        assert stable.read_bytes() == relay_body

    def test_refresh_overwrites_across_repeated_updates(self, monkeypatch, tmp_path):
        """A SECOND publication (a later `daecore update`) must overwrite the
        stable copy with the NEW runtime's relay body -- not silently keep the
        first one, which would ship stale relay code forever after the first
        update."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        runtime_root = tmp_path / 'runtime'

        for version, body in (('0.2.0', b'# relay v2\n'), ('0.3.0', b'# relay v3\n')):
            candidate = runtime_root / f'daecore-{version}'
            self._build_runtime_with_relay(candidate, body)
            update.refresh_stable_relay(candidate)

        from daecore.paths import relay_script_path
        assert relay_script_path().read_bytes() == b'# relay v3\n'

    def test_candidate_without_a_relay_is_refused(self, monkeypatch, tmp_path):
        """A candidate runtime missing the relay source cannot publish -- the
        failure is raised, not swallowed into a silently stale stable copy."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        candidate = tmp_path / 'runtime' / 'daecore-0.2.0'
        candidate.mkdir(parents=True)

        with pytest.raises(RuntimeError, match='does not contain daecore/relay.py'):
            update.refresh_stable_relay(candidate)

    def test_refresh_finds_a_posix_lib64_site_packages_layout(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        candidate = tmp_path / 'runtime' / 'daecore-0.2.0'
        relay = candidate / 'lib64/python3.12/site-packages/daecore/relay.py'
        relay.parent.mkdir(parents=True)
        relay.write_bytes(b'# lib64 relay\n')

        update.refresh_stable_relay(candidate)

        from daecore.paths import relay_script_path
        assert relay_script_path().read_bytes() == b'# lib64 relay\n'

    def test_refresh_uses_atomic_replace_no_partial_dest_on_failure(self, monkeypatch, tmp_path):
        """A failed relay copy preserves the previously published relay."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.paths import relay_script_path
        stable = relay_script_path()
        stable.parent.mkdir(parents=True, exist_ok=True)
        old_body = b'# old relay body -- must survive an interrupted refresh\n'
        stable.write_bytes(old_body)

        candidate = tmp_path / 'runtime' / 'daecore-0.2.0'
        new_body = b'# new relay body\n'
        self._build_runtime_with_relay(candidate, new_body)

        def _boom(*args, **kwargs):
            raise OSError('disk full before publication')

        with monkeypatch.context() as mp:
            mp.setattr(os, 'fsync', _boom)
            with pytest.raises(RuntimeError, match='could not atomically publish'):
                update.refresh_stable_relay(candidate)

        assert stable.read_bytes() == old_body
        leftovers = [p for p in stable.parent.iterdir() if p != stable]
        assert leftovers == [], f'interrupted refresh left temp file(s) behind: {leftovers}'

        # A subsequent, unpatched publication must still replace cleanly.
        update.refresh_stable_relay(candidate)
        assert stable.read_bytes() == new_body
        leftovers = [p for p in stable.parent.iterdir() if p != stable]
        assert leftovers == [], f'successful refresh left temp file(s) behind: {leftovers}'


class VersionParsingTests:
    def test_parse_strips_non_numeric(self):
        assert parse_version_tuple('0.1.0') == (0, 1, 0)
        assert parse_version_tuple('1.2.3a4') == (1, 2, 3)
        assert parse_version_tuple('10.0.0-rc1') == (10, 0, 0)
