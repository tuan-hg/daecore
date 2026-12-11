"""Explicit update primitives and passive release-notice coverage."""
from __future__ import annotations

import io
import json
import os
import subprocess
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.daemon import release_notices, runtime_install
from daecore.daemon.release_notices import (
    DEFAULT_POLL_INTERVAL_SEC,
    committed_revision,
    poll_pypi_latest,
)
from daecore.daemon.runtime_install import install_side_by_side, remove_runtime_tree
from daecore.daemon.update import ownership as update_ownership
from daecore.daemon.update import state as update_state
from daecore.daemon.update.state import UpdateState, UpdateStateError

pytestmark = pytest.mark.usefixtures("runtime_replacement_authority")


def test_default_runtime_venv_is_portable_and_carries_no_pip(tmp_path, monkeypatch):
    from daecore.package_install import runtime_executable
    from daecore.subprocesses import no_window_kwargs

    created = []
    run = subprocess.run
    monkeypatch.setenv('UV_OFFLINE', '1')

    def create(command, **kwargs):
        created.append((command, kwargs))
        return run(command, **kwargs)

    monkeypatch.setattr(subprocess, 'run', create)
    outcome = install_side_by_side(
        target_version='1.0', runtime_root=tmp_path / 'runtime',
        pip_install=lambda *_a: None, validate=lambda _p: None,
    )
    assert outcome.status == 'staged', outcome.detail
    command, options = created[0]
    assert command[1] == 'venv'
    assert '--relocatable' in command and '--no-python-downloads' in command
    assert len(created) == 2 and created[1][0][0] == str(runtime_executable(tmp_path / 'runtime/daecore-1.0', 'python')), \
        'after the environment, only the target interpreter runs, to say where its packages live'
    if os.name == 'nt':
        assert options['creationflags'] == subprocess.CREATE_NO_WINDOW
    root = tmp_path / 'runtime/daecore-1.0'
    assert 'relocatable = true' in (root / 'pyvenv.cfg').read_text()
    # Probe the real environment: uv owns package installation, with no pip
    # bootstrap or dependence on packages from the creating interpreter.
    pip = run([str(runtime_executable(root, 'python')), '-I', '-c',
               'import importlib.util; print(importlib.util.find_spec("pip"))'],
              capture_output=True, text=True, **no_window_kwargs())
    assert pip.returncode == 0, pip.stderr
    assert pip.stdout.strip() == 'None'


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

    monkeypatch.setattr(release_notices, "no_window_kwargs", lambda: {"creationflags": 77})
    monkeypatch.setattr(release_notices.subprocess, "run", fake_run)

    assert release_notices.committed_revision("C:/source") == "a" * 40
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
        assert release_notices.version_is_newer("1.2.0.post1", "1.2.0") is True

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

        update_state.write_update_state(state, path)

        assert update_state.read_update_state(path) == state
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

        assert update_state.same_update_provenance(state, refreshed)

    def test_legacy_or_partial_shapes_are_rejected(self, tmp_path):
        path = tmp_path / "update-state.json"
        path.write_text(
            json.dumps({"source_hash": "a" * 64, "version": "0.1.0"}),
            encoding="utf-8",
        )

        with pytest.raises(UpdateStateError, match="unsupported shape"):
            update_state.read_update_state(path)

    def test_local_state_requires_exact_source_provenance(self, tmp_path):
        with pytest.raises(UpdateStateError, match="requires source_path and source_hash"):
            update_state.write_update_state(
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

    def test_local_notice_requires_a_descendant_commit(self, tmp_path, monkeypatch):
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
        state_path = tmp_path / "update-state.json"
        monkeypatch.setattr(update_state, "update_state_path", lambda: state_path)
        monkeypatch.setattr("daecore.paths.home", lambda: tmp_path)
        original = UpdateState(
            source_kind="local", installed_version="1.0.0", runtime_target=str(tmp_path / "runtime"),
            source_path=str(source), source_revision=base, source_hash="f" * 64,
        )
        update_state.write_update_state(original)
        assert release_notices.refresh_release_notice(now=100.0)
        notice = update_state.read_update_state()
        assert (notice.latest_revision, notice.check_error) == (descendant, None)

        subprocess.run(["git", "-C", str(source), "checkout", "-q", "--detach", base], check=True)
        update_state.write_update_state(replace(original, source_revision=descendant))
        assert release_notices.refresh_release_notice(now=200.0)
        notice = update_state.read_update_state()
        assert (notice.latest_revision, notice.check_error) == (None, None)

    def test_passive_refresh_records_notice_and_never_installs(self, tmp_path, monkeypatch):
        path = tmp_path / "update-state.json"
        monkeypatch.setattr(update_state, "update_state_path", lambda: path)
        monkeypatch.setattr("daecore.paths.home", lambda: tmp_path)
        import daecore
        from daecore.daemon import runtime

        monkeypatch.setattr(daecore, "__version__", "1.0.0")
        monkeypatch.setattr(runtime, "current_target", lambda: tmp_path / "runtime")
        monkeypatch.setattr(
            runtime_install,
            "install_side_by_side",
            lambda **_kwargs: pytest.fail("passive refresh must not install"),
        )
        response = _pypi_response({"1.1.0": [{"yanked": False}]})

        assert release_notices.refresh_release_notice(
            now=100.0,
            urlopen=lambda *_a, **_k: response,
        ) is True

        state = update_state.read_update_state(path)
        assert state is not None
        assert state.latest_version == "1.1.0"
        assert state.checked_at == 100.0

    def test_disabled_notices_do_not_claim_cached_state(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        (tmp_path / 'daecore.toml').write_bytes(b'schema_version = 2\n[updates]\ncheck = false\n')
        monkeypatch.setenv('DAECORE_UPDATE_CHECK', '1')
        monkeypatch.setattr(update_state, 'read_update_state',
                            lambda: pytest.fail('disabled notices must not read or claim state'))
        assert release_notices.claim_human_release_notice() is None

    def test_in_flight_probe_cannot_overwrite_new_provenance(self, tmp_path, monkeypatch):
        path = tmp_path / "update-state.json"
        monkeypatch.setattr(update_state, "update_state_path", lambda: path)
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
        update_state.write_update_state(original, path)

        def poll_then_replace(*_args, **_kwargs):
            update_state.write_update_state(replacement, path)
            return _pypi_response({"2.0.0": [{"yanked": False}]})

        assert release_notices.refresh_release_notice(
            now=200.0,
            urlopen=poll_then_replace,
        ) is False
        assert update_state.read_update_state(path) == replacement

    def test_a_notice_shown_while_a_check_runs_is_not_shown_again(self, tmp_path, monkeypatch):
        path = tmp_path / "update-state.json"
        monkeypatch.setattr(update_state, "update_state_path", lambda: path)
        monkeypatch.setattr("daecore.paths.home", lambda: tmp_path)
        (tmp_path / 'daecore.toml').write_bytes(b'schema_version = 2\n[updates]\ncheck = true\n')
        update_state.write_update_state(UpdateState(
            source_kind="published", installed_version="1.0.0",
            runtime_target=str(tmp_path / "runtime"), latest_version="1.1.0",
        ), path)
        shown = []

        def poll_while_a_command_shows_the_notice(*_args, **_kwargs):
            shown.append(release_notices.claim_human_release_notice(now=150.0))
            return _pypi_response({"1.1.0": [{"yanked": False}]})

        assert release_notices.refresh_release_notice(
            now=200.0,
            urlopen=poll_while_a_command_shows_the_notice,
        ) is True
        assert shown[0] is not None and shown[0].newer == "1.1.0"
        assert release_notices.claim_human_release_notice(now=250.0) is None
        state = update_state.read_update_state(path)
        assert (state.checked_at, state.latest_version, state.human_notified_at) == (200.0, "1.1.0", 150.0)


class UpdateNoticeTests:
    @pytest.mark.parametrize("action", ["refresh", "claim"])
    def test_notice_writes_exclude_other_writers_without_blocking_mcp(
        self, tmp_path, monkeypatch, action,
    ):
        path = tmp_path / "update-state.json"
        monkeypatch.setattr(update_state, "update_state_path", lambda: path)
        monkeypatch.setattr("daecore.paths.home", lambda: tmp_path)
        update_state.write_update_state(UpdateState(
            source_kind="published", installed_version="1.0.0",
            runtime_target=str(tmp_path / "runtime"), latest_version="1.1.0",
        ), path)
        write = update_state.write_update_state
        observed = []

        def guarded_write(*args, **kwargs):
            assert not update_ownership.update_in_progress()
            assert update_ownership.acquire_update_lock(tmp_path / "update.lock") is None
            observed.append(True)
            return write(*args, **kwargs)

        monkeypatch.setattr(update_state, "write_update_state", guarded_write)
        if action == "refresh":
            response = _pypi_response({"1.1.0": [{"yanked": False}]})
            assert release_notices.refresh_release_notice(
                now=100.0, urlopen=lambda *_a, **_k: response,
            )
        else:
            assert release_notices.claim_human_release_notice(now=100.0)
        assert observed == [True]

    def test_human_notice_is_claimed_at_most_daily(self, tmp_path, monkeypatch):
        path = tmp_path / "update-state.json"
        monkeypatch.setattr(update_state, "update_state_path", lambda: path)
        monkeypatch.setattr("daecore.paths.home", lambda: tmp_path)
        update_state.write_update_state(
            UpdateState(
                source_kind="published",
                installed_version="1.0.0",
                runtime_target=str(tmp_path / "runtime"),
                latest_version="1.1.0",
            ),
            path,
        )

        monkeypatch.setenv('DAECORE_UPDATE_CHECK', '0')
        settings = tmp_path / 'daecore.toml'
        disabled = b'schema_version = 2\n[updates]\ncheck = false\n'
        settings.write_bytes(disabled)
        prior = path.read_bytes()
        assert release_notices.claim_human_release_notice(now=100.0) is None
        assert path.read_bytes() == prior
        settings.write_bytes(b'schema_version = 2\n[updates]\ncheck = true\n')

        first = release_notices.claim_human_release_notice(now=100.0)
        second = release_notices.claim_human_release_notice(now=101.0)
        next_day = release_notices.claim_human_release_notice(
            now=100.0 + DEFAULT_POLL_INTERVAL_SEC + 1,
        )

        assert first == release_notices.ReleaseNotice("1.1.0", False, "1.0.0", "daecore update")
        assert second is None
        assert next_day is not None
        (tmp_path / 'daecore.toml.last-valid').write_bytes(disabled)
        settings.write_bytes(b'schema_version = 2\n[updates]\ncheck = 0\n')
        assert release_notices.claim_human_release_notice(now=100.0 + 2 * DEFAULT_POLL_INTERVAL_SEC) is None

    def test_async_refresh_returns_before_probe_finishes(self, monkeypatch, tmp_path):
        started = threading.Event()
        release = threading.Event()
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setenv('DAECORE_UPDATE_CHECK', '0')
        # Once the daemon scheduled this work, a saved opt-out waits for restart.
        (tmp_path / 'daecore.toml').write_bytes(b'schema_version = 2\n[updates]\ncheck = false\n')

        def slow_refresh():
            started.set()
            assert release.wait(timeout=5)

        monkeypatch.setattr(release_notices, "refresh_release_notice", slow_refresh)

        thread = release_notices.start_release_notice_refresh()

        assert thread is not None
        assert started.wait(timeout=2)
        assert thread.is_alive()
        release.set()
        thread.join(timeout=2)
        assert not thread.is_alive()


class UpdateLockTests:
    def test_second_handle_contends_and_release_allows_reacquire(self, tmp_path):
        path = tmp_path / "update.lock"
        first = update_ownership.acquire_update_lock(path)
        assert first is not None
        try:
            assert update_ownership.acquire_update_lock(path) is None
        finally:
            first.release()

        second = update_ownership.acquire_update_lock(path)
        assert second is not None
        second.release()

    def test_live_lock_state_is_reported_without_mtime_heuristics(self, tmp_path, monkeypatch):
        monkeypatch.setattr("daecore.paths.home", lambda: tmp_path)
        lock = update_ownership.acquire_update_lock(tmp_path / "update.lock")
        assert lock is not None
        try:
            os.utime(lock.path, (1, 1))
            assert update_ownership.update_in_progress() is True
        finally:
            lock.release()
        assert update_ownership.update_in_progress() is False




class RemoveRuntimeTreeTests:
    """The remover leaves nothing behind that a later install could trip over."""

    def test_read_only_entries_are_removed(self, tmp_path):
        import stat

        root = tmp_path / 'runtime' / 'daecore-0.2.0+srcabc.cuda'
        (root / 'Lib').mkdir(parents=True)
        from daecore.daemon.runtime import enroll_runtime

        enroll_runtime(root)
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
        root = tmp_path / 'runtime' / 'daecore-0.2.0+srcabc.cuda'
        root.mkdir(parents=True)
        from daecore.daemon.runtime import enroll_runtime

        enroll_runtime(root)
        deep = root / ('a' * 120) / ('b' * 120)
        os.makedirs('\\\\?\\' + os.path.abspath(str(deep)), exist_ok=True)
        with open('\\\\?\\' + os.path.abspath(str(deep / 'f.py')), 'w', encoding='utf-8') as h:
            h.write('x')
        assert len(str(deep / 'f.py')) > 260

        assert remove_runtime_tree(root) is True
        assert not root.exists()

    def test_missing_directory_counts_as_removed(self, tmp_path):
        assert remove_runtime_tree(tmp_path / 'absent') is True

    @pytest.mark.parametrize('present', [False, True])
    def test_removing_a_link_never_removes_its_target(self, tmp_path, present):
        target = tmp_path / 'target'
        if present:
            target.mkdir()
            (target / 'keep').write_bytes(b'owned elsewhere')
        link = tmp_path / 'candidate'
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f'directory symlinks unavailable: {exc}')

        assert remove_runtime_tree(link) is False
        assert link.is_symlink(), 'unknown aliases do not establish runtime retirement ownership'
        assert target.exists() is present
        if present:
            assert (target / 'keep').read_bytes() == b'owned elsewhere'

    def test_unreadable_path_does_not_count_as_removed(self, tmp_path, monkeypatch):
        target = tmp_path / 'candidate'
        target.mkdir()
        path_type = type(target)
        stat_path = path_type.stat

        def unreadable(path, *args, **kwargs):
            if path == target:
                raise PermissionError('path unreadable')
            return stat_path(path, *args, **kwargs)

        monkeypatch.setattr(path_type, 'stat', unreadable)
        assert remove_runtime_tree(target) is False


class InstallPrimitiveTests:
    """The install primitive stages a candidate; it never moves the pointer.

    The pointer flip and its `update.installed` event belong to the
    candidate's update transaction, so every case here also pins that
    `current` is exactly where it was before the call.
    """

    @staticmethod
    def _make_complete_runtime(target_dir, *, tracked=False):
        """Populate `target_dir` so `_runtime_is_complete` sees a finished
        runtime: a daecore console script + a python interpreter."""
        import sys as _sys
        sub = 'Scripts' if _sys.platform == 'win32' else 'bin'
        suffix = '.exe' if _sys.platform == 'win32' else ''
        scripts = target_dir / sub
        scripts.mkdir(parents=True, exist_ok=True)
        (scripts / f'daecore{suffix}').write_text('', encoding='utf-8')
        (scripts / f'python{suffix}').write_text('', encoding='utf-8')
        if tracked:
            from daecore.daemon.runtime import enroll_runtime, record_runtime_outcome

            enroll_runtime(target_dir)
            record_runtime_outcome(target_dir, verified=True)

    @pytest.mark.parametrize('present', [False, True])
    def test_incomplete_active_target_is_never_rebuilt(self, tmp_path, present):
        root = tmp_path / 'runtime'
        root.mkdir()
        target = root / 'daecore-0.2.0'
        if present:
            target.mkdir()
            (target / 'sentinel').write_bytes(b'active')
        pointer = root / 'current'
        pointer.write_text(str(target), encoding='utf-8')
        created = []
        installed = []

        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=root,
            create_venv=created.append, pip_install=lambda *args: installed.append(args),
        )

        assert outcome.status == 'error'
        assert 'active runtime' in outcome.detail
        assert created == installed == []
        assert pointer.read_text(encoding='utf-8') == str(target)
        assert target.exists() is present
        if present:
            assert (target / 'sentinel').read_bytes() == b'active'

    def test_incomplete_target_cleanup_failure_stops_before_build(self, tmp_path, monkeypatch):
        target = tmp_path / 'daecore-0.2.0'
        target.mkdir()
        sentinel = target / 'leftover'
        sentinel.write_bytes(b'keep')
        monkeypatch.setattr(runtime_install, 'remove_runtime_tree', lambda path: False)
        created = []
        installed = []

        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=tmp_path,
            create_venv=created.append, pip_install=lambda *args: installed.append(args),
        )

        assert outcome.status == 'error'
        assert 'could not be removed' in outcome.detail
        assert created == installed == []
        assert sentinel.read_bytes() == b'keep'

    def test_unresolved_active_identity_stops_before_cleanup(self, tmp_path, monkeypatch):
        target = tmp_path / 'daecore-0.2.0'
        target.mkdir()
        sentinel = target / 'leftover'
        sentinel.write_bytes(b'keep')
        active = tmp_path / 'active-alias'
        active.mkdir()
        (tmp_path / 'current').write_text(str(active), encoding='utf-8')
        path_type = type(active)
        resolve = path_type.resolve

        def unreadable(path, *args, **kwargs):
            if path == active:
                raise OSError('identity unavailable')
            return resolve(path, *args, **kwargs)

        monkeypatch.setattr(path_type, 'resolve', unreadable)
        created = []
        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=tmp_path,
            create_venv=created.append, pip_install=lambda *_: None,
        )

        assert outcome.status == 'error'
        assert 'identity unavailable' in outcome.detail
        assert created == []
        assert sentinel.read_bytes() == b'keep'

    @pytest.mark.skipif(os.name != 'nt', reason='Windows native path-resolution error handling')
    @pytest.mark.parametrize('seam', ['candidate-current', 'candidate-pending', 'install'])
    def test_native_access_denial_never_authorizes_candidate_deletion(self, tmp_path, monkeypatch, seam):
        import ntpath

        target = tmp_path / 'daecore-0.2.0'
        target.mkdir()
        sentinel = target / 'leftover'
        sentinel.write_bytes(b'keep')
        active = tmp_path / 'active-alias'
        active.mkdir()
        if seam != 'candidate-pending':
            (tmp_path / 'current').write_text(str(active), encoding='utf-8')
        native_resolve = ntpath._getfinalpathname
        readlink = ntpath._readlink_deep

        def denied(path):
            if ntpath.normcase(path) == ntpath.normcase(str(active)):
                failure = PermissionError('native identity access denied')
                failure.winerror = 5
                raise failure
            return native_resolve(path)

        def denied_link(path):
            if ntpath.normcase(path) == ntpath.normcase(str(active)):
                return denied(path)
            return readlink(path)

        monkeypatch.setattr(ntpath, '_getfinalpathname', denied)
        monkeypatch.setattr(ntpath, '_readlink_deep', denied_link)
        created = []
        if seam == 'install':
            outcome = install_side_by_side(
                target_version='0.2.0', runtime_root=tmp_path,
                create_venv=created.append, pip_install=lambda *_: None,
            )
            assert outcome.status == 'error'
            assert 'native identity access denied' in outcome.detail
        else:
            with pytest.raises(PermissionError, match='native identity access denied'):
                runtime_install.resolve_candidate_target(
                    tmp_path, '0.2.0', current_runtime=None,
                    protected=[active] if seam == 'candidate-pending' else [],
                )
        assert created == []
        assert sentinel.read_bytes() == b'keep'

    @pytest.mark.parametrize('content', ['', 'relative-target', '\ufffd'])
    def test_unreadable_current_pointer_cannot_authorize_cleanup(self, tmp_path, content):
        target = tmp_path / 'daecore-0.2.0'
        target.mkdir()
        sentinel = target / 'leftover'
        sentinel.write_bytes(b'keep')
        pointer = tmp_path / 'current'
        pointer.write_text(content, encoding='utf-8')
        created = []

        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=tmp_path,
            create_venv=created.append, pip_install=lambda *_: None,
        )

        assert outcome.status == 'error'
        assert 'current pointer' in outcome.detail
        assert created == []
        assert sentinel.read_bytes() == b'keep'
        assert pointer.read_text(encoding='utf-8') == content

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

    @pytest.mark.parametrize('failure', ['install', 'validation'])
    def test_failed_candidate_reports_the_directory_when_cleanup_is_refused(self, tmp_path, monkeypatch, failure):
        from daecore.daemon import runtime_install

        def fail(*args):
            raise RuntimeError('injected failure')

        monkeypatch.setattr(runtime_install, 'remove_runtime_tree', lambda path: False)
        outcome = install_side_by_side(
            target_version='1.0', runtime_root=tmp_path / 'runtime', create_venv=lambda path: path.mkdir(),
            pip_install=fail if failure == 'install' else lambda *_: None,
            validate=fail if failure == 'validation' else None,
        )
        target = tmp_path / 'runtime' / 'daecore-1.0'
        assert target.is_dir() and outcome.status == 'error'
        assert outcome.target_dir == target
        assert 'injected failure' in outcome.detail and str(target) in outcome.detail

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
        self._make_complete_runtime(target, tracked=True)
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
        from daecore.runtime_use import runtime_fallback_problem

        assert runtime_fallback_problem(target), 'failed revalidation must revoke its previous fallback claim'
        assert (runtime_root / 'current').read_text(encoding='utf-8') == str(old)

    def test_existing_complete_dir_already_current_is_noop(self, tmp_path, monkeypatch):
        """A complete runtime dir that `current` already points at is a true
        no-op -- no rebuild, and nothing left to stage."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        runtime_root = tmp_path / 'runtime'
        target = runtime_root / 'daecore-0.2.0'
        self._make_complete_runtime(target, tracked=True)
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
        self._make_complete_runtime(target, tracked=True)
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
        from daecore.daemon.runtime import enroll_runtime

        enroll_runtime(target)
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


# Versions outside the stable grammar order by each part's leading number, part by part: a suffix ends a part's
# number, a part with no leading digit counts as 0 (so a fourth part orders after three, even `dev`), and a
# leading `v` is not stripped.
@pytest.mark.parametrize(('target', 'current', 'newer'), [
    ('1.2.3a4', '1.2.3', False),
    ('1.2.3rc1', '1.2.3', False),
    ('1.2.4rc1', '1.2.3', True),
    ('10.0.0-rc1', '9.9.9', True),
    ('1.2.3.post1', '1.2.3rc1', True),
    ('1.2.3.dev4', '1.2.3', True),
    ('1.3rc1', '1.2.9', True),
    ('3rc1', '2.9', True),
    ('v1.2.4', '1.2.3', False),
])
def test_versions_outside_the_stable_grammar_order_by_their_leading_numbers(target, current, newer):
    assert release_notices.version_is_newer(target, current) is newer


@pytest.mark.parametrize(('fields', 'command'), [
    ({'source_kind': 'local', 'source_path': 'C:/tree', 'source_hash': 'a' * 64}, 'daecore update --source C:/tree'),
    ({'source_kind': 'published'}, 'daecore update'),
])
def test_a_notice_names_the_command_that_reaches_its_target(fields, command):
    update_state.write_update_state(update_state.UpdateState(
        installed_version='1.0.0', runtime_target='C:/runtime', **fields,
    ))
    assert release_notices.notice_command() == command


def test_a_notice_with_no_record_names_plain_update():
    assert release_notices.notice_command() == 'daecore update'
