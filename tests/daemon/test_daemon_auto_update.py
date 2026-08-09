"""Auto-update poller and side-by-side install regression coverage.

Poller coverage:
  - newer version detected
  - opt-out via env
  - opt-out via config
  - PyPI-unreachable -> log + skip (degrades silently)

Install primitive coverage includes the gate and behavior cases for safe
side-by-side runtime replacement.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.usefixtures('auto_update_authority')

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.daemon import auto_update as auto_update_mod  # noqa: E402
from daecore.daemon.auto_update import (  # noqa: E402
    auto_update_enabled,
    evaluate_install_policy,
    install_side_by_side,
    is_same_major,
    parse_version_tuple,
    poll_pypi_latest,
    run_auto_update_check,
)


def _fake_pypi_response(version, upload_iso='2026-05-01T00:00:00.000000Z'):
    files = []
    if upload_iso is not None:
        files.append({'upload_time_iso_8601': upload_iso})
    body = {'info': {'version': version}, 'releases': {version: files}}
    return json.dumps(body).encode('utf-8')


class _FakeResp(io.BytesIO):
    def __enter__(self):
        return self
    def __exit__(self, *args):
        self.close()
        return False


class PyPIPollerTests:
    def test_newer_version_detected(self):
        body = _fake_pypi_response('0.2.0', '2026-05-01T00:00:00.000000Z')
        def fake_urlopen(req, timeout=None):
            return _FakeResp(body)
        # now = 2027-01-15 ish — well past the 2026-05-01 upload so age > 0.
        result = poll_pypi_latest(urlopen=fake_urlopen, now=1800000000.0)
        assert result.latest_version == '0.2.0'
        assert result.error is None
        assert result.release_age_sec is not None and result.release_age_sec > 0

    def test_opt_out_via_env(self, monkeypatch):
        for token in ('0', 'false', 'no', 'off', 'FALSE'):
            monkeypatch.setenv('DAECORE_AUTO_UPDATE', token)
            assert auto_update_enabled() is False
        monkeypatch.setenv('DAECORE_AUTO_UPDATE', '1')
        assert auto_update_enabled() is True
        monkeypatch.delenv('DAECORE_AUTO_UPDATE', raising=False)
        assert auto_update_enabled() is False

    def test_opt_out_via_config(self, monkeypatch):
        monkeypatch.delenv('DAECORE_AUTO_UPDATE', raising=False)
        cfg_off = SimpleNamespace(update=SimpleNamespace(auto=False))
        cfg_on = SimpleNamespace(update=SimpleNamespace(auto=True))
        cfg_missing = SimpleNamespace()
        assert auto_update_enabled(config=cfg_off) is False
        assert auto_update_enabled(config=cfg_on) is True
        assert auto_update_enabled(config=cfg_missing) is False

    def test_env_overrides_config(self, monkeypatch):
        cfg_on = SimpleNamespace(update=SimpleNamespace(auto=True))
        monkeypatch.setenv('DAECORE_AUTO_UPDATE', '0')
        assert auto_update_enabled(config=cfg_on) is False

    def test_pypi_unreachable_log_and_skip(self):
        def raising(req, timeout=None):
            import urllib.error
            raise urllib.error.URLError('network down')
        result = poll_pypi_latest(urlopen=raising)
        assert result.latest_version is None
        assert 'pypi-unreachable' in (result.error or '')

    def test_pypi_malformed_json_log_and_skip(self):
        def garbage(req, timeout=None):
            return _FakeResp(b'{not-json')
        result = poll_pypi_latest(urlopen=garbage)
        assert result.latest_version is None
        assert 'pypi-parse' in (result.error or '')

    def test_pypi_missing_version_field(self):
        body = json.dumps({'info': {}}).encode('utf-8')
        def fake(req, timeout=None):
            return _FakeResp(body)
        result = poll_pypi_latest(urlopen=fake)
        assert result.latest_version is None
        assert 'pypi-shape' in (result.error or '')

    def test_run_auto_update_check_disabled_does_not_poll(self, monkeypatch):
        monkeypatch.delenv('DAECORE_AUTO_UPDATE', raising=False)
        called = []

        def fake_urlopen(req, timeout=None):
            called.append(True)
            return _FakeResp(_fake_pypi_response('0.2.0'))

        result = run_auto_update_check(
            config=SimpleNamespace(update=SimpleNamespace(auto=False)),
            current_version='0.1.0',
            urlopen=fake_urlopen,
        )

        assert result.status == 'disabled'
        assert called == []

    def test_run_auto_update_check_installs_newer_allowed_release(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        cfg = SimpleNamespace(update=SimpleNamespace(auto=True))
        body = _fake_pypi_response('1.5.0', '2026-05-01T00:00:00.000000Z')

        def fake_urlopen(req, timeout=None):
            return _FakeResp(body)

        installs = []

        def fake_install(*, target_version):
            installs.append(target_version)
            return SimpleNamespace(
                status='installed',
                target_dir=tmp_path / 'runtime' / f'daecore-{target_version}',
                detail=f'installed {target_version}',
            )

        result = run_auto_update_check(
            config=cfg,
            current_version='1.0.0',
            urlopen=fake_urlopen,
            install=fake_install,
            now=1800000000.0,
        )

        assert result.status == 'installed'
        assert result.latest_version == '1.5.0'
        assert installs == ['1.5.0']

    def test_default_auto_update_applies_runtime_readiness_gate(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        captured = {}

        def fake_install(*, target_version, pre_activate):
            captured['version'] = target_version
            captured['pre_activate'] = pre_activate
            return SimpleNamespace(
                status='installed',
                target_dir=tmp_path / 'runtime' / f'daecore-{target_version}',
                detail='installed',
            )

        monkeypatch.setattr(auto_update_mod, 'install_side_by_side', fake_install)
        result = run_auto_update_check(
            config=SimpleNamespace(update=SimpleNamespace(auto=True)),
            current_version='1.0.0',
            urlopen=lambda *_args, **_kwargs: _FakeResp(
                _fake_pypi_response('1.5.0'),
            ),
            now=1800000000.0,
        )

        assert result.status == 'installed'
        assert captured == {
            'version': '1.5.0',
            'pre_activate': auto_update_mod._background_prepare_candidate,
        }

    def test_run_auto_update_check_poll_failure_logs_and_skips(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        cfg = SimpleNamespace(update=SimpleNamespace(auto=True))

        def raising(req, timeout=None):
            import urllib.error
            raise urllib.error.URLError('network down')

        result = run_auto_update_check(
            config=cfg,
            current_version='0.1.0',
            urlopen=raising,
        )

        assert result.status == 'poll_failed'
        events = (tmp_path / 'daemon_events.jsonl').read_text(encoding='utf-8')
        assert 'update.poll_failed' in events


class RaceGuardTests:
    """`run_auto_update_check` must defer to a manual `daecore update` that
    holds `update.lock`, so a scheduled poll never races the venv
    replacement a manual update is mid-flight on.

    Deferral is decided by the lock's JSON ``state``/``pid`` and the
    pid's liveness -- never by mtime. Each lock fixture below writes a
    realistic payload rather than the old bare ``'{}'`` placeholder, and
    uses this TEST PROCESS's own pid (``os.getpid()``) as the "live"
    holder -- guaranteed alive for the duration of the test, no mocking
    required for the positive case.
    """

    def test_deferred_when_lock_pid_is_alive_even_with_stale_mtime(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        lock = tmp_path / 'update.lock'
        lock.write_text(
            json.dumps({'pid': os.getpid(), 'state': 'active'}), encoding='utf-8',
        )
        stale = time.time() - 700  # would have failed the old 600s mtime window
        os.utime(lock, (stale, stale))
        cfg = SimpleNamespace(update=SimpleNamespace(auto=True))
        called = []

        def fake_urlopen(req, timeout=None):
            called.append(True)
            return _FakeResp(_fake_pypi_response('0.2.0'))

        result = run_auto_update_check(
            config=cfg, current_version='0.1.0', urlopen=fake_urlopen,
        )

        assert result.status == 'deferred'
        assert result.detail == 'a manual update holds update.lock'
        assert called == [], 'a live-pid lock must short-circuit before any PyPI poll'

    def test_deferred_takes_priority_over_disabled(self, monkeypatch, tmp_path):
        """The guard sits ahead of the enabled check, so a live-pid lock
        defers even when auto-update is independently disabled --
        'deferred' is never masked by 'disabled'."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        (tmp_path / 'update.lock').write_text(
            json.dumps({'pid': os.getpid(), 'state': 'active'}), encoding='utf-8',
        )
        cfg = SimpleNamespace(update=SimpleNamespace(auto=False))

        result = run_auto_update_check(config=cfg, current_version='0.1.0')

        assert result.status == 'deferred'

    def test_not_deferred_when_lock_pid_is_dead(self, monkeypatch, tmp_path):
        """A crashed manual update leaves `state: active` behind with a pid
        that no longer runs. That must read as NOT in progress regardless of
        mtime (no age check exists any more), and the lock file must be left
        untouched -- only `acquire_update_lock`/`UpdateLock` may mutate it."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        lock = tmp_path / 'update.lock'
        payload = {'pid': 999999, 'state': 'active'}
        lock.write_text(json.dumps(payload), encoding='utf-8')
        monkeypatch.setattr(auto_update_mod, '_update_lock_pid_is_alive', lambda pid: False)
        cfg = SimpleNamespace(update=SimpleNamespace(auto=True))

        def fake_urlopen(req, timeout=None):
            return _FakeResp(_fake_pypi_response('0.1.0'))  # same version -> 'current'

        result = run_auto_update_check(
            config=cfg, current_version='0.1.0', urlopen=fake_urlopen,
        )

        assert result.status == 'current'
        assert lock.exists(), 'a dead-pid lock must never be unlinked by this reader'
        assert json.loads(lock.read_text(encoding='utf-8')) == payload

    def test_not_deferred_when_lock_idle(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        (tmp_path / 'update.lock').write_text(
            json.dumps({'pid': None, 'state': 'idle'}), encoding='utf-8',
        )
        cfg = SimpleNamespace(update=SimpleNamespace(auto=True))

        def fake_urlopen(req, timeout=None):
            return _FakeResp(_fake_pypi_response('0.1.0'))

        result = run_auto_update_check(
            config=cfg, current_version='0.1.0', urlopen=fake_urlopen,
        )

        assert result.status == 'current'

    def test_not_deferred_when_no_update_lock(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        cfg = SimpleNamespace(update=SimpleNamespace(auto=True))

        def fake_urlopen(req, timeout=None):
            return _FakeResp(_fake_pypi_response('0.1.0'))

        result = run_auto_update_check(
            config=cfg, current_version='0.1.0', urlopen=fake_urlopen,
        )

        assert result.status == 'current'

    def test_held_os_lock_defers_install_even_when_pid_liveness_probe_misses_it(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)
        monkeypatch.setattr(auto_update_mod, '_manual_update_lock_is_fresh', lambda: False)
        handle = auto_update_mod.acquire_update_lock(tmp_path / 'update.lock')
        assert handle is not None
        installs = []

        try:
            result = run_auto_update_check(
                config=SimpleNamespace(update=SimpleNamespace(auto=True)),
                current_version='1.0.0',
                urlopen=lambda *_args, **_kwargs: _FakeResp(
                    _fake_pypi_response('1.5.0')
                ),
                install=lambda **kwargs: installs.append(kwargs),
                now=1800000000.0,
            )
        finally:
            handle.release()

        assert result.status == 'deferred'
        assert result.detail == 'update lock held'
        assert installs == []


class UpdateLockPidLivenessTests:
    """Direct coverage of the pid-liveness protocol that replaced the old
    mtime-abandonment window: `acquire_update_lock`'s state write,
    `_update_lock_pid_is_alive`'s cross-platform probe, and
    `_manual_update_lock_is_fresh`'s read contract."""

    def test_acquire_writes_active_state_with_own_pid(self, tmp_path):
        lock_path = tmp_path / 'update.lock'
        handle = auto_update_mod.acquire_update_lock(lock_path)
        assert handle is not None
        try:
            # Read back through the SAME handle the lock already holds: on
            # Windows, `msvcrt.locking` is mandatory, so a second, separate
            # `open()` (e.g. `lock_path.read_text()`) on the still-locked
            # region raises `PermissionError` even from this same process.
            handle._handle.seek(0)
            content = handle._handle.read()
            assert json.loads(content.decode('utf-8')) == {
                'pid': os.getpid(),
                'state': 'active',
            }
        finally:
            handle.release()

    def test_pid_is_alive_true_for_self(self):
        """Exercises the REAL platform branch (ctypes SYNCHRONIZE on
        Windows, os.kill(0) on POSIX) against this test process's own
        pid -- guaranteed alive, no mocking, deterministic."""
        assert auto_update_mod._update_lock_pid_is_alive(os.getpid()) is True

    def test_pid_is_alive_false_for_nonpositive_pid(self):
        assert auto_update_mod._update_lock_pid_is_alive(0) is False
        assert auto_update_mod._update_lock_pid_is_alive(-1) is False

    def test_pid_is_alive_posix_branch(self, monkeypatch):
        """Forces the POSIX branch's three exception paths via a mocked
        `os.kill` -- never the real syscall, so this is safe on any host
        (including this Windows dev machine, where a real `os.kill` with
        signal 0 can terminate the target rather than probe it)."""
        monkeypatch.setattr(auto_update_mod.os, 'name', 'posix')

        def _lookup_error(pid, sig):
            raise ProcessLookupError()
        monkeypatch.setattr(auto_update_mod.os, 'kill', _lookup_error)
        assert auto_update_mod._update_lock_pid_is_alive(4242) is False

        def _permission_error(pid, sig):
            raise PermissionError()
        monkeypatch.setattr(auto_update_mod.os, 'kill', _permission_error)
        assert auto_update_mod._update_lock_pid_is_alive(4242) is True

        monkeypatch.setattr(auto_update_mod.os, 'kill', lambda pid, sig: None)
        assert auto_update_mod._update_lock_pid_is_alive(4242) is True

    @pytest.mark.skipif(
        sys.platform == 'win32',
        reason='Windows keeps OpenProcess succeeding on a terminated pid while '
               'this process still holds a handle to it (via Popen); only real '
               'POSIX guarantees a spawn+wait pid is fully reaped and unusable.',
    )
    def test_pid_is_alive_false_for_really_dead_posix_pid(self):
        import subprocess
        proc = subprocess.Popen([sys.executable, '-c', 'pass'])
        proc.wait()
        assert auto_update_mod._update_lock_pid_is_alive(proc.pid) is False

    def test_read_update_lock_state_absent_returns_none(self, tmp_path):
        assert auto_update_mod._read_update_lock_state(tmp_path / 'update.lock') is None

    def test_read_update_lock_state_corrupt_returns_none(self, tmp_path):
        lock = tmp_path / 'update.lock'
        lock.write_text('{not-json', encoding='utf-8')
        assert auto_update_mod._read_update_lock_state(lock) is None

    def test_manual_lock_is_fresh_false_when_dead_pid_and_not_unlinked(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)
        lock = tmp_path / 'update.lock'
        payload = {'pid': 999999, 'state': 'active'}
        lock.write_text(json.dumps(payload), encoding='utf-8')
        monkeypatch.setattr(auto_update_mod, '_update_lock_pid_is_alive', lambda pid: False)

        assert auto_update_mod._manual_update_lock_is_fresh() is False
        assert lock.exists()
        assert json.loads(lock.read_text(encoding='utf-8')) == payload

    def test_crashed_updater_lock_is_reacquired_and_reads_as_not_in_progress(
        self, monkeypatch, tmp_path,
    ):
        """Simulates a crashed updater: the file carries a leftover
        `state: active` + dead pid, but nothing in THIS test ever took the
        OS-level lock on it (mirroring how a crashed process's OS lock is
        released by the OS itself). A fresh `acquire_update_lock` must
        succeed immediately, and the reader must report not-in-progress --
        neither waits out any age window."""
        monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)
        lock_path = tmp_path / 'update.lock'
        payload = {'pid': 999999, 'state': 'active'}
        lock_path.write_text(json.dumps(payload), encoding='utf-8')
        monkeypatch.setattr(auto_update_mod, '_update_lock_pid_is_alive', lambda pid: False)

        assert auto_update_mod._manual_update_lock_is_fresh() is False

        handle = auto_update_mod.acquire_update_lock(lock_path)
        assert handle is not None, 'a crashed holder must never block a fresh acquire'
        handle.release()


class UpdateLockTests:
    def test_second_handle_contends_on_same_lock_path(self, tmp_path):
        lock_path = tmp_path / 'nested' / 'update.lock'
        first = auto_update_mod.acquire_update_lock(lock_path)
        assert first is not None

        try:
            assert auto_update_mod.acquire_update_lock(lock_path) is None
        finally:
            first.release()

    def test_release_keeps_idle_stale_file_and_allows_reacquire(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)
        lock_path = tmp_path / 'update.lock'
        first = auto_update_mod.acquire_update_lock(lock_path)
        assert first is not None
        first.release()

        assert lock_path.exists()
        assert json.loads(lock_path.read_text(encoding='utf-8')) == {
            'pid': None,
            'state': 'idle',
        }
        assert not auto_update_mod._manual_update_lock_is_fresh()

        second = auto_update_mod.acquire_update_lock(lock_path)
        assert second is not None
        second.release()


class PolicyGateTests:
    def test_major_version_pin_blocks_cross_major(self):
        r = evaluate_install_policy(current_version='1.5.0', target_version='2.0.0', release_age_sec=72*3600)
        assert r.allowed is False
        assert 'compat-pin' in (r.reason or '')

    def test_zerox_minor_bump_blocked(self):
        # Under 0.x a minor bump is breaking, so the pin refuses it before any
        # downstream gate — same treatment as a cross-major jump.
        r = evaluate_install_policy(current_version='0.1.0', target_version='0.2.0', release_age_sec=72*3600)
        assert r.allowed is False
        assert 'compat-pin' in (r.reason or '')

    def test_zerox_patch_allowed(self):
        r = evaluate_install_policy(current_version='0.2.0', target_version='0.2.5', release_age_sec=72*3600)
        assert r.allowed is True

    def test_same_major_allowed(self):
        r = evaluate_install_policy(current_version='1.0.0', target_version='1.5.0', release_age_sec=72*3600)
        assert r.allowed is True

    def test_release_age_blocks_too_young(self):
        r = evaluate_install_policy(current_version='1.0.0', target_version='1.5.0', release_age_sec=3600.0)
        assert r.allowed is False
        assert 'release-age' in (r.reason or '')

    def test_release_age_unknown_blocks(self):
        r = evaluate_install_policy(current_version='1.0.0', target_version='1.5.0', release_age_sec=None)
        assert r.allowed is False
        assert 'release-age-unknown' in (r.reason or '')

    def test_schema_incompat_aborts(self):
        r = evaluate_install_policy(
            current_version='1.0.0', target_version='1.5.0', release_age_sec=72*3600,
            current_schema_version=1, target_schema_version=2,
        )
        assert r.allowed is False
        assert 'schema-incompat' in (r.reason or '')


class InstallPrimitiveTests:
    def test_side_by_side_install_does_not_touch_running_venv(self, tmp_path):
        runtime_root = tmp_path / 'runtime'
        running = runtime_root / 'daecore-0.1.0'
        running.mkdir(parents=True)
        sentinel = running / 'sentinel.txt'
        sentinel.write_text('do-not-touch', encoding='utf-8')
        def fake_create(target):
            target.mkdir(parents=True, exist_ok=True)
            (target / 'pyvenv.cfg').write_text('fake', encoding='utf-8')
        def fake_pip(v, t):
            (v / 'installed.txt').write_text(t, encoding='utf-8')
        def fake_flip(link, target):
            link.write_text(str(target), encoding='utf-8')
        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=runtime_root,
            create_venv=fake_create, pip_install=fake_pip, flip_current_symlink=fake_flip,
        )
        assert outcome.status == 'installed'
        assert outcome.target_dir == runtime_root / 'daecore-0.2.0'
        assert sentinel.read_text(encoding='utf-8') == 'do-not-touch'
        assert (runtime_root / 'daecore-0.2.0' / 'installed.txt').read_text(encoding='utf-8') == '0.2.0'

    def test_symlink_flip_uses_atomic_rename(self, tmp_path):
        runtime_root = tmp_path / 'runtime'
        runtime_root.mkdir()
        calls = []
        def fake_flip(link, target):
            tmp = link.with_name(link.name + '.daecore-tmp')
            tmp.write_text(str(target), encoding='utf-8')
            os.replace(tmp, link)
            calls.append(('flip', target))
        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=runtime_root,
            create_venv=lambda p: p.mkdir(parents=True, exist_ok=True),
            pip_install=lambda v, t: None, flip_current_symlink=fake_flip,
        )
        assert outcome.status == 'installed'
        assert calls == [('flip', runtime_root / 'daecore-0.2.0')]
        assert (runtime_root / 'current').read_text(encoding='utf-8').endswith('daecore-0.2.0')

    def test_old_daemon_lazy_import_during_flip_succeeds(self, tmp_path):
        runtime_root = tmp_path / 'runtime'
        old = runtime_root / 'daecore-0.1.0'
        old.mkdir(parents=True)
        for name in ('site-packages.txt', 'pyvenv.cfg', 'pip.txt'):
            (old / name).write_text(f'sentinel-{name}', encoding='utf-8')
        install_side_by_side(
            target_version='0.2.0', runtime_root=runtime_root,
            create_venv=lambda p: p.mkdir(parents=True, exist_ok=True),
            pip_install=lambda v, t: None,
            flip_current_symlink=lambda link, tgt: link.write_text(str(tgt), encoding='utf-8'),
        )
        for name in ('site-packages.txt', 'pyvenv.cfg', 'pip.txt'):
            assert (old / name).read_text(encoding='utf-8') == f'sentinel-{name}'

    def test_install_failed_leaves_no_halfbuilt_dir(self, tmp_path):
        runtime_root = tmp_path / 'runtime'
        def create(target):
            target.mkdir(parents=True, exist_ok=True)
            (target / 'pyvenv.cfg').write_text('fake', encoding='utf-8')
        def boom(v, t):
            raise RuntimeError('pip install failed mid-stream')
        flip_called = []
        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=runtime_root,
            create_venv=create, pip_install=boom,
            flip_current_symlink=lambda link, tgt: flip_called.append(True),
        )
        assert outcome.status == 'error'
        assert 'pip install failed' in outcome.detail
        assert not (runtime_root / 'daecore-0.2.0').exists()
        assert flip_called == []

    def test_failed_pre_activation_check_never_flips_or_keeps_fresh_candidate(
        self, tmp_path,
    ):
        """A fully installed but unloadable runtime is not eligible to become
        ``current``. Fresh invalid candidates are removed so a later update
        cannot accidentally adopt one based only on console-script presence.
        """
        runtime_root = tmp_path / 'runtime'
        old = runtime_root / 'daecore-0.1.0'
        old.mkdir(parents=True)
        (runtime_root / 'current').write_text(str(old), encoding='utf-8')
        flips = []

        def create(target):
            target.mkdir(parents=True, exist_ok=True)

        outcome = install_side_by_side(
            target_version='0.2.0',
            runtime_root=runtime_root,
            create_venv=create,
            pip_install=lambda _venv, _version: None,
            pre_activate=lambda _venv: (_ for _ in ()).throw(
                RuntimeError('daecore.server import failed'),
            ),
            flip_current_symlink=lambda _link, target: flips.append(target),
        )

        assert outcome.status == 'error'
        assert 'pre-activation validation failed' in outcome.detail
        assert 'daecore.server import failed' in outcome.detail
        assert flips == []
        assert (runtime_root / 'current').read_text(encoding='utf-8') == str(old)
        assert not (runtime_root / 'daecore-0.2.0').exists()

    def test_existing_candidate_is_revalidated_before_adoption(
        self, tmp_path, monkeypatch,
    ):
        """A complete-looking directory may still have broken dependencies.
        Re-adoption must apply the same readiness gate as a fresh build.
        """
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        runtime_root = tmp_path / 'runtime'
        old = runtime_root / 'daecore-0.1.0'
        target = runtime_root / 'daecore-0.2.0'
        old.mkdir(parents=True)
        self._make_complete_runtime(target)
        (runtime_root / 'current').write_text(str(old), encoding='utf-8')
        flips = []

        outcome = install_side_by_side(
            target_version='0.2.0',
            runtime_root=runtime_root,
            pre_activate=lambda _venv: (_ for _ in ()).throw(
                RuntimeError('dependency check failed'),
            ),
            flip_current_symlink=lambda _link, candidate: flips.append(candidate),
        )

        assert outcome.status == 'error'
        assert 'dependency check failed' in outcome.detail
        assert flips == []
        assert target.exists(), 'an adopted rollback candidate is not disposable'
        assert (runtime_root / 'current').read_text(encoding='utf-8') == str(old)

    def test_runtime_candidate_probe_checks_server_then_dependencies(
        self, tmp_path, monkeypatch,
    ):
        calls = []

        def fake_run(command, **kwargs):
            calls.append((command, kwargs))
            return SimpleNamespace(returncode=0, stdout='', stderr='')

        monkeypatch.setattr('subprocess.run', fake_run)
        auto_update_mod.validate_runtime_candidate(tmp_path / 'candidate')

        assert len(calls) == 2
        assert calls[0][0][1] == '-c'
        assert 'mcp.server.mcpserver' in calls[0][0][2]
        assert calls[1][0][-3:] == ['-m', 'pip', 'check']

    def test_runtime_candidate_probe_reports_dependency_failure(
        self, tmp_path, monkeypatch,
    ):
        results = iter((
            SimpleNamespace(returncode=0, stdout='', stderr=''),
            SimpleNamespace(
                returncode=1,
                stdout='broken-package requires missing-dependency',
                stderr='',
            ),
        ))
        monkeypatch.setattr('subprocess.run', lambda *_args, **_kwargs: next(results))

        with pytest.raises(RuntimeError, match='broken-package requires'):
            auto_update_mod.validate_runtime_candidate(tmp_path / 'candidate')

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

    def test_existing_complete_dir_already_current_is_noop(self, tmp_path, monkeypatch):
        """A complete runtime dir that `current` already points at is a true
        no-op — no rebuild, no re-flip."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        runtime_root = tmp_path / 'runtime'
        target = runtime_root / 'daecore-0.2.0'
        self._make_complete_runtime(target)
        (runtime_root / 'current').write_text(str(target), encoding='utf-8')
        create_called, flip_called = [], []
        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=runtime_root,
            create_venv=lambda p: create_called.append(True),
            pip_install=lambda v, t: None,
            flip_current_symlink=lambda link, tgt: flip_called.append(True),
        )
        assert outcome.status == 'noop'
        assert create_called == []
        assert flip_called == []

    def test_existing_complete_dir_not_current_is_adopted_and_flipped(self, tmp_path, monkeypatch):
        """A complete runtime dir that `current` does NOT point at is re-adopted:
        the build is reused (no rebuild) and `current` is flipped onto it. This
        is the update->rollback->re-update path that must NOT be a bare no-op."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        runtime_root = tmp_path / 'runtime'
        target = runtime_root / 'daecore-0.2.0'
        self._make_complete_runtime(target)
        # `current` points at a DIFFERENT runtime (the rolled-back one).
        (runtime_root / 'current').write_text(
            str(runtime_root / 'daecore-0.1.0'), encoding='utf-8')
        create_called, flips = [], []
        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=runtime_root,
            create_venv=lambda p: create_called.append(True),
            pip_install=lambda v, t: None,
            flip_current_symlink=lambda link, tgt: flips.append(tgt),
        )
        assert outcome.status == 'installed'
        assert outcome.operation == 'adopted-existing'
        assert create_called == []          # adopted, not rebuilt
        assert flips == [target]            # current flipped onto the existing build

    def test_existing_incomplete_dir_is_rebuilt(self, tmp_path, monkeypatch):
        """A dir that exists but is INCOMPLETE (venv skeleton, no daecore
        console script) is removed and rebuilt rather than adopted — flipping
        `current` onto a half-built runtime would serve a broken CLI."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        runtime_root = tmp_path / 'runtime'
        target = runtime_root / 'daecore-0.2.0'
        target.mkdir(parents=True)
        (target / 'pyvenv.cfg').write_text('skeleton', encoding='utf-8')  # exists but incomplete
        create_called, flips = [], []

        def _create(p):
            create_called.append(True)
            self._make_complete_runtime(p)  # a real create would finish the venv

        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=runtime_root,
            create_venv=_create,
            pip_install=lambda v, t: None,
            flip_current_symlink=lambda link, tgt: flips.append(tgt),
        )
        assert outcome.status == 'installed'
        assert create_called == [True]      # rebuilt
        assert flips == [target]


class StableRelayRefreshTests:
    """A successful runtime flip (`daecore update`'s CLI path OR the
    scheduler-driven background auto-update -- both share `_flip_and_emit`)
    must refresh the stable relay copy (`daecore.paths.relay_script_path`)
    from the JUST-FLIPPED runtime's own `mcp_relay.py`, so a relay-code
    change ships and stays protocol-compatible with the swapped daemon even
    when no `daecore setup` subprocess runs afterward (the background
    auto-update path never runs one)."""

    @staticmethod
    def _build_runtime_with_relay(target_dir, relay_body: bytes) -> None:
        """Populate `target_dir` with a complete runtime (daecore console
        script + python interpreter, mirroring `_make_complete_runtime`)
        PLUS a `daecore/scripts/mcp_relay.py` under its site-packages."""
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
        relay_dir = site / 'daecore' / 'scripts'
        relay_dir.mkdir(parents=True, exist_ok=True)
        (relay_dir / 'mcp_relay.py').write_bytes(relay_body)

    def test_flip_refreshes_stable_relay_from_new_runtime(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        runtime_root = tmp_path / 'runtime'
        relay_body = b'# relay v2 -- stdlib-only\n'

        def fake_create(target):
            self._build_runtime_with_relay(target, relay_body)

        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=runtime_root,
            create_venv=fake_create,
            pip_install=lambda v, t: None,
            flip_current_symlink=lambda link, tgt: link.write_text(str(tgt), encoding='utf-8'),
        )
        assert outcome.status == 'installed'

        from daecore.paths import relay_script_path
        stable = relay_script_path()
        assert stable.is_file(), 'a runtime flip must refresh the stable relay copy'
        assert stable.read_bytes() == relay_body

    def test_flip_relay_refresh_overwrites_across_repeated_updates(self, monkeypatch, tmp_path):
        """A SECOND flip (a later `daecore update`) must overwrite the stable
        copy with the NEW runtime's relay body -- not silently keep the
        first one, which would ship stale relay code forever after the
        first update."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        runtime_root = tmp_path / 'runtime'

        def _install(version, body):
            def fake_create(target):
                self._build_runtime_with_relay(target, body)
            return install_side_by_side(
                target_version=version, runtime_root=runtime_root,
                create_venv=fake_create,
                pip_install=lambda v, t: None,
                flip_current_symlink=lambda link, tgt: link.write_text(str(tgt), encoding='utf-8'),
            )

        _install('0.2.0', b'# relay v2\n')
        outcome = _install('0.3.0', b'# relay v3\n')
        assert outcome.status == 'installed'

        from daecore.paths import relay_script_path
        assert relay_script_path().read_bytes() == b'# relay v3\n'

    def test_refresh_uses_atomic_replace_no_partial_dest_on_failure(self, monkeypatch, tmp_path):
        """A copy interrupted mid-write must never corrupt the stable relay --
        the prior file stays intact, no temp file is left behind, and a
        later successful refresh still replaces cleanly."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.paths import relay_script_path
        stable = relay_script_path()
        stable.parent.mkdir(parents=True, exist_ok=True)
        old_body = b'# old relay body -- must survive an interrupted refresh\n'
        stable.write_bytes(old_body)

        runtime_root = tmp_path / 'runtime'
        new_body = b'# new relay body\n'

        def fake_create(target):
            self._build_runtime_with_relay(target, new_body)

        def _boom(*args, **kwargs):
            raise OSError('disk full before publication')

        with monkeypatch.context() as mp:
            mp.setattr(os, 'fsync', _boom)
            outcome = install_side_by_side(
                target_version='0.2.0', runtime_root=runtime_root,
                create_venv=fake_create,
                pip_install=lambda v, t: None,
                flip_current_symlink=lambda link, tgt: link.write_text(str(tgt), encoding='utf-8'),
            )
        # The flip itself is independent of the relay refresh and must still succeed.
        assert outcome.status == 'installed'

        # The stable relay must be untouched -- old content, never truncated/partial.
        assert stable.read_bytes() == old_body
        leftovers = [p for p in stable.parent.iterdir() if p != stable]
        assert leftovers == [], f'interrupted refresh left temp file(s) behind: {leftovers}'

        # A subsequent, unpatched flip must still replace cleanly.
        outcome2 = install_side_by_side(
            target_version='0.3.0', runtime_root=runtime_root,
            create_venv=lambda target: self._build_runtime_with_relay(target, new_body),
            pip_install=lambda v, t: None,
            flip_current_symlink=lambda link, tgt: link.write_text(str(tgt), encoding='utf-8'),
        )
        assert outcome2.status == 'installed'
        assert stable.read_bytes() == new_body
        leftovers = [p for p in stable.parent.iterdir() if p != stable]
        assert leftovers == [], f'successful refresh left temp file(s) behind: {leftovers}'

    def test_gc_incomplete_dir_rebuild_also_refreshes_relay(self, monkeypatch, tmp_path):
        """The rebuild-on-incomplete-dir branch (a prior install left a venv
        skeleton) reaches the same `_flip_and_emit` tail, so it must refresh
        the stable relay copy too -- not just the fresh-build happy path."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        runtime_root = tmp_path / 'runtime'
        target = runtime_root / 'daecore-0.2.0'
        target.mkdir(parents=True)
        (target / 'pyvenv.cfg').write_text('skeleton', encoding='utf-8')  # incomplete
        relay_body = b'# rebuilt relay\n'

        def _create(p):
            self._build_runtime_with_relay(p, relay_body)

        outcome = install_side_by_side(
            target_version='0.2.0', runtime_root=runtime_root,
            create_venv=_create,
            pip_install=lambda v, t: None,
            flip_current_symlink=lambda link, tgt: link.write_text(str(tgt), encoding='utf-8'),
        )
        assert outcome.status == 'installed'

        from daecore.paths import relay_script_path
        assert relay_script_path().read_bytes() == relay_body


class VersionParsingTests:
    def test_parse_strips_non_numeric(self):
        assert parse_version_tuple('0.1.0') == (0, 1, 0)
        assert parse_version_tuple('1.2.3a4') == (1, 2, 3)
        assert parse_version_tuple('10.0.0-rc1') == (10, 0, 0)

    def test_is_same_major(self):
        # >=1.x pins the major only; 0.x pins major AND minor (a 0.x minor
        # bump is breaking under semver).
        assert is_same_major('1.0.0', '1.99.99') is True
        assert is_same_major('1.0.0', '2.0.0') is False
        assert is_same_major('0.1.0', '0.2.0') is False
        assert is_same_major('0.2.0', '0.2.5') is True
        assert is_same_major('0.9.0', '1.0.0') is False


class UpdateHistoryTests:
    """Update history reported by `daecore version`."""

    def test_install_emits_update_event(self, tmp_path, monkeypatch):
        """A successful install writes one update.installed event to the log."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        runtime_root = tmp_path / 'runtime'
        outcome = install_side_by_side(
            target_version='0.2.0',
            runtime_root=runtime_root,
            create_venv=lambda p: p.mkdir(parents=True, exist_ok=True),
            pip_install=lambda v, t: None,
            flip_current_symlink=lambda link, tgt: link.write_text(str(tgt), encoding='utf-8'),
        )
        assert outcome.status == 'installed'

        from daecore.daemon.auto_update import read_update_history
        history = read_update_history()
        assert len(history) == 1
        assert history[0]['target_version'] == '0.2.0'
        assert history[0]['kind'] == 'update.installed'

    def test_read_update_history_returns_newest_first(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        runtime_root = tmp_path / 'runtime'
        for v in ('0.2.0', '0.3.0', '0.4.0'):
            install_side_by_side(
                target_version=v,
                runtime_root=runtime_root,
                create_venv=lambda p: p.mkdir(parents=True, exist_ok=True),
                pip_install=lambda v_, t: None,
                flip_current_symlink=lambda link, tgt: None,
            )
        from daecore.daemon.auto_update import read_update_history
        history = read_update_history()
        versions = [r['target_version'] for r in history]
        assert versions == ['0.4.0', '0.3.0', '0.2.0']

    def test_read_update_history_limit_caps_result(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        runtime_root = tmp_path / 'runtime'
        for v in ('0.2.0', '0.3.0', '0.4.0', '0.5.0'):
            install_side_by_side(
                target_version=v,
                runtime_root=runtime_root,
                create_venv=lambda p: p.mkdir(parents=True, exist_ok=True),
                pip_install=lambda v_, t: None,
                flip_current_symlink=lambda link, tgt: None,
            )
        from daecore.daemon.auto_update import read_update_history
        history = read_update_history(limit=2)
        assert len(history) == 2
        assert [r['target_version'] for r in history] == ['0.5.0', '0.4.0']

    def test_read_update_history_includes_rotated_generations(
        self, tmp_path, monkeypatch,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        older = {
            'kind': 'update.installed',
            'target_version': '0.2.0',
            'timestamp': '2026-07-27T00:00:00+00:00',
        }
        newer = {
            'kind': 'update.rollback',
            'target_version': '0.1.0',
            'timestamp': '2026-07-28T00:00:00+00:00',
        }
        (tmp_path / 'daemon_events.jsonl.1').write_text(
            json.dumps(older) + '\n',
            encoding='utf-8',
        )
        (tmp_path / 'daemon_events.jsonl').write_text(
            json.dumps(newer) + '\n',
            encoding='utf-8',
        )

        from daecore.daemon.auto_update import read_update_history

        assert [
            row['target_version'] for row in read_update_history()
        ] == ['0.1.0', '0.2.0']

    def test_read_update_history_missing_log_returns_empty(self, tmp_path, monkeypatch):
        """No installs ever happened → history is empty, no crash."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.daemon.auto_update import read_update_history
        assert read_update_history() == []

    def test_read_update_history_tolerates_legacy_upgrade_spelling(self, tmp_path, monkeypatch):
        """A daemon_events.jsonl written by a pre-rename daemon may contain rows
        under the retired `upgrade.` spelling alongside new `update.` rows —
        `read_update_history` must surface BOTH, newest first (the read-tolerance
        contract that lets old logs stay readable across the rename)."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        (tmp_path / 'daemon_events.jsonl').write_text(
            '\n'.join(json.dumps(r) for r in [
                {'kind': 'upgrade.installed', 'target_version': '0.1.0', 'timestamp': 't1'},
                {'kind': 'update.installed', 'target_version': '0.2.0', 'timestamp': 't2'},
            ]) + '\n',
            encoding='utf-8',
        )
        from daecore.daemon.auto_update import read_update_history
        history = read_update_history()
        versions = [r['target_version'] for r in history]
        assert versions == ['0.2.0', '0.1.0']
