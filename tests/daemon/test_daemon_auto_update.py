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

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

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
        body = _fake_pypi_response('0.2.0', '2026-05-01T00:00:00.000000Z')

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
            current_version='0.1.0',
            urlopen=fake_urlopen,
            install=fake_install,
            now=1800000000.0,
        )

        assert result.status == 'installed'
        assert result.latest_version == '0.2.0'
        assert installs == ['0.2.0']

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
    replacement a manual update is mid-flight on."""

    def test_deferred_when_update_lock_is_fresh(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        (tmp_path / 'update.lock').write_text('{}', encoding='utf-8')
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
        assert called == [], 'a fresh lock must short-circuit before any PyPI poll'

    def test_deferred_takes_priority_over_disabled(self, monkeypatch, tmp_path):
        """The guard sits ahead of the enabled check, so a fresh lock defers
        even when auto-update is independently disabled -- 'deferred' is
        never masked by 'disabled'."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        (tmp_path / 'update.lock').write_text('{}', encoding='utf-8')
        cfg = SimpleNamespace(update=SimpleNamespace(auto=False))

        result = run_auto_update_check(config=cfg, current_version='0.1.0')

        assert result.status == 'deferred'

    def test_not_deferred_when_update_lock_is_stale(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        lock = tmp_path / 'update.lock'
        lock.write_text('{}', encoding='utf-8')
        stale = time.time() - 700  # past the 600s freshness window
        os.utime(lock, (stale, stale))
        cfg = SimpleNamespace(update=SimpleNamespace(auto=True))

        def fake_urlopen(req, timeout=None):
            return _FakeResp(_fake_pypi_response('0.1.0'))  # same version -> 'current'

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


class PolicyGateTests:
    def test_major_version_pin_blocks_cross_major(self):
        r = evaluate_install_policy(current_version='1.5.0', target_version='2.0.0', release_age_sec=72*3600)
        assert r.allowed is False
        assert 'major-version-pin' in (r.reason or '')

    def test_same_major_allowed(self):
        r = evaluate_install_policy(current_version='0.1.0', target_version='0.2.0', release_age_sec=72*3600)
        assert r.allowed is True

    def test_release_age_blocks_too_young(self):
        r = evaluate_install_policy(current_version='0.1.0', target_version='0.2.0', release_age_sec=3600.0)
        assert r.allowed is False
        assert 'release-age' in (r.reason or '')

    def test_release_age_unknown_blocks(self):
        r = evaluate_install_policy(current_version='0.1.0', target_version='0.2.0', release_age_sec=None)
        assert r.allowed is False
        assert 'release-age-unknown' in (r.reason or '')

    def test_schema_incompat_aborts(self):
        r = evaluate_install_policy(
            current_version='0.1.0', target_version='0.2.0', release_age_sec=72*3600,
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


class VersionParsingTests:
    def test_parse_strips_non_numeric(self):
        assert parse_version_tuple('0.1.0') == (0, 1, 0)
        assert parse_version_tuple('1.2.3a4') == (1, 2, 3)
        assert parse_version_tuple('10.0.0-rc1') == (10, 0, 0)

    def test_is_same_major(self):
        assert is_same_major('0.1.0', '0.2.0') is True
        assert is_same_major('1.0.0', '1.99.99') is True
        assert is_same_major('1.0.0', '2.0.0') is False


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
