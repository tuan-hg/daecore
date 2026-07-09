"""`daecore update` — plan building, side-by-side install orchestration, and
schema-aware currency."""
from __future__ import annotations

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from daecore.cli import update_commands as up
from daecore.daemon import auto_update


class VenvDetectionTests(unittest.TestCase):
    def test_pipx_layout_detected(self):
        root = Path('C:/Users/u/pipx/venvs/daecore') if up.os.name == 'nt' else Path('/home/u/.local/pipx/venvs/daecore')
        self.assertTrue(up._is_pipx_venv(root))

    def test_plain_venv_rejected(self):
        self.assertFalse(up._is_pipx_venv(Path('C:/Users/u/.venvs/daecore')))

    def test_venv_root_is_grandparent_of_executable(self):
        exe = Path('C:/x/pipx/venvs/daecore/Scripts/python.exe')
        self.assertEqual(up._venv_root(exe), Path('C:/x/pipx/venvs/daecore'))


class UvResolutionTests(unittest.TestCase):
    """`_uv_exe` prefers a PATH uv, else a venv-local uv (daecore ships uv),
    else None. The venv-local lookup is what makes the fast hardlink dep-sync
    path reachable for an operator with no uv on PATH."""

    def test_path_uv_wins_over_venv(self):
        with mock.patch('shutil.which', return_value='/usr/bin/uv'):
            # A PATH hit short-circuits — the (nonexistent) venv is never read.
            self.assertEqual(up._uv_exe(Path('C:/nope/venv')), '/usr/bin/uv')

    def test_venv_local_uv_found_when_path_has_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv = Path(tmp)
            uv_path = up._exe(venv, 'uv')  # Scripts/uv.exe or bin/uv
            uv_path.parent.mkdir(parents=True, exist_ok=True)
            uv_path.write_text('', encoding='utf-8')
            with mock.patch('shutil.which', return_value=None):
                self.assertEqual(up._uv_exe(venv), str(uv_path))

    def test_none_when_no_uv_on_path_or_in_venv(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch('shutil.which', return_value=None):
                self.assertIsNone(up._uv_exe(Path(tmp)))  # empty venv


class ResolveSourceTests(unittest.TestCase):
    def test_default_is_published_package(self):
        # No --source AND no recorded source -> the published package name.
        with mock.patch.object(up, '_read_update_marker', return_value={}):
            self.assertEqual(up.resolve_source(None), 'daecore')

    def test_local_tree_with_pyproject_resolves_absolute(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'pyproject.toml').write_text('[project]\n', encoding='utf-8')
            self.assertEqual(up.resolve_source(tmp), str(Path(tmp).resolve()))

    def test_local_tree_without_pyproject_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                up.resolve_source(tmp)

    def test_no_source_reuses_recorded_local_source(self):
        # REGRESSION (local-only install): a bare `daecore update` must reuse the
        # source recorded by the last update, not default to the unpublished
        # `daecore` package name (which fails the dependency resolver with a
        # confusing "not found in the package registry" error).
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'pyproject.toml').write_text('[project]\n', encoding='utf-8')
            with mock.patch.object(up, '_read_update_marker', return_value={'source': tmp}):
                self.assertEqual(up.resolve_source(None), str(Path(tmp).resolve()))

    def test_no_source_ignores_stale_recorded_source(self):
        # A recorded source whose tree is gone (no pyproject) is ignored -> the
        # published fallback, never a crash.
        with tempfile.TemporaryDirectory() as tmp:  # exists, but has no pyproject
            with mock.patch.object(up, '_read_update_marker', return_value={'source': tmp}):
                self.assertEqual(up.resolve_source(None), 'daecore')


class StopDaemonPidfileTests(unittest.TestCase):
    """The daemon writes daemon.pid as JSON; a silently unparsed pidfile
    would leave the OLD daemon serving the OLD code after an update."""

    def _stop_with_pidfile(self, content):
        with tempfile.TemporaryDirectory() as tmp:
            pidfile = Path(tmp) / 'daemon.pid'
            pidfile.write_text(content, encoding='utf-8')
            with mock.patch(
                'daecore.cli.daemon_commands._default_pidfile_path',
                return_value=pidfile,
            ), mock.patch(
                'daecore.scripts.mcp_launcher._terminate_pid',
                return_value=True,
            ) as terminate:
                stopped = up._stop_daemon()
        return stopped, terminate

    def test_json_pidfile_pid_is_terminated(self):
        import json as _json
        stopped, terminate = self._stop_with_pidfile(_json.dumps({
            'pid': 4242, 'host': '127.0.0.1', 'port': 7424,
            'runtime_fingerprint': 'abc',
        }))
        self.assertTrue(stopped)
        terminate.assert_called_once_with(4242)

    def test_legacy_bare_int_pidfile_still_parses(self):
        stopped, terminate = self._stop_with_pidfile('4242\n')
        self.assertTrue(stopped)
        terminate.assert_called_once_with(4242)

    def test_unparseable_pidfile_returns_false(self):
        stopped, terminate = self._stop_with_pidfile('not a pidfile')
        self.assertFalse(stopped)
        terminate.assert_not_called()


class CmdUpdateFlowTests(unittest.TestCase):
    def _args(self, **kw):
        base = {'source': None, 'check': False, 'no_refresh': False,
                'no_reconcile': False, 'full': False}
        base.update(kw)
        return Namespace(**base)

    def test_enable_flag_dispatches_to_auto_update_toggle(self):
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch('daecore.daemon.update_config.set_auto_update',
                        return_value=Path(tmp) / 'daecore.toml') as toggle, \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args(enable=True, project_root=tmp))
            self.assertEqual(rc, 0)
            toggle.assert_called_once()
            self.assertTrue(toggle.call_args.kwargs['enabled'])
            run.assert_not_called()  # toggle mode never installs

    def test_check_mode_changes_nothing(self):
        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_stored_index_schema_version', return_value='11'), \
             mock.patch.object(up, '_reconcile_pending', return_value=False), \
             mock.patch.object(up, '_run') as run, \
             mock.patch.object(up, '_stop_daemon') as stop:
            self.assertEqual(up.cmd_update(self._args(check=True)), 0)
            run.assert_not_called()
            stop.assert_not_called()

    def _run_full(self, *, reconcile_rc=0, no_reconcile=False, workspace=True,
                  registry_label=None, gpu_probes=(None, None), no_restart=False,
                  run_override=None):
        """Drive the side-by-side update flow with the install seam
        (`auto_update.install_side_by_side`) mocked wholesale — these tests
        exercise `cmd_update`'s ORCHESTRATION (warm/host-config/reconcile/
        restart ordering, the update lock, GPU-flavor carry-over, marker
        currency), not the real venv-creation/flip machinery — see
        test_update_side_by_side_integration.py for that.

        `reconcile_rc` is the exit code of the streamed `daecore reconcile`
        subprocess `cmd_update` invokes post-install: 0 = every planned
        reconcile (if any) succeeded, nonzero = at least one failed.
        `daecore reconcile` itself owns the schema/embedder/classifier
        fingerprint diff and the cheap-migrate-then-refresh-if-needed
        decision (see cli/reconcile_commands.py) -- `cmd_update` only sees
        this exit code.

        `run_override(cmd) -> int | None` lets a caller override a specific
        `_run` call's exit code (e.g. to fail the setup step specifically);
        returning None falls back to the default (reconcile_rc-aware)
        behavior for that call.

        `workspace` writes a daecore.toml into the fake cwd; `registry_label`
        is what the global registry reports for that cwd — the zero-config
        absorbed-workspace case is `workspace=False, registry_label='...'`."""
        calls: list[list[str]] = []
        lock_present_during_install: list[bool] = []
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            lock = ws / 'update.lock'
            new_venv = ws / 'runtime' / 'daecore-9.9.9'
            if workspace:
                (ws / 'daecore.toml').write_text('', encoding='utf-8')

            def _record(cmd, **_kw):
                calls.append(cmd)
                if run_override is not None:
                    overridden = run_override(cmd)
                    if overridden is not None:
                        return overridden
                if cmd and cmd[-1] == 'reconcile':
                    return reconcile_rc
                return 0

            def _fake_install(*, target_version, runtime_root, pip_install=None,
                              flip_current_symlink=None):
                # The install seam itself, not `_run` -- sample the lock's
                # presence right here so the assertion covers the actual
                # install window rather than a stand-in subprocess call.
                lock_present_during_install.append(lock.exists())
                return auto_update.InstallOutcome(status='installed', target_dir=new_venv)

            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch('daecore.daemon.runtime.current_target', return_value=None), \
                 mock.patch('daecore.daemon.runtime.health',
                            return_value=SimpleNamespace(current_target=None, rollback_target=None)), \
                 mock.patch('daecore.daemon.auto_update.install_side_by_side',
                            side_effect=_fake_install), \
                 mock.patch.object(up, '_build_wheel_once', return_value=None), \
                 mock.patch('daecore.daemon.auto_update.poll_pypi_latest',
                            return_value=auto_update.VersionPollResult(latest_version='9.9.9')), \
                 mock.patch.object(up, '_stop_daemon', return_value=True), \
                 mock.patch.object(up, '_update_lock_path', return_value=lock), \
                 mock.patch.object(up, '_accelerated_gpu_package', side_effect=list(gpu_probes)), \
                 mock.patch.object(up, '_installed_version', return_value='9.9.9'), \
                 mock.patch.object(up, '_write_update_marker') as marker_mock, \
                 mock.patch.object(up, '_reconcile_pending', return_value=False), \
                 mock.patch.object(up, '_cwd_workspace_label', return_value=registry_label), \
                 mock.patch.object(up, '_gc_runtimes', return_value=[]), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', side_effect=_record):
                rc = up.cmd_update(self._args(no_restart=no_restart, no_reconcile=no_reconcile))
                # Whether the install-currency marker was persisted this run.
                self._marker_writes = marker_mock.call_count
            lock_gone_after = not lock.exists()
        return rc, calls, lock_present_during_install, lock_gone_after

    def test_update_restarts_daemon_on_success(self):
        # Default: after a successful install+reconcile the daemon is restarted
        # on the new code (a `<daecore> restart` subprocess), so the new surface
        # is live without a manual `daecore restart`.
        rc, calls, _, _ = self._run_full(reconcile_rc=0)
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-1] == 'restart' for c in calls), calls)

    def test_no_restart_flag_skips_restart(self):
        # `--no-restart` opts out — no daemon is spawned (CI/headless).
        rc, calls, _, _ = self._run_full(reconcile_rc=0, no_restart=True)
        self.assertEqual(rc, 0)
        self.assertFalse(any(c[-1] == 'restart' for c in calls), calls)

    def test_restart_runs_after_update_lock_released(self):
        # The restart must run AFTER the update lock is released
        # (`finally: lock.unlink()`) -- the launcher refuses to spawn a
        # daemon while the lock is held. Every other `_run` call (warm, host
        # setup, reconcile) happens INSIDE the held-lock try block, so the
        # restart call recorded by `_run` is always the LAST one.
        rc, calls, _, _ = self._run_full(reconcile_rc=0)
        self.assertEqual(rc, 0)
        self.assertEqual(calls[-1][-1], 'restart', calls)

    def test_source_build_wheel_once_feeds_a_pip_install_closure(self):
        # A local --source tree builds its wheel exactly once and hands
        # install_side_by_side a REAL pip_install closure (not None) — the
        # `_runtime_pip_install` seam wires up. Distinct from the published
        # spec path below, which passes pip_install=None and lets
        # install_side_by_side's own default seam resolve `daecore==<version>`.
        install_kwargs = {}
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            src = ws / 'src-tree'
            src.mkdir()
            (src / 'pyproject.toml').write_text('[project]\n', encoding='utf-8')
            lock = ws / 'update.lock'
            new_venv = ws / 'runtime' / 'daecore-9.9.9+srcAAAAAAAA'

            def _fake_install(*, target_version, runtime_root, pip_install=None,
                              flip_current_symlink=None):
                install_kwargs['pip_install'] = pip_install
                return auto_update.InstallOutcome(status='installed', target_dir=new_venv)

            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch('daecore.daemon.runtime.current_target', return_value=None), \
                 mock.patch('daecore.daemon.runtime.health',
                            return_value=SimpleNamespace(current_target=None, rollback_target=None)), \
                 mock.patch('daecore.daemon.auto_update.install_side_by_side',
                            side_effect=_fake_install), \
                 mock.patch.object(
                     up, '_build_wheel_once',
                     return_value=('C:/fake/daecore-9.9.9-py3-none-any.whl', '9.9.9'),
                 ) as build_once, \
                 mock.patch.object(up, '_stop_daemon', return_value=True), \
                 mock.patch.object(up, '_update_lock_path', return_value=lock), \
                 mock.patch.object(up, '_accelerated_gpu_package', return_value=None), \
                 mock.patch.object(up, '_installed_version', return_value='9.9.9'), \
                 mock.patch.object(up, '_write_update_marker'), \
                 mock.patch.object(up, '_reconcile_pending', return_value=False), \
                 mock.patch.object(up, '_gc_runtimes', return_value=[]), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', return_value=0):
                rc = up.cmd_update(self._args(source=str(src), no_restart=True))
            self.assertEqual(rc, 0)
            build_once.assert_called_once()
            self.assertIsNotNone(install_kwargs.get('pip_install'))

    def test_published_spec_never_builds_a_wheel_and_passes_no_pip_install_override(self):
        # No --source, no recorded source marker -> the published `daecore`
        # spec: `_build_wheel_once` is still called (unconditionally) but its
        # own `os.path.isdir` guard makes it a real no-op (no wheel built, no
        # subprocess spawned) -- left UNMOCKED here on purpose so that guard is
        # exercised for real. install_side_by_side must get pip_install=None
        # so its OWN default seam installs `daecore==<version>`.
        install_kwargs = {}
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            lock = ws / 'update.lock'
            new_venv = ws / 'runtime' / 'daecore-9.9.9'

            def _fake_install(*, target_version, runtime_root, pip_install=None,
                              flip_current_symlink=None):
                install_kwargs['pip_install'] = pip_install
                return auto_update.InstallOutcome(status='installed', target_dir=new_venv)

            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch('daecore.daemon.runtime.current_target', return_value=None), \
                 mock.patch('daecore.daemon.runtime.health',
                            return_value=SimpleNamespace(current_target=None, rollback_target=None)), \
                 mock.patch('daecore.daemon.auto_update.install_side_by_side',
                            side_effect=_fake_install), \
                 mock.patch('daecore.daemon.auto_update.poll_pypi_latest',
                            return_value=auto_update.VersionPollResult(latest_version='9.9.9')), \
                 mock.patch.object(up, '_stop_daemon', return_value=True), \
                 mock.patch.object(up, '_update_lock_path', return_value=lock), \
                 mock.patch.object(up, '_accelerated_gpu_package', return_value=None), \
                 mock.patch.object(up, '_installed_version', return_value='9.9.9'), \
                 mock.patch.object(up, '_write_update_marker'), \
                 mock.patch.object(up, '_reconcile_pending', return_value=False), \
                 mock.patch.object(up, '_gc_runtimes', return_value=[]), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', return_value=0):
                rc = up.cmd_update(self._args(no_restart=True))
            self.assertEqual(rc, 0)
            self.assertIsNone(install_kwargs.get('pip_install'))

    def test_full_flag_removes_existing_target_dir_before_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            runtime_root = ws / 'runtime'
            target_dir = runtime_root / 'daecore-9.9.9'
            target_dir.mkdir(parents=True)
            (target_dir / 'stale.txt').write_text('stale', encoding='utf-8')
            lock = ws / 'update.lock'

            def _fake_install(*, target_version, runtime_root, pip_install=None,
                              flip_current_symlink=None):
                return auto_update.InstallOutcome(status='installed', target_dir=target_dir)

            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch('daecore.daemon.runtime.current_target', return_value=None), \
                 mock.patch('daecore.daemon.runtime.health',
                            return_value=SimpleNamespace(current_target=None, rollback_target=None)), \
                 mock.patch('daecore.daemon.auto_update.install_side_by_side',
                            side_effect=_fake_install), \
                 mock.patch.object(up, '_build_wheel_once', return_value=None), \
                 mock.patch('daecore.daemon.auto_update.poll_pypi_latest',
                            return_value=auto_update.VersionPollResult(latest_version='9.9.9')), \
                 mock.patch('daecore.daemon.auto_update.default_runtime_root',
                            return_value=runtime_root), \
                 mock.patch('daecore.daemon.auto_update._safe_remove_tree') as remove_tree, \
                 mock.patch.object(up, '_stop_daemon', return_value=True), \
                 mock.patch.object(up, '_update_lock_path', return_value=lock), \
                 mock.patch.object(up, '_accelerated_gpu_package', return_value=None), \
                 mock.patch.object(up, '_installed_version', return_value='9.9.9'), \
                 mock.patch.object(up, '_write_update_marker'), \
                 mock.patch.object(up, '_reconcile_pending', return_value=False), \
                 mock.patch.object(up, '_gc_runtimes', return_value=[]), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', return_value=0):
                rc = up.cmd_update(self._args(full=True, no_restart=True))
            self.assertEqual(rc, 0)
            remove_tree.assert_called_once_with(target_dir)

    def test_update_invokes_reconcile_via_the_new_executable(self):
        # `update` talks to neither migrate-schema nor refresh directly:
        # it invokes the ONE shared `daecore reconcile` verb, streamed
        # (stdout inherited, not captured -- see cmd_update's `quiet=False`).
        rc, calls, _, _ = self._run_full(reconcile_rc=0)
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-1] == 'reconcile' for c in calls), calls)
        self.assertFalse(any('refresh' in c for c in calls))
        self.assertFalse(any('migrate-schema' in c for c in calls))

    def test_reconcile_failure_surfaces_but_records_install_currency(self):
        # A failing reconcile is surfaced (nonzero exit, no daemon restart) but
        # must NOT block the install-currency marker. Coupling the marker to
        # reconcile looped `update` forever: every run reinstalled identical
        # code just to re-attempt a reconcile that kept failing. The install
        # succeeded, so currency is recorded; reconcile is retried via
        # `daecore reconcile`. (host_rc is 0 here — setup succeeds.)
        rc, calls, _, _ = self._run_full(reconcile_rc=1)
        self.assertNotEqual(rc, 0)
        self.assertTrue(any(c[-1] == 'reconcile' for c in calls), calls)
        self.assertFalse(any(c[-1] == 'restart' for c in calls), calls)  # no restart over a failure
        self.assertEqual(self._marker_writes, 1)  # currency recorded despite the reconcile failure

    def test_no_reconcile_flag_skips_reconcile_call(self):
        # --no-reconcile defers every reconciliation to a later manual
        # `daecore reconcile`; install + host templates still run.
        rc, calls, _, _ = self._run_full(reconcile_rc=1, no_reconcile=True)
        self.assertEqual(rc, 0)   # host_rc alone gates success; reconcile never ran to fail it
        self.assertFalse(any(c[-1] == 'reconcile' for c in calls), calls)
        self.assertTrue(any(c[-4:] == ['setup', '--host', 'all', '--yes'] for c in calls), calls)

    def test_no_workspace_skips_workspace_steps(self):
        # cwd is neither a toml-configured nor a registry-absorbed workspace:
        # host-config setup still runs (global), but the reconcile step
        # (index-scoped) is skipped.
        rc, calls, _, _ = self._run_full(reconcile_rc=0, workspace=False)
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-4:] == ['setup', '--host', 'all', '--yes'] for c in calls), calls)
        self.assertFalse(any(c[-1] == 'reconcile' for c in calls), calls)
        self.assertFalse(any('migrate-schema' in c for c in calls))
        self.assertFalse(any('refresh' in c for c in calls))

    def test_registry_workspace_without_toml_still_reconciles(self):
        # Zero-config setups — an absorbed directory the global registry knows,
        # with no local daecore.toml (`sources_origin = "autodetect"`) — must
        # still reconcile post-install. Live-smoke regression: gating on the
        # toml alone silently skipped reconcile on exactly the default setup
        # while the receipt still read "update complete".
        rc, calls, _, _ = self._run_full(
            reconcile_rc=0, workspace=False, registry_label='daecore')
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-1] == 'reconcile' for c in calls), calls)

    def test_update_lock_held_during_install_and_released_after(self):
        # The launcher refuses relay spawns while the lock exists — it must
        # cover the install window and never outlive the update.
        rc, _calls, lock_during, lock_gone = self._run_full(reconcile_rc=0)
        self.assertEqual(rc, 0)
        self.assertTrue(lock_during and all(lock_during))
        self.assertTrue(lock_gone)

    def test_clobbered_gpu_flavor_is_restored_after_install(self):
        # A dependency reinstall that pulls a plain onnxruntime over a GPU wheel
        # is detected and restored (matters on --full / a dep bump).
        rc, calls, _, _ = self._run_full(
            reconcile_rc=0, gpu_probes=('onnxruntime-directml', None),
        )
        self.assertEqual(rc, 0)
        self.assertTrue(any(
            c[-3:] == ['--force-reinstall', '--no-deps', 'onnxruntime-directml']
            for c in calls), calls)

    def test_surviving_gpu_flavor_is_not_reinstalled(self):
        rc, calls, _, _ = self._run_full(
            reconcile_rc=0, gpu_probes=('onnxruntime-directml', 'onnxruntime-directml'),
        )
        self.assertEqual(rc, 0)
        self.assertFalse(any('onnxruntime-directml' in c for c in calls))

    def test_host_step_renders_setup_not_install_bootstrap(self):
        # The host-config step must call `setup --host all --yes` (templates
        # only) — NOT the 5-verb `install` bootstrap that warms models + runs a
        # full re-embed. The latter was the 7m45s "host templates" regression.
        rc, calls, _, _ = self._run_full(reconcile_rc=0)
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-4:] == ['setup', '--host', 'all', '--yes'] for c in calls), calls)
        self.assertFalse(any(len(c) == 2 and c[1] == 'install' for c in calls), calls)

    def test_up_to_date_short_circuits_before_daemon_stop(self):
        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_stored_index_schema_version', return_value='13'), \
             mock.patch.object(up, '_is_up_to_date', return_value=True), \
             mock.patch.object(up, '_reconcile_pending', return_value=False), \
             mock.patch.object(up, '_stop_daemon') as stop, \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args())
        self.assertEqual(rc, 0)
        stop.assert_not_called()   # nothing stale -> never even stop the daemon
        run.assert_not_called()    # ...nor reinstall

    def test_check_mode_reports_up_to_date(self):
        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_stored_index_schema_version', return_value='13'), \
             mock.patch.object(up, '_is_up_to_date', return_value=True), \
             mock.patch.object(up, '_reconcile_pending', return_value=False), \
             mock.patch.object(up, '_stop_daemon') as stop, \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args(check=True))
        self.assertEqual(rc, 0)
        stop.assert_not_called()
        run.assert_not_called()

    def test_reconcile_pending_with_current_code_runs_reconcile_without_reinstall(self):
        # Review finding 4: code is current but a reconcile is pending (e.g. a
        # prior classifier reconcile could not stage its bundle). `update` must
        # run `daecore reconcile` DIRECTLY and NOT reinstall — reinstalling
        # identical code to retry a persistently-failing reconcile is the loop
        # the marker-decouple killed; not retrying at all strands the reconcile
        # behind "up to date". So: run reconcile, skip the install/daemon-stop.
        calls = []
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ws = Path(tmp)
            (ws / 'daecore.toml').write_text('', encoding='utf-8')

            def _record(cmd, **_kw):
                calls.append(cmd)
                return 0

            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(up, '_stored_index_schema_version', return_value='13'), \
                 mock.patch.object(up, '_is_up_to_date', return_value=True), \
                 mock.patch.object(up, '_reconcile_pending', return_value=True), \
                 mock.patch.object(up, '_stop_daemon') as stop, \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', side_effect=_record):
                rc = up.cmd_update(self._args())
        self.assertEqual(rc, 0)
        stop.assert_not_called()                                     # no daemon stop / install
        self.assertTrue(any(c[-1] == 'reconcile' for c in calls), calls)             # reconcile ran
        self.assertFalse(any('install' in c or 'runpip' in c for c in calls), calls)  # no reinstall

    def test_no_reconcile_flag_suppresses_pending_reconcile_autorun(self):
        # --no-reconcile: an otherwise up-to-date install does NOT auto-run a
        # pending reconcile; the probe is suppressed and it collapses to a plain
        # "up to date" with nothing run.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ws = Path(tmp)
            (ws / 'daecore.toml').write_text('', encoding='utf-8')
            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(up, '_stored_index_schema_version', return_value='13'), \
                 mock.patch.object(up, '_is_up_to_date', return_value=True), \
                 mock.patch.object(up, '_reconcile_pending', return_value=True) as rp, \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run') as run:
                rc = up.cmd_update(self._args(no_reconcile=True))
        self.assertEqual(rc, 0)
        run.assert_not_called()   # nothing run under --no-reconcile
        rp.assert_not_called()    # probe suppressed when --no-reconcile

    def test_setup_failure_blocks_success_and_marker(self):
        # A failed `setup --host all --yes` must make the update exit nonzero
        # and NOT write the no-op marker — otherwise the next run would
        # short-circuit over stale host wiring.
        rc, _calls, _, _ = self._run_full(
            reconcile_rc=0,
            run_override=lambda cmd: 9 if 'setup' in cmd else None,
        )
        self.assertNotEqual(rc, 0)   # setup failure -> nonzero exit
        self.assertEqual(self._marker_writes, 0)  # ...and NO marker over a failed setup


class CwdWorkspaceLabelTests(unittest.TestCase):
    def test_probe_failure_returns_none_and_diagnoses_on_stderr(self):
        # `has_workspace` (the reconcile gate) keys on this value — a broken
        # probe must stay fail-soft (never block or fail the update) but must
        # not skip reconcile SILENTLY. The clean not-registered case returns
        # None through the explicit branch and prints nothing.
        import contextlib
        import io
        err = io.StringIO()
        with mock.patch('daecore.workspace.identity.identify_workspace',
                        side_effect=OSError('registry unreadable')), \
             contextlib.redirect_stderr(err):
            self.assertIsNone(up._cwd_workspace_label())
        self.assertIn('workspace probe failed', err.getvalue())
        self.assertIn('daecore reconcile', err.getvalue())


class SourceHashAndMarkerTests(unittest.TestCase):
    def test_source_hash_none_for_published_spec(self):
        self.assertIsNone(up._source_tree_hash('daecore'))  # not a local tree

    def test_source_hash_stable_then_content_and_rename_sensitive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'src' / 'daecore').mkdir(parents=True)
            leaf = root / 'src' / 'daecore' / 'a.py'
            leaf.write_text('x = 1\n', encoding='utf-8')
            (root / 'pyproject.toml').write_text('[project]\n', encoding='utf-8')
            h1 = up._source_tree_hash(str(root))
            self.assertEqual(h1, up._source_tree_hash(str(root)))      # deterministic
            leaf.write_text('x = 2\n', encoding='utf-8')
            self.assertNotEqual(h1, up._source_tree_hash(str(root)))   # content folded in
            leaf.write_text('x = 1\n', encoding='utf-8')
            restored = up._source_tree_hash(str(root))
            self.assertEqual(h1, restored)
            leaf.rename(root / 'src' / 'daecore' / 'b.py')
            self.assertNotEqual(restored, up._source_tree_hash(str(root)))  # path folded in

    def test_marker_round_trip_and_none_never_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'update-state.json'
            with mock.patch.object(up, '_update_marker_path', return_value=marker):
                up._write_update_marker('abc123', '0.2.0', 'C:/v/daecore-0.2.0')
                self.assertEqual(
                    up._read_update_marker(),
                    {'source_hash': 'abc123', 'version': '0.2.0',
                     'runtime_target': 'C:/v/daecore-0.2.0'},
                )
                marker.unlink()
                # No fingerprint (published spec) -> nothing recorded.
                up._write_update_marker(None, '0.3.0', 'C:/v/daecore-0.2.0')
                self.assertFalse(marker.exists())
                self.assertEqual(up._read_update_marker(), {})  # absent reads as {}

    def test_source_hash_covers_non_python_package_data(self):
        # A template/json/asset-only change MUST move the fingerprint, or the
        # no-op path would skip shipping it.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'src' / 'daecore' / 'setup' / 'templates').mkdir(parents=True)
            (root / 'src' / 'daecore' / '__init__.py').write_text('x = 1\n', encoding='utf-8')
            tpl = root / 'src' / 'daecore' / 'setup' / 'templates' / 'AGENTS.md'
            tpl.write_text('v1\n', encoding='utf-8')
            (root / 'pyproject.toml').write_text('[project]\n', encoding='utf-8')
            before = up._source_tree_hash(str(root))
            tpl.write_text('v2\n', encoding='utf-8')   # data-only edit, no *.py change
            self.assertNotEqual(before, up._source_tree_hash(str(root)))


class IsUpToDateTests(unittest.TestCase):
    def _plan(self, **kw):
        base = dict(
            venv_root=Path('C:/u/pipx/venvs/daecore'),
            install_spec='C:/src',
            current_version='0.1.0',
            workspace=Path('C:/ws'),
            stored_schema_version=None,
        )
        base.update(kw)
        return up.UpdatePlan(**base)

    def _marker(self, current_rt, **over):
        m = {'source_hash': 'HASH', 'runtime_target': str(current_rt)}
        m.update(over)
        return m

    def test_published_spec_never_current(self):
        self.assertFalse(up._is_up_to_date(self._plan(), 'dc', None, Path('C:/rt/daecore-1')))

    def test_hash_mismatch_not_current(self):
        plan = self._plan()
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(up, '_read_update_marker',
                               return_value=self._marker(rt, source_hash='OTHER')):
            self.assertFalse(up._is_up_to_date(plan, 'dc', 'HASH', rt))

    def test_marker_from_other_runtime_not_current(self):
        plan = self._plan()
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(
            up, '_read_update_marker',
            return_value={'source_hash': 'HASH', 'runtime_target': 'C:/some/other/runtime'},
        ):
            self.assertFalse(up._is_up_to_date(plan, 'dc', 'HASH', rt))

    def test_all_current_true(self):
        from daecore import storage
        plan = self._plan(stored_schema_version=str(storage.SCHEMA_VERSION))
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(up, '_read_update_marker', return_value=self._marker(rt)), \
             mock.patch.object(up, '_templates_current', return_value=True):
            self.assertTrue(up._is_up_to_date(plan, 'dc', 'HASH', rt))

    def test_schema_drift_not_current(self):
        plan = self._plan(stored_schema_version='0.0-stale')
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(up, '_read_update_marker', return_value=self._marker(rt)), \
             mock.patch.object(up, '_templates_current', return_value=True):
            self.assertFalse(up._is_up_to_date(plan, 'dc', 'HASH', rt))

    def test_stale_templates_not_current(self):
        from daecore import storage
        plan = self._plan(stored_schema_version=str(storage.SCHEMA_VERSION))
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(up, '_read_update_marker', return_value=self._marker(rt)), \
             mock.patch.object(up, '_templates_current', return_value=False):
            self.assertFalse(up._is_up_to_date(plan, 'dc', 'HASH', rt))

    def test_no_workspace_still_checks_templates(self):
        # Host templates are global: _templates_current is probed even when
        # workspace is None.  A stale-templates result makes is_up_to_date False.
        plan = self._plan(workspace=None)
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(up, '_read_update_marker', return_value=self._marker(rt)), \
             mock.patch.object(up, '_templates_current', return_value=True):
            self.assertTrue(up._is_up_to_date(plan, 'dc', 'HASH', rt))

    def test_no_workspace_stale_templates_not_current(self):
        # Even without a workspace, stale host templates make the probe return False.
        plan = self._plan(workspace=None)
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(up, '_read_update_marker', return_value=self._marker(rt)), \
             mock.patch.object(up, '_templates_current', return_value=False):
            self.assertFalse(up._is_up_to_date(plan, 'dc', 'HASH', rt))


class GlobalOnlyTemplateStalenessTests(unittest.TestCase):
    """`update --check` must surface stale host templates even when cwd has no
    daecore.toml (global-only install, no workspace)."""

    def _plan_no_ws(self):
        return up.UpdatePlan(
            venv_root=Path('C:/u/pipx/venvs/daecore'),
            install_spec='C:/src',
            current_version='0.1.0',
            workspace=None,
            stored_schema_version=None,
        )

    def _marker(self, current_rt):
        return {'source_hash': 'HASH', 'runtime_target': str(current_rt)}

    def test_stale_templates_detected_without_workspace(self):
        # Before the fix, _templates_current was skipped when workspace=None,
        # so `update --check` falsely reported "already up to date" while
        # `setup --host all --check` found stale files.
        plan = self._plan_no_ws()
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(up, '_read_update_marker', return_value=self._marker(rt)), \
             mock.patch.object(up, '_templates_current', return_value=False) as probe:
            result = up._is_up_to_date(plan, 'dc', 'HASH', rt)
        self.assertFalse(result)
        probe.assert_called_once()  # probe ran despite workspace=None

    def test_current_templates_pass_without_workspace(self):
        plan = self._plan_no_ws()
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(up, '_read_update_marker', return_value=self._marker(rt)), \
             mock.patch.object(up, '_templates_current', return_value=True):
            result = up._is_up_to_date(plan, 'dc', 'HASH', rt)
        self.assertTrue(result)

    def test_templates_probed_with_cwd_fallback_when_no_workspace(self):
        # When workspace is None the probe must use cwd as its working directory
        # (setup --check is global and does not require a daecore.toml).
        plan = self._plan_no_ws()
        rt = Path('C:/rt/daecore-1')
        probed_cwds = []

        def capture(exe, cwd):
            probed_cwds.append(cwd)
            return True

        with mock.patch.object(up, '_read_update_marker', return_value=self._marker(rt)), \
             mock.patch.object(up, '_templates_current', side_effect=capture):
            up._is_up_to_date(plan, 'dc', 'HASH', rt)
        self.assertEqual(len(probed_cwds), 1)
        # Must be a Path (cwd fallback), not None
        self.assertIsNotNone(probed_cwds[0])

    def test_host_config_step_runs_without_workspace_in_cmd_update(self):
        # cmd_update must call `setup --host all --yes` even without a workspace
        # toml, so stale host files are refreshed in global-only installs.
        # Reuse CmdUpdateFlowTests._run_full with workspace=False.
        helper = CmdUpdateFlowTests()
        rc, calls, _, _ = helper._run_full(reconcile_rc=0, workspace=False)
        self.assertEqual(rc, 0)
        self.assertTrue(
            any(c[-4:] == ['setup', '--host', 'all', '--yes'] for c in calls),
            f'setup not called in global-only update; calls={calls}',
        )


if __name__ == '__main__':
    unittest.main()
