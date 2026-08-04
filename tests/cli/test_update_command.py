"""`daecore update` — plan building, side-by-side install orchestration, and
schema-aware currency."""
from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore.cli import update_commands as up
from daecore.daemon import auto_update

pytestmark = pytest.mark.usefixtures("runtime_replacement_authority")


class VenvDetectionTests(unittest.TestCase):
    def test_pipx_layout_detected(self):
        root = Path('C:/Users/u/pipx/venvs/daecore') if up.os.name == 'nt' else Path('/home/u/.local/pipx/venvs/daecore')
        self.assertTrue(up._is_pipx_venv(root))

    def test_plain_venv_rejected(self):
        self.assertFalse(up._is_pipx_venv(Path('C:/Users/u/.venvs/daecore')))

    def test_venv_root_is_grandparent_of_executable(self):
        exe = Path('C:/x/pipx/venvs/daecore/Scripts/python.exe')
        self.assertEqual(up._venv_root(exe), Path('C:/x/pipx/venvs/daecore'))


class AcceleratedRuntimePreservationTests(unittest.TestCase):
    def test_shadowed_directml_distribution_is_reapplied_on_update(self):
        """A newer CPU wheel can mask DirectML while its distribution remains.

        Update must preserve the operator's installed accelerated flavor from
        distribution evidence, rather than treating the temporary CPU provider
        view as an intentional downgrade.
        """
        probe = SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                'providers': ['AzureExecutionProvider', 'CPUExecutionProvider'],
                'distributions': ['onnxruntime', 'onnxruntime-directml'],
            }),
        )
        with mock.patch.object(up.subprocess, 'run', return_value=probe):
            self.assertEqual(
                up._accelerated_gpu_package('C:/runtime/python.exe'),
                'onnxruntime-directml',
            )


class HostConfigRefreshTests(unittest.TestCase):
    def test_refresh_host_configs_uses_forced_owned_block_convergence(self):
        with mock.patch.object(up, '_run', return_value=7) as run:
            result = up._refresh_host_configs('C:/runtime/daecore.exe')

        self.assertEqual(result, 7)
        run.assert_called_once_with(
            [
                'C:/runtime/daecore.exe',
                'setup',
                '--refresh-templates',
                '--yes',
                '--force',
            ],
            check=False,
            quiet=True,
        )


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

    def test_pinned_published_spec_is_explicit_override(self):
        # `daecore==X` names the exact version — the operator's override lane
        # (e.g. a cross-major update after reviewing the changelog).
        self.assertEqual(up.resolve_source('daecore==2.0.0'), 'daecore==2.0.0')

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


class ReconcilePendingConfigThreadingTests(unittest.TestCase):
    """`_reconcile_pending` must resolve the config ONCE and thread it to every
    fingerprint leg. Reading the stored anchors from the resolved config while
    computing the package anchors from the ambient env is a false comparison: a
    config-dependent rule (the embedder) then mismatches on config identity
    alone, so `update` skips a genuinely-pending reconcile (false negative) or
    loops a needless one (false positive)."""

    def test_resolved_config_is_threaded_to_every_fingerprint_leg(self):
        sentinel_config = object()
        rules = ('rule-a', 'rule-b')
        seen: dict = {}

        def _fake_eligible(config):
            seen['eligible'] = config
            return rules

        def _fake_stored_for(config):
            seen['stored'] = config
            return {'embedder_model': 'stored'}

        def _fake_package(rules_arg, config=None):
            seen['package_rules'] = rules_arg
            seen['package_config'] = config
            return {'embedder_model': 'package'}

        def _fake_plan(stored, package, *, rules):
            return ('rule-a',)  # truthy -> pending, so the wiring is exercised

        with mock.patch('daecore.cli.common._load_config', return_value=sentinel_config), \
             mock.patch('daecore.cli.reconcile_commands._eligible_rules', _fake_eligible), \
             mock.patch('daecore.cli.reconcile_commands._stored_fingerprints_for', _fake_stored_for), \
             mock.patch('daecore.cli.reconcile_commands._package_fingerprints', _fake_package), \
             mock.patch('daecore.cli.update_reconcile.plan_reconciliations', _fake_plan):
            result = up._reconcile_pending(Namespace(config=None))

        self.assertTrue(result)
        # The ONE resolved config reached all three legs. The regression this
        # pins: `_package_fingerprints` was called WITHOUT the config (defaulting
        # to None -> ambient-env embedder fingerprint).
        self.assertIs(seen['eligible'], sentinel_config)
        self.assertIs(seen['stored'], sentinel_config)
        self.assertIs(seen['package_config'], sentinel_config)
        self.assertEqual(seen['package_rules'], rules)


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
    def setUp(self):
        # Runtime-update orchestration tests are hermetic to the operator's
        # external lifecycle control plane. Individual contention tests nest
        # their own decision over this successful lease seam.
        self._lifecycle_lease = mock.Mock()
        self._lifecycle_patch = mock.patch(
            'daecore.daemon.lifecycle_gate.acquire_lifecycle_lease',
            return_value=SimpleNamespace(
                lease=self._lifecycle_lease,
                decision=None,
            ),
        )
        self._lifecycle_patch.start()
        self.addCleanup(self._lifecycle_patch.stop)

    def _args(self, **kw):
        base = {'source': None, 'check': False,
                'no_reconcile': False, 'full': False}
        base.update(kw)
        return Namespace(**base)

    def test_auto_on_dispatches_to_auto_update_toggle(self):
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch('daecore.daemon.update_config.set_auto_update',
                        return_value=Path(tmp) / 'daecore.toml') as toggle, \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args(auto='on', project_root=tmp))
            self.assertEqual(rc, 0)
            toggle.assert_called_once()
            self.assertTrue(toggle.call_args.kwargs['enabled'])
            run.assert_not_called()  # toggle mode never installs

    def test_auto_combined_with_check_is_usage_error_and_writes_nothing(self):
        from daecore.cli import exit_codes
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch('daecore.daemon.update_config.set_auto_update') as toggle, \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args(auto='on', check=True, project_root=tmp))
            self.assertEqual(rc, exit_codes.USAGE)
            toggle.assert_not_called()  # --check must not change anything
            run.assert_not_called()

    def test_json_with_invalid_source_emits_error_envelope_not_prose(self):
        # Regression: build_plan(args) used to run BEFORE the --json failure
        # boundary, so an invalid --source raised ValueError caught by a
        # non-json branch that printed prose to stderr and left stdout empty
        # -- a --json consumer got no parseable envelope exactly when it
        # needed a structured error. Construct the invalid-source case the
        # way resolve_source actually rejects it (see
        # ResolveSourceTests.test_local_tree_without_pyproject_rejected).
        import contextlib

        from daecore.cli import exit_codes
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:  # exists, but no pyproject.toml
            with contextlib.redirect_stdout(buf):
                rc = up.cmd_update(self._args(source=tmp, json=True))
        self.assertEqual(rc, exit_codes.USAGE)
        payload = json.loads(buf.getvalue())  # stdout is ONE parseable JSON object
        self.assertFalse(payload['ok'])
        self.assertIn('error', payload)
        self.assertEqual(payload['schema_version'], up._UPDATE_JSON_SCHEMA)

    def test_json_build_plan_non_value_error_emits_failed_envelope(self):
        # C5 machine contract: --json emits ONE parseable envelope on ANY failure,
        # not only the ValueError usage case. build_plan touches the filesystem
        # (source resolution, the update marker, the workspace registry), so a
        # PermissionError/OSError is realistic; it must surface as a FAILED
        # envelope, never prose-on-stderr with an empty stdout. Only ValueError
        # stayed handled before this -- a non-usage fault escaped to the human
        # boundary.
        import contextlib

        from daecore.cli import exit_codes
        buf = io.StringIO()
        with mock.patch.object(
            up, 'build_plan', side_effect=PermissionError('registry unreadable'),
        ), contextlib.redirect_stdout(buf):
            rc = up.cmd_update(self._args(json=True))
        self.assertEqual(rc, exit_codes.FAILED)
        payload = json.loads(buf.getvalue())  # ONE parseable object, not prose
        self.assertFalse(payload['ok'])
        self.assertIn('registry unreadable', payload['error'])
        self.assertEqual(payload['schema_version'], up._UPDATE_JSON_SCHEMA)

    def test_check_mode_changes_nothing(self):
        # A genuine no-op (code current, templates fresh, nothing to reconcile):
        # --check neither mutates nor installs, and reports OK. The exit code is
        # now drift-derived, so pin the currency probes to a true nothing-
        # pending state rather than depend on the ambient runtime.
        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_code_current', return_value=True), \
             mock.patch.object(up, '_templates_current', return_value=True), \
             mock.patch.object(up, '_reconcile_pending', return_value=False), \
             mock.patch.object(up, '_run') as run, \
             mock.patch.object(up, '_stop_daemon') as stop:
            self.assertEqual(up.cmd_update(self._args(check=True)), 0)
            run.assert_not_called()
            stop.assert_not_called()

    def _run_full(self, *, reconcile_rc=0, no_reconcile=False, workspace=True,
                  registry_label=None, gpu_probes=(None, None), no_restart=False,
                  run_override=None, plan_empty=False,
                  install_operation='installed'):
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
        absorbed-workspace case is `workspace=False, registry_label='...'`.

        `plan_empty` is what the NEW runtime's captured `reconcile --check`
        probe reports: False (default) = a reconcile is planned, so the real
        reconcile subprocess streams; True = provably nothing planned, so
        `cmd_update` skips the reconcile subprocess entirely."""
        calls: list[list[str]] = []
        lock_present_during_install: list[bool] = []
        lifecycle_lease = mock.Mock()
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

            def _fake_install(
                *,
                target_version,
                runtime_root,
                pip_install=None,
                pre_activate=None,
                flip_current_symlink=None,
            ):
                # A persistent idle file exists outside updates, so existence
                # is not proof of ownership. A second OS-lock acquisition must
                # contend during the actual install window.
                contender = auto_update.acquire_update_lock(lock)
                lock_present_during_install.append(contender is None)
                if contender is not None:
                    contender.release()
                if pre_activate is not None:
                    pre_activate(new_venv)
                return auto_update.InstallOutcome(
                    status='installed',
                    target_dir=new_venv,
                    operation=install_operation,
                )

            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch('daecore.daemon.runtime.current_target', return_value=None), \
                 mock.patch('daecore.daemon.runtime.health',
                            return_value=SimpleNamespace(current_target=None, rollback_target=None)), \
                 mock.patch('daecore.daemon.auto_update.install_side_by_side',
                            side_effect=_fake_install), \
                 mock.patch.object(up, '_build_wheel_once', return_value=None), \
                 mock.patch('daecore.daemon.auto_update.poll_pypi_latest',
                            return_value=auto_update.VersionPollResult(latest_version='9.9.9')), \
                 mock.patch('importlib.metadata.version', return_value='9.9.8'), \
                 mock.patch.object(up, '_stop_daemon', return_value=True), \
                 mock.patch.object(up, '_update_lock_path', return_value=lock), \
                 mock.patch.object(up, '_accelerated_gpu_package', side_effect=list(gpu_probes)), \
                 mock.patch(
                     'daecore.daemon.auto_update.validate_runtime_candidate',
                 ), \
                 mock.patch.object(up, '_installed_version', return_value='9.9.9'), \
                 mock.patch.object(up, '_write_update_marker') as marker_mock, \
                 mock.patch.object(up, '_reconcile_pending', return_value=False), \
                 mock.patch.object(up, '_reconcile_plan_empty', return_value=plan_empty), \
                 mock.patch.object(up, '_cwd_workspace_label', return_value=registry_label), \
                 mock.patch.object(up, '_gc_runtimes', return_value=[]), \
                 mock.patch(
                     'daecore.daemon.lifecycle_gate.acquire_lifecycle_lease',
                     return_value=SimpleNamespace(
                         lease=lifecycle_lease,
                         decision=None,
                     ),
                 ), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', side_effect=_record):
                rc = up.cmd_update(self._args(no_restart=no_restart, no_reconcile=no_reconcile))
                # Whether the install-currency marker was persisted this run.
                self._marker_writes = marker_mock.call_count
            lock_idle_after = False
            if lock.exists():
                payload = json.loads(lock.read_text(encoding='utf-8'))
                lock_idle_after = (
                    payload == {'pid': None, 'state': 'idle'}
                    and time.time() - lock.stat().st_mtime > 600
                )
        return rc, calls, lock_present_during_install, lock_idle_after

    def test_update_restarts_daemon_on_success(self):
        # Default: after a successful install+reconcile the daemon is restarted
        # on the new code (a `<daecore> restart` subprocess), so the new surface
        # is live without a manual `daecore restart`.
        rc, calls, _, _ = self._run_full(reconcile_rc=0)
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-1] == 'restart' for c in calls), calls)

    def test_failed_restart_makes_update_outcome_fail(self):
        """Installing files is not the same as activating the runtime. When the
        requested verified restart fails, ``update`` must not return success.
        """
        from daecore.cli import exit_codes

        def _fail_restart(cmd):
            return 1 if cmd and cmd[-1] == 'restart' else None

        rc, calls, _, _ = self._run_full(
            reconcile_rc=0,
            run_override=_fail_restart,
        )

        self.assertEqual(rc, exit_codes.FAILED)
        self.assertTrue(any(c[-1] == 'restart' for c in calls), calls)

    def test_no_restart_flag_skips_restart(self):
        # `--no-restart` opts out — no daemon is spawned (CI/headless).
        rc, calls, _, _ = self._run_full(reconcile_rc=0, no_restart=True)
        self.assertEqual(rc, 0)
        self.assertFalse(any(c[-1] == 'restart' for c in calls), calls)

    def test_restart_runs_after_update_lock_released(self):
        # The restart must run AFTER the update lock is released
        # (`finally: handle.release()`) -- the launcher refuses to spawn a
        # daemon while the lock is held. Every other `_run` call (warm, host
        # setup, reconcile) happens INSIDE the held-lock try block, so the
        # restart call recorded by `_run` is always the LAST one.
        rc, calls, _, _ = self._run_full(reconcile_rc=0)
        self.assertEqual(rc, 0)
        self.assertEqual(calls[-1][-1], 'restart', calls)

    def test_update_elapsed_includes_the_restart_step(self):
        events = []
        ticks = iter((10.0, 15.0))

        def _clock():
            events.append('clock')
            return next(ticks)

        def _run_override(cmd):
            if cmd and cmd[-1] == 'restart':
                events.append('restart')
                return 0
            return None

        with mock.patch.object(up, 'time', SimpleNamespace(monotonic=_clock)), \
             mock.patch.object(up, '_update_receipt') as receipt:
            rc, _, _, _ = self._run_full(run_override=_run_override)

        self.assertEqual(rc, 0)
        self.assertEqual(events, ['clock', 'restart', 'clock'])
        self.assertEqual(receipt.call_args.args[2], '5.0s')

    def test_update_renders_adopted_existing_runtime_as_the_settled_action(self):
        output = io.StringIO()
        with mock.patch('sys.stdout', output):
            rc, _, _, _ = self._run_full(install_operation='adopted-existing')

        self.assertEqual(rc, 0)
        self.assertIn('adopted existing daecore-9.9.9', output.getvalue())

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

            def _fake_install(
                *,
                target_version,
                runtime_root,
                pip_install=None,
                pre_activate=None,
                flip_current_symlink=None,
            ):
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

            def _fake_install(
                *,
                target_version,
                runtime_root,
                pip_install=None,
                pre_activate=None,
                flip_current_symlink=None,
            ):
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
                 mock.patch('importlib.metadata.version', return_value='9.9.8'), \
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

            def _fake_install(
                *,
                target_version,
                runtime_root,
                pip_install=None,
                pre_activate=None,
                flip_current_symlink=None,
            ):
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
                 mock.patch('importlib.metadata.version', return_value='9.9.8'), \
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
        # `update` does not refresh directly. It invokes the ONE shared
        # `daecore reconcile` verb, streamed
        # (stdout inherited, not captured -- see cmd_update's `quiet=False`).
        rc, calls, _, _ = self._run_full(reconcile_rc=0)
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-1] == 'reconcile' for c in calls), calls)
        self.assertFalse(any('refresh' in c for c in calls))

    def test_streamed_reconcile_child_keeps_update_as_the_only_final_verdict(self):
        from daecore.cli import reconcile_commands as reconcile
        from daecore.cli.update_reconcile import ReconcileRule

        child_plan = [
            ReconcileRule(
                name='schema',
                meta_key='schema_version',
                package_fp=lambda config=None: 'pkg',
                command=['refresh', '--all'],
                cost='cheap',
                order=0,
            )
        ]

        def _run_child(cmd):
            if not cmd or cmd[-1] != 'reconcile':
                return None
            held = mock.Mock()
            with mock.patch.object(reconcile, '_load_config', return_value=object()), \
                 mock.patch.object(reconcile, '_eligible_rules', return_value=()), \
                 mock.patch.object(reconcile, '_stored_fingerprints_for', return_value={}), \
                 mock.patch.object(reconcile, '_package_fingerprints', return_value={}), \
                 mock.patch.object(reconcile, 'plan_reconciliations', return_value=child_plan), \
                 mock.patch.object(reconcile, '_run_rule', return_value=0), \
                 mock.patch(
                     'daecore.daemon.filelock.acquire_held_lock',
                     return_value=held,
                 ):
                return reconcile.cmd_reconcile(Namespace(config=None, check=False))

        output = io.StringIO()
        with mock.patch.dict(
            'os.environ', {'DAECORE_CLI_PARENT_FLOW': '1'}, clear=False,
        ), mock.patch('sys.stdout', output):
            rc, _calls, _, _ = self._run_full(run_override=_run_child)

        self.assertEqual(rc, 0)
        rendered = output.getvalue()
        self.assertEqual(rendered.count('lifecycle: daecore update'), 1)
        self.assertNotIn('lifecycle: daecore reconcile', rendered)
        self.assertEqual(
            rendered.count('  Success! -- runtime updated and current'),
            1,
        )
        self.assertNotIn('resolved: Resolve update plan', rendered)
        self.assertNotIn('preflight: Acquire update lock', rendered)
        self.assertNotIn('apply: Install runtime', rendered)
        self.assertNotIn('verify: Record update currency', rendered)
        self.assertNotIn('Resolve fingerprint drift', rendered)
        self.assertNotIn('Run classifier reconciliation', rendered)
        self.assertNotIn('Verify reconciliation receipts', rendered)
        self.assertNotIn('  classifier', rendered)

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

    def test_deferred_reconcile_drift_exits_drift_but_still_installs_and_restarts(self):
        # The post-install reconcile subprocess returns exit_codes.DRIFT when it
        # defers on a held reconcile.lock: the install landed but the new runtime
        # is NOT converged, and the daemon will not auto-heal an expensive
        # rebuild. So the verb exits DRIFT (exit 3 -- "detected but not
        # fixed", distinct from a genuine reconcile FAILED at rc==1) rather than
        # false-greening it as OK. The install itself still succeeded, so the
        # currency marker is written and the daemon still restarts on the new
        # code (a pending reconcile is orthogonal to which runtime the daemon
        # runs).
        from daecore.cli import exit_codes
        rc, calls, _, _ = self._run_full(reconcile_rc=exit_codes.DRIFT)
        self.assertEqual(rc, exit_codes.DRIFT)
        self.assertTrue(any(c[-1] == 'reconcile' for c in calls), calls)
        self.assertTrue(any(c[-1] == 'restart' for c in calls), calls)
        self.assertEqual(self._marker_writes, 1)  # install currency recorded despite deferral

    def test_no_reconcile_flag_skips_reconcile_call(self):
        # --no-reconcile defers every reconciliation to a later manual
        # `daecore reconcile`; install + host templates still run.
        rc, calls, _, _ = self._run_full(reconcile_rc=1, no_reconcile=True)
        self.assertEqual(rc, 0)   # host_rc alone gates success; reconcile never ran to fail it
        self.assertFalse(any(c[-1] == 'reconcile' for c in calls), calls)
        self.assertTrue(any(c[-4:] == ['setup', '--refresh-templates', '--yes', '--force'] for c in calls), calls)

    def test_no_workspace_skips_workspace_steps(self):
        # cwd is neither a toml-configured nor a registry-absorbed workspace:
        # host-config setup still runs (global), but the reconcile step
        # (index-scoped) is skipped.
        rc, calls, _, _ = self._run_full(reconcile_rc=0, workspace=False)
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-4:] == ['setup', '--refresh-templates', '--yes', '--force'] for c in calls), calls)
        self.assertFalse(any(c[-1] == 'reconcile' for c in calls), calls)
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

    def test_update_lock_held_during_install_and_released_to_idle_after(self):
        # Ownership must cover the install window. Release keeps the inode but
        # marks it idle with a stale mtime for freshness-only readers.
        rc, _calls, lock_during, lock_idle = self._run_full(reconcile_rc=0)
        self.assertEqual(rc, 0)
        self.assertTrue(lock_during and all(lock_during))
        self.assertTrue(lock_idle)

    def test_update_lock_contention_fails_before_install(self):
        stderr = io.StringIO()
        with mock.patch(
            'daecore.daemon.auto_update.acquire_update_lock', return_value=None,
        ), mock.patch.object(up.sys, 'stderr', stderr):
            rc, calls, install_attempts, _ = self._run_full(reconcile_rc=0)

        from daecore.cli import exit_codes
        self.assertEqual(rc, exit_codes.FAILED)
        self.assertIn(
            'another daecore update is already in flight '
            '(update.lock is held); wait for it to finish',
            stderr.getvalue(),
        )
        self.assertEqual(install_attempts, [])
        self.assertEqual(calls, [])

    def test_uninstall_maintenance_refuses_before_runtime_mutation_or_daemon_stop(self):
        """The external lifecycle lease linearizes update against uninstall.

        The guarded restart is too late to protect the earlier pointer flip and
        daemon stop. A maintenance owner must therefore refuse the update after
        updater contention is settled but before any managed-runtime mutation.
        """
        from daecore.cli import exit_codes
        from daecore.daemon.lifecycle_gate import (
            LeaseAttempt,
            LifecycleMode,
            MaintenanceDecision,
        )

        plan = up.UpdatePlan(
            venv_root=Path('C:/u/pipx/venvs/daecore'),
            install_spec='daecore',
            current_version='1.0.0',
        )
        update_lock = mock.Mock()
        decision = MaintenanceDecision(
            active=True,
            mode=LifecycleMode.MAINTENANCE,
            operation='uninstall',
            retryable=True,
            reason='lifecycle maintenance/startup lease is active',
        )
        stderr = io.StringIO()
        with mock.patch.object(up, 'build_plan', return_value=plan), \
             mock.patch.object(up, 'source_tree_hash', return_value=None), \
             mock.patch.object(up, '_code_current', return_value=False), \
             mock.patch.object(up, '_build_wheel_once', return_value=None), \
             mock.patch('daecore.daemon.runtime.current_target', return_value=None), \
             mock.patch('daecore.daemon.auto_update.detect_seed_drift', return_value=None), \
             mock.patch(
                 'daecore.daemon.auto_update.poll_pypi_latest',
                 return_value=auto_update.VersionPollResult(latest_version='1.1.0'),
             ), \
             mock.patch('daecore.daemon.auto_update.acquire_update_lock',
                        return_value=update_lock), \
             mock.patch('daecore.daemon.lifecycle_gate.acquire_lifecycle_lease',
                        return_value=LeaseAttempt(lease=None, decision=decision)), \
             mock.patch('daecore.daemon.auto_update.install_side_by_side') as install, \
             mock.patch.object(up, '_stop_daemon') as stop, \
             mock.patch.object(up.sys, 'stderr', stderr):
            rc = up.cmd_update(self._args())

        self.assertEqual(rc, exit_codes.FAILED)
        install.assert_not_called()
        stop.assert_not_called()
        update_lock.release.assert_called_once_with()
        payload = json.loads(stderr.getvalue().strip())
        self.assertEqual(payload['kind'], 'daecore.lifecycle.maintenance')
        self.assertEqual(payload['mode'], 'maintenance')
        self.assertEqual(payload['operation'], 'uninstall')

    def test_clobbered_gpu_flavor_is_restored_after_install(self):
        # A dependency reinstall that pulls a plain onnxruntime over a GPU wheel
        # is detected and restored (matters on --full / a dep bump).
        rc, calls, _, _ = self._run_full(
            reconcile_rc=0, gpu_probes=('onnxruntime-directml', None),
        )
        self.assertEqual(rc, 0)
        self.assertTrue(any(
            c[-2:] == ['install', 'onnxruntime-directml']
            for c in calls), calls)
        self.assertFalse(any(
            ('--no-deps' in c or '--force-reinstall' in c)
            and 'onnxruntime-directml' in c
            for c in calls
        ), calls)

    def test_cuda_flavor_restores_the_verified_runtime_requirement(self):
        rc, calls, _, _ = self._run_full(
            reconcile_rc=0, gpu_probes=('onnxruntime-gpu', None),
        )
        self.assertEqual(rc, 0)
        self.assertTrue(any(
            c[-2:] == [
                'install',
                'onnxruntime-gpu[cuda,cudnn]==1.24.4',
            ]
            for c in calls
        ), calls)

    def test_surviving_gpu_flavor_is_not_reinstalled(self):
        rc, calls, _, _ = self._run_full(
            reconcile_rc=0, gpu_probes=('onnxruntime-directml', 'onnxruntime-directml'),
        )
        self.assertEqual(rc, 0)
        self.assertFalse(any('onnxruntime-directml' in c for c in calls))

    def test_host_step_renders_setup_not_install_bootstrap(self):
        # The host-config step must pass exact ownership-derived hosts with
        # `--yes` (templates
        # only) — NOT the 5-verb `install` bootstrap that warms models + runs a
        # full re-embed. The latter was the 7m45s "host templates" regression.
        rc, calls, _, _ = self._run_full(reconcile_rc=0)
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-4:] == ['setup', '--refresh-templates', '--yes', '--force'] for c in calls), calls)
        self.assertFalse(any(len(c) == 2 and c[1] == 'install' for c in calls), calls)

    def test_up_to_date_short_circuits_before_daemon_stop(self):
        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_code_current', return_value=True), \
             mock.patch.object(up, '_templates_current', return_value=True), \
             mock.patch.object(up, '_reconcile_pending', return_value=False), \
             mock.patch.object(up, '_stop_daemon') as stop, \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args())
        self.assertEqual(rc, 0)
        stop.assert_not_called()   # nothing stale -> never even stop the daemon
        run.assert_not_called()    # ...nor reinstall

    def test_bare_published_same_version_is_a_true_noop(self):
        from daecore.daemon import auto_update as au

        plan = up.UpdatePlan(
            venv_root=Path('C:/u/pipx/venvs/daecore'),
            install_spec='daecore',
            current_version='1.2.3',
        )
        active = Path('C:/u/.daecore/runtime/daecore-1.2.3')
        out = io.StringIO()
        with mock.patch.object(up, 'build_plan', return_value=plan), \
             mock.patch('daecore.daemon.runtime.current_target', return_value=active), \
             mock.patch.object(
                 au,
                 'poll_pypi_latest',
                 return_value=au.VersionPollResult(latest_version='1.2.3'),
             ) as poll, \
             mock.patch.object(up, '_installed_version', return_value='1.2.3'), \
             mock.patch.object(up, '_templates_current', return_value=True), \
             mock.patch.object(au, 'detect_seed_drift', return_value=None), \
             mock.patch.object(au, 'acquire_update_lock') as update_lock, \
             mock.patch.object(au, 'install_side_by_side') as install, \
             mock.patch.object(up, '_stop_daemon') as stop, \
             mock.patch.object(up, '_run') as run, \
             mock.patch.object(up.sys, 'stdout', out):
            rc = up.cmd_update(self._args())

        self.assertEqual(rc, 0)
        self.assertIn('all up to date', out.getvalue())
        poll.assert_called_once_with()
        update_lock.assert_not_called()
        install.assert_not_called()
        stop.assert_not_called()
        run.assert_not_called()

    def test_check_mode_reports_up_to_date(self):
        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_code_current', return_value=True), \
             mock.patch.object(up, '_templates_current', return_value=True), \
             mock.patch.object(up, '_reconcile_pending', return_value=False), \
             mock.patch.object(up, '_stop_daemon') as stop, \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args(check=True))
        self.assertEqual(rc, 0)
        stop.assert_not_called()
        run.assert_not_called()

    def test_check_mode_reports_stale_host_configs_not_update_available(self):
        # Code current + stale host templates: `--check` surfaces its own
        # finding — never the false 'update available' that standing template
        # drift used to produce forever.
        import contextlib
        import io
        buf = io.StringIO()
        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_code_current', return_value=True), \
             mock.patch.object(up, '_templates_current', return_value=False), \
             mock.patch.object(up, '_reconcile_pending', return_value=False), \
             mock.patch.object(up, '_stop_daemon') as stop, \
             mock.patch.object(up, '_run') as run, \
             contextlib.redirect_stdout(buf):
            rc = up.cmd_update(self._args(check=True))
        from daecore.cli import exit_codes
        # Stale host templates ARE pending work — `--check` exits DRIFT (not the
        # false OK it used to return regardless of what it found).
        self.assertEqual(rc, exit_codes.DRIFT)
        stop.assert_not_called()
        run.assert_not_called()
        self.assertIn('host configs stale', buf.getvalue())
        self.assertIn('! host configs stale', buf.getvalue())
        self.assertNotIn('update available', buf.getvalue())

    def test_check_mode_newer_seed_reports_drift_and_update_available(self):
        # An external `pipx upgrade` changed the seed behind the pointer: the
        # marker-based currency check cannot see it, so seed drift overrides
        # code currency and --check names both the drift and the fix.
        import contextlib
        import io

        from daecore.daemon import auto_update as au
        buf = io.StringIO()
        drift = au.SeedDrift(seed_version='2.0.0', active_version='1.0.0')
        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_code_current', return_value=True), \
             mock.patch.object(au, 'detect_seed_drift', return_value=drift), \
             mock.patch.object(up, '_templates_current', return_value=True), \
             mock.patch.object(up, '_reconcile_pending', return_value=False), \
             mock.patch.object(up, '_stop_daemon') as stop, \
             mock.patch.object(up, '_run') as run, \
             contextlib.redirect_stdout(buf):
            rc = up.cmd_update(self._args(check=True))
        from daecore.cli import exit_codes
        # Seed drift IS pending work — `--check` exits DRIFT (the test's own name
        # says "reports_drift"); the styled path used to false-green it as OK.
        self.assertEqual(rc, exit_codes.DRIFT)
        stop.assert_not_called()
        run.assert_not_called()
        out = buf.getvalue()
        self.assertIn('seed drift', out)
        self.assertIn('2.0.0', out)
        self.assertIn('update available', out)
        self.assertNotIn('already up to date', out)

    def test_bare_published_update_refuses_cross_major(self):
        # One major policy, shared with auto-update and the doctor check: a
        # bare run never crosses majors on its own — breaking changes need an
        # informed, explicit `--source daecore==X`.
        import contextlib
        import io

        from daecore.cli import exit_codes
        from daecore.daemon import auto_update as au
        from daecore.daemon.auto_update import VersionPollResult
        buf = io.StringIO()
        plan = up.UpdatePlan(
            venv_root=Path('C:/u/pipx/venvs/daecore'),
            install_spec='daecore', current_version='1.0.0',
        )
        with mock.patch.object(up, 'build_plan', return_value=plan), \
             mock.patch.object(up, '_venv_root', return_value=plan.venv_root), \
             mock.patch.object(up, '_code_current', return_value=False), \
             mock.patch.object(au, 'poll_pypi_latest',
                               return_value=VersionPollResult(latest_version='2.0.0')), \
             mock.patch.object(up, '_stop_daemon') as stop, \
             mock.patch.object(up, '_run') as run, \
             contextlib.redirect_stdout(buf):
            rc = up.cmd_update(self._args())
        self.assertEqual(rc, exit_codes.FAILED)
        stop.assert_not_called()   # refused before any mutation
        run.assert_not_called()
        out = buf.getvalue()
        self.assertIn('breaking-version release', out)
        self.assertIn('--source daecore==2.0.0', out)

    def test_newer_cross_major_pipx_seed_does_not_bypass_runtime_policy(self):
        """The entry stub reports seed drift after re-execing into runtime/current.

        An external pipx upgrade may already carry the new major in the seed,
        but the bare managed updater must still compare against the active
        runtime and refuse before acquiring either mutation lock.
        """
        import contextlib
        import io

        from daecore.cli import exit_codes
        from daecore.daemon import auto_update as au
        from daecore.daemon.auto_update import VersionPollResult

        buf = io.StringIO()
        plan = up.UpdatePlan(
            venv_root=Path('C:/u/pipx/venvs/daecore'),
            install_spec='daecore',
            current_version='1.9.0',
        )
        drift = au.SeedDrift(seed_version='2.0.0', active_version='1.9.0')
        with mock.patch.object(up, 'build_plan', return_value=plan), \
             mock.patch('daecore.daemon.runtime.current_target',
                        return_value=Path('C:/u/.daecore/runtime/daecore-1.9.0')), \
             mock.patch.object(up, 'source_tree_hash', return_value=None), \
             mock.patch.object(up, '_code_current', return_value=False), \
             mock.patch.object(up, '_published_code_current', return_value=False), \
             mock.patch.object(au, 'detect_seed_drift', return_value=drift), \
             mock.patch.object(
                 au,
                 'poll_pypi_latest',
                 return_value=VersionPollResult(latest_version='2.0.0'),
             ), \
             mock.patch.object(au, 'acquire_update_lock') as update_lock, \
             mock.patch.object(au, 'install_side_by_side') as install, \
             mock.patch.object(up, '_stop_daemon') as stop, \
             contextlib.redirect_stdout(buf):
            rc = up.cmd_update(self._args())

        self.assertEqual(rc, exit_codes.FAILED)
        update_lock.assert_not_called()
        install.assert_not_called()
        stop.assert_not_called()
        out = buf.getvalue()
        self.assertIn('breaking-version release', out)
        self.assertIn('installed 1.9.0', out)
        self.assertIn('--source daecore==2.0.0', out)

    def test_bare_published_update_refuses_when_current_version_unknown(self):
        # Fail closed: an unreadable installed version (corrupted dist-info on
        # an already-degraded install) means the same-major relationship cannot
        # be verified, so the bare run must refuse rather than risk a silent
        # cross-major jump. The pinned `--source daecore==X` lane stays open.
        import contextlib
        import io

        from daecore.cli import exit_codes
        from daecore.daemon import auto_update as au
        from daecore.daemon.auto_update import VersionPollResult
        buf = io.StringIO()
        plan = up.UpdatePlan(
            venv_root=Path('C:/u/pipx/venvs/daecore'),
            install_spec='daecore', current_version=None,
        )
        with mock.patch.object(up, 'build_plan', return_value=plan), \
             mock.patch.object(up, '_venv_root', return_value=plan.venv_root), \
             mock.patch.object(up, '_code_current', return_value=False), \
             mock.patch.object(au, 'poll_pypi_latest',
                               return_value=VersionPollResult(latest_version='2.0.0')), \
             mock.patch.object(up, '_stop_daemon') as stop, \
             mock.patch.object(up, '_run') as run, \
             contextlib.redirect_stdout(buf):
            rc = up.cmd_update(self._args())
        self.assertEqual(rc, exit_codes.FAILED)
        stop.assert_not_called()   # refused before any mutation
        run.assert_not_called()
        out = buf.getvalue()
        self.assertIn('update policy', out)
        self.assertIn('--source daecore==2.0.0', out)

    def test_check_mode_trailing_seed_is_steady_state_up_to_date(self):
        # After any managed update the runtime is ahead of the pipx seed for
        # the install's lifetime (the updater never touches the seed venv).
        # That must read as up to date — never a permanent drift notice with
        # a fix that cannot converge it. Drives the REAL detection path: a
        # fake seed venv older than the active version.
        import contextlib
        import io
        import os as _os
        import tempfile

        from daecore.daemon import auto_update as au
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            seed = Path(tmp) / 'seed'
            (seed / 'Lib' / 'site-packages' / 'daecore-0.9.0.dist-info').mkdir(parents=True)
            with mock.patch.dict(_os.environ, {au.SEED_ENV_VAR: str(seed)}), \
                 mock.patch.object(au, '_current_package_version', return_value='1.0.0'), \
                 mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(up, '_code_current', return_value=True), \
                 mock.patch.object(up, '_templates_current', return_value=True), \
                 mock.patch.object(up, '_reconcile_pending', return_value=False), \
                 mock.patch.object(up, '_stop_daemon') as stop, \
                 mock.patch.object(up, '_run') as run, \
                 contextlib.redirect_stdout(buf):
                rc = up.cmd_update(self._args(check=True))
        self.assertEqual(rc, 0)
        stop.assert_not_called()
        run.assert_not_called()
        out = buf.getvalue()
        self.assertNotIn('seed drift', out)
        self.assertIn('already up to date', out)

    def test_stale_templates_with_current_code_refresh_without_reinstall(self):
        # Code current + stale host templates: refresh them through `setup`
        # directly. Reinstalling identical code never fixed a template — it
        # only produced the perpetual-reinstall loop this pins against.
        calls = []

        def _record(cmd, **_kw):
            calls.append(cmd)
            return 0

        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_code_current', return_value=True), \
             mock.patch.object(up, '_templates_current', return_value=False), \
             mock.patch.object(up, '_reconcile_pending', return_value=False), \
             mock.patch.object(up, '_stop_daemon') as stop, \
             mock.patch.object(up, '_run', side_effect=_record):
            rc = up.cmd_update(self._args())
        self.assertEqual(rc, 0)
        stop.assert_not_called()
        self.assertTrue(any(c[-4:] == ['setup', '--refresh-templates', '--yes', '--force'] for c in calls), calls)
        self.assertEqual(len(calls), 1, calls)   # the setup refresh only — no install pipeline

    def test_stale_template_refresh_failure_exits_nonzero(self):
        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_code_current', return_value=True), \
             mock.patch.object(up, '_templates_current', return_value=False), \
             mock.patch.object(up, '_reconcile_pending', return_value=False), \
             mock.patch.object(up, '_stop_daemon'), \
             mock.patch.object(up, '_run', return_value=9):
            rc = up.cmd_update(self._args())
        self.assertNotEqual(rc, 0)

    def test_template_probe_uses_cwd_fallback_without_workspace(self):
        # Host templates are global — with no workspace toml the probe still
        # runs, with cwd as its working directory (`setup --check` needs none).
        probed = []

        def capture(exe, cwd):
            probed.append(cwd)
            return True

        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_code_current', return_value=True), \
             mock.patch.object(up, '_templates_current', side_effect=capture), \
             mock.patch.object(up, '_reconcile_pending', return_value=False), \
             mock.patch.object(up, '_stop_daemon'), \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args())
        self.assertEqual(rc, 0)
        run.assert_not_called()
        self.assertEqual(len(probed), 1)
        self.assertIsNotNone(probed[0])

    def test_noop_reconcile_plan_skips_the_nested_reconcile_screen(self):
        # Post-install: when the NEW runtime's `reconcile --check` plans
        # nothing, the reconcile subprocess must not stream at all — no
        # 'daecore reconcile / nothing to reconcile' screen nested inside the
        # update output (conditional steps render only when they run).
        rc, calls, _, _ = self._run_full(plan_empty=True)
        self.assertEqual(rc, 0)
        self.assertFalse(any(c and c[-1] == 'reconcile' for c in calls), calls)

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
                 mock.patch.object(up, '_code_current', return_value=True), \
                 mock.patch.object(up, '_templates_current', return_value=True), \
                 mock.patch.object(up, '_reconcile_pending', return_value=True), \
                 mock.patch.object(up, '_stop_daemon') as stop, \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', side_effect=_record):
                rc = up.cmd_update(self._args())
        self.assertEqual(rc, 0)
        stop.assert_not_called()                                     # no daemon stop / install
        self.assertTrue(any(c[-1] == 'reconcile' for c in calls), calls)             # reconcile ran
        self.assertFalse(any('install' in c or 'runpip' in c for c in calls), calls)  # no reinstall

    def test_reconcile_pending_current_code_deferred_exits_drift(self):
        # Same code-current + reconcile-pending path as above, but the reconcile
        # DEFERS (exit_codes.DRIFT -- another holder has reconcile.lock) instead
        # of completing. Code and host are current, but the workspace is NOT
        # converged and the daemon won't auto-heal it, so the verb exits DRIFT
        # (an owed action) rather than false-greening it as OK.
        from daecore.cli import exit_codes
        calls = []

        def _record(cmd, **_kw):
            calls.append(cmd)
            return exit_codes.DRIFT if cmd and cmd[-1] == 'reconcile' else 0

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ws = Path(tmp)
            (ws / 'daecore.toml').write_text('', encoding='utf-8')
            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(up, '_code_current', return_value=True), \
                 mock.patch.object(up, '_templates_current', return_value=True), \
                 mock.patch.object(up, '_reconcile_pending', return_value=True), \
                 mock.patch.object(up, '_stop_daemon') as stop, \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', side_effect=_record):
                rc = up.cmd_update(self._args())
        self.assertEqual(rc, exit_codes.DRIFT)
        stop.assert_not_called()
        self.assertTrue(any(c[-1] == 'reconcile' for c in calls), calls)

    def test_no_reconcile_flag_suppresses_pending_reconcile_autorun(self):
        # --no-reconcile: an otherwise up-to-date install does NOT auto-run a
        # pending reconcile; the probe is suppressed and it collapses to a plain
        # "up to date" with nothing run.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ws = Path(tmp)
            (ws / 'daecore.toml').write_text('', encoding='utf-8')
            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(up, '_code_current', return_value=True), \
                 mock.patch.object(up, '_templates_current', return_value=True), \
                 mock.patch.object(up, '_reconcile_pending', return_value=True) as rp, \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run') as run:
                rc = up.cmd_update(self._args(no_reconcile=True))
        self.assertEqual(rc, 0)
        run.assert_not_called()   # nothing run under --no-reconcile
        rp.assert_not_called()    # probe suppressed when --no-reconcile

    def test_setup_failure_blocks_success_and_marker(self):
        # A failed managed setup for the exact owned-host plan must make the update exit nonzero
        # and NOT write the no-op marker — otherwise the next run would
        # short-circuit over stale host wiring.
        rc, _calls, _, _ = self._run_full(
            reconcile_rc=0,
            run_override=lambda cmd: 9 if 'setup' in cmd else None,
        )
        self.assertNotEqual(rc, 0)   # setup failure -> nonzero exit
        self.assertEqual(self._marker_writes, 0)  # ...and NO marker over a failed setup


class RuntimeGcRelayScopeTests(unittest.TestCase):
    """`_gc_runtimes` (the keep-2 side-by-side runtime sweep) must never
    reach `<home>/relay/` -- the stable, GC-immune relay copy host MCP
    configs point at (`daecore.paths.relay_script_path`) lives as a SIBLING
    of `runtime/`, never nested inside it, so a runtime-dir sweep can never
    delete it. `_gc_runtimes` only globs `runtime_root.glob('daecore-*')`,
    so this is a confirmation of already-safe behavior, not a fix."""

    def test_gc_runtimes_does_not_touch_sibling_relay_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            runtime_root = home / 'runtime'
            relay_dir = home / 'relay'
            relay_dir.mkdir(parents=True)
            relay_file = relay_dir / 'mcp_relay.py'
            relay_file.write_text('# stable relay\n', encoding='utf-8')
            stale = runtime_root / 'daecore-0.1.0'
            stale.mkdir(parents=True)
            current = runtime_root / 'daecore-0.2.0'
            current.mkdir(parents=True)

            locked = up._gc_runtimes(runtime_root, keep={current})

            self.assertEqual(locked, [])
            self.assertFalse(stale.exists())        # swept
            self.assertTrue(current.exists())        # kept
            self.assertTrue(relay_file.is_file())    # untouched sibling
            self.assertEqual(relay_file.read_text(encoding='utf-8'), '# stable relay\n')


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
        self.assertIsNone(up.source_tree_hash('daecore'))  # not a local tree

    def test_source_hash_stable_then_content_and_rename_sensitive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'src' / 'daecore').mkdir(parents=True)
            leaf = root / 'src' / 'daecore' / 'a.py'
            leaf.write_text('x = 1\n', encoding='utf-8')
            (root / 'pyproject.toml').write_text('[project]\n', encoding='utf-8')
            h1 = up.source_tree_hash(str(root))
            self.assertEqual(h1, up.source_tree_hash(str(root)))      # deterministic
            leaf.write_text('x = 2\n', encoding='utf-8')
            self.assertNotEqual(h1, up.source_tree_hash(str(root)))   # content folded in
            leaf.write_text('x = 1\n', encoding='utf-8')
            restored = up.source_tree_hash(str(root))
            self.assertEqual(h1, restored)
            leaf.rename(root / 'src' / 'daecore' / 'b.py')
            self.assertNotEqual(restored, up.source_tree_hash(str(root)))  # path folded in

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
            before = up.source_tree_hash(str(root))
            tpl.write_text('v2\n', encoding='utf-8')   # data-only edit, no *.py change
            self.assertNotEqual(before, up.source_tree_hash(str(root)))


class CodeCurrencyTests(unittest.TestCase):
    def _marker(self, current_rt, **over):
        m = {'source_hash': 'HASH', 'runtime_target': str(current_rt)}
        m.update(over)
        return m

    def test_published_spec_never_current(self):
        self.assertFalse(up._code_current(None, Path('C:/rt/daecore-1')))

    def test_matching_managed_published_runtime_is_current(self):
        rt = Path('C:/rt/daecore-1.2.3')
        with mock.patch.object(up, '_installed_version', return_value='1.2.3'):
            self.assertTrue(up._published_code_current('1.2.3', rt))

    def test_published_currency_requires_a_managed_runtime(self):
        with mock.patch.object(up, '_installed_version') as installed:
            self.assertFalse(up._published_code_current('1.2.3', None))
        installed.assert_not_called()

    def test_published_currency_rejects_version_or_target_identity_mismatch(self):
        with mock.patch.object(up, '_installed_version', return_value='1.2.2'):
            self.assertFalse(
                up._published_code_current(
                    '1.2.3', Path('C:/rt/daecore-1.2.3'),
                )
            )
        with mock.patch.object(up, '_installed_version', return_value='1.2.3'):
            self.assertFalse(
                up._published_code_current(
                    '1.2.3', Path('C:/rt/daecore-1.2.3+srcdeadbeef'),
                )
            )

    def test_hash_mismatch_not_current(self):
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(up, '_read_update_marker',
                               return_value=self._marker(rt, source_hash='OTHER')):
            self.assertFalse(up._code_current('HASH', rt))

    def test_marker_from_other_runtime_not_current(self):
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(
            up, '_read_update_marker',
            return_value={'source_hash': 'HASH', 'runtime_target': 'C:/some/other/runtime'},
        ):
            self.assertFalse(up._code_current('HASH', rt))

    def test_matching_marker_is_current(self):
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(up, '_read_update_marker', return_value=self._marker(rt)):
            self.assertTrue(up._code_current('HASH', rt))

    def test_currency_is_code_only_and_never_probes_templates(self):
        # Stale templates / pending reconciles are not code staleness — each
        # converges through its own verb in cmd_update. Folding them into
        # currency made every run reinstall identical code without fixing what
        # was actually stale (the perpetual-reinstall loop).
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(up, '_read_update_marker', return_value=self._marker(rt)), \
             mock.patch.object(up, '_templates_current') as probe:
            self.assertTrue(up._code_current('HASH', rt))
        probe.assert_not_called()


class GlobalOnlyTemplateStalenessTests(unittest.TestCase):
    """Stale host templates in a global-only install (no workspace toml) must
    still be refreshed — through `setup`, never a reinstall. The --check and
    cwd-fallback halves of this contract are pinned in CmdUpdateFlowTests."""

    def test_host_config_step_runs_without_workspace_in_cmd_update(self):
        # cmd_update must converge the exact owned-host plan even without a workspace
        # toml, so stale host files are refreshed in global-only installs.
        # Reuse CmdUpdateFlowTests._run_full with workspace=False.
        helper = CmdUpdateFlowTests()
        rc, calls, _, _ = helper._run_full(reconcile_rc=0, workspace=False)
        self.assertEqual(rc, 0)
        self.assertTrue(
            any(c[-4:] == ['setup', '--refresh-templates', '--yes', '--force'] for c in calls),
            f'setup not called in global-only update; calls={calls}',
        )


if __name__ == '__main__':
    unittest.main()
