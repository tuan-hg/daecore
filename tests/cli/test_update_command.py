"""`daecore update` — plan building, side-by-side install orchestration, and
schema-aware currency."""
from __future__ import annotations

import contextlib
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
from daecore.daemon import update

pytestmark = pytest.mark.usefixtures("runtime_replacement_authority")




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
        self._accelerator_mode_patch = mock.patch(
            'daecore.inference.accelerator.detect_runtime_mode',
            return_value='cpu',
        )
        self._accelerator_verify_patch = mock.patch(
            'daecore.inference.accelerator.verify_runtime_provider',
            return_value=(True, ''),
        )
        self._runtime_validation_patch = mock.patch(
            'daecore.daemon.update.validate_runtime_candidate',
        )
        self._published_poll_patch = mock.patch(
            'daecore.daemon.update.poll_pypi_latest',
            return_value=update.VersionPollResult(latest_version='1.0.0'),
        )
        self._published_currency_patch = mock.patch.object(
            up, '_published_code_current', return_value=True,
        )
        launcher_status = update.SeedLauncherStatus(
            launcher_executable=None,
            seed_venv=None,
            entry_path=None,
            protocol_version=None,
            expected_protocol=2,
            wrapper_current=False,
            current=False,
            detail='no launcher in unit test',
        )
        self._launcher_inspect_patch = mock.patch(
            'daecore.daemon.update.inspect_seed_launcher',
            return_value=launcher_status,
        )
        self._accelerator_mode_patch.start()
        self._accelerator_verify_patch.start()
        self._runtime_validation_patch.start()
        self._published_poll_patch.start()
        self._published_currency_patch.start()
        self._launcher_inspect_patch.start()
        self.addCleanup(self._accelerator_mode_patch.stop)
        self.addCleanup(self._accelerator_verify_patch.stop)
        self.addCleanup(self._runtime_validation_patch.stop)
        self.addCleanup(self._published_poll_patch.stop)
        self.addCleanup(self._published_currency_patch.stop)
        self.addCleanup(self._launcher_inspect_patch.stop)

    def _args(self, **kw):
        base = {'source': None, 'check': False, 'full': False}
        base.update(kw)
        return Namespace(**base)

    def _run_full(self, *, remaining_rules=(), post_remaining_rules=(), workspace=True,
                  registry_label=None, runtime_mode='cpu', no_restart=False,
                  runtime_mode_error=None,
                  provider_results=((True, ''), (True, '')), run_override=None,
                  install_operation='installed', accelerator=None,
                  current_runtime_name=None, occupied_target_name=None,
                  latest_version='9.9.9', active_version='9.9.8'):
        """Drive the side-by-side update flow with the install seam
        (`update.install_side_by_side`) mocked wholesale — these tests
        exercise `cmd_update`'s ORCHESTRATION (warm/host-config/reconcile-
        detection/restart ordering, the update lock, GPU-flavor carry-over,
        marker currency), not the real venv-creation/flip machinery — see
        test_update_side_by_side_integration.py for that.

        `remaining_rules` is what the NEW runtime's plan-only reconcile probe
        (`_remaining_reconcile_rules`) reports post-install: `()`/`[]` =
        provably nothing planned; a non-empty list = those rules are still
        owed and their public owners run before success; None = the probe
        itself failed and update fails closed.

        `run_override(cmd) -> int | None` lets a caller override a specific
        `_run` call's exit code (e.g. to fail the setup step specifically);
        returning None falls back to the default success for that call.

        `workspace` writes a daecore.toml into the fake cwd; `registry_label`
        is what the global registry reports for that cwd — the zero-config
        absorbed-workspace case is `workspace=False, registry_label='...'`."""
        calls: list[list[str]] = []
        lock_present_during_install: list[bool] = []
        lock_present_during_commands: list[tuple[tuple[str, ...], bool]] = []
        lifecycle_lease = mock.Mock()
        remaining = (
            list(remaining_rules) if remaining_rules is not None else None
        )
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            lock = ws / 'update.lock'
            runtime_root = ws / 'runtime'
            new_venv = runtime_root / 'daecore-9.9.9'
            current_runtime = (
                runtime_root / current_runtime_name
                if current_runtime_name is not None
                else None
            )
            promoted_target = [current_runtime]
            if occupied_target_name is not None:
                (runtime_root / occupied_target_name).mkdir(parents=True)
            if workspace:
                (ws / 'daecore.toml').write_text('', encoding='utf-8')

            def _record(cmd, **_kw):
                calls.append(cmd)
                contender = update.acquire_update_lock(lock)
                lock_present_during_commands.append((tuple(cmd), contender is None))
                if contender is not None:
                    contender.release()
                if run_override is not None:
                    overridden = run_override(cmd)
                    if overridden is not None:
                        return overridden
                return 0

            install_versions: list[str] = []
            # What pip would actually be asked to resolve. The directory name
            # may carry a `+cuda` flavor suffix; the requirement must not —
            # a PEP 440 local version resolves nowhere on PyPI. Capturing
            # only `target_version` let an unresolvable requirement look fine.
            install_requirements: list[str] = []

            def _fake_install(
                *,
                target_version,
                runtime_root,
                requirement_version=None,
                pip_install=None,
                pre_activate=None,
                flip_current_symlink=None,
            ):
                install_versions.append(target_version)
                install_requirements.append(
                    requirement_version
                    if requirement_version is not None
                    else target_version
                )
                # A persistent idle file exists outside updates, so existence
                # is not proof of ownership. A second OS-lock acquisition must
                # contend during the actual install window.
                contender = update.acquire_update_lock(lock)
                lock_present_during_install.append(contender is None)
                if contender is not None:
                    contender.release()
                if pre_activate is not None:
                    pre_activate(new_venv)
                promoted_target[0] = new_venv
                return update.InstallOutcome(
                    status='installed',
                    target_dir=new_venv,
                    operation=install_operation,
                )

            # ExitStack keeps this heavily patched orchestration seam below
            # CPython's static block limit and restores every patch even when
            # another test calls the helper outside unittest's lifecycle.
            with contextlib.ExitStack() as patches:
                patches.enter_context(mock.patch(
                    'daecore.inference.accelerator.verify_runtime_provider',
                    side_effect=list(provider_results),
                ))
                patches.enter_context(mock.patch.object(
                    up, '_templates_current', return_value=True,
                ))
                patches.enter_context(mock.patch.object(
                    up, '_refresh_stable_launcher', return_value=None,
                ))
                patches.enter_context(mock.patch.object(
                    up, '_published_code_current', return_value=False,
                ))
                patches.enter_context(mock.patch(
                    'daecore.daemon.update.default_runtime_root',
                    return_value=runtime_root,
                ))
                patches.enter_context(mock.patch.object(
                    up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore'),
                ))
                patches.enter_context(mock.patch(
                    'daecore.daemon.runtime.current_target',
                    side_effect=lambda: promoted_target[0],
                ))
                patches.enter_context(mock.patch(
                    'daecore.daemon.runtime.health',
                    side_effect=lambda: SimpleNamespace(
                        current_target=promoted_target[0],
                        rollback_target=None,
                    ),
                ))
                patches.enter_context(mock.patch(
                    'daecore.daemon.update.install_side_by_side',
                    side_effect=_fake_install,
                ))
                patches.enter_context(mock.patch.object(
                    up, '_build_wheel_once', return_value=None,
                ))
                patches.enter_context(mock.patch(
                    'daecore.daemon.update.poll_pypi_latest',
                    return_value=update.VersionPollResult(latest_version=latest_version),
                ))
                patches.enter_context(mock.patch.object(
                    up, '_stop_daemon', return_value=True,
                ))
                patches.enter_context(mock.patch.object(
                    up, '_update_lock_path', return_value=lock,
                ))
                patches.enter_context(mock.patch(
                    'daecore.inference.accelerator.detect_runtime_mode',
                    return_value=runtime_mode,
                    side_effect=runtime_mode_error,
                ))
                patches.enter_context(mock.patch(
                    'daecore.daemon.update.validate_runtime_candidate',
                ))
                patches.enter_context(mock.patch.object(
                    up,
                    '_installed_version',
                    side_effect=lambda path: (
                        latest_version if Path(path) == new_venv else active_version
                    ),
                ))
                marker_mock = patches.enter_context(mock.patch(
                    'daecore.daemon.update.write_update_state',
                ))
                probe_values = (
                    [remaining, list(post_remaining_rules)]
                    if remaining
                    else [remaining]
                )
                probe_mock = patches.enter_context(mock.patch.object(
                    up, '_remaining_reconcile_rules', side_effect=probe_values,
                ))
                patches.enter_context(mock.patch.object(
                    up, '_cwd_workspace_label', return_value=registry_label,
                ))
                patches.enter_context(mock.patch.object(
                    up, '_gc_runtimes', return_value=[],
                ))
                patches.enter_context(mock.patch(
                    'daecore.daemon.lifecycle_gate.acquire_lifecycle_lease',
                    return_value=SimpleNamespace(
                        lease=lifecycle_lease,
                        decision=None,
                    ),
                ))
                patches.enter_context(mock.patch.object(
                    up.Path, 'cwd', return_value=ws,
                ))
                patches.enter_context(mock.patch.object(
                    up, '_run', side_effect=_record,
                ))
                rc = up.cmd_update(
                    self._args(no_restart=no_restart, accelerator=accelerator),
                )
                # Whether the install-currency marker was persisted this run.
                self._marker_writes = marker_mock.call_count
                # Whether (and how often) the plan-only reconcile probe ran.
                self._reconcile_probes = probe_mock.call_count
                # Target version(s) the install seam was asked to provision.
                self._install_versions = list(install_versions)
                # ...and what pip was asked to resolve for each.
                self._install_requirements = list(install_requirements)
                self._lock_present_during_commands = lock_present_during_commands
            lock_idle_after = False
            if lock.exists():
                payload = json.loads(lock.read_text(encoding='utf-8'))
                lock_idle_after = (
                    payload == {'pid': None, 'state': 'idle'}
                    and time.time() - lock.stat().st_mtime > 600
                )
        return rc, calls, lock_present_during_install, lock_idle_after

    def test_explicit_accelerator_forces_flavored_rebuild(self):
        # `--accelerator cuda` on a CPU-flavored runtime must install even
        # when a plain update would no-op, land in a flavor-suffixed runtime
        # dir (the active dir can never be rebuilt in place), and install the
        # version-pinned coherent base+overlay pair. Mixed versions share one
        # import namespace and make the realized native runtime install-order
        # dependent.
        rc, calls, _, _ = self._run_full(
            accelerator='cuda',
            provider_results=(
                (False, 'CPU only'),
                (False, 'candidate still CPU only'),
                (True, ''),
            ),
        )

        self.assertEqual(rc, 0)
        self.assertEqual(self._install_versions, ['9.9.9+cuda'])
        # ...but pip is asked for the PUBLISHED version. The flavor suffix
        # names a directory; `daecore==9.9.9+cuda` is a local version that
        # exists on no index, so the published lane could never install.
        self.assertEqual(self._install_requirements, ['9.9.9'])
        pip_targets = [c[-1] for c in calls]
        self.assertIn('onnxruntime==1.24.4', pip_targets)
        self.assertIn('onnxruntime-gpu[cuda,cudnn]==1.24.4', pip_targets)
        self.assertLess(
            pip_targets.index('onnxruntime==1.24.4'),
            pip_targets.index('onnxruntime-gpu[cuda,cudnn]==1.24.4'),
            'the base wheel must install before the overlay so the overlay wins',
        )

    def test_matching_accelerator_does_not_suffix_the_target(self):
        # cuda requested while the runtime already serves cuda: nothing is
        # pending, so the target dir stays unsuffixed and no ONNX packages
        # are reinstalled into the candidate.
        rc, calls, _, _ = self._run_full(
            accelerator='cuda',
            runtime_mode='cuda',
            provider_results=((True, ''), (True, '')),
        )

        self.assertEqual(rc, 0)
        self.assertEqual(self._install_versions, ['9.9.9'])
        self.assertNotIn('onnxruntime==1.24.4', [c[-1] for c in calls])

    def test_explicit_update_may_cross_a_breaking_version(self):
        rc, _calls, _, _ = self._run_full(
            latest_version='10.0.0',
            active_version='9.9.9',
        )

        self.assertEqual(rc, 0)
        self.assertEqual(self._install_versions, ['10.0.0'])
        self.assertEqual(self._install_requirements, ['10.0.0'])

    def test_matching_provider_with_wrong_runtime_contract_is_rebuilt(self):
        rc, _calls, _, _ = self._run_full(
            accelerator='dml',
            runtime_mode='dml',
            provider_results=((False, 'wrong runtime version'), (True, '')),
            current_runtime_name='daecore-9.9.9',
        )

        self.assertEqual(rc, 0)
        self.assertEqual(self._install_versions, ['9.9.9+dml'])

    def test_explicit_accelerator_repairs_an_unprobeable_active_runtime(self):
        rc, _calls, _, _ = self._run_full(
            accelerator='dml',
            runtime_mode_error=RuntimeError('onnxruntime cannot import'),
            provider_results=(
                (False, 'onnxruntime cannot import'),
                (False, 'candidate is not ready'),
                (True, ''),
            ),
        )

        self.assertEqual(rc, 0)
        self.assertEqual(self._install_versions, ['9.9.9+dml'])

    def test_broken_active_flavor_rebuilds_into_a_fresh_sibling(self):
        with mock.patch.object(up.time, 'time_ns', return_value=0x1234):
            rc, _calls, _, _ = self._run_full(
                accelerator='dml',
                runtime_mode='dml',
                provider_results=((False, 'wrong runtime version'), (True, '')),
                current_runtime_name='daecore-9.9.9+dml',
            )

        self.assertEqual(rc, 0)
        self.assertEqual(self._install_versions, ['9.9.9+dml.repair1234'])

    def test_stale_inactive_flavor_rebuilds_into_a_fresh_sibling(self):
        with mock.patch.object(up.time, 'time_ns', return_value=0x1234):
            rc, _calls, _, _ = self._run_full(
                accelerator='dml',
                provider_results=((False, 'wrong runtime version'), (True, '')),
                current_runtime_name='daecore-9.9.8',
                occupied_target_name='daecore-9.9.9+dml',
            )

        self.assertEqual(rc, 0)
        self.assertEqual(self._install_versions, ['9.9.9+dml.repair1234'])

    def test_update_restarts_daemon_on_success(self):
        # Default: after a successful install+reconcile the daemon is restarted
        # on the new code (a `<daecore> restart` subprocess), so the new surface
        # is live without a manual `daecore restart`.
        rc, calls, _, _ = self._run_full()
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-1] == 'restart' for c in calls), calls)

    def test_failed_restart_makes_update_outcome_fail(self):
        """Installing files is not the same as activating the runtime. When the
        requested verified restart fails, ``update`` must not return success.
        """
        from daecore.cli import exit_codes

        def _fail_restart(cmd):
            return 1 if cmd and cmd[-1] == 'restart' else None

        rc, calls, _, _ = self._run_full(run_override=_fail_restart)

        self.assertEqual(rc, exit_codes.FAILED)
        self.assertTrue(any(c[-1] == 'restart' for c in calls), calls)

    def test_no_restart_flag_skips_restart(self):
        # `--no-restart` opts out — no daemon is spawned (CI/headless).
        rc, calls, _, _ = self._run_full(no_restart=True)
        self.assertEqual(rc, 0)
        self.assertFalse(any(c[-1] == 'restart' for c in calls), calls)

    def test_config_migration_runs_through_new_exe_before_warm(self):
        # The authority migration is part of the install sequence: it runs
        # through the NEW runtime's exe (the only code that understands the
        # target schema), after the daemon stop and before any later
        # convergence step touches the configuration.
        rc, calls, _, _ = self._run_full()
        self.assertEqual(rc, 0)
        migrate_idx = next(
            (i for i, c in enumerate(calls) if '_config-migrate' in c), None,
        )
        self.assertIsNotNone(migrate_idx, calls)
        migrate_cmd = calls[migrate_idx]
        self.assertIn('--apply', migrate_cmd)
        self.assertIn('daecore-9.9.9', str(migrate_cmd[0]))
        warm_idx = next(
            (i for i, c in enumerate(calls) if c[-2:] == ['runtime', 'warm']),
            None,
        )
        self.assertIsNotNone(warm_idx, calls)
        self.assertLess(migrate_idx, warm_idx)

    def test_failed_config_migration_aborts_the_update(self):
        # A refused or failed migration stops the update before warm, host
        # configs, launcher refresh, and restart — the operator resolves the
        # reported configuration state and re-runs.
        from daecore.cli import exit_codes

        def _fail_migrate(cmd):
            return 1 if '_config-migrate' in cmd else None

        rc, calls, _, _ = self._run_full(run_override=_fail_migrate)

        self.assertEqual(rc, exit_codes.FAILED)
        self.assertTrue(any('_config-migrate' in c for c in calls), calls)
        self.assertFalse(
            any(c[-2:] == ['runtime', 'warm'] for c in calls), calls,
        )
        self.assertFalse(any(c[-1] == 'restart' for c in calls), calls)

    def test_update_lock_stays_held_through_migration_and_restart(self):
        # Host relays use update.lock to avoid starting a daemon while package
        # data still belongs to the old runtime. The update command invokes
        # the new runtime directly, so its migration and verified restart can
        # run while that external-spawn guard remains held.
        rc, calls, _, lock_idle = self._run_full(remaining_rules=['schema'])
        self.assertEqual(rc, 0)
        self.assertEqual(calls[-1][-1], 'restart', calls)
        guarded = [
            held for command, held in self._lock_present_during_commands
            if 'refresh' in command or command[-1] == 'restart'
        ]
        self.assertEqual(guarded, [True, True])
        self.assertTrue(lock_idle)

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

        with mock.patch.object(
            up,
            'time',
            SimpleNamespace(monotonic=_clock, time=lambda: 100.0),
        ), \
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
            package = src / 'src' / 'daecore'
            package.mkdir(parents=True)
            (package / '__init__.py').write_text('', encoding='utf-8')
            lock = ws / 'update.lock'
            new_venv = ws / 'runtime' / 'daecore-9.9.9+srcAAAAAAAA'

            def _fake_install(
                *,
                target_version,
                runtime_root,
                requirement_version=None,
                pip_install=None,
                pre_activate=None,
                flip_current_symlink=None,
            ):
                install_kwargs['pip_install'] = pip_install
                return update.InstallOutcome(status='installed', target_dir=new_venv)

            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch(
                     'daecore.daemon.runtime.current_target',
                     side_effect=[None, new_venv],
                 ), \
                 mock.patch('daecore.daemon.runtime.health',
                            return_value=SimpleNamespace(current_target=None, rollback_target=None)), \
                 mock.patch('daecore.daemon.update.install_side_by_side',
                            side_effect=_fake_install), \
                 mock.patch.object(
                     up, '_build_wheel_once',
                     return_value=('C:/fake/daecore-9.9.9-py3-none-any.whl', '9.9.9'),
                 ) as build_once, \
                 mock.patch.object(up, '_stop_daemon', return_value=True), \
                 mock.patch.object(up, '_update_lock_path', return_value=lock), \
                 mock.patch(
                     'daecore.inference.accelerator.detect_runtime_mode',
                     return_value='cpu',
                 ), \
                 mock.patch.object(up, '_installed_version', return_value='9.9.9'), \
                 mock.patch('daecore.daemon.update.write_update_state'), \
                 mock.patch.object(up, '_remaining_reconcile_rules', return_value=[]), \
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
                requirement_version=None,
                pip_install=None,
                pre_activate=None,
                flip_current_symlink=None,
            ):
                install_kwargs['pip_install'] = pip_install
                return update.InstallOutcome(status='installed', target_dir=new_venv)

            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch(
                     'daecore.daemon.runtime.current_target',
                     side_effect=[None, new_venv],
                 ), \
                 mock.patch('daecore.daemon.runtime.health',
                            return_value=SimpleNamespace(current_target=None, rollback_target=None)), \
                 mock.patch('daecore.daemon.update.install_side_by_side',
                            side_effect=_fake_install), \
                 mock.patch('daecore.daemon.update.poll_pypi_latest',
                            return_value=update.VersionPollResult(latest_version='9.9.9')), \
                 mock.patch.object(up, '_published_code_current', return_value=False), \
                 mock.patch('importlib.metadata.version', return_value='9.9.8'), \
                 mock.patch.object(up, '_stop_daemon', return_value=True), \
                 mock.patch.object(up, '_update_lock_path', return_value=lock), \
                 mock.patch(
                     'daecore.inference.accelerator.detect_runtime_mode',
                     return_value='cpu',
                 ), \
                 mock.patch.object(up, '_installed_version', return_value='9.9.9'), \
                 mock.patch('daecore.daemon.update.write_update_state'), \
                 mock.patch.object(up, '_remaining_reconcile_rules', return_value=[]), \
                 mock.patch.object(up, '_gc_runtimes', return_value=[]), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', return_value=0):
                rc = up.cmd_update(self._args(no_restart=True))
            self.assertEqual(rc, 0)
            self.assertIsNone(install_kwargs.get('pip_install'))

    def test_update_runs_required_normal_refresh_and_never_cold(self):
        # A schema-changing update is not complete until the new runtime has
        # rebuilt and re-probed the index. Cache reuse remains enabled; only an
        # operator may request the destructive clean-room --cold path.
        rc, calls, _, _ = self._run_full(remaining_rules=['schema'])
        self.assertEqual(rc, 0)
        refresh = next(c for c in calls if 'refresh' in c)
        self.assertEqual(refresh[-2:], ['refresh', '--all'])
        self.assertNotIn('--cold', refresh)

    def test_update_runs_classifier_restamp_after_index_rebuild(self):
        rc, calls, _, _ = self._run_full(
            remaining_rules=['schema', 'classifier'],
        )
        self.assertEqual(rc, 0)
        migration_calls = [
            c for c in calls
            if 'refresh' in c or ('memory' in c and 'reclassify' in c)
        ]
        self.assertEqual(
            [c[-2:] if 'refresh' in c else c[-3:] for c in migration_calls],
            [['refresh', '--all'], ['memory', 'reclassify', '--all']],
        )
        self.assertTrue(all('--cold' not in c for c in migration_calls))

    def test_required_migration_finishes_inside_one_update_verdict(self):
        output = io.StringIO()
        with mock.patch('sys.stdout', output):
            rc, calls, _, _ = self._run_full(remaining_rules=['schema'])

        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-2:] == ['refresh', '--all'] for c in calls), calls)
        rendered = output.getvalue()
        self.assertEqual(rendered.count('lifecycle: Update installation'), 1)
        self.assertNotIn('lifecycle: daecore reconcile', rendered)
        self.assertNotIn('data migration pending', rendered)
        self.assertIn('runtime updated and current', rendered)

    def test_migration_convergence_records_currency_and_restarts(self):
        rc, calls, _, _ = self._run_full(remaining_rules=['schema'])
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-1] == 'restart' for c in calls), calls)
        self.assertEqual(self._marker_writes, 1)

    def test_reconcile_probe_failure_reads_as_pending_unknown(self):
        # The plan-only probe failing (None) must not silently declare
        # currency. The promoted runtime is restarted so the watcher does not
        # stay down, but update itself fails closed.
        from daecore.cli import exit_codes

        output = io.StringIO()
        with mock.patch('sys.stdout', output):
            rc, calls, _, _ = self._run_full(remaining_rules=None)

        self.assertEqual(rc, exit_codes.FAILED)
        self.assertTrue(any(c[-1] == 'restart' for c in calls), calls)
        self.assertNotIn('--cold', ' '.join(' '.join(c) for c in calls))
        self.assertEqual(self._marker_writes, 1)

    def test_failed_normal_rebuild_names_the_exact_opt_in_cold_command(self):
        from daecore.cli import exit_codes

        def _fail_refresh(command):
            if 'refresh' in command:
                return 7
            return None

        output = io.StringIO()
        with mock.patch('sys.stderr', output):
            rc, calls, _, _ = self._run_full(
                remaining_rules=['schema'],
                run_override=_fail_refresh,
            )

        self.assertEqual(rc, exit_codes.FAILED)
        self.assertTrue(any('refresh' in command for command in calls), calls)
        rendered = output.getvalue()
        self.assertIn('refresh --all --cold', rendered)
        self.assertNotIn('`refresh --cold`', rendered)

    def test_failed_normal_rebuild_has_no_success_shaped_receipt(self):
        from daecore.cli import exit_codes

        def _fail_refresh(command):
            return 7 if 'refresh' in command else None

        output = io.StringIO()
        with mock.patch('sys.stdout', output):
            rc, _calls, _, _ = self._run_full(
                remaining_rules=['schema'],
                run_override=_fail_refresh,
            )

        self.assertEqual(rc, exit_codes.FAILED)
        rendered = output.getvalue().lower()
        self.assertIn('failed', rendered)
        self.assertNotIn('data migration  pending', rendered)
        self.assertNotIn('runtime updated and current', rendered)
        self.assertNotIn('runtime updated\n', rendered)

    def test_nonempty_reprobe_fails_instead_of_claiming_convergence(self):
        from daecore.cli import exit_codes

        rc, calls, _, _ = self._run_full(
            remaining_rules=['schema'],
            post_remaining_rules=['schema'],
        )

        self.assertEqual(rc, exit_codes.FAILED)
        self.assertTrue(any(c[-2:] == ['refresh', '--all'] for c in calls), calls)

    def test_classifier_rule_runs_its_dedicated_verb(self):
        rc, calls, _, _ = self._run_full(remaining_rules=['classifier'])
        self.assertEqual(rc, 0)
        self.assertTrue(
            any(c[-3:] == ['memory', 'reclassify', '--all'] for c in calls),
            calls,
        )

    def test_no_workspace_still_checks_installation_data(self):
        # Package-data currency belongs to the installation, not cwd. The
        # global probe runs even when update is launched from an unrelated dir.
        rc, calls, _, _ = self._run_full(workspace=False)
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-4:] == ['setup', '--refresh-templates', '--yes', '--force'] for c in calls), calls)
        self.assertEqual(self._reconcile_probes, 1)
        self.assertFalse(any('refresh' in c for c in calls))

    def test_registry_workspace_without_toml_still_detects_reconcile(self):
        # Zero-config setups — an absorbed directory the global registry knows,
        # with no declared sources of its own — must
        # still run reconcile detection post-install. Live-smoke regression:
        # gating on the toml alone silently skipped it on exactly the default
        # setup while the receipt still read "update complete".
        rc, _calls, _, _ = self._run_full(
            remaining_rules=['schema'], workspace=False, registry_label='daecore')
        self.assertEqual(rc, 0)
        self.assertEqual(self._reconcile_probes, 2)

    def test_update_lock_held_during_install_and_released_to_idle_after(self):
        # Ownership must cover the install window. Release keeps the inode but
        # marks it idle with a stale mtime for freshness-only readers.
        rc, _calls, lock_during, lock_idle = self._run_full()
        self.assertEqual(rc, 0)
        self.assertTrue(lock_during and all(lock_during))
        self.assertTrue(lock_idle)

    def test_update_lock_contention_fails_before_install(self):
        stderr = io.StringIO()
        with mock.patch(
            'daecore.daemon.update.acquire_update_lock', return_value=None,
        ), mock.patch.object(up.sys, 'stderr', stderr):
            rc, calls, install_attempts, _ = self._run_full()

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
             mock.patch.object(up, '_published_code_current', return_value=False), \
             mock.patch.object(up, '_build_wheel_once', return_value=None), \
             mock.patch('daecore.daemon.runtime.current_target', return_value=None), \
             mock.patch('daecore.daemon.update.detect_seed_drift', return_value=None), \
             mock.patch(
                 'daecore.inference.accelerator.detect_runtime_mode',
                 return_value='cpu',
             ), \
             mock.patch(
                 'daecore.daemon.update.poll_pypi_latest',
                 return_value=update.VersionPollResult(latest_version='1.1.0'),
             ), \
             mock.patch('daecore.daemon.update.acquire_update_lock',
                        return_value=update_lock), \
             mock.patch('daecore.daemon.lifecycle_gate.acquire_lifecycle_lease',
                        return_value=LeaseAttempt(lease=None, decision=decision)), \
             mock.patch('daecore.daemon.update.install_side_by_side') as install, \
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
        # is detected and restored during a runtime repair or code update.
        rc, calls, _, _ = self._run_full(
            runtime_mode='dml',
            provider_results=(
                (False, 'CPU only'),
                (False, 'candidate is CPU only'),
                (True, ''),
            ),
        )
        self.assertEqual(rc, 0)
        self.assertTrue(any(
            c[-2:] == ['install', 'onnxruntime-directml==1.24.4']
            for c in calls), calls)
        self.assertFalse(any(
            ('--no-deps' in c or '--force-reinstall' in c)
            and 'onnxruntime-directml' in c
            for c in calls
        ), calls)

    def test_cuda_flavor_restores_the_verified_runtime_requirement(self):
        rc, calls, _, _ = self._run_full(
            runtime_mode='cuda',
            provider_results=(
                (False, 'CPU only'),
                (False, 'candidate is CPU only'),
                (True, ''),
            ),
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
            runtime_mode='dml',
        )
        self.assertEqual(rc, 0)
        self.assertFalse(any('onnxruntime-directml' in c for c in calls))

    def test_host_step_renders_setup_not_install_bootstrap(self):
        # The host-config step must pass exact ownership-derived hosts with
        # `--yes` (templates
        # only) — NOT the 5-verb `install` bootstrap that warms models + runs a
        # full re-embed. The latter was the 7m45s "host templates" regression.
        rc, calls, _, _ = self._run_full()
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-4:] == ['setup', '--refresh-templates', '--yes', '--force'] for c in calls), calls)
        self.assertFalse(any(len(c) == 2 and c[1] == 'install' for c in calls), calls)

    def test_up_to_date_short_circuits_before_daemon_stop(self):
        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_code_current', return_value=True), \
             mock.patch.object(up, '_templates_current', return_value=True), \
             mock.patch.object(up, '_remaining_reconcile_rules', return_value=[]), \
             mock.patch.object(up, '_stop_daemon') as stop, \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args())
        self.assertEqual(rc, 0)
        stop.assert_not_called()   # nothing stale -> never even stop the daemon
        run.assert_not_called()    # ...nor reinstall

    def test_bare_published_same_version_is_a_true_noop(self):
        from daecore.daemon import update as au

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
             mock.patch(
                 'daecore.inference.accelerator.detect_runtime_mode',
                 return_value='cpu',
             ), \
             mock.patch(
                 'daecore.inference.accelerator.verify_runtime_provider',
                 return_value=(True, ''),
             ), \
             mock.patch.object(au, 'validate_runtime_candidate'), \
             mock.patch.object(up, '_templates_current', return_value=True), \
             mock.patch.object(up, '_remaining_reconcile_rules', return_value=[]), \
             mock.patch.object(up, '_assurance_intent_reconciliation_pending', return_value=False), \
             mock.patch.object(au, 'detect_seed_drift', return_value=None), \
             mock.patch.object(au, 'acquire_update_lock') as update_lock, \
             mock.patch.object(au, 'install_side_by_side') as install, \
             mock.patch.object(up, '_stop_daemon') as stop, \
             mock.patch.object(up, '_run') as run, \
             mock.patch.object(up.sys, 'stdout', out):
            rc = up.cmd_update(self._args())
        self.assertEqual(rc, 0)
        self.assertIn('Daecore is already up to date', out.getvalue())
        self.assertNotIn('Success!', out.getvalue())
        poll.assert_called_once_with()
        update_lock.assert_not_called()
        install.assert_not_called()
        stop.assert_not_called()
        run.assert_not_called()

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
             mock.patch.object(up, '_remaining_reconcile_rules', return_value=[]), \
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
             mock.patch.object(up, '_remaining_reconcile_rules', return_value=[]), \
             mock.patch.object(up, '_stop_daemon'), \
             mock.patch.object(up, '_run', return_value=9):
            rc = up.cmd_update(self._args())
        self.assertNotEqual(rc, 0)

    def test_template_probe_runs_without_a_workspace(self):
        # Installation-owned host templates are checked even when update was
        # launched outside a registered workspace.
        probed = []

        def capture(exe):
            probed.append(exe)
            return True

        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_code_current', return_value=True), \
             mock.patch.object(up, '_templates_current', side_effect=capture), \
             mock.patch.object(up, '_remaining_reconcile_rules', return_value=[]), \
             mock.patch.object(up, '_stop_daemon'), \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args())
        self.assertEqual(rc, 0)
        run.assert_not_called()
        self.assertEqual(len(probed), 1)

    def test_empty_reconcile_plan_exits_ok_without_warning(self):
        # Post-install: when the NEW runtime's plan-only probe reports nothing
        # planned, the update stays clean OK — no 'reconcile pending' warn, no
        # reconcile subprocess, no nested screen.
        output = io.StringIO()
        with mock.patch('sys.stdout', output):
            rc, calls, _, _ = self._run_full(remaining_rules=[])
        self.assertEqual(rc, 0)
        self.assertFalse(any(c and c[-1] == 'reconcile' for c in calls), calls)
        self.assertNotIn('data migration pending', output.getvalue())

    def test_reconcile_pending_with_current_code_converges_without_reinstall(self):
        # Code is current but a reconcile is pending (e.g. a prior reconcile
        # could not converge). `update` must neither reinstall identical code
        # nor reinstall identical code. It runs the exact owning migration and
        # proves the plan is empty afterward.
        calls = []
        output = io.StringIO()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ws = Path(tmp)
            (ws / 'daecore.toml').write_text('', encoding='utf-8')

            def _record(cmd, **_kw):
                calls.append(cmd)
                return 0

            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(up, '_code_current', return_value=True), \
                 mock.patch.object(up, '_templates_current', return_value=True), \
                 mock.patch.object(up, '_remaining_reconcile_rules',
                                   side_effect=[['schema'], []]), \
                 mock.patch.object(up, '_stop_daemon') as stop, \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', side_effect=_record), \
                 mock.patch('sys.stdout', output):
                rc = up.cmd_update(self._args())
        self.assertEqual(rc, 0)
        stop.assert_not_called()                                     # no daemon stop / install
        self.assertTrue(any(c[-2:] == ['refresh', '--all'] for c in calls), calls)
        self.assertFalse(any('install' in c or 'runpip' in c for c in calls), calls)  # no reinstall
        self.assertNotIn('data migration pending', output.getvalue())

    def test_current_code_config_migration_restores_the_daemon_it_stopped(self):
        calls = []

        def _record(command, **_kwargs):
            calls.append(command)
            return 0

        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_code_current', return_value=True), \
             mock.patch.object(up, '_templates_current', return_value=True), \
             mock.patch.object(up, '_config_migration_needed', return_value=True), \
             mock.patch.object(up, '_remaining_reconcile_rules', return_value=[]), \
             mock.patch.object(up, '_stop_daemon', return_value=True), \
             mock.patch.object(up, '_run', side_effect=_record):
            rc = up.cmd_update(self._args())

        self.assertEqual(rc, 0)
        self.assertTrue(any('_config-migrate' in call for call in calls), calls)
        self.assertEqual(calls[-1][-1], 'restart', calls)

    def test_failed_current_code_config_migration_still_restores_the_daemon(self):
        calls = []

        def _record(command, **_kwargs):
            calls.append(command)
            return 9 if '_config-migrate' in command else 0

        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_code_current', return_value=True), \
             mock.patch.object(up, '_templates_current', return_value=True), \
             mock.patch.object(up, '_config_migration_needed', return_value=True), \
             mock.patch.object(up, '_remaining_reconcile_rules', return_value=[]), \
             mock.patch.object(up, '_stop_daemon', return_value=True), \
             mock.patch.object(up, '_run', side_effect=_record):
            rc = up.cmd_update(self._args())

        self.assertNotEqual(rc, 0)
        self.assertEqual(calls[-1][-1], 'restart', calls)

    def test_current_code_checks_global_data_from_an_unregistered_directory(self):
        calls = []
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cwd = Path(tmp)

            def _record(command, **_kwargs):
                calls.append(command)
                return 0

            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(up, '_code_current', return_value=True), \
                 mock.patch.object(up, '_templates_current', return_value=True), \
                 mock.patch.object(
                     up, '_remaining_reconcile_rules',
                     side_effect=[['schema'], []],
                 ) as probe, \
                 mock.patch.object(up.Path, 'cwd', return_value=cwd), \
                 mock.patch.object(up, '_run', side_effect=_record):
                rc = up.cmd_update(self._args())

        self.assertEqual(rc, 0)
        self.assertEqual(probe.call_count, 2)
        self.assertTrue(any(c[-2:] == ['refresh', '--all'] for c in calls), calls)

    def test_current_code_fails_when_global_data_plan_is_unreadable(self):
        from daecore.cli import exit_codes

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(up, '_code_current', return_value=True), \
                 mock.patch.object(up, '_templates_current', return_value=True), \
                 mock.patch.object(up, '_remaining_reconcile_rules', return_value=None), \
                 mock.patch.object(up.Path, 'cwd', return_value=Path(tmp)), \
                 mock.patch.object(up, '_run') as run:
                rc = up.cmd_update(self._args())

        self.assertEqual(rc, exit_codes.FAILED)
        run.assert_not_called()

    def test_setup_failure_records_the_promoted_runtime_but_exits_failed(self):
        # Host wiring can fail after the pointer flip. The update must report
        # failure while still recording the runtime that is now current, so a
        # retry repairs templates instead of reinstalling identical code.
        rc, _calls, _, _ = self._run_full(
            run_override=lambda cmd: 9 if 'setup' in cmd else None,
        )
        self.assertNotEqual(rc, 0)
        self.assertEqual(self._marker_writes, 1)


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


class CodeCurrencyTests(unittest.TestCase):
    def _marker(self, current_rt, **over):
        values = {
            'source_kind': 'local',
            'installed_version': '1.2.3',
            'runtime_target': str(current_rt),
            'source_path': 'C:/source',
            'source_hash': 'HASH',
        }
        values.update(over)
        return update.UpdateState(**values)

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

    def test_published_currency_rejects_version_mismatch(self):
        with mock.patch.object(up, '_installed_version', return_value='1.2.2'):
            self.assertFalse(
                up._published_code_current(
                    '1.2.3', Path('C:/rt/daecore-1.2.3'),
                )
            )

    def test_published_currency_accepts_a_flavored_runtime_directory(self):
        with mock.patch.object(up, '_installed_version', return_value='1.2.3'):
            self.assertTrue(up._published_code_current(
                '1.2.3', Path('C:/rt/daecore-1.2.3+cuda'),
            ))

    def test_hash_mismatch_not_current(self):
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(
            update, 'read_update_state',
            return_value=self._marker(rt, source_hash='OTHER'),
        ):
            self.assertFalse(up._code_current('HASH', rt))

    def test_marker_from_other_runtime_not_current(self):
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(
            update, 'read_update_state',
            return_value=self._marker(Path('C:/some/other/runtime')),
        ):
            self.assertFalse(up._code_current('HASH', rt))

    def test_matching_marker_is_current(self):
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(update, 'read_update_state', return_value=self._marker(rt)):
            self.assertTrue(up._code_current('HASH', rt))

    def test_currency_is_code_only_and_never_probes_templates(self):
        # Stale templates / pending reconciles are not code staleness — each
        # converges through its own verb in cmd_update. Folding them into
        # currency made every run reinstall identical code without fixing what
        # was actually stale (the perpetual-reinstall loop).
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(update, 'read_update_state', return_value=self._marker(rt)), \
             mock.patch.object(up, '_templates_current') as probe:
            self.assertTrue(up._code_current('HASH', rt))
        probe.assert_not_called()


class GlobalOnlyTemplateStalenessTests(unittest.TestCase):
    """Stale host templates in a global-only install (no workspace toml) must
    still be refreshed through `setup`, never a reinstall. The explicit
    cwd-fallback halves of this contract are pinned in CmdUpdateFlowTests."""

    def test_host_config_step_runs_without_workspace_in_cmd_update(self):
        # cmd_update must converge the exact owned-host plan even without a workspace
        # toml, so stale host files are refreshed in global-only installs.
        # Reuse CmdUpdateFlowTests._run_full with workspace=False.
        helper = CmdUpdateFlowTests()
        rc, calls, _, _ = helper._run_full(workspace=False)
        self.assertEqual(rc, 0)
        self.assertTrue(
            any(c[-4:] == ['setup', '--refresh-templates', '--yes', '--force'] for c in calls),
            f'setup not called in global-only update; calls={calls}',
        )


if __name__ == '__main__':
    unittest.main()
