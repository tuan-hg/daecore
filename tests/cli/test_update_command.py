"""The `daecore update` adapter around the runtime-transition owner.

These tests cover planning, recovery, outcomes, and post-commit convergence.
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore.cli import core_wheels
from daecore.cli import update_commands as up
from daecore.daemon import activation, runtime, update

pytestmark = pytest.mark.usefixtures("runtime_replacement_authority")
_REFRESH_ACTION = up._ReconcileAction('schema', ('refresh', '--all'))

# One representative detail per outcome status. The exact wording belongs to
# the owner; the adapter only has to carry it to the operator intact.
_OUTCOME_DETAIL = {
    'committed': 'the candidate pair is active and verified',
    'committed-incomplete': 'stored data is committed; startup or cleanup remains incomplete',
    'failed': 'candidate staging failed; the runtime pointer was not promoted',
    'failed-restored': 'daemon verification failed after the pointer moved',
    'restoration-failed': 'the runtime pointer could not be returned',
    'refused-downgrade': (
        'the running daemon is 9.9.9 and the candidate runtime is 9.9.8'
    ),
    'refused-maintenance': 'lifecycle maintenance is active',
    'refused-state': 'the runtime pointer targets itself',
}


def _outcome(status, **kw):
    """Build one typed activation outcome with a status-appropriate detail."""
    kw.setdefault('detail', _OUTCOME_DETAIL[status])
    return activation.ActivationOutcome(status=status, **kw)


def _committed_transition(requests, promoted):
    def commit(request, **_kwargs):
        requests.append(request)
        state = update.update_state_from_payload(request.new_update_state)
        promoted[0] = Path(state.runtime_target)
        update.write_update_state(state)
        return _outcome('committed', target_dir=promoted[0])
    return commit


class CmdUpdateFlowTests(unittest.TestCase):
    def setUp(self):
        artifacts = runtime.RuntimeArtifacts(
            runtime_root=Path('runtime'),
            relay=runtime.ArtifactState(True, True, 'current in unit test'),
            launcher=runtime.ArtifactState(False, False, 'no launcher in unit test'),
        )
        from daecore.inference import profile as execution_profile
        from daecore.inference.profile.contracts import HardwareSnapshot

        execution_profile.invalidate_cache()
        self.addCleanup(execution_profile.invalidate_cache)
        from tests._helpers.execution_profile import write_execution_profile
        self._write_execution_profile = write_execution_profile
        self._write_execution_profile()
        for patcher in (
            # Deterministic hardware: a Windows x64 NVIDIA machine, so every
            # explicit mode is resolvable regardless of the test host.
            mock.patch(
                'daecore.inference.profile.resolve.probe_hardware',
                return_value=HardwareSnapshot(
                    platform='win32',
                    machine='AMD64',
                    gpu_detected=True,
                    gpu_detail='NVIDIA GeForce RTX 3060 Ti',
                    gpu_vendor='nvidia',
                ),
            ),
            mock.patch(
                'daecore.inference.accelerator.inspect_runtime_identity',
                return_value=('cpu', '1.24.4'),
            ),
            mock.patch(
                'daecore.inference.accelerator.verify_runtime_provider',
                return_value=(True, ''),
            ),
            mock.patch('daecore.daemon.update.validate_runtime_candidate'),
            mock.patch(
                'daecore.daemon.update.poll_pypi_latest',
                return_value=update.VersionPollResult(latest_version='1.0.0'),
            ),
            mock.patch.object(up, '_published_code_current', return_value=True),
            mock.patch(
                'daecore.daemon.runtime.artifact_currency',
                return_value=artifacts,
            ),
            # A published-runtime flow is reachable only when an index resolved
            # this runtime; the test interpreter has no daecore distribution.
            mock.patch.object(update, 'direct_artifact_origin', return_value=None),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _args(self, **kw):
        base = {'source': None, 'check': False, 'full': False}
        base.update(kw)
        return Namespace(**base)

    def _run_full(self, *, remaining_rules=(), post_remaining_rules=(), workspace=True,
                  registry_label=None, runtime_mode='cpu', no_restart=False,
                  runtime_mode_error=None,
                  provider_results=((True, ''), (True, '')), run_override=None,
                  accelerator=None, skip_models=False,
                  current_runtime_name=None, occupied_target_name=None,
                  latest_version='9.9.9', active_version='9.9.8',
                  served_compat_contract='__active__', profile_record=True,
                  status='committed', notes=(), reused_existing=False,
                  maintenance_payload='__default__'):
        """Drive the adapter with its transaction owner mocked wholesale.

        `run_override` can replace one child-command result. `workspace`
        writes daecore.toml; `registry_label` supplies the global registry's
        label, including the zero-config absorbed-workspace case.
        """
        calls: list[list[str]] = []
        requests: list[activation.UpdateActivationRequest] = []
        from daecore.reconcile import RECONCILE_RULES

        by_name = {rule.name: tuple(rule.command) for rule in RECONCILE_RULES}
        def to_actions(names):
            return [up._ReconcileAction(name, by_name[name]) for name in names]
        remaining = to_actions(remaining_rules) if remaining_rules is not None else None
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            runtime_root = ws / 'runtime'
            current_runtime = (
                runtime_root / current_runtime_name
                if current_runtime_name is not None
                else None
            )
            if profile_record:
                self._write_execution_profile(runtime_mode, current_runtime)
            else:
                from daecore.inference import profile as execution_profile

                execution_profile.remove_state()
            promoted_target = [current_runtime]
            committed_targets: list[Path] = []
            if occupied_target_name is not None:
                (runtime_root / occupied_target_name).mkdir(parents=True)
            if workspace:
                (ws / 'daecore.toml').write_text('', encoding='utf-8')

            def _record(cmd, **_kw):
                calls.append(cmd)
                if run_override is not None:
                    overridden = run_override(cmd)
                    if overridden is not None:
                        return overridden
                return 0

            def _transition(request, **_kwargs):
                requests.append(request)
                transition_target = Path(
                    update.update_state_from_payload(
                        request.new_update_state,
                    ).runtime_target,
                )
                if status == 'committed':
                    promoted_target[0] = transition_target
                    committed_targets.append(transition_target)
                    update.write_update_state(
                        update.update_state_from_payload(request.new_update_state),
                    )
                extra = {}
                if status == 'committed':
                    extra['target_dir'] = transition_target
                    extra['reused_existing'] = reused_existing
                if status == 'committed':
                    extra['daemon_restarted'] = request.restart_daemon
                if status == 'refused-maintenance':
                    extra['maintenance_payload'] = (
                        {
                            'active': True,
                            'mode': 'maintenance',
                            'operation': 'uninstall',
                            'retryable': True,
                            'reason': 'a lifecycle owner holds the lease',
                        }
                        if maintenance_payload == '__default__'
                        else maintenance_payload
                    )
                return _outcome(status, notes=tuple(notes), **extra)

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
                patches.enter_context(mock.patch(
                    'daecore.daemon.runtime.publish_seed_launcher', return_value=None,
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
                patches.enter_context(mock.patch.object(
                    up, '_build_source_wheels', return_value=contextlib.nullcontext(None),
                ))
                patches.enter_context(mock.patch(
                    'daecore.daemon.update.poll_pypi_latest',
                    return_value=update.VersionPollResult(latest_version=latest_version),
                ))
                patches.enter_context(mock.patch(
                    'daecore.inference.accelerator.inspect_runtime_identity',
                    return_value=(runtime_mode, '1.24.4'),
                    side_effect=runtime_mode_error,
                ))
                patches.enter_context(mock.patch(
                    'daecore.daemon.update.validate_runtime_candidate',
                ))
                patches.enter_context(mock.patch.object(
                    up,
                    '_installed_version',
                    side_effect=lambda path: (
                        latest_version
                        if Path(path) in committed_targets
                        else active_version
                    ),
                ))
                marker_mock = patches.enter_context(mock.patch(
                    'daecore.daemon.update.write_update_state',
                    wraps=update.write_update_state,
                ))
                probe_values = (
                    [remaining, to_actions(post_remaining_rules)]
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
                    up.Path, 'cwd', return_value=ws,
                ))
                patches.enter_context(mock.patch.object(
                    up, '_run', side_effect=_record,
                ))
                transition_mock = patches.enter_context(mock.patch(
                    'daecore.daemon.activation.run_update_transition',
                    side_effect=_transition,
                ))
                if served_compat_contract != '__active__':
                    if served_compat_contract is up._UNREADABLE_EMBEDDING_IDENTITY:
                        served = up._UNREADABLE_EMBEDDING_IDENTITY
                    else:
                        served = None if served_compat_contract is None else up._ServedEmbeddingIdentity(
                            str(served_compat_contract), 'CPUExecutionProvider', 'int8-cpu', 'int8-cpu', 7,
                        )
                    effect = {'side_effect': served_compat_contract} if isinstance(
                        served_compat_contract, BaseException,
                    ) else {'return_value': served}
                    patches.enter_context(mock.patch.object(up, '_index_embedding_identity', **effect))
                rc = up.cmd_update(self._args(
                    no_restart=no_restart,
                    accelerator=accelerator,
                    skip_models=skip_models,
                ))
                # What the adapter asked the transition owner to activate.
                self._requests = list(requests)
                self._transition_calls = transition_mock.call_count
                self._install_versions = [r.target_version for r in requests]
                self._install_requirements = [r.requirement_version for r in requests]
                # Whether the install-currency receipt was persisted this run.
                self._marker_writes = marker_mock.call_count
                # Whether (and how often) the plan-only reconcile probe ran.
                self._reconcile_probes = probe_mock.call_count
                from daecore.inference import profile as execution_profile

                self._profile_after = execution_profile.load_state_strict()
        return rc, calls

    def _run_journal(self, *, journal='__none__', recovered=None,
                     recovery_lock='__real__'):
        """Drive `cmd_update`'s transition-journal preflight and record order.

        `journal` is the value `activation.read_transition_journal` produces
        (or raises); `recovered` is what `recover_incomplete_transition`
        produces (or raises). The returned order list proves the preflight
        happens under the update lock and before any currency probe.
        """
        order: list[str] = []
        lock = mock.Mock()
        lock.release.side_effect = lambda: order.append('release')
        stale = (
            None if journal == '__none__'
            else journal if isinstance(journal, BaseException)
            else SimpleNamespace(owner_pid=4242)
        )

        def _acquire(_path):
            order.append('lock')
            return lock if recovery_lock == '__real__' else recovery_lock

        def _recover(*, update_lock_held=False):
            # The preflight holds its brief lock across this call.
            assert update_lock_held is True
            order.append('recover')
            if isinstance(recovered, BaseException):
                raise recovered
            return recovered

        def _poll():
            order.append('currency')
            return update.VersionPollResult(latest_version='1.0.0')

        stderr, stdout = io.StringIO(), io.StringIO()
        with mock.patch.object(
                 up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch(
                 'daecore.daemon.activation.read_transition_journal',
                 side_effect=stale if isinstance(stale, BaseException) else None,
                 return_value=None if isinstance(stale, BaseException) else stale,
             ), \
             mock.patch(
                 'daecore.daemon.activation.recover_incomplete_transition',
                 side_effect=_recover,
             ), \
             mock.patch(
                 'daecore.daemon.update.acquire_update_lock', side_effect=_acquire,
             ) as acquire, \
             mock.patch(
                 'daecore.daemon.update.poll_pypi_latest', side_effect=_poll,
             ), \
             mock.patch.object(up, '_templates_current', return_value=True), \
             mock.patch.object(up, '_remaining_reconcile_rules', return_value=[]), \
             mock.patch.object(
                 up, '_assurance_intent_reconciliation_pending', return_value=False), \
             mock.patch('daecore.daemon.activation.run_update_transition') as run, \
             mock.patch.object(up, '_run') as child, \
             mock.patch.object(up.sys, 'stderr', stderr), \
             mock.patch.object(up.sys, 'stdout', stdout):
            rc = up.cmd_update(self._args())
        return SimpleNamespace(
            rc=rc, order=order, acquire=acquire, transition=run, child=child,
            stderr=stderr.getvalue(), stdout=stdout.getvalue(),
        )

    # --- What the adapter resolves and asks the owner to activate. ---

    def test_explicit_accelerator_forces_flavored_rebuild(self):
        # `--accelerator cuda` on a CPU-flavored runtime must activate even
        # when a plain update would no-op, and name a flavor-suffixed runtime
        # dir (the active dir can never be rebuilt in place) while asking pip
        # for the PUBLISHED version — `daecore==9.9.9+cuda` is a local
        # version that resolves on no index.
        rc, _calls = self._run_full(
            accelerator='cuda',
            provider_results=((False, 'CPU only'), (True, '')),
        )

        self.assertEqual(rc, 0)
        self.assertEqual(self._install_versions, ['9.9.9+cuda'])
        self.assertEqual(self._install_requirements, ['9.9.9'])
        self.assertEqual(self._requests[0].requested_mode, 'cuda')

    def test_matching_accelerator_does_not_suffix_the_target(self):
        # cuda requested while the runtime already serves cuda: nothing is
        # pending, so the target dir stays unsuffixed.
        rc, _calls = self._run_full(
            accelerator='cuda',
            runtime_mode='cuda',
            provider_results=((True, ''), (True, '')),
        )

        self.assertEqual(rc, 0)
        self.assertEqual(self._install_versions, ['9.9.9'])

    def test_explicit_update_may_cross_a_breaking_version(self):
        rc, _calls = self._run_full(latest_version='10.0.0', active_version='9.9.9')

        self.assertEqual(rc, 0)
        self.assertEqual(self._install_versions, ['10.0.0'])
        self.assertEqual(self._install_requirements, ['10.0.0'])

    def test_matching_provider_with_wrong_runtime_contract_is_rebuilt(self):
        rc, _calls = self._run_full(
            accelerator='vulkan',
            runtime_mode='vulkan',
            provider_results=((False, 'wrong runtime version'), (True, '')),
            current_runtime_name='daecore-9.9.9',
        )

        self.assertEqual(rc, 0)
        self.assertEqual(self._install_versions, ['9.9.9+vulkan'])

    def test_explicit_accelerator_repairs_an_unprobeable_active_runtime(self):
        rc, _calls = self._run_full(
            accelerator='vulkan',
            runtime_mode_error=RuntimeError('onnxruntime cannot import'),
            provider_results=((False, 'onnxruntime cannot import'), (True, '')),
        )

        self.assertEqual(rc, 0)
        self.assertEqual(self._install_versions, ['9.9.9+vulkan'])

    def test_broken_active_flavor_rebuilds_into_a_fresh_sibling(self):
        rc, _calls = self._run_full(
            accelerator='vulkan',
            runtime_mode='vulkan',
            provider_results=((False, 'wrong runtime version'), (True, '')),
            current_runtime_name='daecore-9.9.9+vulkan',
        )

        self.assertEqual(rc, 0)
        # The active directory cannot be rebuilt in place; the sibling takes
        # the shortest suffix so the deepest installed file stays inside the
        # classic Windows path limit.
        self.assertEqual(self._install_versions, ['9.9.9+vulkan.r1'])

    def test_stale_inactive_flavor_is_reclaimed_and_rebuilt_under_its_name(self):
        # A directory left by an interrupted or failed attempt is removed and
        # rebuilt under the plain name. This supersedes the fresh-sibling
        # expectation, which accumulated abandoned copies and pushed the
        # candidate past the Windows path limit.
        rc, _calls = self._run_full(
            accelerator='vulkan',
            provider_results=((False, 'wrong runtime version'), (True, '')),
            current_runtime_name='daecore-9.9.8',
            occupied_target_name='daecore-9.9.9+vulkan',
        )

        self.assertEqual(rc, 0)
        self.assertEqual(self._install_versions, ['9.9.9+vulkan'])

    def test_restart_and_skip_model_choices_ride_the_activation_request(self):
        # Daemon restart and model preparation are the owner's to perform;
        # the operator's choice about each still has to reach it.
        rc, _calls = self._run_full(no_restart=True, skip_models=True)

        self.assertEqual(rc, 0)
        request = self._requests[0]
        self.assertFalse(request.restart_daemon)
        self.assertTrue(request.skip_models)
        self.assertTrue(str(request.predecessor_exe).endswith('daecore.exe')
                        or str(request.predecessor_exe).endswith('daecore'))

    def test_source_wheels_feed_a_pip_install_closure(self):
        # A local --source tree builds its wheel exactly once and hands the
        # transition owner a REAL pip_install closure (not None) — the
        # `_runtime_pip_install` seam wires up. Distinct from the published
        # spec below, which passes pip_install=None and lets the owner's own
        # default seam resolve `daecore==<version>`.
        requests: list = []
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            src = ws / 'src-tree'
            src.mkdir()
            (src / 'pyproject.toml').write_text('[project]\n', encoding='utf-8')
            package = src / 'src' / 'daecore'
            package.mkdir(parents=True)
            (package / '__init__.py').write_text('', encoding='utf-8')
            promoted = [None]

            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch(
                     'daecore.daemon.runtime.current_target',
                     side_effect=lambda: promoted[0],
                 ), \
                 mock.patch(
                     'daecore.daemon.activation.run_update_transition',
                     side_effect=_committed_transition(requests, promoted),
                 ), \
                 mock.patch.object(
                     up, '_build_source_wheels',
                     return_value=contextlib.nullcontext((('C:/fake/daecore-9.9.9-py3-none-any.whl',), '9.9.9', None)),
                 ) as build_once, \
                 mock.patch(
                     'daecore.inference.accelerator.detect_runtime_mode',
                     return_value='cpu',
                 ), \
                 mock.patch.object(up, '_installed_version', return_value='9.9.9'), \
                 mock.patch.object(up, '_remaining_reconcile_rules', return_value=[]), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', return_value=0):
                rc = up.cmd_update(self._args(source=str(src), no_restart=True))
            self.assertEqual(rc, 0)
            build_once.assert_called_once()
            self.assertIsNotNone(requests[0].pip_install)

    def test_a_core_built_this_run_is_published_only_for_a_selected_runtime_that_records_it(self):
        # The cache must never serve a core no update has run: a wheel that
        # builds but fails candidate validation would otherwise be reused on
        # every retry. The selected runtime's own record decides, so an adopted
        # or recovered runtime counts exactly when it carries this core.
        identity = 'f' * 64
        for status, recorded, reused, published in (
            ('committed', identity, False, True),
            ('committed-incomplete', identity, False, True),
            ('committed', identity, True, True),
            ('committed', 'e' * 64, False, False),
            ('committed', None, False, False),
            ('failed', identity, False, False),
        ):
            with self.subTest(status=status, recorded=recorded, reused=reused):
                self._assert_core_publication(status, recorded=recorded, reused=reused, published=published)

    def _assert_core_publication(self, status, *, recorded, reused, published):
        work = Path('C:/fake/work/source-wheels-' + 'a' * 32)
        wheel = work / 'payload' / 'daecore_core-9.9.9-cp312-cp312-win_amd64.whl'
        core = core_wheels.CompiledCore('f' * 64, wheel)
        built = ((str(work / 'payload' / 'daecore-9.9.9-py3-none-any.whl'), str(wheel)), '9.9.9', core)
        promoted = [None]

        def transition(request, **_kwargs):
            if status == 'failed':
                return _outcome(status)
            state = update.update_state_from_payload(request.new_update_state)
            promoted[0] = Path(state.runtime_target)
            promoted[0].mkdir(parents=True, exist_ok=True)
            if recorded is not None:
                core_wheels.record_core_identity(promoted[0], recorded)
            update.write_update_state(state)
            return _outcome(status, target_dir=promoted[0], reused_existing=reused)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            src = ws / 'src-tree'
            src.mkdir()
            (src / 'pyproject.toml').write_text('[project]\n', encoding='utf-8')
            package = src / 'src' / 'daecore'
            package.mkdir(parents=True)
            (package / '__init__.py').write_text('', encoding='utf-8')
            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch('daecore.daemon.runtime.current_target', side_effect=lambda: promoted[0]), \
                 mock.patch('daecore.daemon.activation.run_update_transition', side_effect=transition), \
                 mock.patch.object(up, '_build_source_wheels', return_value=contextlib.nullcontext(built)), \
                 mock.patch.object(core_wheels, 'store_core_wheel', return_value=None) as store, \
                 mock.patch('daecore.inference.accelerator.detect_runtime_mode', return_value='cpu'), \
                 mock.patch.object(up, '_installed_version', return_value='9.9.9'), \
                 mock.patch.object(up, '_remaining_reconcile_rules', return_value=[]), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', return_value=0):
                rc = up.cmd_update(self._args(source=str(src), no_restart=True))
        self.assertEqual(rc == 0, status == 'committed')
        self.assertEqual(store.call_args_list, [mock.call('f' * 64, wheel)] if published else [])

    def test_published_spec_never_builds_a_wheel_and_passes_no_pip_install_override(self):
        # No --source, no recorded source receipt -> the published `daecore`
        # spec: `_build_source_wheels` is still called (unconditionally) but its
        # own `os.path.isdir` guard makes it a real no-op (no wheel built, no
        # subprocess spawned) -- left UNMOCKED here on purpose so that guard is
        # exercised for real. The owner must get pip_install=None so its OWN
        # default seam installs `daecore==<version>`.
        requests: list = []
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            promoted = [None]

            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch(
                     'daecore.daemon.runtime.current_target',
                     side_effect=lambda: promoted[0],
                 ), \
                 mock.patch(
                     'daecore.daemon.activation.run_update_transition',
                     side_effect=_committed_transition(requests, promoted),
                 ), \
                 mock.patch('daecore.daemon.update.poll_pypi_latest',
                            return_value=update.VersionPollResult(latest_version='9.9.9')), \
                 mock.patch.object(up, '_published_code_current', return_value=False), \
                 mock.patch('importlib.metadata.version', return_value='9.9.8'), \
                 mock.patch(
                     'daecore.inference.accelerator.detect_runtime_mode',
                     return_value='cpu',
                 ), \
                 mock.patch.object(up, '_installed_version', return_value='9.9.9'), \
                 mock.patch.object(up, '_remaining_reconcile_rules', return_value=[]), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', return_value=0):
                rc = up.cmd_update(self._args(no_restart=True))
            self.assertEqual(rc, 0)
            self.assertIsNone(requests[0].pip_install)

    # --- Rendering one typed outcome per status. ---

    def test_committed_transition_publishes_the_receipt_and_converges_hosts(self):
        output = io.StringIO()
        with mock.patch('sys.stdout', output):
            rc, calls = self._run_full()

        self.assertEqual(rc, 0)
        self.assertEqual(self._transition_calls, 1)
        self.assertEqual(self._marker_writes, 1)
        self.assertIn('Daecore is updated', output.getvalue())
        self.assertTrue(any(
            c[-4:] == ['setup', '--refresh-templates', '--yes', '--force']
            for c in calls
        ), calls)

    def test_update_renders_adopted_existing_runtime_as_the_settled_action(self):
        output = io.StringIO()
        with mock.patch('sys.stdout', output):
            rc, _calls = self._run_full(reused_existing=True)

        self.assertEqual(rc, 0)
        self.assertIn('used existing daecore-9.9.9', output.getvalue())

    def test_failed_transition_names_the_activation_failure_without_a_receipt(self):
        from daecore.cli import exit_codes

        stderr = io.StringIO()
        with mock.patch.object(up.sys, 'stderr', stderr):
            rc, calls = self._run_full(
                status='failed', notes=('a staged candidate was left behind',),
            )

        self.assertEqual(rc, exit_codes.FAILED)
        rendered = stderr.getvalue()
        self.assertIn('could not switch to the new version', rendered)
        self.assertIn('a staged candidate was left behind', rendered)
        self.assertEqual(self._marker_writes, 0)
        self.assertEqual(calls, [])

    def test_failed_restored_transition_writes_no_update_state(self):
        from daecore.cli import exit_codes

        rc, calls = self._run_full(status='failed-restored')

        self.assertEqual(rc, exit_codes.FAILED)
        # A restored predecessor still serves the pair the receipt would have
        # named, so no provenance may be recorded and nothing may converge.
        self.assertEqual(self._marker_writes, 0)
        self.assertEqual(calls, [])

    def test_restoration_failure_is_not_rendered_as_an_ordinary_failure(self):
        from daecore.cli import exit_codes

        stderr = io.StringIO()
        with mock.patch.object(up.sys, 'stderr', stderr):
            rc, _calls = self._run_full(status='restoration-failed')

        self.assertEqual(rc, exit_codes.FAILED)
        rendered = stderr.getvalue()
        self.assertIn('previous version was not fully restored', rendered)
        self.assertIn('fix: daecore update', rendered)
        self.assertIn('fix: daecore doctor', rendered)
        self.assertNotIn('could not switch to the new version', rendered)
        self.assertNotIn('the previous version was restored', rendered)
        self.assertEqual(self._marker_writes, 0)


    def test_refused_downgrade_names_the_older_candidate(self):
        from daecore.cli import exit_codes

        stderr = io.StringIO()
        with mock.patch.object(up.sys, 'stderr', stderr):
            rc, _calls = self._run_full(status='refused-downgrade')

        self.assertEqual(rc, exit_codes.FAILED)
        rendered = stderr.getvalue()
        self.assertIn('older version refused', rendered)
        self.assertIn('the candidate runtime is 9.9.8', rendered)
        self.assertEqual(self._marker_writes, 0)

    def test_refused_state_reports_an_activation_refusal(self):
        from daecore.cli import exit_codes

        stderr = io.StringIO()
        with mock.patch.object(up.sys, 'stderr', stderr):
            rc, _calls = self._run_full(status='refused-state')

        self.assertEqual(rc, exit_codes.FAILED)
        self.assertIn('could not switch to the new version', stderr.getvalue())
        self.assertNotIn('downgrade', stderr.getvalue())

    def test_refused_maintenance_emits_the_owner_lifecycle_payload(self):
        """The external lifecycle lease linearizes update against uninstall.

        A maintenance owner's refusal is a machine-readable state, not a
        rendered failure line: the adapter forwards the owner's own decision
        payload verbatim so a host can act on it.
        """
        from daecore.cli import exit_codes

        stderr = io.StringIO()
        with mock.patch.object(up.sys, 'stderr', stderr):
            rc, _calls = self._run_full(status='refused-maintenance')

        self.assertEqual(rc, exit_codes.FAILED)
        payload = json.loads(stderr.getvalue().strip())
        self.assertEqual(payload['kind'], 'daecore.lifecycle.maintenance')
        self.assertEqual(payload['mode'], 'maintenance')
        self.assertEqual(payload['operation'], 'uninstall')
        self.assertEqual(self._marker_writes, 0)

    def test_refusal_without_a_payload_still_declares_the_update_operation(self):
        stderr = io.StringIO()
        with mock.patch.object(up.sys, 'stderr', stderr):
            self._run_full(status='refused-maintenance', maintenance_payload=None)

        payload = json.loads(stderr.getvalue().strip())
        self.assertEqual(payload['operation'], 'update')
        self.assertTrue(payload['active'])
        self.assertTrue(payload['retryable'])
        self.assertEqual(payload['reason'], _OUTCOME_DETAIL['refused-maintenance'])

    def test_update_elapsed_spans_the_whole_transaction(self):
        events = []
        ticks = iter((10.0, 15.0))

        def _clock():
            events.append('clock')
            return next(ticks)

        with mock.patch.object(
            up,
            'time',
            SimpleNamespace(monotonic=_clock, time=lambda: 100.0),
        ), \
             mock.patch.object(up, '_update_receipt') as receipt:
            rc, _calls = self._run_full()

        self.assertEqual(rc, 0)
        self.assertEqual(events, ['clock', 'clock'])
        self.assertEqual(receipt.call_args.args[2], '5.0s')

    # --- Post-commit convergence: still the installation's, not the pair's. ---



    def test_interactive_update_closes_with_one_wordmark_and_the_new_version(self):
        from tests.cli.test_update_progress_composition import _InteractiveStream
        output = _InteractiveStream()
        with mock.patch('sys.stdout', output):
            rc, _ = self._run_full(remaining_rules=['schema'])
        rendered = output.getvalue()
        self.assertEqual(rc, 0)
        self.assertEqual(rendered.count('D A E C'), 1)
        self.assertLess(rendered.index('Update Daecore'), rendered.index('Daecore is updated'))
        self.assertLess(rendered.index('Daecore is updated'), rendered.index('D A E C'))
        self.assertIn('v9.9.9', rendered[rendered.index('D A E C'):])

    def test_required_migration_finishes_inside_one_update_verdict(self):
        output = io.StringIO()
        with mock.patch('sys.stdout', output):
            rc, calls = self._run_full(remaining_rules=['schema'])

        self.assertEqual(rc, 0)
        self.assertFalse(any('refresh' in c or 'reclassify' in c for c in calls), calls)
        rendered = output.getvalue()
        self.assertEqual(rendered.count('lifecycle: Update Daecore'), 1)
        self.assertNotIn('lifecycle: daecore reconcile', rendered)
        self.assertNotIn('data migration pending', rendered)
        self.assertIn('Daecore is updated', rendered)







    def test_no_workspace_still_checks_installation_data(self):
        # Package-data currency belongs to the installation, not cwd. The
        # global probe runs even when update is launched from an unrelated dir.
        rc, calls = self._run_full(workspace=False)
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-4:] == ['setup', '--refresh-templates', '--yes', '--force'] for c in calls), calls)
        self.assertEqual(len(self._requests), 1)
        self.assertFalse(any('refresh' in c for c in calls))


    def test_host_step_renders_setup_not_install_bootstrap(self):
        # The host-config step must pass exact ownership-derived hosts with
        # `--yes` (templates
        # only) — NOT the 5-verb `install` bootstrap that prepares models + runs a
        # full re-embed. The latter was the 7m45s "host templates" regression.
        rc, calls = self._run_full()
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-4:] == ['setup', '--refresh-templates', '--yes', '--force'] for c in calls), calls)
        self.assertFalse(any(len(c) == 2 and c[1] == 'install' for c in calls), calls)

    def test_host_refresh_failure_never_unwinds_the_committed_pair(self):
        # Host wiring can fail after the pair is committed. The update must
        # report failure while still recording the runtime that is now
        # current — a defect after commit is corrected forward, never rolled
        # back — so a retry repairs templates instead of reinstalling code.
        rc, _calls = self._run_full(
            run_override=lambda cmd: 9 if 'setup' in cmd else None,
        )
        self.assertNotEqual(rc, 0)
        self.assertEqual(self._marker_writes, 1)
        self.assertEqual(self._transition_calls, 1)

    # --- Refusals and adoption before any transition starts. ---

    def test_unrecorded_profile_and_missing_index_stamps_stay_owned_by_the_candidate(self):
        rc, _calls = self._run_full(
            runtime_mode='vulkan',
            current_runtime_name='daecore-9.9.8+vulkan',
            provider_results=((True, 'provider execution probe'),),
            profile_record=False,
            served_compat_contract=up._UNREADABLE_EMBEDDING_IDENTITY,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(self._transition_calls, 1)
        # The transition is isolated by this adapter fixture. No profile was
        # written in the live predecessor before that owner acquired its fence.
        self.assertIsNone(self._profile_after)

    # --- The transition-journal preflight, before any currency reasoning. ---

    def test_dead_journal_recovers_under_the_update_lock_before_currency(self):
        result = self._run_journal(
            journal='stale', recovered='restored the previous runtime pointer',
        )

        self.assertEqual(result.rc, 0)
        self.assertEqual(result.order[:3], ['lock', 'recover', 'currency'])
        self.assertEqual(result.order[-1], 'release')
        result.acquire.assert_called_once_with(activation.update_lock_path())
        result.transition.assert_not_called()

    def test_command_lock_spans_post_commit_convergence(self):
        released = False
        lock = mock.Mock()
        def release():
            nonlocal released
            released = True
        lock.release.side_effect = release

        with mock.patch.object(update, 'acquire_update_lock', return_value=lock):
            rc, _calls = self._run_full(
                run_override=lambda _cmd: self.assertFalse(released),
            )
        self.assertEqual(rc, 0)
        self.assertTrue(released)

    def test_unreadable_journal_refuses_before_the_recovery_lock(self):
        from daecore.cli import exit_codes

        result = self._run_journal(
            journal=activation.ActivationError('journal has an invalid shape'),
        )

        self.assertEqual(result.rc, exit_codes.FAILED)
        self.assertIn('runtime transition recovery failed', result.stderr)
        self.assertIn('invalid shape', result.stderr)
        # The command lock spans even refusal rendering and is then released.
        self.assertEqual(result.order, ['lock', 'release'])

    def test_failed_recovery_releases_the_lock_and_starts_no_transition(self):
        from daecore.cli import exit_codes

        result = self._run_journal(
            journal='stale',
            recovered=activation.ActivationError('pointer state is unrelated'),
        )

        self.assertEqual(result.rc, exit_codes.FAILED)
        self.assertEqual(result.order, ['lock', 'recover', 'release'])
        self.assertIn('pointer state is unrelated', result.stderr)
        self.assertIn('daecore doctor', result.stderr)
        result.transition.assert_not_called()

    def test_recovery_lock_contention_refuses_before_currency(self):
        from daecore.cli import exit_codes

        result = self._run_journal(journal='stale', recovery_lock=None)

        self.assertEqual(result.rc, exit_codes.FAILED)
        self.assertEqual(result.order, ['lock'])
        self.assertIn(
            'another daecore update is already in flight', result.stderr,
        )
        result.transition.assert_not_called()

    # --- Currency: nothing to install, or nothing to do at all. ---

    def test_up_to_date_short_circuits_before_any_transition(self):
        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_code_current', return_value=True), \
             mock.patch.object(up, '_templates_current', return_value=True), \
             mock.patch.object(up, '_remaining_reconcile_rules', return_value=[]), \
             mock.patch(
                 'daecore.daemon.activation.run_update_transition') as transition, \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args())
        self.assertEqual(rc, 0)
        transition.assert_not_called()  # nothing stale -> no transaction at all
        run.assert_not_called()         # ...nor any convergence child

    def test_bare_published_same_version_is_a_true_noop(self):
        self._assert_bare_published_same_version(io.StringIO())

    def test_interactive_noop_leaves_only_the_current_version_verdict(self):
        import os

        from tests.cli.test_update_progress_composition import _InteractiveStream
        from tests.term.shape import terminal_screen

        out = _InteractiveStream()
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}):
            self._assert_bare_published_same_version(out)
        rendered = out.getvalue()
        visible = terminal_screen(rendered)
        self.assertEqual(len(visible), 1, visible)
        self.assertIn('already up to date (v1.2.3)', visible[0])
        self.assertNotIn('D A E C', rendered)
        self.assertNotIn('Checking installed runtime', '\n'.join(visible))

    def _assert_bare_published_same_version(self, out):
        from daecore.daemon import update as au

        plan = up.UpdatePlan(
            venv_root=Path('C:/u/pipx/venvs/daecore'),
            install_spec='daecore',
            current_version='1.2.3',
        )
        active = Path('C:/u/.daecore/runtime/daecore-1.2.3')
        # A recorded profile matching the active runtime: without one, the
        # first update legitimately adopts and records the profile — that is
        # convergence work, not a noop.
        from daecore.inference import profile as execution_profile

        execution_profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=execution_profile.get_profile('cpu.r3'),
            runtime_target=str(active),
            onnx_runtime_version='1.24.4',
            selection_reason='seeded for the noop case',
            verification_detail='seeded',
        )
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
             mock.patch('daecore.daemon.runtime.detect_seed_drift', return_value=None), \
             mock.patch.object(au, 'acquire_update_lock') as update_lock, \
             mock.patch(
                 'daecore.daemon.activation.run_update_transition') as transition, \
             mock.patch.object(up, '_run') as run, \
             mock.patch.object(up.sys, 'stdout', out):
            rc = up.cmd_update(self._args())
        self.assertEqual(rc, 0)
        self.assertIn('Daecore is already up to date', out.getvalue())
        self.assertNotIn('Success!', out.getvalue())
        poll.assert_called_once_with()
        update_lock.assert_called_once_with(activation.update_lock_path())
        update_lock.return_value.release.assert_called_once_with()
        transition.assert_not_called()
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
             mock.patch(
                 'daecore.daemon.activation.run_update_transition') as transition, \
             mock.patch.object(up, '_run', side_effect=_record):
            rc = up.cmd_update(self._args())
        self.assertEqual(rc, 0)
        transition.assert_not_called()
        self.assertTrue(any(c[-4:] == ['setup', '--refresh-templates', '--yes', '--force'] for c in calls), calls)
        self.assertEqual(len(calls), 1, calls)   # the setup refresh only — no install pipeline

    def test_current_runtime_artifact_publication_controls_the_update_verdict(self):
        from daecore.cli import exit_codes

        for artifact in ('relay', 'launcher'):
            for assessed in (True, False):
                for fails in (False, True):
                    with self.subTest(artifact=artifact, assessed=assessed, fails=fails):
                        with tempfile.TemporaryDirectory() as tmp:
                            root = Path(tmp) / 'runtime' / 'daecore-1'
                            self._write_execution_profile('cpu', root)
                            states = {
                                'relay': runtime.ArtifactState(True, True, 'current'),
                                'launcher': runtime.ArtifactState(True, True, 'current'),
                            }
                            states[artifact] = runtime.ArtifactState(
                                True, False, 'pending', assessed=assessed,
                            )
                            report = runtime.RuntimeArtifacts(root, **states)
                            published = root / f'{artifact}-published'

                            def publish(target, expected=root, fails=fails, published=published):
                                self.assertEqual(target, expected)
                                if fails:
                                    raise runtime.RuntimeCustodyError('publication refused')
                                published.parent.mkdir(parents=True, exist_ok=True)
                                published.write_bytes(b'published')

                            stdout, stderr = io.StringIO(), io.StringIO()
                            with mock.patch.object(runtime, 'current_target', return_value=root), \
                                 mock.patch.object(runtime, 'artifact_currency', return_value=report), \
                                 mock.patch.object(runtime, 'publish_relay' if artifact == 'relay'
                                                   else 'publish_seed_launcher', side_effect=publish), \
                                 mock.patch.object(up, '_venv_root', return_value=root), \
                                 mock.patch.object(up, '_templates_current', return_value=True), \
                                 mock.patch.object(up, '_remaining_reconcile_rules', return_value=[]), \
                                 mock.patch.object(up, '_assurance_intent_reconciliation_pending', return_value=False), \
                                 mock.patch.object(activation, 'run_update_transition') as transition, \
                                 mock.patch.object(up, '_run') as child, \
                                 mock.patch('sys.stdout', stdout), mock.patch('sys.stderr', stderr):
                                rc = up.cmd_update(self._args())

                            self.assertEqual(rc, exit_codes.FAILED if fails else exit_codes.OK)
                            self.assertEqual(published.exists(), not fails)
                            if fails:
                                self.assertIn('the MCP relay' if artifact == 'relay'
                                              else 'the Daecore command', stdout.getvalue())
                                self.assertIn('publication refused', stderr.getvalue())
                            transition.assert_not_called()
                            child.assert_not_called()

    def test_stale_template_refresh_failure_exits_nonzero(self):
        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_code_current', return_value=True), \
             mock.patch.object(up, '_templates_current', return_value=False), \
             mock.patch.object(up, '_remaining_reconcile_rules', return_value=[]), \
             mock.patch('daecore.daemon.activation.run_update_transition'), \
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
             mock.patch('daecore.daemon.activation.run_update_transition'), \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args())
        self.assertEqual(rc, 0)
        run.assert_not_called()
        self.assertEqual(len(probed), 1)

    def test_empty_reconcile_plan_exits_ok_without_warning(self):
        # Post-commit: when the NEW runtime's plan-only probe reports nothing
        # planned, the update stays clean OK — no 'reconcile pending' warn, no
        # reconcile subprocess, no nested screen.
        output = io.StringIO()
        with mock.patch('sys.stdout', output):
            rc, calls = self._run_full(remaining_rules=[])
        self.assertEqual(rc, 0)
        self.assertFalse(any(c and c[-1] == 'reconcile' for c in calls), calls)
        self.assertNotIn('data migration pending', output.getvalue())

    def test_current_code_routes_global_data_to_the_candidate_without_reinstall(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(up, '_code_current', return_value=True), \
                 mock.patch.object(up, '_templates_current', return_value=True), \
                 mock.patch.object(up, '_remaining_reconcile_rules', return_value=[_REFRESH_ACTION]) as probe, \
                 mock.patch.object(up.Path, 'cwd', return_value=cwd), \
                 mock.patch.object(up, '_converge_data_migrations', return_value=(True, None)) as converge, \
                 mock.patch('daecore.daemon.activation.run_update_transition') as install, \
                 mock.patch.object(up, '_run') as child:
                rc = up.cmd_update(self._args(no_restart=True, skip_models=True))
        self.assertEqual(rc, 0)
        install.assert_not_called()
        child.assert_not_called()
        self.assertEqual(probe.call_count, 1)
        self.assertEqual(converge.call_args.args[1], [_REFRESH_ACTION])
        self.assertIs(converge.call_args.kwargs['skip_models'], True)
        self.assertIs(converge.call_args.kwargs['restart_daemon'], False)
        self.assertIsNotNone(converge.call_args.kwargs['update_lock'])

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


if __name__ == '__main__':
    unittest.main()
