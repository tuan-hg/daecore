"""The `daecore update` adapter around the runtime-transition owner.

These tests cover planning, recovery, outcomes, and post-commit convergence.
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore import package_build, source_build
from daecore.cli.commands.update import command as up
from daecore.cli.commands.update import currency as update_currency
from daecore.cli.commands.update import stored_data as update_reconcile
from daecore.daemon import activation, embedding_transition, runtime, runtime_change, runtime_switch
from daecore.daemon.update import ownership as update_ownership
from daecore.daemon.update import state as update_state
from daecore.inference.hardware import ONNX_RUNTIME_VERSION

pytestmark = pytest.mark.usefixtures("runtime_replacement_authority")
_REFRESH_ACTION = update_reconcile.ReconcileAction('schema', ('refresh', '--all'))

# One representative detail per outcome status. The exact wording belongs to
# the owner; the adapter only has to carry it to the operator intact.
_OUTCOME_DETAIL = {
    'committed': 'the candidate pair is active and verified',
    'committed-incomplete': 'stored data is committed; startup or cleanup remains incomplete',
    'failed': 'candidate staging failed; the runtime pointer was not promoted',
    'failed-restored': 'RuntimeError: selected profile does not match the update candidate',
    'restoration-failed': 'the runtime pointer could not be returned',
    'refused-downgrade': (
        'the running daemon is 9.9.9 and the candidate runtime is 9.9.8'
    ),
    'refused-maintenance': 'lifecycle maintenance is active',
    'refused-state': 'the runtime pointer targets itself',
}


def _plan(version='9.9.9', *, current='9.9.8', source=None, **fields):
    """What a handover leaves for the runtime it built."""
    return update_currency.UpdatePlan(
        venv_root=Path('C:/u/pipx/venvs/daecore'), source=source, current_version=current,
        version=version, runtime_name=version, **fields,
    )


def _outcome(status, **kw):
    """Build one typed activation outcome with a status-appropriate detail."""
    kw.setdefault('detail', _OUTCOME_DETAIL[status])
    return runtime_switch.ActivationOutcome(status=status, **kw)


def _committed_transition(requests, promoted):
    def commit(request, **_kwargs):
        requests.append(request)
        state = update_state.update_state_from_payload(request.new_update_state)
        promoted[0] = Path(state.runtime_target)
        update_state.write_update_state(state)
        return _outcome('committed', target_dir=promoted[0])
    return commit


class CmdUpdateFlowTests:
    @pytest.fixture(autouse=True)
    def _deterministic_update_host(self):
        artifacts = runtime.RuntimeArtifacts(
            runtime_root=Path('runtime'),
            relay=runtime.ArtifactState(True, True, 'current in unit test'),
            launcher=runtime.ArtifactState(False, False, 'no launcher in unit test'),
        )
        from daecore.inference import profile as execution_profile
        from daecore.inference.profile import HardwareSnapshot

        execution_profile.invalidate_cache()
        from tests._helpers.execution_profile import write_execution_profile
        self._write_execution_profile = write_execution_profile
        self._write_execution_profile()
        # Deterministic hardware: a Windows x64 NVIDIA machine, so every
        # explicit mode is resolvable regardless of the test host. The real
        # resolver still decides from that snapshot.
        host = HardwareSnapshot(
            platform='win32',
            machine='AMD64',
            gpu_detected=True,
            gpu_detail='NVIDIA GeForce RTX 3060 Ti',
            gpu_vendor='nvidia',
        )
        resolve_requested = execution_profile.resolve_requested

        def resolve_on_the_test_host(requested_mode, hardware=None):
            return resolve_requested(requested_mode, hardware or host)

        patchers = (
            # These currency-only cases have no eligible GPU. Timing tests supply the entire device.
            mock.patch.object(execution_profile, 'probe_hardware',
                              return_value=HardwareSnapshot('win32', 'AMD64', False, None, None)),
            mock.patch.object(execution_profile, 'resolve_requested', resolve_on_the_test_host),
            mock.patch(
                'daecore.inference.hardware.inspect_runtime_identity',
                return_value=('cpu', ONNX_RUNTIME_VERSION),
            ),
            mock.patch(
                'daecore.inference.accelerator.verify_runtime_provider',
                return_value=(True, ''),
            ),
            mock.patch('daecore.daemon.candidate_checks.validate_runtime_candidate'),
            mock.patch.object(update_currency, 'build_plan', return_value=_plan('1.0.0', current='1.0.0')),
            mock.patch.object(update_currency, 'published_code_current', return_value=True),
            mock.patch(
                'daecore.daemon.runtime.artifact_currency',
                return_value=artifacts,
            ),
        )
        with contextlib.ExitStack() as stack:
            for patcher in patchers:
                stack.enter_context(patcher)
            yield
        execution_profile.invalidate_cache()

    def _args(self, **kw):
        base = {'source': None, 'check': False, 'full': False}
        base.update(kw)
        return Namespace(**base)

    def _run_full(self, *, remaining_rules=(), post_remaining_rules=(),
                  runtime_mode='cpu',
                  runtime_mode_error=None,
                  provider_results=((True, ''), (True, '')), run_override=None,
                  current_runtime_name=None, occupied_target_name=None, occupied_target_tracked=False,
                  latest_version='9.9.9', active_version='9.9.8', relay_repair=False,
                  served_compat_contract='__active__', profile_record=True,
                  status='committed', notes=(), reused_existing=False, repair=False,
                  maintenance_payload='__default__'):
        """Drive the adapter with its transaction owner mocked wholesale.

        `run_override` can replace one child-command result. The command runs
        outside any registered workspace or repository-local configuration.
        """
        calls: list[list[str]] = []
        requests: list[activation.UpdateActivationRequest] = []
        from daecore.reconcile import RECONCILE_RULES

        by_name = {rule.name: tuple(rule.command) for rule in RECONCILE_RULES}
        def to_actions(names):
            return [update_reconcile.ReconcileAction(name, by_name[name]) for name in names]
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
                occupied = runtime_root / occupied_target_name
                occupied.mkdir(parents=True)
                if occupied_target_tracked:
                    runtime.enroll_runtime(occupied)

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
                    update_state.update_state_from_payload(
                        request.new_update_state,
                    ).runtime_target,
                )
                if status == 'committed':
                    promoted_target[0] = transition_target
                    committed_targets.append(transition_target)
                    update_state.write_update_state(
                        update_state.update_state_from_payload(request.new_update_state),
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
                    update_currency, 'templates_current', return_value=True,
                ))
                patches.enter_context(mock.patch(
                    'daecore.daemon.runtime.publish_seed_launcher', return_value=None,
                ))
                patches.enter_context(mock.patch.object(
                    update_currency, 'published_code_current', return_value=repair or relay_repair,
                ))
                patches.enter_context(mock.patch(
                    'daecore.daemon.runtime_install.default_runtime_root',
                    return_value=runtime_root,
                ))
                patches.enter_context(mock.patch.object(
                    update_currency, 'venv_root_of', return_value=Path('C:/u/pipx/venvs/daecore'),
                ))
                patches.enter_context(mock.patch(
                    'daecore.daemon.runtime.current_target',
                    side_effect=lambda: promoted_target[0],
                ))
                patches.enter_context(mock.patch.object(
                    update_currency, 'build_plan', return_value=_plan(
                        latest_version, current=latest_version, repair_relay=relay_repair,
                    ),
                ))
                patches.enter_context(mock.patch(
                    'daecore.inference.hardware.inspect_runtime_identity',
                    return_value=(runtime_mode, ONNX_RUNTIME_VERSION),
                    side_effect=runtime_mode_error,
                ))
                patches.enter_context(mock.patch(
                    'daecore.daemon.candidate_checks.validate_runtime_candidate',
                    side_effect=RuntimeError('installed files need repair') if repair else None,
                ))
                patches.enter_context(mock.patch.object(
                    update_currency,
                    'installed_version',
                    side_effect=lambda path: (
                        latest_version
                        if Path(path) in committed_targets
                        else active_version
                    ),
                ))
                marker_mock = patches.enter_context(mock.patch(
                    'daecore.daemon.update.state.write_update_state',
                    wraps=update_state.write_update_state,
                ))
                probe_values = (
                    [remaining, to_actions(post_remaining_rules)]
                    if remaining
                    else [remaining]
                )
                probe_mock = patches.enter_context(mock.patch.object(
                    update_reconcile, 'remaining_reconcile_rules', side_effect=probe_values,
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
                    if served_compat_contract is embedding_transition._UNREADABLE_EMBEDDING_IDENTITY:
                        served = embedding_transition._UNREADABLE_EMBEDDING_IDENTITY
                    else:
                        served = None if served_compat_contract is None else embedding_transition.ServedEmbeddingIdentity(
                            str(served_compat_contract), 'CPUExecutionProvider', 'int8-cpu', 'int8-cpu', 7,
                        )
                    effect = {'side_effect': served_compat_contract} if isinstance(
                        served_compat_contract, BaseException,
                    ) else {'return_value': served}
                    patches.enter_context(mock.patch.object(embedding_transition, 'index_embedding_identity', **effect))
                rc = up.cmd_update(self._args())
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

    def _run_locked(self, *, update_lock='__real__'):
        """Drive `cmd_update` up to its currency probe and record the order.

        `update_lock` is what acquiring the update lock returns. The returned
        order list proves the lock is held before any currency probe.
        """
        order: list[str] = []
        lock = mock.Mock()
        lock.release.side_effect = lambda: order.append('release')

        def _acquire(_path):
            order.append('lock')
            return lock if update_lock == '__real__' else update_lock

        def _currency(_version, _current):
            order.append('currency')
            return True

        stderr, stdout = io.StringIO(), io.StringIO()
        with mock.patch.object(
                 update_currency, 'venv_root_of', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch(
                 'daecore.daemon.update.ownership.acquire_update_lock', side_effect=_acquire,
             ) as acquire, \
             mock.patch.object(update_currency, 'published_code_current', side_effect=_currency), \
             mock.patch.object(update_currency, 'templates_current', return_value=True), \
             mock.patch.object(update_reconcile, 'remaining_reconcile_rules', return_value=[]), \
             mock.patch.object(
                 runtime_change, 'assurance_intent_pending', return_value=False), \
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

    def test_update_repairs_the_recorded_profile_with_a_published_version(self):
        # Repair the recorded profile, using the release version for pip.
        rc, _calls = self._run_full(
            runtime_mode='cuda',
            provider_results=((False, 'CPU only'), (True, '')),
        )

        assert rc == 0
        assert self._install_versions == ['9.9.9+cuda']
        assert self._install_requirements == ['9.9.9']
        assert self._requests[0].requested_mode == 'cuda'

    def test_same_version_relay_repair_still_runs_the_update_transaction(self):
        rc, _ = self._run_full(active_version='9.9.9', current_runtime_name='daecore-9.9.9+cpu',
                               relay_repair=True)
        assert rc == 0
        assert self._install_versions == ['9.9.9']
        assert self._install_requirements == ['9.9.9']

    def test_matching_accelerator_does_not_suffix_the_target(self):
        # cuda requested while the runtime already serves cuda: nothing is
        # pending, so the target dir stays unsuffixed.
        rc, _calls = self._run_full(
            runtime_mode='cuda',
            provider_results=((True, ''), (True, '')),
        )

        assert rc == 0
        assert self._install_versions == ['9.9.9']

    def test_explicit_update_may_cross_a_breaking_version(self):
        rc, _calls = self._run_full(latest_version='10.0.0', active_version='9.9.9')

        assert rc == 0
        assert self._install_versions == ['10.0.0']
        assert self._install_requirements == ['10.0.0']

    def test_matching_provider_with_wrong_runtime_contract_is_rebuilt(self):
        rc, _calls = self._run_full(
            runtime_mode='vulkan',
            provider_results=((False, 'wrong runtime version'), (True, '')),
            current_runtime_name='daecore-9.9.9',
        )

        assert rc == 0
        assert self._install_versions == ['9.9.9+vulkan']

    def test_recorded_profile_repairs_an_unprobeable_active_runtime(self):
        rc, _calls = self._run_full(
            runtime_mode='vulkan',
            runtime_mode_error=RuntimeError('onnxruntime cannot import'),
            provider_results=((False, 'onnxruntime cannot import'), (True, '')),
        )

        assert rc == 0
        assert self._install_versions == ['9.9.9+vulkan']

    def test_broken_active_flavor_rebuilds_into_a_fresh_sibling(self):
        rc, _calls = self._run_full(
            runtime_mode='vulkan',
            provider_results=((False, 'wrong runtime version'), (True, '')),
            current_runtime_name='daecore-9.9.9+vulkan',
        )

        assert rc == 0
        # The active directory cannot be rebuilt in place; the sibling takes
        # the shortest suffix so the deepest installed file stays inside the
        # classic Windows path limit.
        assert self._install_versions == ['9.9.9+vulkan.r1']

    @pytest.mark.parametrize('tracked', [True, False], ids=['owned', 'unknown-use'])
    def test_inactive_flavor_is_reclaimed_only_with_tracked_process_use(self, tracked):
        # An owned abandoned build is reusable after retirement. A legacy
        # directory cannot establish safe deletion and keeps its own name.
        rc, _calls = self._run_full(
            runtime_mode='vulkan',
            provider_results=((False, 'wrong runtime version'), (True, '')),
            current_runtime_name='daecore-9.9.8',
            occupied_target_name='daecore-9.9.9+vulkan',
            occupied_target_tracked=tracked,
        )

        assert rc == 0
        assert self._install_versions == ['9.9.9+vulkan' + ('' if tracked else '.r1')]

    def test_the_activation_request_restarts_daecore_and_names_the_predecessor(self):
        rc, _calls = self._run_full()

        assert rc == 0
        request = self._requests[0]
        assert request.restart_daemon
        assert str(request.predecessor_exe).endswith('daecore.exe') or str(request.predecessor_exe).endswith('daecore')

    def test_a_source_plan_gives_the_transition_its_wheels(self):
        # The handover built the wheels. The owner gets a REAL pip_install
        # closure over them for any runtime it adds beside the built one.
        # Distinct from the published plan below, whose pip_install is None so
        # the owner's own default seam resolves `daecore==<version>`.
        requests: list = []
        installed: list = []
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            src = ws / 'src-tree'
            package = src / 'src' / 'daecore'
            package.mkdir(parents=True)
            (src / 'pyproject.toml').write_text('[project]\n', encoding='utf-8')
            (package / '__init__.py').write_text('', encoding='utf-8')
            wheel = str(ws / 'daecore-9.9.9-py3-none-any.whl')
            promoted = [None]

            def activate(request, **kwargs):
                request.pip_install(ws / 'candidate', request.candidate_version)
                return _committed_transition(requests, promoted)(request, **kwargs)

            with mock.patch.object(update_currency, 'build_plan', return_value=_plan(source=str(src), wheels=(wheel,))), \
                 mock.patch('daecore.daemon.runtime.current_target', side_effect=lambda: promoted[0]), \
                 mock.patch('daecore.daemon.activation.run_update_transition', side_effect=activate), \
                 mock.patch('daecore.package_install.install_runtime',
                            side_effect=lambda _python, *, wheels: installed.extend(wheels)), \
                 mock.patch('daecore.inference.hardware.detect_runtime_mode', return_value='cpu'), \
                 mock.patch.object(update_currency, 'installed_version', return_value='9.9.9'), \
                 mock.patch.object(update_reconcile, 'remaining_reconcile_rules', return_value=[]), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', return_value=0):
                rc = up.cmd_update(self._args(source=str(src)))
            assert rc == 0
            assert requests[0].pip_install is not None
            assert installed == [wheel]

    def test_an_installed_tree_builds_its_wheels_when_its_update_needs_a_new_runtime(self):
        # The handover builds nothing for a tree already installed. A repair or an
        # accelerator change beside it still needs the tree's wheels, so the runtime
        # builds them into the handover's staging folder before anything installs.
        requests: list = []
        installed: list = []
        builds: list = []
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            src = ws / 'src-tree'
            package = src / 'src' / 'daecore'
            package.mkdir(parents=True)
            (src / 'pyproject.toml').write_text('[project]\n', encoding='utf-8')
            (package / '__init__.py').write_text('', encoding='utf-8')
            wheel = str(ws / 'wheels' / 'daecore-9.9.9-py3-none-any.whl')
            promoted = [None]

            def build(tree, wheel_dir, **_kwargs):
                builds.append((Path(tree), wheel_dir))
                return source_build.SourceWheels((wheel,), '9.9.9', None, None, ())

            def activate(request, **kwargs):
                request.pip_install(ws / 'candidate', request.candidate_version)
                return _committed_transition(requests, promoted)(request, **kwargs)

            with mock.patch.object(update_currency, 'build_plan', return_value=_plan(source=str(src))), \
                 mock.patch('daecore.source_build.build_wheels', side_effect=build), \
                 mock.patch('daecore.package_install.require_uv', return_value='uv'), \
                 mock.patch('daecore.daemon.runtime.current_target', side_effect=lambda: promoted[0]), \
                 mock.patch('daecore.daemon.activation.run_update_transition', side_effect=activate), \
                 mock.patch('daecore.package_install.install_runtime',
                            side_effect=lambda _python, *, wheels: installed.extend(wheels)), \
                 mock.patch('daecore.inference.hardware.detect_runtime_mode', return_value='cpu'), \
                 mock.patch.object(update_currency, 'installed_version', return_value='9.9.9'), \
                 mock.patch.object(update_reconcile, 'remaining_reconcile_rules', return_value=[]), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', return_value=0):
                rc = up.cmd_update(self._args(source=str(src), handover=str(ws / 'update-plan.json')))
            assert rc == 0
            assert builds == [(src, ws / 'wheels')]
            assert requests[0].wheels == (wheel,)
            assert installed == [wheel]

    def test_build_events_from_the_handover_reach_the_event_log(self):
        events = ({'kind': 'update.core_reuse', 'disposition': 'cached'},
                  {'kind': 'update.build_component', 'component': 'openssl', 'duration_ms': 12})
        with mock.patch('daecore.daemon.maintenance.events.emit_maintenance_event') as emit, \
             mock.patch.object(update_currency, 'build_plan', return_value=_plan(events=events)), \
             mock.patch('daecore.daemon.runtime.current_target', side_effect=RuntimeError('stop')), \
             pytest.raises(RuntimeError, match='stop'):
            up.cmd_update(self._args())
        assert emit.call_args_list == [
            mock.call(kind='update.core_reuse', disposition='cached'),
            mock.call(kind='update.build_component', component='openssl', duration_ms=12),
        ]

    def test_a_core_built_this_run_is_published_only_for_a_selected_runtime_that_records_it(self, subtests):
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
            with subtests.test(status=status, recorded=recorded, reused=reused):
                self._assert_core_publication(status, recorded=recorded, reused=reused, published=published)

    def _assert_core_publication(self, status, *, recorded, reused, published):
        work = Path('C:/fake/staging/wheels')
        wheel = work / 'daecore_core-9.9.9-cp312-cp312-win_amd64.whl'
        built = {
            'wheels': (str(work / 'daecore-9.9.9-py3-none-any.whl'), str(wheel)), 'core_identity': 'f' * 64,
            'core_built': str(wheel),
        }
        promoted = [None]

        def transition(request, **_kwargs):
            if status == 'failed':
                return _outcome(status)
            state = update_state.update_state_from_payload(request.new_update_state)
            promoted[0] = Path(state.runtime_target)
            promoted[0].mkdir(parents=True, exist_ok=True)
            if recorded is not None:
                package_build.record_core_identity(promoted[0], recorded)
            update_state.write_update_state(state)
            return _outcome(status, target_dir=promoted[0], reused_existing=reused)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            src = ws / 'src-tree'
            src.mkdir()
            (src / 'pyproject.toml').write_text('[project]\n', encoding='utf-8')
            package = src / 'src' / 'daecore'
            package.mkdir(parents=True)
            (package / '__init__.py').write_text('', encoding='utf-8')
            with mock.patch.object(update_currency, 'build_plan', return_value=_plan(source=str(src), **built)), \
                 mock.patch('daecore.daemon.runtime.current_target', side_effect=lambda: promoted[0]), \
                 mock.patch('daecore.daemon.activation.run_update_transition', side_effect=transition), \
                 mock.patch.object(package_build, 'store_core_wheel', return_value=None) as store, \
                 mock.patch('daecore.inference.hardware.detect_runtime_mode', return_value='cpu'), \
                 mock.patch.object(update_currency, 'installed_version', return_value='9.9.9'), \
                 mock.patch.object(update_reconcile, 'remaining_reconcile_rules', return_value=[]), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', return_value=0):
                rc = up.cmd_update(self._args(source=str(src)))
        assert (rc == 0) == (status == 'committed')
        assert store.call_args_list == ([mock.call('f' * 64, wheel)] if published else [])

    def test_published_spec_never_builds_a_wheel_and_passes_no_pip_install_override(self):
        # A published plan names no wheels. The owner must get pip_install=None
        # so its OWN default seam installs `daecore==<version>`.
        requests: list = []
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            promoted = [None]

            with mock.patch.object(update_currency, 'build_plan', return_value=_plan()), \
                 mock.patch(
                     'daecore.daemon.runtime.current_target',
                     side_effect=lambda: promoted[0],
                 ), \
                 mock.patch(
                     'daecore.daemon.activation.run_update_transition',
                     side_effect=_committed_transition(requests, promoted),
                 ), \
                 mock.patch.object(update_currency, 'published_code_current', return_value=False), \
                 mock.patch('daecore.__version__', '9.9.8'), \
                 mock.patch(
                     'daecore.inference.hardware.detect_runtime_mode',
                     return_value='cpu',
                 ), \
                 mock.patch.object(update_currency, 'installed_version', return_value='9.9.9'), \
                 mock.patch.object(update_reconcile, 'remaining_reconcile_rules', return_value=[]), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', return_value=0):
                rc = up.cmd_update(self._args())
            assert rc == 0
            assert requests[0].pip_install is None

    def test_a_published_update_ignores_a_source_folder_named_after_the_package(self, tmp_path, monkeypatch):
        # A clone's parent folder holds a `daecore` folder. The plan names no source, so the release is installed.
        package = tmp_path / 'daecore' / 'src' / 'daecore'
        package.mkdir(parents=True)
        (package / '__init__.py').write_text('', encoding='utf-8')
        monkeypatch.chdir(tmp_path)
        with mock.patch('daecore.source_build.build_wheels', side_effect=AssertionError('built the folder')):
            rc, _calls = self._run_full()
        assert rc == 0
        assert self._requests[0].pip_install is None
        assert self._requests[0].new_update_state['source_kind'] == 'published'

    def test_a_source_that_disappeared_is_refused_instead_of_replaced_by_the_release(self, tmp_path, capsys):
        from daecore import exit_codes

        gone = str(tmp_path / 'gone')
        with mock.patch.object(update_currency, 'build_plan', return_value=_plan(source=gone)), \
             mock.patch('daecore.daemon.activation.run_update_transition') as transition:
            rc = up.cmd_update(self._args(source=gone))
        assert rc == exit_codes.FAILED
        transition.assert_not_called()
        assert f'{gone} is no longer a source tree' in capsys.readouterr().err

    # --- Rendering one typed outcome per status. ---

    def test_committed_transition_publishes_the_receipt_and_converges_hosts(self):
        output = io.StringIO()
        with mock.patch('sys.stdout', output):
            rc, calls = self._run_full()

        assert rc == 0
        assert self._transition_calls == 1
        assert self._marker_writes == 1
        assert 'Updated' in output.getvalue()
        assert any(c[-3:] == ['setup', '--refresh-templates', '--yes'] for c in calls), calls

    def test_update_that_adopts_a_prepared_runtime_reads_as_an_ordinary_update(self):
        # Reusing a runtime an earlier attempt prepared is internal; the screen says only that it updated.
        output = io.StringIO()
        with mock.patch('sys.stdout', output):
            rc, _calls = self._run_full(reused_existing=True)

        assert rc == 0
        assert 'Updated' in output.getvalue()
        assert 'reused' not in output.getvalue().lower()

    def test_failed_transition_names_the_activation_failure_without_a_receipt(self):
        from daecore import exit_codes

        stderr = io.StringIO()
        with mock.patch.object(up.sys, 'stderr', stderr):
            rc, calls = self._run_full(
                status='failed', notes=('a staged candidate was left behind',),
            )

        assert rc == exit_codes.FAILED
        rendered = stderr.getvalue()
        assert 'Could not switch installations' in rendered
        assert 'a staged candidate was left behind' in rendered
        assert self._marker_writes == 0
        assert calls == []

    def test_failed_restored_transition_writes_no_update_state(self, capsys):
        from daecore import exit_codes

        rc, calls = self._run_full(status='failed-restored')

        assert rc == exit_codes.FAILED
        # A restored predecessor still serves the pair the receipt would have
        # named, so no provenance may be recorded and nothing may converge.
        assert self._marker_writes == 0
        assert calls == []
        rendered = capsys.readouterr().out
        from tests.term.shape import closing_verdicts
        assert any(row.startswith('Update failed \u2014 Previous installation restored') for row in closing_verdicts(rendered))
        assert 'Installation verified' not in rendered

    def test_restoration_failure_is_not_rendered_as_an_ordinary_failure(self):
        from daecore import exit_codes

        stderr = io.StringIO()
        with mock.patch.object(up.sys, 'stderr', stderr):
            rc, _calls = self._run_full(status='restoration-failed')

        assert rc == exit_codes.FAILED
        rendered = stderr.getvalue()
        assert 'previous installation was not fully restored' in rendered
        # One ordered fix: the next update resumes the recovery, and Doctor is the fallback.
        assert 'fix: run `daecore update`; if it fails again, run `daecore doctor`' in rendered
        assert rendered.count('fix:') == 1
        assert 'Could not switch installations' not in rendered
        assert 'the previous version was restored' not in rendered
        assert self._marker_writes == 0


    def test_refused_downgrade_names_the_older_candidate(self):
        from daecore import exit_codes

        stderr = io.StringIO()
        with mock.patch.object(up.sys, 'stderr', stderr):
            rc, _calls = self._run_full(status='refused-downgrade')

        assert rc == exit_codes.FAILED
        rendered = stderr.getvalue()
        assert 'Older version refused' in rendered
        assert 'the candidate runtime is 9.9.8' in rendered
        assert self._marker_writes == 0

    def test_refused_state_reports_an_activation_refusal(self):
        from daecore import exit_codes

        stderr = io.StringIO()
        with mock.patch.object(up.sys, 'stderr', stderr):
            rc, _calls = self._run_full(status='refused-state')

        assert rc == exit_codes.FAILED
        assert 'Could not switch installations' in stderr.getvalue()
        assert 'downgrade' not in stderr.getvalue()

    def test_refused_maintenance_emits_the_owner_lifecycle_payload(self):
        """The external lifecycle lease linearizes update against uninstall.

        A maintenance owner's refusal is a machine-readable state, not a
        rendered failure line: the adapter forwards the owner's own decision
        payload verbatim so a host can act on it.
        """
        from daecore import exit_codes

        stderr = io.StringIO()
        with mock.patch.object(up.sys, 'stderr', stderr):
            rc, _calls = self._run_full(status='refused-maintenance')

        assert rc == exit_codes.FAILED
        payload = json.loads(stderr.getvalue().strip())
        assert payload['kind'] == 'daecore.lifecycle.maintenance'
        assert payload['mode'] == 'maintenance'
        assert payload['operation'] == 'uninstall'
        assert self._marker_writes == 0

    def test_refusal_without_a_payload_still_declares_the_update_operation(self):
        stderr = io.StringIO()
        with mock.patch.object(up.sys, 'stderr', stderr):
            self._run_full(status='refused-maintenance', maintenance_payload=None)

        payload = json.loads(stderr.getvalue().strip())
        assert payload['operation'] == 'update'
        assert payload['active']
        assert payload['retryable']
        assert payload['reason'] == _OUTCOME_DETAIL['refused-maintenance']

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
             mock.patch.object(up.update_receipt, 'render_receipt') as receipt:
            rc, _calls = self._run_full()

        assert rc == 0
        assert events == ['clock', 'clock']
        assert receipt.call_args.args[0].elapsed == '5.0s'

    # --- Post-commit convergence: still the installation's, not the pair's. ---



    def test_a_same_release_rebuild_explains_its_purpose_through_the_verdict(self, capsys):
        rc, _ = self._run_full(active_version='9.9.9', current_runtime_name='daecore-9.9.9', repair=True)
        assert rc == 0
        shown = capsys.readouterr().out
        assert 'index offered v9.9.9' in shown and 'selected v9.9.9' in shown
        assert 'Repairing v9.9.9' in shown and 'Repaired v9.9.9' in shown
        assert 'new version' not in shown.lower()

    def test_interactive_update_closes_with_one_logo_and_the_new_version(self):
        from tests.cli.test_update_progress_composition import _InteractiveStream
        output = _InteractiveStream()
        # The layout is asserted on plain text; colour adds live redraw frames.
        with mock.patch('sys.stdout', output), mock.patch.dict('os.environ', {'NO_COLOR': '1'}):
            rc, _ = self._run_full(remaining_rules=['schema'])
        rendered = output.getvalue()
        assert rc == 0
        # One logo closes the flow, with the new version beside it. Without
        # animation the install step's own line names the version as well.
        logo_line = 'Daecore v9.9.8 → v9.9.9'
        assert rendered.count(logo_line) == 1
        assert rendered.index('Updating from ') < rendered.index(logo_line) < rendered.rindex('Updated')

    def test_required_migration_finishes_inside_one_update_verdict(self):
        output = io.StringIO()
        with mock.patch('sys.stdout', output):
            rc, calls = self._run_full(remaining_rules=['schema'])

        assert rc == 0
        assert not any('refresh' in c or 'reclassify' in c for c in calls), calls
        rendered = output.getvalue()
        assert sum(line.startswith('Updating from ') for line in rendered.splitlines()) == 1
        assert '  daecore reconcile' not in rendered
        assert 'data migration pending' not in rendered
        assert 'Updated' in rendered







    def test_no_workspace_still_checks_installation_data(self):
        # Package-data currency belongs to the installation, not cwd. The
        # global probe runs even when update is launched from an unrelated dir.
        rc, calls = self._run_full()
        assert rc == 0
        assert any(c[-3:] == ['setup', '--refresh-templates', '--yes'] for c in calls), calls
        assert len(self._requests) == 1
        assert not any('refresh' in c for c in calls)


    def test_host_step_renders_setup_not_install_bootstrap(self):
        # The host-config step must pass exact ownership-derived hosts with
        # `--yes` (templates
        # only) — NOT the 5-verb `install` bootstrap that prepares models + runs a
        # full re-embed. The latter was the 7m45s "host templates" regression.
        rc, calls = self._run_full()
        assert rc == 0
        assert any(c[-3:] == ['setup', '--refresh-templates', '--yes'] for c in calls), calls
        assert not any(len(c) == 2 and c[1] == 'install' for c in calls), calls

    def test_behind_a_finished_uninstall_update_leaves_agent_files_to_setup(self, capsys):
        # Focused setup is refused behind the block, so a refresh would fail the update and name a
        # command that is refused too. Full setup rewrites the agent files when it lifts the block.
        from tests.setup.test_install_liveness import finished_uninstall

        finished_uninstall()

        rc, calls = self._run_full()

        assert rc == 4
        assert self._transition_calls == 1
        assert not any('setup' in c for c in calls), calls
        shown = capsys.readouterr().out
        assert 'installed' in shown and 'daecore setup' in shown
        assert 'previous uninstall' in shown and 'install it again' not in shown
        assert 'starts on the next tool call' not in shown and '✓ Updated' not in shown

    def test_host_refresh_failure_never_unwinds_the_committed_pair(self, capsys):
        # Host wiring can fail after the pair is committed. The update must
        # report failure while still recording the runtime that is now
        # current — a defect after commit is corrected forward, never rolled
        # back — so a retry repairs templates instead of reinstalling code.
        rc, _calls = self._run_full(
            run_override=lambda cmd: 9 if 'setup' in cmd else None,
        )
        assert rc != 0
        assert self._marker_writes == 1
        assert self._transition_calls == 1
        rendered = capsys.readouterr().out
        assert 'Update applied; completion needs attention' in rendered
        assert 'Installation verified' not in rendered

    # --- Refusals and adoption before any transition starts. ---

    def test_unrecorded_profile_and_missing_index_stamps_stay_owned_by_the_candidate(self):
        rc, _calls = self._run_full(
            runtime_mode='vulkan',
            current_runtime_name='daecore-9.9.8+vulkan',
            provider_results=((True, 'provider execution probe'),),
            profile_record=False,
            served_compat_contract=embedding_transition._UNREADABLE_EMBEDDING_IDENTITY,
        )
        assert rc == 0
        assert self._transition_calls == 1
        # The transition is isolated by this adapter fixture. No profile was
        # written in the live predecessor before that owner acquired its fence.
        assert self._profile_after is None

    # --- The update lock, before any currency reasoning. ---

    def test_currency_runs_under_the_update_lock(self):
        result = self._run_locked()

        assert result.rc == 0
        assert result.order[:2] == ['lock', 'currency']
        assert result.order[-1] == 'release'
        result.acquire.assert_called_once_with(update_ownership.update_lock_path())
        result.transition.assert_not_called()

    def test_command_lock_spans_post_commit_convergence(self):
        released = False
        lock = mock.Mock()
        def release():
            nonlocal released
            released = True
        lock.release.side_effect = release

        def run(_cmd):
            assert not released

        with mock.patch.object(update_ownership, 'acquire_update_lock', return_value=lock):
            rc, _calls = self._run_full(run_override=run)
        assert rc == 0
        assert released

    def test_update_lock_contention_refuses_before_currency(self):
        from daecore import exit_codes

        result = self._run_locked(update_lock=None)

        assert result.rc == exit_codes.FAILED
        assert result.order == ['lock']
        assert 'Another daecore update is already in flight' in result.stderr
        result.transition.assert_not_called()

    # --- Currency: nothing to install, or nothing to do at all. ---

    def test_up_to_date_short_circuits_before_any_transition(self):
        with mock.patch.object(update_currency, 'venv_root_of', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(update_currency, 'code_current', return_value=True), \
             mock.patch.object(update_currency, 'templates_current', return_value=True), \
             mock.patch.object(update_reconcile, 'remaining_reconcile_rules', return_value=[]), \
             mock.patch(
                 'daecore.daemon.activation.run_update_transition') as transition, \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args())
        assert rc == 0
        transition.assert_not_called()  # nothing stale -> no transaction at all
        run.assert_not_called()         # ...nor any convergence child

    def test_bare_published_same_version_is_a_true_noop(self):
        out = io.StringIO()
        self._assert_bare_published_same_version(out, offered='1.2.2')
        assert 'index offered v1.2.2' in out.getvalue() and '(v1.2.3)' in out.getvalue()

    def test_a_current_installation_still_names_a_timing_it_cannot_repeat(self):
        from daecore.inference import profile as execution_profile
        from daecore.inference.hardware import GpuHardware
        from tests._helpers.gpu_timing import gpu_timing

        iris = 'Intel(R) Iris(R) Xe Graphics'
        execution_profile.speed_check_path().parent.mkdir(parents=True, exist_ok=True)
        execution_profile.write_speed_check(gpu_timing(adapter=iris, driver='32.0.101.7095', stale=True))
        out = io.StringIO()
        # The adapter is unavailable, so a stale check still needs the re-check command.
        with mock.patch('daecore.inference.hardware.detect_gpu_hardware',
                        return_value=GpuHardware(False, None)):
            self._assert_bare_published_same_version(out)
        assert 'GPU timing out of date' in out.getvalue()
        assert 'daecore setup --accelerator auto' in out.getvalue()

    def test_interactive_noop_leaves_only_the_current_version_verdict(self):
        import os

        from tests.cli.test_update_progress_composition import _InteractiveStream
        from tests.term.shape import terminal_screen

        out = _InteractiveStream()
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}):
            self._assert_bare_published_same_version(out)
        rendered = out.getvalue()
        visible = terminal_screen(rendered)
        assert len(visible) == 1, visible
        assert 'already up to date (v1.2.3)' in visible[0]
        assert 'D A E C' not in rendered
        assert 'Checking the installed version' not in '\n'.join(visible)

    def _assert_bare_published_same_version(self, out, offered='1.2.3'):
        from daecore import decoder_activation
        from daecore.daemon import candidate_checks
        from daecore.daemon.update import ownership as update_ownership

        plan = _plan(offered, current='1.2.3')
        active = Path('C:/u/.daecore/runtime/daecore-1.2.3')
        # A recorded profile matching the active runtime: without one, the
        # first update legitimately adopts and records the profile — that is
        # convergence work, not a noop.
        from daecore.inference import profile as execution_profile

        execution_profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=execution_profile.get_profile('cpu.r4'),
            runtime_target=str(active),
            onnx_runtime_version=ONNX_RUNTIME_VERSION,
            selection_reason='seeded for the noop case',
            verification_detail='seeded',
        )
        with mock.patch.object(update_currency, 'build_plan', return_value=plan), \
             mock.patch('daecore.daemon.runtime.current_target', return_value=active), \
             mock.patch.object(update_currency, 'installed_version', return_value='1.2.3'), \
             mock.patch(
                 'daecore.inference.hardware.detect_runtime_mode',
                 return_value='cpu',
             ), \
             mock.patch(
                 'daecore.inference.accelerator.verify_runtime_provider',
                 return_value=(True, ''),
             ), \
             mock.patch.object(candidate_checks, 'validate_runtime_candidate'), \
             mock.patch.object(decoder_activation, 'enroll_reader', wraps=decoder_activation.enroll_reader) as enroll, \
             mock.patch.object(update_currency, 'templates_current', return_value=True), \
             mock.patch.object(update_reconcile, 'remaining_reconcile_rules', return_value=[]), \
             mock.patch.object(runtime_change, 'assurance_intent_pending', return_value=False), \
             mock.patch.object(update_ownership, 'acquire_update_lock') as update_lock, \
             mock.patch(
                 'daecore.daemon.activation.run_update_transition') as transition, \
             mock.patch.object(up, '_run') as run, \
             mock.patch.object(up.sys, 'stdout', out):
            rc = up.cmd_update(self._args())
        assert rc == 0
        assert 'Daecore is already up to date' in out.getvalue()
        enroll.assert_called_once_with(active)
        assert 'Updated' not in out.getvalue()
        update_lock.assert_called_once_with(update_ownership.update_lock_path())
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

        with mock.patch.object(update_currency, 'venv_root_of', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(update_currency, 'code_current', return_value=True), \
             mock.patch.object(update_currency, 'templates_current', return_value=False), \
             mock.patch.object(update_reconcile, 'remaining_reconcile_rules', return_value=[]), \
             mock.patch(
                 'daecore.daemon.activation.run_update_transition') as transition, \
             mock.patch.object(up, '_run', side_effect=_record):
            rc = up.cmd_update(self._args())
        assert rc == 0
        transition.assert_not_called()
        assert any(c[-3:] == ['setup', '--refresh-templates', '--yes'] for c in calls), calls
        assert len(calls) == 1, calls   # the setup refresh only — no install pipeline

    def test_a_configuration_refresh_still_names_a_timing_it_cannot_repeat(self):
        from daecore.inference import profile as execution_profile
        from daecore.inference.hardware import GpuHardware
        from tests._helpers.gpu_timing import gpu_timing

        iris = 'Intel(R) Iris(R) Xe Graphics'
        execution_profile.write_activation(
            requested_mode='auto', requested_source='auto', profile=execution_profile.get_profile('cpu.r4'),
            runtime_target=None, onnx_runtime_version=ONNX_RUNTIME_VERSION, selection_reason='setup timed the GPU',
            verification_detail='seeded')
        execution_profile.write_speed_check(gpu_timing(adapter=iris, driver='32.0.101.7095', stale=True))
        out = io.StringIO()
        with mock.patch.object(update_currency, 'venv_root_of', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(update_currency, 'code_current', return_value=True), \
             mock.patch.object(update_currency, 'templates_current', return_value=False), \
             mock.patch.object(update_reconcile, 'remaining_reconcile_rules', return_value=[]), \
             mock.patch('daecore.daemon.activation.run_update_transition') as transition, \
             mock.patch('daecore.inference.hardware.detect_gpu_hardware',
                        return_value=GpuHardware(False, None)), \
             mock.patch.object(up, '_run', return_value=0), \
             mock.patch.object(up.sys, 'stdout', out):
            rc = up.cmd_update(self._args())
        assert rc == 0
        transition.assert_not_called()
        assert 'GPU timing out of date' in out.getvalue()
        assert 'daecore setup --accelerator auto' in out.getvalue()

    def _run_models(self, *, step=0, running=True, restarted=True, mode='cpu', calls=None, stop_error=None, **args):
        """Run `update --models`, which never resolves an update source, and
        return its code with the daemon stops, model steps and restarts in
        order, each marked when any other start of Daecore was refused."""
        from daecore.lifecycle_gate import read_lifecycle_decision
        from daecore.relay_support.protocol import MODEL_REPAIR_COMMAND

        calls = [] if calls is None else calls

        def note(name):
            calls.append(name + (' (starts refused)' if read_lifecycle_decision().active else ''))

        def prepare(_args, **kwargs):
            assert kwargs == {'rerun': MODEL_REPAIR_COMMAND}
            note('prepare')
            if isinstance(step, BaseException):
                raise step
            return step

        def stop():
            note('stop')
            if stop_error is not None:
                raise stop_error
            return running

        with mock.patch.object(update_currency, 'build_plan', side_effect=AssertionError('resolved a source')), \
             mock.patch.object(update_currency, 'installation_fenced_for_update', return_value=False), \
             mock.patch('daecore.cli.commands.models.cmd_models_prepare', side_effect=prepare), \
             mock.patch('daecore.daemon.runtime_switch.restart_runtime_daemon',
                        side_effect=lambda _exe: note('restart') or restarted), \
             mock.patch('daecore.daemon.activation.request_daemon_stop', side_effect=stop), \
             mock.patch('daecore.inference.profile.active_profile',
                        return_value=SimpleNamespace(profile=SimpleNamespace(mode=mode))), \
             mock.patch('daecore.daemon.status.build_snapshot', return_value={'alive': running}):
            rc = up.cmd_update(self._args(models=True, **args))
        return rc, calls

    @pytest.mark.parametrize('running', [True, False])
    def test_models_repairs_without_an_update_source_then_restarts(self, running):
        rc, calls = self._run_models(running=running)

        # Daecore loads models only when it starts: only a running daemon restarts.
        assert (rc, calls) == (0, ['prepare', 'restart'] if running else ['prepare'])

    def test_models_returns_the_model_step_code_or_a_failed_restart(self):
        from daecore import exit_codes

        assert self._run_models(step=exit_codes.PARTIAL)[0] == exit_codes.PARTIAL
        assert self._run_models(step=exit_codes.FAILED) == (exit_codes.FAILED, ['prepare'])
        assert self._run_models(restarted=False)[0] == exit_codes.FAILED

    @pytest.mark.parametrize('step', [0, 1])
    @pytest.mark.parametrize('running', [True, False])
    def test_models_on_a_gpu_profile_test_with_daecore_stopped(self, step, running):
        # A running daemon holds its models in GPU memory, which could fail the
        # test. No start can bring one up during the test, a running one stops
        # first, and it starts again even when the test fails.
        rc, calls = self._run_models(step=step, running=running, mode='cuda')

        restart = ['restart'] if running else []
        stop = ['stop (starts refused)'] if running else []
        assert (rc, calls) == (step, stop + ['prepare (starts refused)'] + restart)

    @pytest.mark.parametrize('mode', ['cpu', 'cuda'])
    def test_models_restarts_a_stopped_daecore_when_the_model_step_errors(self, mode):
        calls = []
        with pytest.raises(RuntimeError, match='probe crashed'):
            self._run_models(step=RuntimeError('probe crashed'), mode=mode, calls=calls)

        # Only a Daecore this step stopped starts again; a running one keeps its models.
        assert calls == (['stop (starts refused)', 'prepare (starts refused)', 'restart']
                         if mode == 'cuda' else ['prepare'])

    def test_models_hands_a_failed_lifecycle_lock_to_the_command_boundary(self):
        from daecore._exclusive_lock import LifecycleLockError

        calls = []
        with mock.patch('daecore.lifecycle_gate.acquire_lifecycle_lease',
                        side_effect=LifecycleLockError('lifecycle lease', 13, 5)), pytest.raises(LifecycleLockError):
            self._run_models(mode='cuda', calls=calls)
        assert calls == []

    @pytest.mark.parametrize('error', [RuntimeError('the pidfile changed ownership'), OSError('pidfile in use')])
    def test_models_starts_daecore_again_when_its_stop_fails_partway(self, error):
        from daecore import exit_codes

        rc, calls = self._run_models(mode='cuda', stop_error=error)

        # The stop may have ended Daecore before failing, so it starts again.
        assert (rc, calls) == (exit_codes.FAILED, ['stop (starts refused)', 'restart'])

    def test_models_on_a_gpu_profile_refuses_while_another_lifecycle_operation_runs(self, monkeypatch):
        from daecore import exit_codes
        from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease

        monkeypatch.setenv('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC', '0')
        other = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='disable').lease
        try:
            rc, calls = self._run_models(mode='cuda')
        finally:
            other.release()
        # Busy lifecycle control leaves Daecore running and untouched.
        assert (rc, calls) == (exit_codes.FAILED, [])

    def test_models_refuses_a_source_tree(self):
        from daecore import exit_codes

        assert self._run_models(source='C:/src') == (exit_codes.USAGE, [])

    def test_current_runtime_artifact_publication_controls_the_update_verdict(self, subtests):
        from daecore import exit_codes

        for artifact, refresh_hosts in (('relay', False), ('relay', True), ('launcher', False)):
            for assessed in (True, False):
                for fails in (False, True):
                    with subtests.test(artifact=artifact, assessed=assessed, fails=fails, refresh=refresh_hosts):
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
                                assert target == expected
                                if fails:
                                    raise runtime.RuntimeCustodyError('publication refused')
                                published.parent.mkdir(parents=True, exist_ok=True)
                                published.write_bytes(b'published')

                            def refresh(command, *args, published=published, **kwargs):
                                assert command[1:] == ['setup', '--refresh-templates', '--yes']
                                assert published.read_bytes() == b'published'
                                return 0

                            stdout, stderr = io.StringIO(), io.StringIO()
                            with mock.patch.object(runtime, 'current_target', return_value=root), \
                                 mock.patch.object(runtime, 'artifact_currency', return_value=report), \
                                 mock.patch.object(runtime, 'publish_relay' if artifact == 'relay'
                                                   else 'publish_seed_launcher', side_effect=publish), \
                                 mock.patch.object(update_currency, 'venv_root_of', return_value=root), \
                                 mock.patch.object(update_currency, 'templates_current', return_value=not refresh_hosts), \
                                 mock.patch.object(update_reconcile, 'remaining_reconcile_rules', return_value=[]), \
                                 mock.patch.object(runtime_change, 'assurance_intent_pending', return_value=False), \
                                 mock.patch.object(activation, 'run_update_transition') as transition, \
                                 mock.patch.object(up, '_run', side_effect=refresh) as child, \
                                 mock.patch('sys.stdout', stdout), mock.patch('sys.stderr', stderr):
                                rc = up.cmd_update(self._args())

                            assert rc == (exit_codes.FAILED if fails else exit_codes.OK)
                            assert published.exists() == (not fails)
                            if fails:
                                assert ('the MCP relay' if artifact == 'relay' else 'the Daecore command') in stdout.getvalue()
                                assert 'publication refused' in stderr.getvalue()
                            transition.assert_not_called()
                            if refresh_hosts and not fails:
                                child.assert_called_once()
                            else:
                                child.assert_not_called()

    def test_stale_template_refresh_failure_exits_nonzero(self):
        with mock.patch.object(update_currency, 'venv_root_of', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(update_currency, 'code_current', return_value=True), \
             mock.patch.object(update_currency, 'templates_current', return_value=False), \
             mock.patch.object(update_reconcile, 'remaining_reconcile_rules', return_value=[]), \
             mock.patch('daecore.daemon.activation.run_update_transition'), \
             mock.patch.object(up, '_run', return_value=9):
            rc = up.cmd_update(self._args())
        assert rc != 0

    def test_template_probe_runs_without_a_workspace(self):
        # Installation-owned host templates are checked even when update was
        # launched outside a registered workspace.
        probed = []

        def capture(exe):
            probed.append(exe)
            return True

        with mock.patch.object(update_currency, 'venv_root_of', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(update_currency, 'code_current', return_value=True), \
             mock.patch.object(update_currency, 'templates_current', side_effect=capture), \
             mock.patch.object(update_reconcile, 'remaining_reconcile_rules', return_value=[]), \
             mock.patch('daecore.daemon.activation.run_update_transition'), \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args())
        assert rc == 0
        run.assert_not_called()
        assert len(probed) == 1

    def test_empty_reconcile_plan_exits_ok_without_warning(self):
        # Post-commit: when the NEW runtime's plan-only probe reports nothing
        # planned, the update stays clean OK — no 'reconcile pending' warn, no
        # reconcile subprocess, no nested screen.
        output = io.StringIO()
        with mock.patch('sys.stdout', output):
            rc, calls = self._run_full(remaining_rules=[])
        assert rc == 0
        assert not any(c and c[-1] == 'reconcile' for c in calls), calls
        assert 'data migration pending' not in output.getvalue()

    def test_current_code_routes_global_data_to_the_candidate_without_reinstall(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            with mock.patch.object(update_currency, 'venv_root_of', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(update_currency, 'code_current', return_value=True), \
                 mock.patch.object(update_currency, 'templates_current', return_value=True), \
                 mock.patch.object(update_reconcile, 'remaining_reconcile_rules', return_value=[_REFRESH_ACTION]) as probe, \
                 mock.patch.object(up.Path, 'cwd', return_value=cwd), \
                 mock.patch.object(update_reconcile, 'converge_data_migrations', return_value=(True, None)) as converge, \
                 mock.patch('daecore.daemon.activation.run_update_transition') as install, \
                 mock.patch.object(up, '_run') as child:
                rc = up.cmd_update(self._args())
        assert rc == 0
        install.assert_not_called()
        child.assert_not_called()
        assert probe.call_count == 1
        assert converge.call_args.args[1] == [_REFRESH_ACTION]
        assert converge.call_args.kwargs['update_lock'] is not None

    def test_current_code_fails_when_global_data_plan_is_unreadable(self):
        from daecore import exit_codes

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            with mock.patch.object(update_currency, 'venv_root_of', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(update_currency, 'code_current', return_value=True), \
                 mock.patch.object(update_currency, 'templates_current', return_value=True), \
                 mock.patch.object(update_reconcile, 'remaining_reconcile_rules', return_value=None), \
                 mock.patch.object(up.Path, 'cwd', return_value=Path(tmp)), \
                 mock.patch.object(up, '_run') as run:
                rc = up.cmd_update(self._args())

        assert rc == exit_codes.FAILED
        run.assert_not_called()


@pytest.mark.parametrize('reason, shown', [
    ({'code_current': False}, 'code update required'),
    ({'repair_detail': 'the relay is damaged'}, 'installed files need repair · the relay is damaged'),
    ({'accelerator_pending': True}, 'hardware support needs updating'),
    ({'embedding_execution_change': True}, 'the search index needs rebuilding'),
    ({'profile_state_pending': True}, 'the recorded hardware setup needs updating'),
    ({}, 'agent connections or stored data need updating'),
])
def test_an_update_names_the_change_it_makes(reason, shown):
    from daecore.cli.commands.update.hardware import ExecutionUpdate

    found = {'code_current': True, 'repair_detail': None, 'accelerator_pending': False,
             'profile_state_pending': False, 'embedding_execution_change': False, **reason}
    execution = ExecutionUpdate(
        accelerator_mode='cpu', requested_mode='auto', requested_source='auto', activation_unproven=False,
        measured_auto=False, timing=None, accelerator_pending=found['accelerator_pending'],
        profile_state_pending=found['profile_state_pending'],
        embedding_execution_change=found['embedding_execution_change'])
    assert up.required_change(code_current=found['code_current'], repair_detail=found['repair_detail'],
                              execution=execution) == shown
