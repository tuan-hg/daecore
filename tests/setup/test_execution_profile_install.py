"""Install-specific execution-profile transitions and repairs."""
import sys
from types import SimpleNamespace

import pytest

from daecore.setup import install
from tests.setup import test_install as install_tests


class AccelerationApplyTests:
    @staticmethod
    def _sandbox_home(tmp_path, monkeypatch):
        from daecore.inference import profile

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        profile.invalidate_cache()
        monkeypatch.setattr('daecore.daemon.runtime.current_target', lambda: None)
        monkeypatch.setattr(
            'daecore.inference.accelerator.inspect_runtime_identity',
            lambda _python: ('cpu', '1.24.4'),
        )
        return profile

    @staticmethod
    def _plan(action: str, profile_id: str = 'dml.v1'):
        from daecore.inference import profile

        selected = profile.get_profile(profile_id)
        return install.AcceleratorInstallPlan(
            action=action,
            requested_mode='auto',
            requested_source='auto',
            profile_id=selected.profile_id,
            mode=selected.mode,
            label=selected.label,
            selection_reason='release rule matched for this machine',
        )

    def test_record_action_writes_the_activation_record(
        self, tmp_path, monkeypatch,
    ):
        profile = self._sandbox_home(tmp_path, monkeypatch)
        note = install._apply_acceleration_install_plan(
            self._plan('record', 'cpu.v1'), install.RuntimeConfigPlan(),
        )
        assert note is None
        active = profile.active_profile()
        assert active.provenance == 'record'
        assert active.profile.profile_id == 'cpu.v1'
        assert active.record.acceleration_unfinished is None

    def test_activation_runs_the_update_owned_transition(
        self, tmp_path, monkeypatch,
    ):
        self._sandbox_home(tmp_path, monkeypatch)
        monkeypatch.setattr('daecore.daemon.update.direct_artifact_origin', lambda: None)
        monkeypatch.setattr(
            'daecore.setup.install.apply._acceleration_profile_settled', lambda _id: True,
        )
        commands = []

        def fake_run(command, **_kwargs):
            commands.append(command)
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr('subprocess.run', fake_run)
        note = install._apply_acceleration_install_plan(
            self._plan('activate'), install.RuntimeConfigPlan(),
        )
        assert note is None
        assert commands == [[
            sys.executable, '-m', 'daecore', 'update', '--accelerator', 'dml',
        ]]

    def test_failed_transition_finishes_on_cpu_with_one_repair(
        self, tmp_path, monkeypatch,
    ):
        profile = self._sandbox_home(tmp_path, monkeypatch)
        monkeypatch.setattr('daecore.daemon.update.direct_artifact_origin', lambda: None)
        monkeypatch.setattr(
            'subprocess.run', lambda command, **_kw: SimpleNamespace(returncode=3),
        )
        note = install._apply_acceleration_install_plan(
            self._plan('activate'), install.RuntimeConfigPlan(),
        )
        assert 'Repair: `daecore update --accelerator auto`' in note
        active = profile.active_profile()
        assert active.profile.profile_id == 'cpu.v1'
        assert active.record.acceleration_unfinished['profile'] == 'dml.v1'
        assert active.record.acceleration_unfinished['repair'] == (
            'daecore update --accelerator auto'
        )

    def test_wheel_origin_without_a_source_tree_is_unfinished(
        self, tmp_path, monkeypatch,
    ):
        self._sandbox_home(tmp_path, monkeypatch)
        monkeypatch.setattr(
            'daecore.daemon.update.direct_artifact_origin',
            lambda: 'file:///C:/dist/daecore-0.2.0-py3-none-any.whl',
        )
        monkeypatch.setattr(
            'subprocess.run',
            lambda *_a, **_kw: pytest.fail('transition must not start'),
        )
        note = install._apply_acceleration_install_plan(
            self._plan('activate'), install.RuntimeConfigPlan(),
        )
        assert 'daecore update --source <local-tree> --accelerator dml' in note

    def test_source_tree_origin_reaches_the_child_update(
        self, tmp_path, monkeypatch,
    ):
        self._sandbox_home(tmp_path, monkeypatch)
        source_tree = tmp_path / 'checkout'
        source_tree.mkdir()
        monkeypatch.setattr(
            'daecore.daemon.update.direct_artifact_origin', lambda: str(source_tree),
        )
        monkeypatch.setattr(
            'daecore.setup.install.apply._acceleration_profile_settled', lambda _id: True,
        )
        commands = []
        monkeypatch.setattr(
            'subprocess.run',
            lambda command, **_kw: commands.append(command) or SimpleNamespace(returncode=0),
        )
        assert install._apply_acceleration_install_plan(
            self._plan('activate'), install.RuntimeConfigPlan(),
        ) is None
        assert commands[0][-2:] == ['--source', str(source_tree)]

    def test_skip_and_refused_actions_touch_nothing(self, tmp_path, monkeypatch):
        profile = self._sandbox_home(tmp_path, monkeypatch)
        monkeypatch.setattr(
            'subprocess.run', lambda *_a, **_kw: pytest.fail('must not run'),
        )
        for action in ('skip', 'refused'):
            assert install._apply_acceleration_install_plan(
                install.AcceleratorInstallPlan(action=action),
                install.RuntimeConfigPlan(),
            ) is None
        assert profile.active_profile().provenance == 'unconfigured'


def _preflight():
    return install_tests.AcceleratorPreflightTests()


def test_auto_resolution_plans_activation_without_writing(tmp_path, monkeypatch):
    helper = _preflight()
    helper._patch_resolution(monkeypatch, 'dml.v1')
    monkeypatch.setattr(
        'daecore.inference.accelerator.verify_runtime_provider',
        lambda _plan, **_kw: (False, 'DmlExecutionProvider missing'),
    )
    plan = install._resolve_acceleration_plan(helper._opts(tmp_path, yes=True))
    assert plan.action == 'activate'
    assert plan.profile_id == 'dml.v1'
    assert plan.requested_source == 'auto'
    assert 'accelerated runtime will be installed' in plan.notice
    assert not (tmp_path / 'daecore.toml').exists()


def test_runtime_already_serving_profile_only_records(tmp_path, monkeypatch):
    helper = _preflight()
    helper._patch_resolution(monkeypatch, 'dml.v1')
    monkeypatch.setattr(
        'daecore.inference.accelerator.verify_runtime_provider',
        lambda _plan, **_kw: (True, 'DmlExecutionProvider executed'),
    )
    plan = install._resolve_acceleration_plan(helper._opts(tmp_path, yes=True))
    assert plan.action == 'record'
    assert 'already serves it' in plan.notice


def test_resolution_failure_uses_the_visible_cpu_floor(tmp_path, monkeypatch):
    def explode(_mode, hardware=None):
        raise RuntimeError('onnxruntime is not importable')

    monkeypatch.setattr('daecore.inference.profile.resolve_requested', explode)
    plan = install._resolve_acceleration_plan(_preflight()._opts(tmp_path, yes=True))
    assert plan.action == 'unfinished'
    assert plan.profile_id == 'cpu.v1'
    assert 'installing on CPU' in plan.notice
    assert 'onnxruntime is not importable' in plan.notice


def test_unsupported_explicit_override_is_refused(tmp_path, monkeypatch):
    from daecore.inference import profile

    def refuse(_mode, hardware=None):
        raise profile.ProfileNotSupported(
            'cuda', 'no NVIDIA GPU detected', ('cpu', 'dml'),
        )

    monkeypatch.setattr('daecore.inference.profile.resolve_requested', refuse)
    options = install.InstallOptions(
        skip=frozenset(), yes=True, refresh_templates=False,
        project_root=tmp_path, host=('detected',), scope=None, accelerator='cuda',
    )
    plan = install._resolve_acceleration_plan(options)
    assert plan.action == 'refused'
    assert plan.requested_source == 'explicit'
    assert 'supported modes here: cpu, dml' in plan.notice


def _unfinished_results():
    note = 'acceleration unfinished: update exited 3; the installation completed on CPU'
    return note, [
        install.StepResult(
            name=name,
            status='unfinished' if name == 'models' else 'ok',
            note=note if name == 'models' else '',
        )
        for name in install.STEP_NAMES
    ]


def test_unfinished_acceleration_is_a_verified_partial(tmp_path, monkeypatch):
    helper = install_tests.InstallReadinessTests()
    monkeypatch.setattr(
        install, '_ensure_install_daemon',
        lambda: ('http://127.0.0.1:7424/mcp', None),
    )
    monkeypatch.setattr(
        install, '_probe_mcp_readiness',
        lambda _url: install.McpReadinessProbe(
            initialized=True,
            tool_names=tuple(sorted(install_tests._public_mcp_tool_names())),
            health_ok=True,
            health_text=(
                'index missing at C:/tmp/index.db\n'
                '  memory_path:   C:/tmp/memory\n'
                '  memories:      0 records (0 active)'
            ),
            memory_ok=True,
        ),
    )
    note, results = _unfinished_results()
    readiness = install._verify_install_readiness(helper._opts(tmp_path), results)
    assert (readiness.status, readiness.exit_code, readiness.verified) == (
        'partial', 4, True,
    )
    assert note in readiness.detail
    assert readiness.retry_command == 'daecore update --accelerator auto'


def test_unfinished_acceleration_never_hides_a_dead_daemon(tmp_path, monkeypatch):
    helper = install_tests.InstallReadinessTests()
    monkeypatch.setattr(
        install, '_ensure_install_daemon',
        lambda: (None, 'daemon did not start: spawn refused'),
    )
    _note, results = _unfinished_results()
    readiness = install._verify_install_readiness(helper._opts(tmp_path), results)
    assert (readiness.status, readiness.exit_code, readiness.verified) == (
        'failed', 1, False,
    )
    assert 'daemon did not start' in readiness.detail


def test_cpu_request_replaces_an_accelerated_runtime(tmp_path, monkeypatch):
    helper = _preflight()
    helper._patch_resolution(monkeypatch, 'cpu.v1')
    monkeypatch.setattr(
        'daecore.inference.accelerator.verify_runtime_provider',
        lambda plan, **_kw: (
            False, f'{plan.provider} is not the realized runtime provider',
        ),
    )

    plan = install._resolve_acceleration_plan(helper._opts(tmp_path, yes=True))

    assert plan.action == 'activate'
    assert plan.mode == 'cpu'
    assert 'matching runtime will be installed' in plan.notice


def test_failed_pending_rebuild_preserves_the_candidate(tmp_path, monkeypatch):
    helper = AccelerationApplyTests()
    execution_profile = helper._sandbox_home(tmp_path, monkeypatch)
    execution_profile.write_activation(
        requested_mode='auto', requested_source='auto',
        profile=execution_profile.FLOOR_PROFILE, runtime_target=None,
        onnx_runtime_version='1.24.4', selection_reason='test',
        verification_detail='test',
    )
    execution_profile.record_pending(
        profile=execution_profile.get_profile('dml.v1'),
        runtime_target=str(tmp_path / 'candidate'),
        reason='corpus-execution-change', served_generation=1,
    )
    monkeypatch.setattr('daecore.daemon.update.direct_artifact_origin', lambda: None)
    outcomes = iter((0, 1))
    monkeypatch.setattr(
        'subprocess.run',
        lambda *_a, **_kw: SimpleNamespace(returncode=next(outcomes)),
    )

    note = install._apply_acceleration_install_plan(
        helper._plan('activate'), install.RuntimeConfigPlan(),
    )

    assert 'Repair: `daecore refresh`' in note
    assert execution_profile.load_state_strict().pending is not None
