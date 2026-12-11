"""Execution-profile choices and update outcomes through the installer."""

from __future__ import annotations

import io
import sys
from contextlib import contextmanager
from dataclasses import replace

import pytest

from daecore import term
from daecore.inference import profile
from daecore.paths import home
from daecore.setup import bootstrap as install
from daecore.setup.bootstrap.types import InstallOptions
from tests._helpers.install_commands import unreachable_install_commands


def select(monkeypatch, profile_id):
    selected = profile.get_profile(profile_id)
    assert selected is not None
    monkeypatch.setattr(
        "daecore.inference.profile.resolve_requested",
        lambda *_a, **_kw: profile.Resolution(selected, "release rule matched"),
    )
    return selected


@contextmanager
def prepared(project, **changes):
    options = replace(
        InstallOptions(
            skip=frozenset(),
            yes=True,
            refresh_templates=False,
            host=("codex",),
            commands=unreachable_install_commands(),
        ),
        **changes,
    )
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(options, flow=flow)
        try:
            yield plan, flow
        finally:
            plan.close()


def record(selected):
    profile.write_activation(
        requested_mode=selected.mode,
        requested_source="explicit",
        profile=selected,
        runtime_target=None,
        onnx_runtime_version="test-runtime",
        selection_reason="controlled update owner",
        verification_detail="controlled provider proof",
    )


@pytest.mark.parametrize(
    "profile_id,available", [("vulkan.r1", False), ("vulkan.r1", True), ("cpu.r4", False)]
)
def test_preparation_resolves_one_profile_without_applying_it(
    install_project, install_commands, monkeypatch, profile_id, available
):
    selected = select(monkeypatch, profile_id)
    monkeypatch.setattr(
        "daecore.inference.accelerator.verify_runtime_provider",
        lambda *_a, **_kw: (available, "observed provider"),
    )
    with prepared(install_project) as (plan, _flow):
        assert plan.accelerator.action == ("record" if available else "activate")
        assert plan.accelerator.profile_id == profile_id
        assert plan.accelerator.mode == selected.mode
        assert plan.accelerator.requested_source == "auto"
    assert profile.active_profile().provenance == "unconfigured"
    assert not (home() / "daecore.toml").exists()
    assert install_commands["calls"] == []


def test_install_finishes_and_explains_a_failed_reader_enrollment(apply_install_plan, monkeypatch, capsys):
    from daecore.daemon.runtime import running_relay_source
    from daecore.document_extraction import level
    from daecore.relay_support.runtime_selection import installed_package_root
    from daecore.security.key_material import home_identity
    from tests._helpers.decoder_program import supply_program
    from tests._helpers.runtime_targets import make_runtime_target

    target = make_runtime_target(home(), 'daecore-reader')
    monkeypatch.setattr(sys, 'prefix', str(target))  # Setup and Doctor run inside the selected runtime.
    (installed_package_root(target) / 'relay.py').write_bytes(running_relay_source().read_bytes())
    home_identity(home=home(), create=True)
    store = level.RuntimeLevel(home(), target)
    (target.parent / 'current').write_text(str(target))

    def unavailable(selected, first, repair):
        assert selected == target
        if first is not None:
            assert first and not repair
        raise OSError('decoder enrollment interrupted')

    supply_program(monkeypatch, unavailable)
    _, result = apply_install_plan()
    assert result.exit_code == 0
    assert 'decoder enrollment interrupted' in capsys.readouterr().err
    assert level.installation_observation(store.home, target).state == 'moment'


def test_available_cpu_profile_is_recorded_when_the_approved_plan_is_applied(
    apply_install_plan, install_commands
):
    _, result = apply_install_plan()
    assert result.exit_code == 0
    active = profile.active_profile()
    assert active.provenance == "record"
    assert active.profile.profile_id == "cpu.r4"
    assert active.record.acceleration_unfinished is None


@pytest.mark.parametrize('command_exit', [0, 4])
def test_model_command_exit_keeps_the_unfinished_acceleration_note(
    apply_install_plan, install_commands, monkeypatch, command_exit,
):
    select(monkeypatch, 'vulkan.r1')
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider',
                        lambda *_args, **_kwargs: (False, 'missing provider'))
    monkeypatch.setattr('daecore.daemon.profile_setup.configure_accelerator',
                        lambda *_args, **_kwargs: 1)
    def exit_models(*_args, **_kwargs):
        raise SystemExit(command_exit)

    commands = replace(install_commands['commands'], prepare_models=exit_models)
    _, result = apply_install_plan(commands=commands)

    models = next(step for step in result.steps if step.name == 'models')
    assert models.status == 'unfinished'
    assert 'acceleration unfinished' in models.note
    assert result.exit_code == 4
    assert result.readiness.verified


def test_fresh_cpu_requires_a_managed_runtime_without_probing_the_seed(install_project, install_commands, monkeypatch):
    select(monkeypatch, 'cpu.r4')
    monkeypatch.setattr('daecore.daemon.runtime.current_target', lambda: None)
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider',
                        lambda *a, **kw: pytest.fail('the unmanaged seed cannot satisfy full setup'))
    with prepared(install_project) as (plan, _):
        assert plan.accelerator.action == 'activate'
        assert plan.accelerator.mode == 'cpu'


@pytest.mark.parametrize("profile_id", ["vulkan.r1", "cpu.r4"])
@pytest.mark.parametrize("runtime_changed", [True, False], ids=["new-runtime", "runtime-kept"])
def test_empty_install_prepares_models_only_in_the_selected_runtime(
    apply_install_plan, install_project, install_commands, monkeypatch, profile_id, runtime_changed, tmp_path,
):
    from daecore.operations.context import current_operation_context
    from daecore.workspace.registry import load_registry

    selected = select(monkeypatch, profile_id)
    monkeypatch.setattr("daecore.inference.accelerator.verify_runtime_provider",
                        lambda *_a, **_kw: (False, "replacement required"))
    # A committed change makes a new runtime current, and its transaction proves the models there.
    # A GPU timing can instead keep the runtime as it was; then setup checks the models itself.
    current = [None]
    monkeypatch.setattr("daecore.daemon.runtime.current_target", lambda: current[0])
    parent = current_operation_context()
    calls = []
    def configure(mode, **kwargs):
        calls.append((mode, kwargs))
        assert not parent.has_admission_lease
        assert current_operation_context().descriptor.operation_type == 'daecore.cli.setup.accelerator'
        assert install_commands['calls'] == []
        assert load_registry().workspaces == ()
        assert not (install_project.parent / 'user' / '.codex' / 'AGENTS.md').exists()
        # Runtime activation publishes the stable relay before host setup.
        from daecore.daemon import runtime
        from daecore.paths import relay_script_path
        destination = relay_script_path()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(runtime.running_relay_source().read_bytes())
        record(selected)
        if runtime_changed:
            current[0] = tmp_path / 'runtime' / 'daecore-1.0'
        return 0
    monkeypatch.setattr('daecore.daemon.profile_setup.configure_accelerator', configure)
    _, result = apply_install_plan()
    assert result.exit_code == 0, result.readiness
    assert calls == [('auto', {'expected_profile': profile_id, 'requested_source': 'auto'})]
    assert profile.active_profile().profile == selected
    assert install_commands['calls'][-1][0] == 'doctor'
    assert ('models' in [call[0] for call in install_commands['calls']]) is not runtime_changed


@pytest.mark.parametrize('kept', ['vulkan.r1', 'cpu.r4'])
def test_a_gpu_setup_still_has_to_time_finishes_on_whichever_route_the_timing_keeps(
    apply_install_plan, install_commands, monkeypatch, tmp_path, kept,
):
    """The field report's laptop: an untimed GPU route may end on the CPU, which is a finished setup."""
    gpu = profile.get_profile('vulkan.r1')
    timed = []
    # Until setup times the GPU the route waits on the timing; afterwards it is the route the timing kept.
    monkeypatch.setattr('daecore.inference.profile.resolve_requested', lambda *_a, **_kw: (
        profile.Resolution(profile.get_profile(kept), 'timed') if timed
        else profile.Resolution(gpu, 'release rule matched', needs_timing=True)))
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider',
                        lambda *_a, **_kw: (False, 'replacement required'))
    current = [None]
    monkeypatch.setattr('daecore.daemon.runtime.current_target', lambda: current[0])

    def configure(mode, **kwargs):
        timed.append(kept)
        record(profile.get_profile(kept))
        current[0] = tmp_path / 'runtime' / 'daecore-1.0'
        return 0

    monkeypatch.setattr('daecore.daemon.profile_setup.configure_accelerator', configure)
    plan, result = apply_install_plan()
    assert result.exit_code == 0, result.readiness
    active = profile.active_profile()
    assert active.profile.profile_id == kept
    assert active.record.acceleration_unfinished is None
    # The closing line names the route that serves, not the GPU the plan set out to time.
    from daecore.setup.bootstrap.receipt import completion_verdict

    assert completion_verdict(plan, result)[2].startswith(f'{profile.get_profile(kept).label} verified')


def test_a_cpu_record_from_before_an_untimed_gpu_setup_does_not_finish_it(
    apply_install_plan, install_commands, monkeypatch,
):
    """Only a timing that chose the CPU finishes the setup there; a failed attempt leaves acceleration unfinished."""
    profile.write_activation(requested_mode='auto', requested_source='auto', profile=profile.get_profile('cpu.r4'),
                             runtime_target=None, onnx_runtime_version='test-runtime',
                             selection_reason='an earlier setup', verification_detail='controlled provider proof')
    gpu = profile.get_profile('vulkan.r1')
    monkeypatch.setattr('daecore.inference.profile.resolve_requested',
                        lambda *_a, **_kw: profile.Resolution(gpu, 'release rule matched', needs_timing=True))
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider',
                        lambda *_a, **_kw: (False, 'replacement required'))
    monkeypatch.setattr('daecore.daemon.profile_setup.configure_accelerator', lambda mode, **kwargs: 1)
    _, result = apply_install_plan()
    assert result.exit_code == 4, result.readiness
    assert profile.active_profile().record.acceleration_unfinished['reason'] == 'accelerated runtime configuration exited 1'


def test_a_gpu_timing_that_stops_matching_before_setup_applies_its_plan_leaves_acceleration_unfinished(
    apply_install_plan, install_commands, monkeypatch,
):
    gpu = select(monkeypatch, 'vulkan.r1')
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider',
                        lambda *_a, **_kw: (True, 'observed provider'))

    def driver_updated(*_step):
        # A driver update after the plan was approved: the stored timing no longer describes this device.
        monkeypatch.setattr('daecore.inference.profile.resolve_requested',
                            lambda *_a, **_kw: profile.Resolution(gpu, 'release rule matched', needs_timing=True))

    plan, result = apply_install_plan(on_step=driver_updated)
    assert (plan.accelerator.action, plan.accelerator.requested_mode) == ('record', 'auto')
    assert result.exit_code == 4, result.readiness
    active = profile.active_profile()
    assert active.profile.profile_id != 'vulkan.r1'
    assert active.record.acceleration_unfinished['reason'] == 'the GPU timing no longer matches this device'


@pytest.mark.parametrize('weak_test_key', [False, True])
def test_first_runtime_checkpoint_uses_the_durable_setup_key(
    apply_install_plan, install_commands, monkeypatch, weak_test_key,
):
    from types import SimpleNamespace

    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.backup.checkpoint.verify import authenticate_manifest, load_manifest
    from daecore.security import key_material

    selected = select(monkeypatch, 'cpu.r4')
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider',
                        lambda *_a, **_kw: (False, 'replacement required'))
    monkeypatch.setenv('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', '1' if weak_test_key else '')
    stored = {}
    provider = key_material.ProviderId.OS_KEYCHAIN
    adapter = SimpleNamespace(
        available=lambda: True,
        get=lambda *, home_id, home: stored.get(home_id),
        create=lambda *, home_id, home: stored.setdefault(home_id, b'k' * 32),
    )
    monkeypatch.setattr(key_material, 'provisioning_order', lambda: (provider,))
    monkeypatch.setattr(key_material, 'adapter', lambda _provider: adapter)
    checked = []

    def configure(*_args, **_kwargs):
        # The production transaction resolves before it seals the predecessor.
        master = key_material.resolve_master(home=home())
        assert bool(master.provider == provider), 'checkpoint must use the provisioned provider'
        checkpoint = CanonicalCheckpointEngine(home(), master.key).ensure_pre_mutation()
        # The daemon's later bootstrap must resolve the same key, even when a
        # development override was admitted by the surrounding test runner.
        restarted = key_material.bootstrap_master(home=home())
        manifest, _ = load_manifest(checkpoint.path)
        authenticate_manifest(manifest, restarted.key)
        checked.append(checkpoint.checkpoint_id)
        record(selected)
        return 0

    monkeypatch.setattr('daecore.daemon.profile_setup.configure_accelerator', configure)
    _, result = apply_install_plan()
    assert result.exit_code == 0
    assert len(checked) == 1


def test_early_activation_rechecks_the_approved_configuration_after_provisioning(
    apply_install_plan, install_commands, monkeypatch,
):
    from daecore.config import authority_config_path

    select(monkeypatch, 'cpu.r4')
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider',
                        lambda *_a, **_kw: (False, 'replacement required'))
    def changed_after_preflight(label, step=None):
        if label != 'Local storage':
            return
        path = authority_config_path()
        with path.open('a', encoding='utf-8') as output:
            output.write('\n# changed after approval\n')
    activations = []
    monkeypatch.setattr('daecore.daemon.profile_setup.configure_accelerator',
                        lambda *args, **kwargs: activations.append((args, kwargs)))
    _, result = apply_install_plan(on_step=changed_after_preflight)
    assert result.exit_code == 1
    assert activations == []
    assert 'models' not in [call[0] for call in install_commands['calls']]


@pytest.mark.parametrize('changed', ['relay', 'host'])
def test_early_activation_does_not_accept_unapproved_host_or_relay_changes(
    apply_install_plan, install_project, install_commands, monkeypatch, changed,
):
    from daecore.daemon import runtime
    from daecore.paths import relay_script_path

    selected = select(monkeypatch, 'cpu.r4')
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider',
                        lambda *_a, **_kw: (False, 'replacement required'))

    def configure(*_args, **_kwargs):
        relay = relay_script_path()
        relay.parent.mkdir(parents=True, exist_ok=True)
        relay.write_bytes(runtime.running_relay_source().read_bytes())
        target = relay if changed == 'relay' else install_project.parent / 'user' / '.codex' / 'AGENTS.md'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('Changed outside the approved plan', encoding='utf-8')
        record(selected)
        return 0

    monkeypatch.setattr('daecore.daemon.profile_setup.configure_accelerator', configure)
    _, result = apply_install_plan()
    assert result.exit_code == 1
    assert any(step.name == 'setup' and step.status == 'failed' for step in result.steps)


@pytest.mark.parametrize('change', ['registered', 'unreadable'])
def test_early_activation_rechecks_the_frozen_registry_after_provisioning(
    apply_install_plan, install_project, install_commands, monkeypatch, change,
):
    from daecore.workspace import registry
    from tests._helpers.workspace_registry import register_workspace

    select(monkeypatch, 'cpu.r4')
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider',
                        lambda *_a, **_kw: (False, 'replacement required'))
    def changed_after_preflight(label, step=None):
        if label != 'Local storage':
            return
        if change == 'registered':
            register_workspace(registry.WorkspaceEntry(
                workspace_id='not-approved', display_name='Not approved', root_path=str(install_project)))
        else:
            def unreadable():
                raise OSError('registry became unreadable')
            monkeypatch.setattr(registry, 'load_registry', unreadable)
    activations = []
    monkeypatch.setattr('daecore.daemon.profile_setup.configure_accelerator',
                        lambda *args, **kwargs: activations.append((args, kwargs)))
    _, result = apply_install_plan(on_step=changed_after_preflight)
    assert result.exit_code == 1
    assert activations == []
    assert 'models' not in [call[0] for call in install_commands['calls']]


@pytest.mark.parametrize('source', ['auto', 'explicit'])
def test_a_plain_setup_after_an_unfinished_acceleration_tries_it_again(install_project, install_commands,
                                                                        monkeypatch, source):
    """Nothing returns a device to the GPU by itself; running setup again, with no flag, does."""
    select(monkeypatch, 'vulkan.r1')
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider',
                        lambda *_a, **_kw: (False, 'missing provider'))
    profile.write_activation(
        requested_mode='vulkan' if source == 'explicit' else 'auto', requested_source=source,
        profile=profile.FLOOR_PROFILE, runtime_target=None, onnx_runtime_version='test-runtime',
        selection_reason='release rule matched',
        verification_detail='accelerated setup did not complete; safe profile retained',
        acceleration_unfinished={'profile': 'vulkan.r1', 'reason': 'not enough free memory',
                                 'repair': 'daecore setup --accelerator auto', 'recorded_at': '2026-12-08T00:00:00+00:00'},
    )
    with prepared(install_project) as (plan, _flow):
        assert (plan.accelerator.action, plan.accelerator.profile_id) == ('activate', 'vulkan.r1')


@pytest.mark.parametrize('models_rc', [0, 1], ids=['models-pass', 'models-fail'])
def test_a_failed_activation_is_recorded_only_once_the_models_pass(
    apply_install_plan, install_commands, monkeypatch, models_rc,
):
    """A first setup that activates acceleration before its models proves them here after a failed
    activation. Its record says the models passed, so it waits for them: written earlier, a failed or
    stopped check would leave the next setup treating them as proven."""
    select(monkeypatch, 'vulkan.r1')
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider',
                        lambda *_a, **_kw: (False, 'missing provider'))
    monkeypatch.setattr('daecore.daemon.profile_setup.configure_accelerator', lambda *_a, **_kw: 1)
    install_commands['models'] = models_rc
    plan, result = apply_install_plan()
    assert plan.accelerator.action == 'activate'
    assert [call[0] for call in install_commands['calls']].count('models') == 1
    active = profile.active_profile()
    if models_rc:
        assert result.exit_code == 1
        assert active.provenance == 'unconfigured'
    else:
        assert active.provenance == 'record'
        assert active.record.acceleration_unfinished['profile'] == 'vulkan.r1'


@pytest.mark.parametrize('mode', ['failed-change', 'unrecorded-success', 'dead-daemon'])
def test_unfinished_acceleration_keeps_cpu_and_still_runs_independent_doctor(
    apply_install_plan, install_commands, monkeypatch, capsys, mode,
):
    select(monkeypatch, 'vulkan.r1')
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider',
                        lambda *_a, **_kw: (False, 'missing provider'))
    monkeypatch.setattr('daecore.daemon.profile_setup.configure_accelerator',
                        lambda *_a, **_kw: 0 if mode == 'unrecorded-success' else 1)
    if mode == 'dead-daemon':
        monkeypatch.setattr('daecore.daemon.trust.daemon_trusted', lambda *_a, **_kw: False)
        monkeypatch.setattr('daecore.relay_support.identity.tcp_alive', lambda *_a: False)
        monkeypatch.setattr('daecore.daemon.spawning.spawn_and_wait', lambda *_a, **_kw: False)
    plan, result = apply_install_plan()
    assert [call[0] for call in install_commands['calls']].count('models') == 1
    active = profile.active_profile()
    assert active.profile.profile_id == 'cpu.r4'
    assert active.record.acceleration_unfinished['profile'] == 'vulkan.r1'
    assert result.exit_code == (1 if mode == 'dead-daemon' else 4)
    assert result.readiness.verified is (mode != 'dead-daemon')
    assert ('doctor' in [call[0] for call in install_commands['calls']]) is (mode != 'dead-daemon')
    if mode != 'dead-daemon':
        # The repair repeats the request that did not finish, exactly.
        assert result.readiness.retry_command == f'daecore setup --accelerator {plan.accelerator.requested_mode}'
    # Plain output says once that the faster profile did not finish; nothing else prints it.
    note = next(step.note for step in result.steps if step.name == 'models')
    assert note and capsys.readouterr().out.count(note) == 1


@pytest.mark.parametrize('explicit', [False, True])
def test_active_acceleration_with_unfinished_registration_repeats_the_recorded_request(
    apply_install_plan, install_commands, monkeypatch, explicit,
):
    """The final repair hint must redo the failed registration without
    switching profiles or upgrading the release."""
    if explicit:
        record(profile.FLOOR_PROFILE)
    selected = select(monkeypatch, 'vulkan.r1') if not explicit else profile.FLOOR_PROFILE
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider',
                        lambda *_a, **_kw: (False, 'replacement required'))

    def configure(mode, *, expected_profile, requested_source):
        # The runtime change committed; publishing its health registration failed.
        profile.write_activation(
            requested_mode=mode, requested_source=requested_source, profile=selected,
            runtime_target=None, onnx_runtime_version='test-runtime',
            selection_reason='controlled update owner', verification_detail='controlled provider proof',
        )
        return 1

    monkeypatch.setattr('daecore.daemon.profile_setup.configure_accelerator', configure)
    _, result = apply_install_plan()
    expected = 'daecore setup --accelerator cpu' if explicit else 'daecore setup --accelerator auto'
    assert result.exit_code == 4, result.readiness
    assert result.readiness.verified
    assert result.readiness.retry_command == expected
    assert f'`{expected}`' in result.readiness.detail


def test_resolution_fault_reports_unfinished_cpu_instead_of_hiding_it(
    apply_install_plan, install_commands, monkeypatch
):
    def failure(*_a, **_kw):
        raise RuntimeError("runtime unavailable")

    monkeypatch.setattr("daecore.inference.profile.resolve_requested", failure)
    plan, result = apply_install_plan()
    assert plan.accelerator.action == "unfinished"
    assert result.exit_code == 4
    assert result.readiness.verified
    assert "runtime unavailable" in result.readiness.detail
    assert profile.active_profile().profile.profile_id == "cpu.r4"


def test_reinstallation_preserves_a_verified_explicit_choice(install_project, install_commands, monkeypatch):
    record(profile.FLOOR_PROFILE)
    select(monkeypatch, 'vulkan.r1')
    with prepared(install_project) as (plan, _flow):
        assert plan.accelerator.mode == 'cpu'
        assert plan.accelerator.requested_mode == 'cpu'
        assert plan.accelerator.requested_source == 'explicit'


def test_a_transition_left_pending_after_update_is_reported_unfinished(
    apply_install_plan, install_project, install_commands, monkeypatch
):
    """Install never runs a refresh to finish an update; a pending transition is the update's to converge."""
    selected = select(monkeypatch, "vulkan.r1")
    candidate = install_project.parent / "candidate"
    monkeypatch.setattr(
        "daecore.inference.accelerator.verify_runtime_provider",
        lambda *_a, **_kw: (False, "missing provider"),
    )
    commands = []
    def configure(mode, **kwargs):
        commands.append(mode)
        record(profile.FLOOR_PROFILE)
        profile.record_pending(profile=selected, runtime_target=str(candidate),
                               reason='runtime-transition', served_generation=1)
        return 0
    monkeypatch.setattr('daecore.daemon.profile_setup.configure_accelerator', configure)
    _, result = apply_install_plan()
    assert commands == ["auto"]
    assert result.exit_code == 4, result.readiness
    assert result.readiness.retry_command == 'daecore setup --accelerator auto'


def test_programmatic_install_cannot_skip_model_preparation(apply_install_plan):
    with pytest.raises(ValueError, match="setup cannot skip: models"):
        apply_install_plan(skip=frozenset({"models"}))



@pytest.mark.parametrize('already_installed', [False, True])
def test_setup_never_changes_the_classifier_choice(apply_install_plan, already_installed):
    from daecore.classifier.installation import publish_installation, read_installation

    before = publish_installation(True) if already_installed else read_installation()
    _, result = apply_install_plan()
    assert result.exit_code == 0
    assert read_installation() == before
    assert '[classifier]' not in (home() / 'daecore.toml').read_text(encoding='utf-8')
