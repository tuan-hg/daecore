"""Automatic acceleration across update planning, staging and the candidate's own selection."""
from __future__ import annotations

from argparse import Namespace
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from daecore import package_install, paths
from daecore.cli.commands.update import command as update
from daecore.cli.commands.update import hardware as update_hardware
from daecore.cli.commands.update import installed_runtime
from daecore.cli.commands.update import plan as update_plan
from daecore.cli.commands.update import stored_data as update_reconcile
from daecore.daemon import (
    candidate_checks,
    profile_setup,
    runtime,
    runtime_change,
    runtime_install,
    runtime_switch,
)
from daecore.daemon.update import convergence, dispatch, journal, state
from daecore.inference import accelerator, profile, speed_check
from daecore.reader_sandbox import activation as reader_activation
from daecore.runtime_contracts import ONNX_RUNTIME_VERSION
from tests._helpers.gpu_timing import gpu_timing, simulate_timing_device
from tests._helpers.runtime_targets import make_runtime_target

pytestmark = pytest.mark.usefixtures('runtime_replacement_authority')


@pytest.fixture
def laptop(tmp_path, monkeypatch):
    """Real plan, timing record, trial retirement and journal. Substitute the package, device and process edges."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    old = make_runtime_target(paths.home())
    runtime.flip_to(old)
    device = profile.HardwareSnapshot('win32', 'AMD64', True, 'Intel Iris Xe', 'intel', '32.1')
    lab = SimpleNamespace(old=old, device=device, timed=[], installed=[], choices=[], captured=[], staged=[], outcome='cpu',
                          templates=True, refreshed=[], repair=False, newer=False)

    def capture(runtime_dir, work):
        lab.captured.append(runtime_dir)
        wheel = work / 'daecore-1.0.0-py3-none-any.whl'
        wheel.write_bytes(b'local package')
        return SimpleNamespace(version='1.0.0', origins={'daecore': None}, wheels=(str(wheel),))

    def serve(mode='cpu', requested='auto', source='auto'):
        profile.write_activation(
            requested_mode=requested, requested_source=source, profile=profile.profile_for_mode(mode),
            runtime_target=str(old), onnx_runtime_version=ONNX_RUNTIME_VERSION, selection_reason='prior choice',
            verification_detail='tested')

    def plan(_args):
        target = old if not lab.newer else old.parent / 'daecore-1.1.0'
        version = target.name.removeprefix('daecore-')
        return update_plan.UpdatePlan(target, None, version, version, version)

    real_stage = runtime_install.install_side_by_side

    def stage(*, target_version, runtime_root, validate, **kwargs):
        lab.staged.append(target_version)
        if lab.outcome == 'stage-failed':
            return runtime_install.InstallOutcome('error', detail='package download interrupted')
        if lab.outcome in {'integrity', 'validation', 'programming-error', 'base-install'}:
            def fail(*_args):
                if lab.outcome == 'programming-error':
                    raise AssertionError('unexpected failure')
                if lab.outcome == 'base-install':
                    return kwargs['pip_install'](*_args)
                raise RuntimeError('unverified package')

            return real_stage(
                target_version=target_version, runtime_root=runtime_root, create_venv=lambda path: path.mkdir(),
                pip_install=(lambda *_: None) if lab.outcome == 'validation' else fail, validate=fail,
            )
        if target_version == old.name.removeprefix('daecore-'):
            validate(old)
            return runtime_install.InstallOutcome('noop', old, 'verified')
        candidate = make_runtime_target(paths.home(), f'daecore-{target_version}', verified=False)
        validate(candidate)
        return runtime_install.InstallOutcome('staged', candidate, 'prepared')

    ensure_provider = accelerator.ensure_runtime_provider

    def install(plan, *, python_executable):
        target = Path(python_executable).parent.parent
        assert target != old and not journal.active_path().exists()
        lab.installed.append(target)
        if lab.outcome == 'refused':
            raise accelerator.ProviderRefused(plan, 'driver refused the model')
        if lab.outcome == 'offline':
            raise package_install.PackageDownloadError('provider download failed')
        if lab.outcome == 'overlay-install':
            ensure_provider(plan, python_executable=python_executable)

    stage_models = speed_check.stage_models

    def stage_the_models(showing):
        if lab.outcome == 'bad-model':
            stage_models(showing)

    def measure(gpu, hardware, *, python, unstable_keeps):
        assert not journal.active_path().exists()
        lab.timed.append(Path(python).parent.parent)
        if lab.outcome == 'incomplete':
            raise ConnectionError('model download interrupted')
        if lab.outcome == 'timeout':
            raise httpx.ReadTimeout('model download interrupted')
        if lab.outcome == 'changed':
            lab.device = replace(device, gpu_driver='34.2')
            return gpu_timing('gpu', 'gpu', adapter=hardware.gpu_detail, driver=hardware.gpu_driver)
        kept = unstable_keeps if lab.outcome == 'unstable' else lab.outcome
        return gpu_timing(lab.outcome, kept, gpu=gpu.profile_id, adapter=hardware.gpu_detail,
                          driver=hardware.gpu_driver)

    def apply(*, update_lock, journal_id):
        assert update_lock.is_held
        request, directory = journal.read_request(journal_id)
        item = journal.Journal.open(request, directory)
        target, mode, source, _ = convergence.select_profile(item)
        lab.choices.append((target.mode, mode, source, item.candidate))
        runtime.flip_to(item.candidate)
        state.write_update_state(state.update_state_from_payload(request['new_update_state']))
        journal.active_path().unlink()
        return runtime_switch.ActivationOutcome('committed', 'verified', target_dir=item.candidate)

    def validate(candidate):
        if lab.repair and candidate == old:
            raise RuntimeError('damaged installation')

    def verify(plan, *, python_executable):
        return (plan.provider_mode == profile.load_state_strict().mode
                if Path(python_executable).parent.parent == old else plan.provider_mode == 'cpu'), 'verified'

    def version(path):
        return Path(path).name.removeprefix('daecore-').split('+')[0]

    monkeypatch.setattr(update_plan, 'build_plan', plan)
    monkeypatch.setattr(profile_setup, 'capture_packages', capture)
    monkeypatch.setattr(installed_runtime, 'installed_version', version)
    monkeypatch.setattr(installed_runtime, 'connections_current', lambda _exe: lab.templates)
    monkeypatch.setattr(update_reconcile, 'remaining_reconcile_rules', lambda *_a, **_kw: [])
    monkeypatch.setattr(installed_runtime, 'rewrite_connections', lambda exe: lab.refreshed.append(exe) or 0)
    monkeypatch.setattr(runtime, 'artifact_currency', lambda _target: SimpleNamespace(stale=(), unassessable=()))
    monkeypatch.setattr(runtime, 'publish_seed_launcher', lambda _target: None)
    monkeypatch.setattr(runtime_change, 'assurance_intent_pending', lambda: False)
    monkeypatch.setattr(runtime_change, 'reconcile_assurance_intents', lambda: None)
    monkeypatch.setattr(candidate_checks, 'validate_runtime_candidate', validate)
    monkeypatch.setattr('daecore.daemon.identity.runtime_version_for_install', version)
    monkeypatch.setattr(runtime_install, 'install_side_by_side', stage)
    monkeypatch.setattr(dispatch, 'verify_protocol', lambda _candidate: None)
    monkeypatch.setattr(dispatch, 'dispatch', apply)
    simulate_timing_device(monkeypatch, lambda: lab.device)
    monkeypatch.setattr(accelerator, 'verify_runtime_provider', verify)
    monkeypatch.setattr(accelerator, 'ensure_runtime_provider', install)
    monkeypatch.setattr(speed_check, 'stage_models', stage_the_models)
    monkeypatch.setattr(speed_check, 'time_device', measure)
    monkeypatch.setattr(reader_activation, 'enroll_reader', lambda _target: nullcontext())
    lab.serve = serve
    lab.run = lambda: update.cmd_update(Namespace())
    serve()
    return lab


@pytest.mark.parametrize('outcome', ['cpu', 'refused', 'unstable', 'offline'])
def test_a_losing_or_unavailable_gpu_leaves_a_verified_cpu_without_an_update(laptop, outcome, capsys):
    laptop.outcome = outcome
    assert laptop.run() == 0
    assert len(laptop.installed) == 1 and not laptop.installed[0].exists()
    assert laptop.choices == [] and runtime.current_target() == laptop.old
    assert not journal.active_path().exists()
    shown = capsys.readouterr().out
    assert 'Daecore is already up to date' in shown and shown.count('Installation checked') == 1
    if outcome != 'cpu':
        assert 'daecore setup --accelerator auto' in shown
    assert profile.load_speed_check().outcome == ('unstable' if outcome == 'offline' else outcome)
    assert laptop.run() == 0
    assert len(laptop.installed) == 1


@pytest.mark.parametrize('change', ['driver', 'adapter', 'runtime', 'stale'])
def test_a_new_gpu_win_activates_the_timed_candidate_once(laptop, change):
    laptop.serve(source='explicit')
    check = gpu_timing(adapter=laptop.device.gpu_detail, driver=laptop.device.gpu_driver)
    profile.write_speed_check(replace(check, **{change: {'runtime': ('old',), 'stale': True}.get(change, 'old')}))
    laptop.outcome = 'gpu'
    assert laptop.run() == 0
    assert laptop.timed == laptop.installed and len(laptop.timed) == 1
    assert laptop.choices == [('vulkan', 'auto', 'explicit', laptop.timed[0])]
    assert profile.load_speed_check().kept == 'gpu'


@pytest.mark.parametrize('outcome', ['gpu', 'cpu', 'unstable'])
def test_same_release_times_a_working_gpu_without_installing_it_again(laptop, outcome):
    laptop.serve('vulkan')
    laptop.outcome = outcome
    assert laptop.run() == 0
    assert laptop.timed == [laptop.old] and laptop.installed == []
    if outcome == 'cpu':
        assert len(laptop.choices) == 1 and laptop.choices[0][:3] == ('cpu', 'auto', 'auto')
        assert runtime.current_target() != laptop.old and laptop.captured == [laptop.old]
    else:
        assert laptop.choices == [] and profile.load_speed_check().kept == 'gpu'


@pytest.mark.parametrize('purpose', ['newer', 'repair', 'templates'])
def test_timing_never_displaces_required_update_work(laptop, purpose):
    laptop.newer, laptop.repair, laptop.templates = purpose == 'newer', purpose == 'repair', purpose != 'templates'
    assert laptop.run() == 0
    assert len(laptop.timed) == len(laptop.refreshed) == 1
    assert not laptop.timed[0].exists()
    assert [choice[:3] for choice in laptop.choices] == ([] if purpose == 'templates' else [('cpu', 'auto', 'auto')])
    # Only a finished release copies its own packages. A damaged or older one takes the release's.
    assert laptop.captured == ([laptop.old] if purpose == 'templates' else [])


@pytest.mark.parametrize('outcome', ['incomplete', 'timeout'])
def test_an_incomplete_comparison_keeps_the_verified_gpu_and_names_the_retry(laptop, capsys, outcome):
    laptop.serve('vulkan')
    laptop.outcome = outcome
    assert laptop.run() == 0
    assert laptop.timed == [laptop.old] and laptop.choices == []
    assert profile.load_speed_check().kept == 'gpu'
    output = capsys.readouterr().out
    assert 'model download interrupted' in output and 'daecore setup --accelerator auto' in output
    assert laptop.run() == 0
    assert laptop.timed == [laptop.old]


@pytest.mark.parametrize('serving', ['cpu', 'vulkan'])
@pytest.mark.parametrize('fault', ['corrupt', 'unreadable'])
def test_a_rejected_model_cannot_pass_as_an_inconclusive_gpu_timing(laptop, monkeypatch, capsys, serving, fault):
    from daecore.inference.model.bundle_state import bundle_ready
    from daecore.inference.model.registry import embed_bundle

    def damaged(_repo, filename, *, local_dir, **_kwargs):
        if fault == 'unreadable':
            raise PermissionError('cannot access the model file')
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b'wrong model bytes')
        return str(target)

    monkeypatch.setattr('huggingface_hub.hf_hub_download', damaged)
    laptop.serve(serving)
    laptop.outcome = 'bad-model'
    assert laptop.run() == 1
    output = capsys.readouterr()
    expected = 'registered identity' if fault == 'corrupt' else 'cannot access the model file'
    assert expected in output.out + output.err
    assert 'already up to date' not in output.out
    assert not bundle_ready(embed_bundle(speed_check.EMBED_MODEL))
    assert profile.load_speed_check() is None
    assert runtime.current_target() == laptop.old and not journal.active_path().exists()
    assert not laptop.choices and all(not path.exists() for path in laptop.installed)
    laptop.outcome = 'cpu'
    assert laptop.run() == 0 and len(laptop.timed) == 1


def test_a_new_release_times_its_own_runtime_even_if_the_predecessor_already_serves_on_gpu(laptop):
    laptop.newer = True
    laptop.serve('vulkan')
    assert laptop.run() == 0
    release = laptop.old.parent / 'daecore-1.1.0'
    assert laptop.timed == laptop.installed and laptop.timed[0] not in (laptop.old, release)
    assert laptop.choices == [('cpu', 'auto', 'auto', release)]


def test_an_automatic_change_keeps_the_exact_local_release_and_its_receipt(laptop):
    prior = state.UpdateState('local', '1.0.0', str(laptop.old), source_path='old checkout',
                              source_hash='original', source_revision='prior')
    state.write_update_state(prior)
    laptop.outcome = 'gpu'
    assert laptop.run() == 0
    assert laptop.captured == [laptop.old]
    after = state.read_update_state()
    assert after == replace(prior, runtime_target=str(laptop.timed[0]), checked_at=after.checked_at)


@pytest.mark.parametrize('serving', ['cpu', 'vulkan'])
def test_a_driver_change_during_the_check_never_approves_a_switch(laptop, serving, capsys):
    laptop.serve(serving)
    laptop.outcome = 'changed'
    assert laptop.run() == 1
    assert laptop.choices == [] and runtime.current_target() == laptop.old
    assert not journal.active_path().exists()
    assert 'could not be read back for this device' in capsys.readouterr().err


@pytest.mark.parametrize('change', [{'measured_auto': False}, {'accelerator_mode': 'cpu'}, {'timing': 'another'}],
                         ids=['pinned', 'device', 'timing'])
def test_a_choice_that_changed_while_the_gpu_was_timed_is_not_acted_on(laptop, monkeypatch, capsys, change):
    inspect, looks = update_hardware.inspect_execution, []

    def look(*args, **options):
        looks.append(args)
        return replace(inspect(*args, **options), **(change if len(looks) > 1 else {}))

    monkeypatch.setattr(update_hardware, 'inspect_execution', look)
    laptop.serve('vulkan')
    laptop.outcome = 'gpu'
    assert laptop.run() == 1
    assert laptop.timed == [laptop.old] and laptop.choices == []
    assert 'GPU timing changed during the update' in capsys.readouterr().err


@pytest.mark.parametrize('mode', ['cpu', 'vulkan'])
def test_a_pinned_route_ignores_the_automatic_comparison(laptop, mode):
    laptop.serve(mode, requested=mode, source='explicit')
    assert laptop.run() == 0
    assert laptop.timed == laptop.installed == laptop.choices == []


def test_a_pinned_gpu_moves_to_a_new_release_without_an_earlier_comparison(laptop):
    laptop.serve('vulkan', requested='vulkan', source='explicit')
    laptop.newer = True
    profile.write_speed_check(gpu_timing('gpu', 'gpu', adapter=laptop.device.gpu_detail, driver=laptop.device.gpu_driver))
    assert laptop.run() == 0
    assert laptop.timed == [] and laptop.choices == [('vulkan', 'vulkan', 'explicit', laptop.old.parent / 'daecore-1.1.0')]


def test_a_pinned_route_the_runtime_cannot_serve_installs_the_release_beside_it(laptop, monkeypatch):
    laptop.serve('cpu', requested='cpu', source='explicit')
    monkeypatch.setattr(accelerator, 'verify_runtime_provider', lambda _plan, *, python_executable: (
        Path(python_executable).parent.parent != laptop.old, 'the provider is damaged'))
    assert laptop.run() == 0
    [choice] = laptop.choices
    assert choice[:3] == ('cpu', 'cpu', 'explicit') and choice[3] != laptop.old
    assert laptop.timed == laptop.captured == []


@pytest.mark.parametrize('work', ['none', 'upgrade', 'repair'])
def test_a_failed_trial_install_does_not_waive_required_work(laptop, work, capsys):
    laptop.newer, laptop.repair = work == 'upgrade', work == 'repair'
    laptop.outcome = 'stage-failed'
    assert laptop.run() == (0 if work == 'none' else 1)
    output = capsys.readouterr().out
    assert 'package download interrupted' in output and 'daecore setup --accelerator auto' in output
    assert profile.load_speed_check().outcome == 'unstable'
    assert laptop.choices == [] and runtime.current_target() == laptop.old
    assert len(laptop.staged) == (1 if work == 'none' else 2)
    if work == 'none':
        assert laptop.run() == 0 and len(laptop.staged) == 1


@pytest.mark.parametrize('phase', ['base-install', 'overlay-install'])
@pytest.mark.parametrize('interrupted', [True, False])
def test_candidate_and_overlay_distinguish_a_download_interruption_from_a_rejected_package(
        laptop, monkeypatch, phase, interrupted):
    calls = []

    def installer(command, **options):
        calls.append(command)
        lost = b'Failed to fetch: https://pypi.org/simple/x/\n  cause: error sending request for url (https://pypi.org/simple/x/)\n'
        options['stdout'].write(b'error: ' + lost if interrupted else b'warning: ' + lost + b'error: Hash mismatch for `x`\n')
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(package_install, 'require_uv', lambda _exe: 'uv')
    monkeypatch.setattr(package_install.runtime_use, 'runtime_run', installer)
    laptop.outcome = phase
    assert laptop.run() == (0 if interrupted else 1)
    assert len(calls) == 1 and '--require-hashes' in calls[0]
    assert runtime.current_target() == laptop.old and not laptop.choices
    if interrupted:
        assert profile.load_speed_check().outcome == 'unstable'
    else:
        assert profile.load_speed_check() is None


@pytest.mark.parametrize('outcome', ['integrity', 'validation', 'programming-error'])
def test_a_broken_trial_is_not_a_failed_download(laptop, outcome):
    laptop.outcome = outcome
    assert laptop.run() == 1
    assert profile.load_speed_check() is None
    assert laptop.choices == [] and runtime.current_target() == laptop.old


def test_a_cached_gpu_win_that_is_now_refused_preserves_the_serving_cpu(laptop):
    profile.write_speed_check(gpu_timing('gpu', 'gpu', adapter=laptop.device.gpu_detail, driver=laptop.device.gpu_driver))
    laptop.outcome = 'refused'
    assert laptop.run() == 0
    assert profile.load_speed_check().outcome == 'refused'
    assert laptop.run() == 0
    assert len(laptop.installed) == 1 and laptop.timed == [] and laptop.choices == []


@pytest.mark.parametrize('replacement', ['upgrade', 'repair', 'unproven'])
def test_a_new_runtime_can_refuse_a_cached_gpu_win_without_timing_again(laptop, monkeypatch, replacement):
    laptop.serve('vulkan')
    laptop.newer, laptop.repair = replacement == 'upgrade', replacement == 'repair'
    if replacement == 'unproven':
        monkeypatch.setattr(profile, 'activation_proven', lambda: False)
    profile.write_speed_check(gpu_timing('gpu', 'gpu', adapter=laptop.device.gpu_detail, driver=laptop.device.gpu_driver))
    laptop.outcome = 'refused'
    assert laptop.run() == 0
    assert profile.load_speed_check().outcome == 'refused'
    assert len(laptop.installed) == 1 and laptop.timed == []
    assert [choice[:3] for choice in laptop.choices] == [('cpu', 'auto', 'auto')]


def test_inconclusive_timing_keeps_a_different_verified_gpu_route(laptop):
    laptop.serve('vulkan')
    laptop.device = replace(laptop.device, gpu_detail='NVIDIA GeForce', gpu_vendor='nvidia')
    laptop.outcome = 'unstable'
    assert laptop.run() == 0 and laptop.run() == 0
    assert profile.load_speed_check().kept == 'gpu'
    assert len(laptop.timed) == 1 and laptop.choices == [] and runtime.current_target() == laptop.old


@pytest.mark.parametrize('recorded', [True, False])
def test_an_in_place_profile_repair_keeps_the_local_source_receipt(laptop, recorded):
    laptop.serve('vulkan')
    profile.restore_record(replace(profile.load_state_strict(), active_runtime={
        **profile.load_state_strict().active_runtime, 'runtime_target': 'previous-location',
    }))
    prior = state.UpdateState('local', '1.0.0', str(laptop.old), source_path='original', source_hash='a' * 64)
    if recorded:
        state.write_update_state(prior)
    else:
        prior = state.UpdateState('published', '1.0.0', str(laptop.old))
    laptop.outcome = 'gpu'
    assert laptop.run() == 0
    assert laptop.choices == [('vulkan', 'auto', 'auto', laptop.old)]
    after = state.read_update_state()
    assert after == replace(prior, checked_at=after.checked_at)
