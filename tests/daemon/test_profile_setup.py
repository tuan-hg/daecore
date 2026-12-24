"""Profile configuration keeps release identity and uses the recovery owner."""
from __future__ import annotations

import io
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import term
from daecore.daemon import profile_setup as setup
from daecore.daemon import release_notices, runtime_change, runtime_retirement
from daecore.daemon.update import dispatch as update_dispatch
from daecore.daemon.update import state as update_state
from daecore.inference import profile
from daecore.operations.registry import descriptor_for, operation_type_for_cli
from daecore.setup.cli import parse_args


def test_accelerator_mode_is_advanced_and_has_runtime_authority():
    from daecore.operations.contract import Authority, Effect
    from daecore.setup.cli import build_parser

    plain, full = io.StringIO(), io.StringIO()
    build_parser().print_help(plain)
    parser = build_parser()
    parser.help_all = True
    parser.print_help(full)
    assert '--accelerator' not in plain.getvalue() and '--accelerator MODE' in full.getvalue()
    args = parse_args(['--accelerator', 'cpu'])
    args.cmd = 'setup'
    operation = operation_type_for_cli(args)
    assert operation == 'daecore.cli.setup.accelerator'
    assert descriptor_for(operation).permits(Authority.RUNTIME, Effect.REPLACE)


def test_accelerator_hints_name_every_accepted_mode():
    """Only `--help --all` lists the flag, so its hints are where most people learn the modes."""
    from daecore.doctor.findings import action_for_reason

    listed = profile.PROFILE_STATE_REPAIR.removeprefix('daecore setup --accelerator <')
    listed = listed.removesuffix('>').split('|')
    assert sorted(listed) == sorted(profile.SUPPORTED_MODES)
    for mode in listed:
        assert parse_args(['--accelerator', mode]).accelerator == mode
    assert action_for_reason('acceleration_not_active') == f'Run `{profile.PROFILE_STATE_REPAIR}`.'


@pytest.mark.parametrize('options', [
    ['--host', 'codex'], ['--plan', 'plan.yaml'], ['--yes'], ['--check'],
    ['--force'], ['--refresh-templates'],
])
def test_accelerator_mode_refuses_mixed_host_actions(options):
    with pytest.raises(SystemExit) as error:
        parse_args(['--accelerator', 'cpu', *options])
    assert error.value.code == 2


def test_retired_update_override_is_not_an_alias():
    from daecore.cli.parser.builder import build_parser
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(['update', '--accelerator', 'cpu'])
    assert error.value.code == 2


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    predecessor = tmp_path / 'installed'
    predecessor.mkdir()
    current = [predecessor]
    prior = update_state.UpdateState(source_kind='local', installed_version='1.0',
                                    runtime_target=str(predecessor), source_path=str(tmp_path / 'changed-checkout'),
                                    source_hash='approved-source', source_revision='original-revision')
    receipt = [prior]
    monkeypatch.setattr(setup.runtime, 'current_target', lambda: current[0])
    monkeypatch.setattr(setup.update_state, 'read_update_state', lambda: receipt[0])
    monkeypatch.setattr(setup.update_state, 'read_pending_update_state', lambda: None)
    monkeypatch.setattr(update_dispatch, 'recover_pending', lambda **kw: None)
    monkeypatch.setattr(runtime_retirement, 'durable_pending_target', lambda: None)
    monkeypatch.setattr(profile, 'load_state_strict', lambda: None)
    monkeypatch.setattr(profile, 'probe_hardware', lambda: profile.HardwareSnapshot('win32', 'AMD64', False, None, None))
    monkeypatch.setattr(profile, 'resolve_requested',
                        lambda mode, hardware=None: profile.Resolution(profile.FLOOR_PROFILE, 'test'))
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider', lambda *a, **kw: (False, 'needs change'))
    monkeypatch.setattr(setup, 'capture_packages', lambda *a: SimpleNamespace(
        version='1.0', origins={'daecore': None}, wheels=('daecore-1.0-py3-none-any.whl',)))
    monkeypatch.setattr(setup.runtime, 'publish_seed_launcher', lambda *a: None)
    def reconcile(*, source):
        assert source == 'setup'
    monkeypatch.setattr(runtime_change, 'reconcile_assurance_intents', reconcile)
    def forbidden(*a, **kw):
        pytest.fail('same-release setup must not resolve a release or checkout')
    monkeypatch.setattr(release_notices, 'poll_pypi_latest', forbidden)
    monkeypatch.setattr('daecore.package_build.source_tree_hash', forbidden)
    return prior, current, receipt


@pytest.mark.parametrize('outcome', ['committed', 'failed-restored', 'restoration-failed', 'committed-incomplete'])
def test_same_release_uses_transaction_and_reports_recovery(environment, monkeypatch, capsys, outcome):
    from tests.term.shape import closing_verdicts

    prior, current, receipt = environment
    requests = []
    def transition(request, **kwargs):
        requests.append(request)
        assert request.candidate_version == prior.installed_version
        assert request.explicit_accelerator is True
        assert request.pip_install is not None
        # The recovery kit rebuilds a lost candidate from exactly these packages.
        assert request.wheels == ('daecore-1.0-py3-none-any.whl',)
        selected = update_state.update_state_from_payload(request.new_update_state)
        assert (selected.source_path, selected.source_hash, selected.source_revision) == (
            prior.source_path, prior.source_hash, prior.source_revision)
        target = Path(selected.runtime_target)
        if outcome == 'committed':
            current[0], receipt[0] = target, selected
        return SimpleNamespace(status=outcome, target_dir=target, detail='transaction evidence')
    monkeypatch.setattr(setup.activation, 'run_update_transition', transition)
    result = setup.configure_accelerator('cpu')
    assert len(requests) == 1
    assert result == (0 if outcome == 'committed' else 1)
    if outcome != 'committed':
        assert receipt[0] == prior
    # The verdict names the change; a failure is told on its row and the verdict says what remains.
    captured = capsys.readouterr()
    verdict = closing_verdicts(captured.out)
    if outcome == 'committed':
        assert len(verdict) == 1 and verdict[0].startswith('Acceleration changed — ')
    else:
        assert '✗ Acceleration change stopped — transaction evidence' in captured.err
        assert captured.err.count('fix: daecore setup --accelerator cpu') == 1
        assert verdict == ['Acceleration change did not finish — ' + (
            'The previous runtime is back' if outcome == 'failed-restored'
            else 'The recovery result above describes what remains')]


def test_pending_recovery_failure_prevents_a_fresh_candidate(environment, monkeypatch, capsys):
    from daecore.daemon.update import journal as update_journal

    # A recovery that could not finish keeps its update pending.
    update_journal.active_path().parent.mkdir(parents=True, exist_ok=True)
    update_journal.active_path().write_text('{}', encoding='utf-8')
    monkeypatch.setattr(update_dispatch, 'recover_pending',
                        lambda **kw: SimpleNamespace(status='restoration-failed', detail='still fenced'))
    monkeypatch.setattr(setup, 'capture_packages', lambda *a: pytest.fail('must finish recovery first'))
    assert setup.configure_accelerator('cpu') == 1
    assert 'still requires recovery' in capsys.readouterr().err


@pytest.mark.parametrize('managed', [True, False])
def test_cpu_seed_builds_and_managed_retry_finishes_publication(environment, monkeypatch, managed):
    prior, current, receipt = environment
    if not managed:
        current[0] = None
        monkeypatch.setattr(setup.sys, 'prefix', prior.runtime_target)
    state = SimpleNamespace(active_profile='cpu.r4', requested_mode='cpu', requested_source='explicit',
                            pending=None, acceleration_unfinished=None, verification={'result': 'pass'})
    monkeypatch.setattr(profile, 'load_state_strict', lambda: state)
    monkeypatch.setattr(profile, 'active_profile', lambda: SimpleNamespace(suspect=None))
    probes, transitions, reconciled, publications = [], [], [], []
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider',
                        lambda *a, **kw: probes.append(kw['python_executable']) or (True, 'verified'))
    monkeypatch.setattr(runtime_change, 'reconcile_assurance_intents', lambda **kw: reconciled.append(kw))
    def publish(target):
        publications.append(target)
        if managed and len(publications) == 1:
            raise OSError('launcher publication interrupted')
    monkeypatch.setattr(setup.runtime, 'publish_seed_launcher', publish)

    def transition(request, **kwargs):
        transitions.append(request)
        receipt[0] = update_state.update_state_from_payload(request.new_update_state)
        current[0] = Path(receipt[0].runtime_target)
        return SimpleNamespace(status='committed', target_dir=current[0], detail='verified')
    monkeypatch.setattr(setup.activation, 'run_update_transition', transition)
    if managed:
        assert setup.configure_accelerator('cpu') == 1
        assert not transitions and not reconciled
    assert setup.configure_accelerator('cpu') == 0
    assert len(transitions) == (0 if managed else 1)
    assert len(probes) == (2 if managed else 0)
    assert publications == [current[0]] * (2 if managed else 1)
    assert reconciled == [{'source': 'setup'}]


def test_artifact_receipt_round_trip_has_no_passive_release_poll(tmp_path, monkeypatch):
    state = update_state.UpdateState(source_kind='artifact', installed_version='1.0',
                                    runtime_target=str(tmp_path / 'runtime'), source_path='file:///exact.whl',
                                    source_hash='artifact-identity')
    restored = update_state.update_state_from_payload(update_state.update_state_payload(state))
    assert restored == state
    monkeypatch.setattr(update_state, 'read_update_state', lambda: restored)
    monkeypatch.setattr(release_notices, 'poll_pypi_latest', lambda **kw: pytest.fail('an artifact has no moving release source'))
    assert release_notices.refresh_release_notice() is False


IRIS = 'Intel(R) Iris(R) Xe Graphics'
# The real resolver, before the shared fixture replaces it with a fixed answer.
RESOLVE_REQUESTED = profile.resolve_requested


@pytest.fixture
def gpu_laptop(environment, monkeypatch):
    """Setup's acceleration change on the field-report laptop, with the real resolver and timing record.

    The timing itself, the GPU runtime install and the update transaction are faked; the decline hook
    runs as the real transaction runs it, after staging and before any update record.
    """
    from daecore.daemon import activation
    from daecore.inference import accelerator, speed_check
    from tests._helpers.gpu_timing import gpu_timing
    from tests._helpers.simulated_host import simulate_host

    prior, current, receipt = environment
    simulate_host(monkeypatch, 'win32')
    hardware = profile.HardwareSnapshot('win32', 'AMD64', True, IRIS, 'intel', '32.0.101.7095')
    monkeypatch.setattr(profile, 'probe_hardware', lambda: hardware)
    monkeypatch.setattr(profile, 'resolve_requested', RESOLVE_REQUESTED)
    lab = SimpleNamespace(outcome='cpu', staged=[], timed=[], installed=[], transitions=[], gpu_current=False,
                          refused=None, transient=None, hardware=hardware, current=current)

    def stage_models(showing):
        lab.staged.append(len(lab.timed))
        with showing('embedder'):
            """Its files are here."""

    def time_device(gpu, hardware, *, python, unstable_keeps):
        lab.timed.append(python)
        kept = unstable_keeps if lab.outcome == 'unstable' else lab.outcome
        return gpu_timing(lab.outcome, kept, gpu=gpu.profile_id, adapter=hardware.gpu_detail,
                          driver=hardware.gpu_driver, reason=f'timed {lab.outcome}')

    def ensure(plan, *, python_executable):
        lab.installed.append(python_executable)
        if lab.refused:
            raise accelerator.ProviderRefused(plan, lab.refused)
        if lab.transient:
            raise RuntimeError(lab.transient)

    def verify(plan, *, python_executable=None):
        return (lab.gpu_current and plan.provider_mode == 'vulkan'), 'checked'

    def transition(request, **kwargs):
        selected = update_state.update_state_from_payload(request.new_update_state)
        target = Path(selected.runtime_target)
        lab.transitions.append(request)
        if request.before_journal is not None:
            try:
                request.before_journal(target)
            except activation.CandidateDeclined as declined:
                return SimpleNamespace(status='declined', detail=str(declined), target_dir=None)
            except Exception as exc:  # noqa: BLE001 - the transaction reports every hook failure
                return SimpleNamespace(status='failed', detail=str(exc), target_dir=None)
        current[0], receipt[0] = target, selected
        return SimpleNamespace(status='committed', target_dir=target, detail='verified')

    monkeypatch.setattr(speed_check, 'stage_models', stage_models)
    monkeypatch.setattr(speed_check, 'time_device', time_device)
    monkeypatch.setattr(accelerator, 'ensure_runtime_provider', ensure)
    monkeypatch.setattr(accelerator, 'verify_runtime_provider', verify)
    monkeypatch.setattr(setup.activation, 'run_update_transition', transition)
    lab.record = profile.load_speed_check
    return lab


def change(mode, source='auto'):
    """Setup's step, which shows its work in Setup's flow. Returns the exit code its command form gives."""
    if source == 'explicit':
        return setup.configure_accelerator(mode)
    with term.lifecycle(None) as flow:
        try:
            setup.change_device(mode, flow, requested_source=source)
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            return 1
        finally:
            flow.hand_over()
    return 0


def _flavors(lab):
    # A runtime's directory names its mode after the version: daecore-1.0+cpu, then daecore-1.0+cpu.r1.
    return [Path(update_state.update_state_from_payload(request.new_update_state).runtime_target).name
            .split('+')[-1].split('.')[0] for request in lab.transitions]


@pytest.mark.parametrize('source', ['auto', 'explicit'], ids=['setup', 'setup-accelerator-auto'])
def test_auto_keeps_a_gpu_that_searches_clearly_faster(gpu_laptop, capsys, source):
    gpu_laptop.outcome = 'gpu'
    assert change('auto', source) == 0
    assert _flavors(gpu_laptop) == ['vulkan']
    # Timed once, in the staged candidate after its GPU runtime was installed.
    assert gpu_laptop.timed == gpu_laptop.installed and len(gpu_laptop.timed) == 1
    assert gpu_laptop.record().kept == 'gpu'
    assert '· Kept the GPU — timed gpu' in capsys.readouterr().out


def test_auto_on_a_gpu_no_faster_than_the_cpu_drops_its_runtime_and_finishes_on_the_cpu(gpu_laptop, capsys):
    assert change('auto') == 0
    # The GPU candidate was declined before any update began; the CPU's runtime replaced the old one.
    assert _flavors(gpu_laptop) == ['vulkan', 'cpu']
    assert gpu_laptop.transitions[1].before_journal is None
    assert gpu_laptop.record().kept == 'cpu'
    captured = capsys.readouterr()
    assert '· Kept the CPU — timed cpu' in captured.out
    assert '✗' not in captured.out + captured.err


def test_a_gpu_its_driver_refuses_finishes_setup_on_the_cpu_and_names_the_fix(gpu_laptop, capsys):
    gpu_laptop.refused = 'Failed to get a WebGPU adapter: No supported adapters'
    assert change('auto') == 0
    assert gpu_laptop.timed == [] and _flavors(gpu_laptop) == ['vulkan', 'cpu']
    check = gpu_laptop.record()
    assert (check.outcome, check.kept) == ('refused', 'cpu')
    out = capsys.readouterr().out
    assert '▲ Kept the CPU' in out and 'Update the GPU driver, then check again' in out
    assert 'fix: daecore setup --accelerator auto' in out
    # The same driver is not tried again until a re-check: the next setup goes straight to the CPU.
    gpu_laptop.transitions.clear()
    assert change('auto') == 0
    assert _flavors(gpu_laptop) == ['cpu'] and gpu_laptop.timed == []


def test_a_gpu_runtime_that_could_not_install_leaves_acceleration_unfinished(gpu_laptop, capsys):
    gpu_laptop.transient = 'the download timed out'
    assert change('auto') == 1
    assert _flavors(gpu_laptop) == ['vulkan'] and gpu_laptop.record() is None
    assert 'the download timed out' in capsys.readouterr().err


@pytest.mark.parametrize('outcome', ['gpu', 'cpu'])
def test_a_gpu_runtime_already_installed_is_timed_where_it_runs(gpu_laptop, outcome, capsys):
    gpu_laptop.gpu_current, gpu_laptop.outcome = True, outcome
    assert change('auto') == 0
    # No GPU runtime is staged or installed just to time it.
    assert gpu_laptop.installed == [] and len(gpu_laptop.timed) == 1
    assert all(request.before_journal is None for request in gpu_laptop.transitions)
    assert _flavors(gpu_laptop) == [outcome.replace('gpu', 'vulkan')]
    assert gpu_laptop.record().kept == outcome


@pytest.mark.parametrize(('outcome', 'installed', 'given_up'), [
    ('cpu', False, ['vulkan']), ('cpu', True, ['vulkan']), ('gpu', False, []), ('unstable', False, []),
    ('refused', False, []),
])
def test_only_a_gpu_that_lost_gives_up_its_downloaded_packages(gpu_laptop, monkeypatch, outcome, installed, given_up):
    """After a noisy timing or a refusal by the driver, Daecore advises to try again, so the download is kept."""
    from daecore import package_install

    discarded = []
    monkeypatch.setattr(package_install, 'discard_overlay', lambda runtime, mode: discarded.append((runtime, mode)))
    gpu_laptop.gpu_current = installed
    if outcome == 'refused':
        gpu_laptop.refused = 'No supported adapters'
    else:
        gpu_laptop.outcome = outcome
    assert change('auto') == 0
    assert [mode for _runtime, mode in discarded] == given_up
    timed = gpu_laptop.timed or gpu_laptop.installed
    assert all(runtime == Path(timed[0]).parent.parent for runtime, _mode in discarded)


@pytest.mark.parametrize('serving, installed', [('vulkan.r1', False), (None, True)],
                         ids=['gpu-record-whose-runtime-check-failed', 'gpu-runtime-under-no-gpu-record'])
def test_timings_too_noisy_to_compare_keep_the_route_the_record_says_serves(gpu_laptop, monkeypatch, serving,
                                                                            installed):
    """A probe that passes or times out says nothing about what serves: only the record does."""
    gpu_laptop.outcome, gpu_laptop.gpu_current = 'unstable', installed
    if serving is not None:
        monkeypatch.setattr(profile, 'load_state_strict', lambda: SimpleNamespace(
            active_profile=serving, requested_mode='auto', requested_source='auto', pending=None,
            acceleration_unfinished=None, verification={'result': 'pass'}))
    assert change('auto') == 0
    assert gpu_laptop.record().kept == ('gpu' if serving else 'cpu')
    assert _flavors(gpu_laptop) == (['vulkan'] if serving else ['cpu'])


def test_a_stored_timing_is_reused_until_setup_accelerator_auto_asks_again(gpu_laptop):
    assert change('auto') == 0
    assert len(gpu_laptop.timed) == 1
    assert change('auto') == 0
    assert len(gpu_laptop.timed) == 1
    assert setup.configure_accelerator('auto') == 0
    assert len(gpu_laptop.timed) == 2


def test_setup_accelerator_auto_tries_a_refused_gpu_again_only_on_a_new_driver(gpu_laptop, monkeypatch, capsys):
    gpu_laptop.refused = 'Failed to get a WebGPU adapter: No supported adapters'
    assert change('auto') == 0
    gpu_laptop.installed.clear()
    gpu_laptop.refused = None
    assert setup.configure_accelerator('auto') == 0
    # The same adapter, driver and runtime would refuse again: nothing is installed or timed.
    assert gpu_laptop.installed == [] and gpu_laptop.timed == []
    assert gpu_laptop.record().outcome == 'refused'
    assert 'update the GPU driver to try it again' in capsys.readouterr().out
    monkeypatch.setattr(profile, 'probe_hardware', lambda: replace(gpu_laptop.hardware, gpu_driver='33.0.101.1000'))
    assert setup.configure_accelerator('auto') == 0
    assert len(gpu_laptop.installed) == 1 and len(gpu_laptop.timed) == 1


def test_naming_the_gpu_route_tries_a_gpu_its_driver_refused_without_a_new_driver(gpu_laptop):
    """Daecore cannot see every driver update, such as a new Linux graphics stack, so naming the route is how a
    GPU it refused is tried again sooner."""
    gpu_laptop.refused = 'Failed to get a WebGPU adapter: No supported adapters'
    assert change('auto') == 0
    assert gpu_laptop.record().outcome == 'refused' and _flavors(gpu_laptop)[-1] == 'cpu'
    gpu_laptop.refused = None

    assert setup.configure_accelerator('vulkan') == 0

    assert _flavors(gpu_laptop)[-1] == 'vulkan'


def test_an_explicit_gpu_mode_is_never_timed(gpu_laptop):
    assert setup.configure_accelerator('vulkan') == 0
    assert gpu_laptop.timed == [] and _flavors(gpu_laptop) == ['vulkan']
    assert gpu_laptop.transitions[0].before_journal is None


def test_a_timing_result_that_cannot_be_saved_stops_instead_of_timing_again(gpu_laptop, monkeypatch, capsys):
    monkeypatch.setattr(profile, 'write_speed_check', lambda check, home=None: None)
    assert change('auto') == 1
    assert len(gpu_laptop.timed) == 1 and _flavors(gpu_laptop) == ['vulkan']
    assert 'could not be read back' in capsys.readouterr().err


def test_only_setup_and_update_can_decline_a_staged_gpu_candidate():
    import daecore

    root = Path(daecore.__file__).parent
    callers = sorted(path.relative_to(root).as_posix() for path in root.rglob('*.py')
                     if 'before_journal=' in path.read_text(encoding='utf-8'))
    assert callers == ['cli/commands/update/candidate.py', 'daemon/profile_setup.py']
