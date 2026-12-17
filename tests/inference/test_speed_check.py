"""Automatic acceleration keeps a GPU only when a timing on this device found it clearly faster."""
from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest

from daecore.inference import probe, profile, speed_check
from daecore.inference.failures import AcceleratorError
from daecore.inference.profile import (
    FLOOR_PROFILE,
    HardwareSnapshot,
    ProfileError,
    cpu_kept_by_timing,
    cpu_timed_faster,
    gpu_recheck_due,
    gpu_runtime_identity,
    load_speed_check,
    mark_speed_check_stale,
    profile_for_mode,
    resolve_requested,
    select_update_target,
    speed_check_path,
    write_speed_check,
)
from daecore.storage.index.model_policy import EMBED_MODEL, RERANKER_MODEL
from tests._helpers.gpu_timing import gpu_timing
from tests._helpers.simulated_host import simulate_host

IRIS = 'Intel(R) Iris(R) Xe Graphics'


@pytest.fixture
def laptop(monkeypatch, tmp_path):
    """The field-report laptop: Windows x64 with an Intel integrated GPU on a known driver."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    (tmp_path / 'home').mkdir()
    simulate_host(monkeypatch, 'win32')
    return HardwareSnapshot('win32', 'AMD64', True, IRIS, 'intel', '32.0.101.7095')


def timed(hardware, outcome='cpu', kept='cpu', **changes):
    return gpu_timing(outcome, kept, adapter=hardware.gpu_detail, driver=hardware.gpu_driver, **changes)


def test_the_gpu_stays_only_when_the_cpu_is_clearly_slower():
    assert speed_check.judge([0.10] * 3, [0.13] * 3, label=IRIS, unstable_keeps='gpu')[:2] == ('gpu', 'gpu')
    # Within the margin is a tie, and a tie goes to the CPU: no GPU runtime, driver or extra memory.
    assert speed_check.judge([0.10] * 3, [0.12] * 3, label=IRIS, unstable_keeps='gpu')[:2] == ('cpu', 'cpu')
    # The field report's laptop: the integrated GPU measured slower than the CPU.
    outcome, kept, reason = speed_check.judge([0.48, 0.50, 0.52], [0.29, 0.30, 0.31], label=IRIS,
                                              unstable_keeps='gpu')
    assert (outcome, kept) == ('cpu', 'cpu')
    assert reason == f'the GPU ({IRIS}) was not clearly faster than the CPU (500 ms against 300 ms per passage)'


def test_noise_that_cannot_change_the_answer_still_decides():
    # Measured on an RTX 3060 Ti: short GPU runs vary by more than half their median, yet even the slowest
    # is over six times faster than the CPU's fastest run.
    gpu, cpu = [0.0342, 0.0598, 0.0691], [0.4632, 0.4565, 0.4364]
    assert speed_check.judge(gpu, cpu, label='NVIDIA GeForce RTX 3060 Ti', unstable_keeps='cpu')[:2] == ('gpu', 'gpu')
    # The same noise on a GPU that cannot be clearly faster even at its best keeps the CPU.
    assert speed_check.judge([0.30, 0.50, 0.62], [0.29, 0.30, 0.31], label=IRIS,
                             unstable_keeps='gpu')[:2] == ('cpu', 'cpu')


@pytest.mark.parametrize('keeps', ['gpu', 'cpu'])
def test_timings_too_noisy_to_compare_keep_the_route_already_serving(keeps):
    outcome, kept, reason = speed_check.judge([0.1, 0.1, 0.4], [0.3] * 3, label=IRIS, unstable_keeps=keeps)
    assert (outcome, kept) == ('unstable', keeps)
    assert 'varied too much to compare' in reason


def test_the_result_round_trips_and_anything_else_is_no_result(laptop, tmp_path):
    check = timed(laptop, reranker={'gpu_ms': 500.0, 'cpu_ms': 300.0, 'gpu_pace': 1.2, 'cpu_pace': 0.9})
    write_speed_check(check)
    assert load_speed_check() == check
    path = speed_check_path()
    stored = json.loads(path.read_bytes())
    damaged = [{'format': 2}, {'kept': 'npu'}, {'outcome': []}, {'kept': []},
               # A refusal or a slower GPU can only keep the CPU, a faster GPU only the GPU.
               {'outcome': 'refused', 'kept': 'gpu'}, {'outcome': 'cpu', 'kept': 'gpu'}, {'outcome': 'gpu', 'kept': 'cpu'},
               {'mode': 'npu'}, {'mode': 'cpu'}, {'runtime': 'onnxruntime==1.24.4'}, {'adapter': 7},
               {'reranker': 'fast'}, {'reranker': {'gpu_pace': 'fast'}}, {'embedder': [1]}, {'stale': 'yes'},
               {'surplus': 1}]
    for unusable in (b'{', b'[]', *(json.dumps({**stored, **change}).encode() for change in damaged)):
        path.write_bytes(unusable)
        assert load_speed_check() is None
    # What a timing writes in its blocks: numbers, a pace that could not be read, and why the embedder stopped.
    noted = replace(check, embedder={'unfinished': 'the timing did not finish within 180 s'},
                    reranker={'gpu_ms': 500.0, 'cpu_ms': 300.0, 'gpu_pace': None, 'cpu_pace': 0.9})
    write_speed_check(noted)
    assert load_speed_check() == noted


def test_a_result_describes_only_the_adapter_driver_and_runtime_it_timed(laptop, monkeypatch):
    vulkan = profile_for_mode('vulkan')
    check = timed(laptop)
    assert check.describes(vulkan, laptop)
    # A driver the probe cannot read now is unknown, not a change.
    assert check.describes(vulkan, replace(laptop, gpu_driver=None))
    assert not check.describes(vulkan, replace(laptop, gpu_driver='32.0.101.8000'))
    assert not check.describes(vulkan, replace(laptop, gpu_detail='AMD Radeon RX 7600'))
    assert not check.describes(vulkan, replace(laptop, gpu_driver=None, gpu_detail='AMD Radeon RX 7600'))
    assert not replace(check, runtime=('onnxruntime==1.0',)).describes(vulkan, laptop)


def test_auto_times_an_untimed_gpu_and_then_follows_what_it_measured(laptop):
    vulkan = profile_for_mode('vulkan')
    first = resolve_requested('auto', laptop)
    assert (first.profile, first.needs_timing) == (vulkan, True)
    write_speed_check(timed(laptop, 'cpu', 'cpu'))
    measured = resolve_requested('auto', laptop)
    assert (measured.profile, measured.needs_timing, measured.reason) == (FLOOR_PROFILE, False, 'measured cpu')
    write_speed_check(timed(laptop, 'gpu', 'gpu'))
    assert (resolve_requested('auto', laptop).profile, resolve_requested('auto', laptop).needs_timing) == (vulkan, False)
    # A driver update, or a re-check the user asked for, times the GPU again.
    assert resolve_requested('auto', replace(laptop, gpu_driver='33.0.101.1')).needs_timing
    mark_speed_check_stale()
    assert load_speed_check().stale and resolve_requested('auto', laptop).needs_timing


def test_auto_never_times_a_machine_whose_vendor_rule_is_the_cpu(laptop):
    cpu_only = replace(laptop, gpu_detected=False, gpu_detail=None, gpu_vendor=None, gpu_driver=None)
    assert resolve_requested('auto', cpu_only).profile == FLOOR_PROFILE
    assert not resolve_requested('auto', cpu_only).needs_timing
    assert not speed_check_path().exists()


def test_an_explicit_mode_ignores_the_timing(laptop):
    write_speed_check(timed(laptop, 'cpu', 'cpu'))
    explicit = resolve_requested('vulkan', laptop)
    assert (explicit.profile, explicit.needs_timing) == (profile_for_mode('vulkan'), False)


@pytest.mark.parametrize('hardware,mode', [
    (HardwareSnapshot('win32', 'AMD64', True, IRIS, 'intel'), 'vulkan'),
    (HardwareSnapshot('darwin', 'arm64', True, 'Apple M2', 'apple'), 'metal'),
])
def test_a_candidate_refuses_an_auto_gpu_route_its_setup_did_not_time(monkeypatch, tmp_path, hardware, mode):
    # Setup times before the candidate starts; an untimed route here means the device changed in between.
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(profile, 'resolve_requested', lambda requested: resolve_requested(requested, hardware))
    with pytest.raises(ProfileError, match='was not timed against the CPU'):
        select_update_target('auto', None, 'python')
    expected = profile_for_mode(mode)
    write_speed_check(gpu_timing('gpu', 'gpu', gpu=expected.profile_id, adapter=hardware.gpu_detail))
    assert select_update_target('auto', None, 'python')[:3] == (expected, 'auto', 'explicit')


def test_status_doctor_and_updates_ask_for_a_new_timing_only_when_the_last_one_no_longer_holds(laptop):
    cpu_auto = SimpleNamespace(requested_mode='auto', mode='cpu')
    gpu_auto = SimpleNamespace(requested_mode='auto', mode='vulkan', active_profile='vulkan.r1')
    measured = replace(timed(laptop), reranker={'gpu_ms': 500.0, 'cpu_ms': 300.0, 'gpu_pace': 1.4, 'cpu_pace': 1.1})
    due = gpu_recheck_due
    assert due(cpu_auto, measured, adapter=IRIS, driver=laptop.gpu_driver) is None
    assert cpu_timed_faster(cpu_auto, measured) and cpu_kept_by_timing(cpu_auto, measured)
    # A route the user chose is theirs: no timing applies to it.
    assert due(SimpleNamespace(requested_mode='cpu', mode='cpu'), measured, driver='33.0') is None
    assert due(SimpleNamespace(requested_mode='vulkan', mode='vulkan'), None) is None
    # Without a timing, the CPU needs none; a GPU chosen before setup timed GPUs does.
    assert due(cpu_auto, None) is None
    assert due(gpu_auto, None) == 'this GPU was chosen before Daecore timed GPUs against the CPU'
    changed = "the GPU, its driver or Daecore's GPU runtime changed since the last timing"
    assert due(cpu_auto, measured, driver='33.0.101.1000') == changed
    assert due(cpu_auto, measured, adapter='NVIDIA GeForce MX450') == changed
    assert due(cpu_auto, replace(measured, runtime=('onnxruntime==1.0',))) == changed
    # An adapter or driver the reader could not see is unknown, not a change.
    assert due(cpu_auto, measured, adapter=None, driver=None) is None
    assert due(cpu_auto, replace(measured, stale=True)) == 'the timing that was asked for did not finish'
    assert due(cpu_auto, replace(measured, outcome='unstable')) == 'the last timing could not compare the GPU with the CPU'
    assert due(gpu_auto, measured) == 'the last timing kept the CPU, but the GPU serves'
    # Searches more than twice as slow as the CPU's timed pace.
    assert measured.pace_note(2.3) == 'Live CPU reranking takes 2.1 times as long as the last check measured'
    assert measured.pace_note(2.1) is None
    # Only a CPU that won on speed counts as faster; a refused GPU still kept the CPU, for its driver.
    refused = replace(measured, outcome='refused')
    assert not cpu_timed_faster(cpu_auto, refused) and cpu_kept_by_timing(cpu_auto, refused)
    assert not cpu_timed_faster(gpu_auto, timed(laptop, 'gpu', 'gpu'))
    assert not cpu_kept_by_timing(gpu_auto, timed(laptop, 'gpu', 'gpu'))
    # A GPU kept by its timing holds only for the route timed: another mode, or another profile of it, does not.
    assert due(gpu_auto, timed(laptop, 'gpu', 'gpu')) is None
    other = 'the GPU route serving now differs from the one Daecore timed'
    assert due(SimpleNamespace(requested_mode='auto', mode='cuda', active_profile='cuda-hybrid.r3'),
               timed(laptop, 'gpu', 'gpu')) == other
    assert due(SimpleNamespace(requested_mode='auto', mode='vulkan', active_profile='vulkan.r0'),
               timed(laptop, 'gpu', 'gpu')) == other


class _Probe:
    def __init__(self, *, stdout='', returncode=0, stderr='', raises=None):
        self.result = SimpleNamespace(stdout=stdout, returncode=returncode, stderr=stderr)
        self.raises, self.calls = raises, []

    def __call__(self, script, **kwargs):
        self.calls.append((script, kwargs))
        if self.raises is not None:
            raise self.raises
        return self.result


def _time(monkeypatch, laptop, fake, *, keeps='cpu'):
    staged = []
    monkeypatch.setattr(speed_check, 'stage_models', lambda: staged.append('models'))
    monkeypatch.setattr(probe, 'run_python_probe', fake)
    check = speed_check.time_device(profile_for_mode('vulkan'), laptop, python='candidate-python',
                                    unstable_keeps=keeps)
    assert staged == ['models']
    return check


def test_a_timing_runs_in_the_candidates_runtime_after_its_models_download(laptop, monkeypatch):
    measured = {'reranker': {'gpu': [0.5, 0.5, 0.52], 'cpu': [0.3, 0.3, 0.31], 'gpu_pace': 1.4, 'cpu_pace': 0.9},
                'embedder': {'gpu': [0.2] * 3, 'cpu': [0.1] * 3}}
    fake = _Probe(stdout='model note\n' + json.dumps(measured) + '\n')
    check = _time(monkeypatch, laptop, fake)
    script, kwargs = fake.calls[0]
    assert kwargs['python'] == 'candidate-python'
    # Session construction comes before the timing's own cap, so the process may run past it.
    assert kwargs['timeout'] > speed_check.CAP_SECONDS
    # The release's own models, the ones the GPU or the CPU would then serve.
    assert (f"measure('vulkan.r1', reranker_model={RERANKER_MODEL!r}, embedder_model={EMBED_MODEL!r})"
            in script)
    assert (check.outcome, check.kept, check.adapter, check.driver) == ('cpu', 'cpu', IRIS, '32.0.101.7095')
    assert check.reranker == {'gpu_ms': 500.0, 'cpu_ms': 300.0, 'gpu_pace': 1.4, 'cpu_pace': 0.9}
    assert check.embedder == {'gpu_ms': 200.0, 'cpu_ms': 100.0}
    assert check.runtime == gpu_runtime_identity('vulkan')


def test_a_gpu_that_cannot_run_the_models_keeps_the_cpu_with_its_cause(laptop, monkeypatch):
    fake = _Probe(stdout=json.dumps({'refused': 'Failed to get a WebGPU adapter: No supported adapters'}))
    check = _time(monkeypatch, laptop, fake)
    assert (check.outcome, check.kept) == ('refused', 'cpu')
    assert check.reason.endswith('cannot run Daecore\'s models on this driver: '
                                 'Failed to get a WebGPU adapter: No supported adapters')


@pytest.mark.parametrize('fake', [
    _Probe(stdout=json.dumps({'incomplete': 'the timing did not finish within 180 s'})),
    _Probe(raises=subprocess.TimeoutExpired('python', 480)),
    _Probe(raises=AcceleratorError('gpu_memory_insufficient')),
    _Probe(returncode=1, stderr='Traceback (most recent call last):\nRuntimeError: the probe failed'),
], ids=['cap', 'process-timeout', 'no-memory', 'crash'])
@pytest.mark.parametrize('keeps', ['gpu', 'cpu'])
def test_a_timing_that_cannot_finish_keeps_the_current_route_and_says_why(laptop, monkeypatch, fake, keeps):
    check = _time(monkeypatch, laptop, fake, keeps=keeps)
    assert (check.outcome, check.kept) == ('unstable', keeps)
    assert check.reason.endswith('the current route stays')


class _Session:
    def __init__(self, seconds, clock, *, route, runs, fails=None, pace=None):
        self.seconds, self.clock, self.fails, self.pace, self.closed = seconds, clock, fails, pace, False
        self.route, self.runs = route, runs

    def rerank(self, _query, passages):
        if self.fails is not None:
            raise self.fails
        self.clock[0] += self.seconds
        self.runs.append(('reranker', self.route))
        return [0.0] * len(passages)

    def embed(self, texts):
        self.clock[0] += self.seconds
        self.runs.append(('embedder', self.route))
        return iter([[0.0]] * len(texts))

    def measured_pace(self):
        return self.pace

    def close(self):
        self.closed = True


@pytest.fixture
def sessions(monkeypatch):
    """Fake model sessions on a fake clock: the GPU's reranker takes 4 s a run, the CPU's 2.4 s."""
    from daecore.inference.model import registry
    from daecore.inference.roles import embedding, lora_reranker

    clock, built, runs = [0.0], [], []

    def route(providers):
        return 'cpu' if providers == ['CPUExecutionProvider'] else 'gpu'

    def reranker(*, providers, model_id):
        session = _Session(2.4 if route(providers) == 'cpu' else 4.0, clock, route=route(providers), runs=runs,
                           pace=0.9 if route(providers) == 'cpu' else 1.4)
        if route(providers) == 'gpu' and built_failure:
            raise built_failure[0]
        built.append((providers, session))
        return session

    def embedder(_model, *, providers, threads, specific_model_path):
        session = _Session(0.8 if route(providers) == 'cpu' else 1.6, clock, route=route(providers), runs=runs)
        if route(providers) == 'gpu' and embedder_failure:
            raise embedder_failure[0]
        built.append((providers, session))
        return session

    built_failure, embedder_failure = [], []
    monkeypatch.setattr(lora_reranker, 'make_reranker', reranker)
    monkeypatch.setattr(embedding, 'create_embedder', embedder)
    monkeypatch.setattr(registry, 'register_embed_model', lambda model: 'embedder-path')
    monkeypatch.setattr(registry, 'filter_embed_providers', lambda _model, providers: providers)
    return SimpleNamespace(clock=clock, now=lambda: clock[0], built=built, runs=runs, failure=built_failure,
                           embedder_failure=embedder_failure)


def test_measure_warms_up_then_times_each_route_in_turn(sessions):
    result = speed_check.measure('vulkan.r1', reranker_model='reranker', embedder_model='embedder', clock=sessions.now)
    assert result['reranker'] == {'gpu': pytest.approx([0.5] * 3), 'cpu': pytest.approx([0.3] * 3),
                                  'gpu_pace': 1.4, 'cpu_pace': 0.9}
    assert result['embedder'] == {'gpu': pytest.approx([0.2] * 3), 'cpu': pytest.approx([0.1] * 3)}
    # Each model's two sessions, GPU first; every one is closed before the next model loads.
    assert [providers for providers, _ in sessions.built] == [
        ['WebGpuExecutionProvider', 'CPUExecutionProvider'], ['CPUExecutionProvider'],
        ['WebGpuExecutionProvider', 'CPUExecutionProvider'], ['CPUExecutionProvider']]
    assert all(session.closed for _, session in sessions.built)
    # One warm-up and three timed runs on each route, in turn, so a slowly warming device cannot favour one.
    assert sessions.runs == [(model, route) for model in ('reranker', 'embedder') for _ in range(4)
                             for route in ('gpu', 'cpu')]
    assert sessions.clock[0] == pytest.approx(4 * 6.4 + 4 * 2.4)


def test_measure_stops_at_its_cap_and_reports_the_device_untimed(sessions):
    result = speed_check.measure('vulkan.r1', reranker_model='reranker', embedder_model='embedder', clock=sessions.now, cap=10.0)
    assert result == {'incomplete': 'the timing did not finish within 10 s'}
    assert all(session.closed for _, session in sessions.built)


def test_measure_tells_a_refused_gpu_from_a_busy_one(sessions):
    from daecore.inference.failures import AcceleratorError

    sessions.failure.append(RuntimeError('Failed to get a WebGPU adapter: No supported adapters'))
    assert speed_check.measure('vulkan.r1', reranker_model='reranker', embedder_model='embedder', clock=sessions.now) == {
        'refused': 'Failed to get a WebGPU adapter: No supported adapters'}
    sessions.failure[0] = AcceleratorError('gpu_provider_failed')
    assert 'refused' in speed_check.measure('vulkan.r1', reranker_model='reranker', embedder_model='embedder',
                                            clock=sessions.now)


@pytest.mark.parametrize('code', ['gpu_memory_insufficient', 'gpu_queue_timeout', 'gpu_execution_timeout',
                                  'gpu_worker_failed', 'gpu_worker_suspect', 'gpu_context_failed'])
def test_a_gpu_worker_that_could_not_finish_leaves_the_device_untimed_not_refused(sessions, code):
    """A refusal keeps the CPU until the driver changes; a slow or busy worker must not cause one."""
    from daecore.inference.failures import AcceleratorError

    sessions.failure.append(AcceleratorError(code, operation='worker startup'))
    assert 'incomplete' in speed_check.measure('vulkan.r1', reranker_model='reranker', embedder_model='embedder',
                                               clock=sessions.now)


def _reported_as_the_providers(cause):
    """A native error as the model memory wrapper reports it: the provider's failure, raised from the original."""
    error = AcceleratorError('gpu_provider_failed', operation='construction', detail=str(cause))
    error.__cause__ = cause
    return error


@pytest.mark.parametrize('failure', [
    PermissionError('cannot publish model lease'), TimeoutError('worker startup'),
    _reported_as_the_providers(PermissionError('the model file is locked')),
], ids=['file', 'deadline', 'file reported as the providers'])
def test_a_gpu_step_that_fails_outside_the_provider_leaves_the_device_untimed(sessions, failure):
    sessions.failure.append(failure)
    assert 'incomplete' in speed_check.measure('vulkan.r1', reranker_model='reranker', embedder_model='embedder',
                                               clock=sessions.now)


@pytest.mark.parametrize('model', ['failure', 'embedder_failure'])
@pytest.mark.parametrize('code', ['gpu_provider_failed', 'gpu_worker_failed'])
def test_a_gpu_that_needs_a_package_file_left_out_is_timed_with_it_put_back(sessions, monkeypatch, model, code):
    from daecore import package_install

    failing, asked = getattr(sessions, model), []
    failing.append(AcceleratorError(code, operation='construction'))

    def restore(runtime):
        asked.append(runtime)
        failing.clear()
        return True

    monkeypatch.setattr(package_install, 'restore_unused_files', restore)
    result = speed_check.measure('vulkan.r1', reranker_model='reranker', embedder_model='embedder', clock=sessions.now)
    assert set(result) == {'reranker', 'embedder'} and set(result['embedder']) == {'gpu', 'cpu'}
    assert len(asked) == 1 and all(session.closed for _, session in sessions.built)


def test_a_timing_that_only_ran_out_of_time_or_memory_puts_no_files_back(sessions, monkeypatch):
    from daecore import package_install

    monkeypatch.setattr(package_install, 'restore_unused_files', lambda runtime: pytest.fail('nothing shows a file is missing'))
    measure = partial(speed_check.measure, 'vulkan.r1', reranker_model='reranker', embedder_model='embedder',
                      clock=sessions.now)
    assert 'incomplete' in measure(cap=10.0)
    sessions.failure.append(AcceleratorError('gpu_memory_insufficient', operation='construction'))
    assert 'incomplete' in measure()


def test_a_gpu_that_cannot_run_the_embedding_model_cannot_serve_however_fast_it_reranks(sessions):
    # A GPU route runs the embedding model on the GPU too; only its speed is advisory.
    sessions.embedder_failure.append(RuntimeError('Failed to get a WebGPU adapter: No supported adapters'))
    assert speed_check.measure('vulkan.r1', reranker_model='reranker', embedder_model='embedder',
                               clock=sessions.now) == {
        'refused': 'the embedding model could not run: Failed to get a WebGPU adapter: No supported adapters'}
    sessions.embedder_failure[0] = AcceleratorError('gpu_memory_insufficient', operation='embedding')
    assert 'unfinished' in speed_check.measure('vulkan.r1', reranker_model='reranker', embedder_model='embedder',
                                               clock=sessions.now)['embedder']


def test_nvidia_adapters_read_as_their_names():
    assert speed_check.adapter_name('GPU 0: NVIDIA GeForce RTX 4090 (UUID: GPU-1234)') == 'NVIDIA GeForce RTX 4090'
    assert speed_check.adapter_name(IRIS) == IRIS
    assert speed_check.adapter_name(None) is None
