"""An accelerated classifier session batches by the live device budget.

The planned path groups rows longest first, sizes each group from the
realization's memory model and the budget read at the call, halves a length
bucket the moment the device refuses it or pages it, and never silently
drops or duplicates a row.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

import daecore.inference.roles.classifier as cc
from daecore.inference import profile as execution_profile
from daecore.inference.batch_geometry import RealizationGeometry, SessionGeometry
from daecore.inference.profile import ProviderCircuits
from daecore.inference.providers import provider_entries
from daecore.inference.roles import classifier_artifacts
from daecore.inference.roles.classifier import FACETS, FacetClassifier
from daecore.inference.roles.classifier_artifacts import ClassifierRealization
from tests._helpers.memory_capacity import capacity
from tests.inference._batch_support import warm_background_holds

MIB = 1024 * 1024
GEOMETRY = RealizationGeometry(
    max_tokens=768, floor_rows=8, max_rows=32,
    bytes_per_row_token=284_000, reference_ms_per_row=45.0,
)


class _LengthTokenizer:
    """Token length equals character count; keeps the planning arithmetic visible."""

    def encode_batch(self, texts):
        class _Encoding:
            def __init__(self, text):
                self.ids = list(range(len(text)))

        return [_Encoding(text) for text in texts]


def _reading(budget_mib: int):
    return capacity(budget_mib * MIB)


@pytest.fixture(autouse=True)
def _isolated_circuits(tmp_path, monkeypatch):
    circuits = ProviderCircuits(tmp_path)
    monkeypatch.setattr(execution_profile, 'default_circuits', lambda: circuits)
    return circuits


def _planned_classifier(monkeypatch, budget_mib: int | None, *, rebuilt_budget_mib=None) -> FacetClassifier:
    """An instance serving on CUDA with a planned session; a rebuild on CUDA
    installs a session planned from ``rebuilt_budget_mib``, a fallthrough to
    CPU installs the single-row session of the pinned CPU realization."""
    live_budget = [budget_mib]
    classifier = object.__new__(FacetClassifier)
    classifier._length_tok = _LengthTokenizer()
    classifier._prompt_prefix = ''
    classifier._lead_provider = 'CUDAExecutionProvider'
    classifier._role = cc.ModelRole.BULK_CLASSIFICATION
    classifier._providers = None
    classifier._tiers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    classifier._tier_index = 0
    classifier._session = SimpleNamespace(device_memory=lambda **kw: None if live_budget[0] is None else _reading(live_budget[0]))
    classifier._tier_lock = threading.RLock()
    classifier._session_generation = 1
    classifier._primary_hold_until = 0.0
    classifier._primary_held = False
    classifier._restore_attempted_at = None
    classifier.model_dir = Path('classifier-under-test')
    classifier._geometry = warm_background_holds(
        SessionGeometry(GEOMETRY, None if budget_mib is None else _reading(budget_mib)))
    classifier._realizations = classifier_artifacts.CLASSIFIER_BUNDLE.realizations
    classifier._fixed_rows = None
    classifier.builds = []

    def build():
        live_budget[0] = rebuilt_budget_mib
        tier = classifier._tiers[classifier._tier_index]
        classifier.builds.append(tier)
        classifier._lead_provider = tier
        classifier._session = SimpleNamespace(device_memory=lambda **kw: None if live_budget[0] is None else _reading(live_budget[0]))
        classifier._geometry = (
            warm_background_holds(
                SessionGeometry(GEOMETRY, None if rebuilt_budget_mib is None else _reading(rebuilt_budget_mib)))
            if tier == 'CUDAExecutionProvider'
            else None
        )
        classifier._fixed_rows = classifier._realization_for(tier).fixed_rows
        classifier._session_generation += 1

    monkeypatch.setattr(classifier, '_build_session', build)
    return classifier


def _probs_recorder(calls, *, refuse=None, slow=None):
    """A direct_probs double that records batches and can refuse or stall one."""
    refused = {'done': False}

    def direct_probs(batch):
        calls.append(list(batch))
        if refuse is not None and len(batch) >= refuse and not refused['done']:
            refused['done'] = True
            raise RuntimeError('Not enough memory resources are available to complete this operation.')
        return [[0.1, 0.2, 0.3, 0.4, 0.5] for _ in batch]

    return direct_probs


def test_background_classifier_replans_after_each_completed_hold(monkeypatch):
    from daecore.inference.execution import current_batch_hold, record_background_hold

    classifier = _planned_classifier(monkeypatch, 7000)
    classifier._geometry.session_started()
    calls = []

    def measured(texts):
        calls.append(list(texts))
        record_background_hold('CUDAExecutionProvider', 'inference', .01, outcome='completed',
                               batch=current_batch_hold())
        return [[int(text) / 10] * len(FACETS) for text in texts]

    texts = [str(i) for i in range(8)]
    posteriors = [{} for _ in texts]
    classifier._classify_planned(texts, measured, posteriors, None)
    assert [len(call) for call in calls] == [1, 2, 4, 1]
    assert [row[FACETS[0]] for row in posteriors] == [i / 10 for i in range(8)]


@pytest.mark.parametrize('code,expected', [('gpu_capacity_unknown', [4, 1, 1, 1, 1]),
                                         ('gpu_memory_insufficient', [4, 2, 2])])
def test_admission_pressure_does_not_demote_or_change_learned_ceilings(monkeypatch, code, expected):
    from daecore.inference.failures import AcceleratorError

    classifier = _planned_classifier(monkeypatch, 7000)
    texts, calls = ['hello'] * 4, []

    def direct(batch):
        calls.append(len(batch))
        if len(calls) == 1:
            raise AcceleratorError(code)
        return [[.1] * len(FACETS) for _ in batch]

    posteriors = [{} for _ in texts]
    classifier._classify_planned(texts, direct, posteriors, None)
    assert calls == expected
    assert all(row == dict.fromkeys(FACETS, .1) for row in posteriors)
    assert classifier._geometry.overflow_events == 0
    assert classifier._tier_index == 0 and classifier.builds == []
    classifier._classify_planned(texts, direct, posteriors, None)
    assert calls[-1] == 4


def test_final_batch_marker_survives_replanning_without_changing_results(monkeypatch):
    from daecore.inference.execution import final_inference_batch
    from daecore.inference.failures import AcceleratorError

    classifier = _planned_classifier(monkeypatch, 7000)
    observed = []

    def direct(batch):
        observed.append((len(batch), final_inference_batch()))
        if len(observed) == 1:
            raise AcceleratorError('gpu_memory_insufficient')
        return [[.1] * len(FACETS) for _ in batch]

    texts = ['hello'] * 4
    posteriors = [{} for _ in texts]
    classifier._classify_planned(texts, direct, posteriors, None)
    assert observed == [(4, True), (2, False), (2, True)]
    assert all(row == dict.fromkeys(FACETS, .1) for row in posteriors)
    assert final_inference_batch() is True


def test_resident_classifier_contention_spends_the_shared_gpu_allowance(monkeypatch):
    import time

    from daecore.inference.execution import inference_request
    from daecore.inference.failures import AcceleratorError

    classifier = _planned_classifier(monkeypatch, 7000)
    entered, release = threading.Event(), threading.Event()

    def occupy():
        with classifier._tier_lock:
            entered.set()
            release.wait(1)

    thread = threading.Thread(target=occupy)
    thread.start()
    try:
        assert entered.wait(1)
        with inference_request(deadline=time.perf_counter() + 5) as budget:
            budget.wait_remaining = .01
            with pytest.raises(AcceleratorError) as caught:
                classifier._classify_planned(['text'], _probs_recorder([]), [{}], None)
            assert caught.value.code == 'gpu_queue_timeout' and budget.wait_remaining == 0
    finally:
        release.set()
        thread.join(2)


def test_rows_are_grouped_longest_first_by_the_budget_plan(monkeypatch):
    classifier = _planned_classifier(monkeypatch, budget_mib=7256)
    texts = ['a' * 700, 'b' * 100, 'c' * 700, 'd' * 40, 'e' * 320]
    calls: list = []
    posteriors = [{} for _ in texts]
    progress = []
    classifier._classify_planned(texts, _probs_recorder(calls), posteriors, lambda done, total: progress.append((done, total)))
    rows_at_768 = classifier._geometry.rows_for(768)
    assert rows_at_768 > 2
    assert calls[0] == ['a' * 700, 'c' * 700, 'e' * 320, 'b' * 100, 'd' * 40][:rows_at_768]
    assert all(posterior == dict(zip(FACETS, [0.1, 0.2, 0.3, 0.4, 0.5], strict=False)) for posterior in posteriors)
    assert progress[-1] == (len(calls), len(calls))
    assert [done for done, _ in progress] == list(range(1, len(calls) + 1))


def test_an_unreadable_budget_plans_one_row(monkeypatch):
    classifier = _planned_classifier(monkeypatch, budget_mib=None)
    texts = ['x' * 768] * 20
    calls: list = []
    classifier._classify_planned(texts, _probs_recorder(calls), [{} for _ in texts], None)
    assert [len(batch) for batch in calls] == [1] * 20


def test_a_long_call_replans_when_the_live_budget_changes_without_a_session_transition(monkeypatch):
    classifier = _planned_classifier(monkeypatch, budget_mib=7256)
    rows = classifier._geometry.rows_for(768)
    budget = [7256]
    monkeypatch.setattr(classifier._session, 'device_memory', lambda **_kwargs: _reading(budget[0]))
    calls = []
    texts = ['x' * 768] * (rows * 3)
    posteriors = [{} for _ in texts]

    def progress(_done, _total):
        budget[0] = 2000

    classifier._classify_planned(texts, _probs_recorder(calls), posteriors, progress)
    assert len(calls[0]) == rows
    assert all(len(batch) < rows for batch in calls[1:])
    assert sum(map(len, calls)) == len(texts)
    assert all(posteriors)
    assert classifier.builds == []


def test_successful_tokenization_and_execution_cannot_cross_another_callers_fallthrough(monkeypatch):
    import numpy as np

    classifier = _planned_classifier(monkeypatch, budget_mib=7256)
    tokenizing = threading.Event()
    proceed = threading.Event()
    other_started = threading.Event()
    other_finished = threading.Event()
    calls = []

    class Tokenizer:
        def encode_batch(self, texts):
            if len(texts) == 8:
                tokenizing.set()
                assert proceed.wait(5)
            return [SimpleNamespace(ids=[2 if text == 'fault' else 1], attention_mask=[1]) for text in texts]

    class Session:
        def __init__(self, provider):
            self.provider = provider

        def device_memory(self, **kwargs):
            return _reading(7256)

        def run(self, _names, feeds):
            rows = len(feeds['input_ids'])
            calls.append((self.provider, rows))
            if self.provider == 'CUDAExecutionProvider' and feeds['input_ids'][0][0] == 2:
                raise RuntimeError('Could not find an implementation for GatherElements')
            return [np.zeros((rows, 5), dtype=np.float32)]

    build = classifier._build_session

    def rebuild():
        build()
        classifier._session = Session(classifier._lead_provider)

    monkeypatch.setattr(classifier, '_build_session', rebuild)
    classifier._session = Session('CUDAExecutionProvider')
    classifier._tok = Tokenizer()
    first = [{} for _ in range(8)]
    second = [{}]

    def other():
        other_started.set()
        try:
            classifier._classify_planned(['fault'], classifier._direct_probs_onnx, second, None)
        finally:
            other_finished.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        work = pool.submit(classifier._classify_planned, ['x' * 768] * 8, classifier._direct_probs_onnx, first, None)
        try:
            assert tokenizing.wait(5)
            transition = pool.submit(other)
            assert other_started.wait(5)
            assert not other_finished.wait(0.1)
            assert calls == []
        finally:
            proceed.set()
        work.result(timeout=5)
        transition.result(timeout=5)
    assert all(first) and all(second)
    assert calls == [('CUDAExecutionProvider', 8), ('CUDAExecutionProvider', 1), ('CPUExecutionProvider', 1)]
    assert classifier.builds == ['CPUExecutionProvider']


def test_a_refused_allocation_halves_the_bucket_and_replans_only_those_rows(monkeypatch):
    classifier = _planned_classifier(monkeypatch, budget_mib=7256)
    rows = classifier._geometry.rows_for(768)
    texts = ['x' * 768] * (rows * 2)
    calls: list = []
    posteriors = [{} for _ in texts]
    classifier._classify_planned(texts, _probs_recorder(calls, refuse=rows), posteriors, None)
    assert len(calls[0]) == rows  # the refused attempt
    assert all(len(batch) <= rows // 2 for batch in calls[1:])
    assert sum(len(batch) for batch in calls[1:]) == len(texts)
    assert all(posteriors)
    assert classifier._geometry.rows_for(768) == rows // 2


def test_a_single_refused_row_finishes_the_call_on_the_next_tier_without_an_incident(monkeypatch, capsys):
    """Contention is not a provider fault: the row the device cannot hold at
    any batch size runs on the floor, nothing is counted, the fallthrough is
    announced, and the primary is held off before it is tried again."""
    classifier = _planned_classifier(monkeypatch, budget_mib=7256)
    texts = ['x' * 768, 'y' * 700]
    calls: list = []

    def direct_probs(batch):
        calls.append((classifier._lead_provider, list(batch)))
        if classifier._lead_provider == 'CUDAExecutionProvider':
            raise RuntimeError('CUDA out of memory')
        return [[0.1, 0.2, 0.3, 0.4, 0.5] for _ in batch]

    posteriors = [{} for _ in texts]
    classifier._classify_planned(texts, direct_probs, posteriors, None)
    assert all(posteriors)
    assert classifier.builds == ['CPUExecutionProvider']
    assert classifier._tier_index == 1 and classifier._geometry is None
    floor = [batch for provider, batch in calls if provider == 'CPUExecutionProvider']
    assert [len(batch) for batch in floor] == [1] * len(texts)
    assert sorted(text for batch in floor for text in batch) == sorted(texts)
    assert classifier._primary_hold_until > 0
    assert execution_profile.default_circuits().snapshot_all() == {}
    assert 'falls through CUDAExecutionProvider -> CPUExecutionProvider' in capsys.readouterr().err


class _ContendedDevice:
    """The primary's device as the worker reports it, on a test clock.

    Each row the CPU floor answers advances the clock two seconds, so one
    long call spans a held primary's re-check interval. ``room`` is what the
    worker reports; while ``refuse`` holds, CUDA raises ``fault`` for any row.
    """

    def __init__(self, monkeypatch, classifier):
        self.classifier = classifier
        self.now = 1_000.0
        self.room = False
        self.refuse = True
        self.fault = RuntimeError('CUDA out of memory')
        self.checks: list[float] = []
        self.answered: list[tuple[str, int]] = []
        self.on_floor_row = lambda rows: None
        monkeypatch.setattr(cc, 'time', SimpleNamespace(monotonic=lambda: self.now, perf_counter=time.perf_counter))
        monkeypatch.setattr(cc, 'device_capacity', self._device_capacity)

    def _device_capacity(self, provider, model_path):
        assert provider == 'CUDAExecutionProvider'
        assert model_path == self.classifier.model_dir / 'model.onnx'
        self.checks.append(self.now)
        return capacity(6 << 30 if self.room else 100 * MIB, provider=provider), 1 << 30

    def direct_probs(self, batch):
        provider = self.classifier._lead_provider
        if provider == 'CUDAExecutionProvider' and self.refuse:
            raise self.fault
        self.answered.append((provider, len(batch)))
        if provider == 'CPUExecutionProvider':
            self.now += 2.0
            self.on_floor_row(self.served('CPUExecutionProvider'))
        return [[0.1, 0.2, 0.3, 0.4, 0.5] for _ in batch]

    def served(self, provider: str) -> int:
        return sum(rows for lead, rows in self.answered if lead == provider)


def test_a_long_call_returns_to_the_primary_once_its_device_has_room(monkeypatch):
    """A primary moved off for capacity is re-checked between batches by
    free memory alone and rebuilt once its device can hold it, so a long
    call stays on the floor only while the contention lasts."""
    classifier = _planned_classifier(monkeypatch, budget_mib=7256, rebuilt_budget_mib=7256)
    device = _ContendedDevice(monkeypatch, classifier)

    def contention_clears(rows):
        if rows == 5:
            device.room, device.refuse = True, False

    device.on_floor_row = contention_clears
    texts = ['x' * 768] * 24
    posteriors = [{} for _ in texts]
    classifier._classify_planned(texts, device.direct_probs, posteriors, None)
    assert classifier.builds == ['CPUExecutionProvider', 'CUDAExecutionProvider']
    # Refused at t=1000, then checked every five seconds: no room at 1006,
    # room at 1012, with nothing rebuilt in between.
    assert device.checks == [1006.0, 1012.0]
    assert device.served('CPUExecutionProvider') == 6
    assert device.served('CUDAExecutionProvider') == len(texts) - 6
    assert all(posteriors)
    assert classifier._tier_index == 0
    assert execution_profile.default_circuits().snapshot_all() == {}


def test_a_primary_refused_again_soon_after_returning_stays_off_for_a_minute(monkeypatch):
    """Free memory can read high while the device still refuses a row; the
    second refusal holds the primary off for a minute, not one re-check
    interval, so a flickering device cannot cost a rebuild every few seconds."""
    classifier = _planned_classifier(monkeypatch, budget_mib=7256, rebuilt_budget_mib=7256)
    device = _ContendedDevice(monkeypatch, classifier)
    device.room = True

    def refuses_until_second_fallthrough(_rows):
        device.refuse = len(classifier.builds) < 3

    device.on_floor_row = refuses_until_second_fallthrough
    texts = ['x' * 768] * 40
    posteriors = [{} for _ in texts]
    classifier._classify_planned(texts, device.direct_probs, posteriors, None)
    assert classifier.builds == ['CPUExecutionProvider', 'CUDAExecutionProvider'] * 2
    # Restored at 1006 and refused at once; the next check waits until 1066.
    assert device.checks == [1006.0, 1066.0]
    assert all(posteriors)
    assert execution_profile.default_circuits().snapshot_all() == {}


def test_a_faulting_primary_is_not_restored_within_the_call(monkeypatch):
    """A provider fault is the circuit's to retry at a later call: time on
    the floor never rebuilds the faulting tier mid-call, whatever its room."""
    classifier = _planned_classifier(monkeypatch, budget_mib=7256)
    device = _ContendedDevice(monkeypatch, classifier)
    device.room = True
    device.fault = RuntimeError('Could not find an implementation for GatherElements')
    texts = ['x' * 768] * 40
    classifier._classify_planned(texts, device.direct_probs, [{} for _ in texts], None)
    assert classifier.builds == ['CPUExecutionProvider']
    assert device.checks == []
    assert device.served('CPUExecutionProvider') == len(texts)


def test_a_refused_row_on_the_floor_propagates(monkeypatch):
    classifier = _planned_classifier(monkeypatch, budget_mib=7256)
    classifier._tiers = ['CUDAExecutionProvider']

    def direct_probs(batch):
        raise RuntimeError('CUDA out of memory')

    with pytest.raises(RuntimeError, match='out of memory'):
        classifier._classify_planned(['x' * 768], direct_probs, [{}], None)


def test_a_session_replaced_mid_call_replans_the_pending_rows_against_it(monkeypatch):
    """A retry rebuilds the session with a fresh budget read; the rows still
    pending follow the new plan, not the one made for the old session."""
    classifier = _planned_classifier(monkeypatch, budget_mib=7256, rebuilt_budget_mib=2000)
    rows = classifier._geometry.rows_for(768)
    assert rows > 4
    texts = ['x' * 768] * (rows * 2)
    calls: list = []
    classifier._session.execution_identity = 'first'

    def direct_probs(batch):
        calls.append(list(batch))
        if len(calls) == 1:
            # The native owner recovered the completed unit. Future batches
            # observe its replacement identity and current memory budget.
            classifier._session.execution_identity = 'replacement'
            classifier._session.device_memory = lambda: _reading(2000)
        return [[0.1, 0.2, 0.3, 0.4, 0.5] for _ in batch]

    posteriors = [{} for _ in texts]
    classifier._classify_planned(texts, direct_probs, posteriors, None)
    assert classifier.builds == []
    rebuilt_rows = classifier._geometry.rows_for(768)
    assert rebuilt_rows < rows
    assert len(calls[0]) == rows
    assert all(len(batch) <= rebuilt_rows for batch in calls[1:])
    assert sum(len(batch) for batch in calls[1:]) == len(texts) - rows
    assert all(posteriors)


def test_a_fallthrough_mid_call_finishes_one_row_at_a_time_on_the_floor(monkeypatch):
    """The CPU realization serves single rows: a batch only pads and grows
    attention scratch there, with no throughput gain."""
    classifier = _planned_classifier(monkeypatch, budget_mib=7256)
    texts = ['x' * 768] * 100
    calls: list = []

    def direct_probs(batch):
        calls.append((classifier._lead_provider, len(batch)))
        if classifier._lead_provider == 'CUDAExecutionProvider':
            raise RuntimeError('Could not find an implementation for GatherElements')
        return [[0.1, 0.2, 0.3, 0.4, 0.5] for _ in batch]

    posteriors = [{} for _ in texts]
    classifier._classify_planned(texts, direct_probs, posteriors, None)
    assert classifier.builds == ['CPUExecutionProvider']
    floor_calls = [size for provider, size in calls if provider == 'CPUExecutionProvider']
    assert classifier_artifacts.CLASSIFIER_BUNDLE.realization_for('CPUExecutionProvider').fixed_rows == 1
    assert floor_calls == [1] * len(texts)
    assert all(posteriors)


def test_a_lead_without_a_registered_realization_keeps_the_legacy_batch(monkeypatch):
    classifier = _planned_classifier(monkeypatch, budget_mib=None)
    classifier._geometry = None
    classifier._fixed_rows = None
    texts = ['x' * 10] * (cc.BATCH_SIZE + 1)
    calls: list = []
    classifier._classify_planned(texts, _probs_recorder(calls), [{} for _ in texts], None)
    assert [len(batch) for batch in calls] == [cc.BATCH_SIZE, 1]


def test_paging_is_judged_on_the_attempt_that_answered_not_on_a_retry(monkeypatch):
    """A retry's rebuild takes seconds; that time is not the batch's and
    must not halve its bucket."""
    classifier = _planned_classifier(monkeypatch, budget_mib=7256, rebuilt_budget_mib=7256)
    rows = classifier._geometry.rows_for(768)
    texts = ['x' * 768] * (rows * 3)
    calls: list = []
    now = [0.]
    classifier._session.execution_identity = 'first'
    classifier._session.last_run_seconds = .1

    def direct_probs(batch):
        calls.append(list(batch))
        now[0] += 100.  # queueing and recovery took time, the winning native batch did not
        if len(calls) == 2:
            classifier._session.execution_identity = 'replacement'
        return [[0.1, 0.2, 0.3, 0.4, 0.5] for _ in batch]

    monkeypatch.setattr(cc, 'time', SimpleNamespace(perf_counter=lambda: now[0], monotonic=time.monotonic))
    posteriors = [{} for _ in texts]
    classifier._classify_planned(texts, direct_probs, posteriors, None)
    assert classifier.builds == []
    assert classifier._geometry.snapshot()['learned_ceilings'] == {}
    assert all(posteriors)


def test_other_runtime_errors_propagate_untouched(monkeypatch):
    classifier = _planned_classifier(monkeypatch, budget_mib=7256)

    def direct_probs(batch):
        raise ValueError('input_ids has invalid dimensions')

    with pytest.raises(ValueError, match='invalid dimensions'):
        classifier._classify_planned(['x' * 10, 'y' * 10], direct_probs, [{}, {}], None)


def test_a_batch_that_ran_like_paged_overflow_shrinks_the_remaining_queue(monkeypatch):
    classifier = _planned_classifier(monkeypatch, budget_mib=7256)
    rows = classifier._geometry.rows_for(768)
    texts = ['x' * 768] * (rows * 3)
    calls: list = []
    # First run of the full-row shape compiles and is not judged; the second
    # warm run of the same shape is far slower than reference and is.
    clock = iter([0.0, 0.1, 100.0, 1100.0] + [float(i) for i in range(2000, 2200)])
    monkeypatch.setattr(cc.time, 'perf_counter', lambda: next(clock))
    classifier._classify_planned(texts, _probs_recorder(calls), [{} for _ in texts], None)
    assert [len(batch) for batch in calls[:2]] == [rows, rows]
    assert all(len(batch) <= rows // 2 for batch in calls[2:])
    assert sum(len(batch) for batch in calls) == len(texts)


def test_bundle_realizations_supply_provider_geometry(monkeypatch):
    from types import SimpleNamespace

    from daecore import runtime_contracts

    monkeypatch.setattr(runtime_contracts, 'sys', SimpleNamespace(platform='linux'))
    spec = classifier_artifacts.ClassifierBundleSpec(
        bundle_id='daecore/classifier', hf_repo='x/y', revision='r', onnx_file='model.onnx',
        realizations=(
            ClassifierRealization('CPUExecutionProvider', 'k-cpu'),
            ClassifierRealization('CUDAExecutionProvider', 'k-cuda', GEOMETRY),
        ),
    )
    assert tuple(entry.provider for entry in spec.realizations) == ('CPUExecutionProvider', 'CUDAExecutionProvider')
    assert spec.realization_for('CUDAExecutionProvider').geometry is GEOMETRY
    assert spec.realization_for('WebGpuExecutionProvider') is None
    assert tuple(entry.provider for entry in classifier_artifacts.CLASSIFIER_BUNDLE.realizations) == (
        'CPUExecutionProvider', 'CUDAExecutionProvider', 'WebGpuExecutionProvider', 'WebGpuExecutionProvider',
    )
    assert classifier_artifacts.CLASSIFIER_BUNDLE.realization_for('CPUExecutionProvider').geometry is None
    for provider in ('CUDAExecutionProvider', 'WebGpuExecutionProvider'):
        geometry = classifier_artifacts.CLASSIFIER_BUNDLE.realization_for(provider).geometry
        floor = 4 if provider == 'CUDAExecutionProvider' else 1
        assert (geometry.floor_rows, geometry.max_rows, geometry.max_tokens) == (floor, 8, classifier_artifacts.GLICLASS_MAX_LEN)


class TestProviderEntries:
    def test_cuda_always_runs_without_tensorfloat32(self):
        assert provider_entries(['CUDAExecutionProvider', 'CPUExecutionProvider']) == [
            ('CUDAExecutionProvider', {'use_tf32': '0'}),
            'CPUExecutionProvider',
        ]

    def test_a_memory_limit_caps_the_cuda_arena_at_the_planned_budget(self):
        entries = provider_entries(['CUDAExecutionProvider'], cuda_memory_limit_bytes=1234)
        assert entries == [('CUDAExecutionProvider', {
            'use_tf32': '0', 'gpu_mem_limit': '1234', 'arena_extend_strategy': 'kSameAsRequested',
        })]

    def test_other_providers_pass_through_unchanged(self):
        assert provider_entries(['WebGpuExecutionProvider', 'CPUExecutionProvider'], cuda_memory_limit_bytes=5) == [
            'WebGpuExecutionProvider', 'CPUExecutionProvider',
        ]

    def test_a_non_positive_limit_is_refused(self):
        with pytest.raises(ValueError):
            provider_entries(['CUDAExecutionProvider'], cuda_memory_limit_bytes=0)


@pytest.mark.parametrize('pressure_returns', [False, True], ids=['proven', 'refused'])
def test_a_lowered_ceiling_trials_its_growth_in_a_later_call(monkeypatch, pressure_returns):
    from daecore.inference import batch_geometry

    monkeypatch.setattr(batch_geometry, 'REGROWTH_SUCCESSES', 1)
    monkeypatch.setattr(batch_geometry, 'REGROWTH_INTERVAL_SECONDS', 0.)
    classifier = _planned_classifier(monkeypatch, budget_mib=7256)
    rows = classifier._geometry.rows_for(768)
    texts = ['x' * 768] * (rows * 3)

    def sizes(refuse):
        calls: list = []
        posteriors = [{} for _ in texts]
        classifier._classify_planned(texts, _probs_recorder(calls, refuse=refuse), posteriors, None)
        assert all(posteriors)
        return [len(batch) for batch in calls]

    lowered = sizes(rows)
    assert lowered[0] == rows and all(size <= rows // 2 for size in lowered[1:])
    assert list(classifier._geometry.snapshot()['ceiling_trials'].values()) == [rows // 2]
    if pressure_returns:
        refused = sizes(rows)
        assert refused[0] == rows and all(size <= rows // 2 for size in refused[1:])
        assert classifier._geometry.snapshot()['ceiling_trials'] == {}
        assert all(size <= rows // 2 for size in sizes(None)), 'a failed trial waits before the next'
    else:
        assert sizes(None)[:2] == [rows, rows]
        assert classifier._geometry.snapshot()['ceiling_trials'] == {}, 'the grown size was proven'


def test_calls_that_each_fit_one_batch_still_earn_growth(monkeypatch):
    """Learning comes from every completed batch, the final one included, so a workload of
    single-batch calls can still prove its lowered ceiling and trial growth."""
    from daecore.inference import batch_geometry

    monkeypatch.setattr(batch_geometry, 'REGROWTH_SUCCESSES', 1)
    monkeypatch.setattr(batch_geometry, 'REGROWTH_INTERVAL_SECONDS', 0.)
    classifier = _planned_classifier(monkeypatch, budget_mib=7256)
    rows = classifier._geometry.rows_for(768)
    lowered = classifier._geometry.note_overflow(rows, 768)
    texts = ['x' * 768] * lowered
    for _ in range(3):
        calls: list = []
        classifier._classify_planned(texts, _probs_recorder(calls, refuse=None), [{} for _ in texts], None)
        assert [len(batch) for batch in calls] == [lowered]
    assert list(classifier._geometry.snapshot()['ceiling_trials'].values()) == [lowered]
