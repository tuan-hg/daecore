"""The classifier's provider-fault policy: native recovery, then fallthrough, then recovery by campaign."""
import threading
import time
from pathlib import Path

import pytest

import daecore.inference.roles.classifier as cc
from daecore.inference import profile as execution_profile
from daecore.inference.profile import ModelRole, ProviderCircuits, RolePlacement
from daecore.inference.roles import classifier_artifacts
from daecore.inference.roles.classifier import FacetClassifier
from daecore.inference.roles.classifier_artifacts import ClassifierRealization

CUDA = 'CUDAExecutionProvider'
VULKAN = 'WebGpuExecutionProvider'
CPU = 'CPUExecutionProvider'
ROLE = ModelRole.BULK_CLASSIFICATION
# The specified recovery: a 30-minute wait, then a half-open campaign of 25 batches.
HALF_OPEN_WAIT_SECONDS = 30 * 60.0
CAMPAIGN_BATCHES = 25


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def circuits(tmp_path, monkeypatch):
    clock = _Clock()
    circuits = ProviderCircuits(tmp_path, clock=clock)
    circuits.clock = clock
    monkeypatch.setattr(execution_profile, 'default_circuits', lambda: circuits)
    return circuits


def _classifier(
    monkeypatch, tiers, *, rebuilds: list, failing_builds=(), capacity_builds=(),
) -> FacetClassifier:
    """An instance whose tier builder is a double: it records the tier it
    built on, faults on ``failing_builds`` like a lost device, and refuses
    ``capacity_builds`` like a device with no room for the session."""
    classifier = object.__new__(FacetClassifier)
    classifier._role = ROLE
    classifier.model_dir = Path('classifier')
    classifier._providers = None
    classifier._tiers = list(tiers)
    classifier._tier_index = 0
    classifier._lead_provider = tiers[0]
    # An explicit chain with no registered realizations, as a bare instance serves.
    classifier._realizations = ()
    classifier._session = object()
    classifier._geometry = None
    classifier._tier_lock = threading.RLock()
    classifier._session_generation = 1
    classifier._primary_hold_until = 0.0
    classifier._primary_held = False
    classifier._restore_attempted_at = None

    def build():
        tier = classifier._tiers[classifier._tier_index]
        rebuilds.append(tier)
        if tier in capacity_builds:
            raise RuntimeError('CUDA out of memory: the session arena could not be allocated')
        if tier in failing_builds:
            raise RuntimeError(f'{tier} session construction failed: device lost')
        classifier._lead_provider = tier
        classifier._session = object()
        classifier._session_generation += 1

    monkeypatch.setattr(classifier, '_build_session', build)
    return classifier


def test_fallthrough_releases_native_allocation_before_building_the_next_tier(monkeypatch, circuits):
    from types import SimpleNamespace

    builds, releases = [], []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=builds)
    retained = SimpleNamespace(close=lambda: releases.append('released'))
    classifier._session = retained
    build = classifier._build_session

    def build_after_release():
        assert releases == ['released'], 'native allocation survived into its replacement'
        build()

    monkeypatch.setattr(classifier, '_build_session', build_after_release)
    assert classifier._fall_through('unresolved primary')
    assert builds == [CPU] and classifier._session is not retained


def _faulting(faults: list, *, then=None):
    """A direct_probs double raising the queued faults, then answering."""
    calls = []

    def direct_probs(batch):
        calls.append(list(batch))
        if faults:
            raise faults.pop(0)
        return [[0.5] * 5 for _ in batch]

    direct_probs.calls = calls
    return direct_probs


@pytest.mark.parametrize('mode', ['provider', 'fatal', 'rebuild_fatal', 'always_fatal'])
def test_native_recovery_precedes_classifier_fallthrough(monkeypatch, circuits, tmp_path, capsys, mode):
    from functools import partial
    from multiprocessing import get_context

    import numpy as np

    from daecore.inference.execution import inference_request, inference_wait
    from daecore.inference.sessions import model_worker as worker
    from tests.inference._worker_recovery_support import faulting_worker

    now = [1000.]
    ctx = get_context('spawn')
    counts, first_pid = ctx.Array('i', [0, 0]), ctx.Value('i', 0)
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts, mode=mode),
                                  clock=lambda: now[0])
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    builds = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=builds)
    classifier.model_dir = tmp_path
    native = worker.WorkerSession(tmp_path / 'model.onnx', providers=[CUDA])
    classifier._session = native

    def direct_probs(batch):
        if classifier._lead_provider == CUDA:
            native.run(None, {'input_ids': np.ones((len(batch), 32), dtype=np.int64)})
        return [[0.5] * 5 for _ in batch]

    try:
        with inference_request(deadline=time.perf_counter() + 10), inference_wait('required'):
            if mode in {'provider', 'fatal'}:
                assert classifier._run_direct(direct_probs, ['a', 'b'])[0] == [[0.5] * 5] * 2
                assert builds == [] and classifier._lead_provider == CUDA
                # A session fault replaces only the session; a fatal one, its worker.
                assert client.generation == (2 if mode == 'fatal' else 1)
                assert circuits.snapshot_all() == {}
                assert 'falls through' not in capsys.readouterr().err
            else:
                with pytest.raises(cc._SessionReplaced):
                    classifier._run_direct(direct_probs, ['a', 'b'])
                assert builds == [CPU] and classifier._lead_provider == CPU
                assert 'falls through CUDAExecutionProvider -> CPUExecutionProvider' in capsys.readouterr().err
                # The worker's recovery owner paces the primary's return, so
                # no incident opens a half-hour provider circuit.
                assert circuits.snapshot_all() == {}
                assert classifier._primary_held
                assert classifier._primary_hold_until - time.monotonic() <= cc._RESTORE_CHECK_SECONDS
                assert classifier._run_direct(direct_probs, ['a', 'b'])[0] == [[0.5] * 5] * 2
                classifier._primary_hold_until = 0.
                monkeypatch.setattr(classifier, '_primary_has_room', lambda: None)
                classifier._maybe_restore_primary()
                assert builds == [CPU], 'a worker still waiting to recover keeps the serving tier unbuilt'
                now[0] += 2.
                classifier._primary_hold_until = 0.
                classifier._maybe_restore_primary()
                assert builds == [CPU, CUDA] and classifier._lead_provider == CUDA
        assert counts[0] == 2
        assert counts[1] == (1 if mode == 'rebuild_fatal' else 2)
    finally:
        native.close()
        client.shutdown()


@pytest.mark.parametrize('phase', ['build', 'run'])
def test_queue_fault_keeps_the_classifiers_provider_and_session(monkeypatch, circuits, phase):
    from daecore._exclusive_lock import ExecutionQueueLockError

    rebuilt = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilt)
    session = classifier._session
    fault = ExecutionQueueLockError('control', 13, 5)

    def fail(*_args):
        raise fault

    if phase == 'build':
        monkeypatch.setattr(classifier, '_build_session', fail)
        run = classifier._build_on_current_tier
    else:
        def run():
            return classifier._run_direct(fail, ['a'])
    with pytest.raises(ExecutionQueueLockError) as caught:
        run()
    assert caught.value is fault
    assert rebuilt == [] and classifier._tier_index == 0
    assert classifier._session is session
    assert circuits.snapshot_all() == {} and not circuits.path().exists()


@pytest.mark.parametrize('phase', ['build', 'run'])
@pytest.mark.parametrize('code', ['gpu_request_deadline', 'gpu_availability_timeout'])
def test_request_deadline_pressure_cannot_count_as_a_provider_incident(monkeypatch, circuits, phase, code):
    from daecore.inference.failures import AcceleratorError

    rebuilt = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilt)
    fault = AcceleratorError(code, provider=CUDA)
    if phase == 'build':
        build = classifier._build_session

        def deadline_at_start():
            if classifier._tier_index == 0:
                raise fault
            build()

        monkeypatch.setattr(classifier, '_build_session', deadline_at_start)
        classifier._session = None
        run = classifier._build_on_current_tier
    else:
        def run():
            return classifier._run_direct(_faulting([fault]), ['a'])
    if code == 'gpu_request_deadline':
        with pytest.raises(AcceleratorError) as caught:
            run()
        assert caught.value is fault and rebuilt == []
    elif phase == 'run':
        with pytest.raises(cc._SessionReplaced):
            run()
    else:
        run()
    if code != 'gpu_request_deadline':
        assert classifier._lead_provider == CPU and rebuilt == [CPU]
    assert circuits.snapshot_all() == {} and not circuits.path().exists()


def test_a_primary_batch_after_a_fallthrough_clears_the_visible_degradation(monkeypatch, circuits):
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds)
    with pytest.raises(cc._SessionReplaced):
        classifier._run_direct(_faulting([RuntimeError('device lost'), RuntimeError('device lost')]), ['a'])
    assert classifier._tier_index == 1
    assert circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['degradation'] is not None
    # a new instance starts on the primary (one incident: circuit closed)
    fresh = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds)
    fresh._run_direct(_faulting([]), ['a'])
    assert circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['degradation'] is None


def test_a_primary_that_cannot_be_rebuilt_on_restore_lands_back_on_the_serving_tier(monkeypatch, circuits):
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds, failing_builds={CUDA})
    classifier._tier_index = 1
    classifier._lead_provider = CPU
    classifier._maybe_restore_primary()
    assert rebuilds == [CUDA, CPU]
    assert classifier._tier_index == 1 and classifier._lead_provider == CPU
    assert classifier._session is not None
    assert circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['incidents_in_window'] == 1


def test_a_first_build_that_faults_on_the_accelerator_serves_the_floor(monkeypatch, circuits, capsys):
    """Construction is governed like execution: a lost device at first build
    falls through instead of disabling the classifier for the process."""
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds, failing_builds={CUDA})
    classifier._session = None
    classifier._build_on_current_tier()
    assert rebuilds == [CUDA, CPU]
    assert classifier._lead_provider == CPU and classifier._session is not None
    assert circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['incidents_in_window'] == 1
    assert 'falls through CUDAExecutionProvider -> CPUExecutionProvider' in capsys.readouterr().err


@pytest.mark.parametrize('phase', ['build', 'execution', 'recovery', 'campaign'])
def test_ledger_io_failure_preserves_cpu_classification_and_visible_health(monkeypatch, circuits, phase):
    rebuilds = []
    classifier = _classifier(
        monkeypatch, [CUDA, CPU], rebuilds=rebuilds,
        failing_builds={CUDA} if phase == 'build' else (),
    )
    if phase in {'recovery', 'campaign'}:
        circuits.note_incident(ROLE, CUDA, 'previous fault')
        if phase == 'campaign':
            circuits.note_incident(ROLE, CUDA, 'another fault')
            circuits.clock.now += 31 * 60
            circuits.decide(ROLE, CUDA)
    before = circuits.path().read_bytes() if circuits.path().exists() else None
    # A real filesystem obstruction to atomic publication, introduced after
    # admission so the native-fault and successful-batch bookkeeping paths run.
    def block_publication():
        if circuits.path().exists():
            circuits.path().unlink()
        circuits.path().mkdir()

    if phase == 'build':
        block_publication()
        classifier._session = None
        classifier._build_on_current_tier()
    else:
        def native(batch):
            block_publication()
            if phase == 'execution':
                raise RuntimeError('Could not find an implementation for MatMulInteger')
            return [[0.5] * 5 for _ in batch]
        with pytest.raises(cc._SessionReplaced):
            classifier._run_direct(native, ['a'])
    assert classifier._lead_provider == CPU
    assert classifier._run_direct(_faulting([]), ['a'])[0] == [[0.5] * 5]
    assert classifier._primary_hold_until > 0
    entry = circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']
    assert entry['state'] == 'unavailable'
    assert 'ledger' in entry['degradation']['reason']

    circuits.path().rmdir()
    if before is not None:
        circuits.path().write_bytes(before)
    classifier._primary_hold_until = 0
    monkeypatch.setattr(classifier, '_build_session', lambda: (
        setattr(classifier, '_lead_provider', CUDA),
        setattr(classifier, '_session', object()),
    ))
    classifier._maybe_restore_primary()
    classifier._run_direct(_faulting([]), ['a'])
    assert circuits.snapshot_all().get(f'{ROLE.value}:{CUDA}', {}).get('state') != 'unavailable'


def test_unreadable_ledger_admission_skips_acceleration_without_overwriting_evidence(monkeypatch, circuits):
    circuits.path().mkdir()
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=[])
    assert classifier._first_usable_tier() == 1
    assert circuits.path().is_dir()
    assert circuits.snapshot_all()['ledger']['state'] == 'unavailable'


def test_cold_classify_does_not_restore_the_provider_that_just_failed_construction(monkeypatch, circuits):
    rebuilds = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds, failing_builds={CUDA})
    classifier._session = None
    classifier._architecture = classifier_artifacts.ARCHITECTURE_DIRECT_MULTILABEL
    classifier._fixed_rows = 1
    classifier._version = 'test-classifier'
    classifier.tau = {facet: 0.5 for facet in classifier_artifacts.FACETS}
    classifier.tau_version = 'test-thresholds'
    monkeypatch.setattr(classifier, '_load_onnx', classifier._build_on_current_tier)
    monkeypatch.setattr(classifier, '_direct_probs_onnx', _faulting([]))
    assert len(classifier.classify_batch(['first'])) == 1
    assert rebuilds == [CUDA, CPU]
    assert circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['incidents_in_window'] == 1
    assert len(classifier.classify_batch(['next'])) == 1
    assert rebuilds == [CUDA, CPU, CUDA, CPU]
    assert circuits.decide(ROLE, CUDA).use == execution_profile.BLOCKED


def test_a_device_with_no_room_for_the_session_is_contention_not_a_fault(monkeypatch, circuits, tmp_path):
    from tests._helpers.memory_capacity import capacity

    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds, capacity_builds={CUDA})
    classifier._realizations = classifier_artifacts.CLASSIFIER_BUNDLE.realizations
    classifier.model_dir = tmp_path
    free = [100 << 20]
    # The worker that would serve the primary reports its room.
    monkeypatch.setattr(cc, 'device_capacity', lambda provider, _path: (capacity(free[0], provider=provider), 1 << 30))
    classifier._session = None
    classifier._build_on_current_tier()
    assert classifier._lead_provider == CPU
    assert circuits.snapshot_all() == {}
    assert classifier._primary_hold_until > 0
    # The hold keeps the primary off: nothing moves until it lapses.
    classifier._maybe_restore_primary()
    assert classifier._tier_index == 1
    # A lapsed hold reads free memory only: a device still short of room
    # rebuilds nothing and is checked again within seconds.
    classifier._primary_hold_until = 0.0
    classifier._maybe_restore_primary()
    assert classifier._tier_index == 1 and rebuilds == [CUDA, CPU]
    assert 0 < classifier._primary_hold_until - time.monotonic() <= cc._RESTORE_CHECK_SECONDS
    classifier._primary_hold_until = 0.0
    free[0] = 6 << 30
    monkeypatch.setattr(classifier, '_build_session', lambda: rebuilds.append('restored'))
    classifier._maybe_restore_primary()
    assert classifier._tier_index == 0 and rebuilds[-1] == 'restored'


@pytest.mark.parametrize(('answer', 'expected'), [
    ('no worker', 'restored'),
    ('busy', 'held'),
    ('no allowance', 'held'),
    ('deadline', 'held'),
])
def test_an_unanswered_room_check_rebuilds_only_when_no_worker_can_answer(
    monkeypatch, circuits, tmp_path, answer, expected,
):
    """With no worker to ask, room is unknown and the restore's own admission
    decides. A busy device, or a request with nothing left to measure with, is
    checked again shortly: the check is advisory, so even an expiry reported as
    the request's deadline never aborts the call it serves."""
    from daecore.inference.failures import AcceleratorError
    from daecore.inference.sessions.model_worker import ModelWorkerCrashed

    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds, capacity_builds={CUDA})
    classifier._realizations = classifier_artifacts.CLASSIFIER_BUNDLE.realizations
    classifier.model_dir = tmp_path
    classifier._session = None
    classifier._build_on_current_tier()
    outcomes = {
        'no worker': ModelWorkerCrashed(exit_code=None, operation='device_capacity'),
        'busy': AcceleratorError('gpu_queue_timeout'),
        'no allowance': None,
        'deadline': AcceleratorError('gpu_request_deadline'),
    }

    def device_capacity(_provider, _path):
        if isinstance(outcomes[answer], Exception):
            raise outcomes[answer]
        return outcomes[answer]

    monkeypatch.setattr(cc, 'device_capacity', device_capacity)
    monkeypatch.setattr(classifier, '_build_session', lambda: rebuilds.append('restored'))
    classifier._primary_hold_until = 0.0
    classifier._maybe_restore_primary()
    assert rebuilds == [CUDA, CPU, *(['restored'] if expected == 'restored' else [])]
    assert classifier._tier_index == (0 if expected == 'restored' else 1)
    if expected == 'held':
        assert 0 < classifier._primary_hold_until - time.monotonic() <= cc._RESTORE_CHECK_SECONDS


def test_the_floor_cannot_be_built_propagates_the_construction_error(monkeypatch, circuits):
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds, failing_builds={CUDA, CPU})
    classifier._session = None
    with pytest.raises(RuntimeError, match='CPUExecutionProvider session construction failed'):
        classifier._build_on_current_tier()
    assert rebuilds == [CUDA, CPU]


def test_a_resident_session_obeys_a_circuit_opened_by_another_process(monkeypatch, circuits):
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds)
    other = ProviderCircuits(circuits.path().parent, clock=circuits.clock)
    other.note_incident(ROLE, CUDA, 'one')
    other.note_incident(ROLE, CUDA, 'two')
    probs = _faulting([])
    with pytest.raises(cc._SessionReplaced):
        classifier._run_direct(probs, ['a'])
    assert rebuilds == [CPU] and probs.calls == []
    assert classifier._run_direct(probs, ['a'])[0] == [[0.5] * 5]


def test_a_success_cannot_clear_a_newer_incident_from_another_process(monkeypatch, circuits):
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=[])
    other = ProviderCircuits(circuits.path().parent, clock=circuits.clock)

    def direct_probs(batch):
        other.note_incident(ROLE, CUDA, 'fault while this batch was executing')
        return [[0.5] * 5 for _ in batch]

    assert classifier._run_direct(direct_probs, ['a'])[0] == [[0.5] * 5]
    assert circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['degradation'] is not None


def test_a_non_retryable_fault_falls_through_at_once(monkeypatch, circuits):
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [VULKAN, CPU], rebuilds=rebuilds)
    probs = _faulting([RuntimeError('Could not find an implementation for GatherElements')])
    with pytest.raises(cc._SessionReplaced):
        classifier._run_direct(probs, ['a'])
    assert rebuilds == [CPU]
    assert circuits.snapshot_all()[f'{ROLE.value}:{VULKAN}']['incidents_in_window'] == 1
    assert classifier._run_direct(probs, ['a'])[0]


@pytest.mark.parametrize('fault', [RuntimeError('CUDA out of memory'), ValueError('bad input')])
def test_capacity_and_input_faults_propagate_untouched(monkeypatch, circuits, fault):
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds)
    with pytest.raises(type(fault)):
        classifier._run_direct(_faulting([fault]), ['a'])
    assert rebuilds == []
    assert circuits.snapshot_all() == {}


def test_the_cpu_floor_propagates_its_own_faults(monkeypatch, circuits):
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CPU], rebuilds=rebuilds)
    with pytest.raises(RuntimeError, match='odd'):
        classifier._run_direct(_faulting([RuntimeError('something odd')]), ['a'])
    assert rebuilds == []


def test_two_incidents_open_the_circuit_and_a_campaign_later_restores_the_primary(monkeypatch, circuits):
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds)
    for _ in range(2):
        classifier._tier_index = 0
        classifier._lead_provider = CUDA
        with pytest.raises(cc._SessionReplaced):
            classifier._run_direct(_faulting([RuntimeError('device lost'), RuntimeError('device lost')]), ['a'])
    assert circuits.decide(ROLE, CUDA).use == execution_profile.BLOCKED
    classifier._maybe_restore_primary()
    assert classifier._tier_index == 1  # still blocked: nothing moves
    circuits.clock.now += 31 * 60
    classifier._maybe_restore_primary()
    assert classifier._tier_index == 0 and circuits.decide(ROLE, CUDA).use == execution_profile.USE_CAMPAIGN
    probs = _faulting([])
    for _ in range(CAMPAIGN_BATCHES - 1):
        classifier._run_direct(probs, ['a'])
        assert circuits.decide(ROLE, CUDA).use == execution_profile.USE_CAMPAIGN
    classifier._run_direct(probs, ['a'])
    assert circuits.decide(ROLE, CUDA).use == execution_profile.USE_PRIMARY


def test_a_failing_campaign_batch_reopens_the_circuit_and_falls_through(monkeypatch, circuits):
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds)
    circuits.note_incident(ROLE, CUDA, 'one')
    circuits.note_incident(ROLE, CUDA, 'two')
    circuits.clock.now += 31 * 60
    classifier._tier_index = 1
    classifier._lead_provider = CPU
    classifier._maybe_restore_primary()
    assert circuits.decide(ROLE, CUDA).use == execution_profile.USE_CAMPAIGN
    with pytest.raises(cc._SessionReplaced):
        classifier._run_direct(_faulting([RuntimeError('device lost'), RuntimeError('device lost')]), ['a'])
    assert classifier._tier_index == 1
    assert circuits.decide(ROLE, CUDA).use == execution_profile.BLOCKED
    assert circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['cooldown_seconds'] == 2 * HALF_OPEN_WAIT_SECONDS


class TestTiers:
    REALIZATIONS = (
        ClassifierRealization(CPU, 'g-cpu'),
        ClassifierRealization(CUDA, 'g-cuda'),
        ClassifierRealization(VULKAN, 'g-vulkan'),
    )

    def _instance(self, providers=None, role=ROLE) -> FacetClassifier:
        classifier = object.__new__(FacetClassifier)
        classifier._role = role
        classifier._providers = providers
        classifier._realizations = self.REALIZATIONS
        return classifier

    def _placement(self, monkeypatch, fallbacks):
        import daecore.inference.profile as profile

        monkeypatch.setattr(profile, 'placement', lambda role: RolePlacement(
            role=role, provider=CUDA, provider_chain=(CUDA, CPU), realization='g-cuda',
            model_id='daecore/classifier', detail='', fallback_realizations=fallbacks,
        ))

    def test_tiers_follow_the_placement_fallbacks_and_end_on_cpu(self, monkeypatch):
        self._placement(monkeypatch, ('g-vulkan', 'g-cpu'))
        monkeypatch.setattr('onnxruntime.get_available_providers', lambda: [CUDA, VULKAN, CPU])
        assert self._instance()._provider_tiers([CUDA, CPU]) == [CUDA, VULKAN, CPU]

    def test_an_unloadable_tier_is_dropped_with_a_note(self, monkeypatch, capsys):
        self._placement(monkeypatch, ('g-vulkan',))
        monkeypatch.setattr('onnxruntime.get_available_providers', lambda: [CUDA, CPU])
        assert self._instance()._provider_tiers([CUDA, CPU]) == [CUDA, CPU]
        assert 'fallback tier WebGpuExecutionProvider is not loadable in this runtime' in capsys.readouterr().err

    def test_the_lead_is_never_dropped_for_loadability(self, monkeypatch, capsys):
        """A lead this runtime cannot load fails at construction with the real
        error (boot reports the profile suspect); it is never quietly
        replaced by CPU under a message naming it a fallback."""
        self._placement(monkeypatch, ('g-cpu',))
        monkeypatch.setattr('onnxruntime.get_available_providers', lambda: [CPU])
        assert self._instance()._provider_tiers([VULKAN, CPU]) == [VULKAN, CPU]
        assert capsys.readouterr().err == ''

    def test_explicit_providers_never_fall_through_beyond_cpu(self):
        assert self._instance([CPU])._provider_tiers([CPU]) == [CPU]

    def test_a_blocked_primary_is_skipped_and_a_campaign_is_marked(self, monkeypatch, circuits, capsys):
        classifier = object.__new__(FacetClassifier)
        classifier._role = ROLE
        classifier._tiers = [CUDA, CPU]
        circuits.note_incident(ROLE, CUDA, 'one')
        circuits.note_incident(ROLE, CUDA, 'two')
        assert classifier._first_usable_tier() == 1
        assert 'skips CUDAExecutionProvider' in capsys.readouterr().err
        circuits.clock.now += 31 * 60
        assert classifier._first_usable_tier() == 0
        assert circuits.decide(ROLE, CUDA).use == execution_profile.USE_CAMPAIGN


def test_load_default_passes_the_role(monkeypatch, tmp_path, configuration_authority):
    from daecore.classifier.installation import publish_installation

    publish_installation(True)
    captured = {}

    class _Fake:
        def __init__(self, model_dir, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(cc, 'available', lambda: True)
    monkeypatch.setattr(classifier_artifacts, 'resolve_model_dir', lambda: tmp_path)
    monkeypatch.setattr('daecore.inference.model.cache.record_runtime_bundle', lambda bundle: None)
    monkeypatch.setattr(cc, 'FacetClassifier', _Fake)
    cc.load_default(providers=[CPU])
    assert captured['role'] is ModelRole.BULK_CLASSIFICATION
    assert captured['providers'] == [CPU]
    # The production instance serves the pinned bundle's realizations; an
    # evaluation instance over another directory passes none.
    assert captured['realizations'] is classifier_artifacts.CLASSIFIER_BUNDLE.realizations


def test_a_completed_batch_names_the_realization_its_tier_runs(monkeypatch, circuits):
    from daecore.inference.role_health import ROLE_HEALTH

    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=[])
    classifier._realizations = classifier_artifacts.CLASSIFIER_BUNDLE.realizations
    classifier._run_direct(_faulting([]), ['a'])
    success = ROLE_HEALTH.evidence(ROLE).success
    assert (success.provider, success.realization) == (
        CUDA, next(item.key for item in classifier._realizations if item.provider == CUDA))
