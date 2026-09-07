"""The classifier's provider-fault policy: one retry, then fallthrough, then recovery by campaign."""
import threading

import pytest

import daecore.inference.classifier as cc
from daecore.inference.classifier import ClassifierRealization, FacetClassifier
from daecore.inference.profile import incidents
from daecore.inference.profile.contracts import ModelRole, RolePlacement
from daecore.inference.profile.incidents import CAMPAIGN_BATCHES, ProviderCircuits

CUDA = 'CUDAExecutionProvider'
DML = 'DmlExecutionProvider'
CPU = 'CPUExecutionProvider'
ROLE = ModelRole.BULK_CLASSIFICATION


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
    monkeypatch.setattr(incidents, '_persist_suspect', lambda role, reason, home: None)
    monkeypatch.setattr(incidents, '_clear_suspect', lambda role, home: None)
    monkeypatch.setattr(incidents, 'default_circuits', lambda: circuits)
    return circuits


def _classifier(
    monkeypatch, tiers, *, rebuilds: list, failing_builds=(), capacity_builds=(),
) -> FacetClassifier:
    """An instance whose tier builder is a double: it records the tier it
    built on, faults on ``failing_builds`` like a lost device, and refuses
    ``capacity_builds`` like a device with no room for the session."""
    classifier = object.__new__(FacetClassifier)
    classifier._role = ROLE
    classifier._providers = None
    classifier._tiers = list(tiers)
    classifier._tier_index = 0
    classifier._lead_provider = tiers[0]
    classifier._campaign_provider = None
    classifier._session = object()
    classifier._geometry = None
    classifier._tier_lock = threading.RLock()
    classifier._session_generation = 1
    classifier._primary_hold_until = 0.0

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


def test_a_retryable_fault_is_retried_once_on_a_rebuilt_session_without_an_incident(monkeypatch, circuits):
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds)
    probs = _faulting([RuntimeError('CUDNN_STATUS_INTERNAL_ERROR')])
    assert classifier._run_direct(probs, ['a', 'b'])[0] == [[0.5] * 5, [0.5] * 5]
    assert rebuilds == [CUDA]
    assert len(probs.calls) == 2
    assert classifier._tier_index == 0
    assert circuits.snapshot_all() == {}


def test_a_primary_batch_after_a_fallthrough_clears_the_visible_degradation(monkeypatch, circuits):
    cleared = []
    monkeypatch.setattr(incidents, '_clear_suspect', lambda role, home: cleared.append(role))
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds)
    with pytest.raises(cc._SessionReplaced):
        classifier._run_direct(_faulting([RuntimeError('device lost'), RuntimeError('device lost')]), ['a'])
    assert classifier._tier_index == 1 and cleared == []
    # a new instance starts on the primary (one incident: circuit closed)
    fresh = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds)
    fresh._run_direct(_faulting([]), ['a'])
    assert cleared == [ROLE]


def test_a_rebuild_that_faults_counts_an_incident_and_falls_through(monkeypatch, circuits):
    """The retry's rebuild is itself governed: a tier that cannot rebuild is
    a faulting tier, not an escape route out of classify_batch."""
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds, failing_builds={CUDA})
    probs = _faulting([RuntimeError('CUDNN_STATUS_INTERNAL_ERROR')])
    with pytest.raises(cc._SessionReplaced):
        classifier._run_direct(probs, ['a'])
    assert rebuilds == [CUDA, CPU]
    assert classifier._tier_index == 1 and classifier._lead_provider == CPU
    assert classifier._session is not None
    assert circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['incidents_in_window'] == 1
    # The planner re-plans and the floor answers.
    assert classifier._run_direct(probs, ['a'])[0] == [[0.5] * 5]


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


def test_a_device_with_no_room_for_the_session_is_contention_not_a_fault(monkeypatch, circuits):
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds, capacity_builds={CUDA})
    classifier._session = None
    classifier._build_on_current_tier()
    assert classifier._lead_provider == CPU
    assert circuits.snapshot_all() == {}
    assert classifier._primary_hold_until > 0
    # The hold keeps the primary off: nothing moves until it lapses.
    classifier._maybe_restore_primary()
    assert classifier._tier_index == 1
    classifier._primary_hold_until = 0.0
    monkeypatch.setattr(classifier, '_build_session', lambda: rebuilds.append('restored'))
    classifier._maybe_restore_primary()
    assert classifier._tier_index == 0 and rebuilds[-1] == 'restored'


def test_the_floor_cannot_be_built_propagates_the_construction_error(monkeypatch, circuits):
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds, failing_builds={CUDA, CPU})
    classifier._session = None
    with pytest.raises(RuntimeError, match='CPUExecutionProvider session construction failed'):
        classifier._build_on_current_tier()
    assert rebuilds == [CUDA, CPU]


def test_a_fault_against_a_session_another_thread_already_replaced_is_replanned_without_a_second_rebuild(monkeypatch, circuits):
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds)
    calls = []

    def direct_probs(batch):
        calls.append(list(batch))
        if len(calls) == 1:
            # Another thread's transition completed while this batch ran.
            classifier._session_generation += 1
            raise RuntimeError('CUDA error: device-side assert')
        return [[0.5] * 5 for _ in batch]

    with pytest.raises(cc._SessionReplaced):
        classifier._run_direct(direct_probs, ['a'])
    assert classifier._run_direct(direct_probs, ['a'])[0] == [[0.5] * 5]
    assert rebuilds == [] and len(calls) == 2
    assert circuits.snapshot_all() == {}


def test_transitions_are_serialized_across_threads(monkeypatch, circuits):
    """Two threads whose batches fault at once produce one rebuild, not two
    sessions built on the same instance."""
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds)
    gate = threading.Barrier(2)
    faulted = {'count': 0}
    lock = threading.Lock()

    def direct_probs(batch):
        with lock:
            first = faulted['count'] == 0
            faulted['count'] += 1
        if first or faulted['count'] == 2:
            gate.wait(timeout=5)
            raise RuntimeError('CUDA error: device lost')
        return [[0.5] * 5 for _ in batch]

    results = []

    def run() -> None:
        # What the planner does: a replaced session means re-plan and run again.
        while True:
            try:
                results.append(classifier._run_direct(direct_probs, ['a'])[0])
                return
            except cc._SessionReplaced:
                continue

    workers = [threading.Thread(target=run) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=10)
    assert results == [[[0.5] * 5], [[0.5] * 5]]
    assert rebuilds == [CUDA]
    assert circuits.snapshot_all() == {}


def test_a_second_fault_counts_an_incident_and_falls_through_to_the_next_tier(monkeypatch, circuits, capsys):
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds)
    probs = _faulting([RuntimeError('CUDA error: device-side assert'), RuntimeError('CUDA error again')])
    with pytest.raises(cc._SessionReplaced):
        classifier._run_direct(probs, ['a'])
    assert rebuilds == [CUDA, CPU]
    assert classifier._tier_index == 1 and classifier._lead_provider == CPU
    assert circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['incidents_in_window'] == 1
    assert 'falls through CUDAExecutionProvider -> CPUExecutionProvider' in capsys.readouterr().err
    assert classifier._run_direct(probs, ['a'])[0] == [[0.5] * 5]


def test_a_non_retryable_fault_falls_through_at_once(monkeypatch, circuits):
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [DML, CPU], rebuilds=rebuilds)
    probs = _faulting([RuntimeError('Could not find an implementation for GatherElements')])
    with pytest.raises(cc._SessionReplaced):
        classifier._run_direct(probs, ['a'])
    assert rebuilds == [CPU]
    assert circuits.snapshot_all()[f'{ROLE.value}:{DML}']['incidents_in_window'] == 1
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
    assert circuits.decide(ROLE, CUDA).use == incidents.BLOCKED
    classifier._maybe_restore_primary()
    assert classifier._tier_index == 1  # still blocked: nothing moves
    circuits.clock.now += 31 * 60
    classifier._maybe_restore_primary()
    assert classifier._tier_index == 0 and classifier._campaign_provider == CUDA
    probs = _faulting([])
    for _ in range(CAMPAIGN_BATCHES - 1):
        classifier._run_direct(probs, ['a'])
        assert classifier._campaign_provider == CUDA
    classifier._run_direct(probs, ['a'])
    assert classifier._campaign_provider is None
    assert circuits.decide(ROLE, CUDA).use == incidents.USE_PRIMARY


def test_a_failing_campaign_batch_reopens_the_circuit_and_falls_through(monkeypatch, circuits):
    rebuilds: list = []
    classifier = _classifier(monkeypatch, [CUDA, CPU], rebuilds=rebuilds)
    circuits.note_incident(ROLE, CUDA, 'one')
    circuits.note_incident(ROLE, CUDA, 'two')
    circuits.clock.now += 31 * 60
    classifier._tier_index = 1
    classifier._lead_provider = CPU
    classifier._maybe_restore_primary()
    assert classifier._campaign_provider == CUDA
    with pytest.raises(cc._SessionReplaced):
        classifier._run_direct(_faulting([RuntimeError('device lost'), RuntimeError('device lost')]), ['a'])
    assert classifier._tier_index == 1 and classifier._campaign_provider is None
    assert circuits.decide(ROLE, CUDA).use == incidents.BLOCKED
    assert circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['cooldown_seconds'] == 2 * incidents.HALF_OPEN_WAIT_SECONDS


class TestTiers:
    REALIZATIONS = (
        ClassifierRealization(CPU, 'g-cpu'),
        ClassifierRealization(CUDA, 'g-cuda'),
        ClassifierRealization(DML, 'g-dml'),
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
        self._placement(monkeypatch, ('g-dml', 'g-cpu'))
        monkeypatch.setattr('onnxruntime.get_available_providers', lambda: [CUDA, DML, CPU])
        assert self._instance()._provider_tiers([CUDA, CPU]) == [CUDA, DML, CPU]

    def test_an_unloadable_tier_is_dropped_with_a_note(self, monkeypatch, capsys):
        self._placement(monkeypatch, ('g-dml',))
        monkeypatch.setattr('onnxruntime.get_available_providers', lambda: [CUDA, CPU])
        assert self._instance()._provider_tiers([CUDA, CPU]) == [CUDA, CPU]
        assert 'fallback tier DmlExecutionProvider is not loadable in this runtime' in capsys.readouterr().err

    def test_the_lead_is_never_dropped_for_loadability(self, monkeypatch, capsys):
        """A lead this runtime cannot load fails at construction with the real
        error (boot reports the profile suspect); it is never quietly
        replaced by CPU under a message naming it a fallback."""
        self._placement(monkeypatch, ('g-cpu',))
        monkeypatch.setattr('onnxruntime.get_available_providers', lambda: [CPU])
        assert self._instance()._provider_tiers([DML, CPU]) == [DML, CPU]
        assert capsys.readouterr().err == ''

    def test_explicit_providers_never_fall_through_beyond_cpu(self):
        assert self._instance([CPU], ModelRole.WRITE_CLASSIFICATION)._provider_tiers([CPU]) == [CPU]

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
        assert classifier._campaign_provider == CUDA


def test_load_default_passes_the_role(monkeypatch, tmp_path):
    captured = {}

    class _Fake:
        def __init__(self, model_dir, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(cc, 'available', lambda: True)
    monkeypatch.setattr(cc, '_resolve_model_dir', lambda: tmp_path)
    monkeypatch.setattr('daecore.inference.model.cache.record_runtime_bundle', lambda bundle: None)
    monkeypatch.setattr(cc, 'FacetClassifier', _Fake)
    cc.load_default(providers=[CPU], role=ModelRole.WRITE_CLASSIFICATION)
    assert captured['role'] is ModelRole.WRITE_CLASSIFICATION
    assert captured['providers'] == [CPU]
    # The production instance serves the pinned bundle's realizations; an
    # evaluation instance over another directory passes none.
    assert captured['realizations'] is cc.CLASSIFIER_BUNDLE.realizations


def test_the_classifier_resolves_its_chain_through_the_named_helper_so_a_pin_holds(monkeypatch):
    """The admission benchmark pins bulk classification to CPU by replacing
    the named helper; the classifier must resolve through that name."""
    from daecore.inference import providers

    monkeypatch.setattr(providers, 'bulk_classifier_providers', lambda: [CPU])
    monkeypatch.setattr(providers, 'write_classifier_providers', lambda: [CUDA, CPU])
    assert providers.classifier_providers(ModelRole.BULK_CLASSIFICATION) == [CPU]
    assert providers.classifier_providers(ModelRole.WRITE_CLASSIFICATION) == [CUDA, CPU]
