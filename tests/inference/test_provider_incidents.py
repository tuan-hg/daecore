"""Provider incidents open a role's circuit on a rolling window and recover by campaign."""
import json

import pytest

from daecore.inference import profile as execution_profile
from daecore.inference.profile import (
    BLOCKED,
    CLOSED,
    HALF_OPEN,
    OPEN,
    USE_CAMPAIGN,
    USE_PRIMARY,
    ModelRole,
    ProviderCircuits,
)
from daecore.inference.sessions.provider_faults import (
    CAPACITY,
    INPUT,
    NON_RETRYABLE,
    RETRYABLE,
    classify_fault,
)

ROLE = ModelRole.BULK_CLASSIFICATION
CUDA = 'CUDAExecutionProvider'
HOUR = 3600.0
# The specified recovery: a 30-minute wait, then a half-open campaign of 25 batches.
HALF_OPEN_WAIT_SECONDS = 30 * 60.0
CAMPAIGN_BATCHES = 25


def _install_classifier(home) -> None:
    """Record the classifier as installed in ``home``; its circuits show only then."""
    from daecore.classifier_installation import INSTALLATION_SCHEMA_VERSION

    record = {'schema': INSTALLATION_SCHEMA_VERSION, 'installed': True, 'generation': 1, 'cleanup_pending': False}
    (home / 'classifier-installation.json').write_text(json.dumps(record), encoding='utf-8')


class _Clock:
    def __init__(self, start: float = 1_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def circuits(tmp_path):
    clock = _Clock()
    circuits = ProviderCircuits(tmp_path, clock=clock)
    circuits.clock = clock
    return circuits


def test_one_incident_leaves_the_provider_in_use_but_marks_the_fallthrough_visible(circuits):
    """A single fallthrough is a degradation health must show; the circuit
    threshold only decides whether the primary may be retried at once."""
    decision = circuits.note_incident(ROLE, CUDA, 'cudnn failure')
    assert (decision.use, decision.state) == (USE_PRIMARY, CLOSED)
    assert circuits.decide(ROLE, CUDA).use == USE_PRIMARY
    assert circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['degradation']['reason'] == 'CUDAExecutionProvider fell through: cudnn failure'
    circuits.note_recovery(ROLE, CUDA, admission=circuits.decide(ROLE, CUDA))
    assert circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['degradation'] is None
    assert circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['incidents_in_window'] == 1


def test_recovery_never_clears_an_open_circuit(circuits):
    circuits.note_incident(ROLE, CUDA, 'one')
    circuits.note_incident(ROLE, CUDA, 'two')
    circuits.note_recovery(ROLE, CUDA, admission=circuits.decide(ROLE, CUDA))
    assert circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['degradation'] is not None


def test_two_incidents_in_a_day_open_the_circuit_and_mark_the_role_suspect(circuits):
    circuits.note_incident(ROLE, CUDA, 'first')
    circuits.clock.advance(HOUR)
    decision = circuits.note_incident(ROLE, CUDA, 'second')
    assert (decision.use, decision.state) == (BLOCKED, OPEN)
    assert circuits.decide(ROLE, CUDA).use == BLOCKED
    assert 'circuit open' in circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['degradation']['reason']


def test_incidents_older_than_the_window_do_not_count(circuits):
    circuits.note_incident(ROLE, CUDA, 'old')
    circuits.clock.advance(25 * HOUR)
    decision = circuits.note_incident(ROLE, CUDA, 'new')
    assert decision.state == CLOSED
    assert circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['incidents_in_window'] == 1


def test_a_campaign_opens_after_the_wait_and_a_clean_one_closes_the_circuit(circuits):
    circuits.note_incident(ROLE, CUDA, 'first')
    circuits.note_incident(ROLE, CUDA, 'second')
    circuits.clock.advance(29 * 60)
    assert circuits.decide(ROLE, CUDA).use == BLOCKED
    circuits.clock.advance(2 * 60)
    decision = circuits.decide(ROLE, CUDA)
    assert (decision.use, decision.state) == (USE_CAMPAIGN, HALF_OPEN)
    for _ in range(CAMPAIGN_BATCHES - 1):
        assert circuits.note_campaign_batch(ROLE, CUDA, admission=circuits.decide(ROLE, CUDA), passed=True).use == USE_CAMPAIGN
    final = circuits.note_campaign_batch(ROLE, CUDA, admission=circuits.decide(ROLE, CUDA), passed=True)
    assert (final.use, final.state) == (USE_PRIMARY, CLOSED)
    assert circuits.decide(ROLE, CUDA).use == USE_PRIMARY
    assert circuits.snapshot_all() == {}


def test_a_failed_campaign_reopens_with_a_doubled_cooldown_and_one_campaign_per_hour(circuits):
    circuits.note_incident(ROLE, CUDA, 'first')
    circuits.note_incident(ROLE, CUDA, 'second')
    circuits.clock.advance(31 * 60)
    assert circuits.decide(ROLE, CUDA).use == USE_CAMPAIGN
    circuits.note_campaign_batch(ROLE, CUDA, admission=circuits.decide(ROLE, CUDA), passed=True)
    failed = circuits.note_campaign_batch(ROLE, CUDA, admission=circuits.decide(ROLE, CUDA), passed=False, reason='device reset')
    assert (failed.use, failed.state) == (BLOCKED, OPEN)
    snapshot = circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']
    assert snapshot['cooldown_seconds'] == 2 * HALF_OPEN_WAIT_SECONDS
    circuits.clock.advance(31 * 60)
    assert circuits.decide(ROLE, CUDA).use == BLOCKED  # doubled cooldown not yet over
    circuits.clock.advance(30 * 60)
    # cooldown over, but a campaign already ran inside this hour window? it
    # started 61 minutes ago, so a new one may begin
    assert circuits.decide(ROLE, CUDA).use == USE_CAMPAIGN
    circuits.note_campaign_batch(ROLE, CUDA, admission=circuits.decide(ROLE, CUDA), passed=False, reason='again')
    circuits.clock.advance(int(4 * HOUR))  # cooldown is now 2 h; wait it out
    assert circuits.decide(ROLE, CUDA).use == USE_CAMPAIGN
    circuits.note_campaign_batch(ROLE, CUDA, admission=circuits.decide(ROLE, CUDA), passed=False, reason='third')
    circuits.clock.advance(int(8 * HOUR) + 1)
    first = circuits.decide(ROLE, CUDA)
    assert first.use == USE_CAMPAIGN
    circuits.note_campaign_batch(ROLE, CUDA, admission=circuits.decide(ROLE, CUDA), passed=False, reason='fourth')
    circuits.clock.advance(int(16 * HOUR) + 1)
    assert circuits.decide(ROLE, CUDA).use == USE_CAMPAIGN


def test_circuits_survive_a_restart_through_the_ledger(circuits, tmp_path):
    circuits.note_incident(ROLE, CUDA, 'first')
    circuits.note_incident(ROLE, CUDA, 'second')
    ledger = json.loads(circuits.path().read_text(encoding='utf-8'))
    assert ledger['schema'] == 2
    entry = ledger['circuits'][f'{ROLE.value}:{CUDA}']
    assert len(entry['incidents']) == 2 and entry['opened_at'] is not None
    reborn = ProviderCircuits(tmp_path, clock=circuits.clock)
    assert reborn.decide(ROLE, CUDA).use == BLOCKED
    assert 'second' in reborn.snapshot_all()[f'{ROLE.value}:{CUDA}']['last_reason']


def test_a_malformed_ledger_is_ignored_not_fatal(tmp_path, capsys):
    circuits = ProviderCircuits(tmp_path, clock=_Clock())
    circuits.path().write_text('{"schema": 1, "circuits": {"x": {"incidents": "no"}}}', encoding='utf-8')
    assert circuits.decide(ROLE, CUDA).use == USE_PRIMARY
    assert 'ignored' in capsys.readouterr().err


def test_unreadable_accelerator_ledger_does_not_degrade_cpu_placement(tmp_path):
    from daecore.inference import profile

    _install_classifier(tmp_path)
    ProviderCircuits(tmp_path).path().mkdir()
    snapshot = profile.status_snapshot(tmp_path, include_live=False)
    assert snapshot['provider_circuits']['ledger']['state'] == 'unavailable'
    assert snapshot['suspect'] is None


def test_cached_absence_cannot_hide_a_later_stat_permission_error(tmp_path, monkeypatch):
    from pathlib import Path

    ledger = ProviderCircuits(tmp_path)
    assert ledger.snapshot_all() == {}
    original = Path.stat
    def fail(path, *a, **kw):
        if path == ledger.path():
            raise PermissionError('ledger cannot be inspected')
        return original(path, *a, **kw)
    monkeypatch.setattr(Path, 'stat', fail)
    assert ledger.snapshot_all()['ledger']['state'] == 'unavailable'
    with pytest.raises(PermissionError):
        ledger.decide(ROLE, CUDA)


def test_providers_and_roles_have_independent_circuits(circuits):
    circuits.note_incident(ROLE, CUDA, 'a')
    circuits.note_incident(ROLE, CUDA, 'b')
    assert circuits.decide(ROLE, 'WebGpuExecutionProvider').use == USE_PRIMARY
    assert circuits.decide(ModelRole.RERANKING, CUDA).use == USE_PRIMARY


class TestFaultClassification:
    def test_capacity_refusals_are_not_provider_faults(self):
        assert classify_fault(RuntimeError('CUDA out of memory')) == CAPACITY
        assert classify_fault(RuntimeError('Not enough memory resources are available')) == CAPACITY

    def test_input_errors_propagate_as_input(self):
        assert classify_fault(ValueError('bad request')) == INPUT
        assert classify_fault(type('InvalidArgument', (Exception,), {})('shape')) == INPUT

    def test_unsupported_graphs_are_non_retryable(self):
        assert classify_fault(RuntimeError('Could not find an implementation for MatMulInteger')) == NON_RETRYABLE
        assert classify_fault(type('NotImplemented', (Exception,), {})('op')) == NON_RETRYABLE

    def test_device_and_worker_faults_are_retryable(self):
        assert classify_fault(RuntimeError('CUDNN failure 4: CUDNN_STATUS_INTERNAL_ERROR')) == RETRYABLE
        assert classify_fault(type('AcceleratorWorkerCrashed', (RuntimeError,), {})('exited')) == RETRYABLE
        assert classify_fault(BrokenPipeError('pipe')) == RETRYABLE
        assert classify_fault(RuntimeError('DXGI_ERROR_DEVICE_REMOVED')) == RETRYABLE

    def test_an_unknown_runtime_failure_is_treated_as_retryable(self):
        assert classify_fault(RuntimeError('something odd')) == RETRYABLE


def test_the_ledger_follows_what_another_process_wrote(circuits, tmp_path):
    """The daemon's circuits and a CLI restamp's circuits share one file; a
    decision made after the other process wrote sees its incidents."""
    other = ProviderCircuits(tmp_path, clock=circuits.clock)
    assert other.decide(ROLE, CUDA).use == USE_PRIMARY  # memoised as empty
    circuits.note_incident(ROLE, CUDA, 'first')
    circuits.clock.advance(1)
    circuits.note_incident(ROLE, CUDA, 'second')
    assert other.decide(ROLE, CUDA).use == BLOCKED
    # And the other way: a write from the other side is not clobbered by a
    # stale memo on this side.
    circuits.clock.advance(31 * 60)
    assert other.decide(ROLE, CUDA).use == USE_CAMPAIGN
    assert circuits.decide(ROLE, CUDA).use == USE_CAMPAIGN


def test_recovery_clears_degradation_even_after_incident_history_ages_out(circuits):
    circuits.note_incident(ROLE, CUDA, 'overnight fault')
    circuits.clock.advance(25 * HOUR)
    assert circuits.decide(ROLE, CUDA).reason == '0 incident(s) in the window'
    assert circuits.snapshot_all()[f'{ROLE.value}:{CUDA}']['degradation'] is not None
    circuits.note_recovery(ROLE, CUDA, admission=circuits.decide(ROLE, CUDA))
    after = circuits.path().read_bytes()
    circuits.note_recovery(ROLE, CUDA, admission=circuits.decide(ROLE, CUDA))
    assert circuits.path().read_bytes() == after
    reborn = ProviderCircuits(circuits.path().parent, clock=circuits.clock)
    reborn.note_recovery(ROLE, CUDA, admission=reborn.decide(ROLE, CUDA))
    assert reborn.snapshot_all() == {}
    assert circuits.path().read_bytes() == after


def test_recovery_without_a_marker_touches_nothing(circuits):
    circuits.note_recovery(ROLE, CUDA, admission=circuits.decide(ROLE, CUDA))
    assert not circuits.path().exists()


def test_a_status_snapshot_reads_the_circuits_of_the_home_it_describes(tmp_path, monkeypatch):
    from daecore.inference import profile

    execution_profile.reset_provider_circuits_for_tests()
    home = tmp_path / 'home'
    home.mkdir()
    for installed_home in (home, tmp_path):
        _install_classifier(installed_home)
    execution_profile.circuits_for(home).note_incident(ROLE, CUDA, 'one')
    assert execution_profile.circuits_for(home) is execution_profile.circuits_for(home)
    assert execution_profile.circuits_for(home) is not execution_profile.circuits_for(tmp_path)
    snapshot = profile.status_snapshot(home, include_live=False)
    assert snapshot['provider_circuits'][f'{ROLE.value}:{CUDA}']['incidents_in_window'] == 1
    assert profile.status_snapshot(tmp_path, include_live=False)['provider_circuits'] == {}
    execution_profile.reset_provider_circuits_for_tests()
