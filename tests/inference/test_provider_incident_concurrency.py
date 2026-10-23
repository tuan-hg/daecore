"""Real ledger transactions and generation-bound recovery preserve fault truth."""
from __future__ import annotations

import multiprocessing
import time

import pytest

from daecore.inference.profile import ModelRole, incidents

CUDA = 'CUDAExecutionProvider'
ROLE = ModelRole.BULK_CLASSIFICATION
KEY = f'{ROLE.value}:{CUDA}'


def _concurrent_incident(home, role_value, ready):
    ledger = incidents.ProviderCircuits(home)
    save = ledger._save_locked

    def delayed_save():
        # Open a deterministic overlap in the old unprotected read/modify/write.
        # The real OS lock must cover the read as well as this real publication.
        time.sleep(0.1)
        save()

    ledger._save_locked = delayed_save
    ready.wait(timeout=10)
    ledger.note_incident(ModelRole(role_value), CUDA, 'concurrent failure')


# A second role is any other key in the same ledger file.
@pytest.mark.parametrize('second_role', [ROLE, ModelRole.RERANKING])
def test_simultaneous_processes_preserve_same_and_different_role_incidents(tmp_path, second_role):
    context = multiprocessing.get_context('spawn')
    ready = context.Barrier(3)
    workers = [
        context.Process(target=_concurrent_incident, args=(tmp_path, role.value, ready))
        for role in (ROLE, second_role)
    ]
    try:
        for worker in workers:
            worker.start()
        ready.wait(timeout=10)
        for worker in workers:
            worker.join(timeout=15)
        assert [worker.exitcode for worker in workers] == [0, 0]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join(timeout=5)
    snapshot = incidents.ProviderCircuits(tmp_path).snapshot_all()
    if second_role is ROLE:
        assert snapshot[KEY]['incidents_in_window'] == 2
        assert snapshot[KEY]['state'] == incidents.OPEN
    else:
        assert set(snapshot) == {KEY, f'{second_role.value}:{CUDA}'}
        assert all(value['incidents_in_window'] == 1 for value in snapshot.values())


def test_success_admitted_before_a_new_fault_cannot_clear_it(tmp_path):
    ledger = incidents.ProviderCircuits(tmp_path)
    admitted = ledger.decide(ROLE, CUDA)
    other = incidents.ProviderCircuits(tmp_path)
    other.note_incident(ROLE, CUDA, 'new fault while native batch was running')
    ledger.note_recovery(ROLE, CUDA, admission=admitted)
    assert ledger.snapshot_all()[KEY]['degradation'] is not None
    ledger.note_recovery(ROLE, CUDA, admission=ledger.decide(ROLE, CUDA))
    assert other.snapshot_all()[KEY]['degradation'] is None


def test_old_campaign_successes_cannot_credit_a_reopened_or_later_campaign(tmp_path):
    clock = [1_000_000.0]
    ledger = incidents.ProviderCircuits(tmp_path, clock=lambda: clock[0])
    ledger.note_incident(ROLE, CUDA, 'one')
    ledger.note_incident(ROLE, CUDA, 'two')
    clock[0] += 31 * 60
    old_admission = ledger.decide(ROLE, CUDA)
    assert old_admission.use == incidents.USE_CAMPAIGN
    ledger.note_incident(ROLE, CUDA, 'campaign failed')
    for _ in range(incidents.CAMPAIGN_BATCHES):
        result = ledger.note_campaign_batch(ROLE, CUDA, admission=old_admission, passed=True)
        assert result.use == incidents.BLOCKED
    clock[0] += 61 * 60
    current = ledger.decide(ROLE, CUDA)
    assert current.use == incidents.USE_CAMPAIGN
    assert current.generation != old_admission.generation
    ledger.note_campaign_batch(ROLE, CUDA, admission=old_admission, passed=True)
    assert ledger.snapshot_all()[KEY]['campaign_passed'] == 0
    ledger.note_campaign_batch(ROLE, CUDA, admission=current, passed=True)
    assert ledger.snapshot_all()[KEY]['campaign_passed'] == 1


@pytest.mark.parametrize('transition', ['incident', 'recovery', 'campaign'])
def test_failed_publication_never_commits_only_in_memory(tmp_path, monkeypatch, transition):
    clock = [1_000_000.0]
    ledger = incidents.ProviderCircuits(tmp_path, clock=lambda: clock[0])
    ledger.note_incident(ROLE, CUDA, 'first')
    if transition == 'campaign':
        ledger.note_incident(ROLE, CUDA, 'second')
        clock[0] += 31 * 60
    admission = ledger.decide(ROLE, CUDA) if transition == 'recovery' else None
    before = ledger.path().read_bytes()
    expected = ledger.snapshot_all()
    monkeypatch.setattr(incidents, 'atomic_write_bytes', lambda *_args: False)
    with pytest.raises(OSError, match='could not persist'):
        if transition == 'incident':
            ledger.note_incident(ROLE, CUDA, 'lost write')
        elif transition == 'recovery':
            ledger.note_recovery(ROLE, CUDA, admission=admission)
        else:
            ledger.decide(ROLE, CUDA)
    assert ledger.path().read_bytes() == before
    assert ledger.snapshot_all() == expected
    assert incidents.ProviderCircuits(tmp_path, clock=lambda: clock[0]).snapshot_all() == expected


def test_read_only_queries_do_not_create_a_ledger_or_home(tmp_path):
    home = tmp_path / 'absent'
    ledger = incidents.ProviderCircuits(home)
    assert ledger.snapshot_all() == {}
    assert ledger.decide(ROLE, CUDA).use == incidents.USE_PRIMARY
    assert not home.exists()


def test_success_admitted_before_a_failed_write_cannot_clear_new_unavailability(tmp_path):
    ledger = incidents.ProviderCircuits(tmp_path)
    stale = ledger.decide(ROLE, CUDA)
    ledger.note_unavailable(ROLE, CUDA, OSError('incident publication failed'))
    ledger.note_recovery(ROLE, CUDA, admission=stale)
    assert ledger.snapshot_all()[KEY]['state'] == 'unavailable'
    assert not ledger.path().exists()
    ledger.note_recovery(ROLE, CUDA, admission=ledger.decide(ROLE, CUDA))
    assert ledger.snapshot_all() == {}
    assert ledger.path().is_file()


def test_default_and_explicit_home_share_one_instance_and_follow_home_changes(tmp_path, monkeypatch):
    incidents.reset_provider_circuits_for_tests()
    try:
        first_home = tmp_path / 'one'
        monkeypatch.setenv('DAECORE_HOME', str(first_home))
        first = incidents.default_circuits()
        assert first is incidents.circuits_for(first_home)
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'two'))
        second = incidents.default_circuits()
        assert second is not first
        assert first.path().parent == first_home.resolve()
    finally:
        incidents.reset_provider_circuits_for_tests()
