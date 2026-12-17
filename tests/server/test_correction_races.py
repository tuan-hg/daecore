"""A competing correction changes the request; a persistence fault needs repair."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from daecore.memory.canonical.errors import MemoryStoreWriteError
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from tests._helpers.memory_revisions import correction_arguments, reviewed_revisions
from tests._helpers.replies import rendered
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.mark.parametrize('merge', [False, True])
def test_a_competing_retirement_is_a_request_conflict(served, monkeypatch, merge):
    tools, _base, store = served
    target = store.remember('The policy before competing corrections.').record
    other = store.remember('A second policy fragment.').record if merge else None
    remember = store.remember

    def compete():
        with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
            supersede_record(store, target.id, CorrectionRequest(
                reason='Another session retired this policy.',
                expected_revisions=reviewed_revisions(store, target.id),
            ),
            )

    def interrupted_remember(*args, **kwargs):
        with ThreadPoolExecutor(max_workers=1) as writer:
            writer.submit(compete).result(timeout=5)
        return remember(*args, **kwargs)

    monkeypatch.setattr(store, 'remember', interrupted_remember)
    arguments = correction_arguments([target.id, other.id] if merge else target.id)
    reply = rendered(tools['correct_memory'](operation='merge' if merge else 'replace', **arguments,
                                             new_content='The slower correction.',
                                             correction_reason='Update.', model=None))
    # The competing correction retired the target, and the refusal says how.
    assert (reply['outcome'], reply['error']['code'], reply['error']['action_by']) == (
        'refused', 'target_retired', 'agent')
    assert reply['error']['retryable'] is False
    assert reply['retirement']['correction_id'].startswith('corr_')
    assert not store.get(target.id).is_current
    if other is not None:
        assert store.get(other.id).is_current, 'a refused merge must not retire its other target'
    records = store.list_records(include_inactive=True)
    assert len(records) == 1 + int(merge)
    assert {record.id for record in records if record.is_current} == ({other.id} if merge else set())


def test_a_retirement_race_is_checked_again_under_the_correction_lock(served, monkeypatch):
    from daecore.memory import correction

    tools, _base, store = served
    target = store.remember('The policy before two retirements.').record

    def compete():
        with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
            return supersede_record(store, target.id, CorrectionRequest(
                reason='The first retirement.', expected_revisions=reviewed_revisions(store, target.id),
            ),
            )

    def retire_after_preflight(*args, **kwargs):
        with ThreadPoolExecutor(max_workers=1) as writer:
            first = writer.submit(compete).result(timeout=5)
        result = supersede_record(*args, **kwargs)
        pytest.fail(f'a second retirement should have refused after {first}: {result}')

    monkeypatch.setattr(correction, 'supersede_record', retire_after_preflight)
    reply = rendered(tools['correct_memory'](
        operation='retire', correction_reason='A slower retirement.', model=None,
        **correction_arguments(target.id, None),
    ))
    assert (reply['outcome'], reply['error']['code'], reply['error']['action_by']) == (
        'refused', 'target_retired', 'agent')
    assert reply['retirement']['correction_id'].startswith('corr_')
    assert not store.get(target.id).is_current


def test_a_persistence_fault_still_needs_the_operator(served, monkeypatch):
    tools, _base, store = served
    target = store.remember('A policy with no competing writer.').record

    def fail(*_args, **_kwargs):
        raise MemoryStoreWriteError('persistence could not be confirmed')

    monkeypatch.setattr(store, 'remember', fail)
    reply = rendered(tools['correct_memory'](
        operation='replace', new_content='A proposed replacement.', correction_reason='Update.', model=None,
        **correction_arguments(target.id, 'A proposed replacement.'),
    ))
    assert (reply['outcome'], reply['error']['code'], reply['error']['action_by']) == (
        'error', 'correction_failed', 'operator')
    # The operator's repair comes first, so the agent is not told to retry on its own.
    assert reply['error']['action'].startswith('The operator '), reply
    assert store.get(target.id).is_current
