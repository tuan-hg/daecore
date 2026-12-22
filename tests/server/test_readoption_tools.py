"""The rendered readoption workflow carries reviewed state through real tools."""
from __future__ import annotations

import pytest

from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from tests._helpers.evidence_ids import shown
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.replies import rendered
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _retire(store, target, *, winner=None):
    return supersede_record(store, target.id, CorrectionRequest(
        reason='The old policy stopped applying.',
        expected_revisions=reviewed_revisions(store, target.id, winner=winner),
    ), replacement=Replacement(winner) if winner is not None else None)


def test_refusal_and_inspection_offer_the_same_token_and_identical_retry_replays_adoption(served):
    tools, _base, store = served
    original = store.remember('Keep deployment logs for seven days.').record
    _retire(store, original)
    refusal = rendered(tools['remember'](content=original.content, model=None))
    assert refusal['error']['code'] == 'memory_retired'
    assert refusal['retirement']['reason'] == 'The old policy stopped applying.'
    token = refusal['retirement']['retirement_revision']
    inspection = rendered(tools['inspect'](id=original.id))
    assert inspection['retirement'] == refusal['retirement']
    assert token.startswith('rrv1_') and len(token) == 69
    arguments = dict(content=original.content, model=None, readopt={
        'retirement_revision': token, 'correction_reason': 'The seven-day requirement applies again.',
    })
    result = rendered(tools['remember'](**arguments))
    assert result['outcome'] == 'readopted', result
    assert result['id'] == shown(original.id)
    assert result['adoption_event_id'].startswith('evt_')
    assert result['memory_revision'] != refusal['retirement']['memory_revision']
    events = store.list_events()
    replay = rendered(tools['remember'](**arguments))
    assert replay['outcome'] == 'readopted' and replay['retry']['replayed']
    assert replay['adoption_event_id'] == result['adoption_event_id']
    assert store.list_events() == events
    adopted = rendered(tools['inspect'](id=original.id))
    assert 'retirement' not in adopted
    assert adopted['adoption']['event_id'] == result['adoption_event_id']
    assert adopted['adoption']['reason'] == arguments['readopt']['correction_reason']
    refused = rendered(tools['revert_correction'](correction_id=result['adoption_event_id'], model=None))
    assert refused['outcome'] == 'refused' and store.get(original.id).is_current


def test_a_refusal_over_a_current_replacement_says_to_correct_it_rather_than_readopt(served):
    """Readoption needs a token that a retirement with a current replacement never carries, so the refusal's
    next step must lead to that replacement instead of to a token the agent cannot have."""
    tools, _base, store = served
    old, new = [store.remember(body).record for body in ('Use port 5001.', 'Use port 5002.')]
    _retire(store, old, winner=new)
    refusal = rendered(tools['remember'](content=old.content, model=None))
    assert refusal['error']['code'] == 'memory_retired'
    assert refusal['retirement']['current_id'] == shown(new.id)
    assert 'retirement_revision' not in refusal['retirement']
    action = refusal['error']['action']
    assert 'correct_memory' in action and 'current_id' in action and 'readopt' not in action


def test_readopting_wording_that_was_replaced_since_says_to_correct_the_replacement(served):
    """A correction can take the replacement as a target; a save has no targets to add it to."""
    tools, _base, store = served
    old, new = [store.remember(body).record for body in ('Use port 6001.', 'Use port 6002.')]
    _retire(store, old, winner=new)
    refusal = rendered(tools['remember'](content=old.content, model=None, readopt={
        'retirement_revision': 'rrv1_' + '0' * 64, 'correction_reason': 'Port 6001 applies again.'}))
    assert refusal['error']['code'] == 'current_replacement_required', refusal
    assert new.id in refusal['error']['message'] or shown(new.id) in refusal['error']['message']
    assert 'correct_memory' in refusal['error']['action'] and 'target' not in refusal['error']['action']


def test_a_refusal_whose_retirement_path_cannot_be_established_says_to_inspect_it(served, monkeypatch):
    """Without a token or a current replacement, the only safe next step is reading the history first."""
    import daecore.memory.correction_state as state
    from daecore.server.refusals import next_step

    tools, _base, store = served
    first, second, third = [store.remember(body).record for body in ('First.', 'Second.', 'Third.')]
    _retire(store, first, winner=second)
    _retire(store, second, winner=third)
    _retire(store, third)
    monkeypatch.setattr(state, 'READOPTION_MAX_HOPS', 1)
    refusal = rendered(tools['remember'](content=first.content, model=None))
    assert refusal['error']['code'] == 'memory_retired'
    assert not {'retirement_revision', 'current_id'} & set(refusal['retirement'])
    assert refusal['error']['action'] == next_step('readoption_ineligible').action


def test_terminal_inspection_keeps_retirement_and_later_adoption_as_distinct_facts(served):
    tools, _base, store = served
    a, b = [store.remember(body).record for body in ('Use port 5001.', 'Use port 5002.')]
    _retire(store, a, winner=b)
    closed = _retire(store, b)
    retired_at = rendered(tools['inspect'](id=b.id))['retirement']['retired_at']
    review = rendered(tools['inspect'](id=a.id))['retirement']
    result = rendered(tools['remember'](content=a.content, model=None, readopt={
        'retirement_revision': review['retirement_revision'], 'correction_reason': 'Port 5001 applies again.',
    }))
    assert result['outcome'] == 'readopted', result
    terminal = rendered(tools['inspect'](id=b.id))['retirement']
    assert terminal['state'] == 'retired' and terminal['retired_at'] == retired_at
    assert terminal['correction_id'] == shown(closed['correction_id'])
    assert terminal['reason'] == 'The old policy stopped applying.'
    assert terminal['current_id'] == shown(a.id)
    assert 'retirement_revision' not in terminal
    assert terminal['adoption']['memory_id'] == shown(a.id)
    assert terminal['adoption']['reason'] == 'Port 5001 applies again.'
    events = store.list_events()
    refused = rendered(tools['revert_correction'](correction_id=b.id, model=None))
    assert refused['outcome'] == 'refused'
    assert shown(a.id) in refused['error']['message']
    assert not store.get(b.id).is_current and store.get(a.id).is_current
    assert store.list_events() == events


@pytest.mark.parametrize('length', [256, 257])
def test_readoption_reason_boundary_is_checked_before_the_memory_changes(served, length):
    tools, _base, store = served
    original = store.remember('The earlier operational policy.').record
    _retire(store, original)
    review = rendered(tools['inspect'](id=original.id))['retirement']
    before, events = store.get(original.id).to_dict(), store.list_events()
    reason = '🙂' * length
    result = rendered(tools['remember'](content=original.content, model=None, readopt={
        'retirement_revision': review['retirement_revision'], 'correction_reason': '\t' + reason + '\n',
    }))
    if length == 256:
        assert result['outcome'] == 'readopted', result
        # The decision states its reason once; inspection reads it from there.
        adoption = rendered(tools['inspect'](id=original.id))['adoption']
        assert adoption['event_id'] == result['adoption_event_id'] and adoption['reason'] == reason
    else:
        assert result['outcome'] == 'refused' and '256' in result['error']['message']
        assert store.get(original.id).to_dict() == before and store.list_events() == events
