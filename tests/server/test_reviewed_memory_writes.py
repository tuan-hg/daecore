"""Real tool calls consume exactly the memory states their reads presented."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from daecore.memory.records.contracts import memory_id
from tests._helpers.evidence_ids import imp_ref, mem_ref, shown
from tests._helpers.memory_revisions import ABSENT_REVISION
from tests._helpers.replies import rendered, shown_packet
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_a_changed_parent_refuses_without_authoring_a_note(served):
    tools, _base, store = served
    saved = store.remember('A reviewed policy.')
    observed = rendered(tools['inspect'](id=saved.record.id))
    assert observed['memory_revision'] == saved.memory_revision
    changed = store.remember(saved.record.content)
    before = len(store.list_events())
    reply = rendered(tools['annotate_memory'](
        id=observed['id'], memory_revision=observed['memory_revision'], content='An out-of-date edit.', model=None))
    assert reply['error']['code'] == 'memory_changed'
    assert len(store.list_events()) == before
    assert store.observe(saved.record.id).memory_revision == changed.memory_revision


# The format before the one memory_revision has now; a read never issues it again.
EARLIER_FORMAT = 'mrv1_' + '0' * 64


@pytest.mark.parametrize('call,field', [
    ('annotate_memory', 'memory_revision'),
    ('update_citations', 'memory_revision'),
    ('retire', 'targets[0].memory_revision'),
    ('reuse', 'replacement.memory_revision'),
    ('reuse_never_saved', 'replacement.memory_revision'),
])
def test_a_token_in_an_earlier_format_is_refused_by_name_before_anything_is_read(served, call, field):
    """The refusal names the argument whether the memory exists, is current or was never saved."""
    tools, _base, store = served
    kept = store.remember('A memory a correction targets.')
    existing = store.remember('A memory a replacement could reuse.')
    target = [{'id': kept.record.id, 'memory_revision': kept.memory_revision}]
    never_saved = mem_ref('never-saved')
    arguments = {
        'annotate_memory': dict(id=never_saved, content='A note.', memory_revision=EARLIER_FORMAT),
        'update_citations': dict(id=shown(never_saved), memory_revision=EARLIER_FORMAT,
                                 add=[{'target_id': kept.record.id}]),
        'retire': dict(operation='retire', correction_reason='No longer true.',
                       targets=[{'id': never_saved, 'memory_revision': EARLIER_FORMAT}]),
        'reuse': dict(operation='replace', correction_reason='Superseded.', targets=target,
                      replacement={'id': existing.record.id, 'memory_revision': EARLIER_FORMAT}),
        'reuse_never_saved': dict(operation='replace', correction_reason='Superseded.', targets=target,
                                  replacement={'id': never_saved, 'memory_revision': EARLIER_FORMAT}),
    }[call]
    tool = call if call in tools else 'correct_memory'
    before = len(store.list_events())
    reply = rendered(tools[tool](model=None, **arguments))
    assert (reply['error']['code'], reply['error']['field']) == ('invalid_request', field), reply
    assert len(store.list_events()) == before


def test_a_reused_winner_checks_the_reviewed_preimage_before_its_own_staging(served):
    tools, _base, store = served
    target = store.remember('The old policy.')
    replacement = store.remember('The new policy.')
    arguments = dict(operation='replace',
                     targets=[{'id': target.record.id, 'memory_revision': target.memory_revision}],
                     replacement={'id': replacement.record.id, 'memory_revision': replacement.memory_revision},
                     correction_reason='A genuine policy change.', model=None)
    result = rendered(tools['correct_memory'](**arguments))
    assert (result['outcome'], result['id']) == ('replaced', shown(replacement.record.id))
    assert store.get(target.record.id).superseded_by == replacement.record.id
    assert result['memory_revision'] == store.observe(replacement.record.id).memory_revision
    assert result['memory_revisions'] == {shown(target.record.id): store.observe(target.record.id).memory_revision}
    count = len(store.list_events())
    replay = rendered(tools['correct_memory'](**arguments))
    assert replay['retry']['replayed'] is True
    assert replay['memory_revision'] == result['memory_revision']
    assert len(store.list_events()) == count


def _reviewed(saved) -> dict:
    return {'id': saved.record.id, 'memory_revision': saved.memory_revision}


@pytest.mark.parametrize(('case', 'code', 'field'), [
    ('with_new_text', 'invalid_request', 'replacement'),
    ('on_a_retire', 'invalid_request', 'replacement'),
    ('the_target', 'invalid_request', 'replacement.id'),
    ('a_merge_target', 'invalid_request', 'replacement.id'),
    ('never_saved', 'not_found', 'replacement.id'),
    ('imported', 'invalid_id', 'replacement.id'),
])
def test_a_named_replacement_that_cannot_take_over_refuses_without_a_change(served, case, code, field):
    tools, _base, store = served
    target = store.remember('The examples page is dropped.')
    peer = store.remember('No examples page is planned.')
    successor = store.remember('The examples page ships as docs/examples.md.')
    one = [_reviewed(target)]
    arguments = {
        'with_new_text': dict(operation='replace', targets=one, replacement=_reviewed(successor),
                              new_content='The examples page ships.'),
        'on_a_retire': dict(operation='retire', targets=one, replacement=_reviewed(successor)),
        'the_target': dict(operation='replace', targets=one, replacement=_reviewed(target)),
        'a_merge_target': dict(operation='merge', targets=[*one, _reviewed(peer)], replacement=_reviewed(peer)),
        'never_saved': dict(operation='replace', targets=one,
                            replacement={'id': mem_ref('never-saved'), 'memory_revision': ABSENT_REVISION}),
        'imported': dict(operation='replace', targets=one,
                         replacement={'id': imp_ref('agent-note'), 'memory_revision': ABSENT_REVISION}),
    }[case]
    before = len(store.list_events())
    reply = rendered(tools['correct_memory'](correction_reason='The page was approved.', model=None, **arguments))
    assert (reply['error']['code'], reply['error']['field']) == (code, field), reply
    assert len(store.list_events()) == before
    assert all(store.get(saved.record.id).is_current for saved in (target, peer, successor))


@pytest.mark.parametrize(('names', 'hinted'), [
    ('a_current_memory', True), ('no_memory', False), ('a_retired_memory', False), ('itself', False),
])
def test_a_retirement_whose_reason_names_a_current_memory_says_how_to_link_the_two(served, names, hinted):
    """A retirement has no replacement, so a successor its reason names stays unlinked: the reply says how
    to link it, and changes nothing by itself."""
    tools, _base, store = served
    stale = store.remember('The examples page is dropped.')
    successor = store.remember('The examples page ships as docs/examples.md.')
    withdrawn = store.remember('The examples page moves to the wiki.')
    assert rendered(tools['correct_memory'](operation='retire', targets=[_reviewed(withdrawn)],
                                            correction_reason='Never decided.', model=None))['outcome'] == 'retired'
    named = {'a_current_memory': shown(successor.record.id), 'no_memory': 'the later ruling',
             'a_retired_memory': shown(withdrawn.record.id), 'itself': shown(stale.record.id)}[names]
    reply = rendered(tools['correct_memory'](operation='retire', targets=[_reviewed(stale)], model=None,
                                            correction_reason=f'Superseded. Current decision: {named}.'))
    assert reply['outcome'] == 'retired', reply
    if not hinted:
        assert 'next' not in reply
        return
    (call,) = reply['next']
    assert (call['tool'], call['arguments']) == ('revert_correction', {'correction_id': reply['correction_id']})
    assert shown(successor.record.id) in call['reason'] and '`replacement`' in call['reason']
    assert store.get(stale.record.id).superseded_by is None

    # Following it links the two: the retirement is undone, then the successor is named to take over.
    assert rendered(tools['revert_correction'](model=None, **call['arguments']))['outcome'] == 'reverted'
    linked = rendered(tools['correct_memory'](
        operation='replace', targets=[_reviewed(store.observe(stale.record.id))],
        replacement=_reviewed(store.observe(successor.record.id)), correction_reason='Superseded.', model=None))
    assert (linked['outcome'], linked['id']) == ('replaced', shown(successor.record.id)), linked
    assert store.get(stale.record.id).superseded_by == successor.record.id


def test_an_existing_unreviewed_replacement_refuses_before_reaffirming_it(served):
    tools, _base, store = served
    target = store.remember('A different old policy.')
    replacement = store.remember('An independently saved replacement.')
    count = len(store.list_events())
    result = rendered(tools['correct_memory'](
        operation='replace', targets=[{'id': target.record.id, 'memory_revision': target.memory_revision}],
        new_content=replacement.record.content, correction_reason='Replace.', model=None))
    assert result['error']['code'] == 'replacement_exists'
    assert store.get(target.record.id).is_current
    assert store.observe(replacement.record.id).memory_revision == replacement.memory_revision
    assert len(store.list_events()) == count


def test_a_changed_target_cannot_leave_a_new_replacement_behind(served):
    tools, _base, store = served
    target = store.remember('A policy before another author changes its context.')
    store.remember(target.record.content)
    body = 'The stale agent proposes this new policy.'
    result = rendered(tools['correct_memory'](
        operation='replace', targets=[{'id': target.record.id, 'memory_revision': target.memory_revision}],
        new_content=body, correction_reason='Replace.', model=None))
    assert result['error']['code'] == 'memory_changed'
    assert store.get(target.record.id).is_current
    assert store.get(memory_id(body)) is None


def test_inspect_can_pin_a_reviewed_state_and_bare_lookup_can_read_its_successor_state(served):
    tools, _base, store = served
    target = store.remember('A pinned inspection.')
    store.remember(target.record.content)
    stale = rendered(tools['inspect'](id=target.record.id, memory_revision=target.memory_revision))
    assert stale['error']['code'] == 'memory_changed'
    current = rendered(tools['inspect'](id=target.record.id))
    assert current['memory_revision'] == store.observe(target.record.id).memory_revision


@pytest.mark.parametrize('merge', [False, True])
def test_a_concurrently_created_winner_is_not_silently_reused(served, monkeypatch, merge):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    tools, _base, store = served
    first = store.remember('A first correction target.')
    second = store.remember('A second correction target.') if merge else None
    body = 'An independent author saves this exact replacement during preparation.'
    remember = store.remember
    concurrent = []

    def save_elsewhere():
        with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
            concurrent.append(remember(body))

    def after_preparation(*args, **kwargs):
        with ThreadPoolExecutor(max_workers=1) as writer:
            writer.submit(save_elsewhere).result(timeout=5)
        return remember(*args, **kwargs)

    monkeypatch.setattr(store, 'remember', after_preparation)
    targets = [{'id': saved.record.id, 'memory_revision': saved.memory_revision}
               for saved in ([first, second] if merge else [first])]
    reply = rendered(tools['correct_memory'](operation='merge' if merge else 'replace', targets=targets,
                                             new_content=body, correction_reason='Replace.', model=None))

    assert reply['error']['code'] == 'replacement_exists'
    assert store.get(first.record.id).is_current
    if second is not None:
        assert store.get(second.record.id).is_current
    assert store.observe(concurrent[0].record.id).memory_revision == concurrent[0].memory_revision
    assert len(store.subject_events_for_record(concurrent[0].record.id)) == 1


def test_replay_preserves_original_handle_and_reports_its_new_publication_state(served):
    tools, _base, store = served
    arguments = dict(content='A receipt whose record is published again.', model=None)
    original = rendered(tools['remember'](**arguments))
    identity = memory_id(arguments['content'])
    store.database.rotate_publication_epoch()
    observed = store.observe(identity)

    replay = rendered(tools['remember'](**arguments))

    assert replay['retry']['replayed'] and replay['retry']['result_availability'] == 'changed'
    assert replay['memory_revision'] == original['memory_revision']
    assert replay['retry']['current'][0]['memory_revision'] == observed.memory_revision
    assert replay['memory_revision'] != observed.memory_revision


def test_a_citation_change_needs_the_reviewed_state_and_replays_only_the_identical_call(served):

    tools, _base, store = served
    parent = store.remember('A claim with independently saved evidence.')
    evidence = store.remember('The evidence for that claim.')
    arguments = dict(id=parent.record.id, memory_revision=parent.memory_revision,
                     add=[{'target_id': evidence.record.id}], model=None)
    result = rendered(tools['update_citations'](**arguments))
    assert result['outcome'] == 'updated'
    count = len(store.list_events())

    # A distinct request is held to the reviewed state; the identical
    # committed request replays without writing again.
    wrong = rendered(tools['update_citations'](**{**arguments, 'memory_revision': ABSENT_REVISION}))
    assert wrong['error']['code'] == 'memory_changed'
    replay = rendered(tools['update_citations'](**arguments))
    assert replay['retry']['replayed'] and replay['memory_revision'] == result['memory_revision']
    assert len(store.list_events()) == count

    # On a fresh read, citing the same evidence again renews that citation as a new change.
    current = shown_packet(tools['update_citations'](**{**arguments, 'memory_revision': result['memory_revision']}))
    assert current['outcome'] == 'updated' and not current['retry']['replayed']
    assert current['added'] == [] and len(current['reasserted']) == 1
    assert current['memory_revision'] != result['memory_revision']
