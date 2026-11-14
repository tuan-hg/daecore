"""Real tool calls consume exactly the memory states their reads presented."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from daecore.memory.records.contracts import memory_id
from tests._helpers.evidence_ids import mem_ref, shown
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
    ('reuse', 'replacement_revision'),
    ('replace', 'replacement_revision'),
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
        'update_citations': dict(id=shown(never_saved), memory_revision=EARLIER_FORMAT, citations_revision='0' * 32,
                                 add=[{'target_id': kept.record.id}]),
        'retire': dict(operation='retire', correction_reason='No longer true.',
                       targets=[{'id': never_saved, 'memory_revision': EARLIER_FORMAT}]),
        'reuse': dict(operation='replace', correction_reason='Superseded.', targets=target,
                      new_content=existing.record.content, replacement_revision=EARLIER_FORMAT),
        'replace': dict(operation='replace', correction_reason='Superseded.', targets=target,
                        new_content='A replacement nobody saved.', replacement_revision=EARLIER_FORMAT),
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
                     replacement_revision=replacement.memory_revision, new_content=replacement.record.content,
                     correction_reason='A genuine policy change.', model=None)
    result = rendered(tools['correct_memory'](**arguments))
    assert result['outcome'] == 'replaced'
    assert result['memory_revision'] == store.observe(replacement.record.id).memory_revision
    assert result['memory_revisions'] == {shown(target.record.id): store.observe(target.record.id).memory_revision}
    count = len(store.list_events())
    replay = rendered(tools['correct_memory'](**arguments))
    assert replay['retry']['replayed'] is True
    assert replay['memory_revision'] == result['memory_revision']
    assert len(store.list_events()) == count


def test_an_existing_unreviewed_replacement_refuses_before_reaffirming_it(served):
    tools, _base, store = served
    target = store.remember('A different old policy.')
    replacement = store.remember('An independently saved replacement.')
    count = len(store.list_events())
    result = rendered(tools['correct_memory'](
        operation='replace', targets=[{'id': target.record.id, 'memory_revision': target.memory_revision}],
        new_content=replacement.record.content, correction_reason='Replace.', model=None))
    assert result['error']['code'] == 'replacement_revision_required'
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

    assert reply['error']['code'] == 'replacement_revision_required'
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


def test_citation_recovery_honors_parent_state_even_when_the_delta_already_applied(served):
    from daecore.memory.records.citations import citations_revision_for

    tools, _base, store = served
    parent = store.remember('A claim with independently saved evidence.')
    evidence = store.remember('The evidence for that claim.')
    arguments = dict(id=parent.record.id, memory_revision=parent.memory_revision,
                     citations_revision=citations_revision_for(parent.record),
                     add=[{'target_id': evidence.record.id}], model=None)
    result = rendered(tools['update_citations'](**arguments))
    assert result['outcome'] == 'updated'
    count = len(store.list_events())

    # A distinct request cannot use the citation-specific recovery path to
    # evade a parent check. Exact committed-request replay still succeeds.
    wrong = rendered(tools['update_citations'](**{**arguments, 'memory_revision': ABSENT_REVISION}))
    assert wrong['error']['code'] == 'memory_changed'
    replay = rendered(tools['update_citations'](**arguments))
    assert replay['retry']['replayed'] and replay['memory_revision'] == result['memory_revision']

    current = shown_packet(tools['update_citations'](**{**arguments, 'memory_revision': result['memory_revision']}))
    assert current['outcome'] == 'already_applied' and not current['retry']['replayed']
    assert current['memory_revision'] == result['memory_revision']
    assert len(store.list_events()) == count
