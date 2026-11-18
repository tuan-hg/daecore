"""Cancel one operation's effects while retaining later independent decisions."""
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.correction import first_recorded_at, revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.authorship import MemoryAuthor
from tests._helpers.memory_revisions import reviewed_revisions

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 10, 23, tzinfo=UTC)


def _replace(store, target, winner, **kwargs):
    return supersede_record(store, target.id, CorrectionRequest(
        reason='A deliberate policy change.', now=kwargs.pop('now', NOW),
        expected_revisions=reviewed_revisions(store, target.id, winner=winner), **kwargs,
    ), replacement=Replacement(store.get(winner.id)))


def _healthy(store):
    from daecore.memory.records.lifecycle import derive_lifecycle

    records = {record.id: record for record in store.list_records(include_inactive=True)}
    events = store.list_events()
    assert store.database.retirement_conflicts(records) == set()
    for record in records.values():
        lifecycle = derive_lifecycle(created_at=record.created_at,
                                     events=[event for event in events if event.record_id == record.id],
                                     undone=store.database.undone_effects_for_record(record.id), now=record.updated_at)
        assert lifecycle.dormant_at == record.dormant_at


def test_undo_recomputes_carried_dates_through_repeated_content_identities(store):
    old = store.remember('An old observation of the retry limit.', now=NOW - timedelta(days=90)).record
    original = store.remember('Use three retry attempts.', now=NOW - timedelta(days=30)).record
    mistaken = supersede_record(store, old.id, CorrectionRequest(
        reason='These observations were thought equivalent.', now=NOW,
        expected_revisions=reviewed_revisions(store, old.id, winner=original),
    ), replacement=Replacement(original))
    replacement = store.remember('Use four retry attempts.', _pending_winner_for=original.id, now=NOW).record
    supersede_record(store, original.id, CorrectionRequest(
        reason='A later policy change.', now=NOW,
        expected_revisions=reviewed_revisions(store, original.id),
    ), replacement=Replacement(replacement, created=True, activate=True))
    supersede_record(store, replacement.id, CorrectionRequest(
        reason='Return to the earlier policy.', now=NOW,
        expected_revisions=reviewed_revisions(store, replacement.id, winner=original),
    ), replacement=Replacement(store.get(original.id)))
    assert first_recorded_at(store.get(original.id)) == old.created_at

    revert_correction(store, mistaken['correction_id'], now=NOW + timedelta(minutes=1))

    assert store.get(original.id).is_current
    assert first_recorded_at(store.get(original.id)) == original.created_at
    assert first_recorded_at(store.get(replacement.id)) == original.created_at


@pytest.mark.parametrize('reverse_order', [False, True])
def test_canceled_reassertions_do_not_keep_another_corrections_citation(store, reverse_order):
    from daecore.memory.records.citations import CitationInput

    evidence = store.remember('Independent evidence for the policy.', now=NOW).record
    first = store.remember('First old policy.', now=NOW).record
    second = store.remember('Second old policy.', now=NOW).record
    winner = store.remember('The shared replacement policy.', now=NOW).record
    one = _replace(store, first, winner, citations=(CitationInput(evidence.id),))
    two = _replace(store, second, winner, citations=(CitationInput(evidence.id),))
    assert len(store.get(winner.id).citations) == 1

    earlier, later = (two, one) if reverse_order else (one, two)
    revert_correction(store, earlier['correction_id'], now=NOW)
    assert len(store.get(winner.id).citations) == 1
    revert_correction(store, later['correction_id'], now=NOW)

    assert store.get(winner.id).citations == []
    assert all(store.get(record.id).is_current for record in (first, second, winner))
    _healthy(store)


@pytest.mark.parametrize('independent', [False, True])
@pytest.mark.parametrize('reverse_order', [False, True])
def test_reused_winner_keeps_only_independent_later_origin_assertions(store, independent, reverse_order):
    winner = store.remember('The chosen policy.', author=MemoryAuthor(workspace_id='ws-first'), now=NOW).record
    target = store.remember('The former policy.', now=NOW).record
    correction = _replace(store, target, winner, author=MemoryAuthor(workspace_id='ws-second'))
    another = store.remember('Another former policy.', now=NOW).record
    later = _replace(store, another, winner, author=MemoryAuthor(workspace_id='ws-third'))
    if independent:
        store.remember(winner.content, author=MemoryAuthor(workspace_id='ws-second'), now=NOW)
    assert 'ws-second' in store.get(winner.id).metadata['corroboration_origins']

    for selected in ((later, correction) if reverse_order else (correction, later)):
        revert_correction(store, selected['correction_id'], now=NOW)

    assert ('ws-second' in store.get(winner.id).metadata.get('corroboration_origins', [])) is independent
    assert 'ws-third' not in store.get(winner.id).metadata.get('corroboration_origins', [])
    _healthy(store)


@pytest.mark.parametrize('erased', ['original', 'replacement'])
def test_reopening_inverse_survives_later_privacy_erasure_without_inventing_history(store, erased):
    original = store.remember('Use the original configuration.', now=NOW).record
    replacement = store.remember('Use the later configuration.', now=NOW).record
    _replace(store, original, replacement)
    correction = _replace(store, replacement, original)
    revert_correction(store, correction['correction_id'], now=NOW)
    _healthy(store)
    forgotten = original if erased == 'original' else replacement

    with store._locked():
        store.database.commit_erasure({forgotten.id: forgotten.incarnation_id})

    assert store.get(forgotten.id) is None
    _healthy(store)


@pytest.mark.parametrize('erased', [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)])
def test_readoption_history_survives_erasure_of_any_participant(store, erased):
    from daecore.memory.correction_state import review_retirement
    from daecore.memory.records.remember import ReadoptionIntent

    records = [store.remember(body, now=NOW).record for body in ('Earlier.', 'Middle.', 'Terminal.')]
    _replace(store, records[0], records[1])
    _replace(store, records[1], records[2])
    supersede_record(store, records[2].id, CorrectionRequest(
        reason='No current policy.', now=NOW, expected_revisions=reviewed_revisions(store, records[2].id),
    ))
    review = review_retirement(store.database, records[0].id)
    store.remember(records[0].content, readopt=ReadoptionIntent(review.token, 'The earlier policy applies again.'), now=NOW)
    _healthy(store)
    with store._locked():
        store.database.commit_erasure({records[index].id: records[index].incarnation_id for index in erased})
    assert all(store.get(records[index].id) is None for index in erased)
    _healthy(store)


def test_undo_of_reuse_preserves_later_readoption_provenance_and_citations(store):
    from daecore.memory.correction_state import review_retirement
    from daecore.memory.records.citations import CitationInput
    from daecore.memory.records.remember import ReadoptionIntent

    original = store.remember('An accidentally replaced rule.', now=NOW).record
    winner = store.remember('An independently saved policy.', now=NOW, author=MemoryAuthor(workspace_id='ws-original')).record
    source, later_source = [store.remember(body, now=NOW).record for body in ('Earlier evidence.', 'Later evidence.')]
    first = supersede_record(store, original.id, CorrectionRequest(
        reason='The accidental change.', now=NOW, author=MemoryAuthor(workspace_id='ws-accident'),
        citations=(CitationInput(source.id),),
        expected_revisions=reviewed_revisions(store, original.id, winner=winner),
    ), replacement=Replacement(winner))
    supersede_record(store, winner.id, CorrectionRequest(
        reason='Temporarily inapplicable.', now=NOW,
        expected_revisions=reviewed_revisions(store, winner.id),
    ))
    review = review_retirement(store.database, winner.id)
    store.remember(winner.content, readopt=ReadoptionIntent(review.token, 'The independent policy applies again.'),
                   author=MemoryAuthor(workspace_id='ws-readoption'), now=NOW,
                   citations=(CitationInput(source.id), CitationInput(later_source.id)))
    revert_correction(store, first['correction_id'], now=NOW)
    current = store.get(winner.id)
    assert current.is_current and store.get(original.id).is_current
    assert 'ws-readoption' in current.metadata['corroboration_origins']
    assert 'ws-accident' not in current.metadata['corroboration_origins']
    assert {citation['target_id'] for citation in current.citations} == {source.id, later_source.id}
    _healthy(store)


def test_readoption_retains_honest_partial_history_when_an_inner_successor_is_erased(store):
    from daecore.memory.correction_state import review_retirement
    from daecore.memory.records.remember import ReadoptionIntent

    a, b, c, d = [store.remember(body, now=NOW).record for body in ('Start.', 'Second.', 'Third.', 'End.')]
    for target, winner in ((a, b), (b, c), (c, d)):
        _replace(store, target, winner)
    supersede_record(store, d.id, CorrectionRequest(
        reason='No policy remains current.', now=NOW, expected_revisions=reviewed_revisions(store, d.id),
    ))
    review = review_retirement(store.database, a.id)
    store.remember(a.content, readopt=ReadoptionIntent(review.token, 'Adopt the first policy again.'), now=NOW)
    with store._locked():
        store.database.commit_erasure({c.id: c.incarnation_id})
    assert store.get(a.id).is_current and store.get(d.id).superseded_by == a.id
    _healthy(store)


def test_readopting_old_linked_wording_is_new_work_that_blocks_undo_of_its_target(store):
    from daecore.memory.correction import CorrectionDependencyError
    from daecore.memory.correction_state import review_retirement
    from daecore.memory.records.remember import ReadoptionIntent

    original = store.remember('The original endpoint.', now=NOW).record
    referring = store.remember(f'Follow [the endpoint]({original.id}).', now=NOW).record
    replacement = store.remember('A different endpoint.', now=NOW).record
    supersede_record(store, referring.id, CorrectionRequest(
        reason='The procedure stopped applying.', now=NOW,
        expected_revisions=reviewed_revisions(store, referring.id),
    ))
    _replace(store, original, replacement)
    accidental = _replace(store, replacement, original)
    review = review_retirement(store.database, referring.id)
    store.remember(referring.content, readopt=ReadoptionIntent(review.token, 'The procedure applies again.'), now=NOW)
    before = [record.to_dict() for record in store.list_records(include_inactive=True)]
    with pytest.raises(CorrectionDependencyError):
        revert_correction(store, accidental['correction_id'], now=NOW)
    assert [record.to_dict() for record in store.list_records(include_inactive=True)] == before


def test_delivery_does_not_block_reopening_undo_or_lose_earned_credit(store):
    from daecore.time_utils import format_time

    original = store.remember('An older policy that may become dormant.', now=NOW - timedelta(days=90)).record
    replacement = store.remember('A replacement policy.', now=NOW - timedelta(days=60)).record
    _replace(store, original, replacement, now=NOW - timedelta(days=30))
    correction = _replace(store, replacement, original)
    at = NOW + timedelta(days=1)
    store.record_return(
        response_id='delivered-reopened-policy',
        occurrence={'schema_version': 1, 'occurrence_id': 'delivered-reopened-policy',
                    'created_at': format_time(at)},
        links=[{'memory_id': original.id, 'revision_identity': original.correction_revision_identity,
                'incarnation_id': original.incarnation_id, 'kind': 'owned_memory', 'final_rank': 1,
                'score_kind': 'hybrid_fused', 'lifecycle_credit': True}], now=at,
    )
    delivered = store.get(original.id)
    assert delivered.dormancy_basis_event_type == 'returned'

    revert_correction(store, correction['correction_id'], now=at + timedelta(minutes=1))

    after = store.get(original.id)
    assert not after.is_current and store.get(replacement.id).is_current
    assert after.dormancy_basis_event_id == delivered.dormancy_basis_event_id
    assert after.dormant_at == delivered.dormant_at
    _healthy(store)


@pytest.mark.parametrize('independent', [False, True])
def test_undo_of_a_citation_refresh_restores_its_prior_locator_unless_reasserted(store, independent):
    from daecore.documents.identity import document_id
    from daecore.memory.records.citations import CitationInput
    from tests._helpers.document_targets import document_target

    reference = document_id('ws-docs', 'docs/notes.md')
    text = '# Policy\n\nUse three retries.\n'
    corpus = {reference: document_target(reference, text)}
    citation = CitationInput(reference, target_quote='Use three retries.')
    winner = store.remember('Retry according to the policy.', citations=(citation,),
                            corpus_resolver=corpus.get, now=NOW).record
    old_entry = winner.citations[0]
    corpus[reference] = document_target(reference, text.replace('# Policy', '# Policy\n\nNew introduction.'))
    target = store.remember('The earlier retry instruction.', now=NOW).record
    correction = _replace(store, target, winner, citations=(citation,), corpus_resolver_for=lambda _citations: corpus.get)
    updated = store.get(winner.id)
    assert updated.citations[0]['edge_id'] == old_entry['edge_id']
    assert updated.citations[0]['target_binding'] != old_entry['target_binding']
    if independent:
        store.update_citations(winner.id, add=(citation,),
                               memory_revision=store.observe(winner.id).memory_revision,
                               corpus_resolver=corpus.get, now=NOW)

    revert_correction(store, correction['correction_id'], now=NOW)

    assert store.get(winner.id).citations == (updated.citations if independent else [old_entry])
    _healthy(store)


def test_earlier_history_rejects_an_effect_id_borrowed_from_independent_work(store, monkeypatch):
    from copy import deepcopy

    from daecore.memory.records.contracts import MemoryEventType
    from tests._helpers.earlier_correction_writes import EarlierWrites
    from tests._helpers.event_correction_replay import correction_state_conflicts

    earlier = EarlierWrites()
    earlier.observe(store.database, monkeypatch)
    winner = store.remember('The valid shared policy.', now=NOW).record
    target = store.remember('A mistaken policy.', now=NOW).record
    correction = _replace(store, target, winner)
    # An independent later assertion of the same policy.
    store.remember('The valid shared policy.', now=NOW)
    events = deepcopy(earlier.timeline(store.list_events()))
    later, = (event for event in events if event.event_type is MemoryEventType.REAFFIRMED
              and 'correction_id' not in event.metadata)
    header = next(event for event in events if event.metadata.get('operation'))
    header.metadata['operation']['owned_event_ids'].append(later.event_id)

    assert correction['correction_id'] in correction_state_conflicts(
        {record.id: record for record in store.list_records(include_inactive=True)}, events,
    )


def test_a_correction_without_inverse_facts_reads_as_incomplete_with_its_unknowns_marked(store):
    from daecore.memory.records.correction_history.contracts import WinnerDisposition
    from daecore.memory.records.correction_history.operations import UNKNOWN
    from tests._helpers.event_correction_operation import CorrectionHistory
    from tests._helpers.evidence_ids import corr_ref
    from tests._helpers.records import make_superseded_event

    target = store.remember('A retained earlier policy.', now=NOW).record
    winner = store.remember('A retained current policy.', now=NOW).record
    event = make_superseded_event(target.id, winner_id=winner.id, at=NOW,
                                  correction_id=corr_ref('legacy-change'), authored=True)
    assessment = CorrectionHistory(corr_ref('legacy-change'), [event]).assessment()
    operation = assessment.operation
    # An older entry describes no whole correction: nothing proves its effects, so nothing can undo it.
    assert not assessment.complete and assessment.description is UNKNOWN and operation.ownership is None
    assert operation.winner_id == winner.id and operation.winner.preimage is None
    # Its flag says the correction created its replacement; which saved instance that was is unknown.
    assert operation.disposition is WinnerDisposition.CREATED and operation.winner.incarnation_id is UNKNOWN


def test_a_retirement_carrying_an_erased_replacement_flag_reads_as_incomplete(store):
    from daecore.memory.records.authorship import UNATTRIBUTED
    from daecore.memory.records.correction_history.contracts import WinnerDisposition
    from daecore.memory.records.correction_history.snapshots import retirement_snapshot
    from tests._helpers.earlier_correction_entries import earlier_correction as prepare_correction
    from tests._helpers.event_correction_operation import CorrectionHistory
    from tests._helpers.evidence_ids import corr_ref

    target = store.remember('A claim retired once.', now=NOW).record
    entries = prepare_correction(
        correction_id=corr_ref('retire'), mode='retire', reason='No longer true.', at=NOW,
        attribution=UNATTRIBUTED.attribution, target_ids=[target.id],
        snapshots={target.id: retirement_snapshot(target)}, winner_id=None, winner_incarnation=None,
        disposition=WinnerDisposition.NONE, winner_before=None, incoming_before=None, assertions=[],
        citation_effects=[],
    ).entries
    # No writer flags an erased replacement on a retirement, which has none. History that carries the flag anyway
    # stays incomplete, so nothing undoes it, and it never reads as a replacement that was erased.
    entries[0].metadata['winner_erased'] = 1
    assessment = CorrectionHistory(corr_ref('retire'), entries).assessment()
    assert (assessment.complete, assessment.canceled, assessment.operation.winner) == (False, False, None)


def test_a_malformed_older_replacement_reference_is_kept_as_recorded_not_read_as_absent(store):
    from tests._helpers.event_correction_operation import CorrectionHistory, transition
    from tests._helpers.evidence_ids import corr_ref
    from tests._helpers.records import make_superseded_event

    target = store.remember('A retained earlier policy.', now=NOW).record
    event = make_superseded_event(target.id, winner_id=17, at=NOW, correction_id=corr_ref('malformed'),
                                  authored=False)
    # An absent replacement would match a retired memory that names none; a malformed one never does.
    assert transition(event).named_winner == 17
    assert CorrectionHistory(corr_ref('malformed'), [event]).operation().winner_id == 17


@pytest.mark.parametrize('label', ['decided', 'other'])
def test_an_undo_entry_naming_another_correction_does_not_prove_this_decision_applied(label):
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
    from tests._helpers.event_correction_operation import CorrectionHistory
    from tests._helpers.evidence_ids import corr_ref, evt_ref, mem_ref
    from tests._helpers.historical_memory_event import HistoricalEvent as MemoryEvent

    anchor, commitment = evt_ref('anchor'), 'c' * 64
    undo = MemoryEvent(record_id=mem_ref('target'), event_type=MemoryEventType.CORRECTION_REVERTED, created_at=NOW,
                       event_id=evt_ref('undo'), metadata={'correction_id': corr_ref('other'), 'operation_head': anchor,
                                                           'cancellation_commitment': commitment})
    # The undo entry names another correction. Whichever correction labels the history read, only the decision's
    # own correction id binds its undo.
    history = CorrectionHistory(corr_ref(label), [undo])
    with pytest.raises(CorrectionHistoryError, match='bound canonical inverse'):
        history.inverse_applied({undo.event_id}, correction_id=corr_ref('decided'), anchor_event_id=anchor,
                                commitment=commitment)
    assert history.inverse_applied({evt_ref('absent')}, correction_id=corr_ref('decided'), anchor_event_id=anchor,
                                   commitment=commitment) is False


def test_assertion_origin_is_attribution_even_when_it_looks_like_an_erased_id(store):
    from daecore.memory.records.contracts import MemoryEventType

    unrelated = store.remember('An unrelated record later erased.', now=NOW).record
    target = store.remember('The old instruction.', now=NOW).record
    winner = store.remember('The retained instruction.', now=NOW).record
    correction = _replace(store, target, winner, author=MemoryAuthor(workspace_id=unrelated.id))
    store.remember(winner.content, author=MemoryAuthor(workspace_id=unrelated.id), now=NOW)

    with store._locked():
        store.database.commit_erasure({unrelated.id: unrelated.incarnation_id})

    assertions = [event for event in store.subject_events_for_record(winner.id)
                  if event.event_type is MemoryEventType.REAFFIRMED]
    assert len(assertions) == 2
    assert all(event.metadata['assertion']['workspace_id'] == unrelated.id for event in assertions)
    revert_correction(store, correction['correction_id'], now=NOW)
    assert unrelated.id in store.get(winner.id).metadata['corroboration_origins']
    _healthy(store)


def test_created_replacement_cannot_be_undone_when_alternate_wording_relies_on_it(store):
    from daecore.memory.correction import CorrectionDependencyError
    from tests._helpers.evidence_ids import shown

    target = store.remember('The previous deployment rule.', now=NOW).record
    winner = store.remember('The corrected deployment rule.', _pending_winner_for=target.id, now=NOW).record
    correction = supersede_record(store, target.id, CorrectionRequest(
        reason='Correct the deployment rule.', now=NOW,
        expected_revisions=reviewed_revisions(store, target.id),
    ), replacement=Replacement(winner, created=True, activate=True))
    holder = store.remember('A separately retained deployment instruction.', now=NOW, metadata={
        'alternate_phrasings': [f'The deployment follows {shown(winner.id)}.'],
    }).record
    before = store.list_events()

    with pytest.raises(CorrectionDependencyError, match='relies on the replacement'):
        revert_correction(store, correction['correction_id'], now=NOW)

    assert store.list_events() == before and store.get(winner.id).is_current
    assert store.get(holder.id).metadata == holder.metadata


def test_accidental_undo_has_no_authored_reason_and_rejects_one_before_writing(store):
    from daecore.memory.records.contracts import MemoryEventType

    target = store.remember('The earlier instruction.', now=NOW).record
    winner = store.remember('An independently retained instruction.', now=NOW).record
    correction = _replace(store, target, winner)

    with pytest.raises(TypeError, match='reason'):
        revert_correction(store, correction['correction_id'], reason='This input no longer exists.', now=NOW)
    assert not store.get(target.id).is_current
    revert_correction(store, correction['correction_id'], now=NOW)

    inverse = [event for event in store.list_events() if event.event_type is MemoryEventType.CORRECTION_REVERTED]
    assert {event.record_id for event in inverse} == {target.id, winner.id}
    assert all(event.reason is None for event in inverse)


def test_undo_keeps_exact_instance_checks_after_reopening_a_target(store):
    from copy import deepcopy

    from daecore.memory.canonical.correction_rows import read_history
    from daecore.memory.records.correction_history.derivation import compare, derive

    target = store.remember('A retained original claim.', now=NOW).record
    winner = store.remember('A separately retained replacement.', now=NOW).record
    correction = _replace(store, target, winner)
    revert_correction(store, correction['correction_id'], now=NOW + timedelta(seconds=1))
    records = {record.id: deepcopy(record) for record in store.list_records(include_inactive=True)}
    rebuilt = derive(read_history(store.database._connection()))
    assert compare(rebuilt, records).conflicts == set()

    # The public content id is unchanged, but this is no longer the saved
    # instance reviewed by the correction and restored by its inverse.
    records[target.id].incarnation_id = 'f' * 64
    assert records[target.id].incarnation_id != target.incarnation_id
    assert compare(rebuilt, records).conflicts == {target.id}
