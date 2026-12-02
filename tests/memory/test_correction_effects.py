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
    records = store.list_records(include_inactive=True)
    assert store.database.retirement_conflicts({record.id for record in records}) == set()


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


@pytest.mark.parametrize('check_drift', [False, True], ids=['undo', 'health'])
def test_forgetting_a_reopened_winners_old_route_keeps_its_targets_date_evidence(store, forget_executor_authority,
                                                                                 check_drift):
    from daecore.memory.canonical.correction_rows import carried_date_drift
    from daecore.memory.correction import CorrectionDependencyError
    from daecore.memory.forget import execute_due_forgets, plan_forget, schedule_forget
    from daecore.time_utils import format_time

    early, target, reopened, forgotten = [
        store.remember(text, now=NOW - timedelta(days=days)).record for text, days in (
            ('Initial wording.', 4), ('Reviewed wording.', 3), ('Reopened wording.', 2), ('Temporary wording.', 1))]
    _replace(store, reopened, forgotten)
    _replace(store, forgotten, target)
    upstream = _replace(store, early, target)['correction_id']
    last = _replace(store, target, reopened)['correction_id']
    config = store.authority_config
    request = schedule_forget(config, plan_forget(config, reference=forgotten.id), now=NOW)
    execute_due_forgets(config, now=request.execute_after, store=store)
    assert store.get(forgotten.id) is None
    assert store.get(reopened.id).correction_dates[last] == format_time(early.created_at)
    with pytest.raises(CorrectionDependencyError, match='lacks complete retained inverse evidence'):
        revert_correction(store, last, now=request.execute_after)
    conn = store.database._connection()
    if check_drift:
        with store._locked(), conn:
            conn.execute('UPDATE correction_operations SET carried_date=? WHERE public_id=?',
                         (format_time(reopened.created_at), last))
        assert carried_date_drift(conn) == {last}
    else:
        revert_correction(store, upstream, now=request.execute_after + timedelta(seconds=1))
        assert store.get(reopened.id).correction_dates[last] == format_time(target.created_at)
        assert first_recorded_at(store.get(reopened.id)) == target.created_at
        assert not carried_date_drift(conn)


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


def test_delivery_does_not_block_reopening_undo_or_lose_its_record(store):
    from daecore.time_utils import format_time

    original = store.remember('An older policy that a correction reopens.', now=NOW - timedelta(days=90)).record
    replacement = store.remember('A replacement policy.', now=NOW - timedelta(days=60)).record
    _replace(store, original, replacement, now=NOW - timedelta(days=30))
    correction = _replace(store, replacement, original)
    at = NOW + timedelta(days=1)
    delivered = store.record_return(
        response_id='delivered-reopened-policy',
        occurrence={'schema_version': 1, 'occurrence_id': 'delivered-reopened-policy',
                    'created_at': format_time(at)},
        links=[{'memory_id': original.id, 'revision_identity': original.correction_revision_identity,
                'incarnation_id': original.incarnation_id, 'kind': 'owned_memory', 'final_rank': 1,
                'score_kind': 'hybrid_fused', 'selection_confident': True}], now=at,
    )
    assert delivered['counted'] == [original.id]

    revert_correction(store, correction['correction_id'], now=at + timedelta(minutes=1))

    after = store.get(original.id)
    assert not after.is_current and store.get(replacement.id).is_current
    # The undo keeps the memory's id, so its delivery stays in its history.
    rows, cursor = store.database.delivery_page(original.id, limit=50)
    assert cursor is None
    assert [(row['final_rank'], row['counted']) for row in rows] == [
        (1, True)]
    assert store.database.recall_return_facts([original.id, replacement.id]) == {
        original.id: {'last_returned_by_recall': format_time(at), 'times_returned_by_recall': 1, 'distinct_returns': 1},
        replacement.id: {'last_returned_by_recall': None, 'times_returned_by_recall': 0, 'distinct_returns': 0},
    }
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


def _transfer_evidence(store):
    conn = store.database._connection()
    timeline = {event_id: (rowid, subject, kind, at) for event_id, rowid, subject, kind, at in conn.execute(
        'SELECT event_id,rowid,record_id,event_type,created_at FROM events')}
    records = {r.id: r for r in store.list_records(include_inactive=True)}
    return conn, timeline, records


def test_transfer_refuses_a_changed_carried_date_that_the_target_still_proves(store):
    from daecore.memory.canonical.correction_rows import carried_date_drift
    from daecore.memory.canonical.correction_transfer import verify_corrections
    from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
    from daecore.time_utils import format_time

    target = store.remember('The earlier policy.', now=NOW - timedelta(days=2)).record
    winner = store.remember('The current policy.', now=NOW).record
    correction = _replace(store, target, winner)['correction_id']
    conn, timeline, records = _transfer_evidence(store)
    assert records[winner.id].correction_dates == {correction: format_time(target.created_at)}
    verify_corrections(conn, timeline, records)
    with conn:
        conn.execute('UPDATE correction_operations SET carried_date=? WHERE public_id=?',
                     (format_time(winner.created_at), correction))
    assert carried_date_drift(conn) == {correction}
    with pytest.raises(CorrectionHistoryError, match='first-recorded date disagrees'):
        verify_corrections(conn, timeline, records)


def test_undo_keeps_exact_instance_checks_after_reopening_a_target(store):
    from daecore.memory.canonical.correction_transfer import verify_corrections
    from daecore.memory.records.correction_history.contracts import CorrectionHistoryError

    target = store.remember('A retained original claim.', now=NOW).record
    winner = store.remember('A separately retained replacement.', now=NOW).record
    correction = _replace(store, target, winner)
    revert_correction(store, correction['correction_id'], now=NOW + timedelta(seconds=1))
    conn, timeline, records = _transfer_evidence(store)
    verify_corrections(conn, timeline, records)
    # Only the received record changes. The original decision and every entry still name the reviewed instance.
    records[target.id].incarnation_id = 'f' * 64
    assert records[target.id].incarnation_id != target.incarnation_id
    with pytest.raises(CorrectionHistoryError, match='retirement state disagrees'):
        verify_corrections(conn, timeline, records)
