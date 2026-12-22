"""Corrections cite their winners and reasons; revert undoes only what a correction alone added."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.correction import (
    CorrectionError,
    merge_records,
    revert_correction,
    supersede_record,
)
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.citation_history import CitationRevertConflict, reduce_citations
from daecore.memory.records.citations import (
    CITATIONS_PER_RECORD_MAX,
    CitationError,
    CitationInput,
    record_citations,
)
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.schema import MemoryEvent
from daecore.memory.store import MemoryStore
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.memory_store import store_config

NOW = datetime(2026, 9, 17, tzinfo=UTC)
KEY = b'C' * 32


@pytest.mark.parametrize(('text', 'quote', 'expected'), [
    ('ha ha ha', 'ha ha', 'ambiguous_quote'),
    ('aaaa', 'aaa', 'ambiguous_quote'),
    ('the pool size is ten', 'size is', [9, 16]),
])
def test_a_quote_span_counts_overlapping_occurrences(text, quote, expected) -> None:
    from daecore.memory.records.citations import quote_span

    if isinstance(expected, list):
        assert quote_span(text, quote, role='source_quote', within="the memory's body") == expected
        return
    with pytest.raises(CitationError) as refused:
        quote_span(text, quote, role='source_quote', within="the memory's body")
    assert refused.value.code == expected


def test_a_retired_revision_refuses_new_citations_instead_of_dropping_them(tmp_path) -> None:
    """The hidden-winner retry path reinforces an inactive exact match; citations there are an error."""
    store = MemoryStore(store_config(tmp_path), encryption_key=KEY)
    try:
        evidence = store.remember('measured under load', now=NOW).record
        target = store.remember('The earlier pool size.', now=NOW).record
        hidden = store.remember(
            'the pool size is ten', _pending_winner_for=target.id,
            now=NOW + timedelta(seconds=1),
        ).record
        assert not store.get(hidden.id).is_current
        with pytest.raises(CitationError) as refused:
            store.remember(
                'the pool size is ten', citations=(CitationInput(evidence.id),),
                _pending_winner_for=target.id,
                now=NOW + timedelta(seconds=2),
            )
        assert refused.value.code == 'target_retired'
        assert store.get(hidden.id).citations == []
    finally:
        store.close()

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _remember(store: MemoryStore, content: str, **kwargs):
    kwargs.setdefault('now', NOW)
    return store.remember(content, **kwargs).record


def _hidden_winner(store: MemoryStore, content: str, target_id: str):
    return _remember(store, content, _pending_winner_for=target_id)


def _citation_events(store: MemoryStore, record_id: str) -> list[MemoryEvent]:
    return [
        event for event in store.subject_events_for_record(record_id)
        if event.record_id == record_id and event.event_type is MemoryEventType.CITATIONS_CHANGED
    ]


def _superseded_events(store: MemoryStore, correction_id: str) -> list[MemoryEvent]:
    return [event for event in store.database.correction_events(correction_id)
            if event.event_type is MemoryEventType.SUPERSEDED]


def _targets(record) -> list[str]:
    return [entry['target_id'] for entry in record.citations]


def test_a_replacement_starts_with_exactly_its_supplied_citations(store) -> None:
    older = _remember(store, 'the pool was sized by guesswork')
    measured = _remember(store, 'the pool size was measured at ten under load')
    target = _remember(store, 'the pool size is eight', citations=(CitationInput(older.id),))
    winner = _hidden_winner(store, 'the pool size is ten', target.id)

    result = supersede_record(
        store, target.id, CorrectionRequest(
            reason='measured ten under load',
            author=MemoryAuthor(client='codex', model='claude-test', session='s1'),
            citations=(CitationInput(measured.id, target_quote='ten under load'),),
            now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=True),
        ), replacement=Replacement(winner, created=True, activate=True),
    )

    after = store.get(winner.id)
    assert after.is_current and _targets(after) == [measured.id], 'no inheritance from the corrected record'
    assert after.citations[0]['target_span'] == [len('the pool size was measured at '), len('the pool size was measured at ten under load')]
    events = _citation_events(store, winner.id)
    assert [e.metadata['operation'] for e in events] == ['correction']
    assert events[0].metadata['correction_id'] == result['correction_id']
    assert (events[0].metadata['client'], events[0].metadata['model'], events[0].metadata['session']) == ('codex', 'claude-test', 's1')
    replayed, revision, consistent = reduce_citations(events, incarnation_id=after.incarnation_id)
    assert consistent and revision == after.citations_revision and len(replayed) == 1

    (superseded,) = _superseded_events(store, result['correction_id'])
    # The reason is prose: the correction's event carries no citations of its own.
    assert not {'evidence_refs', 'reason_citations'} & superseded.metadata.keys()
    assert _targets(store.get(target.id)) == [older.id], 'the corrected record keeps its own citations'


def _judging(status: str, judged: list[str]):
    """A judge that finds every document citation ``status``, noting each edge it was asked about."""
    def judge_documents(entries):
        judged.extend(entry['edge_id'] for entry in entries)
        return [status for _ in entries]
    return judge_documents


def _cited_document(store: MemoryStore, content: str, **kwargs):
    from tests._helpers.document_targets import document_target
    from tests._helpers.evidence_ids import corp_ref

    sized = corp_ref('sized')
    corpus = {sized: document_target(sized, '# Pools\n\nThe pool size was measured at ten.\n',
                                     words='The pool size was measured at ten.')}
    return sized, _remember(store, content, citations=(CitationInput(sized, target_quote='measured at ten', **kwargs),), corpus_resolver=corpus.get)


@pytest.mark.parametrize('status', ['current', 'modified'])
def test_a_carried_citation_keeps_the_binding_it_was_made_with(store, status) -> None:
    """Carry-over judges a target's citation without resolving it again, so a
    source that has changed since still reads modified on the replacement."""
    sized, target = _cited_document(store, 'the pool size is ten', source_quote='ten')
    winner = _hidden_winner(store, 'the pool size is ten under load', target.id)
    judged: list[str] = []

    result = supersede_record(
        store, target.id, CorrectionRequest(
            reason='load matters', carry_citations=True, judge_documents=_judging(status, judged),
            now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=True),
        ), replacement=Replacement(winner, created=True, activate=True),
    )

    (made,), (carried,) = target.citations, store.get(winner.id).citations
    assert (result['citations_carried'], result['citations_dropped']) == ([sized], [])
    assert judged == [made['edge_id']]
    unchanged = ('target_id', 'target_binding', 'target_quote', 'target_span', 'at')
    assert {key: carried[key] for key in unchanged} == {key: made[key] for key in unchanged}
    assert carried['source_span'] == [len('the pool size is '), len('the pool size is ten')]
    assert carried['edge_id'] != made['edge_id']


def test_a_citation_saved_without_a_quote_is_carried_and_restored_as_it_was(store) -> None:
    """Carry-over never asks a citation it moves for a quote, and undoing the correction gives the old memory back
    the citation it made."""
    from daecore.memory.citation_resolution import resolve_citation_target
    from tests._helpers.document_targets import document_target
    from tests._helpers.evidence_ids import corp_ref
    from tests._helpers.unquoted_citations import store_unquoted_citations

    sized = corp_ref('sized')
    corpus = {sized: document_target(sized, '# Pools\n\nThe pool size was measured at ten.\n',
                                     words='The pool size was measured at ten.')}
    target = _remember(store, 'the pool size is ten')
    target = store_unquoted_citations(
        store, target.id, [resolve_citation_target(sized, store=store, corpus_resolver=corpus.get)], now=NOW)
    winner = _hidden_winner(store, 'the pool size is ten under load', target.id)

    result = supersede_record(
        store, target.id, CorrectionRequest(
            reason='load matters', carry_citations=True, judge_documents=_judging('current', []),
            now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=True),
        ), replacement=Replacement(winner, created=True, activate=True),
    )

    (made,), (carried,) = target.citations, store.get(winner.id).citations
    assert result['citations_carried'] == [sized] and made['target_quote'] is None
    unchanged = ('target_id', 'target_binding', 'target_quote', 'target_span')
    assert {key: carried[key] for key in unchanged} == {key: made[key] for key in unchanged}
    revert_correction(store, result['correction_id'], now=NOW + timedelta(seconds=2))
    assert store.get(target.id).citations == [made]


def test_a_reused_winner_keeps_its_citations_and_takes_only_what_fits(store) -> None:
    limit = CITATIONS_PER_RECORD_MAX
    sources = [_remember(store, f'the pool was measured at {n} connections') for n in range(limit + 2)]
    winner = _remember(store, 'the pool size is ten', citations=tuple(CitationInput(s.id) for s in sources[limit:]))
    target = _remember(store, 'the pool size is eight', citations=tuple(CitationInput(s.id) for s in sources[:limit]))

    result = supersede_record(
        store, target.id, CorrectionRequest(
            reason='ten was measured', carry_citations=True, judge_documents=_judging('current', []),
            now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=False),
        ), replacement=Replacement(winner),
    )

    after = store.get(winner.id)
    assert len(after.citations) == limit and {s.id for s in sources[limit:]} <= set(_targets(after))
    assert result['citations_carried'] == [s.id for s in sources[:limit - 2]]
    assert result['citations_dropped'] == [{'target_id': s.id, 'reason': 'over_limit'}
                                           for s in sources[limit - 2:limit]]


def test_another_occurrence_of_a_cited_section_leaves_the_winners_citation_as_made(store) -> None:
    """Two occurrences of one document section are one edge on the winner, so carry-over adds
    nothing and the winner keeps its own binding instead of taking the target's older one."""
    from tests._helpers.document_targets import document_target
    from tests._helpers.evidence_ids import corp_ref

    old, current = corp_ref('old occurrence'), corp_ref('current occurrence')
    text = '# Guide\n\nRun the command twice.\n'
    corpus = {old: document_target(old, text, words='Run the command twice.'),
              current: document_target(current, text + '\n# Appendix\nUnrelated later words.\n',
                                       words='Run the command twice.')}
    target = _remember(store, 'The old instruction.', citations=(CitationInput(old, target_quote='Run the command twice.'),), corpus_resolver=corpus.get)
    winner = _remember(store, 'The current instruction.', citations=(CitationInput(current, target_quote='Run the command twice.'),),
                       corpus_resolver=corpus.get)

    result = supersede_record(
        store, target.id, CorrectionRequest(
            reason='one instruction', carry_citations=True, judge_documents=_judging('current', []),
            now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=False),
        ), replacement=Replacement(winner),
    )

    assert store.get(winner.id).citations == winner.citations
    assert (result['citations_carried'], result['citations_dropped']) == ([], [])


@pytest.mark.parametrize('stale_content', ['The old instruction.', 'The newer instruction.'])
def test_a_stale_citation_of_the_same_words_never_shuts_out_a_current_one(store, stale_content) -> None:
    """Two targets citing one section share one edge on the winner. Whichever target
    the merge reads first, the still-current citation is the one carried."""
    from daecore.memory.correction import merge_records
    from tests._helpers.document_targets import document_target
    from tests._helpers.evidence_ids import corp_ref

    old, current = corp_ref('old occurrence'), corp_ref('current occurrence')
    text = '# Guide\n\nRun the command twice.\n'
    corpus = {old: document_target(old, text, words='Run the command twice.'),
              current: document_target(current, text + '\n# Appendix\nUnrelated later words.\n',
                                       words='Run the command twice.')}
    other_content = ({'The old instruction.', 'The newer instruction.'} - {stale_content}).pop()
    stale = _remember(store, stale_content, citations=(CitationInput(old, target_quote='Run the command twice.'),), corpus_resolver=corpus.get)
    valid = _remember(store, other_content, citations=(CitationInput(current, target_quote='Run the command twice.'),), corpus_resolver=corpus.get)
    winner = _remember(store, 'The consolidated instruction.')

    def judge_documents(entries):
        return ['stale' if entry['target_id'] == old else 'current' for entry in entries]

    result = merge_records(
        store, [stale.id, valid.id], CorrectionRequest(
            reason='one instruction', carry_citations=True, judge_documents=judge_documents,
            now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, [stale.id, valid.id], winner=winner, winner_created=False),
        ), replacement=Replacement(winner),
    )

    assert _targets(store.get(winner.id)) == [current]
    assert (result['citations_carried'], result['citations_dropped']) == ([current], [])


@pytest.mark.parametrize('longer', ['One instruction.', 'Another instruction.'])
def test_a_batch_judges_one_citation_per_edge_so_judging_stays_within_the_room(store, longer) -> None:
    """Two targets citing the same words spend one judgement on them; the second is judged
    only if the first proves stale, so current citations never cost more than the room."""
    from daecore.memory.correction import merge_records
    from tests._helpers.document_targets import document_target
    from tests._helpers.evidence_ids import corp_ref

    reference = corp_ref('one source')
    body = 'First support. Second support.'
    corpus = {reference: document_target(reference, f'# Guide\n\n{body}\n', words=body)}
    targets = [
        _remember(store, text, corpus_resolver=corpus.get, citations=tuple(
            CitationInput(reference, target_quote=quote)
            for quote in (('First support.', 'Second support.') if text == longer else ('First support.',))))
        for text in ('One instruction.', 'Another instruction.')]
    originals = [_remember(store, f'Existing support {index}.') for index in range(CITATIONS_PER_RECORD_MAX - 2)]
    winner = _remember(store, 'A consolidated instruction.', citations=tuple(CitationInput(r.id) for r in originals))
    judged: list[str] = []

    def judge_documents(entries):
        judged.extend(entry['target_quote'] for entry in entries)
        return ['current'] * len(entries)

    result = merge_records(store, [target.id for target in targets], CorrectionRequest(
        reason='Consolidate.', carry_citations=True, judge_documents=judge_documents,
        now=NOW + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, [target.id for target in targets], winner=winner),
    ), replacement=Replacement(winner),
    )

    assert len(store.get(winner.id).citations) == CITATIONS_PER_RECORD_MAX
    assert (result['citations_carried'], result['citations_dropped']) == ([reference], [])
    assert sorted(judged) == ['First support.', 'Second support.']


def test_a_citation_judged_in_a_later_batch_still_lands_in_target_order(store) -> None:
    """A current citation that waits behind a stale one of the same words is judged in a later
    batch than the next target's citation, yet both are kept, and named, in target order."""
    from daecore.memory.correction import merge_records
    from daecore.memory.records.contracts import memory_id
    from tests._helpers.document_targets import document_target
    from tests._helpers.evidence_ids import corp_ref

    old, current, other = corp_ref('old occurrence'), corp_ref('current occurrence'), corp_ref('other section')
    text = '# Guide\n\nRun the command twice.\n'
    corpus = {old: document_target(old, text, words='Run the command twice.'),
              current: document_target(current, text + '\n# Appendix\nUnrelated later words.\n',
                                       words='Run the command twice.'),
              other: document_target(other, '# Logs\n\nLogs stay for a week.\n', words='Logs stay for a week.')}
    cited = {'The old instruction.': old, 'The newer instruction.': current, 'Logs stay for a week.': other}
    # A merge reads its targets in id order; these ids put the stale citation first and the
    # independent one last, so the current citation of the stale words waits for a later batch.
    assert sorted(cited, key=memory_id) == list(cited)
    targets = [_remember(store, content, citations=(CitationInput(ref, target_quote=corpus[ref]['content']),), corpus_resolver=corpus.get)
               for content, ref in cited.items()]
    sources = [_remember(store, f'Existing support {index}.') for index in range(CITATIONS_PER_RECORD_MAX - 2)]
    winner = _remember(store, 'Run the command twice; logs stay for a week.',
                       citations=tuple(CitationInput(source.id) for source in sources))

    def judge_documents(entries):
        return ['stale' if entry['target_id'] == old else 'current' for entry in entries]

    result = merge_records(store, [target.id for target in targets], CorrectionRequest(
        reason='One instruction.', carry_citations=True, judge_documents=judge_documents,
        now=NOW + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, [target.id for target in targets], winner=winner),
    ), replacement=Replacement(winner),
    )

    assert _targets(store.get(winner.id))[-2:] == [current, other]
    assert (result['citations_carried'], result['citations_dropped']) == ([current, other], [])


def test_carry_judges_no_more_documents_than_the_replacement_can_keep(store) -> None:
    """Judging runs under the commit lock, so it stops once the room is filled: a stale
    citation frees one slot, and what lies past the room is dropped without a read."""
    from tests._helpers.document_targets import document_target
    from tests._helpers.evidence_ids import corp_ref

    pools = corp_ref('pools')
    passage = 'The pool was measured at ten. Load raised it to twelve. Idle dropped it to eight. It settled at ten.'
    quotes = ('measured at ten', 'raised it to twelve', 'dropped it to eight', 'It settled at ten')
    corpus = {pools: document_target(pools, f'# Pools\n\n{passage}\n', words=passage)}
    target = _remember(store, 'the pool size is eight', corpus_resolver=corpus.get,
                       citations=tuple(CitationInput(pools, target_quote=quote) for quote in quotes))
    sources = [_remember(store, f'the pool was measured at {n} connections') for n in range(CITATIONS_PER_RECORD_MAX - 2)]
    winner = _remember(store, 'the pool size is ten', citations=tuple(CitationInput(source.id) for source in sources))
    judged: list[str] = []

    def judge_documents(entries):
        judged.extend(entry['target_quote'] for entry in entries)
        return ['stale' if entry['target_quote'] == quotes[0] else 'current' for entry in entries]

    result = supersede_record(
        store, target.id, CorrectionRequest(
            reason='ten was measured', carry_citations=True, judge_documents=judge_documents,
            now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=False),
        ), replacement=Replacement(winner),
    )

    assert judged == list(quotes[:3])
    carried = [entry['target_quote'] for entry in store.get(winner.id).citations if entry['target_id'] == pools]
    assert carried == list(quotes[1:3])
    # A cited target is named once as carried and once per reason it was dropped: one judged stale, and one
    # past the room, never judged.
    assert (result['citations_carried'], result['citations_dropped']) == (
        [pools], [{'target_id': pools, 'reason': 'stale'}, {'target_id': pools, 'reason': 'over_limit'}])


def test_a_failed_document_lookup_refuses_the_correction_instead_of_dropping_evidence(store) -> None:
    _sized, target = _cited_document(store, 'the pool size is ten')
    winner = _hidden_winner(store, 'the pool size is ten under load', target.id)

    def unavailable(_entries):
        raise CitationError('citation_lookup_failed', 'no serving source index is available', retryable=True)

    with pytest.raises(CitationError) as refused:
        supersede_record(
            store, target.id, CorrectionRequest(
                reason='load matters', carry_citations=True, judge_documents=unavailable,
                now=NOW + timedelta(seconds=1),
                expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=True),
            ), replacement=Replacement(winner, created=True, activate=True),
        )
    assert refused.value.retryable
    assert store.get(target.id).is_current and not store.get(winner.id).is_current


def test_an_unusable_citation_refuses_the_whole_correction_before_any_effect(store) -> None:
    target = _remember(store, 'the pool size is eight')
    winner = _hidden_winner(store, 'the pool size is ten', target.id)
    events_before = len(store.list_events())

    with pytest.raises(CorrectionError, match='no replacement body'):
        supersede_record(store, target.id, CorrectionRequest(
            reason='wrong', citations=(CitationInput(winner.id),), now=NOW,
            expected_revisions=reviewed_revisions(store, target.id),
        ),
        )
    for kwargs in (
        {'citations': (CitationInput(mem_ref('missing')),)},
        {'citations': (CitationInput(winner.id),)},
    ):
        with pytest.raises(CitationError):
            supersede_record(
                store, target.id, CorrectionRequest(
                    reason='the measured value differs', now=NOW + timedelta(seconds=1), **kwargs,
                    expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=True),
                ), replacement=Replacement(winner, created=True, activate=True),
            )
    assert store.get(target.id).is_current and not store.get(winner.id).is_current
    assert len(store.list_events()) == events_before and store.get(winner.id).citations == []


def test_a_reused_winner_is_cited_only_inside_the_correction_and_revert_removes_only_its_additions(store) -> None:
    a = _remember(store, 'evidence a')
    b = _remember(store, 'evidence b')
    c = _remember(store, 'evidence c')
    existing = _remember(store, 'the pool size is ten', citations=(CitationInput(a.id),))
    target = _remember(store, 'the pool size is eight')

    correction = supersede_record(
        store, target.id, CorrectionRequest(
            reason='ten was measured', citations=(CitationInput(a.id), CitationInput(b.id)),
            now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, target.id, winner=existing, winner_created=False),
        ), replacement=Replacement(existing),
    )
    reused = store.get(existing.id)
    assert reused.is_current and _targets(reused) == [a.id, b.id]
    event = _citation_events(store, existing.id)[-1]
    assert [e['target_id'] for e in event.metadata['added']] == [b.id]
    assert event.metadata['reasserted'] == [existing.citations[0]['edge_id']]

    # An independent later edit is not the correction's work.
    store.update_citations(
        existing.id, add=(CitationInput(c.id),),
        now=NOW + timedelta(seconds=2),
        memory_revision=store.observe(existing.id).memory_revision,
    )
    b_edge = next(e['edge_id'] for e in reused.citations if e['target_id'] == b.id)

    reverted = revert_correction(store, correction['correction_id'], author=MemoryAuthor(client='codex', model='claude-test'), now=NOW + timedelta(seconds=3))

    assert reverted['citations_removed'] == [b_edge] and reverted['replacement_retired'] is False
    survivor = store.get(existing.id)
    assert survivor.is_current and _targets(survivor) == [a.id, c.id]
    assert store.get(target.id).is_current
    undo = _citation_events(store, existing.id)[-1]
    assert undo.metadata['operation'] == 'revert' and undo.metadata['removed'] == [b_edge]
    assert undo.metadata['correction_id'] == correction['correction_id'] and undo.metadata['model'] == 'claude-test'
    replayed, revision, consistent = reduce_citations(_citation_events(store, existing.id), incarnation_id=survivor.incarnation_id)
    assert consistent and revision == survivor.citations_revision and sorted(e['target_id'] for e in replayed) == sorted([a.id, c.id])


def test_a_later_independent_reassertion_keeps_the_edge_through_revert(store) -> None:
    b = _remember(store, 'evidence b')
    existing = _remember(store, 'the pool size is ten')
    target = _remember(store, 'the pool size is eight')
    correction = supersede_record(
        store, target.id, CorrectionRequest(
            reason='ten was measured', citations=(CitationInput(b.id),), now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, target.id, winner=existing, winner_created=False),
        ), replacement=Replacement(existing),
    )
    reasserted = store.update_citations(
        existing.id, add=(CitationInput(b.id),), now=NOW + timedelta(seconds=2),
        memory_revision=store.observe(existing.id).memory_revision,
    )
    assert reasserted['outcome'] == 'updated' and reasserted['added'] == [] and len(reasserted['reasserted']) == 1
    chain = store.get(existing.id).citations_revision

    reverted = revert_correction(store, correction['correction_id'], now=NOW + timedelta(seconds=3))

    assert reverted['citations_removed'] == [] and _targets(store.get(existing.id)) == [b.id]
    assert store.get(existing.id).citations_revision == chain, 'nothing was written to the winner'


def test_revert_removes_only_the_document_citations_its_correction_added(store) -> None:
    """A document citation is named by its file and cited words, so the same
    section cited again is the winner's own edge and survives the revert."""
    from tests._helpers.document_targets import document_target
    from tests._helpers.evidence_ids import corp_ref

    guide = '# Pools\n\nThe pool size was measured at ten.\n\n# Load\n\nLoad peaks at noon.\n'
    sized, loaded = corp_ref('sized'), corp_ref('loaded')
    corpus = {
        sized: document_target(sized, guide, words='The pool size was measured at ten.'),
        loaded: document_target(loaded, guide, words='Load peaks at noon.'),
    }
    existing = _remember(store, 'the pool size is ten', corpus_resolver=corpus.get,
                         citations=(CitationInput(sized, target_quote='measured at ten'),))
    target = _remember(store, 'the pool size is eight')
    correction = supersede_record(
        store, target.id, CorrectionRequest(
            reason='ten was measured', citations=(CitationInput(sized, target_quote='measured at ten'),
                                                  CitationInput(loaded, target_quote='Load peaks at noon.')),
            corpus_resolver_for=lambda _citations: corpus.get, now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, target.id, winner=existing, winner_created=False),
        ), replacement=Replacement(existing),
    )
    added = next(entry['edge_id'] for entry in store.get(existing.id).citations if entry['target_id'] == loaded)

    reverted = revert_correction(store, correction['correction_id'], now=NOW + timedelta(seconds=2))

    assert reverted['citations_removed'] == [added]
    assert _targets(store.get(existing.id)) == [sized]


def test_revert_refuses_atomically_when_the_citation_history_does_not_replay(store) -> None:
    b = _remember(store, 'evidence b')
    existing = _remember(store, 'the pool size is ten')
    target = _remember(store, 'the pool size is eight')
    correction = supersede_record(
        store, target.id, CorrectionRequest(
            reason='ten was measured', citations=(CitationInput(b.id),), now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, target.id, winner=existing, winner_created=False),
        ), replacement=Replacement(existing),
    )
    tampered = store.get(existing.id)
    tampered.citations_revision = 'f' * 32
    set_exact_record_state(store, [tampered])

    with pytest.raises(CitationRevertConflict):
        revert_correction(store, correction['correction_id'], now=NOW + timedelta(seconds=2))

    assert not store.get(target.id).is_current, 'the refusal wrote nothing'
    assert not any(e.event_type is MemoryEventType.CORRECTION_REVERTED for e in store.list_events())


@pytest.mark.parametrize('reassert_existing', [False, True])
def test_revert_without_introduced_citations_ignores_unrelated_citation_divergence(store, reassert_existing):
    evidence = _remember(store, 'independent evidence')
    existing = _remember(store, 'the pool size is ten', citations=(CitationInput(evidence.id),))
    target = _remember(store, 'the pool size is eight')
    correction = supersede_record(
        store, target.id, CorrectionRequest(
            reason='ten was measured',
            citations=(CitationInput(evidence.id),) if reassert_existing else (),
            now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, target.id, winner=existing, winner_created=False),
        ), replacement=Replacement(existing),
    )
    unrelated = store.get(existing.id)
    unrelated.citations_revision = 'f' * 32
    set_exact_record_state(store, [unrelated])

    result = revert_correction(store, correction['correction_id'], now=NOW + timedelta(seconds=2))
    assert result['citations_removed'] == []
    assert store.get(target.id).is_current
    winner = store.get(existing.id)
    assert winner.is_current and winner.citations == unrelated.citations
    assert winner.citations_revision == unrelated.citations_revision


def test_canceling_a_created_replacement_removes_its_owned_citation_effects(store) -> None:
    b = _remember(store, 'evidence b')
    target = _remember(store, 'the pool size is eight')
    winner = _hidden_winner(store, 'the pool size is ten', target.id)
    correction = supersede_record(
        store, target.id, CorrectionRequest(
            reason='ten was measured', citations=(CitationInput(b.id),), now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=True),
        ), replacement=Replacement(winner, created=True, activate=True),
    )

    assert store.get(winner.id).citations
    reverted = revert_correction(store, correction['correction_id'], now=NOW + timedelta(seconds=2))

    assert reverted['removed_count'] == 1 and reverted['citations_removed'] == []
    assert store.get(winner.id) is None
    assert _citation_events(store, winner.id) == []
    assert store.get(b.id).is_current


def test_a_merge_cites_its_winner_and_revert_spares_a_bystander(store) -> None:
    a = _remember(store, 'evidence a')
    b = _remember(store, 'evidence b')
    first = _remember(store, 'fragment one')
    second = _remember(store, 'fragment two')
    bystander = _remember(store, 'the consolidated fact', citations=(CitationInput(a.id),))

    merged = merge_records(
        store, [first.id, second.id], CorrectionRequest(
            reason='fragments of one fact', author=MemoryAuthor(model='claude-test'),
            citations=(CitationInput(b.id),),
            now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, [first.id, second.id], winner=bystander, winner_created=False),
        ), replacement=Replacement(bystander),
    )

    assert _targets(store.get(bystander.id)) == [a.id, b.id]
    assert len(_superseded_events(store, merged['correction_id'])) == 2

    reverted = revert_correction(store, merged['correction_id'], now=NOW + timedelta(seconds=2))

    assert reverted['replacement_retired'] is False and len(reverted['citations_removed']) == 1
    assert store.get(bystander.id).is_current and _targets(store.get(bystander.id)) == [a.id]
    assert store.get(first.id).is_current and store.get(second.id).is_current


def test_erasure_scrubs_a_memory_a_correction_reason_names(store) -> None:
    from tests._helpers.stored_corrections import forget

    evidence = _remember(store, 'The original measurement.')
    target = _remember(store, 'The old pool size.')
    correction = supersede_record(store, target.id, CorrectionRequest(
        reason=f'Corrected because of {evidence.id}.', now=NOW,
        expected_revisions=reviewed_revisions(store, target.id)))['correction_id']
    assert evidence.id in store.database.correction_history(correction).operation().reason
    forget(store, evidence, NOW + timedelta(seconds=1))
    reason = store.database.correction_history(correction).operation().reason
    assert evidence.id not in reason and 'Corrected because of' in reason


def test_a_correction_cannot_cite_the_record_it_retires(store) -> None:
    """Targets resolve against committed rows, which still show a target current while
    its own correction runs; the correction refuses rather than citing a retired record."""
    target = _remember(store, 'the pool size is eight')
    winner = _hidden_winner(store, 'the pool size is ten', target.id)
    events_before = len(store.list_events())

    with pytest.raises(CitationError, match='retired by this correction') as refused:
        supersede_record(
            store, target.id, CorrectionRequest(
                reason='the measured value differs', citations=(CitationInput(target.id),), now=NOW,
                expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=True),
            ), replacement=Replacement(winner, created=True, activate=True),
        )
    assert refused.value.code == 'replacement_cites_target'
    assert store.get(target.id).is_current and not store.get(winner.id).is_current
    assert len(store.list_events()) == events_before and store.get(winner.id).citations == []


@pytest.mark.parametrize('merge', [False, True])
def test_a_reused_replacement_that_already_cites_a_target_is_refused(store, merge) -> None:
    """A reused replacement keeps its own citations, so one naming a target would read gone from the
    commit on; the correction refuses with that edge and its repair tool, and changes nothing."""
    target = _remember(store, 'the pool size is eight')
    other = _remember(store, 'the pool size is nine')
    winner = _remember(store, 'the pool size is ten', citations=(CitationInput(target.id),))
    [(_, held)] = record_citations(winner)
    named = [target.id, other.id] if merge else target.id
    events_before = len(store.list_events())

    correct = merge_records if merge else supersede_record
    with pytest.raises(CitationError, match=f"already cites {target.id}.*{held['edge_id']} with update_citations") as refused:
        correct(store, named, CorrectionRequest(
            reason='ten was measured', carry_citations=True, judge_documents=_judging('current', []),
            now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, named, winner=winner, winner_created=False),
        ), replacement=Replacement(winner))
    assert refused.value.code == 'replacement_cites_target'
    assert store.get(target.id).is_current and store.get(other.id).is_current
    assert len(store.list_events()) == events_before
