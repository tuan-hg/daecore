"""Canonical citations: one owner, exact bindings, a replayable revision chain."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore.documents.locators import locate_citation, locator_from_binding
from daecore.documents.outline import outline_document
from daecore.evidence_identity import EvidenceKind, parse_canonical
from daecore.memory.canonical.reference_cleanup import scrub_event_fields, scrub_record_fields
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.records import citations
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.citation_changes import apply_citation_delta
from daecore.memory.records.citation_history import (
    citations_revision_for,
    initial_citations_revision,
    reduce_citations,
)
from daecore.memory.records.citation_inputs import normalize_citation_inputs
from daecore.memory.records.citations import CitationError, CitationInput, quote_span
from daecore.memory.records.contracts import MemoryEventType, memory_id
from daecore.memory.records.revisions import MemoryRevisionError
from daecore.memory.records.validation import RecordValidationError, validate_record
from daecore.memory.store import MemoryStore
from tests._helpers.document_targets import document_target, placed
from tests._helpers.evidence_ids import corp_ref, mem_ref
from tests._helpers.memory_revisions import ABSENT_REVISION, reviewed_revisions
from tests._helpers.records import make_record


def _config(root):
    return SimpleNamespace(repo_root=root / 'project', memory_root=root / 'home' / 'memory')


def _corpus(passages: dict[str, dict]):
    """A corpus resolver over a fixed set of served passages."""
    return lambda ref: passages.get(ref)


PASSAGE = corp_ref('deploy-notes')
PASSAGE_WORDS = 'The deploy failed because the index was stale. Rebuild first.'
DEPLOY_NOTES = f'# Deploys\n\n{PASSAGE_WORDS}\n'
CORPUS = {PASSAGE: document_target(PASSAGE, DEPLOY_NOTES, path='docs/deploy.md', words=PASSAGE_WORDS)}


def test_public_inputs_are_closed_and_typed() -> None:
    assert normalize_citation_inputs(None) == ()
    assert normalize_citation_inputs([{'target_id': mem_ref('x')}]) == (CitationInput(mem_ref('x')),)
    for bad in ('x', [1], [{'target_id': 'evt_' + 'a' * 64}], [{'target_id': mem_ref('x'), 'extra': 1}],
                [{'target_id': mem_ref('x'), 'source_quote': ''}], [{'target_id': mem_ref('x'), 'target_quote': 'q' * 513}],
                [{'target_id': mem_ref('x')}] * 33):
        with pytest.raises(CitationError):
            normalize_citation_inputs(bad)


def test_a_bad_entry_is_named_by_list_and_position_without_repeating_it() -> None:
    with pytest.raises(CitationError) as caught:
        normalize_citation_inputs([{'target_id': mem_ref('x')}, {'target_id': 'SECRET-7f3a sentence'}], field='add')
    assert str(caught.value).startswith('add[1].target_id: the reference ') and 'SECRET' not in str(caught.value)


def test_quotes_resolve_to_one_exact_byte_span() -> None:
    assert quote_span('naïve cache, naïve retry', 'cache', role='source_quote', within='the note') == [7, 12]
    # Spacing and line endings between the words may differ from the text's.
    text = 'naïve cache,\r\n  naïve retry'
    start, end = quote_span(text, 'cache, naïve', role='source_quote', within='the note')
    assert text.encode('utf-8')[start:end] == 'cache,\r\n  naïve'.encode()
    with pytest.raises(CitationError, match='source_quote does not occur in the note; quote its words as written'):
        quote_span('a body', 'missing', role='source_quote', within='the note')
    # The text may be the agent's own: offsets say where, and the words are not repeated.
    with pytest.raises(CitationError) as refused:
        quote_span('naïve cache, naïve retry', 'naïve', role='target_quote', within='the cited memory')
    assert str(refused.value) == (
        'target_quote occurs 2 times in the cited memory, at character offsets 0 and 13; '
        'quote more of the surrounding words so it occurs once'
    )
    with pytest.raises(CitationError, match='occurs 4 times in the cited memory, at character offsets 0, 3 and 6 among others;'):
        quote_span('ab ab ab ab', 'ab', role='target_quote', within='the cited memory')
    with pytest.raises(CitationError, match='occurs 2 times'):
        quote_span('aaaa', 'aaa', role='target_quote', within='the cited memory')


def test_a_quote_refusal_names_the_citation_and_the_text_it_searched(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    evidence = store.remember('the index rebuild takes eight minutes').record
    with pytest.raises(CitationError) as refused:
        store.remember('rebuild first, then rebuild again',
                       citations=(CitationInput(evidence.id, source_quote='rebuild'),))
    assert str(refused.value).startswith(f"the citation of {evidence.id}: source_quote occurs 2 times in the memory's body")
    with pytest.raises(CitationError, match=f'the citation of {PASSAGE}: target_quote does not occur in the cited passage'):
        store.remember('deploys rebuild first', citations=(CitationInput(PASSAGE, target_quote='not there'),),
                       corpus_resolver=_corpus(CORPUS))
    with pytest.raises(CitationError, match='target_quote does not occur in the cited memory'):
        store.remember('the rebuild is fast', citations=(CitationInput(evidence.id, target_quote='nine minutes'),))


def test_a_passage_cited_without_a_quote_is_refused_and_nothing_is_saved(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    before = (len(store.list_records()), len(store.list_events()))
    with pytest.raises(CitationError) as refused:
        store.remember('deploys rebuild first', citations=(CitationInput(PASSAGE),), corpus_resolver=_corpus(CORPUS))
    assert (refused.value.code, refused.value.field) == ('quote_required', 'target_quote')
    assert (len(store.list_records()), len(store.list_events())) == before


def test_remember_with_citations_binds_targets_and_mints_one_replayable_event(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    evidence = store.remember('the index rebuild takes eight minutes').record
    result = store.remember(
        'deploys must rebuild the index first',
        citations=(CitationInput(evidence.id, target_quote='eight minutes'),
                   CitationInput(PASSAGE, target_quote='Rebuild first.')),
        corpus_resolver=_corpus(CORPUS), author=MemoryAuthor(client='codex', model='claude-test'),
    )
    record = result.record
    assert len(record.citations) == 2 and record.citations_revision is not None
    owned, corpus = record.citations
    assert parse_canonical(owned['edge_id']).kind is EvidenceKind.EDGE
    assert owned['target_id'] == evidence.id and owned['target_span'] == [len('the index rebuild takes '), len('the index rebuild takes eight minutes')]
    assert owned['target_binding'] == {'incarnation_id': evidence.incarnation_id, 'content_revision': evidence.correction_revision_identity}
    # A passage is cited through its file: the section holding it, located by its words.
    locator = locator_from_binding(corpus['target_binding'], quote=corpus['target_quote'], span=None)
    assert (locator.scope, locator.path, locator.cited, locator.heading.path) == (
        'ws-docs', 'docs/deploy.md', 'section', ('Deploys',),
    )
    # Its quote is placed where the file writes it.
    start = DEPLOY_NOTES.index('Rebuild first.')
    assert corpus['target_span'] == [start, start + len('Rebuild first.')]
    events = [e for e in store.subject_events_for_record(record.id) if e.event_type is MemoryEventType.CITATIONS_CHANGED]
    assert len(events) == 1 and events[0].metadata['operation'] == 'create'
    assert events[0].metadata['client'] == 'codex' and events[0].metadata['model'] == 'claude-test'
    replayed, revision, consistent = reduce_citations(events, incarnation_id=record.incarnation_id)
    assert consistent and revision == record.citations_revision
    assert sorted(e['edge_id'] for e in replayed) == sorted(e['edge_id'] for e in record.citations)
    # The same assertion made again is one edge, not two.
    again = store.remember(
        'deploys must rebuild the index first',
        citations=(CitationInput(evidence.id, target_quote='eight minutes'),), corpus_resolver=_corpus(CORPUS),
    ).record
    assert [e['edge_id'] for e in again.citations] == [e['edge_id'] for e in record.citations]
    assert again.citations_revision != record.citations_revision, 'a reassertion advances the token'


def test_a_passage_before_any_heading_is_cited_as_that_section(tmp_path) -> None:
    """The text before a file's first heading is a section without a heading;
    citing a passage there stores and replays like any other."""
    opening = corp_ref('opening')
    words = 'Opening words before any heading.'
    corpus = {opening: document_target(opening, f'{words}\n\n# Later\n\nMore.\n', words=words)}
    store = MemoryStore(_config(tmp_path))

    record = store.remember(
        'the notes open before their first heading', citations=(CitationInput(opening, target_quote=words),),
        corpus_resolver=_corpus(corpus),
    ).record

    (entry,) = record.citations
    locator = locator_from_binding(entry['target_binding'], quote=entry['target_quote'], span=None)
    assert (locator.cited, locator.heading, locator.quote) == ('section', None, words)
    assert store.get(record.id).citations == record.citations


def test_the_same_words_under_two_headings_stay_two_citations(tmp_path) -> None:
    """Each section's copy of the words is its own support; citing one never
    drops or replaces the other."""
    from daecore.documents.identity import heading_id

    text = '# A\n\nShared words.\n\n# B\n\nShared words.\n'
    in_a = heading_id('ws-docs', 'docs/notes.md', ('A',), 0)
    in_b = heading_id('ws-docs', 'docs/notes.md', ('B',), 0)
    corpus = _corpus({in_a: document_target(in_a, text, entry=1), in_b: document_target(in_b, text, entry=2)})
    quoted = {ref: CitationInput(ref, target_quote='Shared words.') for ref in (in_a, in_b)}
    store = MemoryStore(_config(tmp_path))

    both = store.remember('both sections repeat the words', citations=(quoted[in_a], quoted[in_b]),
                          corpus_resolver=corpus).record
    assert [entry['target_id'] for entry in both.citations] == [in_a, in_b]

    first = store.remember('the first section says so', citations=(quoted[in_a],), corpus_resolver=corpus).record
    result = store.update_citations(first.id,
                                    add=(quoted[in_b],), corpus_resolver=corpus,
        memory_revision=store.observe(first.id).memory_revision,
    )
    assert len(result['added']) == 1 and result['reasserted'] == []
    assert [entry['target_id'] for entry in store.get(first.id).citations] == [in_a, in_b]


def test_multiline_quotes_cannot_collide_with_edge_field_delimiters(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    target = store.remember('bar\ntarget_quote=baz').record
    first = CitationInput(target.id, source_quote='foo\ntarget_quote=bar', target_quote='baz')
    second = CitationInput(target.id, source_quote='foo', target_quote='bar\ntarget_quote=baz')
    record = store.remember('foo\ntarget_quote=bar', citations=(first, second)).record
    assert len(record.citations) == 2
    assert len({entry['edge_id'] for entry in record.citations}) == 2
    repeated = store.remember(record.content, citations=(first,)).record
    assert {entry['edge_id'] for entry in repeated.citations} == {entry['edge_id'] for entry in record.citations}


@pytest.mark.usefixtures('canonical_store_authority')
def test_a_refused_citation_target_says_how_to_recover(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    with pytest.raises(CitationError, match='find the passage again with recall or browse') as stale:
        store.remember('A claim citing a passage that changed.', citations=(CitationInput(PASSAGE),),
                       corpus_resolver=_corpus({}))
    assert stale.value.code == 'stale_id'
    retired = store.remember('A claim later retired.').record
    supersede_record(store, retired.id, CorrectionRequest(
        reason='It no longer applies.', expected_revisions=reviewed_revisions(store, retired.id)))
    with pytest.raises(CitationError, match='if inspect shows a replacement') as old:
        store.remember('A claim citing the retired one.', citations=(CitationInput(retired.id),))
    assert old.value.code == 'target_retired'
    # Inspecting an erased memory would be refused too, so its refusal does not send a reader there.
    erased = store.remember('A claim later erased.').record
    with store._locked():
        store.database.commit_erasure({erased.id: erased.incarnation_id})
    with pytest.raises(CitationError, match='is not available and cannot be cited; cite other') as gone:
        store.remember('A claim citing the erased one.', citations=(CitationInput(erased.id),))
    assert gone.value.code == 'not_found'


def test_an_unusable_citation_refuses_the_whole_write_before_any_effect(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    before = len(store.list_events())
    for inputs in (
        (CitationInput(mem_ref('missing')),),
        (CitationInput(PASSAGE, target_quote='not in the passage'),),
        (CitationInput(corp_ref('unserved')),),
    ):
        with pytest.raises(CitationError):
            store.remember('a write that must not land', citations=inputs, corpus_resolver=_corpus(CORPUS))
    assert store.get(memory_id('a write that must not land')) is None
    assert len(store.list_events()) == before
    # A memory cannot cite itself.
    with pytest.raises(CitationError, match='cannot cite itself'):
        store.remember('self reference', citations=(CitationInput(store.remember('self reference').record.id),))



def test_update_citations_is_atomic_and_checked_against_the_memory_revision(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    evidence = store.remember('measured evidence').record
    other = store.remember('other evidence').record
    record = store.remember('a claim with evidence', citations=(CitationInput(evidence.id),)).record
    chain = citations_revision_for(record)
    reviewed = store.observe(record.id).memory_revision
    edge = record.citations[0]['edge_id']

    with pytest.raises(CitationError, match='at least one'):
        store.update_citations(record.id, memory_revision=reviewed)
    # A citation id this memory does not hold is unknown, in its full form or its short one.
    for unknown in ('edge_' + 'f' * 64, 'edge_' + 'f' * 16):
        with pytest.raises(CitationError, match='not an active citation') as refused:
            store.update_citations(record.id, remove=(unknown,), memory_revision=reviewed)
        assert refused.value.code == 'citation_edge_unknown'

    result = store.update_citations(
        record.id, add=(CitationInput(other.id),), remove=(edge,), author=MemoryAuthor(model='claude-test'),
        memory_revision=reviewed,
    )
    assert result['outcome'] == 'updated' and result['removed'] == [edge] and len(result['added']) == 1
    assert result['memory_revision'] == store.observe(record.id).memory_revision != reviewed
    current = store.get(record.id)
    assert [c['target_id'] for c in current.citations] == [other.id]
    assert current.citations_revision != chain, 'the change advances the citation chain'
    assert current.updated_at == record.updated_at, 'a citation edit is not a content revision'

    # The token the change consumed is refused, for the identical retry as for any other change.
    for retry in ({'add': (CitationInput(other.id),), 'remove': (edge,)}, {'add': (CitationInput(evidence.id),)}):
        with pytest.raises(MemoryRevisionError) as moved:
            store.update_citations(record.id, memory_revision=reviewed, **retry)
        assert moved.value.code == 'memory_changed'
    events = [e for e in store.subject_events_for_record(record.id) if e.event_type is MemoryEventType.CITATIONS_CHANGED]
    assert [e.metadata['operation'] for e in events] == ['create', 'update']
    replayed, revision, consistent = reduce_citations(events, incarnation_id=current.incarnation_id)
    assert consistent and revision == current.citations_revision and [c['target_id'] for c in replayed] == [other.id]

    # Only a current owned body edits citations: an unknown one is not found.
    with pytest.raises(CitationError, match='is not a memory you can change') as absent:
        store.update_citations(mem_ref('absent'), add=(CitationInput(other.id),), memory_revision=ABSENT_REVISION)
    assert absent.value.code == 'not_found'


def test_citation_limits_are_refused_atomically(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    targets = [store.remember(f'evidence number {index}').record for index in range(33)]
    record = store.remember('a heavily cited claim', citations=tuple(CitationInput(t.id) for t in targets[:32])).record
    assert len(record.citations) == 32
    with pytest.raises(CitationError, match='exceed 32'):
        store.update_citations(record.id, add=(CitationInput(targets[32].id),),
            memory_revision=store.observe(record.id).memory_revision,
        )
    assert store.get(record.id).citations_revision == record.citations_revision


def test_removing_and_adding_one_citation_renews_it(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    evidence = store.remember('measured evidence').record
    record = store.remember('a claim with evidence', citations=(CitationInput(evidence.id),)).record
    edge = record.citations[0]['edge_id']
    result = store.update_citations(
        record.id, add=(CitationInput(evidence.id),),
        remove=(edge,), memory_revision=store.observe(record.id).memory_revision,
    )
    assert (result['added'], result['removed'], result['reasserted']) == ([], [], [edge])
    assert [entry['edge_id'] for entry in store.get(record.id).citations] == [edge]


def test_an_edit_replaces_a_changed_citation_and_renews_an_unchanged_one(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    old, new, kept = (store.remember(f'{name} evidence').record for name in ('older', 'newer', 'steady'))
    record = store.remember('a claim with evidence', citations=(CitationInput(old.id), CitationInput(kept.id))).record
    edges = {entry['target_id']: entry['edge_id'] for entry in record.citations}
    result = store.update_citations(
        record.id,
        memory_revision=store.observe(record.id).memory_revision,
        edit=((edges[old.id], CitationInput(new.id)), (edges[kept.id], CitationInput(kept.id))),
    )
    current = {entry['target_id']: entry['edge_id'] for entry in store.get(record.id).citations}
    assert set(current) == {new.id, kept.id}
    assert result['edited'] == [{'from': edges[old.id], 'to': current[new.id]},
                                {'from': edges[kept.id], 'to': edges[kept.id]}]
    assert (result['added'], result['removed'], result['reasserted']) == (
        [current[new.id]], [edges[old.id]], [edges[kept.id]])


def test_renewing_a_citation_whose_source_is_unchanged_keeps_it_as_made(tmp_path) -> None:
    from datetime import timedelta

    from daecore.time_utils import parse_time

    store = MemoryStore(_config(tmp_path))
    evidence = store.remember('The pool holds ten connections under load.').record
    record = store.remember('The pool size is ten.', citations=(
        CitationInput(evidence.id, source_quote='ten', target_quote='ten connections'),)).record
    (made,) = record.citations
    later = parse_time(made['at']) + timedelta(days=1)

    result = store.update_citations(record.id, renew=(made['edge_id'][:21],), now=later,
                                    memory_revision=store.observe(record.id).memory_revision)

    (renewed,) = store.get(record.id).citations
    assert result['reasserted'] == [made['edge_id']] and (result['added'], result['removed']) == ([], [])
    assert result['active_citations'] == 1
    # Bound again to a source that reads as it did, the citation stands as made; the renewal is recorded.
    assert renewed == made


@pytest.mark.usefixtures('canonical_store_authority')
def test_a_renewal_whose_source_is_gone_refuses_naming_the_citation(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    evidence = store.remember('The pool holds ten connections.').record
    record = store.remember('The pool size is ten.', citations=(
        CitationInput(evidence.id, target_quote='ten connections'),)).record
    supersede_record(store, evidence.id, CorrectionRequest(
        reason='twelve now', expected_revisions=reviewed_revisions(store, evidence.id)))
    before = store.get(record.id).to_dict()

    with pytest.raises(CitationError) as refused:
        store.update_citations(record.id, renew=(record.citations[0]['edge_id'],),
                               memory_revision=store.observe(record.id).memory_revision)

    assert refused.value.code == 'target_retired' and str(refused.value).startswith('renew[0]: ')
    assert store.get(record.id).to_dict() == before


def test_each_refused_citation_is_named_where_the_call_wrote_it(tmp_path) -> None:
    """Only a malformed argument is a refusal's field; any other refusal names the citation in its message."""
    store = MemoryStore(_config(tmp_path))
    evidence = store.remember('The pool holds ten connections.').record
    record = store.remember('The pool size is ten.', citations=(CitationInput(evidence.id),)).record
    (edge,) = (entry['edge_id'] for entry in record.citations)

    def refused(**change):
        with pytest.raises(CitationError) as caught:
            store.update_citations(record.id, memory_revision=store.observe(record.id).memory_revision, **change)
        return caught.value.code, caught.value.field, str(caught.value).partition(':')[0]

    assert refused(add=(CitationInput(evidence.id, entry='add[0]'),
                        CitationInput(evidence.id, source_quote='eleven', entry='add[1]'))) == (
        'quote_not_found', None, 'add[1]')
    assert refused(add=(CitationInput(mem_ref('missing'), entry='add[0]'),)) == ('not_found', None, 'add[0]')
    assert refused(remove=('edge_' + 'f' * 64,)) == ('citation_edge_unknown', None, 'remove[0]')
    assert refused(renew=('edge_' + 'e' * 64,)) == ('citation_edge_unknown', None, 'renew[0]')
    # A citation named twice in one call is a malformed request, so its field is named.
    assert refused(remove=(edge,), renew=(edge,)) == ('invalid_request', 'renew[0]', 'renew[0] names the citation '
                                                                                    'remove[0] already names; name '
                                                                                    'each citation once')


@pytest.mark.parametrize('short', [False, True], ids=['full-id', 'short-id'])
def test_batch_citation_changes_keep_unmentioned_evidence_and_refuse_partial_updates(tmp_path, short) -> None:
    store = MemoryStore(_config(tmp_path))
    first, kept, replacement = [store.remember(text).record for text in
                                ('The first measurement.', 'The second measurement.', 'The corrected measurement.')]
    record = store.remember('The supported conclusion.',
                            citations=(CitationInput(first.id), CitationInput(kept.id))).record
    removed = record.citations[0]['edge_id']
    reference = removed[:21] if short else removed
    before = record.to_dict()
    event_count = len(store.database.list_events())
    with pytest.raises(CitationError) as refused:
        store.update_citations(
            record.id, remove=(reference,),
            add=(CitationInput(replacement.id), CitationInput(mem_ref('missing'))),
            memory_revision=store.observe(record.id).memory_revision,
        )
    assert refused.value.code == 'not_found'
    assert store.get(record.id).to_dict() == before
    assert len(store.database.list_events()) == event_count
    changed = store.update_citations(
        record.id, remove=(reference,),
        add=(CitationInput(replacement.id),),
        memory_revision=store.observe(record.id).memory_revision,
    )
    assert changed['removed'] == [removed]
    assert [entry['target_id'] for entry in store.get(record.id).citations] == [kept.id, replacement.id]


def test_a_retired_memory_keeps_the_citations_it_retired_with(tmp_path, canonical_store_authority) -> None:
    store = MemoryStore(_config(tmp_path))
    evidence = store.remember('measured evidence').record
    record = store.remember('a claim later retired', citations=(CitationInput(evidence.id),)).record
    supersede_record(store, record.id, CorrectionRequest(
        reason='It stopped being true.', expected_revisions=reviewed_revisions(store, record.id),
    ))
    retired = store.get(record.id)

    with pytest.raises(CitationError) as refused:
        store.update_citations(record.id,
            remove=(retired.citations[0]['edge_id'],), memory_revision=store.observe(record.id).memory_revision,
        )

    assert refused.value.code == 'target_retired'
    assert store.get(record.id).citations == retired.citations


def test_colliding_short_citation_ids_refuse_without_removing_either(tmp_path, monkeypatch):
    store = MemoryStore(_config(tmp_path))
    targets = [store.remember(text).record for text in ('First evidence.', 'Second evidence.')]
    edges = ['edge_' + 'a' * 16 + f'{number:048x}' for number in range(2)]
    by_target = dict(zip((target.id for target in targets), edges, strict=True))
    monkeypatch.setattr(citations, 'edge_identity', lambda *, target, **kwargs: by_target[target.id])
    record = store.remember('Supported by two facts.', citations=tuple(CitationInput(target.id) for target in targets)).record
    before = record.to_dict(), len(store.database.list_events())

    with pytest.raises(CitationError) as ambiguous:
        store.update_citations(record.id, remove=(edges[0][:21],),
            memory_revision=store.observe(record.id).memory_revision,
        )
    assert ambiguous.value.code == 'ambiguous_id'
    assert all(edge in str(ambiguous.value) for edge in edges)
    assert (store.get(record.id).to_dict(), len(store.database.list_events())) == before

    changed = store.update_citations(record.id, remove=(edges[1],),
        memory_revision=store.observe(record.id).memory_revision,
    )
    assert changed['removed'] == [edges[1]]
    assert [entry['edge_id'] for entry in store.get(record.id).citations] == [edges[0]]


def test_reciting_rechunked_corpus_refreshes_the_binding(tmp_path) -> None:
    target_quote = 'index was stale'
    store = MemoryStore(_config(tmp_path))
    record = store.remember(
        'the deployment needs an index rebuild',
        citations=(CitationInput(PASSAGE, target_quote=target_quote),), corpus_resolver=_corpus(CORPUS),
    ).record
    edge = record.citations[0]['edge_id']
    # The file was re-indexed under a new passage id, and the section gained
    # words around the quote.
    new_id = corp_ref('rechunked-deploy-notes')
    words = f'New words first. {PASSAGE_WORDS}'
    text = f'# Deploys\n\n{words}\n'
    refreshed = document_target(new_id, text, path='docs/deploy.md', words=words)
    request = (CitationInput(new_id, target_quote=target_quote),)
    resolver = _corpus({new_id: refreshed})
    result = store.update_citations(record.id, add=request, corpus_resolver=resolver,
        memory_revision=store.observe(record.id).memory_revision,
    )
    assert result['added'] == [] and result['reasserted'] == [edge]
    current = store.get(record.id)
    entry = current.citations[0]
    assert entry['edge_id'] == edge and entry['target_id'] == new_id
    expected = locate_citation(
        outline_document(text, markdown=True), scope='ws-docs', path='docs/deploy.md',
        quote=target_quote, passage=placed(text, words),
    )
    assert entry['target_binding'] == expected.to_binding()
    assert entry['target_span'] == list(expected.span)
    replayed, revision, consistent = reduce_citations(
        store.subject_events_for_record(record.id), incarnation_id=current.incarnation_id,
    )
    assert consistent and replayed == current.citations and revision == current.citations_revision


def test_a_document_quote_keeps_the_files_spacing_so_retyping_it_renews_the_citation(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    words = 'The deploy failed because\nthe index was stale.'
    passages = _corpus({PASSAGE: document_target(PASSAGE, f'# Deploys\n\n{words}\n', path='docs/deploy.md', words=words)})
    record = store.remember('the deploy failed on a stale index', corpus_resolver=passages,
                            citations=(CitationInput(PASSAGE, target_quote='failed because the index'),)).record
    (entry,) = record.citations
    assert entry['target_quote'] == 'failed because\nthe index'
    result = store.update_citations(
        record.id, corpus_resolver=passages,
        memory_revision=store.observe(record.id).memory_revision,
        edit=((entry['edge_id'], CitationInput(PASSAGE, target_quote='failed  because the\nindex')),),
    )
    assert result['edited'] == [{'from': entry['edge_id'], 'to': entry['edge_id']}]


def test_an_edit_of_the_memorys_own_words_keeps_the_cited_passage(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    record = store.remember('the deployment needs an index rebuild', corpus_resolver=_corpus(CORPUS),
                            citations=(CitationInput(PASSAGE, target_quote='index was stale'),)).record
    (made,) = record.citations
    store.update_citations(
        record.id, corpus_resolver=_corpus(CORPUS), memory_revision=store.observe(record.id).memory_revision,
        edit=((made['edge_id'], CitationInput(None, source_quote='index rebuild', keeps=frozenset({'target_quote'}))),))
    (entry,) = store.get(record.id).citations
    assert (entry['source_quote'], entry['target_id']) == ('index rebuild', PASSAGE)
    assert entry['target_binding'] == made['target_binding']


@pytest.mark.parametrize('cited', ['passage', 'file'])
def test_the_fixture_for_citations_without_a_quote_binds_as_a_save_does(cited) -> None:
    """Tests that need a citation without a quote build it outside the binder, so a quoted one pins the two
    together: built either way, it is the same citation."""
    from daecore.documents.identity import document_id
    from daecore.memory.citation_resolution import resolve_citation_target
    from daecore.memory.records.citations import build_citation_entry
    from daecore.time_utils import utc_now
    from tests._helpers.unquoted_citations import citation_entry

    whole = document_id('ws-docs', 'docs/deploy.md')
    passages = {**CORPUS, whole: document_target(whole, DEPLOY_NOTES, path='docs/deploy.md', entry=0)}
    reference, quote = (PASSAGE, 'Rebuild first.') if cited == 'passage' else (whole, 'the index was stale')
    record, now = make_record('deploys rebuild first'), utc_now()
    target = resolve_citation_target(reference, store=None, corpus_resolver=_corpus(passages))
    saved = build_citation_entry(source_record=record, target=target, source_quote=None, target_quote=quote, now=now)
    assert citation_entry(source_record=record, target=target, now=now, target_quote=quote) == saved


def test_erasure_drops_whole_citation_entries_but_never_rewrites_quotes() -> None:
    erased = mem_ref('gone')
    kept = mem_ref('kept')
    record = make_record('the citing body')
    entry = lambda target: {  # noqa: E731 - a compact fixture builder
        'edge_id': citations.edge_identity(
            source_id=record.id, source_incarnation_id=record.incarnation_id,
            target=citations.CitationTarget(id=target, content='x', binding={'incarnation_id': 'c' * 64, 'content_revision': 'd' * 64}),
            source_quote=None, target_quote=f'quote naming {erased}',
        ),
        'target_id': target, 'target_binding': {'incarnation_id': 'c' * 64, 'content_revision': 'd' * 64},
        'source_quote': None, 'source_span': None, 'target_quote': f'quote naming {erased}', 'target_span': [0, 5],
        'at': '2026-09-16T00:00:00Z',
    }
    record.citations = [entry(erased), entry(kept)]
    validate_record(record)
    assert scrub_record_fields(record, {erased}) is True
    assert [c['target_id'] for c in record.citations] == [kept]
    assert record.citations[0]['target_quote'] == f'quote naming {erased}', 'quotes are exact text'
    event = apply_citation_delta(
        make_record('another citing body'), operation='create', added=[entry(erased), entry(kept)],
        author=MemoryAuthor(client=None, model=None, session=None), now=record.created_at,
    )
    assert scrub_event_fields(event, {erased}) is True
    assert [c['target_id'] for c in event.metadata['added']] == [kept]


def test_durable_shape_is_closed_and_mirrored_memory_cannot_cite() -> None:
    record = make_record('a body')
    record.citations = [{'edge_id': 'edge_' + 'a' * 64, 'target_id': mem_ref('t')}]
    with pytest.raises(RecordValidationError, match='citations'):
        validate_record(record)
    record.citations = []
    record.citations_revision = 'not-hex'
    with pytest.raises(RecordValidationError, match='citations_revision'):
        validate_record(record)
    record.citations_revision = initial_citations_revision(record.incarnation_id)
    validate_record(record)
    mirrored = make_record('a mirror', origin='imported')
    mirrored.citations_revision = initial_citations_revision(mirrored.incarnation_id)
    with pytest.raises(RecordValidationError, match='mirrored memory cannot assert citations'):
        validate_record(mirrored)


def test_mirrored_memory_is_never_bound_as_a_record() -> None:
    # A mirror is cited through a locator into its note file, never by revision.
    with pytest.raises(ValueError, match='cited through a locator'):
        citations.record_binding(make_record('A mirrored passage.', origin='imported'))


def test_a_citation_event_is_held_to_the_same_closed_shape_as_the_set_it_replays(tmp_path) -> None:
    """Replay reproduces the served set from these events, so the boundary checks them.

    A record validates the citations it carries. Without the same check on
    the event, an imported history could replay into a set the store would
    refuse, which surfaces later as an integrity fault instead of a refusal.
    """
    from daecore.memory.records.schema import MemoryEvent

    store = MemoryStore(_config(tmp_path))
    evidence = store.remember('the index rebuild takes eight minutes').record
    record = store.remember('deploys must rebuild the index first',
                            citations=(CitationInput(evidence.id),)).record
    (event,) = [e for e in store.subject_events_for_record(record.id)
                if e.event_type is MemoryEventType.CITATIONS_CHANGED]
    payload = event.to_dict()
    assert MemoryEvent.from_dict(payload).metadata == event.metadata, 'a real event round-trips'

    for damage in (
        lambda meta: meta['added'][0].pop('target_binding'),
        lambda meta: meta['added'][0].__setitem__('edge_id', mem_ref('not-an-edge')),
        lambda meta: meta.__setitem__('revision', 'z' * 32),
        lambda meta: meta.__setitem__('previous_revision', None),
        lambda meta: meta.__setitem__('operation', 'invented'),
        lambda meta: meta.__setitem__('citations', meta['added']),
        lambda meta: meta.__setitem__('removed', 'not-a-list'),
        lambda meta: meta.pop('reasserted'),
        lambda meta: meta['added'][0].__setitem__('target_id', record.id),
    ):
        broken = json.loads(json.dumps(payload))
        damage(broken['metadata'])
        with pytest.raises(ValueError):
            MemoryEvent.from_dict(broken)


def test_a_stale_memory_revision_is_refused_before_any_target_is_resolved(tmp_path) -> None:
    """The token is local; resolving a corpus target reads the index under the writer lock.

    So the cheap comparison decides first, and a retry loop on a stale token
    never holds the canonical writer through repeated index reads.
    """
    store = MemoryStore(_config(tmp_path))
    evidence = store.remember('the index rebuild takes eight minutes').record
    record = store.remember('deploys must rebuild the index first').record
    stale = store.observe(record.id).memory_revision
    store.update_citations(record.id, add=(CitationInput(evidence.id),), memory_revision=stale)
    looked_up: list[str] = []

    def resolver(ref):
        looked_up.append(ref)
        return CORPUS.get(ref)

    with pytest.raises(MemoryRevisionError) as moved:
        store.update_citations(record.id, add=(CitationInput(PASSAGE, target_quote='Rebuild first.'),),
                               corpus_resolver=resolver,
                               memory_revision=stale)
    assert moved.value.code == 'memory_changed'
    assert looked_up == [], 'a stale token refuses before the corpus index is read'

    reviewed = store.observe(record.id).memory_revision
    with pytest.raises(CitationError, match='at least one addition, removal, edit or renewal'):
        store.update_citations(record.id, corpus_resolver=resolver, memory_revision=reviewed)

    result = store.update_citations(record.id, add=(CitationInput(PASSAGE, target_quote='Rebuild first.'),),
                                    corpus_resolver=resolver,
                                    memory_revision=reviewed)
    assert looked_up == [PASSAGE] and result['memory_revision'] != reviewed


def test_owned_citations_do_not_read_native_source_consent(tmp_path, monkeypatch) -> None:
    from daecore.memory import consent as memory_consent

    store = MemoryStore(_config(tmp_path))
    target = store.remember('Inspection records are retained for three years.').record

    def unavailable_consent():
        raise AssertionError('owned evidence has no native-source consent dependency')

    monkeypatch.setattr(memory_consent, 'consent_state', unavailable_consent)
    record = store.remember(
        'Preserve the inspection records.', citations=(CitationInput(target.id),),
    ).record

    assert record.citations[0]['target_id'] == target.id
    assert store.get(record.id).citations == record.citations
