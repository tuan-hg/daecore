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
from daecore.memory.records.citations import (
    CitationError,
    CitationInput,
    CitationRevisionConflict,
    CitationTarget,
    build_reason_citation_entry,
    citations_revision_for,
    initial_citations_revision,
    normalize_citation_inputs,
    quote_span,
    reduce_citations,
)
from daecore.memory.records.contracts import MemoryEventType, memory_id
from daecore.memory.records.validation import RecordValidationError, validate_record
from daecore.memory.store import MemoryStore
from tests._helpers.document_targets import document_target
from tests._helpers.evidence_ids import corp_ref, mem_ref
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.records import make_record


def _config(root):
    return SimpleNamespace(repo_root=root / 'project', memory_root=root / 'home' / 'memory')


def _corpus(passages: dict[str, dict]):
    """A corpus resolver over a fixed set of served passages."""
    return lambda ref: passages.get(ref)


PASSAGE = corp_ref('deploy-notes')
PASSAGE_WORDS = 'The deploy failed because the index was stale. Rebuild first.'
DEPLOY_NOTES = f'# Deploys\n\n{PASSAGE_WORDS}\n'
CORPUS = {PASSAGE: document_target(PASSAGE, DEPLOY_NOTES, path='docs/deploy.md', near=PASSAGE_WORDS)}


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
    with pytest.raises(CitationError, match=f'the citation of {PASSAGE}: target_quote does not occur in the cited document'):
        store.remember('deploys rebuild first', citations=(CitationInput(PASSAGE, target_quote='not there'),),
                       corpus_resolver=_corpus(CORPUS))
    target = CitationTarget(id=evidence.id, content=evidence.content, binding={'incarnation_id': 'i', 'content_revision': 'r'})
    with pytest.raises(CitationError, match='target_quote does not occur in the cited memory'):
        build_reason_citation_entry(correction_id='0' * 32, reason='stale', target=target,
                                    source_quote=None, target_quote='nine minutes', now=evidence.created_at)
    with pytest.raises(CitationError, match='source_quote does not occur in the correction reason'):
        build_reason_citation_entry(correction_id='0' * 32, reason='stale', target=target,
                                    source_quote='fresh', target_quote=None, now=evidence.created_at)


def test_remember_with_citations_binds_targets_and_mints_one_replayable_event(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    evidence = store.remember('the index rebuild takes eight minutes').record
    result = store.remember(
        'deploys must rebuild the index first',
        citations=(CitationInput(evidence.id, target_quote='eight minutes'), CitationInput(PASSAGE)),
        corpus_resolver=_corpus(CORPUS), author=MemoryAuthor(client='codex', model='claude-test'),
    )
    record = result.record
    assert len(record.citations) == 2 and record.citations_revision is not None
    owned, corpus = record.citations
    assert parse_canonical(owned['edge_id']).kind is EvidenceKind.EDGE
    assert owned['target_id'] == evidence.id and owned['target_span'] == [len('the index rebuild takes '), len('the index rebuild takes eight minutes')]
    assert owned['target_binding'] == {'incarnation_id': evidence.incarnation_id, 'content_revision': evidence.correction_revision_identity}
    # A passage is cited through its file: the section holding it, located by its words.
    locator = locator_from_binding(corpus['target_binding'], quote=None, span=None)
    assert (locator.scope, locator.path, locator.cited, locator.heading.path) == (
        'ws-docs', 'docs/deploy.md', 'section', ('Deploys',),
    )
    assert corpus['target_span'] is None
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
    citing a passage there without a quote stores and replays like any other."""
    opening = corp_ref('opening')
    words = 'Opening words before any heading.'
    corpus = {opening: document_target(opening, f'{words}\n\n# Later\n\nMore.\n', near=words)}
    store = MemoryStore(_config(tmp_path))

    record = store.remember(
        'the notes open before their first heading', citations=(CitationInput(opening),),
        corpus_resolver=_corpus(corpus),
    ).record

    (entry,) = record.citations
    locator = locator_from_binding(entry['target_binding'], quote=None, span=None)
    assert (locator.cited, locator.heading, locator.quote) == ('section', None, None)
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
    result = store.update_citations(first.id, citations_revision=citations_revision_for(first),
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
    assert stale.value.code == 'citation_target_unavailable'
    retired = store.remember('A claim later retired.').record
    supersede_record(store, retired.id, CorrectionRequest(
        reason='It no longer applies.', expected_revisions=reviewed_revisions(store, retired.id)))
    with pytest.raises(CitationError, match='if inspect shows a replacement') as old:
        store.remember('A claim citing the retired one.', citations=(CitationInput(retired.id),))
    assert old.value.code == 'citation_target_unavailable'
    # Inspecting an erased memory would be refused too, so its refusal does not send a reader there.
    erased = store.remember('A claim later erased.').record
    with store._locked():
        store.database.commit_erasure({erased.id: erased.incarnation_id})
    with pytest.raises(CitationError, match='is not available and cannot be cited; cite other') as gone:
        store.remember('A claim citing the erased one.', citations=(CitationInput(erased.id),))
    assert gone.value.code == 'citation_target_unavailable'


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


def test_similar_memory_hint_keeps_citations_on_the_new_body(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    existing = store.remember('the pool size is eight connections').record
    evidence = store.remember('pool sizing was measured under load').record
    store.configure_similar_memory_probe(threshold=0.5, probe=lambda _content: [(existing.id, 0.99)])
    result = store.remember('the pool size is 8 connections', citations=(CitationInput(evidence.id),))
    assert result.record.id != existing.id
    assert result.similar_memory_id == existing.id
    assert result.record.citations[0]['target_id'] == evidence.id
    assert store.get(result.record.id).citations == result.record.citations
    assert store.get(existing.id).citations == [] and 'alternate_phrasings' not in store.get(existing.id).metadata


def test_update_citations_is_atomic_token_checked_and_replay_safe(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    evidence = store.remember('measured evidence').record
    other = store.remember('other evidence').record
    record = store.remember('a claim with evidence', citations=(CitationInput(evidence.id),)).record
    token = citations_revision_for(record)
    edge = record.citations[0]['edge_id']

    with pytest.raises(CitationError, match='at least one'):
        store.update_citations(record.id, citations_revision=token, memory_revision=store.observe(record.id).memory_revision)
    with pytest.raises(CitationRevisionConflict):
        store.update_citations(record.id, citations_revision='0' * 32, add=(CitationInput(other.id),),
            memory_revision=store.observe(record.id).memory_revision,
        )
    with pytest.raises(CitationError, match='not an active citation'):
        store.update_citations(record.id, citations_revision=token, remove=('edge_' + 'f' * 64,),
            memory_revision=store.observe(record.id).memory_revision,
        )

    result = store.update_citations(
        record.id, citations_revision=token, add=(CitationInput(other.id),), remove=(edge,), author=MemoryAuthor(model='claude-test'),
        memory_revision=store.observe(record.id).memory_revision,
    )
    assert result['outcome'] == 'updated' and result['removed'] == [edge] and len(result['added']) == 1
    current = store.get(record.id)
    assert [c['target_id'] for c in current.citations] == [other.id]
    assert current.citations_revision == result['revision'] != token
    assert current.updated_at == record.updated_at, 'a citation edit is not a content revision'

    # The identical retry with the stale token is proven already applied; a different one conflicts.
    replay = store.update_citations(record.id, citations_revision=token, add=(CitationInput(other.id),), remove=(edge,),
        memory_revision=store.observe(record.id).memory_revision,
    )
    assert replay == {'outcome': 'already_applied', 'revision': result['revision'], 'added': [], 'removed': [], 'reasserted': [],
                      'edited': [], 'memory_revision': result['memory_revision']}
    with pytest.raises(CitationRevisionConflict):
        store.update_citations(record.id, citations_revision=token, add=(CitationInput(evidence.id),),
            memory_revision=store.observe(record.id).memory_revision,
        )
    events = [e for e in store.subject_events_for_record(record.id) if e.event_type is MemoryEventType.CITATIONS_CHANGED]
    assert [e.metadata['operation'] for e in events] == ['create', 'update']
    replayed, revision, consistent = reduce_citations(events, incarnation_id=current.incarnation_id)
    assert consistent and revision == current.citations_revision and [c['target_id'] for c in replayed] == [other.id]

    # Only a current owned body edits citations.
    with pytest.raises(CitationError, match='current owned'):
        store.update_citations(mem_ref('absent'), citations_revision=token, add=(CitationInput(other.id),),
            memory_revision='mrv1_' + '0' * 64,
        )


def test_citation_limits_are_refused_atomically(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    targets = [store.remember(f'evidence number {index}').record for index in range(33)]
    record = store.remember('a heavily cited claim', citations=tuple(CitationInput(t.id) for t in targets[:32])).record
    assert len(record.citations) == 32
    token = citations_revision_for(record)
    with pytest.raises(CitationError, match='exceed 32'):
        store.update_citations(record.id, citations_revision=token, add=(CitationInput(targets[32].id),),
            memory_revision=store.observe(record.id).memory_revision,
        )
    assert store.get(record.id).citations_revision == record.citations_revision


def test_removing_and_adding_one_citation_renews_it(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    evidence = store.remember('measured evidence').record
    record = store.remember('a claim with evidence', citations=(CitationInput(evidence.id),)).record
    edge = record.citations[0]['edge_id']
    result = store.update_citations(
        record.id, citations_revision=citations_revision_for(record), add=(CitationInput(evidence.id),),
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
        record.id, citations_revision=citations_revision_for(record),
        memory_revision=store.observe(record.id).memory_revision,
        edit=((edges[old.id], CitationInput(new.id)), (edges[kept.id], CitationInput(kept.id))),
    )
    current = {entry['target_id']: entry['edge_id'] for entry in store.get(record.id).citations}
    assert set(current) == {new.id, kept.id}
    assert result['edited'] == [{'from': edges[old.id], 'to': current[new.id]},
                                {'from': edges[kept.id], 'to': edges[kept.id]}]
    assert (result['added'], result['removed'], result['reasserted']) == (
        [current[new.id]], [edges[old.id]], [edges[kept.id]])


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
    event_count = store.database.event_count()
    with pytest.raises(CitationError) as refused:
        store.update_citations(
            record.id, citations_revision=citations_revision_for(record), remove=(reference,),
            add=(CitationInput(replacement.id), CitationInput(mem_ref('missing'))),
            memory_revision=store.observe(record.id).memory_revision,
        )
    assert refused.value.code == 'citation_target_unavailable'
    assert store.get(record.id).to_dict() == before
    assert store.database.event_count() == event_count
    changed = store.update_citations(
        record.id, citations_revision=citations_revision_for(record), remove=(reference,),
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
        store.update_citations(record.id, citations_revision=citations_revision_for(retired),
            remove=(retired.citations[0]['edge_id'],), memory_revision=store.observe(record.id).memory_revision,
        )

    assert refused.value.code == 'citation_source_unavailable'
    assert store.get(record.id).citations == retired.citations


def test_a_stale_token_naming_an_edge_it_never_removed_is_a_conflict(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    evidence = store.remember('measured evidence').record
    record = store.remember('a claim with evidence', citations=(CitationInput(evidence.id),)).record
    token = citations_revision_for(record)
    store.update_citations(record.id, citations_revision=token, remove=(record.citations[0]['edge_id'],),
        memory_revision=store.observe(record.id).memory_revision,
    )

    with pytest.raises(CitationRevisionConflict):
        store.update_citations(record.id, citations_revision=token, remove=('edge_' + 'f' * 16,),
            memory_revision=store.observe(record.id).memory_revision,
        )


def test_colliding_short_citation_ids_refuse_without_removing_either(tmp_path, monkeypatch):
    store = MemoryStore(_config(tmp_path))
    targets = [store.remember(text).record for text in ('First evidence.', 'Second evidence.')]
    edges = ['edge_' + 'a' * 16 + f'{number:048x}' for number in range(2)]
    by_target = dict(zip((target.id for target in targets), edges, strict=True))
    monkeypatch.setattr(citations, 'edge_identity', lambda *, target, **kwargs: by_target[target.id])
    record = store.remember('Supported by two facts.', citations=tuple(CitationInput(target.id) for target in targets)).record
    revision = citations_revision_for(record)
    before = record.to_dict(), store.database.event_count()

    with pytest.raises(CitationError) as ambiguous:
        store.update_citations(record.id, citations_revision=revision, remove=(edges[0][:21],),
            memory_revision=store.observe(record.id).memory_revision,
        )
    assert ambiguous.value.code == 'invalid_citation'
    assert all(edge in str(ambiguous.value) for edge in edges)
    assert (store.get(record.id).to_dict(), store.database.event_count()) == before

    changed = store.update_citations(record.id, citations_revision=revision, remove=(edges[1],),
        memory_revision=store.observe(record.id).memory_revision,
    )
    assert changed['removed'] == [edges[1]]
    assert [entry['edge_id'] for entry in store.get(record.id).citations] == [edges[0]]


@pytest.mark.parametrize('target_quote', [None, 'index was stale'])
def test_reciting_rechunked_corpus_refreshes_binding_and_replay_proof(tmp_path, target_quote) -> None:
    store = MemoryStore(_config(tmp_path))
    record = store.remember(
        'the deployment needs an index rebuild',
        citations=(CitationInput(PASSAGE, target_quote=target_quote),), corpus_resolver=_corpus(CORPUS),
    ).record
    token = citations_revision_for(record)
    edge = record.citations[0]['edge_id']
    # The file was re-indexed under a new passage id; a quoted citation's
    # section also gained words around the quote.
    new_id = corp_ref('rechunked-deploy-notes')
    words = f'New words first. {PASSAGE_WORDS}' if target_quote else PASSAGE_WORDS
    text = f'# Deploys\n\n{words}\n'
    refreshed = document_target(new_id, text, path='docs/deploy.md', near=words)
    request = (CitationInput(new_id, target_quote=target_quote),)
    resolver = _corpus({new_id: refreshed})
    result = store.update_citations(record.id, citations_revision=token, add=request, corpus_resolver=resolver,
        memory_revision=store.observe(record.id).memory_revision,
    )
    assert result['added'] == [] and result['reasserted'] == [edge]
    current = store.get(record.id)
    entry = current.citations[0]
    assert entry['edge_id'] == edge and entry['target_id'] == new_id
    expected = locate_citation(
        outline_document(text, markdown=True), scope='ws-docs', path='docs/deploy.md',
        quote=target_quote, near=words,
    )
    assert entry['target_binding'] == expected.to_binding()
    assert entry['target_span'] == (list(expected.span) if target_quote else None)
    replayed, revision, consistent = reduce_citations(
        store.subject_events_for_record(record.id), incarnation_id=current.incarnation_id,
    )
    assert consistent and replayed == current.citations and revision == current.citations_revision
    assert store.update_citations(
        record.id, citations_revision=token, add=request, corpus_resolver=resolver,
        memory_revision=store.observe(record.id).memory_revision,
    )['outcome'] == 'already_applied'

    newer_id = corp_ref('rechunked-again-deploy-notes')
    with pytest.raises(CitationRevisionConflict):
        store.update_citations(
            record.id, citations_revision=token,
            add=(CitationInput(newer_id, target_quote=target_quote),),
            corpus_resolver=_corpus({newer_id: {**refreshed, 'id': newer_id}}),
            memory_revision=store.observe(record.id).memory_revision,
        )


def test_a_document_quote_keeps_the_files_spacing_so_retyping_it_renews_the_citation(tmp_path) -> None:
    store = MemoryStore(_config(tmp_path))
    words = 'The deploy failed because\nthe index was stale.'
    passages = _corpus({PASSAGE: document_target(PASSAGE, f'# Deploys\n\n{words}\n', path='docs/deploy.md', near=words)})
    record = store.remember('the deploy failed on a stale index', corpus_resolver=passages,
                            citations=(CitationInput(PASSAGE, target_quote='failed because the index'),)).record
    (entry,) = record.citations
    assert entry['target_quote'] == 'failed because\nthe index'
    result = store.update_citations(
        record.id, citations_revision=citations_revision_for(record), corpus_resolver=passages,
        memory_revision=store.observe(record.id).memory_revision,
        edit=((entry['edge_id'], CitationInput(PASSAGE, target_quote='failed  because the\nindex')),),
    )
    assert result['edited'] == [{'from': entry['edge_id'], 'to': entry['edge_id']}]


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


def test_a_stale_retry_is_proven_applied_only_while_nothing_moved_since(tmp_path) -> None:
    """A proof that names a superseded token would tell a retrying caller its
    change is in force and hand it a token the next write refuses."""
    store = MemoryStore(_config(tmp_path))
    evidence = store.remember('measured evidence').record
    record = store.remember('a claim').record
    token = citations_revision_for(record)
    added = store.update_citations(record.id, citations_revision=token, add=(CitationInput(evidence.id),),
        memory_revision=store.observe(record.id).memory_revision,
    )
    (edge,) = added['added']
    removed = store.update_citations(record.id, citations_revision=added['revision'], remove=(edge,),
        memory_revision=store.observe(record.id).memory_revision,
    )
    assert store.get(record.id).citations == []

    with pytest.raises(CitationRevisionConflict):
        store.update_citations(record.id, citations_revision=token, add=(CitationInput(evidence.id),),
            memory_revision=store.observe(record.id).memory_revision,
        )
    replay = store.update_citations(record.id, citations_revision=added['revision'], remove=(edge,),
        memory_revision=store.observe(record.id).memory_revision,
    )
    assert replay['outcome'] == 'already_applied' and replay['revision'] == removed['revision']
    assert replay['revision'] == citations_revision_for(store.get(record.id)), 'the proof names the current token'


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
        lambda meta: meta.__setitem__('removed', 'not-a-list'),
        lambda meta: meta.pop('reasserted'),
        lambda meta: meta['added'][0].__setitem__('target_id', record.id),
    ):
        broken = json.loads(json.dumps(payload))
        damage(broken['metadata'])
        with pytest.raises(ValueError):
            MemoryEvent.from_dict(broken)


def test_a_stale_token_conflicts_before_any_target_is_resolved(tmp_path) -> None:
    """The token is local; resolving a corpus target reads the index under the writer lock.

    A token that advanced nothing can never prove a lost response applied,
    so the cheap comparison decides first and a retry loop on a stale token
    never holds the canonical writer through repeated index reads.
    """
    store = MemoryStore(_config(tmp_path))
    record = store.remember('deploys must rebuild the index first').record
    looked_up: list[str] = []

    def resolver(ref):
        looked_up.append(ref)
        return CORPUS.get(ref)

    with pytest.raises(CitationRevisionConflict):
        store.update_citations(record.id, add=(CitationInput(PASSAGE),), citations_revision='0' * 32,
                               corpus_resolver=resolver,
            memory_revision=store.observe(record.id).memory_revision,
        )
    assert looked_up == [], 'a stale token refuses before the corpus index is read'

    with pytest.raises(CitationError, match='at least one addition, removal or edit'):
        store.update_citations(record.id, citations_revision='0' * 32, corpus_resolver=resolver,
            memory_revision=store.observe(record.id).memory_revision,
        )

    revision = store.update_citations(record.id, add=(CitationInput(PASSAGE),),
                                      citations_revision=citations_revision_for(record),
                                      corpus_resolver=resolver,
        memory_revision=store.observe(record.id).memory_revision,
    )['revision']
    assert looked_up == [PASSAGE] and revision != citations_revision_for(record)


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
