"""Walks over the real graph: indexed documents and canonical memory read together per page."""

from __future__ import annotations

import dataclasses
import hashlib
from contextlib import closing, contextmanager

import pytest

from daecore.documents.identity import document_id, heading_id
from daecore.documents.outline import outline_document
from daecore.memory import index_projection
from daecore.memory.annotation_writes import annotate_record, edit_annotation
from daecore.memory.consent import consent_state
from daecore.memory.correction import merge_records, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.mirrored_documents import publish_imported_files
from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
)
from daecore.memory.policy import consented_source_ids, indexed_memory_selection
from daecore.memory.records.citations import CitationInput
from daecore.memory.records.coordinates import Origin
from daecore.memory.store import MemoryStore
from daecore.server.reads.continuations import ContinuationCache, CursorRestart
from daecore.server.reads.link_graph import IndexGraph
from daecore.server.reads.link_walks import (
    PAGE_LIMITS,
    PageLimits,
    Reached,
    WalkRequest,
    WalkRootError,
    walk_page,
)
from daecore.storage.index import chunk_projection, connections, model_policy
from daecore.storage.index.document_writers import IndexedDocument, delete_document, write_document
from tests._helpers.annotations import make_annotation
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.document_targets import document_target
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.memory_store import store_config
from tests._helpers.native_import import _config, _grant_consent, _wire_home
from tests._helpers.records import make_record, source_id_fixture
from tests._helpers.serving_index import create_index, index_memory_snapshot

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

WS, OTHER = 'ws-a', 'ws-b'
ROOTS = {WS: 'C:/work/a', OTHER: 'C:/work/b'}
GUIDE = (
    '# Guide\n\nIntro text.\n\n## Install\n\nRun the installer twice. See [deploy](deploy.md#rollback).\n\n'
    '## Usage\n\nUse it daily, as `docs/notes.md` says.\n'
)
DEPLOY = '# Deploy\n\nRebuild the index before every deploy.\n\n## Rollback\n\nRestore the last generation. Back to [guide](guide.md).\n'
NOTES = '# Notes\n\nSee [missing](gone.md).\n'
CORPUS = {'docs/guide.md': GUIDE, 'docs/deploy.md': DEPLOY, 'docs/notes.md': NOTES}
QUOTE = 'Run the installer twice.'
DIMENSIONS = model_policy.infer_embed_dim(model_policy.EMBED_MODEL)
# The import source of the imported memories these tests hide or show.
SOURCE = 'imported:codex'
ADMITTED = {SOURCE: {'enabled': True, 'source_id': source_id_fixture(SOURCE)}}


def _doc(path, *heading, workspace=WS):
    return heading_id(workspace, path, heading, 0) if heading else document_id(workspace, path)


def _resolve(reference):
    """Served workspace files and headings, by their ``doc_`` handles."""
    for path, text in CORPUS.items():
        outline = outline_document(text, markdown=True)
        for entry in outline.entries:
            if reference == _doc(path, *entry.path):
                return document_target(reference, text, scope=WS, path=path, entry=entry.ordinal)
    return None


def _cite(target, quote=None):
    return CitationInput(target, target_quote=quote)


def _write(conn, path, text, *, workspace=WS):
    write_document(conn, IndexedDocument(
        workspace_id=workspace, source_path=path, corpus_state='live',
        input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
    ))
    conn.commit()


@pytest.fixture
def store(tmp_path):
    value = MemoryStore(store_config(tmp_path / 'store'), encryption_key=b'G' * 32)
    try:
        yield value
    finally:
        value.close()


@pytest.fixture
def world(tmp_path, store):
    """The corpus, and memories citing and linking it in every way a walk follows."""
    remember = lambda content, *cited: store.remember(content, citations=cited, corpus_resolver=_resolve).record  # noqa: E731
    memories = {
        'first': remember('Installs run twice; see [usage](docs/guide.md#usage).',
                          _cite(_doc('docs/guide.md'), QUOTE), _cite(_doc('docs/deploy.md'), 'Restore the last generation.')),
        'same_words': remember('The installer really runs twice.', _cite(_doc('docs/guide.md'), QUOTE)),
        'same_section': remember('Installing is covered.', _cite(_doc('docs/guide.md', 'Guide', 'Install'), 'installer twice')),
        'gone': remember('Deploys rebuild first.', _cite(_doc('docs/deploy.md'), 'Rebuild the index before every deploy.')),
    }
    memories['citer'] = remember('The install memory is right.', _cite(memories['first'].id))
    path = tmp_path / 'index.db'
    create_index(path)
    conn = connections.open_db(path)
    for source, text in CORPUS.items():
        _write(conn, source, text)
    for record in store.list_records():
        index_projection.project_record(conn, record, [0.25] * DIMENSIONS)
    conn.commit()
    # The quoted words of one citation leave their file.
    _write(conn, 'docs/deploy.md', DEPLOY.replace('Rebuild the index before every deploy.', 'Rebuild first.'))
    with closing(conn):
        yield conn, {name: store.get(record.id) for name, record in memories.items()}


def _walk(conn, store, root, *, consent=None, workspaces=(WS,), limits=PAGE_LIMITS, max_depth=1, **options):
    """Every page of one walk; ``consent`` admits imported memory, none by default."""
    consent = consent or {}
    scopes = (*workspaces, *consented_source_ids(consent))
    request = WalkRequest(root, workspaces=tuple(workspaces), max_depth=max_depth, **options)

    @contextmanager
    def open_graph():
        with index_memory_snapshot(conn, store) as (index, snapshot):
            yield IndexGraph(
                conn=index, store=snapshot, request=request, roots=ROOTS, scopes=scopes, consent=consent,
                memory_selection=indexed_memory_selection(consent, current=True),
            )

    cache, cursor, pages = ContinuationCache(), None, []
    for _ in range(50):
        page = walk_page(
            request, cursor=cursor, cache=cache, epoch='e', generation='g', limits=limits,
            open_graph=open_graph,
        )
        pages.append(page)
        cursor = page.cursor
        if cursor is None:
            return pages
    pytest.fail('the walk never finished')


def test_unprojected_retirements_do_not_consume_incoming_link_pages(world, store):
    conn, _memories = world
    limits = dataclasses.replace(PAGE_LIMITS, examined=8)
    before = _shown(_walk(conn, store, 'docs/guide.md', direction='in', limits=limits))
    for number in range(12):
        record = store.remember(f'Obsolete note {number}: [guide](docs/guide.md).').record
        index_projection.project_record(conn, record, [0.25] * DIMENSIONS)
        conn.commit()
        supersede_record(store, record.id, CorrectionRequest(
            reason='No longer applies.', expected_revisions=reviewed_revisions(store, record.id),
        ))
    after = _shown(_walk(conn, store, 'docs/guide.md', direction='in', limits=limits))
    assert after == before


def _items(pages):
    return {item.item: item for page in pages for item in page.items}


def _shown(pages):
    """What a reader receives: every page's items, counts, status and whether it continues."""
    return [
        ([item.presentation for item in page.items], dict(page.skipped), page.status, page.cursor is not None)
        for page in pages
    ]


def _imported_linker(store, content):
    """An imported memory whose note links the guide: visible only to a
    reader whose consent admits its source."""
    record = make_record(content, origin=Origin.IMPORTED)
    noted = dataclasses.replace(
        record, metadata={**record.metadata, 'annotations': [make_annotation('See the [guide](docs/guide.md).')]},
    )
    set_exact_record_state(store, [noted])
    return store.get(noted.id)


def _skipped(pages):
    counts = {}
    for page in pages:
        for reason, count in page.skipped.items():
            counts[reason] = counts.get(reason, 0) + count
    return counts


def test_a_memory_follows_direct_links_then_reaches_co_citers_at_depth_two(world, store):
    conn, memories = world
    first = memories['first']
    pages = _walk(conn, store, first.id)
    items = _items(pages)
    install, usage, deploy = (_doc('docs/guide.md', 'Guide', 'Install'),
                             _doc('docs/guide.md', 'Guide', 'Usage'), _doc('docs/deploy.md', 'Deploy', 'Rollback'))
    assert set(items) == {first.id, install, deploy, usage, memories['citer'].id}
    assert items[install].presentation['content'].startswith(QUOTE)
    assert items[install].presentation['section_path'] == ['Guide', 'Install']
    assert items[install].presentation['source_path'] == 'docs/guide.md'
    rows = [row for page in pages for row in page.links]
    assert (first.id, 'points_to', usage) in rows
    assert (memories['citer'].id, 'cites', first.id) in rows
    deeper = _items(_walk(conn, store, first.id, max_depth=2, kinds=('cites',)))
    assert all(deeper[memories[name].id].depth == 2 for name in ('same_words', 'same_section'))
    assert pages[-1].status == 'complete'


def test_gone_words_in_a_held_file_keep_the_link_and_report_attention(world, store):
    conn, memories = world
    pages = _walk(conn, store, memories['gone'].id, direction='out')
    assert set(_items(pages)) == {memories['gone'].id, _doc('docs/deploy.md')}
    assert _skipped(pages) == {}
    assert [problem['status'] for page in pages for problem in page.attention] == ['gone']


def test_retirement_keeps_the_owned_citation_link_with_the_same_gone_status_in_both_directions(world, store):
    conn, memories = world
    target, citer = memories['first'].id, memories['citer'].id
    supersede_record(store, target, CorrectionRequest(reason='No longer applies.', expected_revisions=reviewed_revisions(store, target)))
    for root, direction in ((target, 'in'), (citer, 'out')):
        pages = _walk(conn, store, root, direction=direction, kinds=('cites',))
        assert set(_items(pages)) == {target, citer}
        assert [row for page in pages for row in page.links] == [(citer, 'cites', target, {'status': 'gone'})]
        assert _skipped(pages) == {}


def test_history_labels_each_correction_even_when_the_winner_already_existed(world, store):
    conn, _memories = world
    winner = store.remember('The consolidated account already exists.').record
    merged = [store.remember(f'Fragment {number} of the old account.').record for number in range(2)]
    replaced = store.remember('A separate mistaken account.').record
    merge_records(store, [record.id for record in merged], CorrectionRequest(
        reason='Combine these fragments.',
        expected_revisions=reviewed_revisions(store, [record.id for record in merged], winner=winner),
    ), replacement=Replacement(winner),
    )
    supersede_record(store, replaced.id, CorrectionRequest(
        reason='Use the existing account.',
        expected_revisions=reviewed_revisions(store, replaced.id, winner=winner),
    ), replacement=Replacement(winner),
    )
    expected = {record.id: 'merge' for record in merged} | {replaced.id: 'replace'}
    assert set(_items(_walk(conn, store, winner.id, direction='out', kinds=('cites', 'points_to', 'mentions')))) == {winner.id}
    pages = _walk(conn, store, winner.id, direction='out', kinds=('replaces',), limits=PageLimits(examined=1))
    incoming = _items(pages)
    assert set(incoming) == {winner.id, *expected}
    assert {row for page in pages for row in page.links} == {(winner.id, 'replaces', prior) for prior in expected}
    with index_memory_snapshot(conn, store) as (index, snapshot):
        graph = _graph(index, snapshot, WalkRequest(winner.id, workspaces=(WS,), kinds=('replaces',)))
        expanded = graph.expand(winner.id, 'memory', 'replaced_out', None, examine=10)
        assert {step.link.target: step.link.detail['correction'] for step in expanded.steps} == expected
    for predecessor in expected:
        outgoing = _walk(conn, store, predecessor, direction='in', kinds=('replaces',))
        assert set(_items(outgoing)) == {predecessor, winner.id}
        assert [row for page in outgoing for row in page.links] == [(winner.id, 'replaces', predecessor)]


def test_history_walk_preserves_an_erased_intermediates_route_without_inventing_a_correction(world, store):
    conn, _memories = world
    a, b, c = [store.remember(text).record for text in ('Route starts here.', 'Removed intermediate.', 'Surviving successor.')]
    for prior, winner in ((a, b), (b, c)):
        supersede_record(store, prior.id, CorrectionRequest(
            reason='Configuration changed.',
            expected_revisions=reviewed_revisions(store, prior.id, winner=winner),
        ), replacement=Replacement(winner))
    store.database.commit_erasure({b.id: b.incarnation_id}, erasure_generation=0)
    for root, direction in ((a.id, 'in'), (c.id, 'out')):
        pages = _walk(conn, store, root, direction=direction, kinds=('replaces',))
        items = _items(pages)
        assert set(items) == {a.id, c.id}
        assert [row for page in pages for row in page.links] == [(c.id, 'replaces', a.id, {'route': True})]


def test_an_unavailable_successor_hint_never_links_a_later_save_with_identical_wording(world, store):
    from daecore.memory.records.succession import SuccessionEndpoint
    from tests._helpers.records import commit_test_records

    conn, _memories = world
    old = make_record('Wording saved in another incarnation.')
    now = store.remember(old.content).record
    a = make_record('A retained historical route.', successor=old)
    a.succession = SuccessionEndpoint('unavailable', old.id, old.incarnation_id)
    commit_test_records(store.database, [a])
    assert store.database.replaced_memories(now.id) == ()
    for root, direction in ((a.id, 'in'), (now.id, 'out')):
        assert set(_items(_walk(conn, store, root, direction=direction, kinds=('replaces',)))) == {root}


def test_a_readoption_link_is_distinct_from_the_original_retirement(world, store):
    from daecore.memory.correction_state import review_retirement
    from daecore.memory.records.remember import ReadoptionIntent

    conn, _memories = world
    a, b = [store.remember(text).record for text in ('Original policy.', 'Later policy.')]
    supersede_record(store, a.id, CorrectionRequest(
        reason='Use the later policy.', expected_revisions=reviewed_revisions(store, a.id, winner=b),
    ), replacement=Replacement(b))
    supersede_record(store, b.id, CorrectionRequest(
        reason='Neither policy applies now.', expected_revisions=reviewed_revisions(store, b.id),
    ))
    review = review_retirement(store.database, a.id)
    store.remember(a.content, readopt=ReadoptionIntent(review.token, 'The original policy applies again.'))
    for root, direction in ((b.id, 'in'), (a.id, 'out')):
        pages = _walk(conn, store, root, direction=direction, kinds=('replaces',))
        items = _items(pages)
        assert set(items) == {a.id, b.id}
        assert [row for page in pages for row in page.links] == [(a.id, 'replaces', b.id, {'route': True})]


def test_a_file_reaches_what_cites_it_and_its_links_both_ways_counting_the_rest(world, store):
    conn, memories = world
    guide = _doc('docs/guide.md')
    items = _items(pages := _walk(conn, store, guide, kinds=('cites', 'points_to')))
    assert set(items) == {
        guide, _doc('docs/deploy.md', 'Deploy', 'Rollback'), memories['first'].id, memories['same_words'].id,
        memories['same_section'].id, _doc('docs/deploy.md'),
    }
    # The memory's link lands on a heading the file holds; the file reached it already as a citer.
    assert _skipped(pages) == {}
    mentioned = _items(_walk(conn, store, guide, kinds=('cites', 'points_to', 'mentions')))
    assert _doc('docs/notes.md') in mentioned
    unresolved = _walk(conn, store, _doc('docs/notes.md'), direction='out')
    assert _skipped(unresolved) == {'unresolved': 1}


def test_a_heading_holds_only_what_lands_under_it(world, store):
    conn, memories = world
    install = _doc('docs/guide.md', 'Guide', 'Install')
    items = _items(_walk(conn, store, install))
    assert set(items) == {
        install, _doc('docs/deploy.md', 'Deploy', 'Rollback'), memories['first'].id,
        memories['same_words'].id, memories['same_section'].id,
    }
    usage = _items(_walk(conn, store, _doc('docs/guide.md', 'Guide', 'Usage'), direction='in'))
    assert set(usage) == {_doc('docs/guide.md', 'Guide', 'Usage'), memories['first'].id}


def test_depth_alone_controls_continuation_through_a_cited_document(world, store):
    conn, memories = world
    rollback = _doc('docs/deploy.md', 'Deploy', 'Rollback')
    leaf = _items(_walk(conn, store, memories['same_section'].id, max_depth=1, direction='out'))
    assert rollback not in leaf
    followed = _items(_walk(
        conn, store, memories['same_section'].id, max_depth=2, direction='out',
    ))
    assert rollback in followed and followed[rollback].depth == 2


def test_structure_adds_exact_contains_links_without_an_outline_preview(world, store):
    conn, _memories = world
    guide = _doc('docs/guide.md')
    pages = _walk(conn, store, guide, direction='out', kinds=('contains', 'next'))
    items = _items(pages)
    assert _doc('docs/guide.md', 'Guide') in items
    assert [row for page in pages for row in page.links] == [(guide, 'contains', _doc('docs/guide.md', 'Guide'))]
    assert all('outline' not in item.presentation for item in items.values())


@pytest.mark.parametrize('direction', ['out', 'in', 'both'])
def test_structure_walks_parents_and_adjacent_headings_in_file_order(world, store, direction):
    conn, _memories = world
    text = '# First\n\n## Nested\n\n### Deep\n\n# Last\n\n'
    _write(conn, 'tree.md', text)
    nested, first, deep, last = (
        _doc('tree.md', *parts) for parts in [('First', 'Nested'), ('First',), ('First', 'Nested', 'Deep'), ('Last',)]
    )
    # No structural relations leak into a default walk.
    assert set(_items(_walk(conn, store, nested, direction=direction))) == {nested}
    for root, incoming, outgoing in ((nested, {first}, {deep}), (deep, {nested}, {last}),
                                      (last, {deep, _doc('tree.md')}, set())):
        pages = _walk(conn, store, root, direction=direction, kinds=('contains', 'next'))
        items = _items(pages)
        neighbors = incoming if direction == 'in' else outgoing if direction == 'out' else incoming | outgoing
        assert set(items) == {root, *neighbors}
        edges = {(first, 'contains', nested), (nested, 'contains', deep), (_doc('tree.md'), 'contains', last),
                 (first, 'next', nested), (nested, 'next', deep), (deep, 'next', last)}
        expected = {edge for edge in edges if (edge[0] == root and direction in ('out', 'both'))
                    or (edge[2] == root and direction in ('in', 'both'))}
        assert {row for page in pages for row in page.links} == expected


@pytest.mark.parametrize('filename', ['plain.txt', 'records.json'])
def test_structure_does_not_invent_headings_for_text_or_record_files(world, store, filename):
    conn, _memories = world
    text = '# This is ordinary text\n\n## No heading hierarchy\n' if filename.endswith('.txt') else '{"value": 1}'
    write_document(conn, IndexedDocument(
        workspace_id=WS, source_path=filename, corpus_state='live',
        input_sha256=hashlib.sha256(text.encode()).hexdigest(),
        outline=outline_document(text, markdown=False) if filename.endswith('.txt') else None,
        record_units=(text,) if filename.endswith('.json') else None,
    ))
    conn.commit()
    doc_id = _doc(filename)
    items = _items(_walk(conn, store, doc_id, kinds=('contains', 'next'), direction='both', max_depth=3))
    assert set(items) == {doc_id}
    assert 'outline' not in items[doc_id].presentation and 'section_path' not in items[doc_id].presentation
    assert items[doc_id].presentation['content'] == text
    assert items[doc_id].presentation['source_path'] == filename


def test_a_record_file_passage_root_shows_that_passages_own_content(world, store):
    conn, _memories = world
    path = 'events.jsonl'
    write_document(conn, IndexedDocument(workspace_id=WS, source_path=path, corpus_state='live',
                                         input_sha256=hashlib.sha256(b'input records').hexdigest(), outline=None,
                                         record_units=tuple(f'Event {number}: exact stored content.' for number in range(2))))
    passages = []
    for number in range(2):
        body = f'Event {number}: exact stored content.'
        chunk = project_chunks([make_chunk('Events\n' + body, header_length=len('Events\n'),
                                           source_path=path, workspace_id=WS, chunk_index=number)])[0]
        rowid = chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[0.25] * DIMENSIONS, now_epoch=0)
        passage = conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0]
        passages.append((passage, body))
    conn.commit()
    for passage, body in passages:
        (shown,) = [item.presentation for item in _items(_walk(conn, store, passage)).values()]
        assert (shown['source_path'], shown['id'], shown['content']) == (path, passage, body)
        assert 'shortened' not in shown


def test_structural_neighbors_progress_with_one_link_per_page(world, store):
    conn, _memories = world
    _write(conn, 'steps.md', '# First\n\n## Nested\n\n# Last\n\n')
    root = _doc('steps.md', 'Last')
    request = WalkRequest(root, workspaces=(WS,), kinds=('contains', 'next'), direction='in', max_depth=1)
    cache = ContinuationCache()

    @contextmanager
    def open_graph():
        with index_memory_snapshot(conn, store) as (index, snapshot):
            yield IndexGraph(conn=index, store=snapshot, request=request, roots=ROOTS, scopes=(WS,), consent={},
                             memory_selection=indexed_memory_selection({}, current=True))

    cursor, reached = None, []
    for _ in range(8):
        page = walk_page(request, cursor=cursor, open_graph=open_graph, epoch='e', generation='g', cache=cache,
                         limits=PageLimits(examined=1, links=1))
        reached.extend(item.item for item in page.items)
        cursor = page.cursor
        if cursor is None:
            assert page.status == 'complete'
            break
    else:
        pytest.fail('structural navigation failed to advance under a one-link allowance')
    assert reached == [root, _doc('steps.md'), _doc('steps.md', 'First', 'Nested')]


def test_roots_by_path_heading_and_passage(world, store):
    conn, _memories = world
    graph = IndexGraph(
        conn=conn, store=store, request=WalkRequest('x', workspaces=(WS,)), roots=ROOTS, scopes=(WS,),
        consent={},
        memory_selection=indexed_memory_selection({}, current=True),
    )
    assert graph.root('docs/guide.md') == (_doc('docs/guide.md'), 'document')
    assert graph.root('docs/guide.md#install') == (_doc('docs/guide.md', 'Guide', 'Install'), 'document')
    with pytest.raises(WalkRootError) as missing:
        graph.root('docs/guide.md#nowhere')
    assert missing.value.code == 'not_found'
    chunk = project_chunks([make_chunk(
        'Use it daily, as `docs/notes.md` says.', workspace_id=WS, source_path='docs/guide.md', source='docs',
    )], source_name='docs')[0]
    chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[0.25] * DIMENSIONS, now_epoch=0)
    conn.commit()
    (passage,) = [str(row[0]) for row in conn.execute('SELECT id FROM chunks WHERE memory_id IS NULL')]
    # A passage keeps its own identity, even when another passage shares its heading.
    assert graph.root(passage) == (passage, 'document')
    _write(conn, 'docs/guide.md', GUIDE, workspace=OTHER)
    both = IndexGraph(
        conn=conn, store=store, request=WalkRequest('x', workspaces=(WS, OTHER)), roots=ROOTS,
        scopes=(WS, OTHER), consent={},
        memory_selection=indexed_memory_selection({}, current=True),
    )
    with pytest.raises(WalkRootError) as ambiguous:
        both.root('docs/guide.md')
    assert ambiguous.value.code == 'ambiguous_name'


def test_hidden_evidence_changes_nothing_a_page_shows_while_narrowing_or_withdrawing_removes(world, store):
    conn, memories = world
    guide = _doc('docs/guide.md')
    shown = _walk(conn, store, guide)
    # A memory the reader may not see, and a file of a workspace it did not select.
    hidden = _imported_linker(store, 'A hidden memory links the guide.')
    index_projection.project_record(conn, hidden, [0.25] * DIMENSIONS, consent=ADMITTED)
    conn.commit()
    _write(conn, 'docs/elsewhere.md', '# Elsewhere\n\nSee [guide](../../a/docs/guide.md).\n', workspace=OTHER)
    assert _shown(_walk(conn, store, guide)) == _shown(shown)
    assert hidden.id in _items(_walk(conn, store, guide, consent=ADMITTED))
    widened = _items(_walk(conn, store, guide, workspaces=(WS, OTHER)))
    assert _doc('docs/elsewhere.md', workspace=OTHER) in widened
    supersede_record(store, memories['same_words'].id, CorrectionRequest(
        reason='Withdrawn.', expected_revisions=reviewed_revisions(store, memories['same_words'].id),
    ),
    )
    assert memories['same_words'].id not in _items(_walk(conn, store, guide))


def test_hidden_candidates_cost_a_page_nothing(world, store):
    """More hidden linking memories and files than a page may examine leave
    every page, its status and its cursor exactly as they were."""
    conn, _memories = world
    guide = _doc('docs/guide.md')
    small = PageLimits(examined=8)
    before = _shown(_walk(conn, store, guide, direction='in', limits=small))
    for number in range(20):
        hidden = _imported_linker(store, f'Hidden memory {number} links the guide.')
        index_projection.project_record(conn, hidden, [0.25] * DIMENSIONS, consent=ADMITTED)
        _write(
            conn, f'docs/linking{number:02}.md', f'# Linking {number}\n\nSee [guide](../../a/docs/guide.md).\n',
            workspace=OTHER,
        )
    conn.commit()
    assert _shown(_walk(conn, store, guide, direction='in', limits=small)) == before
    # The same reader with the source admitted and the workspace selected reaches them.
    reached = _items(_walk(conn, store, guide, direction='in', consent=ADMITTED, workspaces=(WS, OTHER)))
    assert len([item for item in reached if item.startswith('imp_')]) == 20
    assert {_doc(f'docs/linking{number:02}.md', workspace=OTHER) for number in range(20)} <= set(reached)


def test_a_memory_whose_links_wait_for_the_index_counts_pending_both_ways(world, store):
    conn, memories = world
    record = memories['same_section']
    note = annotate_record(store, record.id, content='The [usage notes](docs/guide.md#usage) cover it.',
        expected_revisions=reviewed_revisions(store, record.id),
    )
    index_projection.project_record(conn, store.get(record.id), [0.25] * DIMENSIONS)
    conn.commit()
    usage = _doc('docs/guide.md', 'Guide', 'Usage')
    assert record.id in _items(_walk(conn, store, usage, direction='in'))
    # The note changes; the index has not caught up with it yet.
    edit_annotation(
        store, record.id, note_id=note['note_id'],
        content='The usage notes cover it.',
        expected_revisions=reviewed_revisions(store, record.id),
    )
    incoming = _walk(conn, store, usage, direction='in')
    assert record.id not in _items(incoming) and _skipped(incoming) == {'pending': 1}
    outgoing = _walk(conn, store, record.id, direction='out')
    assert _skipped(outgoing) == {'pending': 1}


def test_imported_local_annotation_links_follow_consent_and_current_revision(world, store, tmp_path, monkeypatch):
    conn, _memories = world
    home = _wire_home(monkeypatch, tmp_path)
    folder = home / '.codex' / 'memories'
    folder.mkdir(parents=True)
    (folder / 'MEMORY.md').write_text('# Imported\n\nLocal context.\n', encoding='utf-8')
    source = discover_native_memory_sources(home)[0]
    _grant_consent(source)
    record = make_record('Imported body links belong to the mirrored file.', origin=Origin.IMPORTED)
    consent = consent_state()
    source_id = consent[source.consent_key]['source_id']
    record = dataclasses.replace(record, metadata={
        **record.metadata, '_daecore_source_consent_key': source.consent_key, '_daecore_source_id': source_id,
    })
    set_exact_record_state(store, [record])
    hidden_revision = store.database.links_revision(())
    visible_revision = store.database.links_revision((source_id,))
    note = annotate_record(store, record.id, content='See [usage](docs/guide.md#usage).',
        expected_revisions=reviewed_revisions(store, record.id),
    )
    assert store.database.links_revision(()) == hidden_revision
    assert store.database.links_revision((source_id,)) > visible_revision
    record = store.get(record.id)
    index_projection.project_record(conn, record, [0.25] * DIMENSIONS, consent=consent)
    conn.commit()
    usage = _doc('docs/guide.md', 'Guide', 'Usage')
    assert usage in _items(_walk(conn, store, record.id, direction='out', consent=consent))
    assert record.id in _items(_walk(conn, store, usage, direction='in', consent=consent))
    assert record.id not in _items(_walk(conn, store, usage, direction='in'))
    other_source = {source.consent_key: {**consent[source.consent_key], 'source_id': 'src_' + '0' * 32}}
    assert record.id not in _items(_walk(conn, store, usage, direction='in', consent=other_source))
    with pytest.raises(WalkRootError):
        _walk(conn, store, record.id, direction='out', consent=other_source)
    edit_annotation(
        store, record.id, note_id=note['note_id'],
        content='No longer a link.',
        expected_revisions=reviewed_revisions(store, record.id),
    )
    outgoing = _walk(conn, store, record.id, direction='out', consent=consent)
    assert usage not in _items(outgoing) and _skipped(outgoing) == {'pending': 1}
    incoming = _walk(conn, store, usage, direction='in', consent=consent)
    assert record.id not in _items(incoming) and _skipped(incoming) == {'pending': 1}


def test_a_citation_of_a_duplicate_heading_lands_on_that_heading(tmp_path, store):
    text = '# Doc\n\n## Notes\n\nFirst notes body, about apples.\n\n## Notes\n\nSecond notes body, about pears.\n'
    first, second = (heading_id(WS, 'docs/dup.md', ('Doc', 'Notes'), number) for number in (0, 1))
    record = store.remember('Pears are covered.', citations=(_cite(second, 'notes body, about'),), corpus_resolver=lambda reference: (
        document_target(reference, text, scope=WS, path='docs/dup.md', entry=3) if reference == second else None
    )).record
    path = tmp_path / 'index.db'
    create_index(path)
    with closing(connections.open_db(path)) as conn:
        _write(conn, 'docs/dup.md', text)
        index_projection.project_record(conn, record, [0.25] * DIMENSIONS)
        conn.commit()
        cited = _items(_walk(conn, store, record.id, direction='out'))
        assert second in cited and first not in cited
        assert cited[second].presentation['content'] == 'Second notes body, about pears.\n'
        assert record.id in _items(_walk(conn, store, second, direction='in'))
        assert record.id not in _items(_walk(conn, store, first, direction='in'))


def test_a_deleted_file_is_no_longer_walked(world, store):
    conn, memories = world
    # The quoted words lie under the Rollback heading, where the citation lands.
    landed = _doc('docs/deploy.md', 'Deploy', 'Rollback')
    assert landed in _items(_walk(conn, store, memories['first'].id, direction='out'))
    delete_document(conn, WS, 'docs/deploy.md')
    conn.commit()
    items = _items(_walk(conn, store, memories['first'].id, direction='out'))
    assert landed not in items and _doc('docs/deploy.md') not in items


def test_document_link_expansion_reads_only_its_requested_page(world, store):
    conn, _memories = world
    _write(conn, 'docs/many.md', '# Many\n\n' + '\n'.join(f'[Link {n}](guide.md)' for n in range(1_000)))
    request = WalkRequest('docs/many.md', direction='out', workspaces=(WS,))
    with index_memory_snapshot(conn, store) as (index, snapshot):
        graph = IndexGraph(conn=index, store=snapshot, request=request, roots=ROOTS, scopes=(WS,), consent={},
                           memory_selection=indexed_memory_selection({}, current=True))
        item, kind = graph.root('docs/many.md')
        reads = []
        index.set_trace_callback(reads.append)
        first = graph.expand(item, kind, 'links_out', None, examine=8)
        second = graph.expand(item, kind, 'links_out', first.resume, examine=8)
        index.set_trace_callback(None)
    assert first.examined == second.examined == 8
    assert [step.link.detail['written'] for step in (*first.steps, *second.steps)] == [
        f'[Link {n}](guide.md)' for n in range(16)
    ]
    link_reads = [sql for sql in reads if 'from document_links' in sql.lower()]
    assert len(link_reads) == 2 and all('LIMIT 9' in sql for sql in link_reads)


RAW_NOTES = (
    '# Native Memory\n\n## First\nAlpha context, see [[memory_summary]] and [summary](memory_summary.md).\n\n'
    '## Second\nBeta context for the second section.\n'
)
SUMMARY_NOTES = '# Summary\n\nThe summary of everything, see [[MEMORY]].\n'


def test_imported_memory_files_are_walked_while_their_source_is_admitted(
    tmp_path, monkeypatch, offline_passage_geometry,
):
    home = _wire_home(monkeypatch, tmp_path)
    folder = home / '.codex' / 'memories'
    folder.mkdir(parents=True)
    (folder / 'MEMORY.md').write_bytes(RAW_NOTES.encode('utf-8'))
    (folder / 'memory_summary.md').write_bytes(SUMMARY_NOTES.encode('utf-8'))
    source = discover_native_memory_sources(home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    path = tmp_path / 'index.db'
    create_index(path)
    with closing(MemoryStore(cfg)) as native, closing(connections.open_db(path)) as conn:
        records = [record for record in native.list_records() if not record.is_owned]
        scope = records[0].metadata['_daecore_source_id']
        admitted = consent_state()
        for record in records:
            index_projection.project_record(conn, record, [0.25] * DIMENSIONS, consent=admitted)
        publish_imported_files(conn, native.database)
        conn.commit()
        raw, summary = document_id(scope, 'MEMORY.md'), document_id(scope, 'memory_summary.md')
        alpha = next(record.id for record in records if 'Alpha context' in record.content)
        assert summary in _items(_walk(conn, native, raw, consent=admitted, workspaces=(), direction='out'))
        assert raw in _items(_walk(conn, native, summary, consent=admitted, workspaces=(), direction='in'))
        # An imported memory follows the links its own passage of the file writes.
        assert summary in _items(_walk(conn, native, alpha, consent=admitted, workspaces=(), direction='out'))
        with pytest.raises(WalkRootError):
            _walk(conn, native, raw, workspaces=())


@pytest.mark.parametrize('budget', [1, 8])
def test_ordinary_citation_walks_resume_with_a_small_reading_budget(tmp_path, store, monkeypatch, budget):
    """One-candidate pages finish without reading citations beyond their allowance."""
    from daecore.storage.index.citation_reading import IndexCitationView

    memory = store.remember('Installs, usage and rollback all matter.', corpus_resolver=_resolve, citations=(
        _cite(_doc('docs/guide.md'), QUOTE), _cite(_doc('docs/guide.md'), 'Use it daily'),
        _cite(_doc('docs/deploy.md'), 'Restore the last generation.'),
    )).record
    peer = store.remember('Installation agrees.', corpus_resolver=_resolve,
                          citations=(_cite(_doc('docs/guide.md'), QUOTE),)).record
    path = tmp_path / 'index.db'
    create_index(path)
    readings = []
    read = IndexCitationView.read

    def counted(view, binding, **kwargs):
        readings.append(kwargs['edge_id'])
        return read(view, binding, **kwargs)

    monkeypatch.setattr(IndexCitationView, 'read', counted)
    with closing(connections.open_db(path)) as conn:
        for source, text in CORPUS.items():
            _write(conn, source, text)
        index_projection.project_record(conn, store.get(memory.id), [0.25] * DIMENSIONS)
        conn.commit()
        request = WalkRequest(memory.id, workspaces=(WS,), kinds=('cites',), max_depth=2)

        @contextmanager
        def open_graph():
            with index_memory_snapshot(conn, store) as (index, snapshot):
                yield _graph(index, snapshot, request)

        cursor, reached, cache = None, {}, ContinuationCache()
        for _page in range(64):
            readings.clear()
            page = walk_page(request, cursor=cursor, open_graph=open_graph, epoch='e', generation='g',
                             cache=cache, limits=PageLimits(examined=budget))
            assert len(readings) <= budget
            reached.update({item.item: item.depth for item in page.items})
            cursor = page.cursor
            if cursor is None:
                assert page.status == 'complete'
                break
        else:
            pytest.fail('ordinary citation pagination never completed')
    assert reached[peer.id] == 2


def _graph(index, snapshot, request):
    return IndexGraph(
        conn=index, store=snapshot, request=request, roots=ROOTS, scopes=(WS,), consent={},
        memory_selection=indexed_memory_selection({}, current=True),
    )


# A page consumes these in order, and the inspection view's cursor counts along them.
_OUT = ('cites_out', 'links_out')
_IN = ('cites_in', 'links_in')


@pytest.mark.parametrize(('item', 'kind', 'options', 'edges'), [
    ('mem_x', 'memory', {'direction': 'out'}, (*_OUT, 'replaced_out')),
    ('mem_x', 'memory', {'direction': 'out', 'kinds': ('cites',)}, ('cites_out',)),
    ('imp_x', 'memory', {'direction': 'out'}, (*_OUT, 'passage_links_out', 'replaced_out')),
    ('mem_x', 'memory', {'direction': 'in'}, (*_IN, 'replaced_in')),
    ('mem_x', 'memory', {'direction': 'in', 'kinds': ('mentions',)}, ('links_in',)),
    ('mem_x', 'memory', {'direction': 'both'}, (*_OUT, 'replaced_out', *_IN, 'replaced_in')),
    ('imp_x', 'memory', {'direction': 'both'},
     (*_OUT, 'passage_links_out', 'replaced_out', *_IN, 'replaced_in')),
    ('doc_x', 'document', {'direction': 'out'}, ('links_out',)),
    ('doc_x', 'document', {'direction': 'in'}, _IN),
    ('doc_x', 'document', {'direction': 'both'}, ('links_out', *_IN)),
    ('doc_x', 'document', {'direction': 'both', 'kinds': ('contains', 'next')}, ('structure', 'contains')),
    ('corp_x', 'document', {'direction': 'both', 'kinds': ('contains', 'next')}, ('structure',)),
])
def test_each_kind_of_item_follows_its_edges_in_one_order(world, store, item, kind, options, edges):
    conn, _memories = world
    with index_memory_snapshot(conn, store) as (index, snapshot):
        graph = _graph(index, snapshot, WalkRequest('docs/guide.md', workspaces=(WS,), **options))
        assert graph.phases(item, kind) == edges


def test_ordinary_two_step_citations_preserve_changed_support(world, store):
    conn, memories = world
    _write(conn, 'docs/guide.md', GUIDE.replace(QUOTE, f'{QUOTE} Then reboot.'))
    pages = _walk(conn, store, memories['first'].id, max_depth=2, kinds=('cites',))
    source, peer = memories['first'].id, memories['same_words'].id
    install = _doc('docs/guide.md', 'Guide', 'Install')
    links = [row for page in pages for row in page.links if row[0] in (source, peer) and row[2] == install]
    assert len(links) == 2 and all(row[3]['status'] == 'changed' for row in links)
    assert _items(pages)[peer].depth == 2






@pytest.mark.parametrize('withdrawal', ['retire', 'hold', 'erase'])
def test_continuation_never_uses_an_unavailable_earlier_step_as_evidence(tmp_path, store, withdrawal):
    leaf = store.remember('The last step.').record
    middle = store.remember('The next step.', citations=(CitationInput(leaf.id),)).record
    withdrawn = store.remember('A step that will become unavailable.', citations=(CitationInput(middle.id),)).record
    root = store.remember('The starting evidence.', citations=(CitationInput(withdrawn.id),)).record
    path = tmp_path / 'index.db'
    create_index(path)
    request = WalkRequest(root.id, workspaces=(WS,), direction='out', max_depth=3)
    cache = ContinuationCache()
    with closing(connections.open_db(path)) as conn:
        @contextmanager
        def open_graph():
            with index_memory_snapshot(conn, store) as (index, snapshot):
                yield IndexGraph(conn=index, store=snapshot, request=request, roots=ROOTS, scopes=(WS,), consent={},
                                 memory_selection=indexed_memory_selection({}, current=True))

        first = walk_page(request, cursor=None, open_graph=open_graph, epoch='e', generation='g',
                          cache=cache, limits=PageLimits(items=3))
        assert [item.item for item in first.items] == [root.id, withdrawn.id, middle.id]
        assert first.cursor
        if withdrawal == 'retire':
            supersede_record(store, withdrawn.id, CorrectionRequest(
                reason='This step is no longer evidence.',
                expected_revisions=reviewed_revisions(store, withdrawn.id),
            ),
            )
        elif withdrawal == 'hold':
            from daecore.memory.canonical.record_holds import PayloadFailure, create_hold

            canonical = store.database._connection()
            payload = canonical.execute('SELECT payload FROM records WHERE id=?', (withdrawn.id,)).fetchone()[0]
            create_hold(canonical, record_id=withdrawn.id, raw_payload=payload,
                        failure=PayloadFailure('payload_schema_invalid', withdrawn.schema_version),
                        current_runtime_identity='test-held')
            canonical.commit()
        else:
            with store._locked():
                store.database.commit_erasure({withdrawn.id: withdrawn.incarnation_id})
        if withdrawal == 'retire':
            # Retirement retains visible text. A live continuation may finish
            # what it reached before retirement and reports changed links.
            continued = walk_page(request, cursor=first.cursor, open_graph=open_graph,
                                  epoch='e', generation='g', cache=cache)
            assert [item.item for item in continued.items] == [leaf.id]
            assert continued.links_changed and continued.status == 'complete'
            return
        with pytest.raises(CursorRestart) as restart:
            walk_page(request, cursor=first.cursor, open_graph=open_graph, epoch='e', generation='g', cache=cache)
        assert restart.value.code == 'path_changed'
        # The invalid cursor is discarded; restoring an older state cannot
        # make this partially visited walk appear complete.
        with pytest.raises(CursorRestart) as expired:
            walk_page(request, cursor=first.cursor, open_graph=open_graph, epoch='e', generation='g', cache=cache)
        assert expired.value.code == 'cursor_expired'


def test_an_imported_memory_follows_only_the_links_inside_its_own_passage(
    tmp_path, monkeypatch, offline_passage_geometry,
):
    """A section long enough to be two memories gives each the links of its own words."""
    filler = 'These words fill out one paragraph of the notes. ' * 60
    home = _wire_home(monkeypatch, tmp_path)
    folder = home / '.codex' / 'memories'
    folder.mkdir(parents=True)
    notes = (
        '# Native Memory\n\n## First\n'
        f'Alpha opens, see [summary](memory_summary.md). {filler}\n\n'
        f'Beta follows, see [its heading](memory_summary.md#summary). {filler}\n'
    )
    (folder / 'MEMORY.md').write_bytes(notes.encode('utf-8'))
    (folder / 'memory_summary.md').write_bytes(SUMMARY_NOTES.encode('utf-8'))
    source = discover_native_memory_sources(home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    path = tmp_path / 'index.db'
    create_index(path)
    with closing(MemoryStore(cfg)) as native, closing(connections.open_db(path)) as conn:
        records = [record for record in native.list_records() if not record.is_owned]
        scope = records[0].metadata['_daecore_source_id']
        admitted = consent_state()
        for record in records:
            index_projection.project_record(conn, record, [0.25] * DIMENSIONS, consent=admitted)
        publish_imported_files(conn, native.database)
        conn.commit()
        alpha = next(record.id for record in records if 'Alpha opens' in record.content)
        beta = next(record.id for record in records if 'Beta follows' in record.content)
        assert alpha != beta
        summary = document_id(scope, 'memory_summary.md')
        heading = heading_id(scope, 'memory_summary.md', ('Summary',), 0)

        def reached(memory):
            return _items(_walk(conn, native, memory, consent=admitted, workspaces=(), direction='out'))

        assert summary in reached(alpha) and heading not in reached(alpha)
        assert heading in reached(beta) and summary not in reached(beta)


def test_an_imported_memory_follows_its_own_links_where_the_file_repeats_its_words(
    tmp_path, monkeypatch, offline_passage_geometry,
):
    """Two memories with the same words each follow the links written in their own place of the file."""
    home = _wire_home(monkeypatch, tmp_path)
    folder = home / '.codex' / 'memories'
    folder.mkdir(parents=True)
    words = 'Run the checks, see [summary](memory_summary.md).'
    (folder / 'MEMORY.md').write_bytes(f'# Notes\n\n## Deploys\n\n{words}\n\n## Releases\n\n{words}\n'.encode())
    (folder / 'memory_summary.md').write_bytes(SUMMARY_NOTES.encode('utf-8'))
    source = discover_native_memory_sources(home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    path = tmp_path / 'index.db'
    create_index(path)
    with closing(MemoryStore(cfg)) as native, closing(connections.open_db(path)) as conn:
        records = [record for record in native.list_records() if not record.is_owned]
        admitted = consent_state()
        for record in records:
            index_projection.project_record(conn, record, [0.25] * DIMENSIONS, consent=admitted)
        publish_imported_files(conn, native.database)
        conn.commit()
        summary = document_id(records[0].metadata['_daecore_source_id'], 'memory_summary.md')
        placed = [record.id for record in records if words in record.content]
        assert len(placed) == 2
        for memory in placed:
            assert summary in _items(_walk(conn, native, memory, consent=admitted, workspaces=(), direction='out'))


def test_an_imported_memory_does_not_follow_a_link_its_passage_only_starts(
    tmp_path, monkeypatch, offline_passage_geometry,
):
    """A line too long for one memory is cut between words; a link whose words span the cut belongs to neither
    memory, so the first one does not follow it."""
    home = _wire_home(monkeypatch, tmp_path)
    folder = home / '.codex' / 'memories'
    folder.mkdir(parents=True)
    words = ['abcdefghijklmnopqrstuv'] * 600
    # The link takes the place of the two words either side of the cut, with its space where theirs was.
    words[253:255] = ['[abcdefghijklmnopqrstu', 'uv](memory_summary.md)']
    text = f'# Notes\n\n## Long\n\n{" ".join(words)}\n'
    (folder / 'MEMORY.md').write_bytes(text.encode())
    (folder / 'memory_summary.md').write_bytes(SUMMARY_NOTES.encode('utf-8'))
    source = discover_native_memory_sources(home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    path = tmp_path / 'index.db'
    create_index(path)
    with closing(MemoryStore(cfg)) as native, closing(connections.open_db(path)) as conn:
        records = [record for record in native.list_records() if not record.is_owned]
        admitted = consent_state()
        for record in records:
            index_projection.project_record(conn, record, [0.25] * DIMENSIONS, consent=admitted)
        publish_imported_files(conn, native.database)
        conn.commit()
        (key,) = [key for key in native.database.imported_file_keys() if key[1] == 'MEMORY.md']
        first = native.database.read_imported_file(*key).members[0]
        link = text.encode().index(b'[abcdefghijklmnopqrstu')
        assert link < first.words_end < link + len('[abcdefghijklmnopqrstu uv](memory_summary.md)')
        summary = document_id(records[0].metadata['_daecore_source_id'], 'memory_summary.md')
        reached = _items(_walk(conn, native, first.record_id, consent=admitted, workspaces=(), direction='out'))
        assert summary not in reached


def test_structural_pages_read_only_the_requested_headings(tmp_path, store):
    store.list_events()
    path = tmp_path / 'index.db'
    create_index(path)
    text = ''.join(f'# Section {number}\n\nEvidence {number}.\n\n' for number in range(1000))
    request = WalkRequest(_doc('large.md'), workspaces=(WS,), kinds=('contains', 'next'))
    with closing(connections.open_db(path)) as conn:
        _write(conn, 'large.md', text)
        with index_memory_snapshot(conn, store) as (index, snapshot):
            graph = IndexGraph(conn=index, store=snapshot, request=request, roots=ROOTS, scopes=(WS,), consent={},
                               memory_selection=indexed_memory_selection({}, current=True))
            root, kind = graph.root(request.root)
            reads = []
            index.set_trace_callback(reads.append)
            first = graph.expand(root, kind, 'contains', None, examine=8)
            second = graph.expand(root, kind, 'contains', first.resume, examine=8)
            index.set_trace_callback(None)
    assert first.examined == second.examined == 8
    assert [step.reaches for step in first.steps + second.steps] == [_doc('large.md', f'Section {n}') for n in range(16)]
    outlines = [sql for sql in reads if 'FROM document_outline' in sql]
    assert len(outlines) == 2 and all('LIMIT 9' in sql for sql in outlines), outlines


def test_written_memory_links_are_read_within_the_page_allowance(world, store):
    conn, _memories = world
    record = store.remember(' '.join(f'[{n}](docs/guide.md)' for n in range(64))).record
    index_projection.project_record(conn, record, [0.25] * DIMENSIONS)
    conn.commit()
    request = WalkRequest(record.id, workspaces=(WS,), direction='out')
    with index_memory_snapshot(conn, store) as (index, snapshot):
        graph = IndexGraph(conn=index, store=snapshot, request=request, roots=ROOTS, scopes=(WS,), consent={},
                           memory_selection=indexed_memory_selection({}, current=True))
        reads = []
        index.set_trace_callback(reads.append)
        first = graph.expand(record.id, 'memory', 'links_out', None, examine=8)
        second = graph.expand(record.id, 'memory', 'links_out', first.resume, examine=8)
        index.set_trace_callback(None)
    assert first.examined == second.examined == 8
    assert [step.link.detail['written'] for step in first.steps + second.steps] == [f'[{n}](docs/guide.md)' for n in range(16)]
    loaded = [sql for sql in reads if 'FROM memory_links' in sql]
    assert len(loaded) == 2 and all('LIMIT 9' in sql for sql in loaded), loaded


def test_map_preview_does_not_hydrate_or_count_a_large_outline(tmp_path, store):
    store.list_events()
    path = tmp_path / 'index.db'
    create_index(path)
    text = ''.join(f'# Section {number}\n\nEvidence {number}.\n\n' for number in range(1000))
    request = WalkRequest(_doc('large.md'), workspaces=(WS,), kinds=('contains', 'next'))
    with closing(connections.open_db(path)) as conn:
        _write(conn, 'large.md', text)
        with index_memory_snapshot(conn, store) as (index, snapshot):
            graph = IndexGraph(conn=index, store=snapshot, request=request, roots=ROOTS, scopes=(WS,), consent={},
                               memory_selection=indexed_memory_selection({}, current=True))
            root, kind = graph.root(request.root)
            reads = []
            index.set_trace_callback(reads.append)
            shown = graph.present(Reached(root, kind, 0, (root,)))
            index.set_trace_callback(None)
    assert shown['content'].startswith('# Section 0\n\nEvidence 0.')
    assert 100 <= len(shown['content']) <= 128
    assert shown['shortened'] is True and 'outline' not in shown
    outlines = [sql for sql in reads if 'FROM document_outline' in sql]
    assert outlines == []


@pytest.mark.parametrize(('body', 'compact', 'longer'), [
    ('🙂' * 600, '🙂' * 128, '🙂' * 512),
    ('é' * 599 + '🙂' * 400, 'é' * 128, 'é' * 512),
    # No word ends near the bound, so the long run shows in part rather than being dropped.
    ('é' * 300 + ' ' + '🙂' * 300, 'é' * 128, 'é' * 300 + ' ' + '🙂' * 211),
    ('é🙂 exact words', 'é🙂 exact words', 'é🙂 exact words'),
])
@pytest.mark.parametrize('include', [(), ('excerpts',)])
def test_document_previews_keep_unicode_and_truncation_after_leading_blank_lines(world, store, body, compact, longer, include):
    conn, _memories = world
    text = '\n' * 3000 + body
    write_document(conn, IndexedDocument(
        workspace_id=WS, source_path='unicode.txt', corpus_state='live',
        input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=False),
    ))
    conn.commit()
    root = _doc('unicode.txt')
    shown = _items(_walk(conn, store, root, include=include))[root].presentation
    expected = longer if include else compact
    assert shown['content'] == expected
    assert shown.get('shortened', False) is (len(body) > len(expected))


def test_retirement_between_pages_removes_already_scheduled_nonreplacement_expansions(world, store):
    conn, _memories = world
    leaf = store.remember('An unrelated leaf.').record
    middle = store.remember('An account that will be retired.', citations=(CitationInput(leaf.id),)).record
    root = store.remember('The starting account.', citations=(CitationInput(middle.id),)).record
    request = WalkRequest(root.id, direction='out', kinds=('cites',), max_depth=2, workspaces=(WS,))

    @contextmanager
    def open_graph():
        with index_memory_snapshot(conn, store) as (index, snapshot):
            yield _graph(index, snapshot, request)

    cache = ContinuationCache()
    options = dict(open_graph=open_graph, epoch='e', generation='g', cache=cache)
    first = walk_page(request, cursor=None, limits=PageLimits(items=2), **options)
    assert [item.item for item in first.items] == [root.id, middle.id] and first.cursor
    supersede_record(store, middle.id, CorrectionRequest(
        reason='The account no longer applies.', expected_revisions=reviewed_revisions(store, middle.id),
    ))
    last = walk_page(request, cursor=first.cursor, **options)
    assert last.items == () and last.links == () and last.status == 'complete'
    assert last.links_changed and last.levels == (1, 1)
