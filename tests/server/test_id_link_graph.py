"""Id mentions resolve in both directions without changing their target identity."""
import hashlib
from contextlib import closing, contextmanager

import pytest

from daecore.documents.identity import document_id, heading_id
from daecore.documents.outline import outline_document
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.index_projection import project_record
from daecore.memory.policy import consented_source_ids, indexed_memory_selection
from daecore.memory.records.coordinates import Origin
from daecore.memory.store import MemoryStore
from daecore.server.reads.continuations import ContinuationCache
from daecore.server.reads.link_graph import IndexGraph
from daecore.server.reads.link_walks import PageLimits, WalkRequest, walk_page
from daecore.storage.index import chunk_projection, connections, model_policy
from daecore.storage.index.document_writers import IndexedDocument, write_document
from tests._helpers.chunks import make_chunk, project_chunks, source_map
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_state import seed_exact_state, set_exact_record_state
from tests._helpers.memory_store import store_config
from tests._helpers.records import make_record, source_id_fixture
from tests._helpers.serving_index import create_index, index_memory_snapshot

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
WS = 'ws-id-links'
ROOTS = {WS: 'C:/work/ids'}


@pytest.fixture
def world(tmp_path):
    path = tmp_path / 'index.db'
    create_index(path)
    with closing(connections.open_db(path)) as conn, closing(
        MemoryStore(store_config(tmp_path / 'store'), encryption_key=b'I' * 32),
    ) as store:
        store.list_events()
        yield conn, store


def project(conn, record, *, consent=None):
    project_record(conn, record, [.25] * model_policy.infer_embed_dim(model_policy.EMBED_MODEL), consent=consent or {})
    conn.commit()


def walk(conn, store, root, *, consent=None, **options):
    consent = consent or {}
    request = WalkRequest(root, workspaces=(WS,), max_depth=1, **options)

    @contextmanager
    def graph():
        with index_memory_snapshot(conn, store) as (index, snapshot):
            yield IndexGraph(conn=index, store=snapshot, request=request, roots=ROOTS,
                             scopes=(WS, *consented_source_ids(consent)), consent=consent,
                             memory_selection=indexed_memory_selection(consent, current=True))

    cache, cursor, items, skipped = ContinuationCache(), None, {}, {}
    for _ in range(100):
        page = walk_page(request, open_graph=graph, cache=cache, cursor=cursor, epoch='e', generation='g',
                         limits=PageLimits(examined=2, links=2))
        items.update({item.item: item.presentation for item in page.items})
        for key, count in page.skipped.items():
            skipped[key] = skipped.get(key, 0) + count
        cursor = page.cursor
        if cursor is None:
            return items, skipped
    pytest.fail('id links did not finish under bounded pages')


def documents(conn):
    text = '# Guide\n\nFirst exact passage.\n\nSecond exact passage.\n'
    write_document(conn, IndexedDocument(workspace_id=WS, source_path='guide.md', corpus_state='live',
                                         input_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                         outline=outline_document(text, markdown=True)))
    passages = []
    for number, body in enumerate(('First exact passage.', 'Second exact passage.')):
        chunk, = project_chunks([make_chunk(body, workspace_id=WS, source_path='guide.md', chunk_index=number,
                                            source_map=source_map(text, body))])
        rowid = chunk_projection.insert_chunk(conn, chunk=chunk,
                    embedding=[.25] * model_policy.infer_embed_dim(model_policy.EMBED_MODEL), now_epoch=0)
        passages.append(str(conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0]))
    conn.commit()
    return document_id(WS, 'guide.md'), heading_id(WS, 'guide.md', ('Guide',), 0), passages


def test_all_four_kinds_and_heading_ids_resolve_both_ways(world):
    conn, store = world
    doc, heading, (passage, _) = documents(conn)
    owned = store.remember('The owned target.').record
    imported = make_record('The imported target.', origin=Origin.IMPORTED)
    set_exact_record_state(store, [imported])
    consent = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture('imported:codex')}}
    targets = (owned.id, imported.id, doc, heading, passage)
    source = store.remember('See ' + ' and '.join(f'`{target[:target.index("_") + 9]}`' for target in targets)).record
    project(conn, source)
    shown, skipped = walk(conn, store, source.id, consent=consent, direction='out', kinds=())
    assert set(shown) == {source.id} and skipped == {}
    shown, _ = walk(conn, store, source.id, consent=consent, direction='out', kinds=('mentions',))
    assert set(targets).issubset(shown)
    assert shown[passage]['content'] == 'First exact passage.'
    for target in targets:
        incoming, _ = walk(conn, store, target, consent=consent, direction='in', kinds=('mentions',))
        assert source.id in incoming


def test_corpus_mentions_do_not_merge_siblings_or_fall_back_when_the_id_leaves(world):
    conn, store = world
    doc, heading, passages = documents(conn)
    sources = [store.remember(f'Exact target {passage}').record for passage in passages]
    for record in sources:
        project(conn, record)
    for passage, source, other in ((passages[0], sources[0], sources[1]), (passages[1], sources[1], sources[0])):
        found, _ = walk(conn, store, passage, direction='in', kinds=('mentions',))
        assert source.id in found and other.id not in found
    conn.execute('DELETE FROM chunks WHERE id=?', (passages[0],))
    conn.commit()
    shown, _ = walk(conn, store, sources[0].id, direction='out', kinds=('mentions',))
    assert set(shown) == {sources[0].id}
    assert doc not in shown and heading not in shown


def test_retired_mentions_stay_visible_without_redirecting_or_rewriting_text(world):
    conn, store = world
    target = store.remember('An earlier claim.').record
    source = store.remember(f'About {target.id}').record
    project(conn, source)
    supersede_record(store, target.id, CorrectionRequest(reason='No longer applies.', expected_revisions=reviewed_revisions(store, target.id)))
    current, _ = walk(conn, store, source.id, direction='out', kinds=('mentions',))
    assert set(current) == {source.id, target.id}
    assert current[target.id]['state'] == 'retired'
    seed_exact_state(store, [source])
    erased, _ = walk(conn, store, source.id, direction='out', kinds=('mentions',))
    assert set(erased) == {source.id}
    assert store.get(source.id).content == f'About {target.id}'


def test_file_and_heading_incoming_pages_include_id_mentions_of_their_members(world):
    conn, store = world
    doc, heading, (passage, _) = documents(conn)
    source = store.remember(f'About the exact passage {passage}.').record
    project(conn, source)
    for target in (doc, heading):
        found, _ = walk(conn, store, target, direction='in', kinds=('mentions',))
        assert source.id in found


def test_a_repeated_passage_does_not_borrow_links_from_its_containing_file(world):
    conn, store = world
    text = '# Guide\n\nRepeated passage.\n\n[Other](other.md)\n\nRepeated passage.\n'
    for path, body in (('guide.md', text), ('other.md', '# Other\n\nElsewhere.')):
        write_document(conn, IndexedDocument(workspace_id=WS, source_path=path, corpus_state='live',
            input_sha256=hashlib.sha256(body.encode()).hexdigest(), outline=outline_document(body, markdown=True)))
    chunk, = project_chunks([make_chunk('Repeated passage.', workspace_id=WS, source_path='guide.md')])
    rowid = chunk_projection.insert_chunk(conn, chunk=chunk,
                embedding=[.25] * model_policy.infer_embed_dim(model_policy.EMBED_MODEL), now_epoch=0)
    passage = str(conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0])
    conn.commit()
    found, _ = walk(conn, store, passage, direction='out', kinds=('mentions',))
    assert set(found) == {passage}
    assert found[passage]['content'] == 'Repeated passage.'


def test_every_passage_holding_part_of_a_cut_link_follows_it(world):
    conn, store = world
    link = '[the other guide page](other.md)'
    text = f'# Guide\n\nSee {link} for more.\n\nAfter the link.\n'
    for path, body in (('guide.md', text), ('other.md', '# Other\n\nElsewhere.\n')):
        write_document(conn, IndexedDocument(workspace_id=WS, source_path=path, corpus_state='live',
            input_sha256=hashlib.sha256(body.encode()).hexdigest(), outline=outline_document(body, markdown=True)))
    # A long paragraph cut inside its link: the cut's two pieces each hold part of it. One piece ends where the
    # link starts, and one starts after it ends.
    start, cut = text.index(link), text.index(link) + 12
    bodies = ('See ', text[start:cut], text[cut:text.index('more.') + 5], 'After the link.')
    passages = []
    for number, body in enumerate(bodies):
        chunk, = project_chunks([make_chunk(body, workspace_id=WS, source_path='guide.md', chunk_index=number,
                                            source_map=source_map(text, body))])
        rowid = chunk_projection.insert_chunk(conn, chunk=chunk,
                    embedding=[.25] * model_policy.infer_embed_dim(model_policy.EMBED_MODEL), now_epoch=0)
        passages.append(str(conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0]))
    conn.commit()
    other = document_id(WS, 'other.md')
    follows = [other in walk(conn, store, passage, direction='out', kinds=('points_to',))[0] for passage in passages]
    assert follows == [False, True, True, False]


def test_a_passage_follows_a_link_on_a_line_its_decoder_wrote(world):
    conn, store = world
    words, line = 'The report lists the totals.', 'Links: [the other page](other.md)'
    text = f'# Page 1\n\n{words}\n\n{line}\n'
    for path, body in (('report.md', text), ('copy.md', text), ('other.md', '# Other\n\nElsewhere.\n')):
        write_document(conn, IndexedDocument(workspace_id=WS, source_path=path, corpus_state='live',
            input_sha256=hashlib.sha256(body.encode()).hexdigest(), outline=outline_document(body, markdown=True)))
    at, start = text.index(words), text.index(line)
    own = [[0, start - at, at, start]]
    marked = [*own, [start - at, start - at + len(line), start, start + len(line), 'generated']]
    passages = []
    # The same passage, its links line placed as the decoder's and, in a copy of the file, left without a place.
    for path, runs in (('report.md', marked), ('copy.md', own)):
        chunk, = project_chunks([make_chunk(f'{words}\n\n{line}', workspace_id=WS, source_path=path,
                                            source_map=runs)])
        rowid = chunk_projection.insert_chunk(conn, chunk=chunk,
                    embedding=[.25] * model_policy.infer_embed_dim(model_policy.EMBED_MODEL), now_epoch=0)
        passages.append(str(conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0]))
    conn.commit()
    other = document_id(WS, 'other.md')
    follows = [other in walk(conn, store, passage, direction='out', kinds=('points_to',))[0] for passage in passages]
    assert follows == [True, False]


def test_ambiguous_prefixes_refuse_and_hidden_candidates_do_not_change_results(world):
    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold, runtime_identity

    conn, store = world
    first = store.remember('Memory prefix collision case 28475.').record
    prefix = first.id[:12]
    source = store.remember(f'About {prefix}.').record
    project(conn, source)
    one, _ = walk(conn, store, source.id, direction='out', kinds=('mentions',))
    assert first.id in one
    second = store.remember('Memory prefix collision case 32810.').record
    assert second.id[:12] == prefix and second.id != first.id
    ambiguous, skipped = walk(conn, store, source.id, direction='out', kinds=('mentions',))
    assert set(ambiguous) == {source.id} and skipped['unresolved'] == 1
    canonical = store.database._connection()
    payload = canonical.execute('SELECT payload FROM records WHERE id=?', (second.id,)).fetchone()[0]
    assert create_hold(canonical, record_id=second.id, raw_payload=payload,
                       failure=PayloadFailure('payload_schema_invalid', second.schema_version),
                       current_runtime_identity=runtime_identity())
    canonical.commit()
    hidden, _ = walk(conn, store, source.id, direction='out', kinds=('mentions',))
    assert hidden == one
