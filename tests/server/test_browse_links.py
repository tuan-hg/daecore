"""The browse links filter and the fetch_stats link counts, over a real store and a real serving index."""
from __future__ import annotations

import dataclasses
import hashlib
import os
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.documents.identity import document_id
from daecore.documents.outline import outline_document
from daecore.memory import index_projection
from daecore.memory.correction import annotate_record, supersede_record
from daecore.memory.records.citations import (
    CitationInput,
    CitationTarget,
    DocumentTarget,
    build_citation_entry,
    citations_revision_for,
    record_binding,
)
from daecore.memory.records.coordinates import Origin
from daecore.server.lifecycle import get_context as serving_context
from daecore.storage.index import chunk_projection, connections, model_policy
from daecore.storage.index.document_writers import IndexedDocument, delete_document, write_document
from daecore.time_utils import utc_now
from tests._helpers.annotations import make_annotation
from tests._helpers.document_targets import document_target
from tests._helpers.evidence_ids import shown, stored
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.records import make_record, source_id_fixture
from tests._helpers.replies import shown_packet
from tests._server_test_helpers import _BASIC_TOML, configured_server

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

WS, OTHER = 'ws-test', 'ws-other'
TEXTS = {
    (WS, 'docs/guide.md'): '# Guide\n\nRun the installer twice.\n\nSee [the notes](notes.md).\n',
    (WS, 'docs/notes.md'): '# Notes\n\nRebuild the index first.\n',
    (WS, 'docs/moving.md'): '# Moving\n\nThis file moves soon.\n',
    (OTHER, 'docs/other.md'): '# Other\n\nOther words live here.\n',
}
QUOTES = {
    'docs/guide.md': 'Run the installer twice.', 'docs/notes.md': 'Rebuild the index first.',
    'docs/moving.md': 'This file moves soon.', 'docs/other.md': 'Other words live here.',
}


def _write(conn, workspace, path, text):
    write_document(conn, IndexedDocument(
        workspace_id=workspace, source_path=path, corpus_state='live',
        input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
    ))


def _resolve(reference):
    for (workspace, path), text in TEXTS.items():
        if reference == document_id(workspace, path):
            return document_target(reference, text, scope=workspace, path=path)
    return None


@pytest.fixture
def served(monkeypatch):
    """browse and fetch_stats over a provisioned store and a serving index of two workspaces."""
    from daecore.memory.store import MemoryStore
    from daecore.storage.index import generations as gens
    from daecore.workspace.registry import WorkspaceEntry, register_workspace
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests._helpers.execution_profile import stamp_embedding_execution

    server, _ = configured_server(_BASIC_TOML)
    other = Path(os.environ['DAECORE_HOME']) / 'other'
    other.mkdir()
    register_workspace(WorkspaceEntry(workspace_id=OTHER, display_name='other', root_path=str(other)))
    with closing(MemoryStore(serving_context().config())) as provisioned:
        provisioned.list_events()
    base = serving_context().config().index_path
    with closing(connections.open_db(base)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        stamp_build_contract_meta(conn, character_geometry())
        stamp_embedding_execution(conn)
        for (workspace, path), text in TEXTS.items():
            _write(conn, workspace, path, text)
        # One source passage of the guide: the files holding the population's
        # passages are the ones whose written links are counted.
        passage = project_chunks([make_chunk(
            TEXTS[(WS, 'docs/guide.md')], source_path='docs/guide.md', section_path='# Guide', workspace_id=WS,
        )])[0]
        chunk_projection.insert_chunk(conn, chunk=passage, embedding=[0.25] * 3, now_epoch=0)
        conn.commit()
    monkeypatch.setattr(model_policy, 'infer_embed_dim', lambda _model: 3)
    tools = {entry.name: entry.fn for entry in server.mcp._tool_manager.list_tools()}
    with gens.generation_lease(base):
        yield SimpleNamespace(browse=tools['browse'], stats=tools['fetch_stats'], base=base,
                              store=serving_context().memory_store(prepare=False))


def _project(served, *ids, consent=None):
    with closing(connections.open_db(served.base)) as conn:
        for record_id in ids:
            index_projection.project_record(conn, served.store.get(record_id), [0.25] * 3, consent=consent)
        conn.commit()


def _remember(served, content, *cited):
    """An owned memory citing each target: a ``(workspace, path)`` file's quoted words, or a memory id."""
    citations = tuple(
        CitationInput(target) if isinstance(target, str)
        else CitationInput(document_id(*target), target_quote=QUOTES[target[1]])
        for target in cited
    )
    record_id = served.store.remember(content, citations=citations, corpus_resolver=_resolve).record.id
    _project(served, record_id)
    return record_id


def _call(tool, **arguments) -> dict:
    return shown_packet(tool(**arguments))


def _listed(served, links, *, workspaces='all', **filters):
    packet = _call(served.browse, filters={'links': links, **filters}, workspaces=workspaces)
    assert packet['ok'], packet
    assert packet['population']['id_prefix'] == ['mem_', 'imp_']
    return {stored(served.store, item['id']) for item in packet['items']}


def test_a_links_page_does_not_materialize_all_matching_ids(served, monkeypatch):
    from contextlib import contextmanager

    from daecore.retrieval.searcher import SemanticSearcher

    ids = {_remember(served, f'Note {number}: read [the guide](docs/guide.md).') for number in range(25)}
    snapshot = SemanticSearcher.read_snapshot
    reads = []

    @contextmanager
    def traced(searcher, *args, **kwargs):
        with snapshot(searcher, *args, **kwargs) as revision:
            searcher.conn.set_trace_callback(reads.append)
            try:
                yield revision
            finally:
                searcher.conn.set_trace_callback(None)

    monkeypatch.setattr(SemanticSearcher, 'read_snapshot', traced)
    first = _call(served.browse, filters={'links': {'type': 'links_to'}}, workspaces='all')
    second = _call(served.browse, filters={'links': {'type': 'links_to'}}, workspaces='all', cursor=first['cursor'])
    assert first['ok'] and second['ok']
    assert len(first['items']) == 20 and len(second['items']) == 5
    assert {item['id'] for item in first['items'] + second['items']} == {shown(record_id) for record_id in ids}
    matches = [sql for sql in reads if 'FROM memory_links' in sql]
    assert len(matches) == 2 and all('LIMIT 21' in sql for sql in matches), matches


def test_link_filters_share_phrase_attribution_order_and_count_semantics(served):
    first = _remember(served, 'Alpha exact phrase: read [the guide](docs/guide.md).')
    second = _remember(served, 'Beta exact phrase: read [the guide](docs/guide.md).')
    _remember(served, 'This exact phrase has no link.')
    _remember(served, 'Unrelated words: [the guide](docs/guide.md).')
    filters = {'links': {'type': 'links_to'}, 'contains': 'exact phrase', 'created_by': {'client': None},
               'contributed_by': {'action': 'created', 'client': None}}
    page = _call(served.browse, filters=filters, workspaces='all', order='oldest_first')
    assert page['ok'], page
    assert [item['id'] for item in page['items']] == [shown(first), shown(second)]
    counted = _call(served.stats, filters=filters, workspaces='all', include=['links'])
    assert counted['ok'] and counted['complete'], counted
    assert counted['totals']['records'] == 2


@pytest.mark.parametrize('surface', ['browse', 'stats_filtered', 'stats'])
def test_metadata_read_never_mixes_a_citation_change_between_its_snapshots(served, monkeypatch, surface):
    from concurrent.futures import ThreadPoolExecutor

    from daecore.memory.canonical.backend import SqlcipherBackend
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from tests._helpers.labels import CONTRACT

    # Label counts read the label table from the same snapshot.
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)
    memory = _remember(served, 'A note whose support changes during the read.')
    reports = ['links', 'citations', 'labels', 'attribution']
    baseline = _call(served.stats, filters={'id_prefix': ['mem_']}, workspaces='all', include=reports)
    attach = SqlcipherBackend.attach_query_snapshot
    changed = False

    def add_citation():
        with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
            annotate_record(served.store, memory, content='New support.',
                            citations=(CitationInput(document_id(WS, 'docs/guide.md')),), corpus_resolver=_resolve,
                expected_revisions=reviewed_revisions(served.store, memory),
            )

    def racing(reader, connection, **kwargs):
        nonlocal changed
        if not changed:
            changed = True
            with ThreadPoolExecutor(max_workers=1) as worker:
                worker.submit(add_citation).result(timeout=10)
        return attach(reader, connection, **kwargs)

    monkeypatch.setattr(SqlcipherBackend, 'attach_query_snapshot', racing)
    tool = served.browse if surface == 'browse' else served.stats
    filters = {'id_prefix': ['mem_']}
    if surface != 'stats':
        filters['links'] = {'type': 'cites'}
    packet = _call(tool, filters=filters, workspaces='all', include=reports if surface != 'browse' else None)
    assert changed
    if surface == 'stats':
        assert packet['ok'] and packet['complete'] is True and 'links' not in packet
        assert [notice['code'] for notice in packet['notices']] == ['links_unavailable']
        for field in ('totals', 'citations', 'labels', 'attribution'):
            assert packet[field] == baseline[field]
    else:
        expected_code = 'cursor_stale' if surface == 'browse' else 'snapshot_changed'
        assert packet['ok'] is False and packet['code'] == expected_code and packet['retryable'] is True
    fresh = _call(tool, filters=filters, workspaces='all')
    assert fresh['ok'], fresh
    if surface == 'browse':
        assert [item['id'] for item in fresh['items']] == [shown(memory)]
    else:
        assert fresh['complete'] and fresh['totals']['records'] == 1


@pytest.fixture
def graph(served):
    """Memories with every kind of link the filter tells apart."""
    ids = SimpleNamespace()
    ids.current = _remember(served, 'The installer runs twice.', (WS, 'docs/guide.md'))
    ids.stale = _remember(served, 'The index is rebuilt first.', (WS, 'docs/notes.md'))
    ids.moved = _remember(served, 'This file moves.', (WS, 'docs/moving.md'))
    ids.other = _remember(served, 'Other words are elsewhere.', (OTHER, 'docs/other.md'))
    ids.linking = _remember(served, 'Read [the guide](docs/guide.md) before installing.')
    # A web address and a path in plain prose are not links to a file here.
    ids.web = _remember(served, 'The vendor explains it at [their site](https://example.com/guide).')
    ids.prose = _remember(served, 'The steps live in docs/guide.md for now.')
    ids.noted = _remember(served, 'Installs are checked by hand.')
    annotate_record(served.store, ids.noted, content='The guide says so.', corpus_resolver=_resolve,
                    citations=(CitationInput(document_id(WS, 'docs/guide.md'), target_quote=QUOTES['docs/guide.md']),),
        expected_revisions=reviewed_revisions(served.store, ids.noted),
    )
    _project(served, ids.noted)
    ids.plain = _remember(served, 'Nothing links from here.')
    ids.cites_memory = _remember(served, 'The plain note stands.', ids.plain)
    ids.old = _remember(served, 'The port is 3001.')
    ids.cites_old = _remember(served, 'Deploys use the old port.', ids.old)
    ids.new = _remember(served, 'The port is 3000.')
    supersede_record(served.store, ids.old, reason='The port moved.', winner=served.store.get(ids.new),
        expected_revisions=reviewed_revisions(served.store, [ids.old, ids.new]),
    )
    with closing(connections.open_db(served.base)) as conn:
        delete_document(conn, WS, 'docs/notes.md')
        delete_document(conn, WS, 'docs/moving.md')
        _write(conn, WS, 'docs/archive/moving.md', TEXTS[(WS, 'docs/moving.md')])
        index_projection.remove_record(conn, ids.old)
        conn.commit()
    return ids


def test_the_filter_lists_memories_by_their_citations_and_statuses(served, graph):
    assert _listed(served, {'type': 'cites'}) == {
        graph.current, graph.stale, graph.moved, graph.other, graph.cites_memory, graph.cites_old, graph.noted,
    }
    assert _listed(served, {'type': 'cites', 'status': 'stale'}) == {graph.stale, graph.cites_old}
    assert _listed(served, {'type': 'cites', 'status': 'current'}) == {
        graph.current, graph.moved, graph.other, graph.cites_memory, graph.noted,
    }
    assert _listed(served, {'type': 'cites', 'moved': True}) == {graph.moved}
    assert _listed(served, {'type': 'cites', 'status': 'unresolved'}) == set()
    # A reader of one workspace cannot see the other: that citation is unresolved to it.
    assert _listed(served, {'type': 'cites', 'status': 'unresolved'}, workspaces=['test']) == {graph.other}
    assert graph.other not in _listed(served, {'type': 'cites', 'status': 'current'}, workspaces=['test'])


def test_the_filter_follows_direction_type_and_absence(served, graph):
    assert _listed(served, {'type': 'cites', 'direction': 'in'}) == {graph.plain}
    assert _listed(served, {'type': 'cites', 'direction': 'in'}, state='all') == {graph.plain, graph.old}
    assert _listed(served, {'type': 'links_to'}) == {graph.linking}
    assert _listed(served, {'type': 'replaced_by', 'direction': 'in'}) == {graph.new}
    assert _listed(served, {'type': 'replaced_by'}, state='retired') == {graph.old}
    assert _listed(served, {'type': 'cites', 'absent': True}) == {
        graph.linking, graph.web, graph.prose, graph.plain, graph.new,
    }
    assert _listed(served, {'absent': True}) == {graph.web, graph.prose, graph.plain, graph.new}
    assert _listed(served, {'direction': 'both', 'absent': True}) == {graph.web, graph.prose}


def test_removed_citations_and_edited_notes_do_not_match_old_index_links(served):
    from daecore.memory.correction import edit_annotation

    cited = _remember(served, 'The guide supports this.', (WS, 'docs/guide.md'))
    noted = _remember(served, 'This memory has a local note.')
    annotate_record(served.store, noted, content='Read [the guide](docs/guide.md).',
        expected_revisions=reviewed_revisions(served.store, noted),
    )
    _project(served, noted)
    assert _listed(served, {'type': 'cites', 'status': 'current'}) == {cited}
    assert _listed(served, {'type': 'links_to'}) == {noted}
    record = served.store.get(cited)
    served.store.update_citations(cited, citations_revision=citations_revision_for(record),
                                 memory_revision=served.store.observe(cited).memory_revision,
                                 remove=(record.citations[0]['edge_id'],))
    note = served.store.get(noted).metadata['annotations'][0]
    edit_annotation(served.store, noted, annotation_event_id=note['event_id'], annotation_revision=note['revision'],
                    content='The note no longer links anywhere.',
        expected_revisions=reviewed_revisions(served.store, noted),
    )
    assert _listed(served, {'type': 'cites', 'status': 'current'}) == set()
    assert _listed(served, {'type': 'links_to'}) == set()
    assert _call(served.stats, filters={'id_prefix': ['mem_']}, workspaces='all', include=['links'])['links']['written']['resolved'] == 0


def test_reasserted_citation_is_pending_until_its_new_binding_is_projected(served):
    cited = _remember(served, 'The guide supports this.', (WS, 'docs/guide.md'))
    path = 'docs/guide.md'
    # New words beside the quote: within the characters stored around it.
    revised = TEXTS[(WS, path)].replace('twice.\n', 'twice.\n\nMore surrounding context.\n')
    with closing(connections.open_db(served.base)) as conn:
        _write(conn, WS, path, revised)
        conn.commit()
    assert _listed(served, {'type': 'cites', 'status': 'modified'}) == {cited}
    before = served.store.get(cited).citations[0]['edge_id']
    served.store.update_citations(
        cited, citations_revision=citations_revision_for(served.store.get(cited)),
        memory_revision=served.store.observe(cited).memory_revision,
        add=(CitationInput(document_id(WS, path), target_quote=QUOTES[path]),),
        corpus_resolver=lambda reference: document_target(
            reference, revised, scope=WS, path=path,
        ),
    )
    assert served.store.get(cited).citations[0]['edge_id'] == before
    assert _listed(served, {'type': 'cites', 'status': 'modified'}) == set()
    counts = _call(served.stats, filters={'id_prefix': ['mem_']}, workspaces='all', include=['citations', 'links'])['links']['citations']
    assert counts['modified'] == 0 and counts['pending'] == 1


@pytest.mark.parametrize('links', [
    {'type': 'links_to', 'status': 'stale'},
    {'status': 'stale'},
    {'type': 'cites', 'direction': 'in', 'status': 'current'},
    {'type': 'cites', 'status': 'stale', 'absent': True},
    {'type': 'cites', 'status': 'unresolved', 'moved': True},
    {'type': 'cites', 'moved': False},
    {'type': 'mentions'},
    {'kind': 'cites'},
])
def test_combinations_without_a_meaning_are_refused(served, links):
    packet = _call(served.browse, filters={'links': links}, workspaces='all')
    assert (packet['ok'], packet['code']) == (False, 'invalid_filter')
    assert packet['error'].startswith('links: ')


def test_incoming_id_mentions_filter_before_paging_and_ignore_stale_source_revisions(served):
    target = _remember(served, 'The referenced installer constraint.')
    source = _remember(served, f'The installer points to {target[:12]}.')
    assert _listed(served, {'type': 'links_to', 'direction': 'in'}) == {target}
    assert _listed(served, {'type': 'links_to', 'direction': 'out'}) == {source}
    supersede_record(served.store, source, reason='No longer needed.',
        expected_revisions=reviewed_revisions(served.store, source),
    )
    # No projection drain: canonical visibility must win over the old derived edge.
    assert _listed(served, {'type': 'links_to', 'direction': 'in'}) == set()


def test_stats_count_citations_by_status_and_written_links_by_resolution(served, graph):
    packet = _call(served.stats, filters={'id_prefix': ['mem_', 'imp_']}, workspaces='all', include=['citations', 'links'])
    assert packet['ok'] and packet['complete'], packet
    links = packet['links']
    assert links['citations'] == {
        'current': 5, 'modified': 0, 'stale': 2, 'unresolved': 0, 'pending': 0, 'moved': 1,
        'by_owner': {'body': 6, 'note': 1},
    }
    assert links['written'] == {'resolved': 1, 'not available here': 0, 'ambiguous': 0, 'web address': 1}
    narrowed = _call(served.stats, filters={'id_prefix': ['mem_', 'imp_']}, workspaces=['test'], include=['citations', 'links'])['links']
    assert narrowed['citations']['unresolved'] == 1 and narrowed['citations']['current'] == 4
    everything = _call(served.stats, workspaces=['test'], include=['citations', 'links'])['links']
    # The guide's link to the notes, which are gone, beside the memories' links.
    assert everything['written'] == {'resolved': 1, 'not available here': 1, 'ambiguous': 0, 'web address': 1}


def test_a_link_into_an_archived_file_resolves_only_when_archived_documents_are_asked_for(served):
    text = TEXTS[(WS, 'docs/notes.md')]
    with closing(connections.open_db(served.base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/notes.md', corpus_state='sealed',
            input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
        ))
        conn.commit()

    def written(**filters):
        packet = _call(served.stats, filters=filters or None, workspaces=['test'], include=['links'])
        assert packet['ok'], packet
        return packet['links']['written']

    # The guide's passage holds the only written link, to the now archived notes.
    ordinary, archived = written(), written(archived=True)
    assert (ordinary['resolved'], ordinary['not available here']) == (0, 1)
    assert (archived['resolved'], archived['not available here']) == (1, 0)


def test_stats_include_local_annotation_links_on_consented_imported_memories(served):
    from daecore.memory.consent import consent_state
    from daecore.sync.consent import grant_install_sources

    source = SimpleNamespace(kind='codex', consent_key='imported:codex', workspace_id=None,
                             path=Path(os.environ['DAECORE_HOME']) / 'native', segment_key='', files=())
    grant_install_sources([source])
    consent = consent_state()
    record = make_record('An imported deployment observation.', origin=Origin.IMPORTED,
                         metadata={'_daecore_source_id': consent[source.consent_key]['source_id']})
    set_exact_record_state(served.store, [record])
    annotate_record(served.store, record.id, content='Read [the guide](docs/guide.md).',
        expected_revisions=reviewed_revisions(served.store, record.id),
    )
    _project(served, record.id, consent=consent)
    assert _listed(served, {'type': 'links_to'}) == {record.id}
    packet = _call(served.stats, filters={'id_prefix': ['imp_']}, workspaces='all', include=['links'])
    assert packet['ok'] and packet['complete']
    assert packet['links']['written']['resolved'] == 1


def test_hidden_evidence_changes_neither_the_filter_nor_the_counts(served, graph):
    def seen():
        pages = {
            name: _call(served.browse, filters={'links': links}, workspaces='all')['items']
            for name, links in (('in', {'type': 'cites', 'direction': 'in'}),
                                ('stale', {'type': 'cites', 'status': 'stale'}),
                                ('none', {'absent': True}))
        }
        stats = _call(served.stats, filters={'id_prefix': ['mem_', 'imp_']}, workspaces='all', include=['links'])
        return pages, stats['links'], stats['totals']

    before = seen()
    # An imported memory whose source this reader never consented to cites the
    # linking memory, which nothing else cites, and a gone file; the index judged it
    # while its source was admitted.
    record = make_record('A hidden note cites things.', origin=Origin.IMPORTED)
    gone = CitationTarget(id=document_id(WS, 'docs/gone.md'), content='', document=DocumentTarget(
        scope=WS, path='docs/gone.md', outline=outline_document('# Gone\n\nGone words.\n', markdown=True),
        input_digest=hashlib.sha256(b'# Gone\n\nGone words.\n').hexdigest(),
    ))
    linking = served.store.get(graph.linking)
    entries = [
        build_citation_entry(source_record=record, target=gone, source_quote=None,
                             target_quote='Gone words.', now=utc_now()),
        build_citation_entry(
            source_record=record, target=CitationTarget(id=linking.id, content=linking.content,
                                                        binding=record_binding(linking)),
            source_quote=None, target_quote=None, now=utc_now(),
        ),
    ]
    hidden = dataclasses.replace(record, metadata={
        **record.metadata, 'annotations': [make_annotation('It is gone.', citations=entries)],
    })
    set_exact_record_state(served.store, [hidden])
    _project(served, hidden.id, consent={'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}})
    with closing(connections.open_db(served.base)) as conn:
        assert conn.execute('SELECT COUNT(*) FROM citation_statuses WHERE memory_id = ?', (hidden.id,)).fetchone()[0]
    assert seen() == before
    # The hidden memory's own citations stay unseen while an admitted reader sees them.
    candidates = served.store.backend.incoming_citation_candidates(
        graph.linking, document=False, moved=None, after=None, limit=5,
        consent={'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}, history=False,
    )
    assert [candidate.holder_id for candidate in candidates] == [hidden.id]


def test_link_counts_that_run_out_of_time_leave_every_other_count_exact(served, graph, monkeypatch):
    from daecore.server.reads import browse_links

    exact = _call(served.stats, filters={'id_prefix': ['mem_', 'imp_']}, workspaces='all', include=['citations', 'links'])

    def late(*_args, **_kwargs):
        raise browse_links.LinkCountDeadline

    monkeypatch.setattr(browse_links, 'written_link_counts', late)
    packet = _call(served.stats, filters={'id_prefix': ['mem_', 'imp_']}, workspaces='all', include=['citations', 'links'])
    assert packet['ok'] and packet['complete'] is True and 'links' not in packet
    assert [notice['code'] for notice in packet['notices']] == ['links_incomplete']
    assert (packet['totals'], packet['citations']) == (exact['totals'], exact['citations'])
    monkeypatch.undo()
    with closing(connections.open_db(served.base)) as conn, pytest.raises(browse_links.LinkCountDeadline):
        browse_links.written_link_counts(conn, memory_ids=[graph.linking], files=[], selected=[WS], imports=(),
                                         roots={}, deadline=0)


def test_a_link_count_deadline_stops_loading_a_large_files_remaining_links(served):
    from daecore.server.reads import browse_links

    loaded = 0

    with closing(connections.open_db(served.base)) as conn:
        _write(conn, WS, 'docs/many.md', '\n'.join(f'[{n}](guide.md)' for n in range(1_000)))
        conn.commit()
        make_row = conn.row_factory

        def counted(cursor, row):
            nonlocal loaded
            if [column[0] for column in cursor.description[:2]] == ['document_id', 'ordinal']:
                loaded += 1
            return make_row(cursor, row) if make_row is not None else row

        conn.row_factory = counted
        with pytest.raises(browse_links.LinkCountDeadline):
            browse_links.written_link_counts(conn, memory_ids=[], files=[(WS, 'docs/many.md')],
                                             selected=[WS], imports=(), roots={}, deadline=1,
                                             clock=lambda: 0 if loaded == 0 else 2)
    assert 0 < loaded <= 256, loaded


def test_a_busy_index_leaves_memory_counts_exact(served, graph, monkeypatch):
    from contextlib import contextmanager

    from daecore.storage.database import ReadPoolUnavailable

    exact = _call(served.stats, filters={'id_prefix': ['mem_', 'imp_']}, workspaces='all', include=['links'])

    @contextmanager
    def busy(**_kwargs):
        raise ReadPoolUnavailable('every reader is leased')
        yield

    monkeypatch.setattr(serving_context().searcher(allow_build=False), 'read_snapshot', busy)
    packet = _call(served.stats, filters={'id_prefix': ['mem_', 'imp_']}, workspaces='all', include=['links'])
    assert packet['ok'] and packet['complete'] is True and 'links' not in packet
    assert [notice['code'] for notice in packet['notices']] == ['links_unavailable']
    assert packet['totals'] == exact['totals']


def test_optional_link_counts_do_not_hide_a_population_change(served, graph, monkeypatch):
    from daecore.memory.canonical.backend import SqlcipherBackend

    attach = SqlcipherBackend.attach_query_snapshot
    attempted = []

    def changed(reader, conn, **kwargs):
        served.store.remember('A newly eligible memory changes the population being counted.')
        attempted.append(True)
        return attach(reader, conn, **kwargs)

    monkeypatch.setattr(SqlcipherBackend, 'attach_query_snapshot', changed)
    packet = _call(served.stats, filters={'id_prefix': ['mem_', 'imp_']}, workspaces='all', include=['links'])
    assert attempted == [True]
    assert not packet['ok'] and packet['code'] == 'snapshot_changed'
    assert 'totals' not in packet
