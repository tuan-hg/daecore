"""Recall's support flags and links hint: the only additions links make to a recall response."""
from __future__ import annotations

import hashlib
import json
from contextlib import closing, contextmanager
from typing import get_type_hints

import pytest
from pydantic import TypeAdapter

from daecore.documents.identity import document_id
from daecore.documents.outline import outline_document
from daecore.memory import index_projection
from daecore.memory.records.citations import CitationInput
from daecore.server.lifecycle import get_context as serving_context
from daecore.storage.index import chunk_projection, connections, model_policy
from daecore.storage.index.document_writers import IndexedDocument, write_document
from tests._helpers.document_targets import document_target
from tests._helpers.evidence_ids import shown
from tests._helpers.replies import internal_packet, shown_packet
from tests._server_test_helpers import _BASIC_TOML, configured_server

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

WS = 'ws-test'
# The quoted words' section and the rest of the file, apart.
GUIDE = '# Guide\n\nRun the installer twice.\n\n## Logs\n\nKeep the logs.\n'
GUIDE_ID = document_id(WS, 'docs/guide.md')


def _resolve(reference):
    return document_target(reference, GUIDE, scope=WS, path='docs/guide.md') if reference == GUIDE_ID else None


def _write(base, text):
    with closing(connections.open_db(base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/guide.md', corpus_state='live',
            input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
        ))
        conn.commit()


@pytest.fixture
def served(monkeypatch):
    """The registered recall over a real store and a real serving index holding the guide."""
    from daecore.memory.store import MemoryStore
    from daecore.storage.index import generations as gens
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
    from tests._helpers.execution_profile import stamp_embedding_execution

    server, _ = configured_server(_BASIC_TOML)
    with closing(MemoryStore(serving_context().config())) as provisioned:
        provisioned.list_events()
    base = serving_context().config().index_path
    with closing(connections.open_db(base)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        stamp_build_contract_meta(conn, character_geometry())
        stamp_embedding_execution(conn)
        conn.commit()
    _write(base, GUIDE)
    monkeypatch.setattr(model_policy, 'infer_embed_dim', lambda _model: 3)
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    monkeypatch.setattr(serving_context(), 'embed', lambda query: [(query, [1., 0., 0.])])
    monkeypatch.setattr('daecore.observability.query_log.append_recall', lambda **_kwargs: None)
    functions = {entry.name: entry.fn for entry in server.mcp._tool_manager.list_tools()}
    with gens.generation_lease(base):
        yield functions, base, serving_context().memory_store(prepare=False)


def _remember(store, base, content, *citations):
    record = store.remember(content, citations=citations, corpus_resolver=_resolve).record
    with closing(connections.open_db(base)) as conn:
        index_projection.project_record(conn, store.get(record.id), [1., 0., 0.])
        conn.commit()
    return record.id


def _recall(recall, query='installer') -> dict:
    result = recall(query, workspaces='all')
    assert TypeAdapter(get_type_hints(recall)['return']).validate_python(
        internal_packet(result), strict=True) == internal_packet(result)
    return shown_packet(result)


def _order(packet):
    return [(item['id'], item['rank']) for item in packet['items']]


def _links_of(packet: dict, memory: str) -> dict | None:
    [item] = [item for item in packet['items'] if item['id'] == shown(memory)]
    return item.get('links')


def _without_links(result) -> tuple[dict, list[str]]:
    """A recall result with the links additions and the timing taken out: its
    packet, and the text of every other block."""
    packet = dict(shown_packet(result))
    packet.pop('duration_ms')
    for item in packet['items']:
        for key in ('support', 'links', 'file_links'):
            item.pop(key, None)
    return packet, [block.text for block in result.content[1:]]


def test_changed_and_gone_support_is_flagged_while_ranking_stays_as_it_was(served):
    tools, base, store = served
    recall = tools['recall']
    quoted = _remember(store, base, 'The installer runs twice.',
                       CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    whole = _remember(store, base, 'The installer guide is short.', CitationInput(GUIDE_ID))
    plain = _remember(store, base, 'The installer has no flags of its own.')
    before = _recall(recall)
    # Responses name each memory by its short form.
    quoted, whole, plain = shown(quoted), shown(whole), shown(plain)
    assert {item['id'] for item in before['items']} == {quoted, whole, plain}
    assert not any('support' in item for item in before['items'])
    assert 'links_hint' not in before
    # Another section changes: only the whole-file citation's support changed.
    _write(base, GUIDE.replace('Keep the logs.', 'Keep the logs for a week.'))
    changed = _recall(recall)
    assert {item['id']: item.get('support') for item in changed['items']} == {
        quoted: None, whole: 'changed', plain: None,
    }
    # The quoted words go: that citation's support is gone.
    _write(base, GUIDE.replace('Run the installer twice.', 'Run the installer once.'))
    gone = _recall(recall)
    assert {item['id']: item.get('support') for item in gone['items']} == {
        quoted: 'gone', whole: 'changed', plain: None,
    }
    assert 'links_hint' not in gone
    # The flags are additions only: the same items in the same places.
    assert _order(changed) == _order(before) == _order(gone)


def test_links_add_only_the_flags(served, monkeypatch):
    tools, base, store = served
    recall = tools['recall']
    _remember(store, base, 'The installer runs twice.', CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    _remember(store, base, 'The installer guide is short.', CitationInput(GUIDE_ID))
    _remember(store, base, 'The installer has no flags of its own.')
    _write(base, GUIDE.replace('Run the installer twice.', 'Run the installer once.'))
    linked = recall('installer', workspaces='all')
    assert any('support' in item for item in json.loads(linked.content[0].text)['items'])
    monkeypatch.setattr('daecore.server.reads.links.recall_support', lambda *_args, **_kwargs: ({}, {}))
    plain = recall('installer', workspaces='all')
    assert not any({'support', 'links', 'file_links'} & item.keys()
                   for item in json.loads(plain.content[0].text)['items'])
    assert _without_links(linked) == _without_links(plain)


def test_an_unreadable_support_is_said_and_changes_nothing_else(served, monkeypatch):
    tools, base, store = served
    recall = tools['recall']
    _remember(store, base, 'The installer runs twice.', CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    monkeypatch.setattr('daecore.server.reads.links.recall_support', lambda *_args, **_kwargs: ({}, {}))
    plain = recall('installer', workspaces='all')

    def unreadable(*_args, **_kwargs):
        raise RuntimeError('the index went away')

    monkeypatch.setattr('daecore.server.reads.links.recall_support', unreadable)
    result = recall('installer', workspaces='all')
    packet, blocks = _without_links(result)
    assert [notice['code'] for notice in packet.pop('notices')] == ['link_support_unavailable']
    expected, expected_blocks = _without_links(plain)
    assert expected.pop('notices') == [] and packet['outcome'] == 'served'
    assert (packet, blocks) == (expected, expected_blocks)


def test_every_returned_memory_flagged_still_fits_the_response(served):
    tools, base, store = served
    recall = tools['recall']
    for number in range(20):
        _remember(store, base, f'Installer note {number} relies on the guide.',
                  CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    _write(base, GUIDE.replace('Run the installer twice.', 'Run the installer once.'))
    packet = _recall(recall)
    assert packet['ok'] and packet['items']
    assert all(item['support'] == 'gone' for item in packet['items'])


def test_recall_reads_cached_document_support_in_one_batch(served, monkeypatch):
    from daecore.server.reads import links

    tools, base, store = served
    recall = tools['recall']
    quotes = [f'[source {number}]' for number in range(32)]
    memory = _remember(store, base, 'Installer ' + ' '.join(quotes), *(
        CitationInput(GUIDE_ID, source_quote=quote, target_quote='Run the installer twice.') for quote in quotes
    ))
    _write(base, GUIDE.replace('Run the installer twice.', 'Run the installer once.'))
    statements = []
    link_snapshot = links.link_snapshot

    @contextmanager
    def traced(*args, **kwargs):
        with link_snapshot(*args, **kwargs) as pair:
            pair[0].set_trace_callback(statements.append)
            try:
                yield pair
            finally:
                pair[0].set_trace_callback(None)

    monkeypatch.setattr(links, 'link_snapshot', traced)
    packet = _recall(recall)
    assert [(item['id'], item.get('support')) for item in packet['items']] == [(shown(memory), 'gone')]
    reads = [sql for sql in statements if 'FROM citation_statuses' in sql]
    assert len(reads) == 1, f'{len(reads)} status queries for one recalled memory with 32 citations'


def test_corpus_only_recall_finds_links_without_a_canonical_snapshot(served, monkeypatch):
    from daecore.memory.canonical.backend import SqlcipherBackend
    from tests._helpers.chunks import make_chunk, project_chunks

    tools, base, _store = served
    recall = tools['recall']
    text = GUIDE + '\nSee [the notes](notes.md).\n'
    _write(base, text)
    with closing(connections.open_db(base)) as conn:
        [chunk] = project_chunks([make_chunk(text, source_path='docs/guide.md', workspace_id=WS)])
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=0)
        conn.commit()
    snapshots = []
    read = SqlcipherBackend.query_snapshot

    @contextmanager
    def traced(backend, **kwargs):
        snapshots.append(True)
        with read(backend, **kwargs) as reader:
            yield reader

    monkeypatch.setattr(SqlcipherBackend, 'query_snapshot', traced)
    packet = _recall(recall)
    assert packet['outcome'] == 'served' and len(packet['items']) == 1
    assert packet['items'][0]['id'].startswith('corp_')
    # The written link is the file's, so the passage does not claim it.
    assert packet['items'][0]['file_links'] == {'links_to': 'out'} and 'links' not in packet['items'][0]
    assert not snapshots, f'{len(snapshots)} canonical snapshots for a corpus-only result'


def test_recall_checks_for_written_links_without_loading_link_text(served, monkeypatch):
    from daecore.server.reads import links

    tools, base, store = served
    recall = tools['recall']
    for number in range(2):
        _remember(store, base, f'Installer {number}: ' + ' '.join(f'[{n}](docs/guide.md)' for n in range(64)))
    statements = []
    snapshot = links.link_snapshot

    @contextmanager
    def traced(*args, **kwargs):
        with snapshot(*args, **kwargs) as pair:
            pair[0].set_trace_callback(statements.append)
            try:
                yield pair
            finally:
                pair[0].set_trace_callback(None)

    monkeypatch.setattr(links, 'link_snapshot', traced)
    packet = _recall(recall)
    assert len(packet['items']) == 2
    assert [item['links'] for item in packet['items']] == [{'links_to': 'out'}] * 2
    # One existence read for every returned memory, never their link text.
    reads = [sql for sql in statements if 'FROM memory_links' in sql]
    assert len(reads) == 1 and reads[0].startswith('SELECT DISTINCT o.memory_id ') and 'EXISTS' in reads[0], reads


def test_recall_does_not_hint_at_links_in_an_older_annotation_revision(served):
    from daecore.memory.correction import annotate_record, edit_annotation

    tools, base, store = served
    recall = tools['recall']
    memory = _remember(store, base, 'An installer observation.')
    annotate_record(store, memory, content='Read [the guide](docs/guide.md).')
    with closing(connections.open_db(base)) as conn:
        index_projection.project_links(conn, store.get(memory))
        conn.commit()
    assert _links_of(_recall(recall), memory) == {'links_to': 'out'}
    [note] = store.get(memory).metadata['annotations']
    edit_annotation(store, memory, annotation_event_id=note['event_id'], annotation_revision=note['revision'],
                    content='The installer observation is still useful.')
    assert _links_of(_recall(recall), memory) is None


def test_a_probably_moved_citation_stays_flagged_until_it_is_cited_again(served):
    from daecore.memory.records.citations import citations_revision_for
    from daecore.storage.index.document_writers import delete_document

    tools, base, store = served
    recall = tools['recall']
    memory = _remember(store, base, 'The installer runs twice.',
                       CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    moved_id = document_id(WS, 'docs/archive/guide.md')
    with closing(connections.open_db(base)) as conn:
        delete_document(conn, WS, 'docs/guide.md')
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/archive/guide.md', corpus_state='live',
            input_sha256=hashlib.sha256(GUIDE.encode()).hexdigest(), outline=outline_document(GUIDE, markdown=True),
        ))
        conn.commit()
    for _ in range(2):
        (item,) = _recall(recall)['items']
        assert item['support'] == 'moved'
    record = store.get(memory)
    store.update_citations(
        memory, citations_revision=citations_revision_for(record), remove=(record.citations[0]['edge_id'],),
        add=(CitationInput(moved_id, target_quote='Run the installer twice.'),),
        corpus_resolver=lambda reference: document_target(
            reference, GUIDE, scope=WS, path='docs/archive/guide.md',
        ) if reference == moved_id else None,
    )
    with closing(connections.open_db(base)) as conn:
        index_projection.project_links(conn, store.get(memory))
        conn.commit()
    (item,) = _recall(recall)['items']
    assert 'support' not in item


def test_hidden_copies_do_not_change_default_tools_but_history_can_see_them(served):
    from daecore.storage.index.document_writers import delete_document

    tools, base, store = served
    recall = tools['recall']
    memory = _remember(store, base, 'The installer runs twice.',
                       CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))

    def call(name, **arguments):
        packet = shown_packet(tools[name](workspaces='all', **arguments))
        assert packet['ok'], packet
        return packet

    def write(path, state, text=GUIDE):
        with closing(connections.open_db(base)) as conn:
            write_document(conn, IndexedDocument(
                workspace_id=WS, source_path=path, corpus_state=state,
                input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
            ))
            conn.commit()

    def visible():
        walk = call('explore_link', root=memory)
        return {
            'recall': [(item['id'], item.get('support')) for item in _recall(recall)['items']],
            'browse': [item['id'] for item in call('browse', filters={'links': {'type': 'cites', 'moved': True}})['items']],
            'counts': call('fetch_stats', filters={'id_prefix': ['mem_']}, include=['links'])['links']['citations'],
            'inspect': call('inspect', id=memory, links=True)['inspection']['links']['items'],
            'walk': {key: walk.get(key) for key in ('items', 'skipped', 'status')},
        }

    with closing(connections.open_db(base)) as conn:
        delete_document(conn, WS, 'docs/guide.md')
        conn.commit()
    write('docs/moved.md', 'live')
    before = visible()
    assert before['recall'] == [(shown(memory), 'moved')] and before['browse'] == [shown(memory)]
    assert before['counts']['current'] == before['counts']['moved'] == 1
    assert len(before['walk']['items']) == 2
    for path in ('archive/copy.md', 'docs/guide.md'):
        write(path, 'sealed')
        assert visible() == before
    # The hidden original path must not suppress the visible moved match,
    # even when its contents no longer contain the quoted support.
    write('docs/guide.md', 'sealed', GUIDE.replace('Run the installer twice.', 'Run it once.'))
    assert visible() == before
    history = call('explore_link', root=memory, history=True)
    assert len(history['items']) == 1 and history['skipped']['stale'] == 1
    with closing(connections.open_db(base)) as conn:
        delete_document(conn, WS, 'docs/guide.md')
        conn.commit()
    history = call('explore_link', root=memory, history=True)
    assert len(history['items']) == 1 and history['skipped']['stale'] == 1
    with closing(connections.open_db(base)) as conn:
        delete_document(conn, WS, 'archive/copy.md')
        conn.commit()
    assert visible() == before
    assert len(call('explore_link', root=memory, history=True)['items']) == 2


def test_each_item_names_its_own_followable_connections(served):
    """A citation between returned memories reads as out on the citer and in on
    the cited; a memory with nothing to follow carries no connection field."""
    tools, base, store = served
    recall = tools['recall']
    cited = _remember(store, base, 'The installer writes its log beside the binary.')
    citer = _remember(store, base, 'The installer log proves the second run.', CitationInput(cited))
    both = _remember(store, base, 'The installer guide says to run twice.',
                     CitationInput(GUIDE_ID, target_quote='Run the installer twice.'), CitationInput(citer))
    packet = _recall(recall)
    connections = {item['id']: item.get('links') for item in packet['items']}
    assert connections == {
        shown(cited): {'cites': 'in'}, shown(citer): {'cites': 'both'}, shown(both): {'cites': 'out'},
    }
    plain = _remember(store, base, 'An installer fact with no links.')
    flags, found = _support([plain], store)
    assert (flags, found) == ({}, {})


def _support(references, store):
    from daecore.server.reads.links import reader_access, recall_support

    access, _notices = reader_access('all', cwd=None)
    return recall_support(references, searcher=serving_context().searcher(allow_build=False),
                          get_store=lambda: store, access=access)


def test_imported_citation_does_not_advertise_a_retired_target_while_its_file_still_matches(served, tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace

    from daecore.evidence_identity import EvidenceKind, derive
    from daecore.memory.consent import consent_state
    from daecore.memory.records.citations import (
        CitationTarget,
        DocumentTarget,
        build_citation_entry,
    )
    from daecore.memory.records.coordinates import Origin
    from daecore.memory.records.origin_rights import (
        CONTENT_HASH_KEY,
        IMPORTED_SOURCE_UID_KEY,
        SOURCE_ID_KEY,
        SOURCE_PATH_KEY,
        SOURCE_RELATIVE_PATH_KEY,
    )
    from daecore.sync.consent import grant_install_sources
    from daecore.time_utils import utc_now
    from tests._helpers.memory_state import set_exact_record_state
    from tests._helpers.records import make_record

    tools, base, store = served
    folder = tmp_path / 'notes'
    folder.mkdir()
    text = '# Notes\n\nThe installer writes its log beside the binary.\n'
    (folder / 'raw_memories.md').write_bytes(text.encode())
    grant_install_sources([SimpleNamespace(kind='codex', consent_key='imported:codex', workspace_id=None,
                                           path=folder, segment_key='', files=())])
    consent = consent_state()
    scope = consent['imported:codex']['source_id']
    digest = hashlib.sha256(text.encode()).hexdigest()
    uid = 'test-imported-target'
    imported = make_record(text, id=derive(EvidenceKind.IMPORTED, uid), origin=Origin.IMPORTED,
                           origin_subtype='codex', metadata={
        IMPORTED_SOURCE_UID_KEY: uid, SOURCE_ID_KEY: scope,
        SOURCE_RELATIVE_PATH_KEY: 'raw_memories.md', CONTENT_HASH_KEY: 'sha256:' + digest,
        SOURCE_PATH_KEY: str(folder / 'raw_memories.md'),
    })
    citer = make_record('The installer has a log we can check.')
    citation = build_citation_entry(source_record=citer, source_quote=None, target_quote=None, now=utc_now(),
                                    target=CitationTarget(id=imported.id, content=text, document=DocumentTarget(
                                        scope, 'raw_memories.md', outline_document(text, markdown=True), digest, near=text)))
    citer = replace(citer, citations=[citation])
    set_exact_record_state(store, [citer, imported])
    with closing(connections.open_db(base)) as conn:
        for record in (imported, citer):
            index_projection.project_record(conn, record, [1., 0., 0.], consent=consent)
        conn.commit()
    assert _support([citer.id], store) == ({}, {citer.id: {'cites': 'out'}})
    # Canonical retirement is visible before projection removes the old passage.
    set_exact_record_state(store, [citer, replace(imported, invalid_at=utc_now())])
    walked = shown_packet(tools['explore_link'](root=citer.id, workspaces='all', direction='outgoing'))
    assert walked['ok'] and len(walked['items']) == 1
    assert _support([citer.id], store) == ({}, {})


def test_connection_reads_stay_batched_as_more_items_are_returned(served, monkeypatch):
    """Connections are read in a fixed number of statements, not one walk per item."""
    from daecore.server.reads import links

    _tools, base, store = served
    statements = []
    snapshot = links.link_snapshot

    @contextmanager
    def traced(*args, **kwargs):
        with snapshot(*args, **kwargs) as pair:
            pair[0].set_trace_callback(statements.append)
            try:
                yield pair
            finally:
                pair[0].set_trace_callback(None)

    monkeypatch.setattr(links, 'link_snapshot', traced)
    memories = [_remember(store, base, f'Installer note {number} cites the guide.',
                          CitationInput(GUIDE_ID, target_quote='Run the installer twice.')) for number in range(8)]
    counts = []
    for returned in (memories[:2], memories):
        statements.clear()
        _flags, found = _support(returned, store)
        assert found == {memory: {'cites': 'out'} for memory in returned}
        counts.append(len(statements))
    assert counts[0] == counts[1], counts


@pytest.mark.parametrize('file_count', [2, 20])
def test_corpus_link_hints_use_two_reads_for_the_whole_result_set(served, monkeypatch, file_count):
    from daecore.server.reads import links
    from tests._helpers.chunks import make_chunk, project_chunks

    _tools, base, store = served
    references, expected = [], {}
    with closing(connections.open_db(base)) as conn:
        for number in range(file_count):
            path = f'docs/file-{number}.md'
            body = ('See [guide](guide.md).', 'See [missing](missing.md).',
                    'See [web](https://example.com).', 'No written link.')[number % 4]
            text = f'# File {number}\n\n{body}\n'
            write_document(conn, IndexedDocument(
                workspace_id=WS, source_path=path, corpus_state='live',
                input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
            ))
            chunk, = project_chunks([make_chunk(text, source_path=path)])
            rowid = chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[.25] * 3, now_epoch=0)
            reference = conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0]
            references.append(reference)
            if number % 4 < 2:
                # This is written-link presence, not proof the target resolves.
                expected[reference] = {'links_to': 'out'}
        conn.commit()
    statements = []
    snapshot = links.link_snapshot

    @contextmanager
    def traced(*args, **kwargs):
        with snapshot(*args, **kwargs) as pair:
            pair[0].set_trace_callback(statements.append)
            try:
                yield pair
            finally:
                pair[0].set_trace_callback(None)

    monkeypatch.setattr(links, 'link_snapshot', traced)
    assert _support(references, store) == ({}, expected)
    reads = [sql for sql in statements if 'FROM document_links' in sql
             or 'SELECT id, workspace_id, source_path' in sql]
    assert len(reads) == 2, reads


def test_a_citer_the_reader_may_not_see_gives_no_incoming_connection(served, tmp_path):
    import dataclasses
    from types import SimpleNamespace

    from daecore.memory.consent import consent_state
    from daecore.memory.records.citations import (
        CitationTarget,
        build_citation_entry,
        record_binding,
    )
    from daecore.memory.records.coordinates import Origin
    from daecore.sync.consent import grant_install_sources
    from daecore.time_utils import utc_now
    from tests._helpers.annotations import make_annotation
    from tests._helpers.memory_state import set_exact_record_state
    from tests._helpers.records import make_record

    _tools, base, store = served
    cited = _remember(store, base, 'The installer writes its log beside the binary.')
    target = store.get(cited)

    def imported_citer(content, source_id):
        record = make_record(content, origin=Origin.IMPORTED, origin_subtype='codex',
                             metadata={'_daecore_source_id': source_id})
        entry = build_citation_entry(
            source_record=record, target=CitationTarget(id=target.id, content=target.content,
                                                        binding=record_binding(target)),
            source_quote=None, target_quote=None, now=utc_now(),
        )
        return dataclasses.replace(record, metadata={
            **record.metadata, 'annotations': [make_annotation('It relies on the log.', citations=[entry])],
        })

    hidden = imported_citer('A note from a source never connected.', 'src_' + '0' * 32)
    set_exact_record_state(store, [store.get(cited), hidden])
    assert _support([cited], store) == ({}, {})
    grant_install_sources([SimpleNamespace(kind='codex', consent_key='imported:codex', workspace_id=None,
                                           path=tmp_path / 'native-memory', segment_key='', files=())])
    admitted = imported_citer('A note from a connected source.', consent_state()['imported:codex']['source_id'])
    set_exact_record_state(store, [store.get(cited), hidden, admitted])
    assert _support([cited], store) == ({}, {cited: {'cites': 'in'}})
