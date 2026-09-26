"""Recall's support flags and links hint: the only additions links make to a recall response."""
from __future__ import annotations

import hashlib
import json
from contextlib import closing, contextmanager
from typing import get_type_hints

import pytest
from pydantic import TypeAdapter

from daecore import storage
from daecore.documents import outline_document
from daecore.memory import index_projection
from daecore.memory.citations import CitationInput
from daecore.server.lifecycle import get_context as serving_context
from daecore.server.search.links import LINKS_HINT, SUPPORT_HINT
from daecore.storage.documents import IndexedDocument, document_id, write_document
from tests._helpers.document_targets import document_target
from tests._helpers.evidence_ids import shown
from tests._server_test_helpers import _BASIC_TOML, configured_server

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

WS = 'ws-test'
# The quoted words' section and the rest of the file, apart.
GUIDE = '# Guide\n\nRun the installer twice.\n\n## Logs\n\nKeep the logs.\n'
GUIDE_ID = document_id(WS, 'docs/guide.md')


def _resolve(reference):
    return document_target(reference, GUIDE, scope=WS, path='docs/guide.md') if reference == GUIDE_ID else None


def _write(base, text):
    with closing(storage.open_db(base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/guide.md', corpus_state='live',
            input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
        ))
        conn.commit()


@pytest.fixture
def served(monkeypatch):
    """The registered recall over a real store and a real serving index holding the guide."""
    from daecore.memory.store import MemoryStore
    from daecore.storage import index_generations as gens
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
    from tests._helpers.execution_profile import stamp_embedding_execution

    server, _ = configured_server(_BASIC_TOML)
    with closing(MemoryStore(serving_context().config())) as provisioned:
        provisioned.list_events()
    base = serving_context().config().index_path
    with closing(storage.open_db(base)) as conn:
        storage.init_schema(conn, embed_dim=3)
        stamp_build_contract_meta(conn, character_geometry())
        stamp_embedding_execution(conn)
        conn.commit()
    _write(base, GUIDE)
    monkeypatch.setattr(storage, 'infer_embed_dim', lambda _model: 3)
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    monkeypatch.setattr(serving_context(), 'embed', lambda query: [(query, [1., 0., 0.])])
    monkeypatch.setattr('daecore.observability.query_log.append_recall', lambda **_kwargs: None)
    functions = {entry.name: entry.fn for entry in server.mcp._tool_manager.list_tools()}
    with gens.generation_lease(base):
        yield functions, base, serving_context().memory_store(prepare=False)


def _remember(store, base, content, *citations):
    record = store.remember(content, citations=citations, corpus_resolver=_resolve).record
    with closing(storage.open_db(base)) as conn:
        index_projection.project_record(conn, store.get(record.id), [1., 0., 0.])
        conn.commit()
    return record.id


def _recall(recall, query='installer') -> dict:
    result = recall(query, workspaces='all')
    packet = json.loads(result.content[0].text)
    assert TypeAdapter(get_type_hints(recall)['return']).validate_python(packet, strict=True) == packet
    return packet


def _order(packet):
    return [(item['id'], item['rank']) for item in packet['items']]


def _without_links(result) -> tuple[dict, list[str]]:
    """A recall result with the links additions and the timing taken out: its
    packet, and the text of every other block."""
    packet = json.loads(result.content[0].text)
    packet.pop('links_hint', None)
    packet.pop('duration_ms')
    for item in packet['items']:
        item.pop('support', None)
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
    assert before['links_hint'] == LINKS_HINT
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
    assert gone['links_hint'] == LINKS_HINT + SUPPORT_HINT
    # The flags are additions only: the same items in the same places.
    assert _order(changed) == _order(before) == _order(gone)


def test_links_add_only_the_hint_and_the_flags(served, monkeypatch):
    tools, base, store = served
    recall = tools['recall']
    _remember(store, base, 'The installer runs twice.', CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    _remember(store, base, 'The installer guide is short.', CitationInput(GUIDE_ID))
    _remember(store, base, 'The installer has no flags of its own.')
    _write(base, GUIDE.replace('Run the installer twice.', 'Run the installer once.'))
    linked = recall('installer', workspaces='all')
    assert json.loads(linked.content[0].text)['links_hint'] == LINKS_HINT + SUPPORT_HINT
    monkeypatch.setattr('daecore.server.search.links.recall_support', lambda *_args, **_kwargs: ({}, False))
    plain = recall('installer', workspaces='all')
    assert 'links_hint' not in json.loads(plain.content[0].text)
    assert _without_links(linked) == _without_links(plain)


def test_an_unreadable_support_is_said_and_changes_nothing_else(served, monkeypatch):
    tools, base, store = served
    recall = tools['recall']
    _remember(store, base, 'The installer runs twice.', CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    monkeypatch.setattr('daecore.server.search.links.recall_support', lambda *_args, **_kwargs: ({}, False))
    plain = recall('installer', workspaces='all')

    def unreadable(*_args, **_kwargs):
        raise RuntimeError('the index went away')

    monkeypatch.setattr('daecore.server.search.links.recall_support', unreadable)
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
    from daecore.server.search import links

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
    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from tests._helpers.chunks import make_chunk, project_chunks

    tools, base, _store = served
    recall = tools['recall']
    text = GUIDE + '\nSee [the notes](notes.md).\n'
    _write(base, text)
    with closing(storage.open_db(base)) as conn:
        [chunk] = project_chunks([make_chunk(text, source_path='docs/guide.md', workspace_id=WS)])
        storage.insert_chunk(conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=0)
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
    assert packet['ok'] and len(packet['items']) == 1
    assert packet['items'][0]['id'].startswith('corp_') and packet['links_hint'] == LINKS_HINT
    assert not snapshots, f'{len(snapshots)} canonical snapshots for a corpus-only result'


def test_recall_checks_for_written_links_without_loading_link_text(served, monkeypatch):
    from daecore.server.search import links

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
    assert len(packet['items']) == 2 and packet['links_hint'] == LINKS_HINT
    reads = [sql for sql in statements if 'FROM memory_links' in sql]
    assert len(reads) == 1 and reads[0].startswith('SELECT 1 ') and 'LIMIT 1' in reads[0], reads


def test_recall_does_not_hint_at_links_in_an_older_annotation_revision(served):
    from daecore.memory.correction import annotate_record, edit_annotation

    tools, base, store = served
    recall = tools['recall']
    memory = _remember(store, base, 'An installer observation.')
    annotate_record(store, memory, content='Read [the guide](docs/guide.md).')
    with closing(storage.open_db(base)) as conn:
        index_projection.project_links(conn, store.get(memory))
        conn.commit()
    assert _recall(recall)['links_hint'] == LINKS_HINT
    [note] = store.get(memory).metadata['annotations']
    edit_annotation(store, memory, annotation_event_id=note['event_id'], annotation_revision=note['revision'],
                    content='The installer observation is still useful.')
    assert 'links_hint' not in _recall(recall)


def test_a_probably_moved_citation_stays_flagged_until_it_is_cited_again(served):
    from daecore.memory.citations import citations_revision_for
    from daecore.storage.documents import delete_document

    tools, base, store = served
    recall = tools['recall']
    memory = _remember(store, base, 'The installer runs twice.',
                       CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    moved_id = document_id(WS, 'docs/archive/guide.md')
    with closing(storage.open_db(base)) as conn:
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
    with closing(storage.open_db(base)) as conn:
        index_projection.project_links(conn, store.get(memory))
        conn.commit()
    (item,) = _recall(recall)['items']
    assert 'support' not in item


def test_hidden_copies_do_not_change_default_tools_but_history_can_see_them(served):
    from daecore.storage.documents import delete_document

    tools, base, store = served
    recall = tools['recall']
    memory = _remember(store, base, 'The installer runs twice.',
                       CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))

    def call(name, **arguments):
        packet = json.loads(tools[name](workspaces='all', **arguments).content[0].text)
        assert packet['ok'], packet
        return packet

    def write(path, state, text=GUIDE):
        with closing(storage.open_db(base)) as conn:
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
            'counts': call('fetch_stats', filters={'id_prefix': ['mem_']})['links']['citations'],
            'inspect': call('inspect', id=memory, links=True)['inspection']['links']['items'],
            'walk': {key: walk[key] for key in ('items', 'skipped', 'status')},
        }

    with closing(storage.open_db(base)) as conn:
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
    with closing(storage.open_db(base)) as conn:
        delete_document(conn, WS, 'docs/guide.md')
        conn.commit()
    history = call('explore_link', root=memory, history=True)
    assert len(history['items']) == 1 and history['skipped']['stale'] == 1
    with closing(storage.open_db(base)) as conn:
        delete_document(conn, WS, 'archive/copy.md')
        conn.commit()
    assert visible() == before
    assert len(call('explore_link', root=memory, history=True)['items']) == 2
