"""explore_link through the registered MCP tool: pages, cursors, refusals and the packet contract."""
from __future__ import annotations

import hashlib
import json
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import get_type_hints

import pytest
from pydantic import TypeAdapter

from daecore.documents.identity import document_id, heading_id
from daecore.documents.outline import outline_document
from daecore.memory import index_projection
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.records.citations import CitationInput
from daecore.server.lifecycle import get_context as serving_context
from daecore.server.refusals import next_step
from daecore.storage.index import chunk_projection, connections, model_policy
from daecore.storage.index.document_writers import IndexedDocument, write_document
from tests._helpers.document_targets import document_target
from tests._helpers.evidence_ids import shown
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.replies import rendered, shown_packet
from tests._helpers.serving_index import generation_lease_when_free
from tests._server_test_helpers import _BASIC_TOML, configured_server

WS = 'ws-test'
GUIDE = '# Guide\n\nRun the installer twice.\n\n## Usage\n\nUse it daily.\n'
GUIDE_ID = document_id(WS, 'docs/guide.md')
# The heading holding the quoted words, where their citations land.
INSTALL = heading_id(WS, 'docs/guide.md', ('Guide',), 0)


def _resolve(reference):
    return document_target(reference, GUIDE, scope=WS, path='docs/guide.md') if reference == GUIDE_ID else None


@pytest.fixture
def tool(monkeypatch):
    """The registered explore_link tool over a real store and a real serving index."""
    from daecore.memory.store import MemoryStore
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
    from tests._helpers.execution_profile import stamp_embedding_execution

    server, _ = configured_server(_BASIC_TOML)
    # Provision the store without starting a projector; the test projects itself.
    with closing(MemoryStore(serving_context().config())) as provisioned:
        provisioned.list_events()
    base = serving_context().config().index_path
    with closing(connections.open_db(base)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        stamp_build_contract_meta(conn, character_geometry())
        stamp_embedding_execution(conn)
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/guide.md', corpus_state='live',
            input_sha256=hashlib.sha256(GUIDE.encode()).hexdigest(), outline=outline_document(GUIDE, markdown=True),
        ))
        conn.commit()
    monkeypatch.setattr(model_policy, 'infer_embed_dim', lambda _model: 3)
    functions = {entry.name: entry.fn for entry in server.mcp._tool_manager.list_tools()}
    with generation_lease_when_free(base):
        yield SimpleNamespace(
            explore=functions['explore_link'], inspect=functions['inspect'], base=base,
            update_citations=functions['update_citations'], store=serving_context().memory_store(prepare=False),
        )


def _citing(tool, count):
    """``count`` memories citing the guide, projected into the index."""
    ids = []
    with closing(connections.open_db(tool.base)) as conn:
        for number in range(count):
            record = tool.store.remember(
                f'Installs run twice, note {number}.', corpus_resolver=_resolve,
                citations=(CitationInput(GUIDE_ID, target_quote='Run the installer twice.'),),
            ).record
            index_projection.project_record(conn, tool.store.get(record.id), [0.25] * 3)
            ids.append(record.id)
        conn.commit()
    return ids


def _packet(tool, **arguments) -> dict:
    result = tool.explore(workspaces='all', **arguments)
    packet = shown_packet(result)
    assert TypeAdapter(get_type_hints(tool.explore)['return']).validate_python(packet, strict=True) == packet
    assert packet['tool'] == 'explore_link' and result.is_error is (not packet['ok'])
    return packet


def test_a_walk_serves_its_page_in_one_validated_packet(tool):
    (memory,) = _citing(tool, 1)
    packet = _packet(tool, root=memory)
    # Responses name items by their short form, and the root is echoed that way.
    memory, install = shown(memory), shown(INSTALL)
    assert packet['ok'] and packet['root'] == memory
    assert (packet['complete'], packet.get('cursor'), packet.get('links_changed', False)) == (True, None, False)
    items = {item['id']: item for item in packet['items']}
    assert set(items) == {memory, install}
    assert packet['links'] == [(memory, 'cites', install, {'quote': 'Run the installer twice.'})]
    assert 'via' not in items[install] and items[install]['depth'] == 1
    assert (items[install]['source_path'], items[install]['section_path']) == ('docs/guide.md', ['Guide'])
    assert items[install]['content'].startswith('Run the installer twice.')


@pytest.mark.parametrize('extension', ['pdf', 'docx', 'pptx', 'html'])
def test_extracted_document_walk_is_compact_and_inspection_keeps_source_metadata(tool, extension):
    from daecore.memory.evidence_inspection import inspect_evidence
    path = f'docs/extracted.{extension}'
    from tests._helpers.extracted_documents import native_outline

    extraction = {'format': extension, 'class': 'native_text', 'contract': 2, 'input_sha256': 'a' * 64,
                  'sections': [{'heading': 'Guide', 'location': {'page': 1}}]}
    with closing(connections.open_db(tool.base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path=path, corpus_state='live', input_sha256='a' * 64,
            outline=native_outline(extension, 'Guide', 'Run the installer twice.', {'page': 1}),
            extraction=extraction,
        ))
        conn.commit()
    packet = _packet(tool, root=path + '#guide')
    assert packet['ok'], packet
    item = packet['items'][0]
    assert item['source_path'] == path and item['section_path'] == ['Guide']
    assert 'source_document' not in item
    with closing(connections.open_db(tool.base)) as conn:
        inspected = inspect_evidence(heading_id(WS, path, ('Guide',), 0), index_conn=conn)
    source = inspected['document']['source_document']
    assert source == {key: value for key, value in extraction.items() if key != 'sections'} | {'locations': [{'page': 1}]}


@pytest.mark.parametrize('short', [False, True])
def test_a_passage_in_an_archive_folder_is_an_ordinary_root(tool, short):
    from tests._helpers.chunks import make_chunk, project_chunks

    path = 'archive/old.md'
    with closing(connections.open_db(tool.base)) as conn:
        (chunk,) = project_chunks([make_chunk('Old evidence.', source_path=path)])
        rowid = chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[0.25] * 3, now_epoch=0)
        passage = conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0]
        write_document(conn, IndexedDocument(workspace_id=WS, source_path=path, corpus_state='live',
                                            input_sha256=hashlib.sha256(b'Old evidence.').hexdigest(),
                                            outline=outline_document('Old evidence.', markdown=True)))
        conn.commit()
    root = shown(passage) if short else passage
    packet = _packet(tool, root=root)
    assert packet['ok'], packet
    assert 'archived' not in packet['items'][0]
    assert packet['items'][0]['id'] == shown(passage)
    assert packet['items'][0]['content'] == 'Old evidence.'


def _indexed_passage(tool, path, words, *, outline):
    """Index one file with a passage of ``words`` and return the passage's id."""
    from tests._helpers.chunks import make_chunk, project_chunks, source_map

    with closing(connections.open_db(tool.base)) as conn:
        (chunk,) = project_chunks([make_chunk(
            words, source_path=path, workspace_id=WS,
            source_map=source_map(outline.text, words) if outline is not None else None,
        )])
        rowid = chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[0.25] * 3, now_epoch=0)
        passage = conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0]
        write_document(conn, IndexedDocument(workspace_id=WS, source_path=path, corpus_state='live',
                                             input_sha256=hashlib.sha256(words.encode()).hexdigest(),
                                             outline=outline, record_units=(words,) if outline is None else None))
        conn.commit()
    return passage


@pytest.mark.parametrize(('text', 'heading'), [
    ('# Guide\n\n## Steps\n\nFirst the long part.\n\n## Later\n\nOther words.\n', ('Guide', 'Steps')),
    ('First the long part.\n', None),
])
def test_structure_takes_a_passage_to_what_holds_its_words(tool, text, heading):
    from daecore.memory.evidence_inspection import inspect_evidence

    path = 'docs/long.md'
    passage = _indexed_passage(tool, path, 'First the long part.', outline=outline_document(text, markdown=True))
    holder = document_id(WS, path) if heading is None else heading_id(WS, path, heading, 0)

    assert len(_packet(tool, root=passage)['items']) == 1
    packet = _packet(tool, root=passage, kinds=['contains', 'next'], max_depth=1)
    assert packet['ok'], packet
    (_root, reached) = packet['items']
    assert reached['id'] == shown(holder)
    assert packet['links'] == [(shown(holder), 'contains', shown(passage))]
    # The id the walk hands over reads the whole section.
    with closing(connections.open_db(tool.base)) as conn:
        assert 'First the long part.' in inspect_evidence(holder, index_conn=conn)['document']['content']


def test_structure_keeps_a_records_passage_in_place(tool):
    # A records file has no outline, so its passages stay the way to read it.
    passage = _indexed_passage(tool, 'data/rows.jsonl', '{"note": "first"}', outline=None)

    packet = _packet(tool, root=passage, kinds=['contains', 'next'], max_depth=1)
    assert packet['ok'], packet
    assert packet['complete'] is True
    assert [item['id'] for item in packet['items']] == [shown(passage)]


def test_a_missing_file_root_is_not_available(tool):
    missing = _packet(tool, root='docs/missing.md')
    assert missing['code'] == 'not_indexed' and 'history' not in missing['action']


@pytest.mark.parametrize('source', [False, True])
def test_walk_rendering_has_the_shared_evidence_policy(tool, source):
    from daecore.server.rendering import EVIDENCE_LINE, SOURCE_EVIDENCE_LINE
    from tests._helpers.replies import rendered

    root = 'docs/guide.md' if source else tool.store.remember('A memory with no links.').record.id
    packet = rendered(tool.explore(root=root, workspaces='all'))
    assert packet['evidence_policy'] == (SOURCE_EVIDENCE_LINE if source else EVIDENCE_LINE)


def test_a_file_names_its_workspace_by_public_name(tool):
    from tests._helpers.replies import rendered

    reply = rendered(tool.explore(root='docs/guide.md', workspaces='all'))
    assert {item['workspace'] for item in reply['items'] if 'source_path' in item} == {'test'}
    assert 'workspace_id' not in json.dumps(reply)


def test_a_walk_that_reaches_nothing_says_so_plainly(tool):
    with closing(connections.open_db(tool.base)) as conn:
        record = tool.store.remember('A lone note with nothing to follow.').record
        index_projection.project_record(conn, tool.store.get(record.id), [0.25] * 3)
        conn.commit()
    packet = _packet(tool, root=record.id)
    assert (packet['ok'], packet['outcome'], packet['complete']) == (True, 'empty', True)
    assert packet['note'] == 'No links were followed from this item.'
    assert [item['id'] for item in packet['items']] == [shown(record.id)]
    (memory,) = _citing(tool, 1)
    walked = _packet(tool, root=memory)
    assert walked['outcome'] == 'served' and 'note' not in walked


def test_record_files_return_a_path_and_passage_roots_return_the_named_content(tool):
    from tests._helpers.chunks import make_chunk, project_chunks

    path = 'events.jsonl'
    contents = ['The first event returned by recall.', 'The second event returned by recall.']
    passages = []
    with closing(connections.open_db(tool.base)) as conn:
        write_document(conn, IndexedDocument(workspace_id=WS, source_path=path, corpus_state='live',
                                             input_sha256=hashlib.sha256(b'events').hexdigest(), outline=None,
                                             record_units=tuple(contents)))
        for content in contents:
            (chunk,) = project_chunks([make_chunk(content, source_path=path, workspace_id=WS)])
            rowid = chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[0.25] * 3, now_epoch=0)
            passages.append(conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0])
        conn.commit()
    (file,) = _packet(tool, root=document_id(WS, path))['items']
    assert file['source_path'] == path and 'excerpt' not in file
    for passage, content in zip(passages, contents, strict=True):
        (named,) = _packet(tool, root=passage)['items']
        assert (named['source_path'], named['id'], named['content']) == (path, shown(passage), content)


def test_a_walk_continues_by_cursor_and_restarts_when_access_changes(tool):
    from daecore.sync.consent import grant_install_sources

    citing = _citing(tool, 65)
    first = _packet(tool, root='docs/guide.md', direction='in')
    assert first['complete'] is False and first['cursor']
    second = _packet(tool, root='docs/guide.md', direction='in', cursor=first['cursor'])
    assert second['complete'] is True and 'cursor' not in second
    reached = [item['id'] for item in first['items'] + second['items']]
    assert set(reached) == {shown(GUIDE_ID), *map(shown, citing)} and len(reached) == len(set(reached))
    # The same cursor under other access starts over rather than guessing.
    again = _packet(tool, root='docs/guide.md', direction='in')
    grant_install_sources([SimpleNamespace(
        kind='codex', consent_key='imported:codex', workspace_id=None,
        path=Path(serving_context().config().index_path).parent / 'native-memory', segment_key='', files=(),
    )])
    refused = _packet(tool, root='docs/guide.md', direction='in', cursor=again['cursor'])
    assert (refused['ok'], refused['code']) == (False, 'scope_changed')
    assert refused['action'] == next_step(refused['code']).action


@pytest.mark.parametrize('groups', [7, 14], ids=['final-page', 'partial-page'])
def test_a_refused_packet_does_not_consume_its_continuation(tool, monkeypatch, groups):
    from dataclasses import replace

    from daecore.workspace.registry import load_registry
    from tests._helpers.workspace_registry import save_registry

    groups_cited, expected = [], set()
    for group in range(groups):
        leaves = [tool.store.remember(f'Group {group}, leaf {number}.').record.id for number in range(8)]
        cited = tool.store.remember(f'Group {group} root.', citations=tuple(CitationInput(item) for item in leaves)).record.id
        groups_cited.append(cited)
        expected.update([cited, *leaves])
    root = tool.store.remember('Every group.', citations=tuple(CitationInput(item) for item in groups_cited)).record.id
    expected.add(root)
    registry = load_registry()
    entry = registry.get(WS)
    monkeypatch.setattr('daecore.server.tools.explore.extract_request_cwd', lambda _ctx: entry.root_path)

    def rename(name):
        save_registry(replace(registry, workspaces=(replace(entry, disabled=True, display_name=name),)))

    def page(cursor=None):
        return shown_packet(tool.explore(root=root, direction='out', max_depth=2, workspaces='current',
                                         cursor=cursor))

    rename('disabled workspace')
    first = page()
    assert first['ok'] and first['complete'] is False
    # Workspace names have no length limit; this notice exceeds the packet
    # budget without changing the reader's access or the walk's request.
    rename('long workspace name ' * 2000)
    refused = page(first['cursor'])
    assert not refused['ok'] and refused['code'] == 'response_limit'
    rename('disabled workspace')
    last = page(first['cursor'])
    assert last['ok'] and last['complete'] is (groups == 7)
    found = [item['id'] for item in first['items'] + last['items']]
    if last.get('cursor'):
        last = page(last['cursor'])
        assert last['ok'] and last['complete'] is True
        found.extend(item['id'] for item in last['items'])
    assert set(found) == set(map(shown, expected)) and len(found) == len(expected)


def test_a_change_the_reader_cannot_see_leaves_the_walk_unchanged(tool):
    """A document the reader may not see, owned by a workspace registered
    inside this one, is written while a walk continues. Even when it links the
    root, the continuation shows exactly what it would have shown without it,
    and the walk is not marked as changed."""
    from dataclasses import replace

    from daecore.workspace.registry import WorkspaceEntry, load_registry
    from tests._helpers.workspace_registry import save_registry

    registry = load_registry()
    entry = registry.get(WS)
    save_registry(replace(registry, workspaces=(
        entry, WorkspaceEntry('ws-inner', 'inner', entry.root_path + '/vendor/inner'),
    )))
    from tests._authority_fixtures import sync_authority_with_registry

    sync_authority_with_registry()
    _citing(tool, 65)

    def continuation(change=None):
        first = _packet(tool, root='docs/guide.md', direction='in')
        assert first['complete'] is False and first.get('links_changed', False) is False
        if change is not None:
            path, target = change
            text = f'# Notes\n\nSee [the guide]({target}).\n'
            with closing(connections.open_db(tool.base)) as conn:
                write_document(conn, IndexedDocument(
                    workspace_id=WS, source_path=path, corpus_state='live',
                    input_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    outline=outline_document(text, markdown=True),
                ))
                conn.commit()
        page = _packet(tool, root='docs/guide.md', direction='in', cursor=first['cursor'])
        return {key: page.get(key) for key in ('items', 'links', 'counts', 'levels', 'attention', 'skipped', 'complete', 'links_changed')}

    control = continuation()
    assert continuation(('vendor/inner/notes.md', '../../docs/guide.md')) == control
    # A change the reader can see still marks the walk.
    assert continuation(('docs/new.md', 'guide.md'))['links_changed'] is True


def test_a_saved_walk_with_unavailable_evidence_returns_a_restart_instruction(tool):
    from daecore.storage.index.document_writers import delete_document

    _citing(tool, 65)
    first = _packet(tool, root='docs/guide.md', direction='in')
    assert first['complete'] is False and first['cursor']
    with closing(connections.open_db(tool.base)) as conn:
        delete_document(conn, WS, 'docs/guide.md')
        conn.commit()
    refused = _packet(tool, root='docs/guide.md', direction='in', cursor=first['cursor'])
    assert (refused['ok'], refused['code'], refused['retryable']) == (False, 'path_changed', False)
    assert refused['action'] == next_step(refused['code']).action
    # Restarting is the agent's to do, so the walk refuses rather than reports a failure.
    assert refused['outcome'] == 'refused'


@pytest.mark.parametrize('surface', ['walk', 'inspect'])
def test_link_pages_continue_after_native_sync_bookkeeping(tool, surface):
    from daecore.memory.consent import record_import_complete
    from daecore.sync.consent import grant_install_sources

    source = SimpleNamespace(
        kind='codex', consent_key='imported:codex', workspace_id=None,
        path=Path(serving_context().config().index_path).parent / 'native-memory', segment_key='', files=(),
    )
    grant_install_sources([source])
    assert record_import_complete([source], imported_count=0)
    citing = _citing(tool, 65 if surface == 'walk' else 40)
    if surface == 'walk':
        first = _packet(tool, root='docs/guide.md', direction='in')
        cursor = first['cursor']
    else:
        first = _links(tool, INSTALL)
        cursor = first['inspection']['links']['continuation']
    assert first['ok'] and cursor
    assert record_import_complete([source], imported_count=7)
    if surface == 'walk':
        second = _packet(tool, root='docs/guide.md', direction='in', cursor=cursor)
        assert second['ok'], second
        pages = [first, second]
        for _ in range(3):
            if 'cursor' not in pages[-1]:
                break
            pages.append(_packet(tool, root='docs/guide.md', direction='in', cursor=pages[-1]['cursor']))
            assert pages[-1]['ok'], pages[-1]
        assert pages[-1]['complete'] is True and 'cursor' not in pages[-1]
        reached = [row['id'] for page in pages for row in page['items']]
        assert set(reached) == {shown(GUIDE_ID), *map(shown, citing)} and len(reached) == len(set(reached))
    else:
        second = _links(tool, INSTALL, cursor=cursor)
        assert second['ok'], second
        rows = first['inspection']['links']['items'] + second['inspection']['links']['items']
        assert {row['item'] for row in rows} == set(map(shown, citing))
        assert second['inspection']['links']['continuation'] is None


def test_link_access_ignores_workspace_observations_but_tracks_roots(tool):
    from dataclasses import replace

    from daecore.server.reads.links import link_access
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    before = link_access((WS,), registry, {})
    observed = replace(registry, workspaces=[replace(
        entry, availability='missing', missing_since=1.0, availability_revision=entry.availability_revision + 1,
    ) for entry in registry.workspaces])
    assert link_access((WS,), observed, {}).epoch == before.epoch
    changed = replace(registry, workspaces=[replace(entry, root_path=entry.root_path + '-moved')
                                          for entry in registry.workspaces])
    assert link_access((WS,), changed, {}).epoch != before.epoch


@pytest.mark.parametrize(('arguments', 'code'), [
    ({'root': ''}, 'invalid_request'),
    ({'root': 'docs/guide.md', 'direction': 'sideways'}, 'invalid_request'),
    ({'root': 'docs/guide.md', 'max_depth': 4}, 'invalid_request'),
    ({'root': 'docs/missing.md'}, 'not_indexed'),
    ({'root': 'docs/guide.md', 'cursor': 'not-a-cursor'}, 'invalid_cursor'),
])
def test_each_refusal_names_its_reason(tool, arguments, code):
    packet = _packet(tool, **arguments)
    assert (packet['ok'], packet['code'], packet['retryable']) == (False, code, False)


@pytest.mark.parametrize('root', ['docs/SECRET-7f3a.md', 'docs/guide.md#SECRET-7f3a', 'mem_SECRET-7f3a'])
def test_a_walk_refusal_names_the_root_field_without_repeating_it(tool, root):
    packet = _packet(tool, root=root)
    assert packet['ok'] is False and 'SECRET' not in json.dumps(packet), packet


@pytest.mark.parametrize('surface', ['walk', 'inspect'])
def test_an_unavailable_index_refuses_retryably(tool, monkeypatch, surface):
    monkeypatch.setattr(serving_context(), 'searcher', lambda **_kwargs: None)
    packet = _packet(tool, root='docs/guide.md') if surface == 'walk' else _links(tool, GUIDE_ID)
    assert (packet['code'], packet['retryable']) == ('links_unavailable', True)


def test_link_reads_without_a_memory_store_still_serve_documents(tool, monkeypatch):
    monkeypatch.setattr(serving_context(), 'memory_store', lambda **_kwargs: None)
    for root in ('docs/guide.md', GUIDE_ID, GUIDE_ID[:12]):
        walked = _packet(tool, root=root)
        assert walked['ok'] and walked['items'][0]['id'] == shown(GUIDE_ID)
    missing_walk = _packet(tool, root='mem_12345678')
    assert (missing_walk['ok'], missing_walk['code']) == (False, 'not_found')
    inspected = _links(tool, GUIDE_ID[:12])
    assert inspected['ok'] and inspected['inspection']['links']['of']['id'] == shown(GUIDE_ID)
    missing = _links(tool, 'mem_12345678')
    assert (missing['ok'], missing['code'], missing['outcome']) == (False, 'not_found', 'refused')


def _links(tool, reference, **arguments) -> dict:
    result = tool.inspect(id=reference, links=True, workspaces='all', **arguments)
    packet = shown_packet(result)
    assert TypeAdapter(get_type_hints(tool.inspect)['return']).validate_python(packet, strict=True) == packet
    return packet


def test_inspection_lists_every_link_around_an_item_followed_or_not(tool):
    with closing(connections.open_db(tool.base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/gone.md', corpus_state='live',
            input_sha256=hashlib.sha256(b'# Gone\n\nSoon removed.\n').hexdigest(),
            outline=outline_document('# Gone\n\nSoon removed.\n', markdown=True),
        ))
        conn.commit()
    gone_id = document_id(WS, 'docs/gone.md')
    record = tool.store.remember(
        'Installs run twice; see [the missing page](docs/nowhere.md).', corpus_resolver=lambda reference: (
            _resolve(reference) or document_target(
                reference, '# Gone\n\nSoon removed.\n', scope=WS, path='docs/gone.md',
            ) if reference in (GUIDE_ID, gone_id) else None
        ),
        citations=(
            CitationInput(GUIDE_ID, target_quote='Run the installer twice.'),
            CitationInput(gone_id, target_quote='Soon removed.'),
        ),
    ).record
    with closing(connections.open_db(tool.base)) as conn:
        index_projection.project_record(conn, tool.store.get(record.id), [0.25] * 3)
        from daecore.storage.index.document_writers import delete_document

        delete_document(conn, WS, 'docs/gone.md')
        conn.commit()
    packet = _links(tool, record.id)
    assert packet['ok'] and packet['inspection']['lane'] == 'links'
    page = packet['inspection']['links']

    stored = tool.store.get(record.id)
    from daecore.time_utils import format_time

    assert page['of'] == {'id': shown(record.id), 'kind': 'memory',
                          'memory_revision': tool.store.observe(record.id).memory_revision,
                          'recorded_at': format_time(stored.created_at), 'time_basis': 'recorded'}
    assert page['continuation'] is None
    rows = {(row['kind'], row.get('item'), row.get('status'), row.get('reason')) for row in page['items']}
    assert ('cites', shown(INSTALL), 'current', None) in rows
    assert ('cites', shown(gone_id), 'gone', None) in rows
    assert ('points_to', None, 'unresolved', 'not available here') in rows
    assert all(row['direction'] == 'out' for row in page['items'])
    assert sorted(row['edge_id'] for row in page['items'] if row['kind'] == 'cites') == sorted(
        shown(entry['edge_id']) for entry in stored.citations)
    assert all('edge_id' not in row for row in page['items'] if row['kind'] != 'cites')
    cited_back = _links(tool, INSTALL)['inspection']['links']['items']
    assert [(row['kind'], row['direction'], row['item']) for row in cited_back] == [('cites', 'in', shown(record.id))]
    assert 'edge_id' not in cited_back[0], "an incoming citation is the citing memory's to repair"
    # One read prepared the repair: drop the stale citation by its edge id.
    (stale,) = [row for row in page['items'] if row.get('status') == 'gone']
    repaired = shown_packet(tool.update_citations(
        id=page['of']['id'], model='test-model',
        remove=[stale['edge_id']],
        memory_revision=page['of']['memory_revision'],
    ))
    assert repaired['ok'], repaired
    assert [entry['target_id'] for entry in tool.store.get(record.id).citations] == [GUIDE_ID]


def test_the_link_view_takes_an_empty_include_and_refuses_a_named_section(tool):
    # A strict caller sends every argument, so an empty include means none.
    assert _links(tool, INSTALL, include=[])['ok']
    refused = shown_packet(tool.inspect(id=INSTALL, links=True, include=['events'], workspaces='all'))
    assert (refused['ok'], refused['code']) == (False, 'invalid_request')


def test_inspection_pages_the_links_of_a_heavily_cited_heading(tool):
    citing = _citing(tool, 40)
    first = _links(tool, INSTALL)['inspection']['links']
    assert len(first['items']) == 32 and first['continuation']
    second = _links(tool, INSTALL, cursor=first['continuation'])['inspection']['links']
    assert second['continuation'] is None
    listed = [row['item'] for row in first['items'] + second['items']]
    assert sorted(listed) == sorted(map(shown, citing)) and len(set(listed)) == 40


def test_inspection_keeps_an_oversized_link_and_pages_after_its_bounded_preview(tool):
    from daecore.server.reads.link_inspection import INSPECTION_CHARS

    # Quotes cost two JSON characters each; raw string length is not the budget.
    written = '[' + '"' * 9_000 + '](guide.md)'
    body = '# Links\n\n' + written + '\n\n[Next](guide.md)\n'
    with closing(connections.open_db(tool.base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/long.md', corpus_state='live',
            input_sha256=hashlib.sha256(body.encode()).hexdigest(), outline=outline_document(body, markdown=True),
        ))
        conn.commit()
    first = _links(tool, document_id(WS, 'docs/long.md'))['inspection']['links']
    assert len(json.dumps(first['items'], ensure_ascii=False)) <= INSPECTION_CHARS
    (row,) = first['items']
    assert (row['item'], row['kind'], row['direction'], row['match']) == (
        shown(GUIDE_ID), 'points_to', 'out', 'exact',
    )
    assert row['written_truncated'] is True and row['written_length'] == len(written)
    assert written.startswith(row['written']) and 0 < len(row['written']) < len(written)
    assert first['continuation']
    second = _links(tool, document_id(WS, 'docs/long.md'), cursor=first['continuation'])['inspection']['links']
    assert second['continuation'] is None
    assert [item['written'] for item in second['items']] == ['[Next](guide.md)']
    assert 'written_truncated' not in second['items'][0]
    # The reply holds the page at its top level, and its cursor while more remain.
    long = document_id(WS, 'docs/long.md')
    shown_first = rendered(tool.inspect(id=long, links=True, workspaces='all'))
    shown_last = rendered(tool.inspect(id=long, links=True, workspaces='all', cursor=shown_first['cursor']))
    assert shown_first['root']['id'] == shown(long) and 'inspection' not in shown_first
    # Each row reads exactly as it did inside the nested page.
    assert shown_first['items'] == first['items'] and shown_last['items'] == second['items']
    assert [item['written'] for item in shown_last['items']] == ['[Next](guide.md)'] and 'cursor' not in shown_last


def test_link_inspection_discloses_an_unresolved_current_workspace(tool, tmp_path):
    from daecore.server.attribution import CWD_META_KEY
    from daecore.workspace.scope import CORPUS_UNRESOLVED_CODE
    from tests._helpers.mcp_context import request_context

    (memory,) = _citing(tool, 1)
    ctx, _ = request_context('codex', meta={CWD_META_KEY: str(tmp_path / 'unregistered')})
    result = tool.inspect(id=memory, links=True, workspaces='current', ctx=ctx)
    packet = shown_packet(result)
    assert packet['ok']
    assert [notice['code'] for notice in packet.get('notices', [])] == [CORPUS_UNRESOLVED_CODE]
    assert TypeAdapter(get_type_hints(tool.inspect)['return']).validate_python(packet, strict=True) == packet


def test_inspection_refuses_a_cursor_of_the_other_kind_and_an_unknown_id(tool):
    (memory,) = _citing(tool, 1)
    events = shown_packet(tool.inspect(id=memory))
    assert events['ok']
    mixed = _links(tool, memory, cursor='not-a-links-cursor')
    assert (mixed['ok'], mixed['code']) == (False, 'invalid_cursor')
    unknown = _links(tool, 'mem_' + '0' * 64)
    assert (unknown['ok'], unknown['outcome']) == (False, 'refused')


@pytest.mark.parametrize('reader', ['links', 'walk', 'citation'])
def test_source_abbreviations_match_only_the_readers_eligible_documents(tool, reader):
    # These ordinary paths yield a real eight-digit prefix collision.
    visible_path, hidden_path = 'visible-86077.md', 'hidden-13902.md'
    visible = document_id(WS, visible_path)
    hidden = document_id('ws-hidden', hidden_path)
    assert visible[:12] == hidden[:12] and visible != hidden
    with closing(connections.open_db(tool.base)) as conn:
        for scope, path in ((WS, visible_path), ('ws-hidden', hidden_path)):
            text = '# Evidence\n\nExact source words.\n'
            write_document(conn, IndexedDocument(
                workspace_id=scope, source_path=path, corpus_state='live',
                input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
            ))
        conn.commit()
    if reader == 'links':
        result = _links(tool, visible[:12])
        assert result['ok'], result
        assert result['inspection']['links']['of']['id'] == shown(visible)
    elif reader == 'walk':
        result = _packet(tool, root=visible[:12])
        assert result['ok'], result
        assert result['root'] == result['items'][0]['id'] == shown(visible)
    else:
        from daecore.server.tools._evidence import corpus_citation_resolver

        resolve = corpus_citation_resolver((CitationInput(visible[:12]),))
        result = resolve(visible[:12])
        assert result['id'] == visible
    # A shown reference is a prefix of its canonical form, so neither appears.
    assert shown(hidden) not in repr(result)


@pytest.mark.usefixtures('canonical_store_authority')
def test_a_walk_resolves_short_and_retired_ids_and_explains_ambiguous_roots(tool):
    from daecore.memory.correction import supersede_record

    (memory,) = _citing(tool, 1)
    for root in (memory[:20], memory[:12]):
        packet = _packet(tool, root=root)
        assert packet['ok'] and packet['root'] == shown(memory), packet
    # Retirement keeps a visible root; no history opt-in is needed.
    retired = tool.store.remember('A claim that was later retired.').record
    supersede_record(tool.store, retired.id, CorrectionRequest(
        reason='Retired for the test.', expected_revisions=reviewed_revisions(tool.store, retired.id),
    ),
    )
    historical = _packet(tool, root=retired.id[:20])
    assert historical['ok'] and historical['root'] == shown(retired.id)
    assert historical['items'][0]['state'] == 'retired'
    # These two bodies share the first eight characters of their ids.
    first, second = (tool.store.remember(f'Memory prefix collision case {number}.').record.id for number in (28475, 32810))
    assert first[:12] == second[:12] and first != second
    ambiguous = _packet(tool, root=first[:12])
    assert (ambiguous['ok'], ambiguous['code']) == (False, 'ambiguous_id')
    assert first in ambiguous['error'] and second in ambiguous['error']
    assert _packet(tool, root=first[:14])['root'] == shown(first)
    assert _packet(tool, root='mem_' + 'f' * 12)['code'] == 'not_found'


@pytest.mark.parametrize('path', ['mem_notes.md', 'imp_notes.md', 'corp_notes.md', 'doc_notes/guide.md'])
def test_file_names_starting_like_ids_remain_file_paths(tool, path):
    text = '# Notes\n\nEvidence under the named heading.\n'
    with closing(connections.open_db(tool.base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path=path, corpus_state='live',
            input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
        ))
        conn.commit()
    for root, target in ((path, document_id(WS, path)),
                         (path + '#notes', heading_id(WS, path, ('Notes',), 0))):
        packet = _packet(tool, root=root)
        assert packet['ok'], packet
        assert packet['root'] == shown(target)
        assert packet['items'][0]['source_path'] == path


def test_passage_ids_resolve_only_among_passages_a_reader_can_reach(tool):
    from dataclasses import replace

    from daecore.workspace.registry import WorkspaceEntry, load_registry
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests._helpers.workspace_registry import save_registry

    registry = load_registry()
    entry = registry.get(WS)
    save_registry(replace(registry, workspaces=(
        entry, WorkspaceEntry('ws-off', 'off', entry.root_path + '-off', disabled=True),
    )))
    ids = {}
    with closing(connections.open_db(tool.base)) as conn:
        for workspace in (WS, 'ws-off'):
            (chunk,) = project_chunks([make_chunk(f'Words kept in {workspace}.', workspace_id=workspace)])
            rowid = chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[0.25] * 3, now_epoch=0)
            ids[workspace] = conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0]
        conn.commit()

    def inspected(reference):
        packet = shown_packet(tool.inspect(id=reference))
        assert TypeAdapter(get_type_hints(tool.inspect)['return']).validate_python(packet, strict=True) == packet
        return packet

    served = inspected(ids[WS][:14])
    assert served['ok'] and served['inspection']['occurrence']['id'] == shown(ids[WS])
    # Full and abbreviated ids obey the same workspace restriction.
    hidden = inspected(ids['ws-off'][:14])
    assert (hidden['ok'], hidden['outcome']) == (False, 'refused')
    assert shown(ids['ws-off']) not in json.dumps(hidden)
    assert inspected(ids['ws-off'])['code'] == 'not_found'


def test_a_walk_whose_links_changed_still_completes_and_says_so(tool):
    _citing(tool, 65)
    first = _packet(tool, root='docs/guide.md', direction='in')
    assert first['complete'] is False and not first.get('links_changed', False)
    record = tool.store.remember(
        'A later memory relies on the guide too.', corpus_resolver=_resolve,
        citations=(CitationInput(GUIDE_ID, target_quote='Run the installer twice.'),),
    ).record
    with closing(connections.open_db(tool.base)) as conn:
        index_projection.project_record(conn, tool.store.get(record.id), [0.25] * 3)
        conn.commit()
    last = _packet(tool, root='docs/guide.md', direction='in', cursor=first['cursor'])
    assert (last['complete'], last.get('cursor'), last['links_changed']) == (True, None, True)


def test_canonical_citation_changes_are_disclosed_before_projection_catches_up(tool):
    _citing(tool, 65)
    first = _packet(tool, root='docs/guide.md', direction='in')
    assert first['complete'] is False and not first.get('links_changed', False)
    tool.store.remember('A new unprojected citation of the guide.', corpus_resolver=_resolve,
                        citations=(CitationInput(GUIDE_ID, target_quote='Run the installer twice.'),))
    last = _packet(tool, root='docs/guide.md', direction='in', cursor=first['cursor'])
    assert last['complete'] is True and last['links_changed'] is True


def test_large_heading_paths_page_within_the_rendered_budget(tool):
    from tests._helpers.replies import rendered

    path = 'docs/large.md'
    text = 'Opening words.\n\n' + ''.join(
        f'# Heading {heading}: ' + 'a very long descriptive title ' * 30 + '\n\nWords under it.\n\n'
        for heading in range(40)
    )
    with closing(connections.open_db(tool.base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path=path, corpus_state='live',
            input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
        ))
        conn.commit()
    cursor, items, pages = None, [], []
    for _ in range(8):
        result = tool.explore(root=path, kinds=['contains'], direction='out', max_depth=1, workspaces='all', cursor=cursor)
        packet = rendered(result)
        assert not result.is_error, packet
        assert len(result.content[0].text.encode('utf-8')) <= 24_000
        assert not packet.get('skipped')
        items.extend(packet.get('items', []))
        pages.append(packet)
        cursor = packet.get('cursor')
        if cursor is None:
            assert packet['complete'] is True
            break
    else:
        pytest.fail('large heading paths never finished paging')
    assert len(pages) > 1 and len(items) == len({item['id'] for item in items}) == 41
    assert items[0]['id'] == shown(document_id(WS, path))
    assert all('outline' not in item for item in items)


def test_an_internal_failure_is_not_reported_as_the_callers_request(tool, monkeypatch):
    def broken(*_args, **_kwargs):
        raise ValueError('a stored binding does not parse')

    monkeypatch.setattr('daecore.server.reads.links.explore_page', broken)
    packet = _packet(tool, root='docs/guide.md')
    assert (packet['ok'], packet['code']) == (False, 'links_unavailable')
    monkeypatch.setattr('daecore.server.reads.link_inspection.inspect_links', broken)
    inspected = _links(tool, INSTALL)
    assert (inspected['ok'], inspected['code'], inspected['outcome']) == (False, 'links_unavailable', 'error')

    def unopenable(**_kwargs):
        raise OSError('the index file is locked')

    monkeypatch.setattr(serving_context(), 'searcher', unopenable)
    inspected = _links(tool, INSTALL)
    assert (inspected['ok'], inspected['code']) == (False, 'links_unavailable')
    # The request's own shape is still the caller's to fix.
    refused = _packet(tool, root='docs/guide.md', direction='sideways')
    assert refused['code'] == 'invalid_request'


@pytest.mark.usefixtures('canonical_store_authority')
def test_link_inspection_refuses_wrong_kind_ids_and_reads_retired_roots(tool):
    """Wrong-kind IDs refuse; retirement retains readable text and links."""
    from daecore.memory.correction import supersede_record

    wrong_kind = _links(tool, 'evt_' + '0' * 16)
    assert (wrong_kind['ok'], wrong_kind['code']) == (False, 'invalid_id')
    # A correction has a view of its own and no links view, so the argument is what is refused.
    correction = _links(tool, 'corr_' + '0' * 16)
    assert (correction['ok'], correction['code'], correction['field']) == (False, 'invalid_request', 'links')
    (memory,) = _citing(tool, 1)
    supersede_record(tool.store, memory, CorrectionRequest(
        reason='No longer applies.', expected_revisions=reviewed_revisions(tool.store, memory),
    ))

    retired = _links(tool, memory)

    assert retired['ok']
    assert retired['inspection']['links']['of']['id'] == shown(memory)
    assert any(row['kind'] == 'cites' and row['direction'] == 'out'
               for row in retired['inspection']['links']['items'])


def test_a_busy_index_says_retry_rather_than_restart(tool, monkeypatch):
    from daecore.server.reads import links
    from daecore.server.reads.continuations import CursorRestart

    def busy(*_args, **_kwargs):
        raise CursorRestart('retrieval_changed', 'the index kept changing while the page was read; retry')

    monkeypatch.setattr(links, 'explore_page', busy)

    packet = _packet(tool, root='docs/guide.md')

    assert (packet['code'], packet['retryable'], packet['action']) == (
        'retrieval_changed', True, next_step('retrieval_changed').action)
