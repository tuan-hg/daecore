"""explore_links through the registered MCP tool: pages, cursors, refusals and the packet contract."""
from __future__ import annotations

import hashlib
import json
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import get_type_hints

import pytest
from pydantic import TypeAdapter

from daecore import storage
from daecore.documents import outline_document
from daecore.memory import index_projection
from daecore.memory.citations import CitationInput
from daecore.server.lifecycle import get_context as serving_context
from daecore.storage.documents import IndexedDocument, document_id, heading_id, write_document
from tests._helpers.document_targets import document_target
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
    """The registered explore_links tool over a real store and a real serving index."""
    from daecore.memory.store import MemoryStore
    from daecore.storage import index_generations as gens
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
    from tests._helpers.execution_profile import stamp_embedding_execution

    server, _ = configured_server(_BASIC_TOML)
    # Provision the store without starting a projector; the test projects itself.
    with closing(MemoryStore(serving_context().config())) as provisioned:
        provisioned.list_events()
    base = serving_context().config().index_path
    with closing(storage.open_db(base)) as conn:
        storage.init_schema(conn, embed_dim=3)
        stamp_build_contract_meta(conn, character_geometry())
        stamp_embedding_execution(conn)
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/guide.md', corpus_state='live',
            input_sha256=hashlib.sha256(GUIDE.encode()).hexdigest(), outline=outline_document(GUIDE, markdown=True),
        ))
        conn.commit()
    monkeypatch.setattr(storage, 'infer_embed_dim', lambda _model: 3)
    functions = {entry.name: entry.fn for entry in server.mcp._tool_manager.list_tools()}
    with gens.generation_lease(base):
        yield SimpleNamespace(
            explore=functions['explore_links'], inspect=functions['inspect'], base=base,
            store=serving_context().memory_store(prepare=False),
        )


def _citing(tool, count):
    """``count`` memories citing the guide, projected into the index."""
    ids = []
    with closing(storage.open_db(tool.base)) as conn:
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
    packet = json.loads(result.content[0].text)
    assert TypeAdapter(get_type_hints(tool.explore)['return']).validate_python(packet, strict=True) == packet
    assert packet['tool'] == 'explore_links' and result.is_error is (not packet['ok'])
    return packet


def test_a_walk_serves_its_page_in_one_validated_packet(tool):
    (memory,) = _citing(tool, 1)
    packet = _packet(tool, roots=[memory])
    assert packet['ok'] and packet['roots'] == [memory]
    assert (packet['status'], packet['cursor'], packet['links_changed']) == ('complete', None, False)
    items = {item['id']: item for item in packet['items']}
    assert set(items) == {memory, INSTALL}
    (cited,) = items[INSTALL]['links']
    assert (cited['kind'], cited['from'], cited['status']) == ('cites', memory, 'current')
    assert items[INSTALL]['via'] == [memory, INSTALL]
    assert (items[INSTALL]['file'], items[INSTALL]['heading']) == ('docs/guide.md', ['Guide'])
    assert items[INSTALL]['excerpt'] == 'Run the installer twice.'


def test_record_files_return_a_path_and_passage_roots_return_the_named_content(tool):
    from tests._helpers.chunks import make_chunk, project_chunks

    path, content = 'events.jsonl', 'The exact event returned by recall.'
    with closing(storage.open_db(tool.base)) as conn:
        write_document(conn, IndexedDocument(workspace_id=WS, source_path=path, corpus_state='live',
                                             input_sha256=hashlib.sha256(b'events').hexdigest(), outline=None))
        (chunk,) = project_chunks([make_chunk(content, source_path=path, workspace_id=WS)])
        rowid = storage.insert_chunk(conn, chunk=chunk, embedding=[0.25] * 3, now_epoch=0)
        passage = conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0]
        conn.commit()
    (file,) = _packet(tool, roots=[document_id(WS, path)])['items']
    assert file['file'] == path and 'excerpt' not in file
    (shown,) = _packet(tool, roots=[passage])['items']
    assert (shown['file'], shown['passage'], shown['excerpt']) == (path, passage, content)


def test_a_walk_continues_by_cursor_and_restarts_when_access_changes(tool):
    from daecore.sync.consent import grant_install_sources

    citing = _citing(tool, 25)
    first = _packet(tool, roots=['docs/guide.md'], direction='incoming')
    assert first['status'] == 'partial' and first['cursor']
    second = _packet(tool, roots=['docs/guide.md'], direction='incoming', cursor=first['cursor'])
    assert second['status'] == 'complete' and second['cursor'] is None
    reached = [item['id'] for item in first['items'] + second['items']]
    assert set(reached) == {GUIDE_ID, *citing} and len(reached) == len(set(reached))
    # The same cursor under other access starts over rather than guessing.
    again = _packet(tool, roots=['docs/guide.md'], direction='incoming')
    grant_install_sources([SimpleNamespace(
        kind='codex', consent_key='imported:codex', workspace_id=None,
        path=Path(serving_context().config().index_path).parent / 'native-memory', segment_key='', files=(),
    )])
    refused = _packet(tool, roots=['docs/guide.md'], direction='incoming', cursor=again['cursor'])
    assert (refused['ok'], refused['code']) == (False, 'scope_changed')
    assert refused['action'] == 'call explore_links again without a cursor'


@pytest.mark.parametrize('groups', [3, 6], ids=['final-page', 'partial-page'])
def test_a_refused_packet_does_not_consume_its_continuation(tool, monkeypatch, groups):
    from dataclasses import replace

    from daecore.workspace.registry import load_registry, save_registry

    roots, expected = [], set()
    for group in range(groups):
        leaves = [tool.store.remember(f'Group {group}, leaf {number}.').record.id for number in range(8)]
        root = tool.store.remember(f'Group {group} root.', citations=tuple(CitationInput(item) for item in leaves)).record.id
        roots.append(root)
        expected.update([root, *leaves])
    registry = load_registry()
    entry = registry.get(WS)
    monkeypatch.setattr('daecore.server.tools.explore.extract_request_cwd', lambda _ctx: entry.root_path)

    def rename(name):
        save_registry(replace(registry, workspaces=(replace(entry, disabled=True, display_name=name),)))

    def page(cursor=None):
        return json.loads(tool.explore(roots=roots, direction='outgoing', workspaces='current', cursor=cursor).content[0].text)

    rename('disabled workspace')
    first = page()
    assert first['ok'] and first['status'] == 'partial'
    # Workspace names have no length limit; this notice exceeds the packet
    # budget without changing the reader's access or the walk's request.
    rename('long workspace name ' * 2000)
    refused = page(first['cursor'])
    assert not refused['ok'] and refused['code'] == 'response_limit'
    rename('disabled workspace')
    last = page(first['cursor'])
    assert last['ok'] and last['status'] == ('complete' if groups == 3 else 'partial')
    found = [item['id'] for item in first['items'] + last['items']]
    if last['cursor']:
        last = page(last['cursor'])
        assert last['ok'] and last['status'] == 'complete'
        found.extend(item['id'] for item in last['items'])
    assert set(found) == expected and len(found) == len(expected)


def test_a_saved_walk_with_unavailable_evidence_returns_a_restart_instruction(tool):
    from daecore.storage.documents import delete_document

    _citing(tool, 25)
    first = _packet(tool, roots=['docs/guide.md'], direction='incoming')
    assert first['status'] == 'partial' and first['cursor']
    with closing(storage.open_db(tool.base)) as conn:
        delete_document(conn, WS, 'docs/guide.md')
        conn.commit()
    refused = _packet(tool, roots=['docs/guide.md'], direction='incoming', cursor=first['cursor'])
    assert (refused['ok'], refused['code'], refused['retryable']) == (False, 'path_changed', False)
    assert refused['action'] == 'call explore_links again without a cursor'


@pytest.mark.parametrize('surface', ['walk', 'inspect'])
def test_link_pages_continue_after_native_sync_bookkeeping(tool, surface):
    from daecore.memory.native_import.consent import record_import_complete
    from daecore.sync.consent import grant_install_sources

    source = SimpleNamespace(
        kind='codex', consent_key='imported:codex', workspace_id=None,
        path=Path(serving_context().config().index_path).parent / 'native-memory', segment_key='', files=(),
    )
    grant_install_sources([source])
    assert record_import_complete([source], imported_count=0)
    citing = _citing(tool, 40)
    if surface == 'walk':
        first = _packet(tool, roots=['docs/guide.md'], direction='incoming')
        cursor = first['cursor']
    else:
        first = _links(tool, INSTALL)
        cursor = first['inspection']['links']['continuation']
    assert first['ok'] and cursor
    assert record_import_complete([source], imported_count=7)
    if surface == 'walk':
        second = _packet(tool, roots=['docs/guide.md'], direction='incoming', cursor=cursor)
        assert second['ok'], second
        pages = [first, second]
        for _ in range(3):
            if pages[-1]['cursor'] is None:
                break
            pages.append(_packet(tool, roots=['docs/guide.md'], direction='incoming', cursor=pages[-1]['cursor']))
            assert pages[-1]['ok'], pages[-1]
        assert pages[-1]['status'] == 'complete' and pages[-1]['cursor'] is None
        reached = [row['id'] for page in pages for row in page['items']]
        assert set(reached) == {GUIDE_ID, *citing} and len(reached) == len(set(reached))
    else:
        second = _links(tool, INSTALL, cursor=cursor)
        assert second['ok'], second
        rows = first['inspection']['links']['items'] + second['inspection']['links']['items']
        assert {row['item'] for row in rows} == set(citing)
        assert second['inspection']['links']['continuation'] is None


def test_link_access_ignores_workspace_observations_but_tracks_roots(tool):
    from dataclasses import replace

    from daecore.server.search.links import link_access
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
    ({'roots': []}, 'invalid_request'),
    ({'roots': ['docs/guide.md'], 'direction': 'sideways'}, 'invalid_request'),
    ({'roots': ['docs/guide.md'], 'depth': 4}, 'invalid_request'),
    ({'roots': ['docs/missing.md']}, 'not_available'),
    ({'roots': ['docs/guide.md'], 'cursor': 'not-a-cursor'}, 'invalid_cursor'),
])
def test_each_refusal_names_its_reason(tool, arguments, code):
    packet = _packet(tool, **arguments)
    assert (packet['ok'], packet['code'], packet['retryable']) == (False, code, False)


@pytest.mark.parametrize('surface', ['walk', 'inspect'])
def test_an_unavailable_index_refuses_retryably(tool, monkeypatch, surface):
    monkeypatch.setattr(serving_context(), 'searcher', lambda **_kwargs: None)
    packet = _packet(tool, roots=['docs/guide.md']) if surface == 'walk' else _links(tool, GUIDE_ID)
    assert (packet['code'], packet['retryable']) == ('links_unavailable', True)


def test_link_reads_without_a_memory_store_still_serve_documents(tool, monkeypatch):
    monkeypatch.setattr(serving_context(), 'memory_store', lambda **_kwargs: None)
    walked = _packet(tool, roots=['docs/guide.md'])
    assert walked['ok'] and walked['items'][0]['id'] == GUIDE_ID
    inspected = _links(tool, GUIDE_ID[:12])
    assert inspected['ok'] and inspected['inspection']['links']['of']['id'] == GUIDE_ID
    missing = _links(tool, 'mem_12345678')
    assert (missing['ok'], missing['code'], missing['outcome']) == (False, 'stale_id', 'stale')


def _links(tool, reference, **arguments) -> dict:
    result = tool.inspect(id=reference, links=True, workspaces='all', **arguments)
    packet = json.loads(result.content[0].text)
    assert TypeAdapter(get_type_hints(tool.inspect)['return']).validate_python(packet, strict=True) == packet
    return packet


def test_inspection_lists_every_link_around_an_item_followed_or_not(tool):
    with closing(storage.open_db(tool.base)) as conn:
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
    with closing(storage.open_db(tool.base)) as conn:
        index_projection.project_record(conn, tool.store.get(record.id), [0.25] * 3)
        from daecore.storage.documents import delete_document

        delete_document(conn, WS, 'docs/gone.md')
        conn.commit()
    packet = _links(tool, record.id)
    assert packet['ok'] and packet['inspection']['lane'] == 'links'
    page = packet['inspection']['links']
    assert page['of'] == {'id': record.id, 'kind': 'memory'} and page['continuation'] is None
    rows = {(row['type'], row.get('item'), row.get('status'), row.get('reason')) for row in page['items']}
    assert ('cites', INSTALL, 'current', None) in rows
    assert ('cites', gone_id, 'stale', None) in rows
    assert ('links_to', None, None, 'not available here') in rows
    assert all(row['direction'] == 'out' for row in page['items'])
    cited_back = _links(tool, INSTALL)['inspection']['links']['items']
    assert [(row['type'], row['direction'], row['item']) for row in cited_back] == [('cites', 'in', record.id)]


def test_inspection_pages_the_links_of_a_heavily_cited_heading(tool):
    citing = _citing(tool, 40)
    first = _links(tool, INSTALL)['inspection']['links']
    assert len(first['items']) == 32 and first['continuation']
    second = _links(tool, INSTALL, cursor=first['continuation'])['inspection']['links']
    assert second['continuation'] is None
    listed = [row['item'] for row in first['items'] + second['items']]
    assert sorted(listed) == sorted(citing) and len(set(listed)) == 40


def test_inspection_keeps_an_oversized_link_and_pages_after_its_bounded_preview(tool):
    from daecore.server.search.links import INSPECTION_CHARS

    # Quotes cost two JSON characters each; raw string length is not the budget.
    written = '[' + '"' * 9_000 + '](guide.md)'
    body = '# Links\n\n' + written + '\n\n[Next](guide.md)\n'
    with closing(storage.open_db(tool.base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/long.md', corpus_state='live',
            input_sha256=hashlib.sha256(body.encode()).hexdigest(), outline=outline_document(body, markdown=True),
        ))
        conn.commit()
    first = _links(tool, document_id(WS, 'docs/long.md'))['inspection']['links']
    assert len(json.dumps(first['items'], ensure_ascii=False)) <= INSPECTION_CHARS
    (row,) = first['items']
    assert (row['item'], row['type'], row['direction'], row['match']) == (
        GUIDE_ID, 'links_to', 'out', 'exact',
    )
    assert row['written_truncated'] is True and row['written_length'] == len(written)
    assert written.startswith(row['written']) and 0 < len(row['written']) < len(written)
    assert first['continuation']
    second = _links(tool, document_id(WS, 'docs/long.md'), cursor=first['continuation'])['inspection']['links']
    assert second['continuation'] is None
    assert [item['written'] for item in second['items']] == ['[Next](guide.md)']
    assert 'written_truncated' not in second['items'][0]


def test_link_inspection_discloses_an_unresolved_current_workspace(tool, tmp_path):
    from daecore.server.attribution import CWD_META_KEY
    from daecore.workspace.scope import CORPUS_UNRESOLVED_CODE
    from tests._helpers.mcp_context import request_context

    (memory,) = _citing(tool, 1)
    ctx, _ = request_context('codex', meta={CWD_META_KEY: str(tmp_path / 'unregistered')})
    result = tool.inspect(id=memory, links=True, workspaces='current', ctx=ctx)
    packet = json.loads(result.content[0].text)
    assert packet['ok']
    assert [notice['code'] for notice in packet.get('notices', [])] == [CORPUS_UNRESOLVED_CODE]
    assert TypeAdapter(get_type_hints(tool.inspect)['return']).validate_python(packet, strict=True) == packet


def test_inspection_refuses_a_cursor_of_the_other_kind_and_an_unknown_id(tool):
    (memory,) = _citing(tool, 1)
    events = json.loads(tool.inspect(id=memory).content[0].text)
    assert events['ok']
    mixed = _links(tool, memory, cursor='not-a-links-cursor')
    assert (mixed['ok'], mixed['code']) == (False, 'invalid_cursor')
    unknown = _links(tool, 'mem_' + '0' * 64)
    assert (unknown['ok'], unknown['outcome']) == (False, 'stale')


@pytest.mark.parametrize('reader', ['links', 'citation'])
def test_source_abbreviations_match_only_the_readers_eligible_documents(tool, reader):
    # These ordinary paths yield a real eight-digit prefix collision.
    visible_path, hidden_path = 'visible-86077.md', 'hidden-13902.md'
    visible = document_id(WS, visible_path)
    hidden = document_id('ws-hidden', hidden_path)
    assert visible[:12] == hidden[:12] and visible != hidden
    with closing(storage.open_db(tool.base)) as conn:
        for scope, path in ((WS, visible_path), ('ws-hidden', hidden_path)):
            text = '# Evidence\n\nExact source words.\n'
            write_document(conn, IndexedDocument(
                workspace_id=scope, source_path=path,
                corpus_state='sealed' if reader == 'citation' and scope == 'ws-hidden' else 'live',
                input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
            ))
        conn.commit()
    if reader == 'links':
        result = _links(tool, visible[:12])
        assert result['ok'], result
        assert result['inspection']['links']['of']['id'] == visible
    else:
        from daecore.server.tools._evidence import corpus_citation_resolver

        resolve = corpus_citation_resolver((CitationInput(visible[:12]),))
        result = resolve(visible[:12])
        assert result['id'] == visible
    assert hidden not in repr(result)


def test_a_walk_whose_links_changed_still_completes_and_says_so(tool):
    _citing(tool, 25)
    first = _packet(tool, roots=['docs/guide.md'], direction='incoming')
    assert first['status'] == 'partial' and not first['links_changed']
    record = tool.store.remember(
        'A later memory relies on the guide too.', corpus_resolver=_resolve,
        citations=(CitationInput(GUIDE_ID, target_quote='Run the installer twice.'),),
    ).record
    with closing(storage.open_db(tool.base)) as conn:
        index_projection.project_record(conn, tool.store.get(record.id), [0.25] * 3)
        conn.commit()
    last = _packet(tool, roots=['docs/guide.md'], direction='incoming', cursor=first['cursor'])
    assert (last['status'], last['cursor'], last['links_changed']) == ('complete', None, True)


def test_canonical_citation_changes_are_disclosed_before_projection_catches_up(tool):
    _citing(tool, 25)
    first = _packet(tool, roots=['docs/guide.md'], direction='incoming')
    assert first['status'] == 'partial' and not first['links_changed']
    tool.store.remember('A new unprojected citation of the guide.', corpus_resolver=_resolve,
                        citations=(CitationInput(GUIDE_ID, target_quote='Run the installer twice.'),))
    last = _packet(tool, roots=['docs/guide.md'], direction='incoming', cursor=first['cursor'])
    assert last['status'] == 'complete' and last['links_changed'] is True


def test_roots_whose_outlines_overflow_a_page_are_refused_before_a_walk_starts(tool):
    """Eight files of many headings, with their outlines, cannot share one page."""
    paths = []
    with closing(storage.open_db(tool.base)) as conn:
        for number in range(8):
            # Forty top-level headings: each root's outline shows its first 32.
            text = f'Opening words of file {number}.\n\n' + ''.join(
                f'# A heading with a descriptive title, number {heading}\n\nWords under it.\n\n'
                for heading in range(40)
            )
            path = f'docs/large-{number}.md'
            write_document(conn, IndexedDocument(
                workspace_id=WS, source_path=path, corpus_state='live',
                input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
            ))
            paths.append(path)
        conn.commit()
    for _attempt in range(2):
        refused = _packet(tool, roots=paths, structure=True)
        assert (refused['ok'], refused['code'], refused['action']) == (
            False, 'roots_too_large', 'walk fewer roots at once',
        )
    served = _packet(tool, roots=paths[:2], structure=True)
    assert served['ok'] and len(served['items']) >= 2


def test_an_internal_failure_is_not_reported_as_the_callers_request(tool, monkeypatch):
    def broken(*_args, **_kwargs):
        raise ValueError('a stored binding does not parse')

    monkeypatch.setattr('daecore.server.search.links.explore_page', broken)
    packet = _packet(tool, roots=['docs/guide.md'])
    assert (packet['ok'], packet['code']) == (False, 'links_unavailable')
    monkeypatch.setattr('daecore.server.search.links.inspect_links', broken)
    inspected = _links(tool, INSTALL)
    assert (inspected['ok'], inspected['code'], inspected['outcome']) == (False, 'links_unavailable', 'unavailable')

    def unopenable(**_kwargs):
        raise OSError('the index file is locked')

    monkeypatch.setattr(serving_context(), 'searcher', unopenable)
    inspected = _links(tool, INSTALL)
    assert (inspected['ok'], inspected['code']) == (False, 'links_unavailable')
    # The request's own shape is still the caller's to fix.
    refused = _packet(tool, roots=['docs/guide.md'], direction='sideways')
    assert refused['code'] == 'invalid_request'
