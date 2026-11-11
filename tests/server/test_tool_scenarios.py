"""Working scenarios across every served tool, through a real MCP client.

Every call travels over the SDK's in-memory transport to the registered
server, so arguments are checked against the published schemas and each
response is the JSON body a host receives. The scenarios check the handoffs
between tools -- the ids, tokens and cursors one response hands the next
call -- that a refusal's stated recovery works when followed, and which
responses leave nothing further to do. They show what the contracts make
possible; they cannot show that an agent will choose these calls.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import closing
from types import SimpleNamespace

import pytest
from mcp.client import Client
from mcp.types import Implementation

from daecore.documents.identity import document_id, heading_id
from daecore.documents.outline import outline_document
from daecore.memory import index_projection
from daecore.server import application
from daecore.server.lifecycle import get_context as serving_context
from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES
from daecore.storage.index import chunk_projection, connections, model_policy
from daecore.storage.index.document_writers import IndexedDocument, write_document
from tests._helpers.evidence_ids import shown, stored
from tests._server_test_helpers import _BASIC_TOML, configured_server

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

WS = 'ws-test'
PATH = 'docs/cache.md'
GUIDE = ('# Cache\n\nRestores must finish within an hour.\n\n## Rebuilds\n\nRebuild the cache nightly.\n'
         'The [restore runbook](restore.md) lists the steps.\n')
GUIDE_ID = document_id(WS, PATH)
# The heading holding the restore rule, where a quoted citation lands.
RESTORES = heading_id(WS, PATH, ('Cache',), 0)
DECISION = 'We rebuild the cache nightly because restores must finish within an hour.'
MODEL = 'scenario-model'

# The tools each scenario calls; together they must be the whole surface.
SCENARIO_TOOLS = {
    'settled decision': {'remember', 'recall'},
    'evidence trail': {'remember', 'recall', 'explore_link', 'inspect'},
    'changed evidence': {'remember', 'recall', 'update_citations', 'inspect', 'annotate_memory'},
    'corrections': {'remember', 'correct_memory', 'explore_link', 'browse', 'revert_correction',
                    'fetch_stats'},
    'activity and operations': {'remember', 'correct_memory', 'recent_context', 'health'},
    'archive folders': {'browse', 'fetch_stats', 'inspect'},
}


def _write(base, text, *, path=PATH):
    with closing(connections.open_db(base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path=path, corpus_state='live',
            input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
        ))
        conn.commit()


@pytest.fixture
def world(monkeypatch, manual_memory_projection):
    return _world(monkeypatch)


def _world(monkeypatch):
    """The registered server over a real store and a real serving index holding one guide."""
    from daecore.memory.store import MemoryStore
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests._helpers.execution_profile import stamp_embedding_execution

    configured_server(_BASIC_TOML)
    with closing(MemoryStore(serving_context().config())) as provisioned:
        provisioned.list_events()
    base = serving_context().config().index_path
    with closing(connections.open_db(base)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        stamp_build_contract_meta(conn, character_geometry())
        stamp_embedding_execution(conn)
        (passage,) = project_chunks([make_chunk(
            'Rebuild the cache nightly.', source_path=PATH, section_path='# Cache > ## Rebuilds',
        )])
        chunk_projection.insert_chunk(conn, chunk=passage, embedding=[1., 0., 0.], now_epoch=0)
        conn.commit()
    _write(base, GUIDE)
    _write(base, '# Restore\n\nStop the writers, then restore the newest backup.\n', path='docs/restore.md')
    monkeypatch.setattr(model_policy, 'infer_embed_dim', lambda _model: 3)
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    monkeypatch.setattr(serving_context(), 'embed', lambda query: [(query, [1., 0., 0.])])
    monkeypatch.setattr('daecore.observability.query_log.append_recall', lambda **_kwargs: None)
    return SimpleNamespace(base=base, store=serving_context().memory_store(prepare=False))


def _project(world, reference: str) -> None:
    """Publish one written memory to the serving index, as the projector would."""
    record = world.store.get(stored(world.store, reference))
    with closing(connections.open_db(world.base)) as conn:
        index_projection.project_record(conn, record, [1., 0., 0.])
        conn.commit()


def _run(scenario, expected: set[str]) -> None:
    """Run ``scenario(call)`` over one client session; it must use exactly ``expected``."""
    used: set[str] = set()

    async def session():
        async with Client(application.create_application(application.AgentFeatures(classifier_installed=True)), read_timeout_seconds=60,
                          client_info=Implementation(name='Scenario Agent', version='1')) as client:
            listed = (await client.list_tools()).tools
            assert {tool.name for tool in listed} == set(PUBLIC_MCP_TOOL_NAMES)

            async def call(name: str, **arguments) -> dict:
                result = await client.call_tool(name, arguments)
                (block,) = result.content
                packet = json.loads(block.text)
                # Only a failure carries an error; a reply names neither its tool nor success.
                assert result.is_error is ('error' in packet) and not {'tool', 'ok'} & packet.keys(), packet
                used.add(name)
                # Scenarios read a failure's code and guidance where the reply keeps them.
                return {**packet, **packet['error']} if result.is_error else packet

            await scenario(call)

    asyncio.run(session())
    assert used == expected


def test_the_scenarios_together_exercise_every_tool():
    assert set().union(*SCENARIO_TOOLS.values()) == set(PUBLIC_MCP_TOOL_NAMES)


def test_a_settled_decision_is_saved_found_whole_and_needs_nothing_more(world):
    arguments = {'content': DECISION, 'model': MODEL,
                 'citations': [{'target_id': shown(GUIDE_ID), 'target_quote': 'Restores must finish within an hour.'}]}

    async def scenario(call):
        saved = await call('remember', **arguments)
        assert (saved['outcome'], saved['id']) == ('created', shown(stored(world.store, saved['id'])))
        assert len(saved['citations_revision']) == 32
        _project(world, saved['id'])

        found = await call('recall', query='Why is the cache rebuilt nightly?', workspaces='all')
        by_id = {item['id']: item for item in found['items']}
        memory = by_id[saved['id']]
        # The whole memory arrived, with what it connects to; no pointer
        # suggests another call the evidence does not need.
        assert memory['content'] == DECISION and 'shortened' not in memory
        assert memory['links'] == {'cites': 'out'}
        assert 'inspection_hint' not in found
        (passage,) = [item for item in found['items'] if item['id'].startswith('corp_')]
        assert passage['content'] == 'Rebuild the cache nightly.' and passage['source_path'] == PATH
        # A passage names the links its file writes, never a memory's facts.
        assert passage['file_links'] == {'points_to': 'out'}
        assert not {'links', 'correction', 'annotations', 'support'} & passage.keys()

        # Saying it again is recognised as the same call: nothing new is written.
        records = len(world.store.list_records())
        again = await call('remember', **arguments)
        assert again['retry']['replayed'] and again['id'] == saved['id']
        assert len(world.store.list_records()) == records

    _run(scenario, SCENARIO_TOOLS['settled decision'])


def test_one_recalled_memory_leads_to_its_evidence_trail_and_back(world):
    async def scenario(call):
        saved = await call('remember', content=DECISION, model=MODEL, citations=[
            {'target_id': shown(GUIDE_ID), 'target_quote': 'Restores must finish within an hour.'}])
        _project(world, saved['id'])
        found = await call('recall', query='cache rebuilt nightly', workspaces='all')
        (memory,) = [item for item in found['items'] if item['id'] == saved['id']]

        # The id recall showed starts the walk; the walk ends on its own.
        walk = await call('explore_link', root=memory['id'], workspaces='all')
        assert (walk['root'], walk['complete']) == (saved['id'], True) and 'cursor' not in walk
        (section,) = [item for item in walk['items'] if item['depth'] == 1]
        assert (section['id'], section['source_path']) == (shown(RESTORES), PATH)
        assert 'via' not in section
        cited, = [edge for edge in walk['links'] if edge[1] == 'cites']
        assert cited == [saved['id'], 'cites', shown(RESTORES), {'quote': 'Restores must finish within an hour.'}]

        # The section the walk reached lists who relies on it, by the same
        # short id, beside the link its subsection writes.
        listed = await call('inspect', id=section['id'], links=True, workspaces='all')
        assert sorted((link['kind'], link['direction'], link['item'])
                      for link in listed['inspection']['links']['items']) == [
            ('cites', 'in', saved['id']), ('points_to', 'out', shown(document_id(WS, 'docs/restore.md')))]
        assert listed['inspection']['links']['cursor'] is None

        # The full record names the token a citation change needs.
        detail = await call('inspect', id=memory['id'])
        assert detail['content'] == DECISION and detail['citations_revision'] == saved['citations_revision']

    _run(scenario, SCENARIO_TOOLS['evidence trail'])


def test_changed_evidence_is_re_cited_and_a_note_records_what_it_needs(world):
    async def scenario(call):
        saved = await call('remember', content=DECISION, model=MODEL, citations=[
            {'target_id': shown(GUIDE_ID), 'target_quote': 'Restores must finish within an hour.'}])
        _project(world, saved['id'])
        # The source rephrased the same requirement; the memory's claim still
        # holds. A changed deadline would require correcting that claim too.
        _write(world.base, GUIDE.replace('within an hour', 'within sixty minutes'))

        found = await call('recall', query='cache rebuilt nightly', workspaces='all')
        (memory,) = [item for item in found['items'] if item['id'] == saved['id']]
        # The quoted words are gone from the file.
        assert memory['support']['status'] == 'gone'

        detail = await call('inspect', id=memory['id'])
        (edge,) = [citation['edge_id'] for citation in detail['citations']]
        recited = await call('update_citations', id=memory['id'], model=MODEL, citations_revision=saved['citations_revision'],
                             memory_revision=detail['memory_revision'],
                             remove=[edge], add=[{'target_id': shown(GUIDE_ID),
                                                 'target_quote': 'Restores must finish within sixty minutes.'}])
        assert recited['outcome'] == 'updated' and recited['removed'] == [edge] and len(recited['added']) == 1
        assert recited['citations_revision'] != saved['citations_revision']

        # A second change on the old token is refused; the stated recovery
        # (inspect for the current token, decide again) goes through.
        late = await call('update_citations', id=memory['id'], model=MODEL, citations_revision=saved['citations_revision'],
                          memory_revision=recited['memory_revision'],
                          add=[{'target_id': shown(GUIDE_ID)}])
        assert late['code'] == 'citations_revision_stale'
        current = await call('inspect', id=memory['id'])
        assert current['citations_revision'] == recited['citations_revision']
        retried = await call('update_citations', id=memory['id'], model=MODEL,
                             citations_revision=current['citations_revision'], memory_revision=current['memory_revision'],
                             add=[{'target_id': shown(GUIDE_ID)}])
        assert retried['outcome'] == 'updated'

        # Context the claim does not state goes in a note, not a rewrite.
        noted = await call('annotate_memory', id=memory['id'], model=MODEL,
                           memory_revision=retried['memory_revision'],
                           content='The restore window includes verification, starting next release.')
        assert noted['outcome'] == 'annotated' and noted['id'] == memory['id']
        edited = await call('annotate_memory', id=memory['id'], model=MODEL, operation='edit',
                            memory_revision=noted['memory_revision'],
                            note_id=noted['note_id'],
                            note_revision=noted['note_revision'],
                            content='The restore window includes verification, starting with release 4.')
        assert edited['outcome'] == 'edited' and edited['note_revision'] != noted['note_revision']
        stale = await call('annotate_memory', id=memory['id'], model=MODEL, operation='withdraw',
                           memory_revision=edited['memory_revision'],
                           content=None, note_id=noted['note_id'],
                           note_revision=noted['note_revision'])
        assert stale['code'] == 'annotation_revision_stale'
        # Follow the refusal's recovery through inspection, using the actual
        # response field names rather than keeping the successful edit's token.
        detail = await call('inspect', id=memory['id'])
        (active_note,) = detail['notes']
        assert active_note['note_revision'] == edited['note_revision']
        withdrawn = await call('annotate_memory', id=memory['id'], model=MODEL, operation='withdraw',
                               memory_revision=detail['memory_revision'],
                               content=None, note_id=active_note['note_id'],
                               note_revision=active_note['note_revision'])
        assert withdrawn['outcome'] == 'withdrawn' and 'note_revision' not in withdrawn
        assert world.store.get(stored(world.store, memory['id'])).content == DECISION

    _run(scenario, SCENARIO_TOOLS['changed evidence'])


def test_a_wrong_claim_is_replaced_and_restored_and_duplicates_merged(world):
    async def scenario(call):
        wrong = await call('remember', content='Cache restores may take four hours.', model=MODEL)
        first = await call('remember', content='The cache rebuild starts at 02:00.', model=MODEL)
        second = await call('remember', content='Cache rebuilds begin at 2am every night.', model=MODEL)

        replaced = await call('correct_memory', operation='replace', targets=[{'id': wrong['id'], 'memory_revision': wrong['memory_revision']}], model=MODEL,
                              correction_reason='Restores must finish within an hour.',
                              new_content='Cache restores must finish within an hour.')
        assert replaced['outcome'] == 'replaced' and replaced['retired'] == [wrong['id']]
        assert replaced['id'] != wrong['id'] and replaced['correction_id'].startswith('corr_')

        # Retirement retains the claim as an ordinary readable root.
        historical_root = await call('explore_link', root=wrong['id'], workspaces='all')
        assert historical_root['root'] == wrong['id'] and historical_root['items'][0]['state'] == 'retired'
        history = await call('explore_link', root=wrong['id'], kinds=['replaces'], workspaces='all')
        assert 'code' not in history and history['items'][0]['id'] == wrong['id']
        retired = await call('browse', query={'where': {'state': 'retired', 'id_prefix': ['mem_']}})
        assert [(item['id'], item['state']) for item in retired['items']] == [(wrong['id'], 'retired')]
        assert 'cursor' not in retired

        # The correction was the mistake: its short id undoes it.
        undone = await call('revert_correction', correction_id=replaced['correction_id'], model=MODEL)
        # The replacement the mistaken correction created is removed.
        assert (undone['outcome'], undone['restored'], undone['removed_count']) == ('reverted', [wrong['id']], 1)
        again = await call('revert_correction', correction_id=replaced['correction_id'], model='another-model')
        assert (again['outcome'], again['code']) == ('refused', 'action_preflight.correction_inactive')

        merged = await call('correct_memory', operation='merge', model=MODEL,
                            targets=[{'id': item['id'], 'memory_revision': item['memory_revision']}
                                     for item in (first, second)],
                            new_content='Cache rebuilds start at 02:00 every night.',
                            correction_reason='Two memories stated the same start time.')
        assert merged['outcome'] == 'merged' and sorted(merged['retired']) == sorted([first['id'], second['id']])
        counted = await call('fetch_stats', query={'where': {'id_prefix': ['mem_']}})
        # Current owned memory: the restored claim and the merged record.
        assert 'complete' not in counted and counted['totals']['records'] == 2
        # The topic's history, oldest first, keeps each retired revision and what replaced it.
        dated = await call('browse', query={'where': {'contains': 'cache rebuild', 'state': 'all'}, 'order': 'oldest_first'})
        entries = {item['id']: item for item in dated['items']}
        assert entries[first['id']]['state'] == 'retired' and entries[first['id']]['replaced_by'] == merged['id']
        assert entries[first['id']]['retired_at'] and 'cursor' not in dated

    _run(scenario, SCENARIO_TOOLS['corrections'])


def test_recent_activity_and_operational_state_are_read_only_views(world):
    async def scenario(call):
        saved = await call('remember', content='The cache is rebuilt weekly.', model=MODEL)
        replaced = await call('correct_memory', operation='replace', targets=[{'id': saved['id'], 'memory_revision': saved['memory_revision']}], model=MODEL,
                              correction_reason='The runbook requires nightly rebuilds, not weekly.',
                              new_content='We rebuild the cache nightly at 02:00; restores must finish within an hour.')
        before = len(world.store.list_events())

        recent = await call('recent_context')
        kinds = [(item['id'], item['activity_kind']) for item in recent['items']]
        assert kinds[0] == (replaced['id'], 'replaced')
        # Fewer than a page of changes: no continuation to follow.
        assert 'cursor' not in recent

        state = await call('health')
        assert state['content']['current_memories'] == 1
        assert 'archive' not in state
        assert set(state['citations']) == {'needs_rechecking', 'gone', 'changed', 'unresolved', 'moved', 'pending', 'current', 'checked'}
        # Both reads left memory exactly as it was.
        assert len(world.store.list_events()) == before

    _run(scenario, SCENARIO_TOOLS['activity and operations'])


def test_a_file_in_an_archive_folder_is_an_ordinary_document(world):
    from tests._helpers.chunks import make_chunk, project_chunks

    path = 'docs/archive/old-cache.md'
    with closing(connections.open_db(world.base)) as conn:
        # Indexing gives a file under an archive folder no state of its own.
        (passage,) = project_chunks([make_chunk(
            'Rebuild the cache weekly.', source_path=path, section_path='# Old cache',
        )])
        assert passage['corpus_state'] == 'live'
        chunk_projection.insert_chunk(conn, chunk=passage, embedding=[1., 0., 0.], now_epoch=0)
        conn.commit()
    _write(world.base, '# Old cache\n\nRebuild the cache weekly.\n', path=path)

    async def scenario(call):
        listed = await call('browse', query={'where': {'contains': 'rebuild cache'}}, workspaces='all')
        assert sorted(item['source_path'] for item in listed['items']) == sorted([PATH, path])
        assert not any('archived' in item for item in listed['items'])
        counted = await call('fetch_stats', query={'where': {'id_prefix': ['corp_']}}, workspaces='all')
        assert counted['totals']['records'] == 2
        (old,) = [item['id'] for item in listed['items'] if item['source_path'] == path]
        read = await call('inspect', id=old)
        assert 'archived' not in read and 'weekly' in read['content']
        refused = await call('browse', query={'where': {'archived': True}})
        assert refused['code'] == 'invalid_arguments'

    _run(scenario, SCENARIO_TOOLS['archive folders'])


def test_twelve_mixed_calls_match_serial_calls_with_workers_and_readers_full(world, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from daecore.server import tool_runtime
    from daecore.storage.database import READ_POOL_CAPACITY

    inputs = [('recall', {'query': 'cache', 'workspaces': 'all'}),
              ('browse', {'query': {'where': {'contains': 'cache'}}, 'workspaces': 'all'}),
              ('inspect', {'id': shown(GUIDE_ID)})] * 3
    texts = [f'Unrelated observation number {number} about astronomy.' for number in range(3)]
    inputs += [('remember', {'content': text, 'model': MODEL}) for text in texts]

    def prepare(current):
        seed = current.store.remember('The cache has a retained reference memory.').record
        _project(current, seed.id)
        reader = serving_context().searcher(allow_build=False)
        encoded = []

        class Embedder:
            def embed(self, values, **_options):
                encoded.extend(values)
                return [[0., 1., 0.] for _ in values]

        # Substitute native model cost only. The real duplicate probe leases
        # a reader, scores projected memory, and returns actual neighbors.
        current.store.configure_similar_memory_probe(
            threshold=.94, probe=lambda text: reader.probe_memory_neighbors(text, Embedder(), limit=5))
        return reader, encoded

    def stable(value):
        if isinstance(value, dict):
            return {key: stable(item) for key, item in value.items() if key not in {
                'duration_ms', 'recorded_at', 'observed_at', 'created_at',
                'memory_revision', 'citations_revision',
            }}
        return [stable(item) for item in value] if isinstance(value, list) else value

    async def run(current, *, concurrent):
        reader, encoded = prepare(current)
        release = threading.Event()
        ready = threading.Barrier(READ_POOL_CAPACITY + 1)

        def hold_reader():
            with reader.read_snapshot():
                ready.wait(10)
                assert release.wait(10)

        async with Client(application.create_application(application.AgentFeatures(classifier_installed=True)),
                          read_timeout_seconds=60,
                          client_info=Implementation(name='Concurrency Agent', version='1')) as client:
            async def call(name, args):
                result = await client.call_tool(name, args)
                packet = json.loads(result.content[0].text)
                assert not result.is_error, packet
                assert 'similar_memory_probe_unavailable' not in json.dumps(packet)
                return stable(packet)

            if not concurrent:
                replies = [await call(name, args) for name, args in inputs]
            else:
                with ThreadPoolExecutor(READ_POOL_CAPACITY) as holders:
                    held = [holders.submit(hold_reader) for _ in range(READ_POOL_CAPACITY)]
                    pending = []
                    try:
                        await asyncio.to_thread(ready.wait, 10)
                        pending = [asyncio.create_task(call(name, args)) for name, args in inputs]
                        for _ in range(500):
                            if tool_runtime._active_worker_count() == 8:
                                break
                            await asyncio.sleep(.01)
                        assert tool_runtime._active_worker_count() == 8
                        assert not any(task.done() for task in pending)
                    finally:
                        release.set()
                        if pending:
                            await asyncio.gather(*pending, return_exceptions=True)
                    replies = await asyncio.gather(*pending)
                    for future in held:
                        future.result(5)
        assert sorted(encoded) == sorted(texts), 'all three saves ran the real similarity check'
        assert tool_runtime._active_worker_count() == 0
        return replies

    baseline = asyncio.run(run(world, concurrent=False))
    candidate = asyncio.run(run(_world(monkeypatch), concurrent=True))
    assert candidate == baseline
