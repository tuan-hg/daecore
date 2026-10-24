"""Working scenarios across all fourteen tools, through a real MCP client.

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
    'corrections': {'remember', 'supersede_memory', 'explore_link', 'browse', 'revert_correction',
                    'merge_memories', 'fetch_stats'},
    'activity and operations': {'remember', 'supersede_memory', 'recent_context', 'health'},
    'archived documents': {'browse', 'fetch_stats', 'inspect'},
}


def _write(base, text, *, path=PATH, state='live'):
    with closing(connections.open_db(base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path=path, corpus_state=state,
            input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
        ))
        conn.commit()


@pytest.fixture
def world(monkeypatch):
    """The registered server over a real store and a real serving index holding one guide."""
    from daecore.memory.projection_outbox import OutboxDrainer
    from daecore.memory.store import MemoryStore
    from daecore.storage.index import generations as gens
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
    # The scenario publishes its own writes. Disabling wake notifications does
    # not stop the periodic poll, so prevent worker startup instead.
    monkeypatch.setattr(OutboxDrainer, 'start', lambda _drainer: None)
    with gens.generation_lease(base):
        yield SimpleNamespace(base=base, store=serving_context().memory_store(prepare=False))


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
        assert passage['file_links'] == {'links_to': 'out'}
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
        assert (walk['root'], walk['status']) == (saved['id'], 'complete') and 'cursor' not in walk
        (section,) = [item for item in walk['items'] if item['depth'] == 1]
        assert (section['id'], section['file'], section['via']) == (shown(RESTORES), PATH, [saved['id'], shown(RESTORES)])
        assert section['links'][0]['status'] == 'current'

        # The section the walk reached lists who relies on it, by the same
        # short id, beside the link its subsection writes.
        listed = await call('inspect', id=section['id'], links=True, workspaces='all')
        assert sorted((link['type'], link['direction'], link['item'])
                      for link in listed['inspection']['links']['items']) == [
            ('cites', 'in', saved['id']), ('links_to', 'out', shown(document_id(WS, 'docs/restore.md')))]
        assert listed['inspection']['links']['continuation'] is None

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
                            annotation_event_id=noted['annotation_event_id'],
                            annotation_revision=noted['annotation_revision'],
                            content='The restore window includes verification, starting with release 4.')
        assert edited['outcome'] == 'edited' and edited['annotation_revision'] != noted['annotation_revision']
        stale = await call('annotate_memory', id=memory['id'], model=MODEL, operation='withdraw',
                           memory_revision=edited['memory_revision'],
                           content=None, annotation_event_id=noted['annotation_event_id'],
                           annotation_revision=noted['annotation_revision'])
        assert stale['code'] == 'annotation_revision_stale'
        # Follow the refusal's recovery through inspection, using the actual
        # response field names rather than keeping the successful edit's token.
        detail = await call('inspect', id=memory['id'])
        (active_note,) = detail['notes']
        assert active_note['annotation_revision'] == edited['annotation_revision']
        withdrawn = await call('annotate_memory', id=memory['id'], model=MODEL, operation='withdraw',
                               memory_revision=detail['memory_revision'],
                               content=None, annotation_event_id=active_note['annotation_event_id'],
                               annotation_revision=active_note['annotation_revision'])
        assert withdrawn['outcome'] == 'withdrawn' and 'annotation_revision' not in withdrawn
        assert world.store.get(stored(world.store, memory['id'])).content == DECISION

    _run(scenario, SCENARIO_TOOLS['changed evidence'])


def test_a_wrong_claim_is_replaced_and_restored_and_duplicates_merged(world):
    async def scenario(call):
        wrong = await call('remember', content='Cache restores may take four hours.', model=MODEL)
        first = await call('remember', content='The cache rebuild starts at 02:00.', model=MODEL)
        second = await call('remember', content='Cache rebuilds begin at 2am every night.', model=MODEL)

        replaced = await call('supersede_memory', id=wrong['id'], model=MODEL,
                              memory_revision=wrong['memory_revision'],
                              correction_reason='Restores must finish within an hour.',
                              new_content='Cache restores must finish within an hour.')
        assert replaced['outcome'] == 'replaced' and replaced['retired'] == [wrong['id']]
        assert replaced['id'] != wrong['id'] and replaced['correction_id'].startswith('corr_')

        # The retired claim is still reachable, on the path the refusal names.
        refused = await call('explore_link', root=wrong['id'], workspaces='all')
        assert (refused['code'], refused['action']) == ('retired', 'call explore_link again with history=true')
        history = await call('explore_link', root=wrong['id'], history=True, workspaces='all')
        assert 'code' not in history and history['items'][0]['id'] == wrong['id']
        retired = await call('browse', filters={'state': 'retired', 'id_prefix': ['mem_']})
        assert [(item['id'], item['current']) for item in retired['items']] == [(wrong['id'], False)]
        assert 'cursor' not in retired

        # The correction was the mistake: its short id undoes it.
        undone = await call('revert_correction', correction_id=replaced['correction_id'], model=MODEL)
        assert (undone['outcome'], undone['restored'], undone['retired']) == ('reverted', [wrong['id']], [replaced['id']])
        again = await call('revert_correction', correction_id=replaced['correction_id'], model=MODEL,
                           reason='A second, different attempt.')
        assert 'code' in again

        merged = await call('merge_memories', ids=[first['id'], second['id']], model=MODEL,
                            memory_revisions={item['id']: item['memory_revision'] for item in (first, second)},
                            new_content='Cache rebuilds start at 02:00 every night.',
                            correction_reason='Two memories stated the same start time.')
        assert merged['outcome'] == 'merged' and sorted(merged['retired']) == sorted([first['id'], second['id']])
        counted = await call('fetch_stats', filters={'id_prefix': ['mem_']})
        # Current owned memory: the restored claim and the merged record.
        assert 'complete' not in counted and counted['totals']['records'] == 2
        # The topic's history, oldest first, keeps each retired revision and what replaced it.
        dated = await call('browse', filters={'contains': 'cache rebuild', 'state': 'all'}, order='oldest_first')
        entries = {item['id']: item for item in dated['items']}
        assert entries[first['id']]['current'] is False and entries[first['id']]['replaced_by'] == merged['id']
        assert entries[first['id']]['invalid_at'] and 'cursor' not in dated

    _run(scenario, SCENARIO_TOOLS['corrections'])


def test_recent_activity_and_operational_state_are_read_only_views(world):
    _write(world.base, '# Old cache notes\n\nRebuilds were weekly.\n', path='docs/old-cache.md', state='sealed')

    async def scenario(call):
        saved = await call('remember', content='The cache is rebuilt weekly.', model=MODEL)
        replaced = await call('supersede_memory', id=saved['id'], model=MODEL,
                              memory_revision=saved['memory_revision'],
                              correction_reason='The runbook requires nightly rebuilds, not weekly.',
                              new_content='We rebuild the cache nightly at 02:00; restores must finish within an hour.')
        before = len(world.store.list_events())

        recent = await call('recent_context')
        kinds = [(item['id'], item['activity_kind']) for item in recent['items']]
        assert kinds[0] == (replaced['id'], 'corrected')
        # Fewer than a page of changes: no continuation to follow.
        assert 'cursor' not in recent

        state = await call('health')
        assert state['content']['current_memories'] == 1
        assert state['archive'] == [{'workspace': 'test', 'documents': 1, 'passages': 0}]
        assert set(state['citations']) == {'needs_rechecking', 'gone', 'changed', 'moved', 'pending', 'current', 'checked'}
        # Both reads left memory exactly as it was.
        assert len(world.store.list_events()) == before

    _run(scenario, SCENARIO_TOOLS['activity and operations'])


def test_archived_documents_are_listed_counted_and_read_only_when_asked_for(world):
    from tests._helpers.chunks import make_chunk, project_chunks

    archived = 'docs/archive/old-cache.md'
    with closing(connections.open_db(world.base)) as conn:
        # The folder name alone archives the file, as indexing would.
        (passage,) = project_chunks([make_chunk(
            'Rebuild the cache weekly.', source_path=archived, section_path='# Old cache',
        )])
        assert passage['corpus_state'] == 'sealed'
        chunk_projection.insert_chunk(conn, chunk=passage, embedding=[1., 0., 0.], now_epoch=0)
        conn.commit()
    _write(world.base, '# Old cache\n\nRebuild the cache weekly.\n', path=archived, state='sealed')

    async def scenario(call):
        ordinary = await call('browse', filters={'contains': 'rebuild cache'}, workspaces='all')
        assert [item['source_path'] for item in ordinary['items']] == [PATH]
        listed = await call('browse', filters={'contains': 'rebuild cache', 'archived': True}, workspaces='all')
        marks = {item['source_path']: item.get('archived') for item in listed['items']}
        assert marks == {PATH: None, archived: True}
        oldest = await call('browse', filters={'contains': 'rebuild cache', 'archived': True}, workspaces='all',
                            order='oldest_first')
        assert {item['source_path']: item.get('archived') for item in oldest['items']} == marks
        for filters, total in (({'id_prefix': ['corp_']}, 1), ({'id_prefix': ['corp_'], 'archived': True}, 2)):
            assert (await call('fetch_stats', filters=filters, workspaces='all'))['totals']['records'] == total
        (old,) = [item['id'] for item in listed['items'] if item.get('archived')]
        read = await call('inspect', id=old)
        assert read['archived'] is True and 'weekly' in read['content']
        refused = await call('browse', filters={'archived': True, 'id_prefix': ['mem_']})
        assert refused['code'] == 'invalid_filter'

    _run(scenario, SCENARIO_TOOLS['archived documents'])
