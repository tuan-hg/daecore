"""Memory health reads the population agents count through fetch_stats, from one canonical store."""
from __future__ import annotations

from contextlib import closing
from types import SimpleNamespace

import pytest

from daecore.server.lifecycle import get_context as serving_context
from daecore.status.memory_health import build_memory_health, report_complete
from daecore.storage.index import chunk_projection, connections
from tests._helpers.evidence_ids import stored
from tests._helpers.memory_revisions import tool_revision_arguments
from tests._helpers.replies import shown_packet
from tests._server_test_helpers import _BASIC_TOML, configured_server


def _ctx(name: str):
    return SimpleNamespace(session=SimpleNamespace(
        client_params=SimpleNamespace(client_info=SimpleNamespace(name=name)),
        _connection=SimpleNamespace(protocol_version='2025-06-18', state={}),
    ))


def _call(tool, **kwargs) -> dict:
    return shown_packet(tool(**kwargs))


@pytest.fixture
def served(tmp_path):
    server, _ = configured_server(_BASIC_TOML)
    tools = {tool.name: tool.fn for tool in server.mcp._tool_manager.list_tools()}
    context = serving_context()
    return SimpleNamespace(tools=tools, store=context.memory_store(), config=context.config())


def _with_index(config):
    with closing(connections.open_db(config.index_path)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        conn.commit()


def test_counts_match_what_fetch_stats_gives_agents(served):
    remember = served.tools['remember']
    _call(remember, content='the pool size is ten', model='claude-test', ctx=_ctx('Codex'))
    _call(remember, content='the retry budget is three', model='claude-test', ctx=_ctx('Claude Code'))
    _call(remember, content='the old port was 3001', model=None, ctx=None)

    report = build_memory_health(store=served.store)
    stats = _call(served.tools['fetch_stats'], filters={'id_prefix': ['mem_']}, include=['citations'])
    assert report_complete(report)
    assert report['composition']['saved']['current'] == stats['totals']['records'] == 3
    assert report['composition']['cited'] == stats['citations']['cited']
    for dimension, section in (('creator_client', 'clients'), ('creator_model', 'models')):
        grouped = _call(served.tools['fetch_stats'], filters={'id_prefix': ['mem_']}, group_by=[dimension])
        buckets = {bucket['key'][dimension]: bucket['records'] for bucket in grouped['groups']['buckets']}
        assert {item['name']: item['count'] for item in report[section]['counts']} == {
            name: count for name, count in buckets.items() if name is not None}
        assert report[section]['unknown'] == buckets.get(None, 0)
    # The model a memory was declared with, not the client it came through.
    assert {item['name'] for item in report['models']['counts']} == {'claude-test'}
    # Everything was saved today, and each save is one change in the window.
    assert [bucket['count'] for bucket in report['age']['buckets']] == [3, 0, 0, 0]
    assert report['changes']['actions'] == {'created': 3}
    # Without an index there are no support judgments to read, which is not a failure.
    assert report['citations']['state'] == 'not_applicable'


def test_a_memory_citing_a_retired_memory_is_on_the_worklist(served):
    _with_index(served.config)
    remember, supersede = served.tools['remember'], served.tools['supersede_memory']
    cited = _call(remember, content='the pool size is ten', model='claude-test', ctx=_ctx('Codex'))['id']
    text = 'the cache sizes its worker pool from the configured pool size setting'
    citing = _call(remember, content=text, model='claude-test',
                   citations=[{'target_id': cited, 'source_quote': None, 'target_quote': None}],
                   ctx=_ctx('Codex'))['id']
    retired = _call(supersede, id=cited, correction_reason='the pool size is not fixed', new_content=None,
                    model='claude-test', citations=None, ctx=_ctx('Codex'), **tool_revision_arguments(cited))
    assert retired['outcome'] == 'retired'

    report = build_memory_health(store=served.store)
    citations = report['citations']
    assert citations['state'] == 'available'
    assert (citations['counts']['needs_rechecking'], citations['counts']['gone']) == (1, 1)
    (item,) = citations['memories']
    assert (item['id'], item['status']) == (stored(served.store, citing), 'gone')
    # The opening ends on a whole word and says it was cut.
    assert item['opening'] == 'the cache sizes its worker pool from the…'
    # Saving with a citation records the citation too.
    assert report['changes']['actions'] == {'created': 2, 'cited': 1, 'superseded': 1}
