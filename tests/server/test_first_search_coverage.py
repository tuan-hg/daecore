"""A partial workspace is searchable, with visible limits on every document read."""
import json
from contextlib import closing

import pytest

import daecore.server.tools.recall as server_tools_recall
from daecore.memory.filter_request import compile_filters
from daecore.server.reads.exact import Request, fetch_stats
from daecore.server.scoping import CorpusWorkspaceSelection
from daecore.storage.index import connections
from daecore.workspace.registry import load_registry
from tests._helpers.records import commit_test_records, make_record
from tests._server_test_helpers import text_of as _text
from tests.server.test_exact_search import add_passage
from tests.server.test_exact_search import exact_population as exact_population
from tests.server.test_health_tool import configured as configured
from tests.server.test_health_tool import indexed as indexed
from tests.server.test_health_tool import surfaces
from tests.server.test_recall_channel_fusion import fused_recall as fused_recall
from tests.server.test_recent_context import BASE, _source
from tests.server.test_recent_context import activity_store as activity_store
from tests.server.test_recent_context import recent as recent


def _mark_initial_indexing(conn, workspace_id):
    """A new workspace whose first publication still has a file waiting for its first turn."""
    from daecore.retrieval.sweep import owe_sweep
    from daecore.storage.index import file_ledger
    from daecore.time_utils import format_time, utc_now

    now = utc_now()
    file_ledger.add_files(conn, [file_ledger.LedgerFile(workspace_id, 'waiting.md', 'discovered')])
    file_ledger.mark(conn, workspace_id, {'waiting.md': 'read'}, format_time(now))
    conn.commit()
    owe_sweep(conn, workspace_id, file_ledger.INITIAL_INDEXING, now)


def test_recall_discloses_partial_index_on_hits_and_misses_only_for_documents(fused_recall, tmp_path):
    fused_recall()
    with closing(connections.open_db(tmp_path / 'fused.db')) as writer:
        _mark_initial_indexing(writer, 'ws-test')

    def recall(**options):
        reply = json.loads(_text(server_tools_recall.recall('corpus passage', **options)))
        assert reply['outcome'] in {'served', 'empty'}
        return reply['returned'], [n['code'] for n in reply.get('notices', ())]

    count, codes = recall(id_prefix=['corp_'])
    assert count and codes.count('source_index_building') == 1
    count, codes = recall(id_prefix=['corp_'], recorded_to='2000-01-01')
    assert count == 0 and codes.count('source_index_building') == 1
    count, codes = recall(id_prefix=['mem_'])
    assert count and 'source_index_building' not in codes


def test_health_distinguishes_a_searchable_first_group_from_a_finished_index(indexed):
    entry, = load_registry().serving_workspaces()
    with closing(connections.open_db(indexed.index_path)) as conn:
        _mark_initial_indexing(conn, entry.workspace_id)

    packet, _ = surfaces()
    assert packet['readiness']['index'] == 'building'
    assert 'source_index_building' in {notice['code'] for notice in packet['notices']}


@pytest.mark.usefixtures('canonical_store_authority')
def test_partial_document_feed_reports_only_selected_workspaces(recent):
    searcher, _, _, snapshot = recent
    _source(searcher, 'ready.md', 'A searchable document.', BASE)
    _mark_initial_indexing(searcher.conn, 'a')
    page = snapshot()
    assert page['items'] and page['degradations'] == ['source_index_building']
    assert not snapshot(selection=CorpusWorkspaceSelection.pinned('other'))['degradations']


@pytest.mark.usefixtures('canonical_store_authority')
def test_initial_workspace_counts_wait_for_full_coverage_but_memory_counts_still_work(exact_population):
    searcher, database, deps = exact_population
    commit_test_records(database, [make_record('one note')])
    add_passage(searcher, 'ready.md', 'one indexed file', '2026-10-17')
    _mark_initial_indexing(searcher.conn, 'a')
    combined = fetch_stats(Request(compile_filters(None, resolve_workspace=lambda value: value)), **deps)
    assert not combined['complete'] and 'totals' not in combined
    assert 'source_index_building' in combined['degradations']
    memory = fetch_stats(Request(compile_filters({'id_prefix': ['mem_']}, resolve_workspace=lambda value: value)), **deps)
    assert memory['complete'] and memory['totals']['records'] == 1 and not memory['degradations']
