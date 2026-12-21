"""Qualifying overflow and optional close matches reuse one recall ranking."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from daecore.config import SearchConfig
from daecore.server.lifecycle import get_context as serving_context
from daecore.server.reads import recall_pages
from daecore.server.reads.continuations import ContinuationCache
from tests._helpers.evidence_ids import corp_ref, mem_ref, shown
from tests.server.test_recall_call_log import _facts, _ranked
from tests.server.test_recall_embedder_degradation import recall_boundary as recall_boundary
from tests.server.test_recall_support import served as served

QUESTION = 'deployment rollback'
# The module's own check, kept so a test can put it back over the fixture's stand-in.
_INDEX_CHECK = recall_pages.page_locations
# Long enough that a result past the whole ranks is cut to its excerpt.
PASSAGE = 'Source passage {rank}. ' + 'Roll the deployment back before the index rebuild. ' * 20


@pytest.fixture
def ask(recall_boundary, monkeypatch):  # noqa: F811 - imported fixture
    """Recall over source passages, with every ranked passage still indexed unless a test says otherwise."""
    tool, _seen = recall_boundary
    monkeypatch.setattr(recall_pages, 'page_locations', lambda _scope, ids, _texts, _dates: dict.fromkeys(ids))

    def call(question=QUESTION, **arguments):
        return json.loads(tool(question, id_prefix=['corp_'], ctx=None, **arguments))

    call.tool = tool
    return call


def _notice(reply: dict, code: str) -> dict | None:
    return next((notice for notice in reply.get('notices', ()) if notice['code'] == code), None)


def _ids(reply: dict) -> list[str]:
    return [item['id'] for item in reply['items']]


def test_a_cursor_reads_every_result_that_cleared_the_bar_once_and_in_order(ask, monkeypatch):
    _ranked(monkeypatch, [2.] * 45 + [0.] * 5, text=PASSAGE)
    first = ask()
    assert [item['rank'] for item in first['items']] == list(range(1, 21))
    assert '25 additional ranked candidate(s) met the relevance threshold: pass `cursor`' in _notice(
        first, 'recall_limit_reached')['message']
    # While the cursor reads on, the exact search is not offered in its place.
    assert not [call for call in first.get('next', ()) if call['tool'] == 'browse']

    second = ask(cursor=first['cursor'])
    assert [item['rank'] for item in second['items']] == list(range(21, 41))
    # Every result past the whole ranks is an excerpt of its passage.
    assert all(item['shortened'] and len(item['content'].encode()) <= 500
               and PASSAGE.format(rank=item['rank'] - 1).startswith(item['content']) for item in second['items'])
    assert second['cursor'] != first['cursor'] and _notice(second, 'ranked_results_exhausted') is None

    third = ask(cursor=second['cursor'])
    assert [item['rank'] for item in third['items']] == list(range(41, 46))
    assert 'cursor' not in third and _notice(third, 'ranked_results_exhausted')
    (search,) = [call for call in third['next'] if call['tool'] == 'browse']
    assert search['reason'].startswith('No ranked result is left to show. ')
    # The three pages are the forty-five qualifying passages, none twice and none below the bar.
    assert [*_ids(first), *_ids(second), *_ids(third)] == [shown(corp_ref(str(rank))) for rank in range(45)]
    # The last page used nothing up either: sent again, its cursor reads that page again.
    assert ask(cursor=second['cursor'])['items'] == third['items']


def _fix_results(monkeypatch, number: int) -> None:
    config = replace(serving_context().config(), search=SearchConfig(results=number))
    monkeypatch.setattr(serving_context(), 'config', lambda: config)


def test_a_fixed_result_count_is_a_cutoff_with_no_next_page(ask, monkeypatch):
    """The reply counts what qualified past the number, holds none of it and points to the exact search."""
    _ranked(monkeypatch, [2.] * 25 + [0.] * 5, text=PASSAGE)
    chosen = ask()
    assert len(chosen['items']) == 20 and 'cursor' in chosen

    _fix_results(monkeypatch, 8)
    reply = ask()
    assert _ids(reply) == _ids(chosen)[:8]
    assert 'cursor' not in reply
    assert '17 additional ranked candidate(s) met the relevance threshold and were omitted.' in _notice(
        reply, 'recall_limit_reached')['message']
    (search,) = [call for call in reply['next'] if call['tool'] == 'browse']
    assert search['reason'].startswith('Recall shows only its best results. ')


def test_a_fixed_result_count_shows_weaker_results_and_marks_them(ask, monkeypatch):
    _ranked(monkeypatch, [2.] + [0.] * 11)
    automatic = ask()
    assert [item['rank'] for item in automatic['items']] == [1, 2, 3, 4, 5]
    assert automatic['expansion']['available'] == 3

    _fix_results(monkeypatch, 8)
    reply = ask()
    assert [(item['rank'], bool(item.get('below_relevance_threshold'))) for item in reply['items']] == [
        (rank, rank > 1) for rank in range(1, 9)]
    # The threshold left nothing out, so nothing is reported as missing.
    assert _notice(reply, 'recall_limit_reached') is None and 'cursor' not in reply
    assert 'expansion' not in reply
    assert not [call for call in reply.get('next', ()) if call['tool'] == 'browse']


def test_each_page_of_a_partly_reranked_search_says_the_ranking_was_cut_short(ask, monkeypatch):
    """A device too slow to rerank every candidate ranks only the top: the results a cursor reads on through
    come from that ranking, so a later page says so as the first did."""
    from daecore.server.reads import execution as read_execution

    _ranked(monkeypatch, [2.] * 30)
    stub = read_execution.search_channels

    def partly_ranked(*args, **kwargs):
        results, memory, stages = stub(*args, **kwargs)
        results.ranking_read = (30, 50)
        return results, memory, stages

    monkeypatch.setattr(read_execution, 'search_channels', partly_ranked)
    first = ask()
    second = ask(cursor=first['cursor'])

    assert [item['rank'] for item in second['items']] == list(range(21, 31))
    assert _notice(second, 'ranking_partial') == _notice(first, 'ranking_partial') is not None
    assert _notice(second, 'recall_limit_reached') is None


def test_a_cursor_reads_its_page_again_until_15_minutes_after_its_last_page(ask, monkeypatch):
    now = [0.]
    monkeypatch.setattr(serving_context(), 'continuations', ContinuationCache(clock=lambda: now[0]))
    _ranked(monkeypatch, [2.] * 50)
    first = ask()
    # Every ranked candidate qualified, so more may qualify than were ranked.
    assert 'At least 30 additional ranked candidate(s)' in _notice(first, 'recall_limit_reached')['message']

    other = ask('another question', cursor=first['cursor'])
    assert (other['outcome'], other['error']['code']) == ('refused', 'invalid_cursor')

    second = ask(cursor=first['cursor'])
    assert len(second['items']) == 20
    # A page changes nothing held, so a reply that never arrived costs nothing: the cursor reads it again.
    again = ask(cursor=first['cursor'])
    assert (again['items'], again['cursor']) == (second['items'], second['cursor'])

    # Each page read keeps the results for another 15 minutes.
    now[0] = 600
    assert ask(cursor=second['cursor'])['items']
    now[0] = 1400
    assert ask(cursor=second['cursor'])['items']
    now[0] = 2301
    expired = ask(cursor=second['cursor'])
    assert expired['error']['code'] == 'cursor_expired'
    assert 'again' in expired['error']['message']


def test_a_result_that_no_longer_holds_is_left_out_and_counted_and_the_page_still_fills(ask, monkeypatch):
    _ranked(monkeypatch, [2.] * 45)
    gone = {corp_ref(str(rank)) for rank in (20, 25, 44)}
    monkeypatch.setattr(recall_pages, 'page_locations', lambda _scope, ids, _texts, _dates: dict.fromkeys(set(ids) - gone))
    first = ask()
    second = ask(cursor=first['cursor'])
    # Two of the next results are gone, so the page reads two further on to fill, and numbers what it shows.
    assert _notice(second, 'ranked_results_left_out')['count'] == 2
    assert [item['rank'] for item in second['items']] == list(range(21, 41))
    assert _ids(second) == [shown(corp_ref(str(rank))) for rank in range(21, 42) if rank != 25]
    third = ask(cursor=second['cursor'])
    assert _ids(third) == [shown(corp_ref('42')), shown(corp_ref('43'))]
    assert _notice(third, 'ranked_results_left_out')['count'] == 1
    assert 'cursor' not in third


def test_a_last_page_with_nothing_left_says_so_instead_of_keeping_an_empty_cursor(ask, monkeypatch):
    _ranked(monkeypatch, [2.] * 23)
    first = ask()
    monkeypatch.setattr(recall_pages, 'page_locations', lambda _scope, _ids, _texts, _dates: {})
    last = ask(cursor=first['cursor'])
    assert last['outcome'] == 'empty' and last['returned'] == 0 and 'cursor' not in last
    assert _notice(last, 'ranked_results_left_out')['count'] == 3 and _notice(last, 'ranked_results_exhausted')


def test_a_search_within_its_limit_keeps_nothing_and_a_cursor_page_is_no_search(ask, monkeypatch):
    from daecore.observability import rolling

    _ranked(monkeypatch, [2.] * 20 + [0.] * 5)
    assert 'cursor' not in ask() and len(serving_context().continuations) == 0

    _ranked(monkeypatch, [2.] * 25)
    first = ask()
    searches = len(rolling.RECALLS.entries())
    facts = _facts(ask.tool, QUESTION, id_prefix=['corp_'], cursor=first['cursor'])
    # The page is a call with its own row, and no search for the operator's recall window.
    assert (facts['records_read'], facts['selection'], facts['degraded']) == (5, 'confident', False)
    assert len(rolling.RECALLS.entries()) == searches


@pytest.mark.usefixtures('canonical_store_authority')
def test_a_page_reads_each_held_result_as_it_stands_now(served):  # noqa: F811 - imported fixture
    """Against a real store and index: a retired memory and a passage no longer indexed are left out,
    and a memory noted since the search is shown with its note and its current revision."""
    from contextlib import closing

    from daecore.retrieval.context_composer import context_items
    from daecore.retrieval.contracts import RetrievalRequest
    from daecore.retrieval.prefix_selection import SELECTOR_POLICY
    from daecore.server.reads import execution as read_execution
    from daecore.server.scoping import resolve_workspace_selection
    from daecore.storage.index import chunk_projection, connections
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests._helpers.memory_revisions import reviewed_targets, tool_revision_arguments
    from tests.server import test_recall_support as support

    tools, base, store = served
    kept, noted, retired, reworded = (support._remember(store, base, text) for text in (
        'The installer runs twice.', 'The installer guide is short.', 'The installer has no flags of its own.',
        'The installer needs a restart.'))
    with closing(connections.open_db(base)) as conn:
        for passage in project_chunks([
            make_chunk('Run the installer twice before an upgrade.', source_path='docs/guide.md', section_path='# Guide'),
            make_chunk('Keep the installer logs for a week.', source_path='docs/guide.md', section_path='# Guide > ## Logs'),
        ]):
            chunk_projection.insert_chunk(conn, chunk=passage, embedding=[1., 0., 0.], now_epoch=0)
        conn.commit()
    search = RetrievalRequest.search('installer', workspaces='all')
    ranked = read_execution.execute_search(search)
    # The search's own candidates, held as a tail would hold them.
    tail = [{**item, 'usefulness_probability': .9, 'selection_confident': True}
            for item in context_items(ranked.corpus_results, ranked.memory_context)]
    passages = [item['chunk_id'] for item in tail if item['channel'] == 'corpus']
    # Two held results that match nothing now: one whose text is not what was ranked, and a memory since erased.
    tail = [{**item, 'text': 'Other words were ranked.'} if item.get('memory_id') == reworded else item for item in tail]
    tail.append({**next(item for item in tail if item.get('memory_id') == kept),
                 'memory_id': mem_ref('erased since the search')})
    assert {item['memory_id'] for item in tail[:-1] if item['channel'] != 'corpus'} == {kept, noted, retired, reworded}
    assert len(passages) == 2
    cache = ContinuationCache()
    selection = {'policy': SELECTOR_POLICY, 'status': 'confident', 'depth': len(tail),
                 'calibration_id': 'a' * 64, 'estimated_precision': .9}
    held = recall_pages.first_page(search, tail, selection=selection, ranking=None, cache=cache)
    held.keep()
    before = {item['memory_id']: item['memory_revision'] for item in tail if item['channel'] != 'corpus'}

    assert support.shown_packet(tools['annotate_memory'](
        model='test-model', id=noted, content='Checked against the release.', **tool_revision_arguments(noted)))['ok']
    assert support.shown_packet(tools['correct_memory'](
        operation='retire', targets=reviewed_targets(store, [retired]), model='test-model',
        correction_reason='The claim is obsolete.'))['ok']
    # Indexing a changed file removes the passages it replaces.
    with closing(connections.open_db(base)) as conn:
        conn.execute('DELETE FROM chunks WHERE id = ?', (passages[0],))
        conn.commit()

    scope = resolve_workspace_selection('all')
    page = recall_pages.next_page(search, held.cursor, scope=scope, cache=cache)
    assert len({item.get('memory_id') or item['chunk_id'] for item in page.selected}) == len(page.selected)
    shown_now = {item.get('memory_id') or item['chunk_id']: item for item in page.selected}
    assert set(shown_now) == {kept, noted, passages[1]}
    assert shown_now[kept]['memory_revision'] == before[kept]
    assert shown_now[noted]['memory_revision'] != before[noted]
    assert [note['content'] for note in shown_now[noted]['annotations_summary']] == ['Checked against the release.']
    assert {item['chunk_id'] for item in page.selected if item['channel'] == 'corpus'} == {passages[1]}
    assert (page.left_out, len(page.selected), page.cursor) == (4, 3, None)
    assert page.first_rank == 21 and page.selection['depth'] == len(page.selected)


def test_a_check_that_cannot_run_refuses_the_page_and_leaves_the_cursor_usable(ask, monkeypatch):
    from daecore.server.reads import execution as read_execution
    from daecore.server.scoping import CorpusWorkspaceSelection

    _ranked(monkeypatch, [2.] * 25)
    first = ask()
    # With no index or registry to ask, nothing is known about a passage: that is a refusal, never
    # "no longer indexed".
    monkeypatch.setattr(recall_pages, 'page_locations', _INDEX_CHECK)
    with monkeypatch.context() as broken:
        broken.setattr(serving_context(), 'query_searcher', lambda: None)
        refused = ask(cursor=first['cursor'])
    assert (refused['outcome'], refused['error']['code']) == ('error', 'retrieval_changed')
    with monkeypatch.context() as broken:
        # The selection `current` resolves to when the workspace registry cannot be read.
        broken.setattr(read_execution, 'resolve_workspace_selection',
                       lambda *_args, **_kwargs: CorpusWorkspaceSelection.unresolved('registry_unreadable'))
        refused = ask(cursor=first['cursor'])
    assert refused['error']['code'] == 'workspace_registry_unavailable'
    # Nothing held changed, so the same cursor reads the page once both answer again.
    monkeypatch.setattr(recall_pages, 'page_locations', lambda _scope, ids, _texts, _dates: dict.fromkeys(ids))
    assert [item['rank'] for item in ask(cursor=first['cursor'])['items']] == list(range(21, 26))


def test_json_search_names_other_files_without_adding_a_result(served, monkeypatch, capsys):  # noqa: F811
    from argparse import Namespace
    from contextlib import closing

    from daecore.cli.commands.retrieval.search import cmd_search
    from daecore.retrieval.contracts import RetrievalResponse
    from daecore.server.reads.execution import execute_retrieval
    from daecore.storage.index import chunk_projection, connections
    from tests._helpers.chunks import make_chunk, project_chunks

    _, base, _ = served
    with closing(connections.open_db(base)) as conn:
        for chunk in project_chunks([make_chunk('Installer proof.', workspace_id='ws-test', source_path=path)
                                     for path in ('one.md', 'two.md')]):
            chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=0)
        conn.commit()
    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval',
                        lambda request: RetrievalResponse.from_payload(execute_retrieval(request).response.to_payload()))
    assert cmd_search(Namespace(query='Installer', all_workspaces=True, result_type='corpus', json=True)) == 0
    item, = json.loads(capsys.readouterr().out)['items']
    other, = {'one.md', 'two.md'} - {item['source_path']}
    assert item['also_in'] == {'count': 1, 'files': [{'workspace_id': 'ws-test', 'source_path': other}]}


def test_a_memory_page_only_names_files_still_served(served):  # noqa: F811
    from contextlib import closing
    from dataclasses import replace

    from daecore.memory import index_projection
    from daecore.retrieval.context_composer import context_items
    from daecore.retrieval.contracts import RetrievalRequest
    from daecore.server.reads.execution import execute_search
    from daecore.server.scoping import resolve_workspace_selection
    from daecore.storage.index import chunk_projection, connections
    from daecore.workspace.registry import (
        WorkspaceEntry,
        load_registry,
    )
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests._helpers.workspace_registry import register_workspace, save_registry

    _, base, store = served
    text = 'The installer checks the deployment.'
    record = store.remember(text).record
    with closing(connections.open_db(base)) as conn:
        index_projection.project_record(conn, record, [1., 0., 0.])
        chunk, = project_chunks([make_chunk(text, workspace_id='ws-test', source_path='copy.md')])
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=0)
        conn.commit()
    request = RetrievalRequest.search('installer', workspaces='all')
    ranked = execute_search(request)
    item, = (r for r in context_items(ranked.corpus_results, ranked.memory_context) if r.get('memory_id') == record.id)
    expected = {'count': 1, 'files': [{'workspace_id': 'ws-test', 'source_path': 'copy.md'}]}
    assert item['also_in'] == expected
    cache = ContinuationCache()
    held = recall_pages.first_page(request, [dict(item, usefulness_probability=.9)], selection={}, ranking=None, cache=cache)
    held.keep()

    def read():
        result, = recall_pages.next_page(request, held.cursor, scope=resolve_workspace_selection('all'), cache=cache).selected
        assert result['memory_id'] == record.id
        return result.get('also_in')

    assert read() == expected
    # Other files are optional for a memory: with no index to ask, the page still serves it, without them.
    with pytest.MonkeyPatch.context() as broken:
        broken.setattr(serving_context(), 'query_searcher', lambda: None)
        assert read() is None
    assert read() == expected
    sibling = base.parent / 'other-workspace'
    sibling.mkdir()
    register_workspace(WorkspaceEntry('ws-other', 'Other', str(sibling)))
    registry = load_registry()
    save_registry(replace(registry, workspaces=tuple(
        replace(w, disabled=True) if w.workspace_id == 'ws-test' else w for w in registry.workspaces)))
    assert resolve_workspace_selection('all').workspace_ids == ('ws-other',)
    assert read() is None


def test_cursor_other_files_follow_current_scope_and_withdrawals(served):  # noqa: F811 - imported fixture
    from contextlib import closing
    from datetime import date

    from daecore.retrieval.contracts import RetrievalRequest
    from daecore.server.scoping import CorpusWorkspaceSelection
    from daecore.storage.index import chunk_projection, connections
    from daecore.time_utils import UTC_CALENDAR
    from tests._helpers.chunks import make_chunk, project_chunks

    _, base, _ = served
    chunks = project_chunks([make_chunk('Identical passage.', workspace_id=ws, source_path=path)
                             for ws, path in [('ws-test', 'a.md'), ('ws-test', 'b.md'), ('ws-away', 'c.md')]])
    with closing(connections.open_db(base)) as conn:
        for chunk in chunks:
            row = chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=0)
            chunk['id'], = conn.execute('SELECT id FROM chunks WHERE rowid=?', (row,)).fetchone()
        conn.commit()
    search = RetrievalRequest.search('identical', workspaces='all')
    item = {'channel': 'corpus', 'chunk_id': chunks[0]['id'], 'usefulness_probability': .9,
            'also_in': {'count': 2, 'files': [{'workspace_id': chunk['workspace_id'], 'source_path': chunk['source_path']}
                                              for chunk in chunks[1:]]}}
    cache = ContinuationCache()
    held = recall_pages.first_page(search, [item], selection={}, ranking=None, cache=cache)
    held.keep()
    scope = CorpusWorkspaceSelection.pinned('ws-test')
    def read():
        result, = recall_pages.next_page(search, held.cursor, scope=scope, cache=cache).selected
        return result.get('also_in')
    assert read() == {'count': 1, 'files': [{'workspace_id': 'ws-test', 'source_path': 'b.md'}]}
    with closing(connections.open_db(base)) as conn:
        conn.execute("UPDATE chunks SET corpus_date='2026-09-02' WHERE id=?", (chunks[0]['id'],))
        conn.commit()
    # The duplicate in the same workspace is undated and cannot be offered by a dated recall.
    day = date(2026, 9, 2)
    dated = RetrievalRequest.search('identical', workspaces='all', recorded_from=day.isoformat())
    held_day = recall_pages.first_page(dated, [item], selection={}, ranking=None, cache=cache,
                                       dates=UTC_CALENDAR.select(day, None))
    held_day.keep()
    dated_item, = recall_pages.next_page(dated, held_day.cursor, scope=scope, cache=cache).selected
    assert not dated_item.get('also_in')
    with closing(connections.open_db(base)) as conn:
        conn.execute('DELETE FROM chunks WHERE id=?', (chunks[1]['id'],))
        conn.commit()
    assert not read()


def test_a_cursor_page_that_reaches_the_agent_ends_a_run_of_search_timeouts(ask, monkeypatch):
    """A cursor page that replies answered in time, as a first page does, so earlier timeouts stop repeating."""
    from daecore.observability.rolling import record_search_timeout, search_timeouts

    _ranked(monkeypatch, [2.] * 45)
    first = ask()
    record_search_timeout(None)
    record_search_timeout(None)

    assert ask(cursor=first['cursor'])['items']
    assert search_timeouts()['count'] == 0


def test_optional_expansion_is_one_low_confidence_page_without_a_second_search(ask, monkeypatch):
    from daecore.server.reads import execution

    _ranked(monkeypatch, [2., 1.5, 1.15, 1.05, 1., .92, .82, .75, .70], text=PASSAGE)
    first = ask()
    assert first['returned'] == 5
    assert [item.get('below_relevance_threshold', False) for item in first['items']] == [False] * 3 + [True] * 2
    assert 'cursor' not in first and first['expansion']['available'] == 3
    assert _notice(first, 'recall_limit_reached') is None
    cursor = first['expansion']['cursor']
    monkeypatch.setattr(execution, 'search_channels', lambda *_a, **_kw: pytest.fail('repeated search'))
    assert ask('unrelated question', cursor=cursor)['error']['code'] == 'invalid_cursor'
    more = ask(cursor=cursor)
    assert [item['rank'] for item in more['items']] == [6, 7, 8]
    assert _ids(first) + _ids(more) == [shown(corp_ref(str(i))) for i in range(8)]
    assert all(item['below_relevance_threshold'] for item in more['items'])
    assert more['relevance'] == 'low_confidence'
    assert 'expansion' not in more and 'cursor' not in more
    assert ask(cursor=cursor)['items'] == more['items']
    facts = _facts(ask.tool, QUESTION, id_prefix=['corp_'], cursor=cursor)
    assert (facts['qualified'], facts['records_read']) == (0, 3)


def test_expansion_preserves_absolute_excerpt_ranks_with_long_multibyte_text(ask, monkeypatch):
    passage = 'Report {rank}. ' + '確認' * 950
    _ranked(monkeypatch, [1.15] * 12 + [1.05] * 10, text=passage)
    first = ask()
    assert first['returned'] == 14 and first['expansion']['available'] == 3
    last = ask(cursor=first['expansion']['cursor'])
    assert [item['rank'] for item in last['items']] == [15, 16, 17]
    assert 'cursor' not in last and 'expansion' not in last
    for item in first['items'][12:] + last['items']:
        assert item['below_relevance_threshold'] and item['shortened']
        assert 0 < len(item['content'].encode()) <= 500
        assert passage.format(rank=item['rank'] - 1).startswith(item['content'])


def test_optional_page_keeps_low_confidence_and_rechecks_scope(ask, monkeypatch):
    _ranked(monkeypatch, [.6] * 10)
    first = ask()
    assert first['relevance'] == 'low_confidence' and first['returned'] == 5
    assert any(call['tool'] == 'browse' for call in first['next'])
    monkeypatch.setattr(recall_pages, 'page_locations', lambda *_: {})
    empty = ask(cursor=first['expansion']['cursor'])
    assert empty['outcome'] == 'empty' and empty['returned'] == 0
    assert _notice(empty, 'ranked_results_left_out')
    assert 'cursor' not in empty and 'expansion' not in empty


def test_expansion_unavailable_without_a_hold_or_in_fixed_mode(ask, monkeypatch):
    _ranked(monkeypatch, [.6] * 12)
    monkeypatch.setattr(serving_context(), 'continuations', ContinuationCache(max_bytes=1))
    first = ask()
    assert first['returned'] == 5 and 'expansion' not in first
    _fix_results(monkeypatch, 4)
    fixed = ask()
    assert fixed['returned'] == 4 and 'expansion' not in fixed and 'cursor' not in fixed


@pytest.mark.usefixtures('canonical_store_authority')
def test_only_delivered_expansion_memories_count_and_none_earn_distinct_credit(served):  # noqa: F811
    import asyncio
    from types import SimpleNamespace

    from daecore.read_vocabulary import RECORDS
    from daecore.retrieval.context_composer import context_items
    from daecore.retrieval.contracts import RetrievalRequest
    from daecore.retrieval.prefix_selection import SELECTOR_POLICY
    from daecore.server.reads.execution import continue_search, execute_search
    from daecore.server.response_write import RESPONSE_WRITE_SCOPE_KEY, ResponseWrite
    from tests._helpers.memory_revisions import reviewed_targets, tool_revision_arguments
    from tests.server import test_recall_support as support

    tools, base, store = served
    noted = support._remember(store, base, 'The installer checks the deployment.')
    retired = support._remember(store, base, 'The installer needs an initial restart.')
    request = RetrievalRequest.search('installer', workspaces='all', id_prefix=RECORDS)
    ranked = execute_search(request)
    tail = [dict(item, usefulness_probability=.7, selection_confident=False)
            for item in context_items(ranked.corpus_results, ranked.memory_context)
            if item.get('memory_id') in (noted, retired)]
    assert len(tail) == 2
    cache = serving_context().continuations
    selection = dict(policy=SELECTOR_POLICY, status='confident', depth=5,
                     calibration_id='a' * 64, estimated_precision=.85)
    offer = recall_pages.first_page(request, tail, selection=selection, ranking=ranked.response.ranking, cache=cache)
    offer.keep()
    assert offer.expansion_count == 2 and selection['status'] == 'confident'
    assert support.shown_packet(tools['annotate_memory'](
        model='test-model', id=noted, content='Only on Windows.', **tool_revision_arguments(noted)))['ok']
    assert support.shown_packet(tools['correct_memory'](
        operation='retire', targets=reviewed_targets(store, [retired]), model='test-model',
        correction_reason='Restart is no longer required.'))['ok']

    page = continue_search(request, offer.cursor, continuations=cache)
    assert page.page.left_out == 1
    item, = page.bundle['items']
    assert item['memory_id'] == noted and item['rank'] == 6
    assert item['annotations_summary'][0]['content'] == 'Only on Windows.'
    write = ResponseWrite()
    ctx = SimpleNamespace(request_context=SimpleNamespace(
        request=SimpleNamespace(scope={RESPONSE_WRITE_SCOPE_KEY: write}), request_id=7))
    reply = tools['recall']('installer', workspaces='all', cursor=offer.cursor, ctx=ctx)
    text = reply.content[0].text
    visible, = json.loads(text)['items']
    assert (visible['id'], visible['rank'], visible['below_relevance_threshold']) == (shown(noted), 6, True)
    frame = {'jsonrpc': '2.0', 'id': 7, 'result': {'content': [{'type': 'text', 'text': text}]}}
    write.append(json.dumps(frame).encode())
    facts = store.database.recall_return_facts([noted, retired])
    assert all(row['times_returned_by_recall'] == 0 for row in facts.values())
    asyncio.run(write.finish())
    occurrence = store.delivered_query('occ_' + write.response_id.removeprefix('resp_'))
    link, = occurrence['links']
    assert (link['memory_id'], link['final_rank'], link['counted']) == (noted, 6, False)
    facts = store.database.recall_return_facts([noted, retired])
    assert (facts[noted]['times_returned_by_recall'], facts[noted]['distinct_returns']) == (1, 0)
    assert facts[retired]['times_returned_by_recall'] == 0
