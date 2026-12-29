"""Memory health reads the population agents count through fetch_stats, from one canonical store."""
from __future__ import annotations

import json
import time
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import ANY

import pytest

from daecore.server.lifecycle import get_context as serving_context
from daecore.status.memory_health import build_memory_health, report_complete
from daecore.time_utils import utc_now
from tests._helpers.evidence_ids import stored
from tests._helpers.memory_revisions import correction_arguments
from tests._helpers.replies import shown_packet
from tests._helpers.serving_index import create_index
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
    create_index(config.index_path)


def test_creator_health_consumes_all_group_pages_including_late_unknowns(served):
    from daecore.memory.records.authorship import MemoryAuthor

    for index in range(101):
        served.store.remember(f'A fact from writer number {index}.', author=MemoryAuthor(model=f'Model-{index:03}'))
    served.store.remember('A fact with no recorded model.')
    report = build_memory_health(store=served.store)
    assert report['models']['state'] == 'available'
    assert {item['name']: item['count'] for item in report['models']['counts']} == {
        f'Model-{index:03}': 1 for index in range(101)
    }
    assert report['models']['unknown'] == 1


def test_names_upkeep_stops_after_a_record_batch_and_remains_readable(served, monkeypatch):
    from dataclasses import replace

    from daecore.memory.code_references.support import NameSupportRead, read_names_upkeep
    from daecore.request_deadline import ReadBudgetExceeded, read_budget
    from daecore.workspace.registry import load_registry
    from tests._helpers.name_rounds import publish_round
    from tests._helpers.workspace_registry import save_registry

    _with_index(served.config)
    registry = load_registry()
    save_registry(replace(registry, workspaces=tuple(replace(entry, disabled=True) for entry in registry.workspaces)))
    for index in range(129):
        served.store.remember(f'Fact {index} names docs/guide.md.')
    # Every workspace is disabled, so the check that publishes can check no name: none is a problem.
    assert publish_round(served.store, time.time(), workspaces=()).published
    counts, batches, now = NameSupportRead.counts, [], [0.0]

    def expire_after_batch(view, records, **kwargs):
        records = tuple(records)
        result = counts(view, records, **kwargs)
        batches.append(len(records))
        if len(batches) == 1:
            now[0] = 28.0
        return result

    monkeypatch.setattr(NameSupportRead, 'counts', expire_after_batch)
    with read_budget(clock=lambda: now[0]), pytest.raises(ReadBudgetExceeded):
        read_names_upkeep(served.store, config=served.config)
    assert batches == [128]
    recovered = read_names_upkeep(served.store, config=served.config)
    assert recovered == {'flagged_memories': 0, 'recently_missing': 0, 'awaiting_check': 0, 'inconclusive': 0,
                         'not_tracked': 129, 'out_of_view': 0, 'published_at': ANY}


def test_counts_match_what_fetch_stats_gives_agents(served):
    remember = served.tools['remember']
    _call(remember, content='the pool size is ten', model='claude-test', ctx=_ctx('Codex'))
    _call(remember, content='the retry budget is three', model='claude-test', ctx=_ctx('Claude Code'))
    _call(remember, content='the old port was 3001', model=None, ctx=None)

    report = build_memory_health(store=served.store)
    stats = _call(served.tools['fetch_stats'], query={'where': {'id_prefix': ['mem_']}, 'reports': ['citations']})
    assert report_complete(report)
    assert report['composition']['saved']['current'] == stats['totals']['records'] == 3
    assert report['composition']['cited'] == stats['citations']['cited']
    for dimension, section in (('creator_client', 'clients'), ('creator_model', 'models')):
        grouped = _call(served.tools['fetch_stats'], query={'where': {'id_prefix': ['mem_']}, 'group': [dimension]})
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


@pytest.mark.usefixtures('canonical_store_authority')
def test_health_counts_saved_memories_once_at_the_report_instant(served, monkeypatch, set_clock, capsys):
    from argparse import Namespace
    from datetime import UTC, datetime

    from daecore.cli.commands.status.command import cmd_status
    from daecore.memory.records.authorship import MemoryAuthor
    from daecore.time_utils import format_time
    from tests._helpers.recall_returns import deliver

    now = datetime(2026, 10, 1, 12, 0, 0, 1, tzinfo=UTC)
    cutoff = now - timedelta(days=30)
    set_clock(now)
    # Each entry is one current saved memory. The CLI names describe known command-line use.
    rows = [
        ('cursor', 'cursor-vscode', cutoff), ('cursor-vscode', 'cursor', cutoff - timedelta(microseconds=1)),
        ('codex-mcp-client', 'openai-mcp', now), ('codex-mcp-client', 'test-client', cutoff),
        ('operator', 'test-client', now), ('codex-mcp-client', 'cli', now),
        (None, 'test-client', now), (None, None, None), ('codex-mcp-client', 'unknown', now),
        ('codex-mcp-client', 'another', now + timedelta(microseconds=1)), ('codex-mcp-client', None, now),
    ]
    for i, (creator, app, when) in enumerate(rows):
        record = served.store.remember(f'Saved fact number {i}.', author=MemoryAuthor(client=creator),
                                       now=cutoff - timedelta(days=1)).record
        if when:
            deliver(served.store, [record.id, record.id], name=f'report{i}', at=format_time(when), client=app,
                    rank=11, confident=False)
        if i == 3:
            deliver(served.store, [record.id], name='secondapp', at=format_time(now), client=creator)
        if i == 7:
            deliver(served.store, [record.id], name='cursorpage', at=format_time(now), client='another', rank=21)
    retired = served.store.remember('A superseded installation setting.', author=MemoryAuthor(client='app'),
                                    now=cutoff).record
    deliver(served.store, [retired.id], name='retired', at=format_time(now), client='other')
    assert _call(served.tools['correct_memory'], operation='retire', correction_reason='The setting was removed.',
                 model=None, **correction_arguments(retired.id))['outcome'] == 'retired'
    # Sharing counts the same 30 days: the memory returned a microsecond before them stays out.
    expected = {'returned_in_last_30_days': 8,
                'shared': {'returned_to_another_app': 2, 'saved_and_returned_to_agent_apps': 3}}
    assert _call(served.tools['health'], include=['telemetry'])['recall_returns'] == expected
    assert build_memory_health(store=served.store)['recall_returns'] == {'state': 'available', **expected}
    cmd_status(Namespace(json=True, verbose=True))
    status = json.loads(capsys.readouterr().out)
    memory = status['inventory']['memory']
    assert memory['observed_at'] == status['observed_at']
    assert memory['data']['returned_in_last_30_days'] == 8
    assert 'shared' not in memory['data']

    def unexpected_scan(*args, **kwargs):
        pytest.fail('this request does not read recall returns')

    monkeypatch.setattr('daecore.memory.canonical.recall_returns.summary', unexpected_scan)
    assert 'recall_returns' not in _call(served.tools['health'])
    cmd_status(Namespace(json=True))
    assert 'returned_in_last_30_days' not in json.loads(capsys.readouterr().out)['inventory']['memory']['data']


def test_a_memory_citing_a_retired_memory_is_on_the_worklist(served):
    _with_index(served.config)
    remember, correct = served.tools['remember'], served.tools['correct_memory']
    cited = _call(remember, content='the pool size is ten', model='claude-test', ctx=_ctx('Codex'))['id']
    text = 'the cache sizes its worker pool from the configured pool size setting'
    citing = _call(remember, content=text, model='claude-test',
                   citations=[{'target_id': cited, 'source_quote': None, 'target_quote': None}],
                   ctx=_ctx('Codex'))['id']
    retired = _call(correct, operation='retire', correction_reason='the pool size is not fixed',
                    model='claude-test', citations=None, ctx=_ctx('Codex'), **correction_arguments(cited))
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
    assert report['changes']['actions'] == {'created': 2, 'cited': 1, 'corrected': 1}


def test_memory_a_due_forget_will_erase_is_never_read(served):
    from daecore.memory.forget import FORGET_DELAY, plan_forget, schedule_forget
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    _with_index(served.config)
    remember, correct = served.tools['remember'], served.tools['correct_memory']
    cited = _call(remember, content='the pool size is ten', model='claude-test', ctx=_ctx('Codex'))['id']
    citing = _call(remember, content='the cache sizes its worker pool from the configured pool size setting',
                   model='claude-test', citations=[{'target_id': cited, 'source_quote': None, 'target_quote': None}],
                   ctx=_ctx('Codex'))['id']
    _call(correct, operation='retire', correction_reason='the pool size is not fixed',
          model='claude-test', citations=None, ctx=_ctx('Codex'), **correction_arguments(cited))
    assert build_memory_health(store=served.store)['citations']['memories']
    # Asked long enough ago to be due now, though nothing has applied it yet.
    asked = utc_now() - FORGET_DELAY - timedelta(minutes=1)
    target = stored(served.store, citing)
    with operation_scope('daecore.cli.forget.schedule', initiator=Initiator.CLI):
        schedule_forget(served.config, plan_forget(served.config, reference=target), now=asked)
    applied = served.store.database.erasure_generation_floor()

    report = build_memory_health(store=served.store)
    assert report['citations']['state'] == 'unavailable' and 'forget' in report['citations']['error']
    # The return counts wait for the forget too; the totals beside them do not.
    assert report['composition']['state'] == 'available' and report['composition']['saved']['current'] == 1
    assert report['recall_returns']['state'] == 'unavailable' and 'forget' in report['recall_returns']['error']
    assert 'worker pool' not in json.dumps(report)
    # MCP health reads through the same owner and leaves the block out.
    assert 'citations' not in _call(served.tools['health'])
    telemetry = _call(served.tools['health'], include=['telemetry'])
    assert telemetry['recall_returns'] is None
    assert 'recall_returns_unavailable' in {notice['code'] for notice in telemetry['notices']}
    # Reading applied nothing; erasing stays with the forget's own sweep.
    assert served.store.database.erasure_generation_floor() == applied
    assert served.store.get(target) is not None


def test_a_forget_that_falls_due_between_two_calls_is_applied_before_the_second_reads(served):
    from daecore.memory.forget import FORGET_DELAY, plan_forget, schedule_forget
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    _with_index(served.config)
    kept, first, second = (
        _call(served.tools['remember'], content=f'the {word} release waits for a review', model='claude-test',
              ctx=_ctx('Codex'))['id'] for word in ('spring', 'summer', 'autumn'))
    for number, gone in enumerate((first, second), start=1):
        # The first forget creates the record that the service then keeps open for the second.
        assert _call(served.tools['inspect'], id=gone)['ok'] and _call(served.tools['inspect'], id=kept)['ok']
        with operation_scope('daecore.cli.forget.schedule', initiator=Initiator.CLI):
            schedule_forget(served.config, plan_forget(served.config, reference=stored(served.store, gone)),
                            now=utc_now() - FORGET_DELAY - timedelta(minutes=1))
        refused = _call(served.tools['inspect'], id=gone)
        assert not refused['ok'] and refused['code'] == 'not_found', refused
        assert served.store.database.erasure_generation_floor() == number
    assert _call(served.tools['inspect'], id=kept)['ok']


def test_recent_changes_and_ages_count_only_their_own_days(served):
    long_ago = utc_now() - timedelta(days=60)
    served.store.remember('the build cache lives under the home folder', now=long_ago)
    retired = served.store.remember('the retry budget is five', now=long_ago).record
    _call(served.tools['correct_memory'], operation='retire', correction_reason='the budget changed',
          model='claude-test', citations=None, ctx=_ctx('Codex'),
          **correction_arguments(retired.id))

    report = build_memory_health(store=served.store)
    # Saved two months ago and retired today: only the retirement changed this week.
    assert report['changes']['actions'] == {'corrected': 1}
    assert [bucket['count'] for bucket in report['age']['buckets']] == [0, 0, 1, 0]
