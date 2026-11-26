"""browse and fetch_stats: exact populations, closed filters, stable cursors, exact counts."""
from __future__ import annotations

import json
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.coordinates import Origin
from daecore.server.lifecycle import get_context as serving_context
from daecore.server.reads.exact import DEFAULT_PAGE_LIMITS
from tests._helpers.deadlines import use_read_clock
from tests._helpers.evidence_ids import shown, stored
from tests._helpers.labels import CONTRACT, OLD_CONTRACT, label, put_label, remember_labeled
from tests._helpers.memory_revisions import correction_arguments, tool_revision_arguments
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.records import make_record
from tests._helpers.replies import rendered, shown_packet
from tests._server_test_helpers import _BASIC_TOML, configured_server, text_of


@pytest.fixture(autouse=True)
def staged_classifier(monkeypatch):
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)


def _ctx(name: str):
    return SimpleNamespace(session=SimpleNamespace(
        client_params=SimpleNamespace(client_info=SimpleNamespace(name=name)),
        _connection=SimpleNamespace(protocol_version='2025-06-18', state={}),
    ))


def _call(tool, **kwargs) -> dict:
    """The validated packet a call built; its rendering is checked where the reply matters."""
    return shown_packet(tool(**kwargs))


@pytest.mark.parametrize('tool_name', ['browse', 'fetch_stats'])
def test_an_unreadable_registry_is_an_operator_error_not_the_request(population, monkeypatch, tool_name):
    monkeypatch.setattr('daecore.server.scoping.load_registry_or_none', lambda: None)
    failed = _call(population.tools[tool_name], workspaces='all')
    assert (failed['outcome'], failed['code'], failed['by']) == ('error', 'workspace_registry_unavailable', 'operator')


@pytest.fixture
def population(tmp_path):
    """A frozen eligible population enumerated independently of the tools."""
    from daecore.memory.consent import consent_state
    from daecore.sync.consent import grant_install_sources

    server, _ = configured_server(_BASIC_TOML)
    tools = {tool.name: tool.fn for tool in server.mcp._tool_manager.list_tools()}
    store = serving_context().memory_store()
    # Exact state needs the exclusive store lease, so it is installed before
    # any tool write hands the projection drainer work to admit.
    grant_install_sources([SimpleNamespace(
        kind='codex', consent_key='imported:codex', workspace_id=None,
        path=Path(tmp_path) / 'native-memory', segment_key='', files=(),
    )])
    imported = make_record('Imported host note.', origin=Origin.IMPORTED, origin_subtype='codex',
                           metadata={'_daecore_source_id': consent_state()['imported:codex']['source_id']})
    set_exact_record_state(store, [imported])
    codex, claude = _ctx('Codex'), _ctx('Claude Code')
    a = _call(tools['remember'], content='the pool size is ten', model='claude-test', ctx=codex)['id']
    b = _call(tools['remember'], content='the retry budget is three', model='gpt-test', ctx=codex)['id']
    noted = _call(tools['annotate_memory'], id=b, content='Checked on the cluster.',
                  model='claude-test', ctx=claude,
        **tool_revision_arguments(b),
    )
    assert noted['ok']
    c = _call(tools['remember'], content='the old port was 3001', model=None, ctx=None)['id']
    replaced = _call(tools['correct_memory'], operation='replace', correction_reason='the port moved',
                     new_content='the port is 3000', model='claude-test',
                     citations=[{'target_id': a}], ctx=codex,
        **correction_arguments(c),
    )
    assert replaced['outcome'] == 'replaced'
    d = replaced['id']
    # Tool responses name records by their short form; the store keys them canonically.
    return SimpleNamespace(tools=tools, store=store, a=a, b=b, c=c, d=d, e=shown(imported.id),
                           codex_client=json.loads(json.dumps(_creator_client(store, stored(store, a)))))


def _creator_client(store, record_id: str):
    from daecore.memory.records.contracts import MemoryEventType

    event = next(e for e in store.subject_events_for_record(record_id) if e.event_type is MemoryEventType.CREATED)
    return event.metadata['client']


MEMORY_ONLY = {'id_prefix': ['mem_', 'imp_']}
PAGE_SIZE = DEFAULT_PAGE_LIMITS.max_positions


def _ids(packet) -> set[str]:
    assert packet['ok'], packet
    return {item['id'] for item in packet['items']}


@pytest.mark.parametrize('filters', [
    MEMORY_ONLY, {'id_prefix': ['mem_'], 'state': 'all'}, {'id_prefix': ['mem_', 'imp_'], 'contains': 'port'},
    # This population has no source index, so both counts stop and say so.
    {'contains': 'port'},
])
def test_totals_count_the_listed_population_as_fetch_stats_does(population, filters):
    from tests._helpers.replies import rendered

    reply = rendered(population.tools['browse'](query={'where': filters, 'include': ['totals']}, workspaces='all'))
    stats = _call(population.tools['fetch_stats'], query={'where': filters}, workspaces='all')
    if stats.get('complete') is False:
        assert reply['totals'] == {'complete': False, 'reason': stats['reason']}
    else:
        assert reply['totals'] == stats['totals'] and reply['totals']['records'] >= len(reply['items'])
    # Unasked, there are no totals and nothing says more could be asked for.
    plain = rendered(population.tools['browse'](query={'where': filters}, workspaces='all'))
    assert 'totals' not in plain and 'totals' not in plain.get('more', {})


def test_totals_out_of_time_say_why_and_give_no_number(population, monkeypatch):
    import daecore.server.reads._exact_statistics as statistics
    from tests._helpers.replies import rendered

    now = [0.0]
    use_read_clock(monkeypatch, lambda: now[0])
    count = statistics.count_population

    def expired(*args, **kwargs):
        now[0] = 28.0
        return count(*args, **kwargs)

    monkeypatch.setattr(statistics, 'count_population', expired)
    reply = rendered(population.tools['browse'](query={'where': MEMORY_ONLY, 'include': ['totals']}, workspaces='all'))
    assert reply['totals'] == {'complete': False, 'reason': 'the aggregate exceeded its time budget'}
    assert reply['items']


def test_later_pages_carry_the_first_pages_totals_instead_of_counting_again(population, monkeypatch):
    import daecore.server.reads._exact_statistics as statistics

    for index in range(PAGE_SIZE):
        _call(population.tools['remember'], content=f'filler record number {index}', model='claude-test', ctx=None)
    counted = []
    count = statistics.count_population
    monkeypatch.setattr(statistics, 'count_population',
                        lambda *args, **kwargs: counted.append(1) or count(*args, **kwargs))
    query = {'where': MEMORY_ONLY, 'include': ['totals']}
    first = _call(population.tools['browse'], query=query, workspaces='all')
    assert first['cursor'] and first['totals']['records'] > PAGE_SIZE
    second = _call(population.tools['browse'], query=query, cursor=first['cursor'], workspaces='all')
    # The second page reports the same exact count, read from the cursor.
    assert second['totals'] == first['totals'] and counted == [1]


def test_items_show_unknown_project_when_its_name_was_lost(population):
    from daecore.workspace.identity import mint_workspace_id
    from tests._helpers.replies import rendered

    removed = mint_workspace_id(set())
    kept = population.store.remember('kept after its workspace was removed', author=MemoryAuthor(workspace_id=removed)).record
    reply = rendered(population.tools['browse'](query={'where': {'id_prefix': ['mem_']}}, workspaces='all'))
    # Its id is the one name that still selects the memory, as origin_workspace.
    assert {item['id']: item.get('workspace') for item in reply['items']}[shown(kept.id)] == 'Unknown project'
    assert 'workspace_id' not in json.dumps(reply)


@pytest.mark.parametrize('name', ['browse', 'fetch_stats'])
def test_origin_filter_resolves_a_removed_id_from_retained_memory(population, name):
    from daecore.workspace.identity import mint_workspace_id
    from daecore.workspace.registry import load_registry

    retired = mint_workspace_id(set())
    missing = mint_workspace_id({retired})
    record = population.store.remember('retained from a removed workspace', author=MemoryAuthor(workspace_id=None)).record
    population.store.remember(record.content, author=MemoryAuthor(workspace_id=retired))
    before = load_registry()
    assert before.get(retired) is None
    tool = population.tools[name]
    packet = _call(tool, query={'where': {'id_prefix': ['mem_'], 'origin_workspace': retired}}, workspaces='all')
    assert packet['ok'], packet
    if name == 'browse':
        assert _ids(packet) == {shown(record.id)}
    else:
        assert packet['totals']['mem_'] == 1
    absent = _call(tool, query={'where': {'id_prefix': ['mem_'], 'origin_workspace': missing}}, workspaces='all')
    assert absent['code'] == 'invalid_filter'
    assert load_registry() == before


@pytest.mark.parametrize('name', ['browse', 'fetch_stats'])
def test_registered_corpus_origin_does_not_scan_retained_memory_origins(population, monkeypatch, name):
    from daecore.workspace.registry import load_registry

    entry = load_registry().workspaces[0]

    def unavailable(*args, **kwargs):
        raise AssertionError('a registered corpus origin must not scan retained memory origins')

    # Recovery admission may read memory even for corpus-only tools. The
    # origin resolver must still use the known registry entry directly.
    monkeypatch.setattr('daecore.memory.filter_sql.retained_origin_exists', unavailable)
    packet = _call(population.tools[name],
                   query={'where': {'id_prefix': ['corp_'], 'origin_workspace': entry.display_name}}, workspaces='all')
    assert packet['ok'], packet


def test_browse_lists_the_exact_current_population_with_attribution(population):
    browse = population.tools['browse']
    packet = _call(browse, workspaces='all')
    # No corpus index is built here, so a population that includes corpus
    # occurrences says so; a memory-only population is served in full.
    assert packet['outcome'] == 'degraded' and packet['cursor'] is None
    assert [notice['code'] for notice in packet['notices']] == ['corpus_index_unavailable']
    memory_only = _call(browse, query={'where': {'id_prefix': ['mem_', 'imp_']}}, workspaces='all')
    assert memory_only['outcome'] == 'served' and 'notices' not in memory_only
    assert _ids(memory_only) == _ids(packet)
    assert _ids(packet) == {population.a, population.b, population.d, population.e}
    by_id = {item['id']: item for item in packet['items']}
    assert not any({'type', 'kind', 'reference', 'memory_id'} & item.keys() for item in packet['items'])
    assert by_id[population.a]['created_by'] == {'client': population.codex_client, 'model': 'claude-test'}
    # An import has the tool it came from, never an author.
    assert 'created_by' not in by_id[population.e] and by_id[population.e]['source_provider'] == 'codex'
    assert by_id[population.d]['citations'] == 1 and by_id[population.d]['classification'] == 'pending'
    assert all(item['current'] for item in packet['items'])
    recorded = [item['recorded_at'] for item in packet['items']]
    assert recorded == sorted(recorded, reverse=True), 'newest_first'
    ascending = _call(browse, workspaces='all', query={'order': 'oldest_first'})
    assert [item['id'] for item in ascending['items']] == [item['id'] for item in packet['items']][::-1]
    # The request is not echoed back; asked-for totals name the kinds that were counted.
    assert 'population' not in packet


def test_memory_only_browse_survives_an_unavailable_support_index(population, monkeypatch):
    attempts = []

    def unavailable_index(*args, **kwargs):
        attempts.append(kwargs)
        raise OSError('the optional support index cannot be opened')

    monkeypatch.setattr(serving_context(), 'searcher', unavailable_index)
    packet = _call(population.tools['browse'], query={'where': MEMORY_ONLY}, workspaces='all')
    assert packet['ok'], packet
    assert attempts == [{'allow_build': False}]


def test_memory_only_stats_stay_exact_without_the_index_their_link_counts_need(population, monkeypatch):
    attempts = []

    def unavailable_index(*args, **kwargs):
        attempts.append(True)
        raise OSError('the index cannot be opened')

    monkeypatch.setattr(serving_context(), 'searcher', unavailable_index)
    packet = _call(population.tools['fetch_stats'], query={'where': MEMORY_ONLY}, workspaces='all')
    assert packet['ok'] and packet['complete'] and set(packet['totals']) == {'records', 'mem_', 'imp_'}
    assert attempts == [] and 'notices' not in packet
    packet = _call(population.tools['fetch_stats'], query={'where': MEMORY_ONLY, 'reports': ['links']}, workspaces='all')
    assert packet['complete'] and attempts == [True]
    assert 'links' not in packet
    assert [notice['code'] for notice in packet['notices']] == ['links_unavailable']


@pytest.mark.parametrize(('filters', 'expected'), [
    ({'state': 'retired'}, {'c'}),
    ({'state': 'all'}, {'a', 'b', 'c', 'd', 'e'}),
    ({'id_prefix': ['imp_']}, {'e'}),
    ({'id_prefix': ['corp_']}, set()),
    ({'created_by': {'client': 'codex'}}, {'a', 'b', 'd'}),
    ({'created_by': {'model': None}, 'state': 'all'}, {'c'}),
    ({'contributed_by': {'client': 'claude-code', 'model': 'claude-test'}}, {'b'}),
    ({'contributed_by': {'client': 'claude-code', 'model': 'gpt-test'}}, set()),
    ({'contributed_by': {'action': 'annotated'}}, {'b'}),
    ({'contributed_by': {'action': 'corrected'}, 'state': 'all'}, {'c'}),
    ({'contributed_by': {'action': 'cited'}}, {'d'}),
    ({'recorded_from': '2999-01-01'}, set()),
    ({'recorded_to': '2999-01-01'}, {'a', 'b', 'd', 'e'}),
    ({'label': 'observation', 'strict': False}, set()),
    ({'label': 'trap', 'strict': False}, set()),
    ({'label': 'observation'}, set()),
    ({'lifecycle': 'active'}, {'a', 'b', 'd'}),
    ({'lifecycle': 'dormant'}, set()),
    ({'source_provider': 'codex'}, {'e'}),
])
def test_closed_filters_select_exactly(population, filters, expected):
    packet = _call(population.tools['browse'], query={'where': filters}, workspaces='all')
    assert _ids(packet) == {getattr(population, name) for name in expected}


def test_an_unknown_origin_workspace_is_refused_without_repeating_it(population):
    packet = _call(population.tools['browse'], query={'where': {'origin_workspace': 'SECRET-7f3a sentence'}}, workspaces='all')
    assert packet['code'] == 'invalid_filter' and 'SECRET' not in json.dumps(packet)
    assert packet['error'].startswith('origin_workspace names no workspace; registered workspaces: ')


@pytest.mark.parametrize(('filters', 'code'), [
    ({'unknown': 1}, 'invalid_filter'),
    ({'state': 'gone'}, 'invalid_filter'),
    ({'id_prefix': []}, 'invalid_filter'),
    ({'contributed_by': {'action': 'edited'}}, 'invalid_filter'),
    ({'contributed_by': {'action': []}}, 'invalid_filter'),
    ({'contributed_by': {'action': {}}}, 'invalid_filter'),
    ({'created_by': {}}, 'invalid_filter'),
    ({'recorded_from': 'yesterday'}, 'invalid_filter'),
    ({'label': 'trap', 'strict': 'yes'}, 'invalid_filter'),
    ({'scored': 'yes'}, 'invalid_filter'),
    ({'scored': False, 'label': 'decision'}, 'invalid_filter'),
    ({'origin_workspace': 'no-such-workspace'}, 'invalid_filter'),
])
def test_invalid_filters_refuse_before_any_read(population, filters, code):
    packet = _call(population.tools['browse'], query={'where': filters}, workspaces='all')
    assert packet['ok'] is False and packet['code'] == code and packet['items'] == []
    assert _call(population.tools['browse'], workspaces='nope')['code'] == 'invalid_request'
    assert _call(population.tools['browse'], workspaces='all', query={'order': 'sideways'})['code'] == 'invalid_request'


def test_pages_continue_the_same_snapshot_and_refuse_after_it_moves(population):
    browse, remember = population.tools['browse'], population.tools['remember']
    for index in range(PAGE_SIZE):
        _call(remember, content=f'filler record number {index}', model='claude-test', ctx=None)
    first = _call(browse, workspaces='all')
    assert len(first['items']) == PAGE_SIZE and first['cursor']
    second = _call(browse, workspaces='all', cursor=first['cursor'])
    assert second['ok'] and second['cursor'] is None
    assert not (_ids(first) & _ids(second)) and len(_ids(first) | _ids(second)) == PAGE_SIZE + 4
    recorded = [item['recorded_at'] for item in first['items'] + second['items']]
    assert recorded == sorted(recorded, reverse=True)
    assert _call(browse, workspaces='all', query={'order': 'oldest_first'}, cursor=first['cursor'])['code'] == 'invalid_cursor'
    assert _call(browse, workspaces='all', cursor='not-a-cursor')['code'] == 'invalid_cursor'
    _call(remember, content='a write after the first page', model='claude-test', ctx=None)
    stale = _call(browse, workspaces='all', cursor=first['cursor'])
    assert stale['code'] == 'cursor_stale' and stale['items'] == []
    assert stale['retryable'] is True


@pytest.mark.parametrize('arguments', [
    {'workspaces': 'all'},
    {'query': {'where': {'contains': 'filler record'}, 'order': 'oldest_first'}, 'workspaces': 'all'},
])
def test_continuations_survive_sync_bookkeeping_but_restart_when_access_changes(population, tmp_path, arguments):
    """A completed native sync rewrites only when it ran and how much it
    mirrored; what the reader may see is unchanged, so a continuation still
    serves. Moving a workspace root changes access and restarts it."""
    from dataclasses import replace

    from daecore.memory.consent import record_import_complete
    from daecore.workspace.registry import load_registry, save_registry

    source = SimpleNamespace(kind='codex', consent_key='imported:codex', workspace_id=None,
                             path=Path(tmp_path) / 'native-memory', segment_key='', files=())
    for index in range(PAGE_SIZE + 1):
        _call(population.tools['remember'], content=f'filler record number {index}', model='claude-test', ctx=None)
    tool = population.tools['browse']
    first = _call(tool, **arguments)
    assert first['ok'] and first['cursor']
    assert record_import_complete([source], imported_count=3)
    assert record_import_complete([source], imported_count=5)
    second = _call(tool, **arguments, cursor=first['cursor'])
    assert second['ok'], second
    assert not {item['id'] for item in first['items']} & {item['id'] for item in second['items']}
    registry = load_registry()
    save_registry(replace(registry, workspaces=tuple(
        replace(entry, root_path=entry.root_path + '-moved') for entry in registry.workspaces)))
    stale = _call(tool, **arguments, cursor=first['cursor'])
    assert (stale['ok'], stale['code']) == (False, 'cursor_stale')


@pytest.mark.parametrize('contains', [None, 'retry budget'])
def test_browse_reads_bodies_in_the_indexed_page_without_per_record_queries(population, monkeypatch, contains):
    statements = []
    original = population.store.database.query_snapshot

    @contextmanager
    def tracked(**kwargs):
        with original(**kwargs) as reader:
            reader._connection().set_trace_callback(statements.append)
            try:
                yield reader
            finally:
                reader._connection().set_trace_callback(None)

    monkeypatch.setattr(population.store.database, 'query_snapshot', tracked)
    filters = {**MEMORY_ONLY, **({'contains': contains} if contains is not None else {})}
    packet = _call(population.tools['browse'], query={'where': filters}, workspaces='all')
    expected = {population.b} if contains is not None else {population.a, population.b, population.d, population.e}
    assert _ids(packet) == expected
    assert all(item['content'] for item in packet['items'])
    assert not any(statement.startswith('SELECT id, payload FROM records WHERE id =') for statement in statements)
    page_sql = next(statement for statement in statements if ' AS recorded_key' in statement)
    with population.store.database.query_snapshot() as reader:
        plan = [row['detail'] for row in reader._connection().execute('EXPLAIN QUERY PLAN ' + page_sql)]
    if contains is None:
        assert any('idx_records_timeline' in step for step in plan)
        assert not any('TEMP B-TREE' in step for step in plan), plan
    else:
        assert any('SEARCH r USING INTEGER PRIMARY KEY' in step for step in plan), plan
        assert not any(step.startswith('SCAN r ') for step in plan), plan


@pytest.mark.parametrize('tool_name', ['browse', 'fetch_stats'])
def test_corrupt_stored_metadata_is_not_reported_as_an_invalid_request(population, tool_name, caplog):
    conn = population.store.database._connection()
    record = population.store.get(stored(population.store, population.a))
    put_label(population.store, record, label('decision'))
    conn.execute('PRAGMA ignore_check_constraints=ON')
    conn.execute('UPDATE facet_labels SET content_types=? WHERE contract=?', ('not-json', CONTRACT))
    conn.execute('PRAGMA ignore_check_constraints=OFF')
    conn.commit()
    packet = _call(population.tools[tool_name], workspaces='all',
                   query={'where': MEMORY_ONLY, **({'reports': ['labels']} if tool_name == 'fetch_stats' else {})})
    assert not packet['ok'] and packet['code'] == 'metadata_unavailable'
    assert any(record.exc_info is not None for record in caplog.records)


def test_recent_context_does_not_offer_retry_for_a_malformed_cursor(population):
    packet = _call(population.tools['recent_context'], cursor='not-a-cursor')
    assert not packet['ok'] and packet['code'] == 'invalid_cursor'
    assert packet['retryable'] is False


def test_browse_cursor_refuses_after_label_arrival_changes_its_population(population):
    records = [population.store.remember(f'Unclassified population member {index}.').record
               for index in range(PAGE_SIZE)]
    filters = {'id_prefix': ['mem_'], 'scored': False}
    browse = population.tools['browse']
    first = _call(browse, query={'where': filters}, workspaces='all')
    assert len(first['items']) == PAGE_SIZE and first['cursor']
    database = population.store.database
    query_revision, record_revision, label_revision = (database.query_revision(), database.record_revision(),
                                                      database.label_revision())
    put_label(population.store, records[0], label('decision'))
    assert database.query_revision() == query_revision and database.record_revision() == record_revision
    assert database.label_revision() > label_revision
    stale = _call(browse, query={'where': filters}, workspaces='all', cursor=first['cursor'])
    assert stale['code'] == 'cursor_stale' and stale['items'] == []


def test_stats_and_browse_agree_on_current_contract_membership(population):
    older = remember_labeled(population.store, 'the cache ttl is ninety seconds',
                             content_types=['decision'], contract=OLD_CONTRACT).record
    sound = remember_labeled(population.store, 'the queue depth is forty', content_types=['decision']).record
    stats = _call(population.tools['fetch_stats'], query={'where': MEMORY_ONLY, 'reports': ['classification']}, workspaces='all')
    assert stats['classification'] == {
        'labeled': 1, 'unlabeled': 5, 'population': 6,
        'unit': 'current records whose text is labeled under the current classifier'}
    by_id = {item['id']: item for item in _call(population.tools['browse'], workspaces='all')['items']}
    assert (by_id[shown(older.id)]['classification'], by_id[shown(sound.id)]['classification']) == (
        'pending', 'complete')
    assert by_id[shown(older.id)]['roles'] is None and by_id[shown(older.id)]['content_types'] is None


@pytest.mark.parametrize('extra_filters', [{}, {'recorded_from': '2999-01-01'}])
def test_stats_report_an_exhausted_time_budget_as_incomplete(population, monkeypatch, extra_filters):
    from daecore.server.reads import exact

    fetch = exact.fetch_stats
    now = [0.0]
    use_read_clock(monkeypatch, lambda: now[0])

    def expired(*args, **kwargs):
        now[0] = 28.0
        return fetch(*args, **kwargs)

    monkeypatch.setattr(exact, 'fetch_stats', expired)
    packet = _call(population.tools['fetch_stats'], query={'where': {**MEMORY_ONLY, **extra_filters}, 'reports': ['snapshot']}, workspaces='all')
    assert packet['ok'] and packet['outcome'] == 'degraded' and packet['complete'] is False
    assert packet['reason'] == 'the aggregate exceeded its time budget'
    assert not {'totals', 'attribution', 'classification', 'citations', 'groups'} & set(packet), 'no partial numbers'
    assert 'memory_store_revision' in packet['snapshot']
    monkeypatch.setattr(exact, 'fetch_stats', fetch)
    next_call = _call(population.tools['fetch_stats'], query={'where': MEMORY_ONLY, 'reports': ['snapshot']}, workspaces='all')
    assert next_call['ok'] and next_call['complete'] and next_call['totals']['records'] == 4


@pytest.mark.parametrize('stop', ['time_budget', 'contribution_budget'])
def test_stats_close_streaming_cursors_when_a_budget_stops_the_read(population, monkeypatch, stop):
    from daecore.storage.database import DB_ERRORS

    retained = []
    clock = [0.0]
    use_read_clock(monkeypatch, lambda: clock[0])
    original = population.store.database.query_snapshot

    class Connection:
        def __init__(self, connection):
            self.connection = connection

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def execute(self, sql, parameters=()):
            cursor = self.connection.execute(sql, parameters)
            records = sql.startswith('WITH page AS MATERIALIZED (SELECT r.id,')
            contributions = sql.startswith('SELECT record_id, event_type AS kind,')
            if records or contributions:
                # Retaining the real cursor prevents garbage collection from
                # hiding a missing close on an early exit.
                retained.append(cursor)
            if (records and stop == 'time_budget') or (contributions and stop == 'contribution_budget'):
                clock[0] = 28.0
            return cursor

    class Reader:
        def __init__(self, reader):
            self.reader = reader
            self.connection = Connection(reader._connection())

        def __getattr__(self, name):
            return getattr(self.reader, name)

        def _connection(self):
            return self.connection

    @contextmanager
    def snapshot(**kwargs):
        with original(**kwargs) as reader:
            yield Reader(reader)

    monkeypatch.setattr(population.store.database, 'query_snapshot', snapshot)
    packet = _call(population.tools['fetch_stats'], query={'where': MEMORY_ONLY, 'reports': ['attribution'] if stop == 'contribution_budget' else []}, workspaces='all')
    assert packet['ok'] and not packet['complete'] and 'totals' not in packet
    assert len(retained) == (2 if stop == 'contribution_budget' else 1)
    for cursor in retained:
        with pytest.raises(DB_ERRORS, match='closed cursor'):
            cursor.fetchone()


def test_stats_page_every_group_without_truncating_counts(population, monkeypatch):
    from daecore.server.reads import exact

    tool = population.tools['fetch_stats']
    whole = _call(tool, query={'where': MEMORY_ONLY, 'group': ['creator_model']}, workspaces='all')
    monkeypatch.setattr(exact, 'fetch_stats', partial(exact.fetch_stats, limits=exact.StatsLimits(groups=2)))
    cursor, buckets = None, []
    for _ in range(10):
        packet = _call(tool, query={'where': MEMORY_ONLY, 'group': ['creator_model']}, workspaces='all', cursor=cursor)
        assert packet['ok'] and packet['complete'] and packet['totals'] == whole['totals']
        assert len(packet['groups']['buckets']) <= 2
        buckets.extend(packet['groups']['buckets'])
        cursor = packet.get('cursor')
        if cursor is None:
            break
    else:
        pytest.fail('group pages did not finish')
    assert buckets == whole['groups']['buckets']
    narrowed = _call(population.tools['fetch_stats'],
                     query={'where': {**MEMORY_ONLY, 'created_by': {'model': 'gpt-test'}}, 'group': ['creator_model']},
                     workspaces='all')
    assert narrowed['ok'] and narrowed['groups']['buckets'] == [
        {'key': {'creator_model': 'gpt-test'}, 'records': 1}]


@pytest.mark.parametrize('change', ['filters', 'write'])
def test_group_cursors_bind_the_request_and_the_observed_population(population, monkeypatch, change):
    from daecore.server.reads import exact

    monkeypatch.setattr(exact, 'fetch_stats', partial(exact.fetch_stats, limits=exact.StatsLimits(groups=1)))
    tool = population.tools['fetch_stats']
    first = _call(tool, query={'where': MEMORY_ONLY, 'group': ['creator_model']}, workspaces='all')
    assert first.get('cursor')
    filters = MEMORY_ONLY
    if change == 'write':
        population.store.remember('A new fact changes the grouped population.')
    else:
        filters = {**MEMORY_ONLY, 'state': 'all'}
    next_page = _call(tool, query={'where': filters, 'group': ['creator_model']}, workspaces='all', cursor=first['cursor'])
    assert not next_page['ok'] and next_page['code'] == ('cursor_stale' if change == 'write' else 'invalid_cursor')


def test_rendered_group_pages_fit_multibyte_names_without_losing_buckets(population):
    from tests._helpers.replies import rendered

    tool = population.tools['fetch_stats']
    initial = _call(tool, query={'where': MEMORY_ONLY, 'group': ['creator_model']}, workspaces='all')
    expected = {json.dumps(bucket['key'], sort_keys=True): bucket['records'] for bucket in initial['groups']['buckets']}
    for index in range(60):
        model = 'å­—' * 85 + str(index)
        population.store.remember(f'A separate grouped fact number {index}.', author=MemoryAuthor(model=model))
        expected[json.dumps({'creator_model': model}, sort_keys=True)] = 1
    cursor, found, pages = None, {}, 0
    for _ in range(10):
        reply = tool(query={'where': MEMORY_ONLY, 'reports': ['attribution', 'snapshot'], 'group': ['creator_model']}, workspaces='all', cursor=cursor)
        packet = rendered(reply)
        assert not reply.is_error and packet.get('complete') is not False
        assert len(reply.content[0].text.encode('utf-8')) <= 16_000
        assert packet['totals']['records'] == initial['totals']['records'] + 60
        assert 'attribution' in packet and 'snapshot' in packet and '_group_page' not in packet
        for bucket in packet['groups']['buckets']:
            key = json.dumps(bucket['key'], sort_keys=True)
            assert key not in found
            found[key] = bucket['records']
        pages += 1
        cursor = packet.get('cursor')
        if cursor is None:
            break
    else:
        pytest.fail('the fitted group cursor stopped making progress')
    assert pages > 1 and found == expected


def test_an_oversized_optional_report_is_omitted_without_losing_totals():
    from daecore.server.packets import stats_packet
    from daecore.server.rendering import ReplyView

    packet = stats_packet({'complete': True, 'totals': {'records': 42},
                           'links': {'counts': {'a' * 20_000: 42}, 'population': 42},
                           'attribution': {'known': 42, 'population': 42}},
                          duration_ms=0, view=ReplyView(include=frozenset({'links', 'attribution'})))
    assert packet['ok'] and packet['totals'] == {'records': 42}
    assert 'links' not in packet and packet['attribution'] == {'known': 42, 'population': 42}
    assert any(notice['code'] == 'reports_omitted' and notice['reason'] == 'links' for notice in packet['notices'])


@pytest.mark.parametrize('tool_name,budget', [('browse', 24_000), ('fetch_stats', 16_000)])
def test_metadata_response_budget_counts_escaped_values_and_never_truncates_counts(tool_name, budget):
    import time

    from daecore.server.packets import PendingToolResult, browse_packet, stats_packet

    if tool_name == 'fetch_stats':
        result = stats_packet({'complete': True, 'totals': {'records': 100}, 'groups': {
            'dimensions': ['creator_model'], 'overlapping': False, 'buckets': [{'key': {'creator_model': ('\\"' * 98) + str(index)}, 'records': 1}
                        for index in range(100)]}}, duration_ms=0)
    else:
        result = browse_packet({'items': [{'id': f'corp_{index:064x}', 'content': 'a' * 240,
                                           'source_path': '\\segment' * 256}
                                          for index in range(20)]}, duration_ms=0)
    body = text_of(PendingToolResult(result).serialize(time.perf_counter()))
    packet = json.loads(body)
    assert not result['ok'] and packet['error']['code'] == 'response_limit' and 'ok' not in packet
    assert len(body.encode('utf-8')) <= budget
    assert not {'totals', 'groups'} & packet.keys()
    if tool_name == 'browse':
        # A refused page carries no items and no cursor to continue from.
        assert not {'items', 'cursor'} & packet.keys()


def test_a_multibyte_aggregate_is_bounded_in_bytes_not_characters():
    """Labels of three-byte characters fit 16,000 characters long before 16,000 bytes."""
    import time

    from daecore.server.packets import PendingToolResult, stats_packet

    result = stats_packet({'complete': True, 'totals': {'records': 100}, 'groups': {
        'dimensions': ['creator_model'], 'overlapping': False,
        'buckets': [{'key': {'creator_model': 'å­—' * 60 + str(index)}, 'records': 1} for index in range(100)]}},
        duration_ms=0)
    body = text_of(PendingToolResult(result).serialize(time.perf_counter()))
    assert json.loads(body)['error']['code'] == 'response_limit'
    assert len(body.encode('utf-8')) <= 16_000


def test_fetch_stats_counts_exactly_and_groups_by_closed_dimensions(population):
    stats = population.tools['fetch_stats']
    packet = _call(stats, query={'where': MEMORY_ONLY, 'reports': ['attribution', 'citations', 'classification', 'labels', 'snapshot']}, workspaces='all')
    assert packet['ok'] and packet['complete'] is True and packet['unit'] == 'records'
    assert packet['totals'] == {'records': 4, 'mem_': 3, 'imp_': 1}
    # Only owned memory has an author: the import is inapplicable, not unknown.
    assert packet['attribution']['creator_model'] == {'known': 3, 'unknown': 0, 'inapplicable': 1}
    assert packet['attribution']['creator_client'] == {'known': 3, 'unknown': 0, 'inapplicable': 1}
    assert packet['citations'] == {'cited': 1, 'population': 3, 'unit': 'owned records of the population with at least one citation'}
    assert packet['classification'] == {
        'labeled': 0, 'unlabeled': 4, 'population': 4,
        'unit': 'current records whose text is labeled under the current classifier'}
    assert packet['labels'] == {'loose': {}, 'strict': {}, 'unscored': 4, 'population': 4,
                                'unit': 'records carrying the label under each cut; a record can carry several'}
    assert isinstance(packet['snapshot']['memory_store_revision'], int) and 'groups' not in packet

    retired = _call(stats, query={'where': {**MEMORY_ONLY, 'state': 'all'}, 'reports': ['attribution', 'citations', 'classification', 'labels', 'snapshot']}, workspaces='all')
    assert retired['totals']['records'] == 5
    assert retired['attribution']['creator_model'] == {'known': 3, 'unknown': 1, 'inapplicable': 1}

    by_type = _call(stats, query={'where': MEMORY_ONLY, 'reports': ['attribution', 'citations', 'classification', 'labels', 'snapshot'], 'group': ['id_prefix']}, workspaces='all')
    assert by_type['groups'] == {'dimensions': ['id_prefix'], 'overlapping': False, 'buckets': [
        {'key': {'id_prefix': 'mem_'}, 'records': 3}, {'key': {'id_prefix': 'imp_'}, 'records': 1}]}

    contributors = _call(stats, query={'where': MEMORY_ONLY, 'reports': ['attribution', 'citations', 'classification', 'labels', 'snapshot'], 'group': ['contributor_client', 'contributor_model']}, workspaces='all')
    buckets = {(bucket['key']['contributor_client'], bucket['key']['contributor_model']): bucket['records']
               for bucket in contributors['groups']['buckets']}
    assert contributors['groups']['overlapping'] is True
    assert buckets[(population.codex_client, 'claude-test')] == 2, 'a created event and the correction winner'
    assert buckets[('claude-code', 'claude-test')] == 1 and buckets[(population.codex_client, 'gpt-test')] == 1
    assert buckets[(None, None)] == 1, 'the imported record with no events remains in an unknown bucket'
    assert (population.codex_client, 'gpt-test') in buckets and ('claude-code', 'gpt-test') not in buckets

    action = _call(stats, query={'where': MEMORY_ONLY, 'reports': ['attribution', 'citations', 'classification', 'labels', 'snapshot'], 'group': ['contributor_action', 'id_prefix']}, workspaces='all')
    keyed = {(b['key']['contributor_action'], b['key']['id_prefix']): b['records'] for b in action['groups']['buckets']}
    assert keyed[('created', 'mem_')] == 3 and keyed[('annotated', 'mem_')] == 1 and keyed[('cited', 'mem_')] == 1
    assert ('created', 'imp_') not in keyed, 'a record installed without events has no contributions'
    assert keyed[(None, 'imp_')] == 1, 'missing events cannot silently drop a record from grouping'

    lifecycle = _call(stats, query={'where': MEMORY_ONLY, 'reports': ['attribution', 'citations', 'classification', 'labels', 'snapshot'], 'group': ['lifecycle']}, workspaces='all')
    assert {b['key']['lifecycle']: b['records'] for b in lifecycle['groups']['buckets']} == {'active': 3, 'inapplicable': 1}

    assert _call(stats, workspaces='all', query={'reports': ['attribution', 'citations', 'classification', 'labels', 'snapshot'], 'group': ['label', 'lifecycle', 'id_prefix']})['code'] == 'group_cardinality'
    assert _call(stats, workspaces='all', query={'reports': ['attribution', 'citations', 'classification', 'labels', 'snapshot'], 'group': ['colour']})['code'] == 'invalid_group'
    assert _call(stats, workspaces='all', query={'reports': ['attribution', 'citations', 'classification', 'labels', 'snapshot'], 'group': ['corroboration_count']})['code'] == 'invalid_group'
    assert _call(stats, query={'where': {'state': 'nope'}, 'reports': ['attribution', 'citations', 'classification', 'labels', 'snapshot']}, workspaces='all')['code'] == 'invalid_filter'


def test_tier_is_a_filter_a_dimension_and_an_item_label(tmp_path):
    """Tier is derived like lifecycle: long while an automatic long period is still running."""
    from datetime import timedelta

    from daecore.memory.consent import consent_state
    from daecore.sync.consent import grant_install_sources
    from daecore.time_utils import utc_now

    server, _ = configured_server(_BASIC_TOML)
    tools = {tool.name: tool.fn for tool in server.mcp._tool_manager.list_tools()}
    browse, stats = tools['browse'], tools['fetch_stats']
    grant_install_sources([SimpleNamespace(
        kind='codex', consent_key='imported:codex', workspace_id=None,
        path=Path(tmp_path) / 'native-memory', segment_key='', files=(),
    )])
    # Exact state needs the exclusive store lease, so it is installed before any tool runs.
    records = [
        make_record('the pool size is ten', auto_long_until=utc_now() + timedelta(days=30)),
        make_record('the retry budget is three'),
        make_record('Imported host note.', origin=Origin.IMPORTED, origin_subtype='codex',
                    metadata={'_daecore_source_id': consent_state()['imported:codex']['source_id']}),
    ]
    set_exact_record_state(serving_context().memory_store(), records)
    promoted, plain, mirrored = (shown(record.id) for record in records)

    by_id = {item['id']: item for item in _call(browse, query={'where': MEMORY_ONLY}, workspaces='all')['items']}
    assert (by_id[promoted]['tier'], by_id[plain]['tier']) == ('long', 'short')
    assert by_id[promoted]['lifecycle'] == 'active' and 'tier' not in by_id[mirrored]
    assert _ids(_call(browse, query={'where': {'tier': 'long'}}, workspaces='all')) == {promoted}
    assert _ids(_call(browse, query={'where': {'tier': 'short'}}, workspaces='all')) == {plain}
    assert _call(browse, query={'where': {'tier': 'long'}}, workspaces='all')['outcome'] == 'served', 'no corpus lane is read'
    grouped = _call(stats, query={'where': MEMORY_ONLY, 'group': ['tier']}, workspaces='all')
    assert {b['key']['tier']: b['records'] for b in grouped['groups']['buckets']} == {'long': 1, 'short': 1, 'inapplicable': 1}
    assert _call(browse, query={'where': {'tier': 'medium'}}, workspaces='all')['code'] == 'invalid_filter'


def test_stats_over_a_lane_that_cannot_be_opened_are_incomplete_not_zero(population):
    """No corpus index exists here: counting everything is incomplete and says why; memory alone is exact."""
    packet = _call(population.tools['fetch_stats'], workspaces='all', query={'reports': ['snapshot']})
    assert packet['ok'] and packet['outcome'] == 'degraded' and packet['complete'] is False
    assert packet['reason'].startswith('the source index could not be opened')
    assert [notice['code'] for notice in packet['notices']] == ['corpus_index_unavailable'] and 'totals' not in packet
    assert 'index_revision' in packet['snapshot'] and 'index_generation' not in packet['snapshot']
    memory = _call(population.tools['fetch_stats'], query={'where': MEMORY_ONLY, 'reports': ['snapshot', 'links']}, workspaces='all')
    assert memory['complete'] is True and memory['totals']['records'] == 4 and 'links' not in memory
    # Only the link counts need the index; the notice names what is missing.
    assert [notice['code'] for notice in memory['notices']] == ['links_unavailable']


def test_strict_facets_apply_the_contract_cut_and_stats_report_both_cuts(population):
    """Stored labels are the recall-leaning cut; strict judges the stored posteriors by
    the pinned classifier's contract thresholds and cannot judge what it never stamped."""
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

    browse, stats = population.tools['browse'], population.tools['fetch_stats']
    thresholds = CLASSIFIER_BUNDLE.contract_tau
    low = {role: 0.05 for role in thresholds}
    strong = remember_labeled(population.store,
        'the release gate is the smoke suite', content_types=['decision'],
        facet_posteriors={**low, 'decision': thresholds['decision'] + 0.01},
        classifier_version=CLASSIFIER_BUNDLE.classifier_version, tau_version='tau-test',
    ).record
    broad = remember_labeled(population.store,
        'the deploy window opens at nine', content_types=['decision'],
        facet_posteriors={**low, 'decision': thresholds['decision'] - 0.01},
        classifier_version=CLASSIFIER_BUNDLE.classifier_version, tau_version='tau-test',
    ).record
    foreign = remember_labeled(population.store,
        'the rollback path was measured under another model', content_types=['decision'],
        facet_posteriors={**low, 'decision': 0.99}, classifier_version='clf-other', tau_version='tau-other', contract=OLD_CONTRACT,
    ).record

    assert _ids(_call(browse, query={'where': {'label': 'decision'}}, workspaces='all')) == {shown(strong.id)}
    assert _ids(_call(browse, query={'where': {'label': 'observation'}}, workspaces='all')) == {shown(broad.id)}
    loose = _call(browse, query={'where': {'label': 'decision', 'strict': False}}, workspaces='all')
    assert _ids(loose) == {shown(strong.id), shown(broad.id)}
    assert shown(foreign.id) not in _ids(loose)

    report = _call(stats, query={'where': MEMORY_ONLY, 'reports': ['labels']}, workspaces='all')
    assert report['labels']['loose'] == {'decision': 2}
    assert report['labels']['strict'] == {'decision': 1, 'observation': 1} and report['labels']['unscored'] == 5
    by_strict = _call(stats, query={'where': MEMORY_ONLY, 'reports': ['labels'], 'group': ['strict_label']}, workspaces='all')['groups']['buckets']
    assert {b['key']['strict_label']: b['records'] for b in by_strict} == {'decision': 1, 'observation': 1, None: 5}
    by_loose = _call(stats, query={'where': MEMORY_ONLY, 'reports': ['labels'], 'group': ['label']}, workspaces='all')['groups']['buckets']
    assert {b['key']['label']: b['records'] for b in by_loose} == {'decision': 2, None: 5}
    narrowed = _call(stats, query={'where': {**MEMORY_ONLY, 'label': 'decision'}, 'reports': ['labels']}, workspaces='all')
    assert narrowed['totals']['records'] == 1 and narrowed['labels']['strict'] == {'decision': 1}


def test_scored_filter_lists_exactly_what_stats_count_as_unscored(population):
    """``scored`` is the strict cut's own precondition, so the unscored remainder
    ``fetch_stats`` counts is listable rather than only countable."""
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

    browse, stats = population.tools['browse'], population.tools['fetch_stats']
    low = {role: 0.05 for role in CLASSIFIER_BUNDLE.contract_tau}
    scored = remember_labeled(population.store,
        'the release gate is the smoke suite', content_types=['observation'], facet_posteriors=low,
        classifier_version=CLASSIFIER_BUNDLE.classifier_version, tau_version='tau-test',
    ).record
    foreign = remember_labeled(population.store,
        'the rollback path was measured under another model', content_types=['decision'],
        facet_posteriors={**low, 'decision': 0.99}, classifier_version='clf-other', tau_version='tau-other', contract=OLD_CONTRACT,
    ).record
    partial = population.store.remember('the cache warms in under a minute').record

    assert _ids(_call(browse, query={'where': {'scored': True}}, workspaces='all')) == {shown(scored.id)}
    listed = _call(browse, query={'where': {'scored': False}}, workspaces='all')
    assert _ids(listed) == {shown(foreign.id), shown(partial.id), population.a, population.b, population.d, population.e}
    # A label under an older contract is pending under the current one.
    by_id = {item['id']: item for item in listed['items']}
    assert by_id[shown(foreign.id)]['classification'] == 'pending'
    report = _call(stats, query={'where': {**MEMORY_ONLY, 'scored': False}, 'reports': ['classification', 'labels']}, workspaces='all')
    assert report['totals']['records'] == len(_ids(listed)) == report['labels']['unscored']
    assert report['labels']['strict'] == {}
    assert _call(stats, query={'where': {**MEMORY_ONLY, 'scored': True}, 'reports': ['classification', 'labels']}, workspaces='all')['labels']['unscored'] == 0
    loose = _call(browse, query={'where': {'scored': False, 'label': 'decision', 'strict': False}}, workspaces='all')
    assert _ids(loose) == set()
    contradiction = _call(browse, query={'where': {'scored': False, 'label': 'decision'}}, workspaces='all')
    assert contradiction['code'] == 'invalid_filter' and 'strict: false' in contradiction['error']

def test_whole_second_record_times_are_inside_their_day_and_ordered(population):
    """Stored times omit the fraction at a whole second; the day bound and the order
    must treat that instant as inside the day and before the next microsecond."""
    from datetime import UTC, datetime

    browse = population.tools['browse']
    whole = population.store.remember(
        'the export runs at midnight', now=datetime(2026, 1, 5, 23, 59, 59, tzinfo=UTC),
    ).record
    later = population.store.remember(
        'the export finishes shortly after', now=datetime(2026, 1, 5, 23, 59, 59, 250, tzinfo=UTC),
    ).record

    day = _call(browse, query={'where': {'recorded_from': '2026-01-05', 'recorded_to': '2026-01-05'}, 'order': 'oldest_first'},
                workspaces='all')

    assert [item['id'] for item in day['items']] == [shown(whole.id), shown(later.id)]
    assert day['items'][0]['recorded_at'] == '2026-01-05T23:59:59+00:00'


def test_a_deadline_on_a_whole_second_is_compared_as_a_time_not_as_text(monkeypatch):
    """Lifecycle and tier deadlines are stored times, so they need fixed-precision keys.

    A deadline that lands exactly on a second is stored without a fraction.
    Compared as raw text against a fractional now it sorts after it, so a
    memory that went dormant a moment ago would still read active.
    """
    from datetime import UTC, datetime

    from daecore.memory.records import schema
    from daecore.memory.records.schema import TierMode

    server, _ = configured_server(_BASIC_TOML)
    tools = {tool.name: tool.fn for tool in server.mcp._tool_manager.list_tools()}
    store = serving_context().memory_store()
    deadline = datetime(2026, 9, 17, 12, 0, 0, tzinfo=UTC)
    record = make_record('the cache is warmed on boot', dormant_at=deadline, auto_long_until=deadline,
                         tier_mode=TierMode.AUTO)
    set_exact_record_state(store, [record])
    monkeypatch.setattr(schema, 'utc_now', lambda: deadline.replace(microsecond=500_000))

    (item,) = _call(tools['browse'], query={'where': MEMORY_ONLY}, workspaces='all')['items']
    assert item['id'] == shown(record.id)
    assert (item['lifecycle'], item['tier']) == ('dormant', 'short'), 'both deadlines have passed'
    assert _ids(_call(tools['browse'], query={'where': {'lifecycle': 'dormant'}}, workspaces='all')) == {shown(record.id)}
    assert _ids(_call(tools['browse'], query={'where': {'lifecycle': 'active'}}, workspaces='all')) == set()
    assert _ids(_call(tools['browse'], query={'where': {'tier': 'short'}}, workspaces='all')) == {shown(record.id)}
    buckets = _call(tools['fetch_stats'], query={'where': MEMORY_ONLY, 'group': ['lifecycle']}, workspaces='all')['groups']['buckets']
    assert {bucket['key']['lifecycle']: bucket['records'] for bucket in buckets} == {'dormant': 1}


def test_contains_matches_the_words_of_each_records_own_text_by_mode(population):
    """`contains` follows the index's word rule in every lane, and `match` decides how.

    Case, accents and the punctuation between words follow indexing. Memory
    and source passages are searched alike, so a text filter keeps every lane.
    """
    browse, stats = population.tools['browse'], population.tools['fetch_stats']
    packet = _call(browse, query={'where': {'contains': 'retry budget'}}, workspaces='all')
    assert _ids(packet) == {population.b}

    assert _ids(_call(browse, query={'where': {'contains': 'THE  Retry, Budget!'}}, workspaces='all')) == {population.b}
    assert _ids(_call(browse, query={'where': {'contains': 'budget retry'}}, workspaces='all')) == {population.b}, (
        'every word, in any order')
    assert _ids(_call(browse, query={'where': {'contains': 'budget retry', 'match': 'phrase'}}, workspaces='all')) == set()
    assert _ids(_call(browse, query={'where': {'contains': 'budget pool', 'match': 'any'}}, workspaces='all')) == {
        population.a, population.b}
    assert _ids(_call(browse, query={'where': {'contains': 'retry-budget'}}, workspaces='all')) == set(), (
        'a hyphenated term is an identifier, matched only whole')
    assert _ids(_call(browse, query={'where': {'contains': 'pool size'}}, workspaces='all')) == {population.a}
    assert _ids(_call(browse, query={'where': {'contains': 'Imported host'}}, workspaces='all')) == {population.e}
    assert _ids(_call(browse, query={'where': {'contains': 'retry', 'created_by': {'model': 'gpt-test'}}},
                      workspaces='all')) == {population.b}

    # This installation has no source index, so only memory can be counted exactly.
    counted = _call(stats, query={'where': {'contains': 'retry budget'}}, workspaces='all')
    assert counted['complete'] is False and 'id_prefix mem_ and imp_' in counted['reason']
    counted = _call(stats, query={'where': {**MEMORY_ONLY, 'contains': 'retry budget'}}, workspaces='all')
    assert counted['complete'] and counted['totals']['records'] == 1

    for bad in ({'contains': '...'}, {'contains': 'x' * 2_001}, {'contains': 7}, {'match': 'some'},
                {'contains': 'retry', 'match': 'some'}):
        assert _call(browse, query={'where': bad}, workspaces='all')['code'] == 'invalid_filter', bad
    # Omitted, null or blank words filter nothing, whatever `match` says.
    everything = _ids(_call(browse, query={'where': MEMORY_ONLY}, workspaces='all'))
    for blank in ({'contains': ' '}, {'contains': None}, {'match': 'phrase'}):
        assert _ids(_call(browse, query={'where': {**MEMORY_ONLY, **blank}}, workspaces='all')) == everything, blank


def test_totals_name_only_the_kinds_a_question_can_count(population):
    """A filter no record of a kind can carry leaves that kind out of the totals, never a zero."""
    browse = population.tools['browse']
    for filters in ({'lifecycle': 'active'}, {'tier': 'short'}, {'state': 'retired'}):
        read = _call(browse, query={'where': filters, 'include': ['totals']}, workspaces='all')['totals']
        assert set(read) == {'records', 'mem_', 'imp_'}, filters
    # An author belongs to owned memory, and the tool a memory came from to an import.
    for filters, kind in (({'created_by': {'model': 'gpt-test'}}, 'mem_'), ({'source_provider': 'codex'}, 'imp_')):
        read = _call(browse, query={'where': filters, 'include': ['totals']}, workspaces='all')['totals']
        assert set(read) == {'records', kind}, filters


def test_a_continuation_keeps_the_instant_its_lifecycle_filters_were_read_at(monkeypatch):
    """Lifecycle and tier come from stored deadlines at the read instant.

    Recomputing `now` on every page would move records into and out of the
    population a caller is already walking, skipping some entirely, so the
    continuation carries the instant the first page used.
    """
    from datetime import UTC, datetime, timedelta

    from daecore.memory.records import schema
    from daecore.memory.records.schema import TierMode

    server, _ = configured_server(_BASIC_TOML)
    tools = {tool.name: tool.fn for tool in server.mcp._tool_manager.list_tools()}
    store = serving_context().memory_store()
    start = datetime(2026, 9, 17, 12, 0, 0, tzinfo=UTC)
    # Every record is active at `start`; each goes dormant a second later than
    # the last, so any drift in `now` between pages changes the population.
    records = [make_record(f'a bounded observation number {index}',
                           dormant_at=start + timedelta(seconds=index + 1),
                           auto_long_until=start + timedelta(seconds=index + 1),
                           tier_mode=TierMode.AUTO)
               for index in range(PAGE_SIZE + 5)]
    set_exact_record_state(store, records)
    clock = [start]
    monkeypatch.setattr(schema, 'utc_now', lambda: clock[0])

    first = _call(tools['browse'], query={'where': {'lifecycle': 'active'}}, workspaces='all')
    assert len(first['items']) == PAGE_SIZE and first['cursor']
    clock[0] = start + timedelta(minutes=5)  # every deadline has now passed
    second = _call(tools['browse'], query={'where': {'lifecycle': 'active'}}, workspaces='all',
                   cursor=first['cursor'])
    assert second['ok'], second
    seen = _ids(first) | _ids(second)
    assert seen == {shown(record.id) for record in records}, 'no record was skipped by the clock moving'
    assert not (_ids(first) & _ids(second)), 'and none was reported twice'


def test_an_identifier_built_from_common_words_reaches_its_matches_on_the_first_page():
    """Nearly every record holds `as` and `of`, so the words narrow little; the
    identifier's larger confirmation budget still reaches the literal at once."""
    from datetime import UTC, datetime, timedelta

    server, _ = configured_server(_BASIC_TOML)
    tools = {tool.name: tool.fn for tool in server.mcp._tool_manager.list_tools()}
    start = datetime(2026, 9, 1, tzinfo=UTC)
    target = make_record('the as_of argument selects history', created_at=start)
    newer = [make_record(f'as of release {index}, nothing changed', created_at=start + timedelta(minutes=index + 1))
             for index in range(300)]
    set_exact_record_state(serving_context().memory_store(), [target, *newer])

    page = _call(tools['browse'], query={'where': {'contains': 'as_of'}}, workspaces='all')

    assert _ids(page) == {shown(target.id)}


def test_full_text_changes_how_many_items_a_page_holds_never_which_items_a_walk_returns():
    from daecore.server.packets import BROWSE_BUDGET_BYTES

    server, _ = configured_server(_BASIC_TOML)
    tools = {tool.name: tool.fn for tool in server.mcp._tool_manager.list_tools()}
    bodies = [f'record {index} ' + 'evidence words ' * (500 * (index % 3)) for index in range(8)]
    bodies.append('oversized record ' + 'x' * 30_000)
    records = [make_record(body) for body in bodies]
    set_exact_record_state(serving_context().memory_store(), records)

    def walk(include):
        rows, cursor = [], None
        while True:
            reply = tools['browse'](query={'where': {'id_prefix': ['mem_']}, 'include': include}, workspaces='all',
                                    cursor=cursor)
            body = text_of(reply)
            assert len(body.encode('utf-8')) <= BROWSE_BUDGET_BYTES
            page = json.loads(body)
            rows.extend(page['full_text'] if include else page.get('items', []))
            cursor = page.get('cursor')
            if cursor is None:
                return rows

    listed = [row['id'] for row in walk(None)]
    whole = walk(['full_text'])
    assert sorted(listed) == sorted(shown(record.id) for record in records)
    assert [row['id'] for row in whole] == listed, 'the same matches in the same order, none twice'
    texts = {shown(record.id): record.content for record in records}
    for row in whole:
        if row.get('shortened'):
            assert row['original_chars'] == len(texts[row['id']]) and texts[row['id']].startswith(row['content'])
        else:
            assert row['content'] == texts[row['id']]
    assert [row['original_chars'] for row in whole if row.get('shortened')] == [len(bodies[-1])]


def test_an_unresolved_workspace_is_a_lane_not_read_never_a_count_of_zero(tmp_path):
    """A directory belonging to no workspace has no corpus lane to count."""
    server, _ = configured_server(_BASIC_TOML)
    tools = {tool.name: tool.fn for tool in server.mcp._tool_manager.list_tools()}
    serving_context().memory_store().remember('a durable observation about caching')

    counted = _call(tools['fetch_stats'], ctx=_ctx('Codex'))
    assert counted['complete'] is False, counted
    assert 'resolves to no workspace' in counted['reason']
    assert not {'totals', 'classification', 'citations'} & set(counted), 'no partial numbers'
    listed = _call(tools['browse'], ctx=_ctx('Codex'))
    (notice,) = [notice for notice in listed.get('notices') or [] if notice['code'] == 'corpus_workspace_unresolved']
    assert '; enabled workspaces: test;' in notice['message'], 'the names a request could select instead'
    assert listed['outcome'] == 'degraded'
    passages = _call(tools['browse'], query={'where': {'id_prefix': ['corp_']}}, ctx=_ctx('Codex'))
    assert passages['outcome'] == 'degraded' and not passages['items']
    # An unread lane is not an empty listing: its notice says so, and no advice suggests other filters.
    codes = [notice['code'] for notice in passages['notices']]
    assert 'corpus_workspace_unresolved' in codes and 'no_match' not in codes and 'next' not in passages


def test_a_fresh_home_is_a_memory_only_setup_with_nothing_unresolved(tmp_path):
    """A readable, empty registry selects no workspace without missing one."""
    from daecore.workspace.registry import registry_path

    server, _ = configured_server(_BASIC_TOML)
    tools = {tool.name: tool.fn for tool in server.mcp._tool_manager.list_tools()}
    serving_context().memory_store().remember('a durable observation about caching')
    registry_path().unlink()

    counted = _call(tools['fetch_stats'], ctx=_ctx('Codex'))
    assert counted['complete'] is True and counted['totals']['records'] == 1, counted
    listed = _call(tools['browse'], ctx=_ctx('Codex'))
    assert listed['outcome'] != 'degraded' and not listed.get('notices'), listed
    assert len(listed['items']) == 1
    recent = _call(tools['recent_context'], ctx=_ctx('Codex'))
    assert recent['outcome'] != 'degraded' and not recent.get('notices'), recent
    saved = _call(tools['remember'], model='claude-test', content='a fresh home keeps its memory', ctx=_ctx('Codex'))
    assert saved['outcome'] == 'created'
    assert 'workspace_unattributed' not in [notice['code'] for notice in saved.get('notices') or []]


@pytest.mark.parametrize('name', ['browse', 'fetch_stats'])
def test_unexpected_metadata_failures_keep_a_local_diagnosis(name, monkeypatch, caplog):
    from daecore.server.reads import exact

    server, _ = configured_server(_BASIC_TOML)
    tools = {tool.name: tool.fn for tool in server.mcp._tool_manager.list_tools()}

    def fail(*_args, **_kwargs):
        raise RuntimeError('unexpected reader failure')

    monkeypatch.setattr(exact, 'read_exact_page' if name == 'browse' else 'fetch_stats', fail)
    packet = _call(tools[name], query={'where': MEMORY_ONLY}, workspaces='all')

    assert packet['code'] == 'metadata_unavailable' and not packet['ok']
    assert 'unexpected reader failure' not in json.dumps(packet)
    errors = [record for record in caplog.records
              if record.name == 'daecore.server.tools.browse' and record.exc_info]
    assert len(errors) == 1
    assert errors[0].getMessage() == f'{name} metadata read failed'
    assert errors[0].exc_info[0] is RuntimeError


def test_the_description_never_lets_an_empty_page_read_as_absence():
    """A budget-bound page can be empty and still continue, and even the end of a scan
    covers only what it could read in the selection."""
    from daecore.server.tools.browse import browse

    description = ' '.join(browse.__doc__.split())
    assert 'A cursor means more may remain, even after a short or empty page' in description
    assert ('No cursor ends the listing; its notices name what it could not read, and nothing outside the '
            'selection was searched.') in description


def test_a_cursor_continues_when_only_the_optional_sections_change():
    """A cursor binds the selection, so a later page may ask for `totals` or `full_text`."""
    server, _ = configured_server(_BASIC_TOML)
    tools = {tool.name: tool.fn for tool in server.mcp._tool_manager.list_tools()}
    records = [make_record(f'paged record {index}') for index in range(25)]
    set_exact_record_state(serving_context().memory_store(), records)
    first = json.loads(text_of(tools['browse'](query={'where': {'id_prefix': ['mem_']}}, workspaces='all')))
    second = json.loads(text_of(tools['browse'](query={'where': {'id_prefix': ['mem_']}, 'include': ['totals', 'full_text']}, workspaces='all', cursor=first['cursor'])))
    assert second['outcome'] != 'refused', second
    listed = [item['id'] for item in first['items']] + [row['id'] for row in second['full_text']]
    assert sorted(listed) == sorted(shown(record.id) for record in records)
    assert second['totals']


@pytest.mark.parametrize('tool', ['browse', 'fetch_stats'])
def test_project_name_filter_uses_the_population_snapshot(population, monkeypatch, tool):
    from daecore.workspace.registry import load_registry

    db = population.store.database
    snapshot = db.query_snapshot
    opened = []

    @contextmanager
    def track(**kwargs):
        with snapshot(**kwargs) as reader:
            opened.append(reader)
            yield reader

    monkeypatch.setattr(db, 'query_snapshot', track)
    name = load_registry().workspaces[0].display_name
    result = _call(population.tools[tool], query={'where': {**MEMORY_ONLY, 'origin_workspace': name}}, workspaces='all')
    assert result['ok'], result
    assert len(opened) == 1


def test_running_service_observes_project_links_changed_in_another_process(population, tmp_path):
    import os
    import subprocess
    import sys

    from daecore.config import load_config
    from daecore.memory.forget import plan_forget
    from daecore.testing.launch import activate
    from daecore.workspace.project_links import ProjectDescriptor
    from daecore.workspace.registry import WorkspaceEntry, load_registry
    from tests._helpers.replies import rendered

    registry = load_registry()
    local = registry.workspaces[0]
    old = WorkspaceEntry('ws-older', local.display_name, str(tmp_path / 'old'))
    store = population.store
    store.update_project(registry, ProjectDescriptor.local(old, None), removed=True)
    direct = store.remember('Published project note.', author=MemoryAuthor(workspace_id=old.workspace_id)).record
    both = store.remember('Decision retained on both folders.', author=MemoryAuthor(workspace_id=local.workspace_id)).record
    store.remember(both.content, author=MemoryAuthor(workspace_id=old.workspace_id))
    corroborated = store.remember('An independent note.', author=MemoryAuthor(workspace_id='ws-unrelated')).record
    store.remember(corroborated.content, author=MemoryAuthor(workspace_id=old.workspace_id))
    for n in range(PAGE_SIZE):
        store.remember(f'Unrelated note number {n}.')
    browse = population.tools['browse']
    stats = population.tools['fetch_stats']
    where = {'id_prefix': ['mem_'], 'origin_workspace': local.display_name}
    before = rendered(browse(query={'where': MEMORY_ONLY}, workspaces='all'))
    assert before['cursor']
    initial = plan_forget(load_config(), workspace=local.display_name)
    assert direct.id not in initial.record_ids and corroborated.id not in initial.record_ids
    with activate(tmp_path) as admission:
        env = {**os.environ, **admission}
        for command in (['link'], ['remove', local.workspace_id, '--yes']):
            done = subprocess.run([sys.executable, '-m', 'tests.workspace.project_membership_drill', *command],
                                  capture_output=True, timeout=40, env=env)
            assert done.returncode == 0, done.stderr
            if command == ['link']:
                assert _call(browse, query={'where': MEMORY_ONLY}, cursor=before['cursor'], workspaces='all')['code'] == 'cursor_stale'
                report = rendered(browse(query={'where': where}, workspaces='all'))
                assert {shown(r.id) for r in (direct, corroborated, both)} <= {r['id'] for r in report['items']}
                assert next(row for row in report['items'] if row['id'] == shown(direct.id))['workspace'] == local.display_name
                counted = rendered(stats(query={'where': where, 'group': ['origin_workspace']}, workspaces='all'))
                local_buckets = [b['records'] for b in counted['groups']['buckets']
                                 if b['key']['origin_workspace'] == local.display_name]
                assert local_buckets == [counted['totals']['mem_']]
                current = plan_forget(load_config(), workspace=local.display_name)
                assert {direct.id, corroborated.id, both.id} <= set(current.record_ids)
                assert current.shared_origin_count == 1
                inspected = rendered(population.tools['inspect'](id=direct.id))
                assert inspected['workspace'] == local.display_name
                preview = subprocess.run([sys.executable, '-m', 'tests.workspace.project_membership_drill',
                                          'forget', '--workspace', local.display_name, '--dry-run', '--json'],
                                         capture_output=True, timeout=40, env=env)
                assert preview.returncode == 0, preview.stderr
                impact = json.loads(preview.stdout)
                assert set(impact['record_ids']) == set(current.record_ids)
                assert impact['shared_origin_count'] == 1
            else:
                result = rendered(browse(query={'where': {**where, 'origin_workspace': old.workspace_id}}, workspaces='all'))
                assert 'removed' in next(item for item in result['items'] if item['id'] == shown(direct.id))['workspace']


# Every grouping a count of memory takes without the document index, which link splits read: the link
# census covers those. A census lists each group back alone and in every pair.
MEMORY_DIMENSIONS = [
    'id_prefix', 'state', 'retired_how', 'recorded_within', 'week', 'month', 'year', 'creator_client',
    'creator_model', 'contributor_client', 'contributor_model', 'contributor_action', 'source_provider', 'lifecycle',
    'tier', 'origin_workspace', 'size', 'lineage_members', 'label', 'strict_label',
]


def test_every_memory_group_alone_and_in_pairs_lists_back_exactly_what_it_counted(population):
    from itertools import combinations

    from daecore.server.reads.bucket_listing import group_listing

    browse, stats = population.tools['browse'], population.tools['fetch_stats']
    remember_labeled(population.store, 'the deploy window is Tuesday', content_types=['decision'])
    where = {**MEMORY_ONLY, 'state': 'all'}
    wrong, listed_groups = [], 0
    for group in [[dimension] for dimension in MEMORY_DIMENSIONS] + list(map(list, combinations(MEMORY_DIMENSIONS, 2))):
        packet = _call(stats, query={'where': where, 'group': group}, workspaces='all')
        assert packet['ok'] and packet['groups']['buckets'], (group, packet)
        for bucket in packet['groups']['buckets']:
            key = bucket['key']
            found = group_listing({'where': where, 'group': group}, key)
            if found is None:
                # Nothing selects a record with no label, workspace or contribution, or a label of each cut.
                nulls = {dimension for dimension, value in key.items() if value is None}
                if not ({'label', 'origin_workspace', 'contributor_action'} & nulls
                        or key.get('strict_label', None) is not None and 'label' in key):
                    wrong.append((group, key, 'no listing'))
                continue
            listed = _call(browse, query={**found[0], 'include': ['totals']}, workspaces='all')
            if not listed['ok']:
                wrong.append((group, key, found[0], listed['code']))
                continue
            total = listed['totals']['records']
            contributors = {value for dimension, value in key.items() if dimension.startswith('contributor_')}
            # The fixture installs its import without the event sync writes, so no contribution selects it.
            missing_import = contributors == {None} and population.e not in _ids(listed)
            if total != bucket['records'] and not (missing_import and total == bucket['records'] - 1):
                wrong.append((group, key, found[0], listed['totals']['records'], bucket['records']))
            listed_groups += 1
    assert not wrong, wrong[:5]
    assert listed_groups > 500, listed_groups


def test_a_measured_count_offers_the_listing_of_what_it_measured(population):
    browse, stats = population.tools['browse'], population.tools['fetch_stats']
    # Every selected kind carries a size, so copying the where already lists what was measured.
    sized = rendered(stats(query={'where': MEMORY_ONLY, 'measure': {'op': 'sum', 'of': 'size'}}, workspaces='all'))
    assert 'next' not in sized, sized
    # Only owned memory cites, so the listing orders by citations to leave the import out.
    measure, where = {'op': 'max', 'of': 'citations'}, MEMORY_ONLY
    packet = rendered(stats(query={'where': where, 'measure': measure}, workspaces='all'))
    call, = packet['next']
    assert call['tool'] == 'browse' and call['arguments']['query']['order'] == {'by': measure['of']}, call
    listed = _call(browse, query={**call['arguments']['query'], 'include': ['totals']},
                   workspaces=call['arguments']['workspaces'])
    assert listed['totals']['records'] == packet['measure']['records'], (call, listed)


def test_a_grouped_count_offers_a_listing_only_where_copying_a_key_would_not_list_its_group(population):
    from daecore.server.packets import stats_packet
    from daecore.server.reads.bucket_listing import count_next, group_listing

    browse, stats = population.tools['browse'], population.tools['fetch_stats']
    where = {**MEMORY_ONLY, 'state': 'all'}
    # A state names itself in where, so no call is offered.
    assert 'next' not in rendered(stats(query={'where': where, 'group': ['state']}, workspaces='all'))
    packet = rendered(stats(query={'where': where, 'group': ['creator_client']}, workspaces='all'))
    call, = packet['next']
    first = packet['groups']['buckets'][0]
    assert call['arguments'] == {'query': group_listing({'where': where, 'group': ['creator_client']},
                                                        first['key'])[0], 'workspaces': 'all'}
    if first['key']['creator_client'] not in (None, 'inapplicable'):
        assert '`exact` true' in call['reason'], call
    listed = _call(browse, query={**call['arguments']['query'], 'include': ['totals']}, workspaces='all')
    assert listed['totals']['records'] == first['records'], (call, listed)
    # A page cut to fit keeps every group it would show without the call, which is left out once groups fill it.
    def counted(listing):
        return stats_packet({'complete': True, 'totals': {'records': 300}, '_group_page': {
            'request': 'r', 'state': 's', 'now': 'n', 'offset': 0, 'total': 300}, 'groups': {
            'dimensions': ['creator_client'], 'overlapping': False,
            'buckets': [{'key': {'creator_client': f'client-{index:03d}-' + 'x' * 80}, 'records': 1}
                        for index in range(300)]}}, duration_ms=0, listing=listing)

    many, plain = counted(partial(count_next, {'group': ['creator_client']}, 'all')), counted(None)
    assert 0 < len(many['groups']['buckets']) == len(plain['groups']['buckets']) < 300
    assert 'next' not in many, many['next']
