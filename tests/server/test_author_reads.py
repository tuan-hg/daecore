"""An author belongs to owned memory and a source tool to an import, and a client is found by its leading word."""
from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.filter_request import compile_filters
from daecore.memory.filtering import FilterError
from daecore.memory.records.contracts import ANNOTATIONS_KEY, MemoryEventType
from daecore.server.reads.browse import browse_projection
from daecore.server.reads.bucket_listing import group_listing
from daecore.server.reads.exact import (
    compile_request,
    continuation_for,
    fetch_stats,
    read_exact_page,
)
from tests._helpers.annotations import make_annotation
from tests._helpers.records import lifecycle_events_for, make_record, source_id_fixture
from tests._helpers.stored_corrections import seed_history
from tests.server.test_exact_search import add_passage
from tests.server.test_exact_search import exact_population as exact_population

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 9, 12, tzinfo=UTC)
CLAUDE = {'client': 'claude-code', 'model': 'Claude Opus 5.5'}
CODEX = {'client': 'codex-mcp-client', 'model': None}


def _imported(content, kind):
    key = f'imported:{kind}'
    return make_record(content, origin='imported', created_at=NOW, metadata={
        '_daecore_source_kind': kind, '_daecore_source_consent_key': key})


@pytest.fixture
def authored(exact_population):
    """Owned memory by known and unknown authors, a note by another client, two imports and four passages."""
    searcher, database, deps = exact_population
    later = make_record('Retry the upload once more.', created_at=NOW + timedelta(minutes=5))
    note = make_annotation('Checked on the cluster.', client='cursor-vscode', at='2026-11-09T13:00:00Z')
    records = {
        'M1': make_record('The pool size is ten.', created_at=NOW),
        'M2': make_record('The port is 3000.', created_at=NOW + timedelta(minutes=1),
                          metadata={ANNOTATIONS_KEY: [note]}),
        'M3': make_record('Nobody recorded who wrote this.', created_at=NOW + timedelta(minutes=2)),
        'M4': make_record('Retry the upload.', created_at=NOW + timedelta(minutes=3), successor=later,
                          invalid_at=later.created_at),
        'M5': later,
        'I1': _imported('A note Claude Code keeps.', 'claude-code'),
        'I2': _imported('A note Codex keeps.', 'codex'),
    }
    authors = {records[name].id: author for name, author in
               (('M1', CLAUDE), ('M2', CODEX), ('M4', CLAUDE), ('M5', CLAUDE))}
    events = [replace(event, metadata={**event.metadata, **authors.get(event.record_id, {})})
              if event.event_type is MemoryEventType.CREATED else event
              for event in lifecycle_events_for(list(records.values()))]
    seed_history(database, list(records.values()), events)
    deps['policy_snapshot']()['consent'] = {
        key: {'enabled': True, 'source_id': source_id_fixture(key)} for key in ('imported:claude-code', 'imported:codex')}
    passages = [add_passage(searcher, f'{index}.md', f'passage {index}', '2026-11-09') for index in range(4)]
    names = {record.id: name for name, record in records.items()}
    names.update({passage: f'P{index + 1}' for index, passage in enumerate(passages)})
    return deps, names


def _request(tool, query):
    return compile_request(tool, query, resolve_workspace=lambda value: value)


def _listed(deps, names, where):
    """The names of every record a listing gives, with its items."""
    request, cursor, items = _request('browse', {'where': where}), None, []
    while True:
        page = read_exact_page(request, **deps, cursor=cursor)
        items.extend(browse_projection(page.prefix())['items'])
        cursor = continuation_for(page.prefix())
        if cursor is None:
            return {names[item['id']] for item in items}, items


def _buckets(deps, query, dimension):
    result = fetch_stats(_request('fetch_stats', query), **deps)
    assert result['complete'], result
    return {row['key'][dimension]: row['records'] for row in result['groups']['buckets']}


def test_an_author_is_found_by_the_leading_word_of_its_client_among_owned_memory_only(authored):
    deps, names = authored
    # claude finds claude-code, and an import from Claude Code has no author.
    assert _listed(deps, names, {'created_by': {'client': 'claude'}})[0] == {'M1', 'M5'}
    assert _listed(deps, names, {'created_by': {'client': 'claude-code'}})[0] == {'M1', 'M5'}
    assert _listed(deps, names, {'created_by': {'client': 'codex'}})[0] == {'M2'}
    # A leading word is whole, and a name of several words matches only a whole stored name.
    for partial in ('clau', 'codex-mcp', 'claude code'):
        assert _listed(deps, names, {'created_by': {'client': partial}})[0] == set(), partial
    # An unknown author is not an import, which has none.
    assert _listed(deps, names, {'created_by': {'client': None}})[0] == {'M3'}
    # Retired memory keeps its author.
    assert _listed(deps, names, {'created_by': {'client': 'claude'}, 'state': 'all'})[0] == {'M1', 'M4', 'M5'}


def test_every_creator_bucket_lists_exactly_what_it_counted(authored):
    deps, names = authored
    # The imports and the four passages cannot carry an author.
    counted = _buckets(deps, {'group': ['creator_client']}, 'creator_client')
    assert counted == {'claude-code': 2, 'codex-mcp-client': 1, None: 1, 'inapplicable': 6}
    for client in ('claude-code', 'codex-mcp-client', None):
        assert len(_listed(deps, names, {'created_by': {'client': client, 'exact': True}})[0]) == counted[client]
    # The inapplicable bucket is whole kinds of record, so it lists by kind.
    assert _listed(deps, names, {'id_prefix': ['imp_', 'corp_']})[0] == {'I1', 'I2', 'P1', 'P2', 'P3', 'P4'}
    assert _buckets(deps, {'group': ['creator_model']}, 'creator_model') == {
        'Claude Opus 5.5': 2, None: 2, 'inapplicable': 6}
    report = fetch_stats(_request('fetch_stats', {'reports': ['attribution']}), **deps)['attribution']
    assert report['creator_client'] == {'known': 3, 'unknown': 1, 'inapplicable': 6}


def test_an_inapplicable_author_or_source_bucket_lists_by_the_kinds_that_cannot_carry_it(authored):
    deps, names = authored
    result = fetch_stats(_request('fetch_stats', {'group': ['creator_client', 'source_provider']}), **deps)
    pairs = {(row['key']['creator_client'], row['key']['source_provider']): row['records']
             for row in result['groups']['buckets']}
    lists = {
        ('claude-code', 'inapplicable'): ({'created_by': {'client': 'claude-code'}}, {'M1', 'M5'}),
        ('codex-mcp-client', 'inapplicable'): ({'created_by': {'client': 'codex-mcp-client'}}, {'M2'}),
        (None, 'inapplicable'): ({'created_by': {'client': None}}, {'M3'}),
        ('inapplicable', 'claude-code'): ({'id_prefix': ['imp_'], 'source_provider': 'claude-code'}, {'I1'}),
        ('inapplicable', 'codex'): ({'id_prefix': ['imp_'], 'source_provider': 'codex'}, {'I2'}),
        ('inapplicable', 'inapplicable'): ({'id_prefix': ['corp_']}, {'P1', 'P2', 'P3', 'P4'}),
    }
    assert pairs == {key: len(members) for key, (_, members) in lists.items()}
    for where, members in lists.values():
        assert _listed(deps, names, where)[0] == members, where
    # A selection that already names its kinds lists the bucket by the ones among them that cannot carry it.
    memory = {'id_prefix': ['mem_', 'imp_']}
    assert _buckets(deps, {'where': memory, 'group': ['creator_client']}, 'creator_client')['inapplicable'] == 2
    assert _listed(deps, names, {'id_prefix': ['imp_']})[0] == {'I1', 'I2'}


def test_a_bare_client_name_beside_a_longer_one_lists_its_own_bucket_exactly(exact_population):
    _, database, deps = exact_population
    clients = {f'bare {index}': 'codex' for index in range(2)}
    clients.update({f'long {index}': 'codex-mcp-client' for index in range(3)})
    records = {name: make_record(f'Written by {name}.', created_at=NOW) for name in clients}
    by_id = {record.id: clients[name] for name, record in records.items()}
    events = [replace(event, metadata={**event.metadata, 'client': by_id[event.record_id]})
              if event.event_type is MemoryEventType.CREATED else event
              for event in lifecycle_events_for(list(records.values()))]
    seed_history(database, list(records.values()), events)
    names = {record.id: name for name, record in records.items()}
    bare, long = {name for name in clients if name.startswith('bare')}, {name for name in clients if name.startswith('long')}
    counted = _buckets(deps, {'group': ['creator_client']}, 'creator_client')
    assert counted == {'codex': 2, 'codex-mcp-client': 3}
    for client, members in (('codex', bare), ('codex-mcp-client', long)):
        listing, _notes = group_listing({'group': ['creator_client']}, {'creator_client': client})
        assert _listed(deps, names, listing['where'])[0] == members, listing
    # The first word finds both names; exact finds the stored name alone, so each bucket lists back.
    assert _listed(deps, names, {'created_by': {'client': 'codex'}})[0] == bare | long
    assert _listed(deps, names, {'created_by': {'client': 'codex', 'exact': True}})[0] == bare
    assert _listed(deps, names, {'created_by': {'client': 'codex-mcp-client', 'exact': True}})[0] == long
    assert _listed(deps, names, {'contributed_by': {'client': 'codex', 'exact': True}})[0] == bare


def test_a_client_name_matches_whole_words_of_stored_text_only(exact_population):
    _, database, deps = exact_population
    clients = {'cafe': 'caf\u00e9-mcp', 'accented': 'codex\u00e9', 'wide': 'codex\uff19', 'number': 'n', 'flag': 'f'}
    records = {name: make_record(f'Written through {name}.', created_at=NOW) for name in clients}
    by_id = {record.id: clients[name] for name, record in records.items()}
    events = [replace(event, metadata={**event.metadata, 'client': by_id[event.record_id]})
              if event.event_type is MemoryEventType.CREATED else event
              for event in lifecycle_events_for(list(records.values()))]
    seed_history(database, list(records.values()), events)
    # A client stored as a number or a flag, as damage or an old writer could leave it.
    for name, value in (('number', '1.2'), ('flag', 'true')):
        database._connection().execute(
            "UPDATE events SET payload=json_set(payload, '$.metadata.client', json(?)) "
            "WHERE record_id=? AND event_type='created'", (value, records[name].id))
    database._connection().commit()
    names = {record.id: name for name, record in records.items()}
    assert _listed(deps, names, {'created_by': {'client': 'caf\u00e9'}})[0] == {'cafe'}
    # A letter or digit outside ASCII continues a word, so neither name begins with codex.
    assert _listed(deps, names, {'created_by': {'client': 'codex'}})[0] == set()
    for name in ('1', 'true'):
        assert _listed(deps, names, {'created_by': {'client': name}})[0] == set(), name


def test_a_dated_contribution_condition_splits_by_the_contributions_inside_its_days(exact_population):
    _, database, deps = exact_population
    notes = [make_annotation('First look.', client='cursor-vscode', model='old', at='2026-11-01T09:00:00Z'),
             make_annotation('Second look.', client='cursor-vscode', model='new', at='2026-11-10T09:00:00Z')]
    record = make_record('Looked at twice.', created_at=NOW, metadata={ANNOTATIONS_KEY: notes})
    database.commit_record_events([record], lifecycle_events_for([record]))
    where = {'id_prefix': ['mem_'], 'contributed_by': {'client': 'cursor', 'from': '2026-11-05'}}
    assert _buckets(deps, {'where': where, 'group': ['contributor_model']}, 'contributor_model') == {'new': 1}
    where['contributed_by'].pop('from')
    assert _buckets(deps, {'where': where, 'group': ['contributor_model']}, 'contributor_model') == {'old': 1, 'new': 1}


def test_only_an_import_names_the_tool_it_came_from(authored):
    deps, names = authored
    # Imports by their tool. An import is never retired, so every state reads the same.
    for state in ('current', 'all'):
        assert _buckets(deps, {'where': {'id_prefix': ['imp_'], 'state': state}, 'group': ['source_provider']},
                        'source_provider') == {'claude-code': 1, 'codex': 1}
    # Owned memory and passages cannot carry a source tool.
    assert _buckets(deps, {'group': ['source_provider']}, 'source_provider') == {
        'claude-code': 1, 'codex': 1, 'inapplicable': 8}
    selected, items = _listed(deps, names, {'source_provider': 'codex'})
    assert selected == {'I2'} and items[0]['source_provider'] == 'codex' and 'created_by' not in items[0]
    passages = _listed(deps, names, {'id_prefix': ['corp_']})[1]
    assert passages and not any('source_provider' in item for item in passages)


def test_a_contributor_split_counts_the_contribution_its_condition_matched(authored):
    deps, names = authored
    # One current note.
    noted = fetch_stats(_request('fetch_stats', {'where': {'id_prefix': ['mem_'], 'contributed_by': {'action': 'annotated'}}}),
                        **deps)
    assert noted['totals']['mem_'] == 1
    assert _listed(deps, names, {'contributed_by': {'client': 'cursor'}})[0] == {'M2'}
    # M2 was created by Codex and annotated by Cursor; only the matching note is split by.
    where = {'id_prefix': ['mem_'], 'contributed_by': {'client': 'cursor'}}
    assert _buckets(deps, {'where': where, 'group': ['contributor_client']}, 'contributor_client') == {'cursor-vscode': 1}
    assert _buckets(deps, {'where': {'id_prefix': ['mem_']}, 'group': ['contributor_client']}, 'contributor_client') == {
        'claude-code': 2, 'codex-mcp-client': 1, 'cursor-vscode': 1, None: 1}


@pytest.mark.parametrize('where, message', [
    # Passages cannot carry an author.
    ({'id_prefix': ['corp_'], 'created_by': {'client': 'claude'}},
     'created_by can hold only for mem_ records, and id_prefix names corp_; drop that condition or name mem_'),
    ({'id_prefix': ['imp_'], 'created_by': {'model': None}}, 'created_by can hold only for mem_ records'),
    ({'id_prefix': ['mem_', 'corp_'], 'source_provider': 'codex'}, 'source_provider can hold only for imp_ records'),
    ({'created_by': {'exact': True}}, 'created_by.exact needs created_by.client'),
    ({'contributed_by': {'model': 'm', 'exact': True}}, 'contributed_by.exact needs contributed_by.client'),
    ({'created_by': {'client': 'codex', 'exact': 'yes'}}, 'created_by.exact must be true or false'),
])
def test_a_condition_on_an_author_or_a_source_the_kinds_cannot_carry_is_refused(where, message):
    with pytest.raises(FilterError, match=message):
        compile_filters(where, resolve_workspace=lambda value: value)
