"""Reader SQL and display invariants without an encrypted-file or model dependency.

The SQLite fixture exercises the production predicates, joins and counting code.
Encrypted snapshot admission and attachment are covered by test_browse_scoring.
"""
import json
import sqlite3
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from daecore.classifier_inputs import input_digest
from daecore.memory.evidence_inspection import (
    InspectionOptions,
    classification_state,
    inspect_evidence,
)
from daecore.memory.filtering import FilterError, compile_filters, label_filter_sql
from daecore.retrieval.context_composer import compose_context_bundle
from daecore.retrieval.presentation import attach_label, evidence_roles
from daecore.server.reads.browse import browse_request
from daecore.server.reads.exact import PageLimits, continuation_for, fetch_stats, read_exact_page
from daecore.server.reads.pagination import PageError
from daecore.server.scoping import CorpusWorkspaceSelection
from daecore.time_utils import format_time, sortable_time
from tests._helpers.evidence_ids import corp_ref
from tests._helpers.labels import CONTRACT, OLD_CONTRACT, label
from tests._helpers.memory_revisions import observation_fixture
from tests._helpers.records import make_record
from tests._helpers.search_membership import StoreReaderStub


def policy():
    return {'consent': {}, 'registry': {'workspaces': []}}


def filters(**values):
    return compile_filters(values or None, resolve_workspace=lambda value: value)


@pytest.fixture
def rows(monkeypatch, tmp_path):
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)
    from daecore.storage.index.payloads import IndexPayloads

    class Texts(IndexPayloads):
        """Exact in-memory text bytes at the payload-owner boundary, without file encryption."""
        def __init__(self):
            self.values = {}

        def read(self, keys):
            return [self.values[key] for key in keys]

    class Connection(sqlite3.Connection):
        pass

    conn = sqlite3.connect(':memory:', factory=Connection)
    conn.payloads = Texts()
    conn.row_factory = sqlite3.Row
    conn.executescript('''
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE records(id TEXT PRIMARY KEY, origin TEXT, origin_subtype TEXT, created_at TEXT,
            invalid_at TEXT, superseded_by TEXT, pending_winner_for TEXT, dormant_at TEXT,
            tier_mode TEXT, auto_long_until TEXT, content TEXT, payload TEXT, classifier_input_digest BLOB);
        CREATE TABLE record_queries(id TEXT PRIMARY KEY, origin TEXT, timeline_at TEXT,
            invalid_at TEXT, superseded_by TEXT, pending_winner_for TEXT);
        CREATE INDEX idx_records_timeline ON record_queries(timeline_at, id);
        CREATE TABLE record_holds(record_id TEXT);
        CREATE TABLE events(record_id TEXT, event_type TEXT, payload TEXT);
        CREATE TABLE facet_labels(input_digest BLOB, contract TEXT, content_types TEXT, posteriors TEXT,
            classifier_version TEXT, tau_version TEXT, PRIMARY KEY(input_digest, contract));
        ATTACH DATABASE ':memory:' AS canonical_memory;
        CREATE TABLE canonical_memory.facet_labels(input_digest BLOB, contract TEXT, content_types TEXT,
            posteriors TEXT, classifier_version TEXT, tau_version TEXT, PRIMARY KEY(input_digest, contract));
        CREATE TABLE chunks(id TEXT PRIMARY KEY, classifier_input_digest BLOB, content_ref BLOB,
            header_length INTEGER, source TEXT, source_path TEXT, section_path TEXT, workspace_id TEXT,
            corpus_state TEXT, metadata TEXT);
        CREATE TABLE search_occurrences(id TEXT PRIMARY KEY, memory_id TEXT, invalid_at TEXT,
            corpus_state TEXT, workspace_id TEXT, source TEXT, timeline_at TEXT, timeline_basis TEXT,
            timeline_precision TEXT);
    ''')
    records, passages = [], []
    for name in ('current', 'older', 'missing'):
        record = make_record(name + '\r\nexact body')
        records.append(record)
        digest = input_digest(record.content)
        conn.execute('INSERT INTO records VALUES (?,?,?,?,NULL,NULL,NULL,?,?,?,?,?,?)', (
            record.id, 'authored', 'agent', format_time(record.created_at), format_time(record.dormant_at),
            record.tier_mode.value, None, record.content, json.dumps(record.to_dict()), digest,
        ))
        conn.execute('INSERT INTO record_queries VALUES (?,?,?,NULL,NULL,NULL)',
                     (record.id, 'authored', sortable_time(format_time(record.created_at))))
        passage = corp_ref(name)
        passages.append(passage)
        conn.payloads.values[digest] = record.content.encode('utf-8')
        conn.execute('INSERT INTO chunks VALUES (?,?,?,0,?,?,?,?,?,?)',
                     (passage, digest, digest.hex(), 'docs', f'{name}.md', name, 'a', 'live', '{}'))
        conn.execute('INSERT INTO search_occurrences VALUES (?,NULL,NULL,?,?,?,?,?,?)',
                     (passage, 'live', 'a', 'docs', '2026-10-23T00:00:00.000000Z', 'date', 'instant'))
    for record, contract in zip(records, (CONTRACT, OLD_CONTRACT), strict=False):
        value = label('decision')
        values = (input_digest(record.content), contract, json.dumps(value.content_types),
                  json.dumps(value.posteriors), value.classifier_version, value.tau_version)
        conn.execute('INSERT INTO facet_labels VALUES (?,?,?,?,?,?)', values)
        conn.execute('INSERT INTO canonical_memory.facet_labels VALUES (?,?,?,?,?,?)', values)
    conn.commit()

    store_path = tmp_path / 'store.enc'
    store_path.touch()

    class Reader(StoreReaderStub):
        def __init__(self):
            self.store_path = store_path

        def _connection(self):
            return conn

        @contextmanager
        def query_snapshot(self):
            yield self

        def record_revision(self):
            return 1

        def label_revision(self):
            return 2

        def observe_record(self, identity):
            from daecore.memory.records.schema import MemoryRecord

            row = conn.execute('SELECT payload FROM records WHERE id=?', (identity,)).fetchone()
            return observation_fixture(MemoryRecord.from_dict(json.loads(row[0]))) if row else None

        def attach_query_snapshot(self, connection, *, include_metadata=False, include_labels=False):
            assert connection is conn and include_metadata and include_labels

    class Searcher:
        resolved_db_path = 'fixture'

        @contextmanager
        def read_snapshot(self, **kwargs):
            yield 1

    searcher = Searcher()
    searcher.conn = conn

    database = Reader()
    yield SimpleNamespace(conn=conn, database=database, records=records, passages=passages,
                          searcher=searcher, selection=CorpusWorkspaceSelection.pinned('a'))
    conn.close()


@pytest.mark.parametrize('selectors', [{'label': 'decision'}, {'label': 'decision', 'strict': False},
                                      {'scored': True}, {'scored': False}, {'strict': False}])
@pytest.mark.parametrize('surface', ['browse', 'stats'])
def test_explicit_label_filters_refuse_without_a_staged_classifier(monkeypatch, selectors, surface):
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: None)
    args = dict(searcher=None, memory_database=None, selection=CorpusWorkspaceSelection.pinned('a'),
                policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}})
    with pytest.raises(PageError, match='no classifier is staged') as error:
        if surface == 'browse':
            read_exact_page(browse_request(filters(**selectors)), **args)
        else:
            fetch_stats(filters(**selectors), **args)
    assert error.value.code == 'labels_unavailable'
    with pytest.raises(FilterError, match='no classifier is staged'):
        label_filter_sql(filters(**selectors), input_expr='rec.classifier_input_digest', contract=None)


@pytest.mark.parametrize('requested', [{'include': frozenset({'classification'})},
                                     {'include': frozenset({'labels'})}, {'group_by': ('label',)},
                                     {'group_by': ('strict_label',)}])
def test_label_counts_refuse_without_a_staged_classifier(monkeypatch, requested):
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: None)
    with pytest.raises(PageError, match='no classifier is staged'):
        fetch_stats(filters(), searcher=None, memory_database=None,
                    selection=CorpusWorkspaceSelection.pinned('a'),
                    policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}}, **requested)


@pytest.mark.parametrize('lane', ['mem_', 'corp_'])
@pytest.mark.parametrize('selectors,indices', [({}, {0, 1, 2}), ({'label': 'decision'}, {0}),
    ({'label': 'decision', 'strict': False}, {0}), ({'scored': True}, {0}), ({'scored': False}, {1, 2})])
def test_only_current_contract_labels_filter_and_display(rows, lane, selectors, indices):
    chosen = filters(id_prefix=[lane], **selectors)
    page = read_exact_page(browse_request(chosen), searcher=rows.searcher, memory_database=rows.database,
                           selection=rows.selection, policy_snapshot=policy)
    ids = [record.id for record in rows.records] if lane == 'mem_' else rows.passages
    assert {match.id for match in page.matches} == {ids[index] for index in indices}
    for match in page.matches:
        assert match.facts.content_types == (('decision',) if match.id == ids[0] else None)
        assert match.facts.roles == (('decision',) if match.id == ids[0] else None)
        assert match.facts.classification == ('complete' if match.id == ids[0] else 'pending')


def test_current_contract_counts_match_filters_and_ignore_older_labels(rows):
    result = fetch_stats(filters(id_prefix=['corp_']), searcher=rows.searcher, memory_database=rows.database,
                         selection=rows.selection, policy_snapshot=policy,
                         group_by=('label', 'strict_label'), include=frozenset({'labels'}))
    assert result['complete'] and result['totals']['records'] == 3
    assert result['labels']['loose'] == {'decision': 1}
    assert result['labels']['strict'] == {'decision': 1} and result['labels']['unscored'] == 2
    assert {tuple(group['key'].values()): group['records'] for group in result['groups']['buckets']} == {
        ('decision', 'decision'): 1, (None, None): 2,
    }
    report = fetch_stats(filters(id_prefix=['mem_']), searcher=None, memory_database=rows.database,
                         selection=rows.selection, policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}},
                         include=frozenset({'classification', 'labels'}), group_by=('label',))
    assert report['complete'] and report['totals']['records'] == 3
    assert report['classification'] == {'complete': 1, 'incomplete': 2, 'population': 3,
        'unit': 'current records whose text is labeled under the current classifier'}
    assert report['labels']['loose'] == {'decision': 1}
    assert report['labels']['unscored'] == 2


def test_classification_counts_only_current_records_even_in_a_history_population(rows):
    retired = rows.records[0].id
    for table in ('records', 'record_queries'):
        rows.conn.execute(f'UPDATE {table} SET invalid_at=? WHERE id=?', ('2026-10-23T00:00:00Z', retired))
    report = fetch_stats(filters(id_prefix=['mem_'], state='all'), searcher=None, memory_database=rows.database,
                         selection=rows.selection, policy_snapshot=policy, include=frozenset({'classification'}))
    assert report['complete'] and report['totals']['records'] == 3
    assert report['classification'] == {'complete': 0, 'incomplete': 2, 'population': 2,
        'unit': 'current records whose text is labeled under the current classifier'}


@pytest.mark.parametrize('changed', ['contract', 'labels'])
def test_browse_cursor_binds_contract_and_label_revision(rows, monkeypatch, changed):
    request = browse_request(filters(id_prefix=['mem_']))
    args = dict(searcher=None, memory_database=rows.database, selection=rows.selection, policy_snapshot=policy)
    first = read_exact_page(request, **args, limits=PageLimits(1))
    cursor = continuation_for(first.prefix())
    assert cursor is not None
    if changed == 'labels':
        monkeypatch.setattr(rows.database, 'label_revision', lambda: 3)
    else:
        monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: OLD_CONTRACT)
    with pytest.raises(PageError) as failure:
        read_exact_page(request, **args, cursor=cursor)
    assert failure.value.code == 'cursor_stale'


@pytest.mark.parametrize('failure', ['absent', 'unreadable', 'attachment'])
def test_unavailable_label_store_refuses_instead_of_returning_empty(rows, monkeypatch, failure):
    if failure == 'absent':
        database = None
    else:
        database = rows.database
        def unavailable(*args, **kwargs):
            raise ValueError('refused snapshot')
        monkeypatch.setattr(database, 'query_snapshot' if failure == 'unreadable' else 'attach_query_snapshot',
                            unavailable, raising=False)
    searcher = None
    if failure == 'attachment':
        from contextlib import nullcontext
        searcher = SimpleNamespace(conn=rows.conn, read_snapshot=lambda **kwargs: nullcontext(1),
                                   resolved_db_path='fixture')
    with pytest.raises(PageError, match='labels could not be read'):
        fetch_stats(filters(label='decision'), searcher=searcher, memory_database=database,
                    selection=rows.selection, policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}})


def inspection_store(record, lookup):
    from tests._helpers.inspection import CurrentInspectionStore

    return CurrentInspectionStore(record, label_reader=lookup)


def test_inspection_label_lookup_uses_exact_bytes_and_current_contract(rows, monkeypatch):
    from daecore.memory.canonical.database import CanonicalDatabase

    # The public database method runs its real label lookup on this plain connection.
    def lookup(digests, *, contract):
        return CanonicalDatabase.facet_labels(rows.database, digests, contract=contract)

    for index, record in enumerate(rows.records):
        payload = inspect_evidence(record.id, store=inspection_store(record, lookup), options=InspectionOptions(classifier_installed=True))['record']
        assert payload['classification'] == ('complete' if index == 0 else 'pending')
        assert payload['content_types'] == (['decision'] if index == 0 else None)
        assert not {'content_type', 'facet_confidence', 'declared_types', 'declared_by'} & payload.keys()
    # Memory identity normalizes CRLF; the classifier's exact input does not.
    record = make_record(rows.records[0].content.replace('\r\n', '\n'))
    assert record.id == rows.records[0].id
    payload = inspect_evidence(record.id, store=inspection_store(record, lookup), options=InspectionOptions(classifier_installed=True))['record']
    assert payload['classification'] == 'pending' and payload['facet_posteriors'] is None
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: None)
    record = rows.records[0]
    unavailable = inspect_evidence(record.id, store=inspection_store(record, lookup), options=InspectionOptions(classifier_installed=True))['record']
    assert unavailable['classification'] == 'unavailable' and unavailable['content_types'] is None


@pytest.mark.parametrize('readable', [True, False])
def test_corpus_inspection_reads_labels_without_reading_a_memory_record(rows, readable):
    from daecore.memory.canonical.database import CanonicalDatabase

    def lookup(digests, *, contract):
        if not readable:
            raise OSError('label store unavailable')
        return CanonicalDatabase.facet_labels(rows.database, digests, contract=contract)

    store = SimpleNamespace(get=lambda _: pytest.fail('a passage is not a canonical memory record'), facet_labels=lookup)
    for index in (0, 1):
        payload = inspect_evidence(rows.passages[index], index_conn=rows.conn, store=store, options=InspectionOptions(classifier_installed=True))
        occurrence = payload['occurrence']
        assert occurrence['content'] == rows.records[index].content
        assert occurrence['content_types'] == (['decision'] if readable and index == 0 else None)
        assert occurrence['classification'] == (('complete' if index == 0 else 'pending') if readable else None)
        assert not {'content_type', 'facet_confidence', 'declared_types', 'declared_by'} & occurrence.keys()


def test_recall_identity_order_and_words_do_not_depend_on_labels():
    selected = [{'chunk_id': corp_ref(str(i)), 'channel': 'corpus', 'text': f'exact body {i}',
                 'classifier_input_digest': input_digest(f'exact body {i}'), 'score': 1.0-i/10}
                for i in range(3)]
    outputs = []
    for values in ({}, {item['classifier_input_digest']: label('decision') for item in selected},
                   {item['classifier_input_digest']: label('trap', 'procedure') for item in selected}):
        outputs.append(compose_context_bundle('query', selected, labels=values,
                       selection={'status': 'confident', 'depth': 3}))
    projected = [[(item['chunk_id'], item['rank'], item['excerpt']) for item in output['items']] for output in outputs]
    assert projected[0] == projected[1] == projected[2]
    assert [item['presentation']['roles'] for item in outputs[0]['items']] == [None] * 3
    assert [item['presentation']['roles'] for item in outputs[1]['items']] == [['decision']] * 3
    item = dict(selected[0])
    attach_label(item, {item['classifier_input_digest']: label('decision')})
    assert evidence_roles(item) == ['decision']
    attach_label(item, {})
    assert evidence_roles(item) is None and 'content_types' not in item


@pytest.mark.parametrize('contract,labeled,expected', [(None, False, 'unavailable'),
    (CONTRACT, False, 'pending'), (CONTRACT, True, 'complete')])
def test_classification_is_current_contract_membership(contract, labeled, expected):
    assert classification_state(contract=contract, labeled=labeled).value == expected


def test_unknown_label_reads_never_claim_pending_or_unavailable(monkeypatch):
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)
    def unreadable(*args, **kwargs):
        raise OSError('store unavailable')

    record = make_record('readable text with unreadable labels')
    payload = inspect_evidence(record.id, store=inspection_store(record, unreadable), options=InspectionOptions(classifier_installed=True))['record']
    assert {key: payload[key] for key in ('classification', 'content_types', 'facet_posteriors', 'classifier_version', 'tau_version')} == {'classification': None, 'content_types': None, 'facet_posteriors': None,
                       'classifier_version': None, 'tau_version': None}


def test_inspection_keeps_type_text_and_shows_no_declared_type():
    # A `type:` line is ordinary body text: kept exactly, never read as a declaration.
    body = '---\ntype: procedure\n---\nExact source words.'
    record = make_record(body, metadata={'ordinary': 'kept'})
    payload = inspect_evidence(record.id, store=inspection_store(record, lambda *args, **kwargs: {}))['record']
    assert payload['content'] == body
    assert payload['metadata'] == {'ordinary': 'kept'}
    assert not {'declared_types', 'declared_by', 'content_type', 'facet_confidence'} & payload.keys()
