"""Classifier reader invariants through real store/index snapshots, without a model.

Only classifier outputs are supplied by fixtures. SQL, citation counts, metadata
admission, attachment and cursor invalidation use their production owners.
"""
from types import SimpleNamespace

import pytest

from daecore.classifier.inputs import input_digest
from daecore.classifier.labels import attach_label, classification_state, evidence_roles
from daecore.memory.evidence_inspection import InspectionOptions, inspect_evidence
from daecore.memory.filter_request import compile_filters
from daecore.memory.filter_sql import label_filter_sql
from daecore.memory.filtering import FilterError
from daecore.retrieval.context_composer import compose_context_bundle
from daecore.server.reads.exact import (
    PageLimits,
    Request,
    continuation_for,
    fetch_stats,
    read_exact_page,
)
from daecore.server.reads.pagination import PageError
from daecore.server.scoping import CorpusWorkspaceSelection
from tests._helpers.evidence_ids import corp_ref
from tests._helpers.labels import CONTRACT, OLD_CONTRACT, label
from tests._helpers.records import make_record


def policy():
    return {'consent': {}, 'registry': {'workspaces': []}}


def filters(**values):
    return compile_filters(values or None, resolve_workspace=lambda value: value)


@pytest.fixture
def store(tmp_path):
    from contextlib import closing

    from daecore.memory.store import MemoryStore
    from tests._helpers.memory_store import store_config

    with closing(MemoryStore(store_config(tmp_path / 'store'), encryption_key=b'L' * 32)) as value:
        yield value


@pytest.fixture
def rows(monkeypatch, store, native_text_searcher, canonical_store_authority):
    """Real canonical and index owners; only classifier output is a fixture."""
    from tests._helpers.labels import put_label
    from tests._helpers.records import commit_test_records
    from tests.retrieval.test_unique_text_ranking import _put

    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)
    records, passages, passage_digests = [], [], []
    for name in ('current', 'older', 'missing'):
        record = make_record(name + '\r\nexact body')
        commit_test_records(store.database, [record])
        records.append(record)
        rowid = _put(native_text_searcher, f'{name}.md', record.content)
        row = native_text_searcher.conn.execute(
            'SELECT id,classifier_input_digest FROM chunks WHERE rowid=?', (rowid,),
        ).fetchone()
        passages.append(str(row[0]))
        passage_digests.append(bytes(row[1]))
    for record, digest, contract in zip(records, passage_digests, (CONTRACT, OLD_CONTRACT), strict=False):
        put_label(store, record, label('decision'), contract=contract)
        if digest != input_digest(record.content):
            put_label(store, digest, label('decision'), contract=contract)
    yield SimpleNamespace(conn=native_text_searcher.conn, database=store.database, store=store,
                          records=records, passages=passages, searcher=native_text_searcher,
                          selection=CorpusWorkspaceSelection.pinned('a'))


@pytest.mark.parametrize('selectors', [{'label': 'decision'}, {'label': 'decision', 'strict': False},
                                      {'scored': True}, {'scored': False}, {'strict': False}])
@pytest.mark.parametrize('surface', ['browse', 'stats'])
def test_explicit_label_filters_refuse_without_a_staged_classifier(monkeypatch, selectors, surface):
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: None)
    args = dict(searcher=None, memory_database=None, selection=CorpusWorkspaceSelection.pinned('a'),
                policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}})
    with pytest.raises(PageError, match='no classifier is staged') as error:
        if surface == 'browse':
            read_exact_page(Request(filters(**selectors)), **args)
        else:
            fetch_stats(Request(filters(**selectors)), **args)
    assert error.value.code == 'labels_unavailable'
    with pytest.raises(FilterError, match='no classifier is staged'):
        label_filter_sql(filters(**selectors), input_expr='rec.classifier_input_digest', contract=None)


@pytest.mark.parametrize('requested', [{'reports': frozenset({'classification'})},
                                     {'reports': frozenset({'labels'})}, {'group': ('label',)},
                                     {'group': ('strict_label',)}])
def test_label_counts_refuse_without_a_staged_classifier(monkeypatch, requested):
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: None)
    with pytest.raises(PageError, match='no classifier is staged'):
        fetch_stats(Request(filters(), **requested), searcher=None, memory_database=None,
                    selection=CorpusWorkspaceSelection.pinned('a'),
                    policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}})


@pytest.mark.parametrize('lane', ['mem_', 'corp_'])
@pytest.mark.parametrize('selectors,indices', [({}, {0, 1, 2}), ({'label': 'decision'}, {0}),
    ({'label': 'decision', 'strict': False}, {0}), ({'scored': True}, {0}), ({'scored': False}, {1, 2})])
def test_only_current_contract_labels_filter_and_display(rows, lane, selectors, indices):
    chosen = filters(id_prefix=[lane], **selectors)
    page = read_exact_page(Request(chosen), searcher=rows.searcher, memory_database=rows.database,
                           selection=rows.selection, policy_snapshot=policy)
    ids = [record.id for record in rows.records] if lane == 'mem_' else rows.passages
    assert {match.id for match in page.matches} == {ids[index] for index in indices}
    for match in page.matches:
        assert match.facts.content_types == (('decision',) if match.id == ids[0] else None)
        assert match.facts.roles == (('decision',) if match.id == ids[0] else None)
        assert match.facts.classification == ('complete' if match.id == ids[0] else 'pending')


def test_current_contract_counts_match_filters_and_ignore_older_labels(rows):
    result = fetch_stats(Request(filters(id_prefix=['corp_']), group=('label', 'strict_label'),
                                 reports=frozenset({'labels'})),
                         searcher=rows.searcher, memory_database=rows.database,
                         selection=rows.selection, policy_snapshot=policy)
    assert result['complete'] and result['totals']['records'] == 3
    assert result['labels']['loose'] == {'decision': 1}
    assert result['labels']['strict'] == {'decision': 1} and result['labels']['unscored'] == 2
    assert {tuple(group['key'].values()): group['records'] for group in result['groups']['buckets']} == {
        ('decision', 'decision'): 1, (None, None): 2,
    }
    report = fetch_stats(Request(filters(id_prefix=['mem_']), group=('label',),
                                 reports=frozenset({'classification', 'labels'})),
                         searcher=None, memory_database=rows.database, selection=rows.selection,
                         policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}})
    assert report['complete'] and report['totals']['records'] == 3
    assert report['classification'] == {'labeled': 1, 'unlabeled': 2, 'population': 3,
        'unit': 'current records whose text is labeled under the current classifier'}
    assert report['labels']['loose'] == {'decision': 1}
    assert report['labels']['unscored'] == 2


def test_classification_counts_only_current_records_even_in_a_history_population(rows):
    from daecore.memory.correction import supersede_record
    from daecore.memory.correction_request import CorrectionRequest
    from tests._helpers.memory_revisions import reviewed_revisions

    retired = rows.records[0].id
    supersede_record(rows.store, retired, CorrectionRequest(
        reason='This wording was retired.', expected_revisions=reviewed_revisions(rows.store, retired),
    ))
    report = fetch_stats(Request(filters(id_prefix=['mem_'], state='all'), reports=frozenset({'classification'})),
                         searcher=None, memory_database=rows.database,
                         selection=rows.selection, policy_snapshot=policy)
    assert report['complete'] and report['totals']['records'] == 3
    assert report['classification'] == {'labeled': 0, 'unlabeled': 2, 'population': 2,
        'unit': 'current records whose text is labeled under the current classifier'}


@pytest.mark.parametrize('changed', ['contract', 'labels'])
def test_browse_cursor_binds_contract_and_label_revision(rows, monkeypatch, changed):
    request = Request(filters(id_prefix=['mem_']))
    args = dict(searcher=None, memory_database=rows.database, selection=rows.selection, policy_snapshot=policy)
    first = read_exact_page(request, **args, limits=PageLimits(1))
    cursor = continuation_for(first.prefix())
    assert cursor is not None
    if changed == 'labels':
        from tests._helpers.labels import put_label

        put_label(rows.store, rows.records[2], label('decision'))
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
        monkeypatch.setattr(type(database), 'query_snapshot' if failure == 'unreadable' else 'attach_query_snapshot',
                            unavailable)
    searcher = None
    if failure == 'attachment':
        from contextlib import nullcontext
        searcher = SimpleNamespace(conn=rows.conn, read_snapshot=lambda **kwargs: nullcontext(1),
                                   resolved_db_path='fixture')
    with pytest.raises(PageError, match='labels could not be read'):
        fetch_stats(Request(filters(label='decision')), searcher=searcher, memory_database=database,
                    selection=rows.selection, policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}})


def inspection_store(record, lookup):
    from tests._helpers.inspection import CurrentInspectionStore

    return CurrentInspectionStore(record, label_reader=lookup)


def test_inspection_label_lookup_uses_exact_bytes_and_current_contract(rows, monkeypatch):
    from daecore.memory.canonical.database import CanonicalDatabase

    # Inspection uses the same real label reader as exact counts.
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
