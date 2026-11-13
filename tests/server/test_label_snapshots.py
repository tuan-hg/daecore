"""Encrypted snapshot and corpus-only label reads; no inference is performed."""
import time
from contextlib import nullcontext

import pytest

from daecore.memory.canonical.database import CanonicalDatabase
from daecore.request_deadline import RequestDeadline, bind_deadline
from daecore.server.reads.exact import Request, fetch_stats
from daecore.server.reads.pagination import PageError
from tests._helpers.labels import CONTRACT, OLD_CONTRACT, label, put_label
from tests._helpers.records import commit_test_records, make_record
from tests.server.test_exact_search import add_passage, read_browse, words

pytest_plugins = ('tests.server.test_exact_search',)
pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_corpus_display_filter_and_count_hide_older_contracts(exact_population):
    searcher, database, deps = exact_population
    ids = {}
    for name, contract in (('current', CONTRACT), ('older', OLD_CONTRACT)):
        ids[name] = add_passage(searcher, name + '.md', name + ' content', '2026-10-23')
        digest = searcher.conn.execute(
            'SELECT classifier_input_digest FROM chunks WHERE id=?', (ids[name],),
        ).fetchone()[0]
        put_label(database, bytes(digest), label('decision'), contract=contract)
    filters = words({'id_prefix': ['corp_']})
    page = read_browse(filters, **deps)
    by_id = {item['id']: item for item in page['items']}
    assert by_id[ids['current']]['roles'] == ['decision']
    assert by_id[ids['older']]['roles'] is None and by_id[ids['older']]['content_types'] is None
    report = fetch_stats(Request(filters, group=('label',), reports=frozenset({'labels'})), **deps)
    assert report['complete'] and report['labels']['loose'] == {'decision': 1}
    assert report['labels']['unscored'] == 1
    selected = read_browse(words({'id_prefix': ['corp_'], 'label': 'decision', 'strict': False}), **deps)
    assert [item['id'] for item in selected['items']] == [ids['current']]


@pytest.mark.parametrize('timed', [False, True])
def test_label_write_between_snapshots_never_mixes_counts(exact_population, monkeypatch, timed):
    searcher, database, deps = exact_population
    record = make_record('concurrent label input')
    commit_test_records(database, [record])
    add_passage(searcher, 'a.md', record.content, '2026-10-23')
    original = CanonicalDatabase.attach_query_snapshot
    changed = []
    query_revision, record_revision = database.query_revision(), database.record_revision()

    def race(reader, connection, **kwargs):
        if not changed:
            put_label(database, record, label('decision'))
            changed.append(True)
        return original(reader, connection, **kwargs)

    monkeypatch.setattr(CanonicalDatabase, 'attach_query_snapshot', race)
    with bind_deadline(RequestDeadline(time.perf_counter(), 5)) if timed else nullcontext():
        if timed:
            result = fetch_stats(Request(words(None), reports=frozenset({'labels'})), **deps)
            stable = fetch_stats(Request(words(None), reports=frozenset({'labels'})), **deps)
            assert result['complete'] and result['totals'] == stable['totals']
            assert result['labels'] == stable['labels']
        else:
            with pytest.raises(PageError) as failure:
                fetch_stats(Request(words(None), reports=frozenset({'labels'})), **deps)
            assert failure.value.code == 'retrieval_changed'
    assert database.query_revision() == query_revision and database.record_revision() == record_revision
