"""Encrypted snapshot and corpus-only label reads; no inference is performed."""
import pytest

from daecore.memory.canonical.backend import SqlcipherBackend
from daecore.server.reads.exact import fetch_stats
from daecore.server.reads.pagination import PageError
from tests._helpers.labels import CONTRACT, OLD_CONTRACT, label, put_label
from tests._helpers.records import commit_test_records, make_record
from tests.server.test_exact_search import add_passage, read_browse, words

pytest_plugins = ('tests.server.test_exact_search',)
pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_corpus_display_filter_and_count_hide_older_contracts(exact_population):
    searcher, backend, deps = exact_population
    ids = {}
    for name, contract in (('current', CONTRACT), ('older', OLD_CONTRACT)):
        ids[name] = add_passage(searcher, name + '.md', name + ' content', '2026-10-23')
        digest = searcher.conn.execute(
            'SELECT classifier_input_digest FROM chunks WHERE id=?', (ids[name],),
        ).fetchone()[0]
        put_label(backend, bytes(digest), label('decision'), contract=contract)
    filters = words({'id_prefix': ['corp_']})
    page = read_browse(filters, **deps)
    by_id = {item['id']: item for item in page['items']}
    assert by_id[ids['current']]['roles'] == ['decision']
    assert by_id[ids['older']]['roles'] is None and by_id[ids['older']]['content_types'] is None
    report = fetch_stats(filters, **deps, include=frozenset({'facets'}), group_by=('facet',))
    assert report['complete'] and report['facets']['loose'] == {'decision': 1}
    assert report['facets']['unscored'] == 1
    selected = read_browse(words({'id_prefix': ['corp_'], 'facet': 'decision', 'strict': False}), **deps)
    assert [item['id'] for item in selected['items']] == [ids['current']]


def test_label_write_between_snapshots_refuses_mixed_counts(exact_population, monkeypatch):
    searcher, backend, deps = exact_population
    record = make_record('concurrent label input')
    commit_test_records(backend, [record])
    add_passage(searcher, 'a.md', record.content, '2026-10-23')
    original = SqlcipherBackend.attach_query_snapshot

    def race(reader, connection, **kwargs):
        put_label(backend, record, label('decision'))
        return original(reader, connection, **kwargs)

    monkeypatch.setattr(SqlcipherBackend, 'attach_query_snapshot', race)
    with pytest.raises(PageError) as failure:
        fetch_stats(words(None), **deps, include=frozenset({'facets'}))
    assert failure.value.code == 'snapshot_changed'
