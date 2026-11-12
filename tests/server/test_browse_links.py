"""The browse links filter and the fetch_stats link counts, over a real store and a real serving index."""
from __future__ import annotations

import os
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.documents.identity import document_id
from daecore.memory.annotation_writes import annotate_record
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.records.citations import (
    CitationInput,
    citations_revision_for,
)
from daecore.memory.records.coordinates import Origin
from daecore.server.lifecycle import get_context as serving_context
from daecore.storage.index import connections
from tests._helpers.document_targets import document_target
from tests._helpers.evidence_ids import shown
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.records import make_record
from tests.server._link_fixture import (
    OTHER,
    QUOTES,
    TEXTS,
    WS,
    _call,
    _listed,
    _project,
    _remember,
    _resolve,
    _write,
)
from tests.server._link_fixture import (
    graph as graph,
)
from tests.server._link_fixture import (
    served as served,
)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_a_links_page_does_not_materialize_all_matching_ids(served, monkeypatch):
    from contextlib import contextmanager

    from daecore.retrieval.searcher import SemanticSearcher

    ids = {_remember(served, f'Note {number}: read [the guide](docs/guide.md).') for number in range(25)}
    snapshot = SemanticSearcher.read_snapshot
    reads = []

    @contextmanager
    def traced(searcher, *args, **kwargs):
        with snapshot(searcher, *args, **kwargs) as revision:
            searcher.conn.set_trace_callback(reads.append)
            try:
                yield revision
            finally:
                searcher.conn.set_trace_callback(None)

    monkeypatch.setattr(SemanticSearcher, 'read_snapshot', traced)
    first = _call(served.browse, query={'where': {'links': [{'kind': 'points_to'}]}}, workspaces='all')
    second = _call(served.browse, query={'where': {'links': [{'kind': 'points_to'}]}}, workspaces='all', cursor=first['cursor'])
    assert first['ok'] and second['ok']
    assert len(first['items']) == 20 and len(second['items']) == 5
    assert {item['id'] for item in first['items'] + second['items']} == {shown(record_id) for record_id in ids}
    matches = [sql for sql in reads if 'FROM memory_links' in sql]
    # Candidate selection and confirmation each use one bounded read per
    # page; confirming twenty records must not add twenty link queries.
    selections = [sql for sql in matches if sql.startswith('WITH page AS MATERIALIZED')]
    assert len(selections) == 2 and all('LIMIT 21' in sql for sql in selections), matches
    assert len(matches) == 4 and all('LIMIT ' in sql for sql in matches), matches


def test_link_filters_share_phrase_attribution_order_and_count_semantics(served):
    first = _remember(served, 'Alpha exact phrase: read [the guide](docs/guide.md).')
    second = _remember(served, 'Beta exact phrase: read [the guide](docs/guide.md).')
    _remember(served, 'This exact phrase has no link.')
    _remember(served, 'Unrelated words: [the guide](docs/guide.md).')
    filters = {'links': [{'kind': 'points_to'}], 'contains': 'exact phrase', 'created_by': {'client': None},
               'contributed_by': {'action': 'created', 'client': None}}
    page = _call(served.browse, query={'where': filters, 'order': 'oldest_first'}, workspaces='all')
    assert page['ok'], page
    assert [item['id'] for item in page['items']] == [shown(first), shown(second)]
    counted = _call(served.stats, query={'where': filters, 'reports': ['links']}, workspaces='all')
    assert counted['ok'] and counted['complete'], counted
    assert counted['totals']['records'] == 2


@pytest.mark.parametrize('surface', ['browse', 'stats_filtered', 'stats'])
def test_metadata_read_never_mixes_a_citation_change_between_its_snapshots(served, monkeypatch, surface):
    from concurrent.futures import ThreadPoolExecutor

    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from tests._helpers.labels import CONTRACT

    # Label counts read the label table from the same snapshot.
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)
    memory = _remember(served, 'A note whose support changes during the read.')
    reports = ['links', 'citations', 'labels', 'attribution']
    attach = CanonicalDatabase.attach_query_snapshot
    changed = False

    def add_citation():
        with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
            served.store.update_citations(
                memory, citations_revision=citations_revision_for(served.store.get(memory)),
                memory_revision=served.store.observe(memory).memory_revision,
                add=(CitationInput(document_id(WS, 'docs/guide.md')),), corpus_resolver=_resolve,
            )

    def racing(reader, connection, **kwargs):
        nonlocal changed
        if not changed:
            changed = True
            with ThreadPoolExecutor(max_workers=1) as worker:
                worker.submit(add_citation).result(timeout=10)
        return attach(reader, connection, **kwargs)

    monkeypatch.setattr(CanonicalDatabase, 'attach_query_snapshot', racing)
    tool = served.browse if surface == 'browse' else served.stats
    filters = {'id_prefix': ['mem_']}
    if surface != 'stats':
        filters['links'] = [{'kind': 'cites'}]
    query = {'where': filters, **({'reports': reports} if surface != 'browse' else {})}
    packet = _call(tool, query=query, workspaces='all')
    assert changed
    # The paired snapshot is admitted before counting, even for an optional
    # link report. Its initial agreement check retries the conflicting join.
    stable = _call(tool, query=query, workspaces='all')
    assert packet['ok'] and stable['ok']
    if surface == 'browse':
        assert [item['id'] for item in packet['items']] == [shown(memory)]
        assert packet['items'] == stable['items']
    else:
        assert packet['complete'] is True and packet['totals']['records'] == 1
        for field in ('totals', 'citations', 'labels', 'attribution', 'links'):
            assert packet[field] == stable[field]
    fresh = _call(tool, query={'where': filters}, workspaces='all')
    assert fresh['ok'], fresh
    if surface == 'browse':
        assert [item['id'] for item in fresh['items']] == [shown(memory)]
    else:
        assert fresh['complete'] and fresh['totals']['records'] == 1


def test_the_filter_lists_memories_by_their_citations_and_statuses(served, graph):
    assert _listed(served, {'kind': 'cites', 'direction': 'out'}) == {
        graph.current, graph.stale, graph.moved, graph.other, graph.cites_memory, graph.cites_old,
    }
    assert _listed(served, {'kind': 'cites', 'status': ['gone']}) == {graph.stale, graph.cites_old}
    assert _listed(served, {'kind': 'cites', 'status': ['current']}) == {
        graph.current, graph.other, graph.cites_memory,
    }
    assert _listed(served, {'kind': 'cites', 'status': ['moved']}) == {graph.moved}
    assert _listed(served, {'kind': 'cites', 'status': ['unresolved']}) == set()
    # A reader of one workspace cannot see the other: that citation is unresolved to it.
    assert _listed(served, {'kind': 'cites', 'status': ['unresolved']}, workspaces=['test']) == {graph.other}
    assert graph.other not in _listed(served, {'kind': 'cites', 'status': ['current']}, workspaces=['test'])


def test_the_filter_follows_direction_type_and_absence(served, graph):
    assert _listed(served, {'kind': 'cites', 'direction': 'in'}) == {graph.plain}
    assert _listed(served, {'kind': 'cites', 'direction': 'in'}, state='all') == {graph.plain, graph.old}
    # A web address is a reference to something outside, not a link, unless a resolution names it.
    assert _listed(served, {'kind': 'points_to'}) == {graph.linking}
    assert _listed(served, {'kind': 'points_to', 'resolution': ['outside']}) == {graph.web}
    assert _listed(served, {'kind': 'replaces', 'direction': 'out'}) == {graph.new}
    assert _listed(served, {'kind': 'replaces', 'direction': 'in'}, state='retired') == {graph.old}
    assert _listed(served, {'kind': 'cites', 'direction': 'out', 'absent': True}) == {
        graph.linking, graph.web, graph.prose, graph.plain, graph.new,
    }
    # A path in prose is no link; the plain note is cited, so it has a link in, not out.
    assert _listed(served, {'direction': 'out', 'absent': True}) == {graph.web, graph.prose, graph.plain}
    assert _listed(served, {'absent': True}) == {graph.web, graph.prose}


def test_removed_citations_and_edited_notes_do_not_match_old_index_links(served):
    from daecore.memory.annotation_writes import edit_annotation

    cited = _remember(served, 'The guide supports this.', (WS, 'docs/guide.md'))
    noted = _remember(served, 'This memory has a local note.')
    annotate_record(served.store, noted, content='Read [the guide](docs/guide.md).',
        expected_revisions=reviewed_revisions(served.store, noted),
    )
    _project(served, noted)
    assert _listed(served, {'kind': 'cites', 'status': ['current']}) == {cited}
    assert _listed(served, {'kind': 'points_to'}) == {noted}
    record = served.store.get(cited)
    served.store.update_citations(cited, citations_revision=citations_revision_for(record),
                                 memory_revision=served.store.observe(cited).memory_revision,
                                 remove=(record.citations[0]['edge_id'],))
    note = served.store.get(noted).metadata['annotations'][0]
    edit_annotation(served.store, noted, note_id=note['note_id'], note_revision=note['revision'],
                    content='The note no longer links anywhere.',
        expected_revisions=reviewed_revisions(served.store, noted),
    )
    assert _listed(served, {'kind': 'cites', 'status': ['current']}) == set()
    assert _listed(served, {'kind': 'points_to'}) == set()
    assert _call(served.stats, query={'where': {'id_prefix': ['mem_']}, 'reports': ['links']}, workspaces='all')['links']['written']['held'] == 0


@pytest.mark.parametrize('absent', [False, True])
def test_incoming_filter_ignores_an_edited_notes_stale_projection(served, absent):
    from daecore.memory.annotation_writes import edit_annotation

    target = _remember(served, 'A target with a temporary incoming mention.')
    source = _remember(served, 'A source with a changeable note.')
    annotate_record(served.store, source, content=f'See {target}.',
                    expected_revisions=reviewed_revisions(served.store, source))
    _project(served, source)
    assert target in _listed(served, {'kind': 'mentions', 'direction': 'in'})
    note = served.store.get(source).metadata['annotations'][0]
    edit_annotation(served.store, source, note_id=note['note_id'], note_revision=note['revision'],
                    content='The note no longer refers to that target.',
                    expected_revisions=reviewed_revisions(served.store, source))
    selected = _listed(served, {'kind': 'mentions', 'direction': 'in', 'absent': absent})
    assert (target in selected) is absent
    counted = _call(served.stats, query={'where': {'links': [{'kind': 'mentions', 'direction': 'in', 'absent': absent}]}},
                    workspaces='all')
    assert counted['complete'] and counted['totals']['records'] == len(selected)


def test_a_link_in_text_the_index_does_not_hold_yet_lands_on_what_it_names(served):
    target = _remember(served, 'A target named by a note the index has not read.')
    source = _remember(served, 'A source whose note is saved after the index caught up.')
    note = annotate_record(served.store, source, content=f'See {target} and [the guide](docs/guide.md#guide).',
                           expected_revisions=reviewed_revisions(served.store, source))['note_id']
    guide = document_id(WS, 'docs/guide.md')

    def landing():
        """Each link a note writes to a memory or a document, and the records a condition and a count select by them."""
        rows = _call(served.browse, query={'from': 'links', 'where': {
            'id_prefix': ['mem_', 'doc_'], 'links': [{'direction': 'in', 'owner': ['note']}]}}, workspaces='all')
        assert rows['ok'], rows
        counted = _call(served.stats, query={'where': {'links': [{'kind': 'mentions', 'direction': 'in'}]}},
                        workspaces='all')
        assert counted['ok'] and counted['complete'], counted
        return ({(row['from'], row['to'], row['kind'], row['owner'], row.get('note_id')) for row in rows['items']},
                _listed(served, {'kind': 'mentions', 'direction': 'in'}), counted['totals']['records'])

    # No projection follows the note: the index holds no link of it, and its saved text is read.
    # The link to the guide names its heading, and lands on the file that holds it.
    expected = ({(shown(source), shown(target), 'mentions', 'note', note),
                 (shown(source), shown(guide), 'points_to', 'note', note)}, {target}, 1)
    assert landing() == expected
    # A mention is no points_to link: a condition on that kind finds no memory by it.
    assert _listed(served, {'kind': 'points_to', 'direction': 'in'}) == set()
    # Once the index holds the note, it answers the same.
    _project(served, source)
    assert landing() == expected


def test_unindexed_text_of_a_retired_memory_lands_on_nothing(served):
    target = _remember(served, 'A target a retired memory names in a note.')
    source = _remember(served, 'A source that is retired with its note unread by the index.')
    annotate_record(served.store, source, content=f'See {target}.',
                    expected_revisions=reviewed_revisions(served.store, source))
    assert _listed(served, {'kind': 'mentions', 'direction': 'in'}) == {target}
    supersede_record(served.store, source, CorrectionRequest(
        reason='No longer needed.', expected_revisions=reviewed_revisions(served.store, source),
    ),
    )
    # Only a current memory's present text links to anything.
    assert _listed(served, {'kind': 'mentions', 'direction': 'in'}) == set()


def test_reasserted_citation_is_pending_until_its_new_binding_is_projected(served):
    cited = _remember(served, 'The guide supports this.', (WS, 'docs/guide.md'))
    path = 'docs/guide.md'
    # New words beside the quote: within the characters stored around it.
    revised = TEXTS[(WS, path)].replace('twice.\n', 'twice.\n\nMore surrounding context.\n')
    with closing(connections.open_db(served.base)) as conn:
        _write(conn, WS, path, revised)
        conn.commit()
    assert _listed(served, {'kind': 'cites', 'status': ['changed']}) == {cited}
    before = served.store.get(cited).citations[0]['edge_id']
    served.store.update_citations(
        cited, citations_revision=citations_revision_for(served.store.get(cited)),
        memory_revision=served.store.observe(cited).memory_revision,
        add=(CitationInput(document_id(WS, path), target_quote=QUOTES[path]),),
        corpus_resolver=lambda reference: document_target(
            reference, revised, scope=WS, path=path,
        ),
    )
    assert served.store.get(cited).citations[0]['edge_id'] == before
    assert _listed(served, {'kind': 'cites', 'status': ['changed']}) == set()
    counts = _call(served.stats, query={'where': {'id_prefix': ['mem_']}, 'reports': ['citations', 'links']}, workspaces='all')['links']['citations']
    assert counts['changed'] == 0 and counts['pending'] == 1
    assert _listed(served, {'kind': 'cites', 'status': ['pending']}) == {cited}


@pytest.mark.parametrize('links', [
    {'kind': 'points_to', 'status': ['gone']},
    {'kind': 'cites', 'direction': 'in', 'status': ['current']},
    {'kind': 'cites', 'status': ['gone'], 'absent': True},
    {'kind': 'cites', 'status': ['unresolved'], 'moved': True},
    {'kind': 'cites', 'moved': False},
    {'type': 'mentions'},
    {'type': 'cites'},
    {'kind': 'cites', 'status': ['stale']},
    {'kind': 'cites', 'status': ['modified']},
    # A status is a list of conditions, any of which may hold.
    {'status': 'gone', 'kind': 'cites'},
])
def test_combinations_without_a_meaning_are_refused(served, links):
    packet = _call(served.browse, query={'where': {'links': [links]}}, workspaces='all')
    assert (packet['ok'], packet['code']) == (False, 'invalid_filter')
    assert packet['error'].startswith('links: ')


def test_incoming_id_mentions_filter_before_paging_and_ignore_stale_source_revisions(served):
    target = _remember(served, 'The referenced installer constraint.')
    source = _remember(served, f'The installer points to {target[:12]}.')
    assert _listed(served, {'kind': 'mentions', 'direction': 'in'}) == {target}
    assert _listed(served, {'kind': 'mentions', 'direction': 'out'}) == {source}
    supersede_record(served.store, source, CorrectionRequest(
        reason='No longer needed.', expected_revisions=reviewed_revisions(served.store, source),
    ),
    )
    # No projection drain: canonical visibility must win over the old derived edge.
    assert _listed(served, {'kind': 'mentions', 'direction': 'in'}) == set()


def test_stats_count_citations_by_status_and_written_links_by_resolution(served, graph):
    packet = _call(served.stats, query={'where': {'id_prefix': ['mem_', 'imp_']}, 'reports': ['citations', 'links']}, workspaces='all')
    assert packet['ok'] and packet['complete'], packet
    links = packet['links']
    assert links['citations'] == {
        'current': 3, 'changed': 0, 'gone': 2, 'unresolved': 0, 'pending': 0, 'moved': 1,
    }
    assert links['written'] == {'held': 1, 'unresolved': 0, 'ambiguous': 0, 'outside': 1}
    narrowed = _call(served.stats, query={'where': {'id_prefix': ['mem_', 'imp_']}, 'reports': ['citations', 'links']}, workspaces=['test'])['links']
    assert narrowed['citations']['unresolved'] == 1 and narrowed['citations']['current'] == 2
    # A passage writes no link, so the guide's link to the notes, which are gone, counts only when the
    # guide is selected as a whole document.
    with_passages = _call(served.stats, workspaces=['test'], query={'reports': ['citations', 'links']})['links']
    assert with_passages == narrowed
    everything = _call(served.stats, workspaces=['test'], query={
        'where': {'id_prefix': ['mem_', 'imp_', 'corp_', 'doc_']}, 'reports': ['citations', 'links']})['links']
    assert everything['written'] == {'held': 1, 'unresolved': 1, 'ambiguous': 0, 'outside': 1}


def test_the_links_report_reads_retired_memories_and_judges_their_citations_as_read(served):
    retired = _remember(served, 'Retiredword: read [the guide](docs/guide.md).', (WS, 'docs/guide.md'))
    supersede_record(served.store, retired, CorrectionRequest(
        reason='No longer needed.', expected_revisions=reviewed_revisions(served.store, retired),
    ))
    # Projecting a retired memory drops its links and citation judgments from the index.
    _project(served, retired)
    where = {'id_prefix': ['mem_'], 'contains': 'Retiredword', 'state': 'all'}
    links = _call(served.stats, query={'where': where, 'reports': ['links']}, workspaces='all')['links']
    assert links['citations']['current'] == 1 and links['citations']['pending'] == 0, links
    assert links['written']['held'] == 1 and links['population'] == 1, links
    # Without the retired memory nothing is left to measure: both reports are left out, not shown as zeros.
    current = _call(served.stats, query={'where': {**where, 'state': 'current'}, 'reports': ['citations', 'links']},
                    workspaces='all')
    assert current['ok'] and current['totals']['records'] == 0
    assert 'links' not in current and 'citations' not in current
    assert [(notice['code'], notice.get('reason')) for notice in current['notices']] == [
        ('reports_empty', 'citations, links')]


def test_the_links_report_reads_text_saved_since_the_index_last_caught_up(served):
    from daecore.memory.annotation_writes import edit_annotation

    memory = _remember(served, 'Latenote: read [the guide](docs/guide.md); a note comes later.')
    annotate_record(served.store, memory, content='Then read [the notes](docs/notes.md).',
                    expected_revisions=reviewed_revisions(served.store, memory))
    query = {'where': {'id_prefix': ['mem_'], 'contains': 'Latenote'}, 'reports': ['links']}
    written = {'held': 2, 'unresolved': 0, 'ambiguous': 0, 'outside': 0}
    # The index holds the body but not the note yet: the body's link comes from the index, the note's from
    # the saved text, and neither twice.
    assert _call(served.stats, query=query, workspaces='all')['links']['written'] == written
    _project(served, memory)
    assert _call(served.stats, query=query, workspaces='all')['links']['written'] == written
    # An edit leaves the index holding the note's earlier revision, which no longer counts.
    note = served.store.get(memory).metadata['annotations'][0]
    edit_annotation(served.store, memory, note_id=note['note_id'], note_revision=note['revision'],
                    content='Then read [the moving note](docs/moving.md).',
                    expected_revisions=reviewed_revisions(served.store, memory))
    assert _call(served.stats, query=query, workspaces='all')['links']['written'] == written


def test_every_report_states_the_records_it_measured(served, monkeypatch):
    from tests._helpers.labels import CONTRACT

    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)
    _remember(served, 'A memory beside the guide passage.')
    packet = _call(served.stats, query={'reports': ['attribution', 'labels', 'citations', 'links']},
                   workspaces=['test'])
    assert packet['ok'] and packet['totals']['records'] == 2, packet
    # The memory and the guide's passage; citations measure owned memory alone.
    assert packet['attribution']['population'] == packet['labels']['population'] == 2
    assert packet['citations']['population'] == 1
    # Links read the memory alone: a passage writes no link.
    assert packet['links']['population'] == 1


def test_a_written_link_two_selected_workspaces_could_mean_counts_as_ambiguous(served):
    _remember(served, 'Twinword: read [the guide](docs/guide.md).')
    with closing(connections.open_db(served.base)) as conn:
        _write(conn, OTHER, 'docs/guide.md', TEXTS[(WS, 'docs/guide.md')])
        conn.commit()
    query = {'where': {'id_prefix': ['mem_'], 'contains': 'Twinword'}, 'reports': ['links']}
    assert _call(served.stats, query=query, workspaces='all')['links']['written'] == {
        'held': 0, 'unresolved': 0, 'ambiguous': 1, 'outside': 0}
    assert _call(served.stats, query=query, workspaces=['test'])['links']['written'] == {
        'held': 1, 'unresolved': 0, 'ambiguous': 0, 'outside': 0}


def test_citation_counts_batch_distinct_target_reads(served):
    from time import monotonic

    from daecore.server.reads.browse_links import citation_counts
    from tests._helpers.serving_index import index_memory_snapshot

    sources = []
    for number in range(32):
        target = _remember(served, f'Independent evidence {number}.')
        sources.append(_remember(served, f'The assertion relying on evidence {number}.', target))
    with closing(connections.open_db(served.base)) as conn, index_memory_snapshot(conn, served.store) as (index, snapshot):
        canonical = snapshot.database._connection()
        statements = []
        canonical.set_trace_callback(statements.append)
        try:
            one = citation_counts(canonical, index, sources[:1], scopes=(WS,), consent={}, roots={},
                                  deadline=monotonic() + 5)
            one_query_count = len(statements)
            statements.clear()
            many = citation_counts(canonical, index, sources, scopes=(WS,), consent={}, roots={},
                                   deadline=monotonic() + 5)
            many_query_count = len(statements)
        finally:
            canonical.set_trace_callback(None)
    assert one['current'] == 1 and sum(one.values()) == 1
    assert many['current'] == 32 and sum(many.values()) == 32
    assert many_query_count <= one_query_count + 2, (one_query_count, many_query_count)


def test_stats_include_local_annotation_links_on_consented_imported_memories(served):
    from daecore.memory.consent import consent_state
    from daecore.sync.consent import grant_install_sources

    source = SimpleNamespace(kind='codex', consent_key='imported:codex', workspace_id=None,
                             path=Path(os.environ['DAECORE_HOME']) / 'native', segment_key='', files=())
    grant_install_sources([source])
    consent = consent_state()
    record = make_record('An imported deployment observation.', origin=Origin.IMPORTED,
                         metadata={'_daecore_source_id': consent[source.consent_key]['source_id']})
    set_exact_record_state(served.store, [record])
    annotate_record(served.store, record.id, content='Read [the guide](docs/guide.md).',
        expected_revisions=reviewed_revisions(served.store, record.id),
    )
    _project(served, record.id, consent=consent)
    assert _listed(served, {'kind': 'points_to'}) == {record.id}
    packet = _call(served.stats, query={'where': {'id_prefix': ['imp_']}, 'reports': ['links']}, workspaces='all')
    assert packet['ok'] and packet['complete']
    assert packet['links']['written']['held'] == 1


def test_a_citation_status_filter_works_once_an_imported_source_is_consented(served, graph):
    from daecore.sync.consent import grant_install_sources

    # Consent gives the eligibility clause its parameters; with none, a wrong count binds nothing.
    grant_install_sources([SimpleNamespace(kind='codex', consent_key='imported:codex', workspace_id=None,
                                           path=Path(os.environ['DAECORE_HOME']) / 'native', segment_key='', files=())])
    assert _listed(served, {'kind': 'cites', 'status': ['gone']}) == {graph.stale, graph.cites_old}
    assert graph.current in _listed(served, {'kind': 'cites', 'status': ['current']})
    assert _listed(served, {'kind': 'cites', 'status': ['unresolved']}, workspaces=['test']) == {graph.other}


def test_link_counts_that_run_out_of_time_leave_every_other_count_exact(served, graph, monkeypatch):
    from daecore.server.reads import browse_links

    exact = _call(served.stats, query={'where': {'id_prefix': ['mem_', 'imp_']}, 'reports': ['citations', 'links']}, workspaces='all')

    def late(*_args, **_kwargs):
        raise browse_links.LinkCountDeadline

    monkeypatch.setattr(browse_links, 'written_link_counts', late)
    packet = _call(served.stats, query={'where': {'id_prefix': ['mem_', 'imp_']}, 'reports': ['citations', 'links']}, workspaces='all')
    assert packet['ok'] and packet['complete'] is True and 'links' not in packet
    assert [notice['code'] for notice in packet['notices']] == ['links_incomplete']
    assert (packet['totals'], packet['citations']) == (exact['totals'], exact['citations'])
    monkeypatch.undo()
    with closing(connections.open_db(served.base)) as conn, pytest.raises(browse_links.LinkCountDeadline):
        browse_links.written_link_counts(conn, memory_ids=[graph.linking], files=[], selected=[WS], imports=(),
                                         roots={}, deadline=0)


def test_a_link_count_deadline_stops_loading_a_large_files_remaining_links(served):
    from daecore.server.reads import browse_links

    loaded = 0

    with closing(connections.open_db(served.base)) as conn:
        _write(conn, WS, 'docs/many.md', '\n'.join(f'[{n}](guide.md)' for n in range(1_000)))
        conn.commit()
        make_row = conn.row_factory

        def counted(cursor, row):
            nonlocal loaded
            if [column[0] for column in cursor.description[:2]] == ['document_id', 'ordinal']:
                loaded += 1
            return make_row(cursor, row) if make_row is not None else row

        conn.row_factory = counted
        with pytest.raises(browse_links.LinkCountDeadline):
            browse_links.written_link_counts(conn, memory_ids=[], files=[(WS, 'docs/many.md')],
                                             selected=[WS], imports=(), roots={}, deadline=1,
                                             clock=lambda: 0 if loaded == 0 else 2)
    assert 0 < loaded <= 256, loaded


def test_a_busy_index_leaves_memory_counts_exact(served, graph, monkeypatch):
    from contextlib import contextmanager

    from daecore.storage.database import ReadPoolRetired

    exact = _call(served.stats, query={'where': {'id_prefix': ['mem_', 'imp_']}, 'reports': ['links']}, workspaces='all')

    @contextmanager
    def busy(**_kwargs):
        raise ReadPoolRetired('every reader is leased')
        yield

    monkeypatch.setattr(serving_context().searcher(allow_build=False), 'read_snapshot', busy)
    packet = _call(served.stats, query={'where': {'id_prefix': ['mem_', 'imp_']}, 'reports': ['links']}, workspaces='all')
    assert packet['ok'] and packet['complete'] is True and 'links' not in packet
    assert [notice['code'] for notice in packet['notices']] == ['links_unavailable']
    assert packet['totals'] == exact['totals']


def test_an_addition_preserves_counts_when_an_optional_link_attachment_conflicts(served, graph, monkeypatch):
    from daecore.memory.canonical.database import CanonicalDatabase

    attach = CanonicalDatabase.attach_query_snapshot
    attempted = []
    filters = {'id_prefix': ['mem_', 'imp_']}
    baseline = _call(served.stats, query={'where': filters}, workspaces='all')

    def changed(reader, conn, **kwargs):
        served.store.remember(f'A newly eligible memory changes the population being counted: {len(attempted)}.')
        attempted.append(True)
        return attach(reader, conn, **kwargs)

    monkeypatch.setattr(CanonicalDatabase, 'attach_query_snapshot', changed)
    packet = _call(served.stats, query={'where': filters, 'reports': ['links']}, workspaces='all')
    assert len(attempted) == 1
    assert packet['ok'] and packet['complete'] and packet['totals'] == baseline['totals']
    assert 'links' not in packet and [notice['code'] for notice in packet['notices']] == ['links_unavailable']
    monkeypatch.setattr(CanonicalDatabase, 'attach_query_snapshot', attach)
    after = _call(served.stats, query={'where': filters}, workspaces='all')
    assert after['totals']['records'] == baseline['totals']['records'] + 1
