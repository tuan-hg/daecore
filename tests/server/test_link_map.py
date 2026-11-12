"""Map endpoints, traversal and compact metadata through the served tool."""
from collections import Counter
from contextlib import closing

import pytest

from daecore.documents.identity import document_id, heading_id
from daecore.memory.annotation_writes import annotate_record
from daecore.storage.index.connections import open_db
from tests._helpers.evidence_ids import shown
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.replies import rendered
from tests.server._link_fixture import WS, _project, _remember, _write
from tests.server._link_fixture import graph as graph
from tests.server._link_fixture import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _map(served, root, **options):
    result = served.tools['explore_link'](root=root, workspaces=['test'], **options)
    packet = rendered(result)
    assert not result.is_error, packet
    return packet


def test_file_scope_names_the_exact_cited_section_without_traversing_it(served):
    source = _remember(served, 'The installation requirement.', (WS, 'docs/guide.md'))
    peer = _remember(served, 'The requirement is independently referenced.', source)
    section = heading_id(WS, 'docs/guide.md', ('Guide',), 0)
    packet = _map(served, 'docs/guide.md', direction='in', kinds=['cites'], max_depth=2)
    assert {item['id']: item['depth'] for item in packet['items']} == {
        shown(document_id(WS, 'docs/guide.md')): 0, shown(source): 1, shown(peer): 2,
    }
    assert Counter(tuple(link[:3]) for link in packet['links']) == Counter({
        (shown(source), 'cites', shown(section)): 1, (shown(peer), 'cites', shown(source)): 1,
    })
    # The cited heading is part of the root file, so a reader counts its link as one into the file.
    assert packet['root_parts'] == {shown(section): ['Guide']}
    assert packet['levels'] == [1, 1, 1] and packet['counts'] == {'cites': {'in': 1}}
    inspected = served.tools['inspect'](id=section)
    assert not inspected.is_error and 'Run the installer twice.' in str(rendered(inspected))


def test_a_document_occurrence_has_one_file_writer_in_both_directions(served):
    path = 'docs/scoped.md'
    with closing(open_db(served.base)) as conn:
        _write(conn, WS, path, '# One\n\nRead [notes](notes.md).\n\n# Two\n\nRead [guide](guide.md).\n')
        conn.commit()
    heading = heading_id(WS, path, ('One',), 0)
    source, target = shown(document_id(WS, path)), shown(document_id(WS, 'docs/notes.md'))
    outgoing = _map(served, heading, direction='out', kinds=['points_to'], max_depth=1)
    assert outgoing['links'] == [[source, 'points_to', target]]
    assert {item['id'] for item in outgoing['items']} == {shown(heading), target}
    incoming = _map(served, 'docs/notes.md', direction='in', kinds=['points_to'], max_depth=1)
    assert [link for link in incoming['links'] if link[0] == source] == outgoing['links']


def test_identical_written_links_share_one_row_that_counts_them(served):
    path = 'docs/repeated.md'
    with closing(open_db(served.base)) as conn:
        _write(conn, WS, path, '# Steps\n\nRead [notes](notes.md), then [notes](notes.md) again.\n\n'
                               'Last, read [notes](notes.md).\n')
        conn.commit()
    source, target = shown(document_id(WS, path)), shown(document_id(WS, 'docs/notes.md'))
    packet = _map(served, path, direction='out', kinds=['points_to'], max_depth=1)
    # Three occurrences that look the same in the map are one row, with their count.
    assert packet['links'] == [[source, 'points_to', target, {'occurrences': 3}]]
    assert packet['counts'] == {'points_to': {'out': 3}}


def test_a_visible_retired_citation_target_is_both_a_link_and_a_problem(served, graph):
    packet = _map(served, graph.cites_old, direction='out', kinds=['cites'], max_depth=1)
    assert {item['id'] for item in packet['items']} == {shown(graph.cites_old), shown(graph.old)}
    assert packet['links'] == [[shown(graph.cites_old), 'cites', shown(graph.old), {'status': 'gone'}]]
    problem, = packet['attention']
    assert problem['status'] == 'gone' and problem['repair']['tool'] == 'update_citations'
    assert packet['counts'] == {'cites': {'out': 1}} and packet['complete'] is True


def test_compact_items_keep_note_counts_without_loading_note_previews(served):
    source = _remember(served, 'Useful context. ' * 100)
    annotate_record(served.store, source, content='Annotation words belong in inspection.',
                    expected_revisions=reviewed_revisions(served.store, source))
    _project(served, source)
    compact = _map(served, source, kinds=[])
    longer = _map(served, source, kinds=[], include=['excerpts'])
    item, = compact['items']
    assert 100 <= len(item['content']) <= 128 and item['shortened'] is True
    assert item['annotations'] == {'total': 1}
    assert not {'kind', 'via', 'links', 'memory_revision', 'correction', 'support'} & item.keys()
    assert 'Annotation words' not in str(compact)
    assert len(longer['items'][0]['content']) > len(item['content'])
    assert compact['links'] == [] and compact['counts'] == {} and compact['complete'] is True


def test_default_depth_follows_two_steps_without_adding_outline_links(served):
    source = _remember(served, 'Read [the guide](docs/guide.md).')
    packet = _map(served, source, direction='out')
    assert {item['id']: item['depth'] for item in packet['items']} == {
        shown(source): 0, shown(document_id(WS, 'docs/guide.md')): 1, shown(document_id(WS, 'docs/notes.md')): 2,
    }
    assert {edge[1] for edge in packet['links']} == {'points_to'}


def test_an_already_named_citation_can_later_reach_its_exact_section(served):
    source = _remember(served, 'The installation requirement.', (WS, 'docs/guide.md'))
    section = shown(heading_id(WS, 'docs/guide.md', ('Guide',), 0))
    shallow = _map(served, 'docs/guide.md', direction='both', kinds=['cites'], max_depth=1)
    deeper = _map(served, 'docs/guide.md', direction='both', kinds=['cites'], max_depth=2)
    assert section not in {item['id'] for item in shallow['items']}
    assert {item['id']: item['depth'] for item in deeper['items']} == {
        shown(document_id(WS, 'docs/guide.md')): 0, shown(source): 1, section: 2,
    }
    assert deeper['links'] == shallow['links'] and len(deeper['links']) == 1
    assert deeper['levels'] == [1, 1, 1]


def test_a_named_file_writer_can_be_reached_later_without_repeating_its_link(served):
    heading = heading_id(WS, 'docs/guide.md', ('Guide',), 0)
    source, target = shown(document_id(WS, 'docs/guide.md')), shown(document_id(WS, 'docs/notes.md'))
    packet = _map(served, heading, direction='both', kinds=['points_to'], max_depth=2)
    assert {item['id']: item['depth'] for item in packet['items']} == {shown(heading): 0, target: 1, source: 2}
    assert packet['links'] == [[source, 'points_to', target]]
    inspected = rendered(served.tools['inspect'](id=heading, links=True, workspaces=['test']))
    assert [(link['kind'], link['direction'], link['item']) for link in inspected['inspection']['links']['items']] == [
        ('points_to', 'out', target),
    ]


def test_a_self_reference_is_emitted_once_and_counts_both_root_directions(served):
    source = _remember(served, 'A self-referenced account.')
    annotate_record(served.store, source, content=f'This note refers to {source}.',
                    expected_revisions=reviewed_revisions(served.store, source))
    _project(served, source)
    packet = _map(served, source, kinds=['mentions'])
    assert packet['links'] == [[shown(source), 'mentions', shown(source)]]
    assert packet['counts'] == {'mentions': {'out': 1, 'in': 1}}
    assert packet['levels'] == [1] and packet['outcome'] == 'served'
