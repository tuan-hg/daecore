"""Served field paths share vocabulary without rewriting retained evidence."""
from __future__ import annotations

import pytest

from daecore.documents.identity import document_id
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from tests._helpers.evidence_ids import shown
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.replies import rendered
from tests.server._link_fixture import WS, _remember
from tests.server._link_fixture import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _read(served, tool, **arguments):
    # A workspace selection applies to the reads that take one; inspect takes it with links only.
    takes = tool != 'recent_context' and (tool != 'inspect' or arguments.get('links'))
    scope = {'workspaces': 'all'} if takes else {}
    result = served.tools[tool](**scope, **arguments)
    packet = rendered(result)
    assert not result.is_error, packet
    return packet


def test_retired_state_and_correction_actions_are_public_while_events_stay_stored(served):
    prior = _remember(served, 'The earlier account.')
    winner = _remember(served, 'The replacement account.')
    supersede_record(served.store, prior, CorrectionRequest(
        reason='The evidence changed.', expected_revisions=reviewed_revisions(served.store, [prior, winner]),
    ), replacement=Replacement(served.store.get(winner)))
    inspected = _read(served, 'inspect', id=prior)
    assert inspected['state'] == 'retired' and 'current' not in inspected
    assert inspected['correction']['current_id'] == shown(winner)
    listed = _read(served, 'browse', query={'where': {'state': 'retired'}})
    assert listed['items'][0]['state'] == 'retired'
    walked = _read(served, 'explore_link', root=winner, direction='out')
    older = next(item for item in walked['items'] if item['id'] == shown(prior))
    assert older['state'] == 'retired' and 'retired' not in older and 'current' not in older
    edge, = walked['links']
    assert edge == [shown(winner), 'replaces', shown(prior)]
    recent = _read(served, 'recent_context')
    assert any(item.get('activity_kind') == 'replaced' for item in recent['items'])
    counts = _read(served, 'fetch_stats', query={'where': {'state': 'all'}, 'group': ['contributor_action']})
    assert any(item['key']['contributor_action'] == 'corrected' for item in counts['groups']['buckets'])
    assert served.store.database._connection().execute(
        "SELECT COUNT(*) FROM events WHERE event_type='superseded' AND record_id=?", (prior,),
    ).fetchone()[0] == 1


def test_written_forms_keep_their_kinds_in_walks_inspection_and_filters(served):
    pointed = document_id(WS, 'docs/guide.md')
    mentioned = _remember(served, 'The mentioned target.')
    source = _remember(served, f'Read [the guide](docs/guide.md); this also names {mentioned}.')
    walked = _read(served, 'explore_link', root=source, direction='out', max_depth=1)
    links = {(edge[1], edge[2]) for edge in walked['links']}
    assert links == {('points_to', shown(pointed)), ('mentions', shown(mentioned))}
    inspected = _read(served, 'inspect', id=source, links=True)
    assert {row['kind'] for row in inspected['items']} == {'points_to', 'mentions'}
    for kind in ('points_to', 'mentions'):
        listed = _read(served, 'browse', query={'where': {'links': [{'kind': kind, 'direction': 'out'}]}})
        assert {item['id'] for item in listed['items']} == {shown(source)}
