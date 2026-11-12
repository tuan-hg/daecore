"""A browse page fits its reply bound by delivering fewer matches, never by losing one."""
from __future__ import annotations

import json

import pytest

from daecore.server.packets import (
    BROWSE_BUDGET_BYTES,
    browse_packet,
    fitted_browse_packet,
    reply_body,
)
from daecore.server.rendering import ReplyView
from tests._helpers.evidence_ids import mem_ref, shown

_FULL_TEXT = ReplyView(include=frozenset({'full_text'}))


def _page(bodies, **item):
    """Reads out a page's first ``count`` matches as the engine's projection does.

    The cursor names the delivered prefix, so a test sees where the next page starts.
    """
    ids = [mem_ref(f'match-{index}') for index in range(len(bodies))]

    def project(count):
        return {
            'items': [{'id': ids[index], 'recorded_at': '2026-10-07', 'time_basis': 'recorded', 'roles': None,
                       'content': bodies[index][:240], **item} for index in range(count)],
            'full_text': [{'id': ids[index], 'content': bodies[index]} for index in range(count)],
            'cursor': f'after-{count}' if count < len(bodies) else None, 'order': 'newest_first',
        }
    return project, ids


def _reply_bytes(packet, view) -> int:
    return len(reply_body({**packet, 'duration_ms': 0}, view).encode('utf-8'))


def test_whole_bodies_that_overflow_the_page_move_to_the_next_page():
    bodies = [f'body {index} ' + 'w' * 3_000 for index in range(20)]
    project, ids = _page(bodies)

    packet = fitted_browse_packet(project, len(bodies), duration_ms=0, view=_FULL_TEXT)

    delivered = packet['count']
    assert 1 < delivered < len(bodies) and packet['cursor'] == f'after-{delivered}'
    assert _reply_bytes(packet, _FULL_TEXT) <= BROWSE_BUDGET_BYTES
    larger = browse_packet(project(delivered + 1), duration_ms=0, view=_FULL_TEXT)
    assert larger['code'] == 'response_limit', 'the page holds as many whole bodies as fit'
    reply = json.loads(reply_body(packet, _FULL_TEXT))
    assert [row['id'] for row in reply['full_text']] == [shown(identity) for identity in ids[:delivered]]
    assert [row['content'] for row in reply['full_text']] == bodies[:delivered]
    assert not any('content' in item or 'shortened' in item for item in reply['items']), (
        'whole bodies replace the previews of them')


@pytest.mark.parametrize('unit', ['ascii text ', '"quoted"\\path\t', '\u5f15\u7528\u306e\u4f4d\u7f6e '])
def test_a_body_too_large_for_a_page_of_its_own_is_shortened_with_its_length(unit):
    body = unit * 8_000
    project, ids = _page([body, 'the next match'])

    packet = fitted_browse_packet(project, 2, duration_ms=0, view=_FULL_TEXT)

    assert packet['ok'] and packet['count'] == 1 and packet['cursor'] == 'after-1'
    # Measured in bytes, escapes included, and filled up to the timing reserve.
    assert BROWSE_BUDGET_BYTES - 64 < _reply_bytes(packet, _FULL_TEXT) <= BROWSE_BUDGET_BYTES
    (row,) = json.loads(reply_body(packet, _FULL_TEXT))['full_text']
    assert row['id'] == shown(ids[0]) and row['shortened'] is True and row['original_chars'] == len(body)
    assert body.startswith(row['content'])


def test_automatic_whole_bodies_preserve_membership_and_disclose_remaining_text():
    bodies = [f'body {index} ' + 'w' * 3_000 for index in range(20)]
    project, _ids = _page(bodies)

    packet = fitted_browse_packet(project, len(bodies), duration_ms=0, view=ReplyView())

    reply = json.loads(reply_body(packet, ReplyView()))
    assert packet['count'] == 20 and reply['more'] == ['full_text'] and 'full_text' not in reply
    assert all(item['content'] in (body[:240], body) for item, body in zip(reply['items'], bodies, strict=True))
    whole = [item['content'] == body for item, body in zip(reply['items'], bodies, strict=True)]
    assert any(whole) and not all(whole)
    assert _reply_bytes(packet, ReplyView()) <= BROWSE_BUDGET_BYTES


def test_a_page_without_matches_keeps_its_cursor_and_never_reads_as_empty():
    project, _ids = _page(['unread'])

    packet = fitted_browse_packet(lambda count: {**project(count), 'cursor': 'after-scan'}, 0,
                                  duration_ms=0, view=_FULL_TEXT)

    # An agent that stops at "empty" would miss the matches the cursor still reaches.
    assert packet['ok'] and packet['outcome'] == 'served' and packet['count'] == 0
    assert packet['cursor'] == 'after-scan'


def test_metadata_that_cannot_fit_beside_one_match_is_refused_not_dropped():
    project, _ids = _page(['short body', 'another'], source_path='\\segment' * 3_000)

    packet = fitted_browse_packet(project, 2, duration_ms=0, view=_FULL_TEXT)

    assert not packet['ok'] and packet['code'] == 'response_limit' and packet['cursor'] is None


def test_full_text_shortening_ends_on_words_without_relaxing_the_byte_bound(monkeypatch):
    body = 'longwordxx,' * 8_000
    project, _ids = _page([body])
    for budget in (900, 905, 910):
        monkeypatch.setattr('daecore.server.packet_contracts.BROWSE_BUDGET_BYTES', budget)
        packet = fitted_browse_packet(project, 1, duration_ms=0, view=_FULL_TEXT)
        assert packet['ok'] and _reply_bytes(packet, _FULL_TEXT) <= budget
        (row,) = json.loads(reply_body(packet, _FULL_TEXT))['full_text']
        assert body.startswith(row['content']) and row['content'].rstrip(',').endswith('longwordxx')
        assert row['shortened'] is True and row['original_chars'] == len(body)
