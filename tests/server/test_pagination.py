"""Shared signing binds tool scope, rejects tampering, and names retired processes."""
import base64
import json

import pytest

from daecore.server.reads.pagination import PageError, decode_cursor, encode_cursor


def test_cursor_scope_is_bound_to_the_read_tool():
    at = '2026-01-01T00:00:00.000000Z'
    after = [at, 'mem_' + 'a' * 64]
    kinds = ('explore_link', 'recent_context', 'browse')
    for kind in kinds:
        token = encode_cursor('request', 'state', after, kind=kind, now=at if kind == 'browse' else None)
        assert decode_cursor(token, kind=kind, frozen_time=kind == 'browse')['after'] == after
        for other in set(kinds) - {kind}:
            with pytest.raises(PageError) as error:
                decode_cursor(token, kind=other, frozen_time=other == 'browse')
            assert error.value.code == 'invalid_cursor'


def test_cursor_from_another_process_requires_a_fresh_read(monkeypatch):
    at = '2026-01-01T00:00:00.000000Z'
    token = encode_cursor('request', 'state', [at, 'memory'], kind='recent_context')
    monkeypatch.setattr('daecore.server.reads.pagination._KEY', b'other process key')
    with pytest.raises(PageError, match='restart without a cursor') as error:
        decode_cursor(token, kind='recent_context')
    assert error.value.code == 'cursor_stale'


@pytest.mark.parametrize('field,value', [('state', 'forged'), ('after', ['forged', 'position'])])
def test_current_process_cursors_still_reject_tampering(field, value):
    at = '2026-01-01T00:00:00.000000Z'
    token = encode_cursor('request', 'state', [at, 'memory'], kind='recent_context')
    raw = base64.urlsafe_b64decode(token + '=' * (-len(token) % 4))
    payload = json.loads(raw[32:])
    payload[field] = value
    forged = base64.urlsafe_b64encode(raw[:32] + json.dumps(payload).encode()).decode().rstrip('=')
    with pytest.raises(PageError) as refused:
        decode_cursor(forged, kind='recent_context')
    assert refused.value.code == 'invalid_cursor'
