"""The optional update protocol agrees in package and standalone relay."""
from __future__ import annotations

import json

import pytest

from daecore.relay_support import protocol
from tests.relay._support import load_relay


@pytest.fixture(params=['source', 'bundle'])
def owner(request):
    return protocol if request.param == 'source' else load_relay()


@pytest.mark.parametrize('value', [None, {}, [], True, {'update_frozen_reads': False},
                                 {'update_frozen_reads': True}, {'update_frozen_reads': 1.0},
                                 {'update_frozen_reads': '1'}, {'update_frozen_reads': 2}])
def test_old_and_unknown_peers_do_not_negotiate(owner, value):
    assert owner.supports_update_window(value) is False


def test_an_exact_optional_version_negotiates_without_changing_relay_framing(owner):
    assert owner.supports_update_window({'update_frozen_reads': 1, 'unrelated': True}) is True
    assert owner.RELAY_PROTOCOL_VERSION == protocol.RELAY_PROTOCOL_VERSION
    assert owner.UPDATE_WINDOW_READ_TOOLS == {'recall', 'browse', 'inspect', 'health'}


def test_refusal_is_one_retryable_maintenance_error_with_the_measured_hint(owner):
    from mcp.shared.exceptions import MCPError

    error = owner.update_window_refusal(127)
    assert json.loads(json.dumps(error)) == {
        'code': -32035,
        'message': 'Daecore is updating; retry in about 127 s',
        'data': {
            'code': 'maintenance_active', 'retryable': True, 'action_by': 'agent', 'retry_after_ms': 127_000,
            'action': 'Wait until the update or other maintenance has finished, then retry the identical call.',
            # Not for programs: without it, a relay released with 0.3.18 takes this refusal for a service that is ready.
            'maintenance_active': True,
        },
    }
    assert MCPError(**error).error.data == error['data']


@pytest.mark.parametrize('value', [None, True, False, 0, -1, 1.5, '10', float('inf'), float('nan')])
def test_a_refusal_cannot_invent_or_coerce_a_retry_hint(owner, value):
    with pytest.raises(ValueError):
        owner.update_window_refusal(value)
