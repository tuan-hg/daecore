from __future__ import annotations

import json
import time
from types import SimpleNamespace

from tests._helpers.evidence_ids import mem_ref


def test_inspect_memory_records_the_read_and_requester(monkeypatch) -> None:
    import daecore.server as server
    from daecore.server.search import service
    from daecore.server.tools import inspect as inspect_tools

    reference = mem_ref('inspection audit')
    events = []
    monkeypatch.setattr(
        server,
        '_extract_agent_attribution',
        lambda _ctx: ('codex', 'session'),
    )
    monkeypatch.setattr(
        service,
        'execute_inspection',
        lambda _request: SimpleNamespace(
            response=SimpleNamespace(inspection={'reference': reference}),
        ),
    )
    monkeypatch.setattr(
        'daecore.observability.event_log.append_mcp_event',
        lambda *args, **kwargs: events.append((args, kwargs)),
    )

    result = inspect_tools.inspect_memory.__wrapped__(reference, ctx=object()).serialize(time.perf_counter())

    assert json.loads(result.content[0].text)['reference'] == reference
    assert len(result.content) == 1 and result.structured_content is None
    assert events[0][0] == ('read_audit', 'info')
    assert events[0][1]['tool'] == 'inspect_memory'
    assert events[0][1]['records_read'] == 1
    assert events[0][1]['requester'] == 'codex'


def test_inspect_memory_returns_a_bounded_invalid_reference_result(monkeypatch) -> None:
    import daecore.server as server
    from daecore.server.search import service
    from daecore.server.tools import inspect as inspect_tools

    monkeypatch.setattr(
        server,
        '_extract_agent_attribution',
        lambda _ctx: (None, None),
    )
    monkeypatch.setattr(
        service,
        'execute_inspection',
        lambda _request: (_ for _ in ()).throw(
            AssertionError('invalid input must not execute inspection'),
        ),
    )
    monkeypatch.setattr(
        'daecore.observability.event_log.append_mcp_event',
        lambda *_args, **_kwargs: True,
    )

    result = inspect_tools.inspect_memory.__wrapped__('', ctx=None).serialize(time.perf_counter())

    payload = json.loads(result.content[0].text)
    assert payload['code'] == 'invalid_reference'
    assert payload['action'] == 'use an exact reference returned by recall'
    assert result.is_error is True
    assert payload['outcome'] == 'invalid' and payload['error']
