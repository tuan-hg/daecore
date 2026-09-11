from __future__ import annotations

from types import SimpleNamespace

from tests._helpers.evidence_ids import mem_ref
from tests._server_test_helpers import text_of as _text  # noqa: E402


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

    result = inspect_tools.inspect_memory.__wrapped__(reference, ctx=object())

    assert result.structured_content['inspection']['reference'] == reference
    assert _text(result).startswith('Evidence inspection: ' + reference)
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

    result = inspect_tools.inspect_memory.__wrapped__('', ctx=None)

    payload = result.structured_content
    assert payload['invalid_reference'] is True
    assert payload['action'] == 'use an exact reference returned by recall'
    assert result.is_error is True
    assert _text(result).startswith('ERROR: invalid_reference:')
