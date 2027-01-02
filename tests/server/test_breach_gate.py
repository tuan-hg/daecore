"""Recall refuses active or undecidable integrity breaches through its real guard."""
import pytest
from mcp.shared.exceptions import MCPError

from daecore.assurance.integrity.breach import BreachWatcher
from daecore.server.tool_calls import mcp_tool_guard


@pytest.mark.parametrize('breach,tool,refused', [(True, 'recall', True), (False, 'recall', False), (True, 'health', False)])
def test_integrity_gate_refuses_only_guarded_content(monkeypatch, tmp_path, breach, tool, refused):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    if breach:
        BreachWatcher(tmp_path).record_page_integrity_failure('storage_breach_detected')
    wrapped = mcp_tool_guard(tool, breach_check=tool == 'recall')(lambda: 'evidence')
    if refused:
        with pytest.raises(MCPError) as caught:
            wrapped()
        assert 'breach active' in caught.value.message.lower()
        assert (caught.value.data['code'], caught.value.data['action_by']) == ('breach_active', 'operator')
    else:
        assert wrapped() == 'evidence'


def test_the_breach_refusal_shows_when_it_was_detected_in_local_time(monkeypatch, tmp_path):
    import re
    from datetime import UTC, datetime, timedelta, timezone

    from daecore import time_utils
    from daecore.local_zone import tzinfo_zone

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    BreachWatcher(tmp_path).record_page_integrity_failure('storage_breach_detected')
    # Refused before any tool body runs, so the refusal shows the time itself.
    with pytest.raises(MCPError) as caught:
        mcp_tool_guard('recall', breach_check=True)(lambda: 'evidence')()
    detected = caught.value.data['detected_at']
    assert re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}-05:00', detected), detected
    assert abs(datetime.fromisoformat(detected) - datetime.now(UTC)) < timedelta(minutes=5)


def test_undecidable_breach_check_refuses_with_a_native_mcp_error(monkeypatch):
    def unavailable(*_args):
        raise RuntimeError('integrity observer unavailable')

    monkeypatch.setattr(BreachWatcher, 'assert_recall_allowed', unavailable)
    wrapped = mcp_tool_guard('recall', breach_check=True)(lambda: pytest.fail('unverified evidence was served'))
    with pytest.raises(MCPError) as caught:
        wrapped()
    assert 'undecidable' in caught.value.message.lower()
    assert caught.value.data['code'] == 'breach_gate_undecidable'
    assert caught.value.data['reason'] == 'RuntimeError'


def test_unavailable_integrity_module_preserves_the_structured_refusal(monkeypatch):
    import builtins

    original = builtins.__import__

    def unavailable(name, *args, **kwargs):
        if name == 'daecore.assurance.integrity.breach':
            raise ImportError('integrity module unavailable')
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', unavailable)
    wrapped = mcp_tool_guard('recall', breach_check=True)(lambda: pytest.fail('content was served'))
    with pytest.raises(MCPError) as caught:
        wrapped()
    assert caught.value.data['code'] == 'breach_gate_undecidable'
    assert caught.value.data['reason'] == 'ImportError'


def test_a_paused_call_is_refused_before_any_content_gate_runs(monkeypatch, tmp_path):
    """Content gates run only inside an admitted unit, so a paused call is refused as paused, never as a breach."""
    from contextlib import contextmanager

    from daecore.daemon import quiescence
    from daecore.relay_support import protocol
    from daecore.server.tool_calls import content_access

    check = content_access.check_content_access
    checked = []

    @contextmanager
    def paused(_name):
        yield False

    def recording(tool_name, **gates):
        checked.append(tool_name)
        return check(tool_name, **gates)

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    BreachWatcher(tmp_path).record_page_integrity_failure('storage_breach_detected')
    monkeypatch.setattr(quiescence, 'background_mutation_unit', paused)
    monkeypatch.setattr(content_access, 'check_content_access', recording)
    with pytest.raises(MCPError) as caught:
        mcp_tool_guard('recall', breach_check=True)(lambda: pytest.fail('a paused call ran'))()
    assert caught.value.code == protocol.MCP_TOOL_MAINTENANCE_ERROR_CODE
    assert checked == []
