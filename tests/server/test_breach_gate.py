"""Recall refuses active or undecidable integrity breaches through its real guard."""
import pytest
from mcp.shared.exceptions import MCPError

from daecore.assurance.integrity.breach import BreachWatcher
from daecore.server.tool_runtime import mcp_tool_guard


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
        assert caught.value.data['breach_active'] is True
    else:
        assert wrapped() == 'evidence'


def test_undecidable_breach_check_refuses_with_a_native_mcp_error(monkeypatch):
    def unavailable(*_args):
        raise RuntimeError('integrity observer unavailable')

    monkeypatch.setattr(BreachWatcher, 'assert_recall_allowed', unavailable)
    wrapped = mcp_tool_guard('recall', breach_check=True)(lambda: pytest.fail('unverified evidence was served'))
    with pytest.raises(MCPError) as caught:
        wrapped()
    assert 'undecidable' in caught.value.message.lower()
    assert caught.value.data['breach_gate_undecidable'] is True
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
    assert caught.value.data['breach_gate_undecidable'] is True
    assert caught.value.data['reason'] == 'ImportError'
