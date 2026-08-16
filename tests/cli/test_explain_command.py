from __future__ import annotations

from types import SimpleNamespace


def test_explain_memory_human_output_uses_workspace_id(monkeypatch, capsys):
    from daecore.cli import explain_commands

    payload = {
        "entity": "mem-1",
        "generated_by_activity": "intent-1",
        "responsible_agent": "codex",
        "workspace_id": "ws-project-x",
    }
    monkeypatch.setattr(explain_commands, "_load_config", lambda _args: object())
    monkeypatch.setattr("daecore.memory.store.MemoryStore", lambda _config: object())
    monkeypatch.setattr(
        "daecore.memory.explain.explain_memory_record",
        lambda _store, _query: payload,
    )

    result = explain_commands.cmd_explain_memory(
        SimpleNamespace(query="mem-1", format="human")
    )

    assert result == 0
    assert "workspace_id: ws-project-x" in capsys.readouterr().out
