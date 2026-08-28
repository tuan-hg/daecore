from __future__ import annotations

from types import SimpleNamespace


def test_explain_memory_human_output_uses_workspace_id(monkeypatch, capsys):
    from daecore.cli import explain_commands
    from tests._helpers.evidence_ids import mem_ref

    reference = mem_ref("explained")
    payload = {
        "entity": reference,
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
        SimpleNamespace(query=reference, format="human")
    )

    assert result == 0
    assert "workspace_id: ws-project-x" in capsys.readouterr().out


def test_explain_accepts_imported_memory_as_read_only_provenance(
    monkeypatch, capsys,
):
    from daecore.cli import explain_commands
    from tests._helpers.evidence_ids import imp_ref

    reference = imp_ref("source-owned explanation")
    payload = {
        "entity": reference,
        "generated_by_activity": "native-import",
        "responsible_agent": "claude",
        "workspace_id": None,
    }
    monkeypatch.setattr(explain_commands, "_load_config", lambda _args: object())
    monkeypatch.setattr("daecore.memory.store.MemoryStore", lambda _config: object())
    monkeypatch.setattr(
        "daecore.memory.explain.explain_memory_record",
        lambda _store, _query: payload,
    )

    result = explain_commands.cmd_explain_memory(
        SimpleNamespace(query=reference, format="human")
    )

    assert result == 0
    assert "native-import" in capsys.readouterr().out
