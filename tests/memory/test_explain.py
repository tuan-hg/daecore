from __future__ import annotations

from types import SimpleNamespace


def test_explain_memory_record_returns_prov_payload(tmp_path):
    from daecore.memory.explain import explain_memory_record
    from daecore.memory.store import MemoryStore

    config = SimpleNamespace(memory_root=tmp_path / "memory", repo_root=tmp_path)
    store = MemoryStore(config)
    record = store.remember(
        "Use idempotency keys for provider retries.",
        producer_id="codex",
        workspace_id="ws-project-x",
        metadata={
            "session_id": "sess-1",
            "write_intent_id": "intent-1",
        },
        evidence={"source_path": "docs/runbook.md"},
    ).record

    payload = explain_memory_record(store, record.id)

    assert payload["entity"] == record.id
    assert payload["schema_version"] == "3.0"
    assert payload["generated_by_activity"] == "intent-1"
    assert payload["responsible_agent"] == "codex"
    assert payload["session_id"] == "sess-1"
    assert payload["workspace_id"] == "ws-project-x"
    assert payload["origin"] == "authored"
    assert payload["origin_subtype"] == "codex"
    assert payload["standing"] == "provisional"
    assert payload["governance"] == "owned"
    assert payload["used_entities"] == ["docs/runbook.md"]


def test_explain_memory_record_walks_supersession(tmp_path):
    from daecore.memory.explain import explain_memory_record
    from daecore.memory.store import MemoryStore
    from tests._helpers.memory_state import set_exact_record_state

    config = SimpleNamespace(memory_root=tmp_path / "memory", repo_root=tmp_path)
    store = MemoryStore(config)
    old = store.remember("Old guidance", producer_id="operator").record
    new = store.remember("New guidance", producer_id="operator").record
    old.superseded_by = new.id
    old.superseded_at = new.created_at
    set_exact_record_state(store, [old])
    payload = explain_memory_record(store, old.id)

    assert payload["superseded_by"] == new.id
