from __future__ import annotations

import io
from types import SimpleNamespace

import pytest

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.usefixtures("canonical_store_authority"),
]


def test_doctor_fix_clears_the_recall_breach_without_a_daemon(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.integrity.breach import BreachWatcher
    from daecore.doctor.repair.session import run_repair_inbox
    from daecore.server.tool_runtime import McpError, mcp_tool_guard
    from daecore.storage.meta_store import open_meta_store

    master_key = b"e" * 32
    store = open_meta_store(tmp_path, master_key)
    try:
        ledger = store.assurance_ledger()
        watcher = BreachWatcher(tmp_path)
        watcher.record_integrity_failure("ledger_hash_mismatch")
        ledger.append(
            AssuranceEventType.BREACH_OPENED,
            {
                "issue_key": "integrity.breach",
                "state": "open",
                "reason_code": "breach_active",
                "evidence_digest": "a" * 64,
            },
            correlation_id="breach-e2e",
        )
        ledger.append(
            AssuranceEventType.FINDING_OPENED,
            {
                "issue_key": "monitoring.repair:global",
                "occurrence_id": "occ-breach-e2e",
                "health_id": "monitoring.repair.health",
                "state": "open",
                "reason_code": "breach_active",
                "evidence_digest": "b" * 64,
            },
            correlation_id="breach-e2e",
        )
    finally:
        store.close()

    @mcp_tool_guard("recall_memory", breach_check=True)
    def guarded_recall() -> str:
        return "recall allowed"

    monkeypatch.setattr("daecore.paths.home", lambda: tmp_path)
    monkeypatch.setattr(
        "daecore.security.sqlcipher_keystore.resolve_key",
        lambda **_kwargs: SimpleNamespace(key=master_key),
    )
    monkeypatch.setattr(
        "daecore.daemon.lifecycle_gate.lifecycle_state_dir",
        lambda: tmp_path / "control",
    )

    with pytest.raises(McpError):
        guarded_recall()

    output = io.StringIO()
    code = run_repair_inbox(
        home_dir=tmp_path,
        assume_yes=True,
        stream=output,
        prompt=lambda *_args, **_kwargs: True,
        worker_available=lambda _home: False,
        sleep=lambda _seconds: None,
    )

    assert code is True
    assert "Running in this command" in output.getvalue()
    assert "verified" in output.getvalue().lower()
    assert BreachWatcher(tmp_path).current_state().active is False
    assert guarded_recall() == "recall allowed"

    reopened = open_meta_store(tmp_path, master_key, allow_provision=False)
    try:
        assert reopened.assurance_ledger().active_breach() is None
        assert any(
            event.event_type is AssuranceEventType.BREACH_ACKNOWLEDGED
            for event in reopened.assurance_ledger().events()
        )
    finally:
        reopened.close()
