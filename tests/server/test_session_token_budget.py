from __future__ import annotations


def test_session_token_budget_payload_shape():
    from daecore.server.budget import session_token_budget

    payload = session_token_budget(session_id="sess-1", context_window_tokens=1000, estimated_used_tokens=250)

    assert payload["session_id"] == "sess-1"
    assert payload["estimated_remaining_tokens"] == 750
    assert payload["suggested_max_results"] >= 1
    assert "rationale" in payload
