from __future__ import annotations


def test_session_continuation_stub_schema():
    from daecore.server.tools.memory import recall_session_continuation

    payload = recall_session_continuation(project_id="project-x", since="2026-05-20T00:00:00Z")

    assert payload["schema_version"] == "1.0"
    assert payload["project_id"] == "project-x"
    assert payload["items"] == []
    assert payload["status"] == "deferred"
