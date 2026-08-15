"""MCP launcher continuity episodes survive reconnect boundaries."""
from tests.server.mcp_launcher_test_support import load_launcher


def _capture_events(monkeypatch, launcher):
    events = []
    monkeypatch.setattr(
        launcher,
        "_record_proxy_continuity_event",
        lambda kind, **fields: events.append((kind, fields)),
    )
    return events


def test_proxy_continuity_reuses_one_episode_until_recovery(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    events = _capture_events(monkeypatch, launcher)
    monkeypatch.setattr(launcher, "_active_maintenance_correlation_id", lambda: None)
    state = launcher._RelayState()

    launcher._record_proxy_continuity_close(state, "proxy_failed")
    episode_id = state.continuity_id
    launcher._record_proxy_continuity_close(state, "daemon_unreachable")
    launcher._mark_proxy_continuity_recovered(state)

    assert episode_id is not None
    assert [kind for kind, _fields in events] == ["outage", "outage", "recovered"]
    assert {fields["correlation_id"] for _kind, fields in events} == {episode_id}
    assert state.continuity_id is None


def test_proxy_continuity_correlates_planned_close_and_host_detach(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    events = _capture_events(monkeypatch, launcher)
    monkeypatch.setattr(
        launcher,
        "_active_maintenance_correlation_id",
        lambda: "maintenance-1",
    )
    state = launcher._RelayState()

    launcher._record_proxy_continuity_close(state, "daemon_closed")
    episode_id = state.continuity_id
    launcher._record_proxy_continuity_close(state, "stdio_closed")

    assert events == [
        (
            "planned",
            {
                "correlation_id": episode_id,
                "maintenance_correlation_id": "maintenance-1",
                "reason": "daemon_closed",
            },
        ),
        ("detached", {"correlation_id": episode_id}),
    ]
    assert state.continuity_id is None
