"""Relay reconnect loop — daemon swaps must not kill the host's MCP session."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import anyio
import pytest
from mcp.shared.message import SessionMessage
from mcp.types import (
    JSONRPCNotification,
    JSONRPCRequest,
    JSONRPCResponse,
)

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "src" / "daecore" / "scripts" / "mcp_launcher.py"


def load_launcher(monkeypatch, tmp_path):
    import importlib.util
    import os

    old_cwd = Path.cwd()
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    spec = importlib.util.spec_from_file_location("mcp_launcher_reconnect_test", LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    try:
        spec.loader.exec_module(module)
    finally:
        os.chdir(old_cwd)
    return module


def _request(request_id, method="tools/call", name="recall_mechanism"):
    params = {"name": name, "arguments": {}} if method == "tools/call" else {}
    return SessionMessage(message=JSONRPCRequest(
        jsonrpc="2.0", id=request_id, method=method, params=params,
    ))


def _response(request_id):
    return SessionMessage(message=JSONRPCResponse(
        jsonrpc="2.0", id=request_id, result={},
    ))


def _notification(method):
    return SessionMessage(message=JSONRPCNotification(
        jsonrpc="2.0", method=method,
    ))


class TestRelayState:
    def test_pending_tracks_requests_until_delivered(self, monkeypatch, tmp_path):
        launcher = load_launcher(monkeypatch, tmp_path)
        state = launcher._RelayState()
        state.observe_downstream(_request(7))
        assert 7 in state.pending
        response = _response(7)
        assert state.should_forward_upstream(response) is True
        # The request settles only AFTER delivery to the host — a teardown
        # between forward-check and send must keep it replayable.
        assert 7 in state.pending
        state.mark_delivered(response)
        assert 7 not in state.pending

    def test_initialize_and_initialized_are_captured(self, monkeypatch, tmp_path):
        launcher = load_launcher(monkeypatch, tmp_path)
        state = launcher._RelayState()
        init = _request(0, method="initialize")
        state.observe_downstream(init)
        state.observe_downstream(_notification("notifications/initialized"))
        assert state.initialize_request is init
        assert state.initialized_notification is not None

    def test_synthetic_replay_responses_are_swallowed(self, monkeypatch, tmp_path):
        launcher = load_launcher(monkeypatch, tmp_path)
        state = launcher._RelayState()
        state.synthetic_ids.add("daecore-relay-reinit-abc")
        assert state.should_forward_upstream(_response("daecore-relay-reinit-abc")) is False
        assert not state.synthetic_ids

    def test_every_tools_call_is_replay_unsafe(self, monkeypatch, tmp_path):
        # Fail-closed: recalls are NOT pure reads (retrieval activates the
        # returned memory records, writing RECALLED lifecycle events), so no
        # tools/call may be replayed after a swap. Only protocol-level
        # requests replay.
        launcher = load_launcher(monkeypatch, tmp_path)
        assert not launcher._RelayState.is_replay_safe(_request(1, name="remember"))
        assert not launcher._RelayState.is_replay_safe(_request(2, name="recall_risks"))
        assert not launcher._RelayState.is_replay_safe(_request(3, name="brief"))
        assert not launcher._RelayState.is_replay_safe(_request(4, name="recall_memory"))
        assert launcher._RelayState.is_replay_safe(_request(5, method="tools/list", name=""))
        assert launcher._RelayState.is_replay_safe(_request(6, method="ping", name=""))

    def test_split_pending_excludes_the_captured_initialize(self, monkeypatch, tmp_path):
        launcher = load_launcher(monkeypatch, tmp_path)
        state = launcher._RelayState()
        state.observe_downstream(_request(0, method="initialize"))
        state.observe_downstream(_request(1, method="tools/list", name=""))
        state.observe_downstream(_request(2, name="recall_mechanism"))
        replayable, fail_back = state.split_pending()
        assert [m.message.id for m in replayable] == [1]
        assert [m.message.id for m in fail_back] == [2]


class TestResumeAfterReconnect:
    def test_tools_calls_fail_soft_protocol_requests_replay_and_list_changed_emitted(
        self, monkeypatch, tmp_path,
    ):
        launcher = load_launcher(monkeypatch, tmp_path)
        state = launcher._RelayState()
        state.observe_downstream(_request(0, method="initialize"))
        state.mark_delivered(_response(0))  # handshake completed normally
        state.observe_downstream(_request(1, method="tools/list", name=""))
        state.observe_downstream(_request(2, name="recall_mechanism"))
        state.observe_downstream(_request(3, name="remember"))

        async def _drive():
            up_write, up_recv = anyio.create_memory_object_stream(16)
            down_write, down_recv = anyio.create_memory_object_stream(16)
            await launcher._resume_after_reconnect(state, up_write, down_write, None)
            up_write.close()
            down_write.close()
            upstream = [m async for m in up_recv]
            downstream = [m async for m in down_recv]
            return upstream, downstream

        upstream, downstream = anyio.run(_drive)

        # Only the protocol request was replayed, under its ORIGINAL id.
        assert [m.message.id for m in upstream] == [1]
        # BOTH tools/call requests failed back — the recall may have already
        # activated memory records; replaying it would double-count lifecycle
        # evidence. The tool-list nudge follows.
        roots = [m.message for m in downstream]
        failed_ids = {getattr(r, "id", None) for r in roots[:2]}
        assert failed_ids == {2, 3}
        assert all("unconfirmed -- retry it" in r.error.message for r in roots[:2])
        assert getattr(roots[2], "method", None) == "notifications/tools/list_changed"
        assert 2 not in state.pending and 3 not in state.pending

    def test_fail_back_names_the_disable_fence_when_sentinel_present(
        self, monkeypatch, tmp_path,
    ):
        launcher = load_launcher(monkeypatch, tmp_path)
        monkeypatch.setattr(launcher, "_lifecycle_state", lambda: "disabled")
        state = launcher._RelayState()
        state.observe_downstream(_request(0, method="initialize"))
        state.mark_delivered(_response(0))
        state.observe_downstream(_request(2, name="recall_history"))

        async def _drive():
            up_write, _up_recv = anyio.create_memory_object_stream(16)
            down_write, down_recv = anyio.create_memory_object_stream(16)
            await launcher._resume_after_reconnect(
                state, up_write, down_write, None,
            )
            up_write.close()
            down_write.close()
            return [message async for message in down_recv]

        downstream = anyio.run(_drive)

        error = downstream[0].message
        assert error.id == 2
        assert "daecore enable" in error.error.message
        assert "retry it" not in error.error.message

    def test_unanswered_initialize_is_answered_from_the_replay_response(
        self, monkeypatch, tmp_path,
    ):
        launcher = load_launcher(monkeypatch, tmp_path)
        state = launcher._RelayState()
        state.observe_downstream(_request(0, method="initialize"))  # never answered
        init_response = _response("daecore-relay-reinit-x")

        async def _drive():
            up_write, _up_recv = anyio.create_memory_object_stream(16)
            down_write, down_recv = anyio.create_memory_object_stream(16)
            await launcher._resume_after_reconnect(
                state, up_write, down_write, init_response,
            )
            down_write.close()
            return [m async for m in down_recv]

        downstream = anyio.run(_drive)
        # First downstream frame answers the host's ORIGINAL initialize id.
        assert downstream[0].message.id == 0
        assert 0 not in state.pending


class TestResilientLoop:
    def _fake_stdio(self, monkeypatch, launcher):
        def fake_stdio_server():
            _in_send, down_read = anyio.create_memory_object_stream(0)
            down_write, _out_recv = anyio.create_memory_object_stream(8)

            class _CM:
                async def __aenter__(self):
                    return (down_read, down_write)

                async def __aexit__(self, *exc):
                    return False

            return _CM()

        mcp_mod = sys.modules.get("mcp") or types.ModuleType("mcp")
        monkeypatch.setattr(mcp_mod, "__path__", [], raising=False)
        server_mod = sys.modules.get("mcp.server") or types.ModuleType("mcp.server")
        monkeypatch.setattr(server_mod, "__path__", [], raising=False)
        stdio_mod = types.ModuleType("mcp.server.stdio")
        stdio_mod.stdio_server = fake_stdio_server
        monkeypatch.setitem(sys.modules, "mcp", mcp_mod)
        monkeypatch.setitem(sys.modules, "mcp.server", server_mod)
        monkeypatch.setitem(sys.modules, "mcp.server.stdio", stdio_mod)

    def test_stdio_closed_is_terminal_no_reconnect(self, monkeypatch, tmp_path):
        launcher = load_launcher(monkeypatch, tmp_path)
        self._fake_stdio(monkeypatch, launcher)
        ensures = []
        monkeypatch.setattr(
            launcher, "_ensure_daemon_for_reconnect",
            lambda *a: ensures.append(a) or True,
        )

        async def fake_session(url, down_read, down_write, state):
            return "stdio_closed", 0.0

        monkeypatch.setattr(launcher, "_run_proxy_session", fake_session)
        anyio.run(launcher._run_proxy_resilient, "http://127.0.0.1:7424/mcp", False)
        assert ensures == []

    def test_recovers_after_transient_failures(self, monkeypatch, tmp_path):
        launcher = load_launcher(monkeypatch, tmp_path)
        self._fake_stdio(monkeypatch, launcher)
        monkeypatch.setenv("DAECORE_PROXY_RECONNECT_WINDOW_SEC", "20")
        ensures = []
        monkeypatch.setattr(
            launcher, "_ensure_daemon_for_reconnect",
            lambda *a: ensures.append(a) or True,
        )
        reasons = iter(["proxy_failed", "daemon_unreachable", "stdio_closed"])

        async def fake_session(url, down_read, down_write, state):
            return next(reasons), 0.0

        monkeypatch.setattr(launcher, "_run_proxy_session", fake_session)
        anyio.run(launcher._run_proxy_resilient, "http://127.0.0.1:7424/mcp", False)
        assert len(ensures) == 2  # one recovery per failed session

    def test_window_bounds_a_daemon_that_never_comes_back(self, monkeypatch, tmp_path):
        launcher = load_launcher(monkeypatch, tmp_path)
        self._fake_stdio(monkeypatch, launcher)
        monkeypatch.setenv("DAECORE_PROXY_RECONNECT_WINDOW_SEC", "0.4")
        monkeypatch.setattr(
            launcher, "_ensure_daemon_for_reconnect", lambda *a: False,
        )

        async def fake_session(url, down_read, down_write, state):
            return "proxy_failed", 0.0

        monkeypatch.setattr(launcher, "_run_proxy_session", fake_session)
        with pytest.raises(RuntimeError, match="giving up"):
            anyio.run(launcher._run_proxy_resilient, "http://127.0.0.1:7424/mcp", False)

    def test_update_in_progress_extends_the_reconnect_window(self, monkeypatch, tmp_path):
        # During `daecore update` the daemon is intentionally down until the
        # install finishes; the relay must wait out the extended window instead
        # of giving up at the short normal window and forcing the host to /mcp.
        launcher = load_launcher(monkeypatch, tmp_path)
        self._fake_stdio(monkeypatch, launcher)
        monkeypatch.setenv("DAECORE_PROXY_RECONNECT_WINDOW_SEC", "0.1")
        monkeypatch.setattr(launcher, "_UPDATE_RECONNECT_WINDOW_SEC", 1.0)
        monkeypatch.setattr(launcher, "_update_in_progress", lambda: True)
        monkeypatch.setattr(launcher, "_ensure_daemon_for_reconnect", lambda *a: False)

        async def fake_session(url, down_read, down_write, state):
            return "proxy_failed", 0.0

        monkeypatch.setattr(launcher, "_run_proxy_session", fake_session)
        # Gives up only after the EXTENDED window (1s), not the 0.1s normal one
        # — without the extension the message would read "for 0s" and give up
        # almost immediately.
        with pytest.raises(RuntimeError, match="unreachable for 1s"):
            anyio.run(launcher._run_proxy_resilient, "http://127.0.0.1:7424/mcp", False)

    def test_long_handshake_does_not_reset_the_outage_window(self, monkeypatch, tmp_path):
        # A daemon that burns the handshake replay before dying reports a
        # ZERO pump duration — it must keep consuming the outage window, not
        # look like a recovered session.
        launcher = load_launcher(monkeypatch, tmp_path)
        self._fake_stdio(monkeypatch, launcher)
        monkeypatch.setenv("DAECORE_PROXY_RECONNECT_WINDOW_SEC", "0.4")
        monkeypatch.setattr(
            launcher, "_ensure_daemon_for_reconnect", lambda *a: True,
        )

        async def fake_session(url, down_read, down_write, state):
            return "proxy_failed", 0.0  # handshake-only session, pump never ran

        monkeypatch.setattr(launcher, "_run_proxy_session", fake_session)
        with pytest.raises(RuntimeError, match="giving up"):
            anyio.run(launcher._run_proxy_resilient, "http://127.0.0.1:7424/mcp", False)

    def test_healthy_pump_resets_the_outage_window(self, monkeypatch, tmp_path):
        launcher = load_launcher(monkeypatch, tmp_path)
        self._fake_stdio(monkeypatch, launcher)
        monkeypatch.setenv("DAECORE_PROXY_RECONNECT_WINDOW_SEC", "20")
        monkeypatch.setattr(
            launcher, "_ensure_daemon_for_reconnect", lambda *a: True,
        )
        outcomes = iter([
            ("daemon_unreachable", 0.0),
            ("daemon_unreachable", 99.0),  # long healthy pump → window reset
            ("stdio_closed", 0.0),
        ])

        async def fake_session(url, down_read, down_write, state):
            return next(outcomes)

        sleep_args = []

        async def fake_sleep(delay):
            sleep_args.append(delay)

        monkeypatch.setattr(launcher, "_run_proxy_session", fake_session)
        monkeypatch.setattr(anyio, "sleep", fake_sleep, raising=False)
        anyio.run(launcher._run_proxy_resilient, "http://127.0.0.1:7424/mcp", False)
        # Backoff restarted from the floor after the healthy session.
        assert sleep_args[0] == sleep_args[1] == 0.25

    def test_reconnect_disabled_fails_on_first_loss(self, monkeypatch, tmp_path):
        launcher = load_launcher(monkeypatch, tmp_path)
        self._fake_stdio(monkeypatch, launcher)
        monkeypatch.setenv("DAECORE_PROXY_RECONNECT_WINDOW_SEC", "0")
        sessions = []

        async def fake_session(url, down_read, down_write, state):
            sessions.append(1)
            return "proxy_failed", 0.0

        monkeypatch.setattr(launcher, "_run_proxy_session", fake_session)
        with pytest.raises(RuntimeError, match="reconnect disabled"):
            anyio.run(launcher._run_proxy_resilient, "http://127.0.0.1:7424/mcp", False)
        assert sessions == [1]


class TestUpdateLockGate:
    def test_fresh_update_lock_refuses_to_route(self, monkeypatch, tmp_path):
        # Hosts reconnecting mid-update respawn relays within seconds,
        # re-locking the executables the updater must replace — the lock
        # turns that into a clean refusal until the update finishes.
        # In-progress is decided by the lock's JSON state + the recorded
        # pid's liveness, never by mtime -- this test's own pid stands in
        # for the live updater (guaranteed alive for the test's duration).
        import json
        import os

        launcher = load_launcher(monkeypatch, tmp_path)
        home = tmp_path / "home"
        home.mkdir(exist_ok=True)
        (home / "update.lock").write_text(
            json.dumps({"pid": os.getpid(), "state": "active"}), encoding="utf-8",
        )
        with pytest.raises(SystemExit) as exc:
            launcher._route_and_run()
        assert exc.value.code == 2

    def test_dead_pid_update_lock_is_not_removed_and_routing_proceeds(
        self, monkeypatch, tmp_path,
    ):
        # A crashed updater leaves `state: active` behind with a pid that no
        # longer runs. That must read as NOT in progress (no mtime-age check
        # exists any more) AND the lock file must be left untouched -- only
        # `auto_update.acquire_update_lock`/`UpdateLock` may mutate it; a
        # reader that unlinked it could let a second updater create+lock a
        # NEW inode while the first is still mid-install.
        import json

        launcher = load_launcher(monkeypatch, tmp_path)
        home = tmp_path / "home"
        home.mkdir(exist_ok=True)
        lock = home / "update.lock"
        payload = {"pid": 999999, "state": "active"}
        lock.write_text(json.dumps(payload), encoding="utf-8")
        monkeypatch.setattr(launcher, "_update_lock_pid_is_alive", lambda pid: False)
        monkeypatch.setenv("DAECORE_DAEMON_MODE", "off")
        calls = []
        monkeypatch.setattr(
            launcher, "_run_in_process_stdio", lambda: calls.append("stdio"),
        )
        launcher._route_and_run()
        assert calls == ["stdio"]
        assert lock.exists(), "a dead-pid lock must never be unlinked by this reader"
        assert json.loads(lock.read_text(encoding="utf-8")) == payload


class TestReplaySessionStart:
    def test_handshake_replayed_under_synthetic_id_and_initialized_resent(
        self, monkeypatch, tmp_path,
    ):
        launcher = load_launcher(monkeypatch, tmp_path)
        state = launcher._RelayState()
        state.observe_downstream(_request(0, method="initialize"))
        state.mark_delivered(_response(0))
        state.observe_downstream(_notification("notifications/initialized"))

        async def _drive():
            up_write, sent_to_daemon = anyio.create_memory_object_stream(16)
            daemon_send, up_read = anyio.create_memory_object_stream(16)

            async def _daemon():
                first = await sent_to_daemon.receive()
                root = first.message
                assert root.method == "initialize"
                assert str(root.id).startswith("daecore-relay-reinit-")
                await daemon_send.send(_response(root.id))

            async with anyio.create_task_group() as tg:
                tg.start_soon(_daemon)
                response, early = await launcher._replay_session_start(
                    state, up_read, up_write, timeout_sec=5.0,
                )
            follow_up = await sent_to_daemon.receive()
            return response, early, follow_up

        response, early, follow_up = anyio.run(_drive)
        assert response is not None
        assert early == []
        assert not state.synthetic_ids
        assert follow_up.message.method == "notifications/initialized"

    def test_daemon_frames_before_the_handshake_answer_are_buffered_not_dropped(
        self, monkeypatch, tmp_path,
    ):
        launcher = load_launcher(monkeypatch, tmp_path)
        state = launcher._RelayState()
        state.observe_downstream(_request(0, method="initialize"))
        state.mark_delivered(_response(0))

        async def _drive():
            up_write, sent_to_daemon = anyio.create_memory_object_stream(16)
            daemon_send, up_read = anyio.create_memory_object_stream(16)

            async def _daemon():
                first = await sent_to_daemon.receive()
                root = first.message
                # A log notification lands BEFORE the handshake answer.
                await daemon_send.send(_notification("notifications/message"))
                await daemon_send.send(_response(root.id))

            async with anyio.create_task_group() as tg:
                tg.start_soon(_daemon)
                response, early = await launcher._replay_session_start(
                    state, up_read, up_write, timeout_sec=5.0,
                )
            return response, early

        response, early = anyio.run(_drive)
        assert response is not None
        assert [m.message.method for m in early] == ["notifications/message"]


def _session_terminated_error(request_id, code=32600, text="Session terminated"):
    from mcp.types import ErrorData, JSONRPCError

    return SessionMessage(message=JSONRPCError(
        jsonrpc="2.0",
        id=request_id,
        error=ErrorData(code=code, message=text),
    ))


class TestSessionTerminatedDetection:
    """A replacement daemon on the same port revives TCP before the liveness
    watchdog trips; the streamable-HTTP client answers the stale session id
    with an IN-BAND JSONRPCError (32600 / "Session terminated") instead of
    raising. Forwarding that error verbatim wedges the relay forever — found
    live on the first `daecore restart` drill."""

    def test_detector_matches_the_sdk_shape(self, monkeypatch, tmp_path):
        launcher = load_launcher(monkeypatch, tmp_path)
        assert launcher._is_session_terminated_error(_session_terminated_error(9))
        assert launcher._is_session_terminated_error(
            _session_terminated_error(9, text="SESSION TERMINATED"),
        )
        # SDK paths vary the sentinel; a missed variant re-wedges the relay,
        # so the match is substring by design.
        assert launcher._is_session_terminated_error(
            _session_terminated_error(9, text="Session terminated by server"),
        )

    def test_detector_ignores_normal_traffic_and_other_errors(
        self, monkeypatch, tmp_path,
    ):
        launcher = load_launcher(monkeypatch, tmp_path)
        assert not launcher._is_session_terminated_error(_response(9))
        assert not launcher._is_session_terminated_error(_request(9))
        assert not launcher._is_session_terminated_error(
            _notification("notifications/message"),
        )
        # Same code, different meaning — a daemon-side invalid request must
        # reach the host, not trigger a reconnect.
        assert not launcher._is_session_terminated_error(
            _session_terminated_error(9, text="Invalid Request"),
        )
        assert not launcher._is_session_terminated_error(
            _session_terminated_error(9, code=-32602),
        )

    def test_pump_breaks_drops_the_error_and_keeps_the_call_pending(
        self, monkeypatch, tmp_path,
    ):
        launcher = load_launcher(monkeypatch, tmp_path)
        monkeypatch.setattr(launcher, "_proxy_liveness_config", lambda: (0, 3))

        up_send, up_read = anyio.create_memory_object_stream(8)
        up_write, _to_daemon = anyio.create_memory_object_stream(8)
        _host_in, down_read = anyio.create_memory_object_stream(8)
        down_write, host_out = anyio.create_memory_object_stream(8)

        class _FakeTransport:
            def __init__(self, url):
                pass

            async def __aenter__(self):
                return (up_read, up_write)

            async def __aexit__(self, *exc):
                return False

        mcp_mod = sys.modules.get("mcp") or types.ModuleType("mcp")
        monkeypatch.setattr(mcp_mod, "__path__", [], raising=False)
        client_mod = sys.modules.get("mcp.client") or types.ModuleType("mcp.client")
        monkeypatch.setattr(client_mod, "__path__", [], raising=False)
        http_mod = types.ModuleType("mcp.client.streamable_http")
        http_mod.streamable_http_client = _FakeTransport
        monkeypatch.setitem(sys.modules, "mcp", mcp_mod)
        monkeypatch.setitem(sys.modules, "mcp.client", client_mod)
        monkeypatch.setitem(sys.modules, "mcp.client.streamable_http", http_mod)

        state = launcher._RelayState()
        state.observe_downstream(_request(9))  # the host's in-flight call

        async def scenario():
            await up_send.send(_session_terminated_error(9))
            return await launcher._run_proxy_session(
                "http://127.0.0.1:7424/mcp", down_read, down_write, state,
            )

        reason, pump_duration = anyio.run(scenario)
        assert reason == "session_terminated"
        # The error arrived DURING the pump (not the handshake), so the
        # outage-window accounting must see a real pump duration.
        assert pump_duration > 0
        # The error was dropped, never forwarded to the host...
        with pytest.raises(anyio.WouldBlock):
            host_out.receive_nowait()
        # ...and the call stays pending, so the reconnect path answers it
        # (fail-back with the retry-me error for tools/call).
        assert 9 in state.pending


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
