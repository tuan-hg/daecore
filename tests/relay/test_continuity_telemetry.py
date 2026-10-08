"""Relay pump continuity telemetry — the relay signals, the launcher records.

The relay stays native-free, so it only emits ``outage`` / ``recovered`` pump
facts through an injected observer; the launcher's ``_RelayTelemetry`` turns
them into the persisted ``mcp_connection_*`` / ``mcp_continuity.*`` records
that ``daecore status`` and the tool-transport health contract read. These
tests drive both halves: the relay's emission discipline with a fake forward
path, and the recorder against the real observability store in a temp home.
"""
from __future__ import annotations

import io
import json

import pytest

from daecore.relay_support import identity, protocol, startup, transport
from daecore.scripts import mcp_launcher
from tests.relay._support import load_relay, stub_reachable_daemon


def _frames(count: int) -> io.StringIO:
    lines = ''.join(
        json.dumps({'jsonrpc': '2.0', 'id': n, 'method': 'tools/call'}) + '\n'
        for n in range(1, count + 1)
    )
    return io.StringIO(lines)


def _run_relay_with(observer, monkeypatch, *, outcomes: list[str]) -> io.StringIO:
    """Run the pump over len(outcomes) frames; 'fail' raises unreachable, 'ok' answers."""
    calls = iter(outcomes)

    def fake_forward(url, frame, state, session, out):
        if next(calls) == 'fail':
            raise transport._DaemonUnreachable('boom', never_sent=True)
        out.write(json.dumps({'jsonrpc': '2.0', 'id': frame['id'], 'result': {}}) + '\n')

    def failing_recovery(*args, **kwargs):
        raise RuntimeError('daemon stayed down')

    monkeypatch.setattr(transport, '_forward_request', fake_forward)
    monkeypatch.setattr(
        transport, '_recover_unreachable_daemon', failing_recovery,
    )
    out = io.StringIO()
    transport.run_relay(
        _frames(len(outcomes)), out,
        url='http://127.0.0.1:1/mcp', host='127.0.0.1', port=1,
        timeout=1.0, spawn_timeout=0.1, observer=observer,
    )
    return out


class RelayObserverTests:
    def test_one_outage_episode_then_demonstrated_recovery(self, monkeypatch):
        seen: list[tuple] = []
        _run_relay_with(
            lambda event, **fields: seen.append((event, fields)),
            monkeypatch,
            outcomes=['fail', 'fail', 'ok'],
        )
        # Consecutive failures are ONE episode; recovery only on a frame that
        # demonstrably succeeded end to end.
        assert [event for event, _ in seen] == ['outage', 'recovered']
        assert seen[0][1]['reason'] == 'boom'

    def test_second_outage_after_recovery_is_a_new_episode(self, monkeypatch):
        seen: list[str] = []
        _run_relay_with(
            lambda event, **fields: seen.append(event),
            monkeypatch,
            outcomes=['fail', 'ok', 'fail', 'ok'],
        )
        assert seen == ['outage', 'recovered', 'outage', 'recovered']

    def test_internally_settled_retry_frames_do_not_close_the_outage(
        self, monkeypatch,
    ):
        """A forward that wrote retry-me back to the host returned without
        raising — that is a failure delivered politely, not a recovery."""
        seen: list[tuple[str, int]] = []
        forwarded: list[str] = []
        outcomes = iter(['fail', 'settle', 'ok'])

        def fake_forward(url, frame, state, session, out):
            forwarded.append(step := next(outcomes))
            if step == 'fail':
                raise transport._DaemonUnreachable('boom', never_sent=True)
            if step == 'settle':
                transport._settle_retry(out, state, frame)

        monkeypatch.setattr(transport, '_forward_request', fake_forward)
        monkeypatch.setattr(
            transport, '_recover_unreachable_daemon',
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError('down')),
        )
        transport.run_relay(
            _frames(3), io.StringIO(),
            url='http://127.0.0.1:1/mcp', host='127.0.0.1', port=1,
            timeout=1.0, spawn_timeout=0.1,
            observer=lambda event, **fields: seen.append((event, len(forwarded))),
        )
        # The outage opens on the first frame and closes on the third, never on
        # the settled second.
        assert seen == [('outage', 1), ('recovered', 3)]

    @pytest.mark.parametrize('observer', ['absent', 'raising'])
    def test_the_observer_never_changes_what_the_pump_delivers(self, monkeypatch, observer):
        # The standalone stdio entry passes no observer; a buggy launcher
        # observer raises. Either way the failed frame is settled back to the
        # host with retry-me and the later frames are answered.
        def hostile(event, **fields):
            raise RuntimeError('observer bug')

        out = _run_relay_with(
            None if observer == 'absent' else hostile, monkeypatch, outcomes=['fail', 'ok', 'ok'],
        )
        replies = {reply['id']: reply for reply in map(json.loads, out.getvalue().splitlines())}
        assert sorted(replies) == [1, 2, 3]
        assert 'error' in replies[1]
        assert replies[2]['result'] == replies[3]['result'] == {}


@pytest.fixture
def telemetry_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.delenv('DAECORE_MEMORY_HOME', raising=False)
    return tmp_path


def _event_rows(home) -> list[dict]:
    path = home / 'mcp_events.jsonl'
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


def _kinds(home) -> list[str]:
    return [row['kind'] for row in _event_rows(home)]


class RelayTelemetryRecorderTests:
    def test_outage_and_recovery_share_one_correlation(self, telemetry_home, monkeypatch):
        monkeypatch.setattr(
            mcp_launcher, '_active_maintenance_correlation_id', lambda: None,
        )
        telemetry = mcp_launcher._RelayTelemetry('http://127.0.0.1:1/mcp')
        telemetry('outage', reason='daemon unreachable')
        telemetry('recovered')
        rows = _event_rows(telemetry_home)
        assert [row['kind'] for row in rows] == [
            'mcp_continuity.outage', 'mcp_continuity.recovered',
        ]
        assert rows[0]['correlation_id'] == rows[1]['correlation_id']
        assert rows[0]['reason'] == 'daemon unreachable'

    def test_active_maintenance_marks_the_episode_planned(self, telemetry_home, monkeypatch):
        monkeypatch.setattr(
            mcp_launcher, '_active_maintenance_correlation_id', lambda: 'm-123',
        )
        telemetry = mcp_launcher._RelayTelemetry('http://127.0.0.1:1/mcp')
        telemetry('outage', reason='daemon replaced')
        rows = _event_rows(telemetry_home)
        assert rows[0]['kind'] == 'mcp_continuity.planned'
        assert rows[0]['maintenance_correlation_id'] == 'm-123'

    def test_clean_close_records_detach_and_connection_row(self, telemetry_home):
        telemetry = mcp_launcher._RelayTelemetry('http://127.0.0.1:1/mcp')
        telemetry.opened()
        telemetry.closed(reason='stdio_closed', level='info')
        kinds = _kinds(telemetry_home)
        assert kinds == [
            'mcp_connection_opened',
            'mcp_continuity.detached',
            'mcp_connection_closed',
        ]
        from daecore.observability.mcp_connections import read_state

        state = read_state()
        assert state['active'] == {}
        assert state['recent'][-1]['reason'] == 'stdio_closed'

    def test_failed_close_keeps_the_outage_episode_open(self, telemetry_home, monkeypatch):
        monkeypatch.setattr(
            mcp_launcher, '_active_maintenance_correlation_id', lambda: None,
        )
        telemetry = mcp_launcher._RelayTelemetry('http://127.0.0.1:1/mcp')
        telemetry.closed(reason='proxy_failed', level='error', error='X: boom')
        rows = _event_rows(telemetry_home)
        assert [row['kind'] for row in rows] == [
            'mcp_continuity.outage', 'mcp_connection_failed',
        ]
        assert rows[1]['error'] == 'X: boom'

    def test_close_is_idempotent(self, telemetry_home):
        telemetry = mcp_launcher._RelayTelemetry('http://127.0.0.1:1/mcp')
        telemetry.closed(reason='stdio_closed', level='info')
        telemetry.closed(reason='stdio_closed', level='info')
        assert _kinds(telemetry_home).count('mcp_connection_closed') == 1


class NeverSentClassificationTests:
    """Pre-dispatch 503 refusals are provable non-execution."""

    def _post_to(self, handler_body: bytes, status: int = 503):
        import http.server
        import threading as _threading

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get('Content-Length') or 0))
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(handler_body)))
                self.end_headers()
                self.wfile.write(handler_body)

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(('127.0.0.1', 0), _Handler)
        port = server.server_address[1]
        thread = _threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with pytest.raises(transport._DaemonUnreachable) as excinfo:
                transport._post_jsonrpc(
                    f'http://127.0.0.1:{port}/mcp',
                    {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call'},
                    timeout=5.0,
                    # A stub endpoint the test named: no local secret describes it.
                    explicit=True,
                )
        finally:
            server.shutdown()
            server.server_close()
        return excinfo.value

    def test_drain_refusal_is_never_sent_and_draining(self):
        body = json.dumps(
            {'error': protocol.DRAIN_REFUSAL_ERROR, 'state': 'draining'},
        ).encode()
        exc = self._post_to(body)
        assert exc.never_sent is True
        assert exc.draining is True

    def test_maintenance_refusal_is_never_sent_but_not_draining(self):
        # Without this classification the raw refusal body would reach the
        # host as a frame that is not JSON-RPC at all.
        body = json.dumps({
            'kind': 'daecore.lifecycle.maintenance',
            'error': 'installation maintenance is active',
        }).encode()
        exc = self._post_to(body)
        assert exc.never_sent is True
        assert exc.draining is False


class DrainingRecoveryTests:
    """A draining daemon still accepts TCP; recovery must outwait the port."""

    def _recover(self, monkeypatch, *, draining: bool, alive_sequence):
        alive_iter = iter(alive_sequence)
        spawned = []
        monkeypatch.setattr(
            identity, 'tcp_alive',
            lambda *a, **k: next(alive_iter, False),
        )
        monkeypatch.setattr(startup, '_native_lifecycle_disabled', lambda: False)
        monkeypatch.setattr(startup, '_update_in_progress', lambda: False)
        monkeypatch.setattr(
            startup, '_maybe_spawn_daemon',
            lambda *a, **k: spawned.append(True) or False,
        )
        monkeypatch.setattr(startup.time, 'sleep', lambda _s: None)
        out = io.StringIO()
        state = transport._RelayState()
        transport._recover_unreachable_daemon(
            'http://127.0.0.1:1/mcp', '127.0.0.1', 1,
            {'jsonrpc': '2.0', 'id': 7, 'method': 'tools/call'},
            state, {'timeout': 1.0, 'attached': False, 'discover': None},
            out, 0.2, never_sent=True, draining=draining,
        )
        return spawned

    def test_draining_recovery_waits_for_the_port_then_spawns(self, monkeypatch):
        # Alive at the first probes (still draining), then the port drops:
        # the successor spawn must be attempted.
        spawned = self._recover(
            monkeypatch, draining=True,
            alive_sequence=[True, True, True, False, False],
        )
        assert spawned == [True]

    def test_the_handshake_does_not_wait_for_a_drain(self, monkeypatch):
        relay = load_relay()
        stub_reachable_daemon(relay, monkeypatch)

        def _draining(*_a, **_k):
            raise relay._DaemonUnreachable('draining', never_sent=True, draining=True)

        monkeypatch.setattr(relay, '_post_jsonrpc', _draining)
        monkeypatch.setattr(
            relay.time, 'sleep', lambda _s: pytest.fail('the handshake waited for a drain'),
        )
        out = io.StringIO()

        relay._recover_unreachable_daemon(
            'http://127.0.0.1:1/mcp', '127.0.0.1', 1,
            {'jsonrpc': '2.0', 'id': 7, 'method': 'initialize', 'params': {}},
            relay._RelayState(),
            {'timeout': 1.0, 'attached': False, 'discover': None, 'installation_endpoint': True},
            out, 0.2, never_sent=True, draining=True,
        )

        answer = json.loads(out.getvalue())
        assert answer['result']['instructions'] == relay._UNAVAILABLE_INSTRUCTIONS

    def test_plain_slow_daemon_is_not_respawned(self, monkeypatch):
        spawned = self._recover(
            monkeypatch, draining=False, alive_sequence=[True],
        )
        assert spawned == []

    def test_fresh_spawn_never_waits_for_readiness_on_the_stdio_pump(
        self, monkeypatch,
    ):
        monkeypatch.setattr(startup, '_native_lifecycle_disabled', lambda: False)
        monkeypatch.setattr(startup, '_update_in_progress', lambda: False)
        monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
        monkeypatch.setattr(startup, '_maybe_spawn_daemon', lambda *_a, **_k: True)
        monkeypatch.setattr(
            transport,
            '_wait_daemon_ready',
            lambda *_a, **_k: pytest.fail('readiness blocked the stdio pump'),
        )

        recovered = transport._recover_unreachable_daemon(
            'http://127.0.0.1:1/mcp', '127.0.0.1', 1,
            {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
            transport._RelayState(),
            {'timeout': 1.0, 'attached': False, 'discover': None},
            io.StringIO(), 0.2, never_sent=True,
        )

        assert recovered is False


class ProxyWiringTests:
    def test_run_proxy_hard_threads_telemetry_through_the_relay(
        self, telemetry_home, monkeypatch,
    ):
        captured: dict = {}

        def fake_run_relay(**kwargs):
            captured.update(kwargs)

        monkeypatch.setattr(transport, 'force_utf8_stdio', lambda: None)
        monkeypatch.setattr(transport, 'start_parent_watchdog', lambda: None)
        monkeypatch.setattr(
            transport, '_wait_daemon_ready',
            lambda host, port, timeout_sec: {'phase': 'ready'},
        )
        monkeypatch.setattr(transport, 'run_relay', fake_run_relay)
        mcp_launcher._run_proxy_hard('http://127.0.0.1:9/mcp', '127.0.0.1', 9)
        assert isinstance(captured['observer'], mcp_launcher._RelayTelemetry)
        kinds = _kinds(telemetry_home)
        assert 'mcp_connection_opened' in kinds
        assert 'mcp_connection_closed' in kinds
        assert 'mcp_continuity.detached' in kinds

    def test_relay_crash_records_the_failure_and_exits_two(
        self, telemetry_home, monkeypatch,
    ):
        monkeypatch.setattr(transport, 'force_utf8_stdio', lambda: None)
        monkeypatch.setattr(transport, 'start_parent_watchdog', lambda: None)
        monkeypatch.setattr(
            transport, '_wait_daemon_ready',
            lambda host, port, timeout_sec: {'phase': 'ready'},
        )

        def exploding_run_relay(**kwargs):
            raise RuntimeError('pump died')

        monkeypatch.setattr(transport, 'run_relay', exploding_run_relay)
        monkeypatch.setattr(
            mcp_launcher, '_active_maintenance_correlation_id', lambda: None,
        )
        with pytest.raises(SystemExit) as excinfo:
            mcp_launcher._run_proxy_hard('http://127.0.0.1:9/mcp', '127.0.0.1', 9)
        assert excinfo.value.code == 2
        kinds = _kinds(telemetry_home)
        assert 'mcp_connection_failed' in kinds
        assert 'mcp_continuity.outage' in kinds


def _single_tool_frame() -> io.StringIO:
    return io.StringIO(json.dumps({
        'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
    }) + '\n')


def test_successful_in_band_recovery_closes_the_same_outage(monkeypatch):
    events: list[str] = []
    monkeypatch.setattr(
        transport,
        '_forward_request',
        lambda *_a, **_k: (_ for _ in ()).throw(
            transport._DaemonUnreachable('down', never_sent=True)
        ),
    )
    monkeypatch.setattr(
        transport, '_recover_unreachable_daemon', lambda *_a, **_k: True,
    )

    transport.run_relay(
        _single_tool_frame(),
        io.StringIO(),
        url='http://127.0.0.1:7424/mcp',
        host='127.0.0.1',
        port=7424,
        timeout=1.0,
        spawn_timeout=1.0,
        observer=lambda event, **_fields: events.append(event),
    )

    assert events == ['outage', 'recovered']


def test_a_frame_the_relay_settles_while_disabled_leaves_the_outage_open(monkeypatch):
    events: list[str] = []
    disabled: list[bool] = []

    def _unreachable(*_a, **_k):
        raise transport._DaemonUnreachable('down', never_sent=True)

    def _recover(*_a, **_k):
        disabled.append(True)  # the operator disables during the outage
        return False

    monkeypatch.setattr(transport, '_post_jsonrpc', _unreachable)
    monkeypatch.setattr(transport, '_recover_unreachable_daemon', _recover)
    monkeypatch.setattr(startup, '_native_lifecycle_disabled', lambda: bool(disabled))

    transport.run_relay(
        io.StringIO(
            json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call'}) + '\n'
            + json.dumps({'jsonrpc': '2.0', 'method': 'notifications/cancelled'}) + '\n'
        ),
        io.StringIO(),
        url='http://127.0.0.1:7424/mcp',
        host='127.0.0.1',
        port=7424,
        timeout=1.0,
        spawn_timeout=1.0,
        observer=lambda event, **_fields: events.append(event),
    )

    assert events == ['outage']


@pytest.mark.parametrize('frame', [
    {'jsonrpc': '2.0', 'id': 2, 'method': 'ping'},
    {'jsonrpc': '2.0', 'method': 'notifications/cancelled'},
    {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call', 'params': {'name': 'bad\r\nname'}},
], ids=['ping', 'notification', 'unsendable-name'])
def test_a_frame_answered_without_the_daemon_leaves_the_outage_open(monkeypatch, frame):
    events: list[str] = []

    def _post(url, payload, *, timeout, explicit=None):
        if payload['method'] == 'server/discover':
            return [{'jsonrpc': '2.0', 'id': payload['id'], 'result': {'capabilities': {'tools': {}}}}]
        raise transport._DaemonUnreachable('down', never_sent=True)

    monkeypatch.setattr(transport, '_post_jsonrpc', _post)
    monkeypatch.setattr(transport, '_recover_unreachable_daemon', lambda *_a, **_k: False)
    monkeypatch.setattr(startup, '_native_lifecycle_disabled', lambda: False)

    transport.run_relay(
        io.StringIO(
            json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {'name': 'recall'}})
            + '\n' + json.dumps(frame) + '\n'
        ),
        io.StringIO(),
        url='http://127.0.0.1:7424/mcp',
        host='127.0.0.1',
        port=7424,
        timeout=1.0,
        spawn_timeout=1.0,
        observer=lambda event, **_fields: events.append(event),
    )

    assert events == ['outage']


def test_failed_in_band_recovery_leaves_the_outage_open(monkeypatch):
    events: list[str] = []
    monkeypatch.setattr(
        transport,
        '_forward_request',
        lambda *_a, **_k: (_ for _ in ()).throw(
            transport._DaemonUnreachable('down', never_sent=True)
        ),
    )
    monkeypatch.setattr(
        transport, '_recover_unreachable_daemon', lambda *_a, **_k: False,
    )

    transport.run_relay(
        _single_tool_frame(),
        io.StringIO(),
        url='http://127.0.0.1:7424/mcp',
        host='127.0.0.1',
        port=7424,
        timeout=1.0,
        spawn_timeout=1.0,
        observer=lambda event, **_fields: events.append(event),
    )

    assert events == ['outage']
