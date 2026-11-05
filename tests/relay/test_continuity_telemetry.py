"""Relay pump continuity telemetry — the relay signals, the launcher records.

The relay stays native-free, so it only emits ``outage`` / ``recovered`` pump
facts through an injected observer; the launcher's ``_RelayTelemetry`` turns
them into the persisted ``mcp_connection_*`` / ``mcp_continuity.*`` records
that ``daecore status`` and the tool-transport health contract read. These
tests drive both halves: the relay's emission discipline through HTTP replies,
and the recorder against the real observability store in a temp home.
"""
from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest

from daecore.relay_support import handshake, identity, protocol, readiness, startup, transport
from daecore.scripts import mcp_launcher
from tests.relay._attachment_support import current_pidfile_document, write_pidfile
from tests.relay._http import install_json_transport

# The maintenance owner's intent, which marks an outage as planned.
_MAINTENANCE_INTENT = 'daecore.daemon.maintenance.intent.read_maintenance_intent'


def _frames(count: int) -> io.StringIO:
    lines = ''.join(
        json.dumps({'jsonrpc': '2.0', 'id': n, 'method': 'tools/call'}) + '\n'
        for n in range(1, count + 1)
    )
    return io.StringIO(lines)


def _run_relay_with(observer, monkeypatch, *, outcomes, forwarded=None, recovery_error=True):
    """Drive real forwarding and settlement with scripted HTTP outcomes."""
    # These cases model successive host retries; overlapping calls have separate coverage.
    monkeypatch.setattr(protocol, "MAX_INFLIGHT_REQUESTS", 1)
    forwarded = [] if forwarded is None else forwarded

    def respond(_path, payload, _timeout):
        if payload['method'] == 'server/discover':
            return 200, {'jsonrpc': '2.0', 'id': payload['id'],
                         'result': {'capabilities': {'tools': {}}}}
        step = outcomes[payload['id'] - 1]
        forwarded.append(step)
        if step == 'fail':
            raise ConnectionRefusedError('boom')
        if step == 'settle':
            return 202, None
        return 200, {'jsonrpc': '2.0', 'id': payload['id'], 'result': {}}

    def offline(*_a, **_k):
        if recovery_error:
            raise RuntimeError('daemon stayed down')
        return False

    def incoming():
        for number, _step in enumerate(outcomes, 1):
            yield json.dumps({'jsonrpc': '2.0', 'id': number, 'method': 'tools/call'}) + '\n'

    install_json_transport(monkeypatch, respond)
    monkeypatch.setattr(identity, 'tcp_alive', offline)
    out = io.StringIO()
    transport.run_relay(
        incoming(), out, url='https://127.0.0.1:1/mcp', host='127.0.0.1', port=1,
        timeout=1.0, spawn_timeout=0.1, observer=observer, allow_spawn=False,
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
        out = _run_relay_with(
            lambda event, **fields: seen.append((event, len(forwarded))),
            monkeypatch, outcomes=['fail', 'settle', 'ok'], forwarded=forwarded,
        )
        replies = list(map(json.loads, out.getvalue().splitlines()))
        assert 'error' in replies[0] and 'error' in replies[1]
        assert replies[2]['result'] == {}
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
        monkeypatch.setattr(_MAINTENANCE_INTENT, lambda: None)
        telemetry = mcp_launcher._RelayTelemetry('https://127.0.0.1:1/mcp')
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
            _MAINTENANCE_INTENT, lambda: SimpleNamespace(correlation_id='m-123'),
        )
        telemetry = mcp_launcher._RelayTelemetry('https://127.0.0.1:1/mcp')
        telemetry('outage', reason='daemon replaced')
        rows = _event_rows(telemetry_home)
        assert rows[0]['kind'] == 'mcp_continuity.planned'
        assert rows[0]['maintenance_correlation_id'] == 'm-123'

    def test_clean_close_records_detach_and_connection_row(self, telemetry_home):
        telemetry = mcp_launcher._RelayTelemetry('https://127.0.0.1:1/mcp')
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
        monkeypatch.setattr(_MAINTENANCE_INTENT, lambda: None)
        telemetry = mcp_launcher._RelayTelemetry('https://127.0.0.1:1/mcp')
        telemetry.closed(reason='proxy_failed', level='error', error='X: boom')
        rows = _event_rows(telemetry_home)
        assert [row['kind'] for row in rows] == [
            'mcp_continuity.outage', 'mcp_connection_failed',
        ]
        assert rows[1]['error'] == 'X: boom'

    def test_close_is_idempotent(self, telemetry_home):
        telemetry = mcp_launcher._RelayTelemetry('https://127.0.0.1:1/mcp')
        telemetry.closed(reason='stdio_closed', level='info')
        telemetry.closed(reason='stdio_closed', level='info')
        assert _kinds(telemetry_home).count('mcp_connection_closed') == 1


def _recover_http_refusal(monkeypatch, tmp_path, *, body, alive, spawn_result=True, fail_again=False):
    """Exercise refusal parsing and recovery through one actual host request."""
    calls, spawned, events = [], [], []
    alive_iter = iter(alive)
    write_pidfile(tmp_path, current_pidfile_document(port=1))
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(identity, 'read_daemon_health',
                        lambda *_a, **_k: {'pid': 4321, 'version': 'test', 'drain': {}})
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: next(alive_iter, False))
    monkeypatch.setattr(startup, 'maybe_spawn_daemon',
                        lambda *_a, **_k: spawned.append(True) or spawn_result)
    monkeypatch.setattr(startup.time, 'sleep', lambda _s: None)

    def respond(path, payload, _timeout):
        assert path == '/mcp', 'readiness must not block the pump'
        if payload['method'] == 'server/discover':
            return 200, {'jsonrpc': '2.0', 'id': payload['id'],
                         'result': {'capabilities': {'tools': {}}}}
        calls.append(payload)
        if len(calls) == 1 or fail_again:
            return 503, body
        return 200, {'jsonrpc': '2.0', 'id': payload['id'], 'result': {'served': True}}

    install_json_transport(monkeypatch, respond)
    out = io.StringIO()
    transport.run_relay(
        _frames(1), out, url='https://127.0.0.1:1/mcp', host='127.0.0.1', port=1,
        timeout=1.0, spawn_timeout=0.2, observer=lambda event, **_k: events.append(event),
    )
    return calls, spawned, events, list(map(json.loads, out.getvalue().splitlines()))


class NeverSentClassificationTests:
    def test_drain_refusal_is_replayed_once_after_the_port_drops(self, monkeypatch, tmp_path):
        calls, spawned, events, replies = _recover_http_refusal(
            monkeypatch, tmp_path,
            body={'error': protocol.DRAIN_REFUSAL_ERROR, 'state': 'draining'},
            alive=[True, True, False, False],
        )
        assert len(calls) == 2 and calls[0]['id'] == calls[1]['id'] == 1
        assert spawned == [True] and events == ['outage', 'recovered']
        assert replies[-1]['result'] == {'served': True}

    def test_maintenance_refusal_is_replayed_without_waiting_for_a_drain(self, monkeypatch, tmp_path):
        calls, spawned, events, replies = _recover_http_refusal(
            monkeypatch, tmp_path,
            body={'kind': protocol.LIFECYCLE_MAINTENANCE_KIND, 'error': 'maintenance'},
            alive=[True],
        )
        assert len(calls) == 2 and spawned == []
        assert events == ['outage', 'recovered']
        assert replies[-1]['result'] == {'served': True}


class DrainingRecoveryTests:
    def test_the_handshake_does_not_wait_for_a_drain(self, monkeypatch):
        install_json_transport(monkeypatch, lambda *_a: (
            503, {'error': protocol.DRAIN_REFUSAL_ERROR, 'state': 'draining'},
        ))
        monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: True)
        monkeypatch.setattr(startup.time, 'sleep',
                            lambda _s: pytest.fail('the handshake waited for a drain'))
        out = io.StringIO()
        transport.run_relay(
            io.StringIO(json.dumps({'jsonrpc': '2.0', 'id': 7, 'method': 'initialize'}) + '\n'),
            out, url='https://127.0.0.1:1/mcp', host='127.0.0.1', port=1,
            timeout=1.0, spawn_timeout=0.2,
        )
        answer = json.loads(out.getvalue())
        assert answer['id'] == 7
        assert answer['result']['capabilities'] == {'tools': {'listChanged': True}}
        assert answer['result']['instructions'] == handshake._UNAVAILABLE_INSTRUCTIONS

    def test_fresh_spawn_never_waits_for_readiness_on_the_stdio_pump(self, monkeypatch, tmp_path):
        calls, spawned, _events, replies = _recover_http_refusal(
            monkeypatch, tmp_path,
            body={'error': protocol.DRAIN_REFUSAL_ERROR}, alive=[False],
        )
        assert spawned == [True] and len(calls) == 2
        assert replies[-1]['result'] == {'served': True}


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
            readiness, 'start_readiness_reporter',
            lambda *_a, **_k: None,
        )
        monkeypatch.setattr(transport, 'run_relay', fake_run_relay)
        mcp_launcher._run_proxy_hard('https://127.0.0.1:9/mcp', '127.0.0.1', 9)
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
            readiness, 'start_readiness_reporter',
            lambda *_a, **_k: None,
        )

        def exploding_run_relay(**kwargs):
            raise RuntimeError('pump died')

        monkeypatch.setattr(transport, 'run_relay', exploding_run_relay)
        monkeypatch.setattr(_MAINTENANCE_INTENT, lambda: None)
        with pytest.raises(SystemExit) as excinfo:
            mcp_launcher._run_proxy_hard('https://127.0.0.1:9/mcp', '127.0.0.1', 9)
        assert excinfo.value.code == 2
        kinds = _kinds(telemetry_home)
        assert 'mcp_connection_failed' in kinds
        assert 'mcp_continuity.outage' in kinds


def test_a_frame_the_relay_settles_while_disabled_leaves_the_outage_open(monkeypatch):
    events, disabled = [], []

    def respond(_path, payload, _timeout):
        if payload['method'] == 'server/discover':
            return 200, {'jsonrpc': '2.0', 'id': payload['id'],
                         'result': {'capabilities': {'tools': {}}}}
        disabled.append(True)
        raise ConnectionRefusedError('down')

    install_json_transport(monkeypatch, respond)
    monkeypatch.setattr(startup, 'native_lifecycle_disabled', lambda: bool(disabled))
    out = io.StringIO()
    transport.run_relay(
        io.StringIO(json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call'}) + '\n'
                    + json.dumps({'jsonrpc': '2.0', 'method': 'notifications/cancelled'}) + '\n'),
        out, url='https://127.0.0.1:1/mcp', host='127.0.0.1', port=1,
        timeout=1.0, spawn_timeout=1.0,
        observer=lambda event, **_fields: events.append(event),
    )
    assert events == ['outage']
    assert 'error' in json.loads(out.getvalue())


@pytest.mark.parametrize('frame', [
    {'jsonrpc': '2.0', 'id': 2, 'method': 'ping'},
    {'jsonrpc': '2.0', 'method': 'notifications/cancelled'},
    {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call', 'params': {'name': 'bad\r\nname'}},
], ids=['ping', 'notification', 'unsendable-name'])
def test_a_frame_answered_without_the_daemon_leaves_the_outage_open(monkeypatch, frame):
    events: list[str] = []

    def respond(_path, payload, _timeout):
        if payload['method'] == 'server/discover':
            return 200, {'jsonrpc': '2.0', 'id': payload['id'],
                         'result': {'capabilities': {'tools': {}}}}
        raise ConnectionRefusedError('down')

    install_json_transport(monkeypatch, respond)
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    monkeypatch.setattr(startup, 'maybe_spawn_daemon', lambda *_a, **_k: False)
    monkeypatch.setattr(startup, 'native_lifecycle_disabled', lambda: False)

    transport.run_relay(
        io.StringIO(
            json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {'name': 'recall'}})
            + '\n' + json.dumps(frame) + '\n'
        ),
        io.StringIO(),
        url='https://127.0.0.1:1/mcp',
        host='127.0.0.1',
        port=1,
        timeout=1.0,
        spawn_timeout=1.0,
        observer=lambda event, **_fields: events.append(event),
    )

    assert events == ['outage']


def test_failed_in_band_recovery_leaves_the_outage_open(monkeypatch, tmp_path):
    calls, _spawned, events, replies = _recover_http_refusal(
        monkeypatch, tmp_path, body={'kind': protocol.LIFECYCLE_MAINTENANCE_KIND},
        alive=[True], fail_again=True,
    )
    assert len(calls) == 2 and 'error' in replies[-1]
    assert events == ['outage']
