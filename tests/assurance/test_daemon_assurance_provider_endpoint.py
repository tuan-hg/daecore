"""Background assurance follows the daemon's published loopback endpoint."""
from __future__ import annotations

import json
from unittest import mock

from daecore.daemon.assurance_provider import BackgroundServicesProvider
from daecore.daemon.pidfile import running_record, write_pidfile


class _Response:
    def read(self, _limit):
        return json.dumps({
            'pid': 4242,
            'version': '0.2.0',
            'drain': {},
        }).encode('utf-8')


class _Connection:
    def request(self, _method, _path, headers=None):
        return None

    def getresponse(self):
        return _Response()

    def close(self):
        return None


def test_probe_uses_ipv6_endpoint_from_complete_current_pidfile(tmp_path):
    write_pidfile(tmp_path / 'daemon.pid', running_record(
        pid=4242,
        host='::1',
        port=7524,
        started_at=1.0,
        tool_timeout_sec=30.0,
        version='0.2.0',
        runtime_fingerprint='test',
        python_executable='python',
        config=None,
        attach_token='token',
    ))
    connection = mock.MagicMock()
    connection.__enter__.return_value = connection
    connection.__exit__.return_value = False

    with mock.patch(
        'socket.create_connection', return_value=connection,
    ) as tcp, mock.patch(
        'http.client.HTTPConnection', return_value=_Connection(),
    ) as http, mock.patch(
        'daecore.relay_support.identity.credential_header_detail',
        return_value=({'Authorization': 'Bearer v1.t'}, 'ok'),
    ) as credential:
        result = BackgroundServicesProvider(tmp_path)._probe_local_service()

    tcp.assert_called_once_with(('::1', 7524), timeout=0.2)
    http.assert_called_once_with('::1', 7524, timeout=5.0)
    credential.assert_called_once_with('::1', 7524, 'token', timeout=5.0)
    assert result.listening is True
    assert result.health_valid is True
    assert result.pidfile_valid is True


def test_probe_rejects_health_from_a_different_process(tmp_path):
    write_pidfile(tmp_path / 'daemon.pid', running_record(
        pid=1111,
        host='127.0.0.1',
        port=7524,
        started_at=1.0,
        tool_timeout_sec=30.0,
        version='0.2.0',
        runtime_fingerprint='test',
        python_executable='python',
        config=None,
        attach_token='token',
    ))
    connection = mock.MagicMock()
    connection.__enter__.return_value = connection
    connection.__exit__.return_value = False

    with mock.patch(
        'socket.create_connection', return_value=connection,
    ), mock.patch(
        'http.client.HTTPConnection', return_value=_Connection(),
    ), mock.patch(
        'daecore.relay_support.identity.credential_header_detail', return_value=(None, 'unproven'),
    ):
        result = BackgroundServicesProvider(tmp_path)._probe_local_service()

    assert result.listening is True
    assert result.health_valid is False
    assert result.pidfile_valid is True


class _SlowConnection(_Connection):
    def getresponse(self):
        raise TimeoutError('timed out')


class _RefusedConnection(_Connection):
    def request(self, _method, _path, headers=None):
        raise ConnectionRefusedError('refused')


def _write_running_pidfile(home, pid):
    write_pidfile(home / 'daemon.pid', running_record(
        pid=pid,
        host='127.0.0.1',
        port=7524,
        started_at=1.0,
        tool_timeout_sec=30.0,
        version='0.2.0',
        runtime_fingerprint='test',
        python_executable='python',
        config=None,
        attach_token='token',
    ))


def _probe(home, *, connections, credential):
    listener = mock.MagicMock()
    listener.__enter__.return_value = listener
    listener.__exit__.return_value = False
    with mock.patch(
        'socket.create_connection', return_value=listener,
    ), mock.patch(
        'http.client.HTTPConnection', side_effect=connections,
    ) as http, mock.patch(
        'daecore.relay_support.identity.credential_header_detail', return_value=credential,
    ):
        return BackgroundServicesProvider(home)._probe_local_service(), http


def test_a_slow_authenticated_read_with_a_live_public_tier_is_busy(tmp_path):
    _write_running_pidfile(tmp_path, 4242)

    result, http = _probe(
        tmp_path,
        connections=[_SlowConnection(), _Connection()],
        credential=({'Authorization': 'Bearer v1.t'}, 'ok'),
    )

    assert [call.kwargs['timeout'] for call in http.call_args_list] == [5.0, 1.0]
    assert (result.listening, result.health_valid, result.busy) == (True, False, True)


def test_an_unanswered_challenge_is_judged_by_the_public_tier_not_as_unproven(tmp_path):
    _write_running_pidfile(tmp_path, 4242)

    result, http = _probe(
        tmp_path,
        connections=[_Connection()],
        credential=(None, 'unreachable'),
    )

    assert [call.kwargs['timeout'] for call in http.call_args_list] == [1.0]
    assert result.busy is True
    assert result.credential_unproven is False


def test_a_listener_that_answers_neither_tier_is_unresponsive(tmp_path):
    _write_running_pidfile(tmp_path, 4242)

    result, _http = _probe(
        tmp_path,
        connections=[_SlowConnection(), _RefusedConnection()],
        credential=({'Authorization': 'Bearer v1.t'}, 'ok'),
    )

    assert (result.listening, result.health_valid, result.busy) == (True, False, False)


def test_a_public_answer_from_another_process_is_not_busy(tmp_path):
    _write_running_pidfile(tmp_path, 1111)

    result, _http = _probe(
        tmp_path,
        connections=[_SlowConnection(), _Connection()],
        credential=({'Authorization': 'Bearer v1.t'}, 'ok'),
    )

    assert result.busy is False
