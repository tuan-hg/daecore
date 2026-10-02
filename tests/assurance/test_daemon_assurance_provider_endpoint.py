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
        'daecore.relay.credential_header_detail',
        return_value=({'Authorization': 'Bearer v1.t'}, 'ok'),
    ) as credential:
        result = BackgroundServicesProvider(tmp_path)._probe_local_service()

    tcp.assert_called_once_with(('::1', 7524), timeout=0.2)
    http.assert_called_once_with('::1', 7524, timeout=0.5)
    credential.assert_called_once_with('::1', 7524, 'token', timeout=0.5)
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
        'daecore.relay.credential_header_detail', return_value=(None, 'unproven'),
    ):
        result = BackgroundServicesProvider(tmp_path)._probe_local_service()

    assert result.listening is True
    assert result.health_valid is False
    assert result.pidfile_valid is True
