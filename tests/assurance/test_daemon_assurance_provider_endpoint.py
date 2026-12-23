"""Background assurance follows the daemon's published loopback endpoint."""
from __future__ import annotations

import io
import json
from unittest import mock
from urllib.error import URLError

import pytest

from daecore.daemon.assurance_provider.service_reading import probe_local_service
from daecore.daemon.pidfile import running_record, write_pidfile
from tests._helpers.daemon_tls import fixture_certificate


def _response(**fields):
    return io.BytesIO(json.dumps({'pid': 4242, 'version': '0.2.0', 'drain': {}, **fields}).encode())


def test_probe_uses_ipv6_endpoint_from_complete_current_pidfile(tmp_path):
    write_pidfile(tmp_path / 'daemon.pid', running_record(tls_certificate=fixture_certificate(),
        pid=4242,
        host='::1',
        port=7524,
        started_at=1.0,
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
        'daecore.relay_support.identity.urlopen', return_value=_response(),
    ) as http, mock.patch(
        'daecore.relay_support.identity.credential_header_detail',
        return_value=({'Authorization': 'Bearer v1.t'}, 'ok'),
    ) as credential:
        result = probe_local_service(tmp_path)

    tcp.assert_called_once_with(('::1', 7524), timeout=0.2)
    assert http.call_args.args[0].full_url == 'https://[::1]:7524/health'
    assert http.call_args.kwargs == {'timeout': 5.0, 'certificate': fixture_certificate()}
    credential.assert_called_once_with('::1', 7524, 'token', timeout=5.0, certificate=fixture_certificate())
    assert result.listening is True
    assert result.health_valid is True
    assert result.pidfile_valid is True


def test_probe_rejects_health_from_a_different_process(tmp_path):
    write_pidfile(tmp_path / 'daemon.pid', running_record(tls_certificate=fixture_certificate(),
        pid=1111,
        host='127.0.0.1',
        port=7524,
        started_at=1.0,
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
        'daecore.relay_support.identity.urlopen', return_value=_response(),
    ), mock.patch(
        'daecore.relay_support.identity.credential_header_detail', return_value=(None, 'unproven'),
    ):
        result = probe_local_service(tmp_path)

    assert result.listening is True
    assert result.health_valid is False
    assert result.pidfile_valid is True


def _write_running_pidfile(home, pid):
    write_pidfile(home / 'daemon.pid', running_record(tls_certificate=fixture_certificate(),
        pid=pid,
        host='127.0.0.1',
        port=7524,
        started_at=1.0,
        version='0.2.0',
        runtime_fingerprint='test',
        python_executable='python',
        config=None,
        attach_token='token',
    ))


def _probe(home, *, responses, credential):
    listener = mock.MagicMock()
    listener.__enter__.return_value = listener
    listener.__exit__.return_value = False
    with mock.patch(
        'socket.create_connection', return_value=listener,
    ), mock.patch(
        'daecore.relay_support.identity.urlopen', side_effect=responses,
    ) as http, mock.patch(
        'daecore.relay_support.identity.credential_header_detail', return_value=credential,
    ):
        return probe_local_service(home), http


@pytest.mark.parametrize('pid,models,expected', [
    (4242, {'embedder': {'state': 'degraded', 'failure': {'route': 'query_embedding', 'code': 'gpu_provider_failed'}},
            'reranker': {'state': 'recovering', 'recovery': {'failure_code': 'gpu_worker_suspect'}}},
     ('embedder degraded (gpu_provider_failed)', 'reranker recovering (gpu_worker_suspect)')),
    # Ready, warming, stateless and malformed entries are not models that stopped serving.
    (4242, {'embedder': {'state': 'ready'}, 'reranker': {}}, ()),
    (4242, {'embedder': {'state': 'warming'}, 'reranker': 'degraded'}, ()),
    # A block the service could not build leaves them unknown, as does another process's health.
    (4242, None, None),
    (1111, {'embedder': {'state': 'degraded'}}, None),
])
def test_running_models_names_what_this_installations_service_reports(tmp_path, pid, models, expected):
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.daemon.assurance_provider.service_checks import RunningModelsProvider

    _write_running_pidfile(tmp_path, pid)

    probe, _http = _probe(
        tmp_path, responses=[_response(models=models)], credential=({'Authorization': 'Bearer v1.t'}, 'ok'),
    )
    result = RunningModelsProvider(tmp_path, reading=lambda: probe).observe(
        build_builtin_catalog().health_contracts['background.models.health'])

    assert probe.health_valid is (pid == 4242)
    assert (None if result.reason_code == 'service_not_checked' else result.details) == expected


def test_a_slow_authenticated_read_with_a_live_public_tier_is_busy(tmp_path):
    _write_running_pidfile(tmp_path, 4242)

    result, http = _probe(
        tmp_path,
        responses=[URLError(TimeoutError('timed out')), _response()],
        credential=({'Authorization': 'Bearer v1.t'}, 'ok'),
    )

    assert [call.kwargs['timeout'] for call in http.call_args_list] == [5.0, 1.0]
    assert (result.listening, result.health_valid, result.busy) == (True, False, True)


@pytest.mark.parametrize('reason', ['unreachable', 'timed-out'])
def test_an_unanswered_challenge_is_judged_by_the_public_tier_not_as_unproven(tmp_path, reason):
    _write_running_pidfile(tmp_path, 4242)

    result, http = _probe(
        tmp_path,
        responses=[_response()],
        credential=(None, reason),
    )

    assert [call.kwargs['timeout'] for call in http.call_args_list] == [1.0]
    assert result.busy is True
    assert result.credential_unproven is False


def test_a_listener_that_answers_neither_tier_is_unresponsive(tmp_path):
    _write_running_pidfile(tmp_path, 4242)

    result, _http = _probe(
        tmp_path,
        responses=[URLError(TimeoutError('timed out')), ConnectionRefusedError('refused')],
        credential=({'Authorization': 'Bearer v1.t'}, 'ok'),
    )

    assert (result.listening, result.health_valid, result.busy) == (True, False, False)


def test_a_public_answer_from_another_process_is_not_busy(tmp_path):
    _write_running_pidfile(tmp_path, 1111)

    result, _http = _probe(
        tmp_path,
        responses=[URLError(TimeoutError('timed out')), _response()],
        credential=({'Authorization': 'Bearer v1.t'}, 'ok'),
    )

    assert result.busy is False


def test_without_a_pidfile_the_probe_reads_its_own_home_settings_port(tmp_path, monkeypatch):
    provider_home = tmp_path / 'provider'
    ambient_home = tmp_path / 'ambient'
    for home, port in ((provider_home, 7431), (ambient_home, 7432)):
        home.mkdir()
        (home / 'daecore.toml').write_text(
            f'schema_version = 2\n[setup.daemon]\nport = {port}\n', encoding='utf-8',
        )
    monkeypatch.setenv('DAECORE_HOME', str(ambient_home))
    monkeypatch.delenv('DAECORE_DAEMON_PORT', raising=False)

    with mock.patch('socket.create_connection', side_effect=OSError('refused')) as connect:
        result = probe_local_service(provider_home)

    assert result.listening is False
    assert connect.call_args.args[0] == ('127.0.0.1', 7431)


def test_assurance_uses_its_own_home_pin_for_challenge_and_health(tmp_path, monkeypatch):
    from daecore.daemon.tls import generate_identity
    from tests.daemon.test_pinned_tls import listener, publish

    provider_home = tmp_path / 'provider'
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'different-default'))
    with listener() as (port, certificate, _handler):
        publish(provider_home, port, certificate)
        result = probe_local_service(provider_home)
        assert result.listening and result.health_valid and result.pidfile_valid
        assert not result.credential_unproven
        other, _key = generate_identity()
        publish(provider_home, port, other)
        refused = probe_local_service(provider_home)
        assert refused.listening and not refused.health_valid and not refused.busy
