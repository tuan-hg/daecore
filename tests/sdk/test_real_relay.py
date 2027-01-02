"""Test the SDK with the real relay, once with a fake service and once with a real one that has no models."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from daecore_sdk import Daecore, DaecoreError
from daecore_sdk._session import Session

from daecore import __version__ as source_version
from daecore.relay_support.protocol import refusal_fields
from tests.relay.contract._native import source_command
from tests.relay.contract._peer import DISCOVERY, MCP, serving
from tests.relay.contract._process import Relay, result
from tests.relay.contract.test_abandoned_start import HeldService, _installation
from tests.relay.contract.test_lost_save import DyingService

_WAIT_BEFORE_RETRY = Session.wait_before_retry


@pytest.fixture
def relay(tmp_path):
    return Relay(source_command(), tmp_path)


@pytest.fixture(autouse=True)
def _accept_the_source(monkeypatch):
    """Accept the source version. It keeps the last release's number, which the SDK may already reject as too old."""
    monkeypatch.setattr('daecore_sdk._session.OLDEST_DAECORE', source_version)


def connect(relay, env, app='sdk-test', **options) -> Daecore:
    program, *args = relay.command
    return Daecore(app, workspace=relay.workspace, connection={'command': program, 'args': args, 'env': env}, **options)


def _packet(**fields):
    return {'content': [{'type': 'text', 'text': json.dumps({'outcome': 'created', 'duration_ms': 1.0, **fields})}]}


def test_a_save_whose_reply_is_lost_is_delivered_once(relay, monkeypatch):
    """This also checks that the program's own DAECORE_ variables do not replace the ones in the connection file."""
    monkeypatch.setenv('DAECORE_DAEMON_URL', 'https://127.0.0.1:9/mcp')
    monkeypatch.setenv('DAECORE_CLIENT_NAME', 'somebody-else')
    saved = []

    def save(handler, frame):
        if frame['method'] != 'tools/call':
            return False
        saved.append(frame['params'])
        if len(saved) == 1:
            handler.close_connection = True
            return True
        return handler.reply(result(frame['id'], _packet(id='mem_1', retry={'replayed': True})))

    with serving(relay) as peer:
        peer.respond = save
        with connect(relay, {**relay.environment(peer.url), 'DAECORE_PROGRAM': '1'}) as memory:
            with pytest.raises(DaecoreError) as lost:
                memory.remember('We sign every build.', model=None)
            assert lost.value.reply == refusal_fields('not_answered', unconfirmed=True)
            assert len(saved) == 1
            assert memory.remember('We sign every build.', model=None)['retry']['replayed'] is True
    first, second = saved
    assert first['arguments'] == second['arguments'] == {'content': 'We sign every build.', 'model': None}
    for call in saved:
        assert call['_meta'][MCP + 'clientInfo']['name'] == 'sdk-test'
        assert call['_meta']['daecore/program'] is True


def test_an_update_that_runs_keeps_the_program_waiting(relay):
    """During an update, Daecore tells the SDK how long to wait. The SDK then sends the same call again."""
    from daecore.relay_support.protocol import update_window_refusal

    asked = []

    def update(handler, frame):
        if frame['method'] == 'server/discover':
            return handler.reply(result(frame['id'], DISCOVERY))
        asked.append(frame['params']['name'])
        if len(asked) == 1:
            return handler.reply({'jsonrpc': '2.0', 'id': frame['id'], 'error': update_window_refusal(1)})
        return handler.reply(result(frame['id'], _packet(id='mem_1')))

    with serving(relay) as peer:
        peer.respond = update
        with connect(relay, relay.environment(peer.url)) as memory:
            began = time.monotonic()
            assert memory.remember('x', model=None)['id'] == 'mem_1'
            assert time.monotonic() - began >= 1
    assert asked == ['remember', 'remember']


@pytest.mark.e2e
def test_a_program_outlasts_a_slow_start_and_shares_what_it_saves(relay, tmp_path, monkeypatch):
    """The relay stops waiting before the service is ready. The SDK keeps trying until it is."""
    service = HeldService(tmp_path / 'bin')
    # The relay waits 6 seconds for the service. The service may take three times as long.
    env = {**_installation(relay, service), 'DAECORE_PROGRAM': '1', 'DAECORE_SPAWN_TIMEOUT': '6'}
    refusals = []
    monkeypatch.setattr(Session, 'wait_before_retry', lambda session, error, deadline: (
        refusals.append(error.code), _WAIT_BEFORE_RETRY(session, error, deadline)))
    try:
        with ThreadPoolExecutor(1) as threads:
            opening = threads.submit(connect, relay, env)
            deadline = time.monotonic() + 60
            while not refusals:
                assert time.monotonic() < deadline and not opening.done()
                time.sleep(.1)
            service.go_on()
            with opening.result() as memory:
                assert set(refusals) == {'not_ready'}
                saved = memory.remember('The nightly build signs every program.', model=None)
                with pytest.raises(DaecoreError) as refused:
                    memory.recent_context(since='not a day')
                assert (refused.value.code, refused.value.field) == ('invalid_request', 'since')
                with connect(relay, env, app='another program') as other:
                    found = other.browse(query={'where': {'contains': 'nightly build'}, 'include': ['full_text']})
                    (item,) = found['items']
                    assert item['id'] == saved['id'] and item['created_by'] == {'client': 'sdk-test'}
                    read = other.inspect(saved['id'])
                    assert read['content'] == 'The nightly build signs every program.'
                    with pytest.raises(KeyError, match=f'Daecore {source_version}'):
                        read['retired_at']
                pages = list(memory.pages(memory.recent_context, id_prefix=['mem_']))
                assert [each['id'] for page in pages for each in page['items']] == [saved['id']]
    finally:
        service.stop()


@pytest.mark.e2e
def test_a_service_that_dies_after_saving_saves_once(relay, tmp_path):
    service = DyingService(tmp_path / 'bin')
    try:
        with connect(relay, {**_installation(relay, service), 'DAECORE_PROGRAM': '1'}) as memory:
            service.die_after_the_next_save()
            with pytest.raises(DaecoreError) as lost:
                memory.remember('The nightly build signs every program.', model=None)
            assert (lost.value.code, lost.value.unconfirmed, lost.value.retryable) == ('not_answered', True, True)
            again = memory.remember('The nightly build signs every program.', model=None)
            assert again['retry']['replayed'] is True
            found = memory.browse(query={'where': {'contains': 'nightly build'}})
            assert [item['id'] for item in found['items']] == [again['id']]
    finally:
        service.stop()
