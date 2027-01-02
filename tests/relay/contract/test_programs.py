"""A program asks for its tools once, so it waits for the service or hears why there is none."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from itertools import pairwise

import pytest

from daecore.paths import program_connection_path
from daecore.relay_support import identity, protocol
from tests._helpers.held_files import move_when_free
from tests.relay.contract._page import PROGRAM, SAVING, saved_memory
from tests.relay.contract._peer import DISCOVERY, serving
from tests.relay.contract._process import WAIT, result

# The first request of older and newer MCP clients. A newer one that is refused falls back to the older.
OPENINGS = ['initialize', 'server/discover']
# What an update's old service answers, in this order.
PAUSED = {
    'drains': {'error': protocol.DRAIN_REFUSAL_ERROR},
    'is fenced': protocol.maintenance_refusal(reason='update'),
    'closed its read window': {'jsonrpc': '2.0', 'id': None, 'error': protocol.update_window_refusal(5)},
    # The release before the one that installs this relay may word it otherwise. The number stays.
    'is older and says less': {'jsonrpc': '2.0', 'id': None, 'error': {
        'code': protocol.MCP_TOOL_MAINTENANCE_ERROR_CODE, 'message': 'Daecore is updating'}},
}


@pytest.fixture(autouse=True)
def _nothing_listens(monkeypatch):
    """Where no service is scripted, the relay must not find a developer's own at the default port."""
    with socket.socket() as free:
        free.bind(('127.0.0.1', 0))
        monkeypatch.setenv('DAECORE_DAEMON_PORT', str(free.getsockname()[1]))


@pytest.fixture
def program(monkeypatch):
    monkeypatch.setenv('DAECORE_PROGRAM', '1')


WAITING_HELPS = {'retry_after_ms': protocol.RETRY_AFTER_MS}


def _refusal(relay, opening, cause, **facts):
    """What a program hears that opens a connection now, with the fields of ``cause``."""
    with relay.connect() as host:
        first = host.call(opening, 1)['error']
        # Asking for the tools anyway must not look like an installation that has none.
        assert host.call('tools/list', 2)['error']['data']['code'] == cause
    assert (first['code'], first['data']) == (-32000, protocol.refusal_fields(cause, **facts))
    return first['message']


@pytest.mark.parametrize('opening', OPENINGS)
def test_a_program_hears_that_daecore_is_turned_off(relay, program, opening):
    identity.user_sentinel_path(relay.home).write_bytes(b'{}')
    assert _refusal(relay, opening, 'turned_off') == f'{protocol.TURNED_OFF_NOTICE}.'


def _start_an_update(relay):
    lock = relay.home / protocol.UPDATE_LOCK_NAME
    lock.write_text(json.dumps({'state': 'active', 'pid': os.getpid()}), encoding='utf-8')
    return lock


def _still_waits(host, seconds):
    with pytest.raises(AssertionError, match='No reply'):
        host.read(wait=seconds)


@pytest.mark.parametrize('opening', OPENINGS)
def test_a_program_hears_that_an_update_is_still_running(relay, program, monkeypatch, opening):
    monkeypatch.setenv('DAECORE_SPAWN_TIMEOUT', '1')
    _start_an_update(relay)
    assert 'is updating' in _refusal(relay, opening, 'maintenance_active', **WAITING_HELPS)


@pytest.mark.parametrize(('opening', 'refusal'), zip(OPENINGS * 2, PAUSED.values(), strict=True), ids=PAUSED)
def test_a_program_outlasts_an_update(relay, program, monkeypatch, opening, refusal):
    """The old service refuses every request, then none answers, and then the new one does."""
    _start_an_update(relay)
    asked, kept_asking = [], threading.Event()

    def refuse(handler, _frame):
        asked.append(time.perf_counter())
        if len(asked) == 3:
            kept_asking.set()
        return handler.reply(refusal, status=503)

    with serving(relay) as peer:
        monkeypatch.setenv('DAECORE_DAEMON_PORT', str(peer.port))
        peer.respond = refuse
        published = relay.home / protocol.PIDFILE_NAME
        with relay.connect() as host:
            host.send(opening, 1)
            assert kept_asking.wait(WAIT)
            assert min(after - before for before, after in pairwise(asked)) >= 1, 'it pauses before it asks again'
            withheld = move_when_free(published, published.with_name('withheld'))
            _still_waits(host, 2)
            peer.respond = None
            withheld.rename(published)
            assert 'result' in host.read()
            assert host.call('tools/list', 2) == result(2, {'echo': 2})
            move_when_free(published, withheld)
            assert 'error' in host.call('tools/call', 3, name='recall'), 'only the first request waits'
            withheld.rename(published)


@pytest.mark.parametrize('turned_off', [False, True])
def test_a_program_stops_waiting_when_the_update_brings_no_service(relay, program, turned_off):
    lock = _start_an_update(relay)
    with relay.connect() as host:
        host.send('initialize', 1)
        _still_waits(host, 2)
        if turned_off:
            identity.user_sentinel_path(relay.home).write_bytes(b'{}')
        else:
            lock.unlink()
        reason = host.read()['error']['message']
    assert (protocol.TURNED_OFF_NOTICE if turned_off else 'did not start') in reason


def test_a_program_that_names_an_address_hears_nothing_about_the_installation(relay, program):
    with serving(relay) as peer:
        peer.respond = lambda handler, _frame: handler.reply(PAUSED['is fenced'], status=503)
        with relay.connect(url=peer.url) as host:
            assert 'did not start' not in host.call('initialize', 1)['error']['message']


@pytest.mark.parametrize('refusal', [None, *PAUSED.values()], ids=['no service', *PAUSED])
def test_an_agent_app_never_waits_for_an_update(relay, monkeypatch, refusal):
    _start_an_update(relay)
    with serving(relay) as peer:
        if refusal is None:
            (relay.home / protocol.PIDFILE_NAME).unlink()
        else:
            peer.respond = lambda handler, _frame: handler.reply(refusal, status=503)
        monkeypatch.setenv('DAECORE_DAEMON_PORT', str(peer.port))
        with relay.connect() as host:
            assert 'unavailable' in host.call('initialize', 1)['result']['instructions']
        assert len(peer.matching('server/discover')) <= 1


@pytest.mark.parametrize('opening', OPENINGS)
def test_a_program_hears_that_daecore_did_not_start(relay, program, opening):
    # The relay finds no Daecore to start here.
    assert 'did not start' in _refusal(relay, opening, 'not_ready', **WAITING_HELPS)


def test_an_agent_app_still_opens_without_a_service(relay):
    with relay.connect() as host:
        assert 'unavailable' in host.call('initialize', 1)['result']['instructions']
        assert host.call('tools/list', 2) == result(2, {'tools': []})


@pytest.mark.parametrize(('setting', 'marked'), [('1', True), ('yes', True), ('0', False), ('False', False), (None, False)])
def test_only_a_programs_requests_carry_its_mark(relay, monkeypatch, setting, marked):
    if setting is not None:
        monkeypatch.setenv('DAECORE_PROGRAM', setting)
    with serving(relay) as peer:
        with relay.connect(url=peer.url) as host:
            assert host.call('tools/call', 1, name='recall') == result(1, {'echo': 1})
        metas = [frame['params']['_meta'] for frame in peer.current.frames]
    assert len(metas) == 2
    assert [meta.get('daecore/program', False) for meta in metas] == [marked] * 2


def _run_the_page(relay, code, question='', **settings):
    """Run the page's code as a reader would. Its connection file has setup's shape and starts the relay under test."""
    entry = {name: value for name, value in relay.environment().items() if name.startswith('DAECORE_')}
    path = program_connection_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'mcpServers': {'daecore': {
        'command': relay.command[0], 'args': relay.command[1:], 'env': {**entry, 'DAECORE_PROGRAM': '1', **settings},
    }}}), encoding='utf-8')
    # A reader's Python writes to a pipe in the system's own encoding.
    env = {name: value for name, value in os.environ.items() if name not in {'PYTHONUTF8', 'PYTHONIOENCODING'}}
    done = subprocess.run([sys.executable, '-c', code, question], cwd=relay.workspace, env=env,
                          capture_output=True, text=True, encoding='utf-8', timeout=3 * WAIT)
    return done.returncode, done.stdout.replace('\r', ''), done.stderr


def _answering(reply):
    """A scripted service that gives one reply to every call."""
    def answer(handler, frame):
        fresh = {'resultType': 'complete', 'ttlMs': 0, 'cacheScope': 'private'}
        value = {
            'server/discover': {**DISCOVERY, **fresh},
            'tools/list': {**fresh, 'tools': [{'name': name, 'inputSchema': {'type': 'object'}}
                                              for name in ('recall', 'remember')]},
            'tools/call': {'resultType': 'complete', 'isError': 'error' in reply,
                           'content': [{'type': 'text', 'text': json.dumps(reply, ensure_ascii=False)}]},
        }[frame['method']]
        return handler.reply(result(frame['id'], value))
    return answer


@pytest.mark.parametrize('found', [True, False])
def test_the_pages_program_prints_what_recall_found(relay, found):
    from scripts import mcp_examples

    recorded = mcp_examples.recording(mcp_examples.EXAMPLES['recall'].capture)
    question = recorded['arguments']['query']
    items = [{**item, 'content': item['content'] + ' → ✓'} for item in recorded['reply']['items']] if found else []
    with serving(relay) as peer:
        peer.respond = _answering({**recorded['reply'], 'returned': len(items), 'items': items})
        status, printed, errors = _run_the_page(relay, PROGRAM, question, DAECORE_DAEMON_PORT=str(peer.port))
        [call] = peer.matching('tools/call')
    assert status == 0, errors[-2000:]
    assert printed == ''.join(f"{item['id']}\n{item['content']}\n\n" for item in items)
    assert (call['params']['name'], call['params']['arguments']) == ('recall', {'query': question})
    assert call['params']['_meta']['io.modelcontextprotocol/clientInfo']['name'] == 'ask-daecore'


@pytest.mark.parametrize('refused', [False, True])
def test_the_pages_save_shows_whether_daecore_took_it(relay, refused):
    reply = ({'outcome': 'refused', 'duration_ms': 1.0, 'error': {'code': 'invalid_request', 'message': 'The text is too long.'}}
             if refused else {'outcome': 'created', 'duration_ms': 1.0, 'id': 'mem_0123456789abcdef'})
    with serving(relay) as peer:
        peer.respond = _answering(reply)
        status, printed, errors = _run_the_page(relay, SAVING, DAECORE_DAEMON_PORT=str(peer.port))
        [call] = peer.matching('tools/call')
    assert status == 0, errors[-2000:]
    assert printed == ('The text is too long.\n' if refused else 'Saved as mem_0123456789abcdef\n')
    assert (call['params']['name'], call['params']['arguments']) == ('remember', saved_memory())


def test_the_pages_program_shows_the_reason_daecore_is_missing(relay):
    identity.user_sentinel_path(relay.home).write_bytes(b'{}')
    status, printed, errors = _run_the_page(relay, PROGRAM, 'Why did we choose SQLite?')
    assert status != 0 and not printed
    assert f'MCPError: {protocol.TURNED_OFF_NOTICE}.' in errors
