"""Test the connection: parallel calls, timeouts, closing, forks and the relay's environment."""
from __future__ import annotations

import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from daecore_sdk import DaecoreError, connection
from daecore_sdk._entry import connection_file

from daecore.paths import program_connection_path
from tests.sdk._plans import SILENCE, reply


def _until(ready, seconds=10):
    deadline = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < deadline
        time.sleep(.02)


def _outcome(call):
    try:
        call()
    except DaecoreError as error:
        return error.code, error.unconfirmed
    return 'answered', False


def test_two_calls_run_at_once_and_the_rest_wait_their_turn(relay):
    relay.plan({'after': .2, **reply(id='mem_1')})
    with relay.connect() as memory, ThreadPoolExecutor(9) as threads:
        assert all(found['id'] == 'mem_1' for found in threads.map(memory.recall, '123456789'))
    assert len(relay.calls()) == 9 and relay.ended() == [2]


def test_a_timeout_ends_one_call_and_leaves_the_other_alone(relay):
    relay.plan(SILENCE, {'after': 1.2, **reply(id='mem_1')}, reply(id='mem_2'))
    with relay.connect() as memory, ThreadPoolExecutor(2) as threads:
        memory._timeout = 1
        lost = threads.submit(_outcome, lambda: memory.recall('first'))
        _until(lambda: relay.calls())
        memory._timeout = 20
        slow = threads.submit(memory.recall, 'second')
        assert lost.result() == ('timed_out', True)
        assert slow.result()['id'] == 'mem_1'
        assert memory.recall('third')['id'] == 'mem_2'
    first = relay.heard('tools/call')[0]['id']
    assert [frame['params'] for frame in relay.heard('notifications/cancelled')] == [{'requestId': first}]


def test_a_call_that_never_got_its_turn_did_not_run(relay):
    relay.plan(SILENCE)
    with relay.connect() as memory, ThreadPoolExecutor(2) as threads:
        for _ in range(2):
            threads.submit(_outcome, lambda: memory.recall('x'))
        _until(lambda: len(relay.calls()) == 2)
        memory._timeout = .2
        assert _outcome(lambda: memory.recall('y')) == ('timed_out', False)
        memory.close()
    assert len(relay.calls()) == 2


def _press_ctrl_c():
    if os.name == 'nt':
        import _thread

        _thread.interrupt_main()
    else:
        os.kill(os.getpid(), signal.SIGINT)


def test_ctrl_c_ends_a_call_at_once_and_the_connection_goes_on(relay):
    relay.plan(SILENCE, reply(id='mem_1'))
    with relay.connect() as memory:
        press = threading.Thread(target=lambda: (_until(relay.calls), _press_ctrl_c()))
        press.start()
        # If Ctrl+C does not end the call, this closes the connection after 10 seconds, and the test fails below.
        too_late = threading.Timer(10, memory.close)
        too_late.start()
        with pytest.raises(KeyboardInterrupt):
            memory.recall('x')
        too_late.cancel()
        press.join()
        assert memory.recall('y')['id'] == 'mem_1'
    assert len(relay.heard('notifications/cancelled')) == 1


def test_closing_ends_the_calls_that_run_and_those_that_wait(relay):
    relay.plan(SILENCE)
    memory = relay.connect()
    with ThreadPoolExecutor(3) as threads:
        calls = [threads.submit(_outcome, lambda: memory.recall('x')) for _ in range(3)]
        _until(lambda: len(relay.calls()) == 2)
        memory.close()
        assert sorted(call.result() for call in calls) == [('closed', False), ('closed', True), ('closed', True)]
    assert len(relay.ended()) == 1 and len(relay.heard('notifications/cancelled')) >= 2
    assert _outcome(lambda: memory.recall('x')) == ('closed', False)
    memory.close()


def test_a_relay_that_does_not_end_by_itself_is_stopped(relay):
    relay.plan(reply(), stays=True)
    relay.connect().close()
    assert relay.ended() == []


def test_the_next_call_after_a_lost_relay_starts_a_new_one(relay):
    relay.plan({'end': 'Gone.'})
    with relay.connect() as memory:
        assert _outcome(lambda: memory.recall('x')) == ('connection_lost', True)
        relay.plan(reply(id='mem_1'))
        assert memory.recall('x')['id'] == 'mem_1'
    assert len(relay.started()) == 2


def test_a_command_that_does_not_start_is_a_lost_connection(tmp_path):
    from daecore_sdk import Daecore

    with pytest.raises(DaecoreError, match='did not start') as caught:
        Daecore('test', connection={'command': str(tmp_path / 'missing'), 'args': [], 'env': {}})
    assert (caught.value.code, caught.value.unconfirmed) == ('connection_lost', False)


def test_the_relay_gets_the_entrys_settings_and_not_the_programs(relay, monkeypatch, tmp_path):
    for name, value in {'DAECORE_HOME': 'elsewhere', 'DAECORE_CLIENT_NAME': 'somebody', 'SOME_API_KEY': 'secret',
                        'XDG_RUNTIME_DIR': '/run/user/1'}.items():
        monkeypatch.setenv(name, value)
    relay.plan(reply())
    relay.connect(env={'DAECORE_PROGRAM': '1'}, workspace=tmp_path).close()
    (started,) = relay.started()
    given = started['environment']
    assert given['DAECORE_PROGRAM'] == '1' and given['XDG_RUNTIME_DIR'] == '/run/user/1' and given['PATH'] == os.environ['PATH']
    assert not {'DAECORE_HOME', 'DAECORE_CLIENT_NAME', 'SOME_API_KEY'} & set(given)
    assert os.path.samefile(started['folder'], tmp_path)


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='Windows has no fork')
@pytest.mark.parametrize('busy', [False, True])
def test_a_forked_child_gets_a_connection_of_its_own(relay, busy):
    relay.plan(*([{'after': 1, **reply(id='slow')}] if busy else []), reply(id='mem_1'))
    memory = relay.connect()
    with ThreadPoolExecutor(1) as threads:
        slow = threads.submit(memory.recall, 'slow') if busy else None
        if busy:
            _until(relay.calls)
        child = os.fork()
        if child == 0:
            status = 1
            try:
                status = 0 if memory.recall('child')['id'] in {'mem_1', 'slow'} else 2
                time.sleep(1.5)
                memory.close()
            finally:
                os._exit(status)
        assert memory.recall('parent')['id'] == 'mem_1'
        assert slow is None or slow.result()['id'] == 'slow'
    _until(lambda: len(relay.started()) == 2)
    memory.close()
    # The parent's relay has exited, although the child is still running.
    assert len(relay.ended()) == 1
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    assert len(relay.ended()) == 2


@pytest.mark.parametrize('variables', [{}, {'XDG_DATA_HOME': 'data', 'LOCALAPPDATA': 'local'}, {'XDG_DATA_HOME': '', 'LOCALAPPDATA': ''}])
@pytest.mark.parametrize('platform', [None, 'darwin', 'linux'])
def test_the_sdk_and_daecore_name_the_same_file(monkeypatch, tmp_path, variables, platform):
    if platform and os.name == 'nt':
        pytest.skip('this platform has one place')
    if platform:
        monkeypatch.setattr(sys, 'platform', platform)
    for name in ('XDG_DATA_HOME', 'LOCALAPPDATA'):
        monkeypatch.delenv(name, raising=False)
    for name, value in variables.items():
        monkeypatch.setenv(name, value and str(tmp_path / value))
    assert connection_file() == program_connection_path()


ENTRY = '{"mcpServers": {"daecore": {"command": "relay", "args": ["--x"], "env": {"DAECORE_PROGRAM": "1"}}}}'


@pytest.fixture
def file(monkeypatch, tmp_path):
    monkeypatch.setattr('daecore_sdk._entry.connection_file', lambda: tmp_path / 'mcp.json')
    return tmp_path / 'mcp.json'


@pytest.mark.parametrize(('text', 'entry'), [
    (ENTRY, {'command': 'relay', 'args': ['--x'], 'env': {'DAECORE_PROGRAM': '1'}}),
    ('{"mcpServers": {"daecore": {"command": "my-relay"}}}', {'command': 'my-relay', 'args': [], 'env': {}}),
])
def test_a_framework_gets_the_entry(file, text, entry):
    file.write_text(text, encoding='utf-8')
    assert connection() == entry


@pytest.mark.parametrize('text', [None, '', '[]', '{"mcpServers": {}}', '{"mcpServers": {"daecore": {"url": "x"}}}',
                                  '{"mcpServers": {"daecore": {"command": ""}}}',
                                  '{"mcpServers": {"daecore": {"command": "x", "env": null}}}', ENTRY.replace('"--x"', '1')])
def test_a_missing_or_unusable_file_says_what_to_run(file, text):
    if text is not None:
        file.write_text(text, encoding='utf-8')
    with pytest.raises(DaecoreError, match='daecore setup') as caught:
        connection()
    assert (caught.value.code, caught.value.action_by) == ('not_set_up', 'operator')
    assert str(file) in caught.value.message
