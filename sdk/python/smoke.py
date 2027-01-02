"""Test the installed package without Daecore. The script starts itself a second time as a stand-in for the relay."""
import json
import os
import sys
import tempfile
import threading
import time
from importlib.metadata import requires
from importlib.resources import files
from pathlib import Path

SERVER = 'io.modelcontextprotocol/serverInfo'


def play_relay(log: str, version: str) -> None:
    """Answer requests. The query `silence` gets no answer, and `busy` gets an error the first time."""
    asked = set()
    for line in sys.stdin.buffer:
        frame = json.loads(line)
        call = frame['params'].get('arguments', {}).get('query')
        with open(log, 'a', encoding='utf-8') as file:
            file.write(f'{frame["method"]} {call}\n')
        if call == 'silence' or 'id' not in frame:
            continue
        reply = {'outcome': 'served', 'items': [{'id': 'mem_1', 'content': 'We sign every build. 🗝'}], 'returned': 1}
        answer = {'result': {'_meta': {SERVER: {'version': version}}, 'content': [{'text': json.dumps(reply)}]}}
        if call == 'busy' and call not in asked:
            answer = {'error': {'message': 'Busy.', 'data': {
                'code': 'busy', 'retryable': True, 'action': 'Wait.', 'action_by': 'agent', 'retry_after_ms': 50}}}
        asked.add(call)
        sys.stdout.buffer.write(json.dumps({'jsonrpc': '2.0', 'id': frame['id'], **answer}).encode() + b'\n')
        sys.stdout.buffer.flush()


def check(folder: Path) -> None:
    from daecore_sdk import Daecore, DaecoreError
    from daecore_sdk._version import MADE_FROM

    log = folder / 'log'
    entry = {'command': sys.executable, 'args': [__file__, 'relay', str(log), MADE_FROM], 'env': {}}

    def failure(call):
        try:
            call()
        except DaecoreError as error:
            return error.code, error.unconfirmed
        raise AssertionError('no failure')

    assert not requires('daecore-sdk'), 'the package needs nothing else'
    assert files('daecore_sdk').joinpath('py.typed').is_file(), 'type checkers read the types'
    with Daecore('smoke', connection=entry, timeout=10) as memory:
        found = memory.recall('why')
        assert found['items'][0]['content'] == 'We sign every build. 🗝'
        assert memory.recall('busy')['returned'] == 1
        ended = []
        unanswered = threading.Thread(target=lambda: ended.append(failure(lambda: memory.recall('silence'))))
        unanswered.start()
        while 'silence' not in log.read_text(encoding='utf-8'):
            time.sleep(.02)
        if hasattr(os, 'fork'):
            # Another thread is waiting for an answer during the fork. The child must still be able to make its own calls.
            child = os.fork()
            if child == 0:
                os._exit(0 if memory.recall('child')['returned'] == 1 else 1)
            assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
        assert memory.recall('parent')['returned'] == 1
        began = time.monotonic()
        memory.close()
        unanswered.join()
        assert time.monotonic() - began < 5 and ended == [('closed', True)], ended
    with Daecore('smoke', connection=entry, timeout=1) as memory:
        assert failure(lambda: memory.recall('silence')) == ('timed_out', True)
    asked = log.read_text(encoding='utf-8').splitlines()
    assert asked.count('tools/call busy') == 2 and asked.count('tools/call silence') == 2, asked


if __name__ == '__main__':
    if sys.argv[1:2] == ['relay']:
        play_relay(*sys.argv[2:])
    else:
        with tempfile.TemporaryDirectory() as directory:
            check(Path(directory))
        print(f'daecore-sdk works on Python {sys.version.split()[0]}, {sys.platform}')
