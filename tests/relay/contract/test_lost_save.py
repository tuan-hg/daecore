"""A real service that dies right after saving: the caller hears that the change may be saved, and can ask again."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from daecore.relay_support.protocol import refusal_fields
from tests.relay.contract.test_abandoned_start import HeldService, _installation

# It ends between saving a change and answering, once for each time the test asks.
_DYING_SERVICE = '''
import os, runpy, sys
from pathlib import Path
from daecore.memory.canonical.retry_outcomes import MutationInvocation
folder, complete = Path(__file__).parent, MutationInvocation.complete
(folder / f'started-{os.getpid()}').touch()
def save_and_die(self, *args):
    complete(self, *args)
    if (folder / 'die').exists():
        (folder / 'die').unlink()
        os._exit(3)
MutationInvocation.complete = save_and_die
sys.argv[0] = os.environ['HELD_SERVICE']
runpy.run_path(sys.argv[0], run_name='__main__')
'''


class DyingService(HeldService):
    program = _DYING_SERVICE

    def die_after_the_next_save(self):
        (self.folder / 'die').touch()


def _answer(host, rid, name, **arguments):
    """The answer to one call, which can wait for a service to start."""
    host.send('tools/call', rid, name=name, arguments=arguments)
    while (frame := host.read(wait=90)).get('id') != rid:
        assert 'method' in frame, frame
    return frame


def _packet(answer):
    return json.loads(answer['result']['content'][0]['text'])


@pytest.mark.e2e
def test_a_save_whose_answer_is_lost_is_reported_and_not_made_twice(relay, tmp_path, pytestconfig, reference_command):
    site = Path(reference_command[0]).parents[2] if pytestconfig.getoption('--relay-wheel') else None
    service = DyingService(tmp_path / 'bin')
    save = {'model': 'offline-test', 'content': 'The nightly build signs every program before its upload.'}
    try:
        with relay.connect(env=_installation(relay, service, site=site)) as host:
            host.call('initialize', 1, clientInfo={'name': 'fixture', 'version': '1'})
            host.send('notifications/initialized')
            assert _packet(_answer(host, 2, 'health'))['outcome']
            service.die_after_the_next_save()
            lost = _answer(host, 3, 'remember', **save)['error']
            assert lost['data'] == refusal_fields('not_answered', unconfirmed=True)
            again = _packet(_answer(host, 4, 'remember', **save))
            assert (again['outcome'], again['retry']['replayed']) == ('created', True), again
            found = _packet(_answer(host, 5, 'browse', query={'where': {'contains': 'nightly build'}}))
            assert [item['id'] for item in found['items']] == [again['id']]
        assert len(service.starts()) == 2
    finally:
        service.stop()
