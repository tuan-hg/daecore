"""A service started after a planned stop answers reads at once and lets saves in once memory is checked."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from daecore import sqlite_identity
from daecore._exclusive_lock import acquire_exclusive
from daecore.relay_support import protocol
from daecore.request_deadline import REPLY_RESERVE
from daecore.server import boot as server_boot
from daecore.server import lifecycle
from daecore.storage.database import open_encrypted_db
from tests._helpers.boot import boot_stages
from tests._helpers.replies import shown_packet
from tests._server_test_helpers import _BASIC_TOML, close_server, configured_server

SAVED = 'The parser owns escapes.'


class Service:
    """One home whose service starts and stops as the daemon does, without its models or file watchers."""

    def __init__(self, monkeypatch):
        self._patch = monkeypatch
        self.tools = configured_server(_BASIC_TOML)[0].mcp._tool_manager
        self.store = None

    def start(self, **options):
        serving = lifecycle.get_context()
        self._patch.setattr(serving.readiness, 'begin', lambda **_kwargs: None)
        run = serving.run_background
        self._patch.setattr(serving, 'run_background',
                            lambda name, operation: name == 'daecore-store-check' and run(name, operation))
        server_boot.common_boot(**options)
        if (store := serving._memory_store) is not None:
            self.store = store.database
        return serving

    def stop(self):
        lifecycle.close_serving()

    def call(self, name, **arguments):
        packet = shown_packet(self.tools.get_tool(name).fn(**arguments))
        packet.pop('duration_ms')
        return packet

    def save(self, content):
        return self.call('remember', content=content, model=None)

    def saved(self):
        return sorted(record.content for record in lifecycle.get_context().memory_store().list_records())

    @property
    def record(self):
        return self.store.store_path.with_name('.store.stopped.json')

    def damage(self):
        """Break one row's own rule, which only the whole-store check sees."""
        with closing(open_encrypted_db(self.store.store_path, self.store._key, durability='full')) as conn:
            conn.execute('PRAGMA ignore_check_constraints=ON')
            conn.execute("INSERT INTO projection_outbox(record_id,op,enqueued_at) VALUES ('untyped','upsert','t')")
            conn.commit()


@pytest.fixture
def service(monkeypatch):
    value = Service(monkeypatch)
    value.start()
    value.memory_id = value.save(SAVED)['id']
    value.stop()
    yield value
    close_server()


@pytest.fixture
def check(monkeypatch):
    """Hold the row check of every start until released."""
    began, release, runs = threading.Event(), threading.Event(), []
    verify = sqlite_identity.require_database_integrity

    def held(connection):
        runs.append(threading.current_thread().name)
        began.set()
        assert release.wait(30)
        verify(connection)

    monkeypatch.setattr(sqlite_identity, 'require_database_integrity', held)
    yield type('Check', (), {'began': began, 'release': release, 'runs': runs})
    release.set()


def test_a_start_after_a_planned_stop_reads_at_once_and_saves_after_the_check(service, check, monkeypatch):
    assert service.record.exists()
    serving = service.start()
    assert check.began.wait(10) and not service.record.exists()
    assert service.saved() == [SAVED]
    assert service.call('browse')['ok']

    with monkeypatch.context() as hurry:
        hurry.setattr(protocol, 'TOOL_TIMEOUT_SEC', REPLY_RESERVE + .5)
        refused = service.save('Saved during the check.')
    assert (refused['ok'], refused['code'], refused['retryable']) == (False, 'memory_store_busy', True)
    assert 'This attempt did not apply the requested change' in json.dumps(refused)
    assert service.saved() == [SAVED]

    check.release.set()
    serving.memory_store().finish_check()
    assert service.save('Saved during the check.')['ok']
    assert service.saved() == ['Saved during the check.', SAVED]
    assert check.runs == ['daecore-store-check']


def test_a_waiting_save_leaves_the_retry_slots_free(service, check):
    """Edits share a few slots, so one that waited in its slot would hold up another that needs it."""
    slots = service.start().memory_store()._access_home / '.mutation-requests'
    assert check.began.wait(10)
    with ThreadPoolExecutor(max_workers=1) as agent:
        saving = agent.submit(service.save, 'Saved once the check is over.')
        with pytest.raises(TimeoutError):
            saving.result(.5)
        for slot in slots.glob('*.lock'):
            with acquire_exclusive(slot):
                pass
        check.release.set()
        assert saving.result(20)['ok']


def test_a_start_after_a_crash_checks_memory_before_it_serves(service, check):
    service.record.unlink()
    check.release.set()
    serving = service.start()
    assert check.runs == [threading.current_thread().name]
    assert not serving.memory_store().check_owed


def test_a_stdio_server_checks_first_and_leaves_the_record_for_the_service(service, check):
    check.release.set()
    serving = service.start(start_lifecycle_services=False)
    assert not serving.memory_store().check_owed and len(check.runs) == 1
    assert service.record.exists()


def test_a_service_stopped_during_the_check_stops_promptly_and_leaves_no_record(service, monkeypatch):
    began = threading.Event()

    def endless(connection):
        began.set()
        connection.execute(
            'WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) SELECT count(*) FROM n').fetchone()

    monkeypatch.setattr(sqlite_identity, 'require_database_integrity', endless)
    service.start()
    assert began.wait(10)
    service.stop()  # This refuses when its work has not ended in time.
    assert not service.record.exists()


def test_the_next_stop_vouches_for_the_store_again(service):
    for _ in range(2):
        service.start().memory_store().finish_check()
        assert not service.record.exists()
        service.stop()
        assert service.record.exists()


def test_startup_times_the_check_beside_the_first_reads(service):
    before = len(boot_stages())
    serving = service.start()
    serving.memory_store().finish_check()
    service.stop()
    assert [stage for stage in boot_stages()[before:] if stage.startswith('memory_store')] == [
        'memory_store_admission', 'memory_store_open', 'memory_store_check', 'memory_store_validate']


def _outcomes(service):
    """What each tool answers, or the failure it raises for the transport to report."""
    memory = {'id': service.memory_id, 'memory_revision': 'mrv2_' + '0' * 32}
    calls = {
        'browse': {}, 'fetch_stats': {}, 'recent_context': {}, 'health': {},
        'recall': {'query': 'parser escapes'},
        'inspect': {'id': service.memory_id},
        'remember': {'content': 'Nothing is saved to a damaged store.', 'model': None},
        'annotate_memory': {'content': 'Nothing is added.', 'model': None, **memory},
        'correct_memory': {'operation': 'retire', 'targets': [memory], 'correction_reason': 'None.', 'model': None},
    }
    outcomes = {}
    for name, arguments in calls.items():
        try:
            outcomes[name] = service.call(name, **arguments)
        except Exception as exc:  # noqa: BLE001 - the failure itself is the outcome compared
            outcomes[name] = type(exc).__name__, str(exc)
    return outcomes


def test_damage_found_after_the_start_is_reported_as_if_found_before_it(service, check):
    """Every tool gives the reply it gives when a start finds the same damage before it serves."""
    check.release.set()
    store = service.start().memory_store()
    store.finish_check()
    service.stop()
    service.damage()
    service.start()
    expected = _outcomes(service)
    service.stop()
    assert not service.record.exists()

    store.record_planned_stop()
    check.release.clear()
    serving = service.start()
    projector = serving._outbox_drainer._thread
    check.release.set()
    projector.join(10)
    assert not projector.is_alive()  # Nothing goes on reading the damaged store in the background.
    assert (serving._memory_store, serving._outbox_drainer) == (None, None)
    assert _outcomes(service) == expected
    service.stop()
    assert not service.record.exists()


def test_only_a_failed_check_gives_up_the_store(service, monkeypatch):
    """The pass that decodes every memory may fail and the checked store goes on serving, as at any other start."""
    from daecore.memory.store import MemoryStore

    tried, listed = threading.Event(), MemoryStore.list_records

    def failing(self, **options):
        if threading.current_thread().name == 'daecore-store-check':
            tried.set()
            raise RuntimeError('a memory could not be read')
        return listed(self, **options)

    monkeypatch.setattr(MemoryStore, 'list_records', failing)
    serving = service.start()
    store = serving.memory_store()
    assert tried.wait(10)
    service.stop()
    assert store.database is service.store and service.record.exists()
