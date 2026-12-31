"""A service started after a planned stop answers reads at once and lets saves in once memory is checked.

The end of the user's session leaves the same record, in the short time the system gives.
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from daecore import paths, sqlite_identity
from daecore._exclusive_lock import acquire_exclusive
from daecore.daemon import drain, quiescence
from daecore.daemon_process import stop
from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.store import MemoryStore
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

    def end_session(self, *, seconds=30, on_exit=lambda: None):
        """End the user's session; for each exit the service asks for, its code and whether its record was there.

        A real exit ends the process. Here the routine returns, and the next start gets the state of a new process.
        """
        exits = []

        def leave(code):
            exits.append((code, self.record.exists()))
            on_exit()

        self._patch.setattr(stop, 'SESSION_END_SECONDS', seconds)
        stop.end_with_session(paths.home() / 'daemon.pid', exit_process=leave)
        lifecycle.close_serving()
        drain.reset_controller_for_tests()
        quiescence.reset_quiescence_controller_for_tests()
        return exits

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


def test_the_end_of_the_session_vouches_for_memory_another_connection_still_has_open(service, check):
    """The hourly check of file names keeps its own connection for minutes, and the session cannot wait for it."""
    check.release.set()
    serving = service.start()
    serving.memory_store().finish_check()
    assert service.save('Saved before the session ended.')['ok']
    with closing(MemoryStore(serving.config(), create=False)) as scan:
        assert len(scan.list_records()) == 2
        assert service.end_session() == [(0, True)]

    for event in (check.began, check.release, check.runs):
        event.clear()
    service.start()
    assert check.began.wait(10)
    assert service.saved() == ['Saved before the session ended.', SAVED]
    assert check.runs == ['daecore-store-check']


def test_a_session_that_ends_during_the_check_leaves_no_record(service, check):
    service.start()
    assert check.began.wait(10)
    assert service.end_session(on_exit=check.release.set) == [(0, False)]


def test_the_end_of_the_session_keeps_a_save_that_is_running(service, monkeypatch):
    began, release, commit = threading.Event(), threading.Event(), CanonicalDatabase.commit_remember

    def slow(self, *args, **options):
        began.set()
        assert release.wait(10)
        return commit(self, *args, **options)

    service.start().memory_store().finish_check()
    monkeypatch.setattr(CanonicalDatabase, 'commit_remember', slow)
    with ThreadPoolExecutor(max_workers=2) as pool:
        saving = pool.submit(service.save, 'Saved while the session ended.')
        assert began.wait(10)
        ending = pool.submit(service.end_session)
        time.sleep(.2)
        assert not ending.done()
        release.set()
        assert ending.result(20) == [(0, True)]
        saving.exception(20)  # Its reply may be lost with the process. What it saved may not.
    service.start()
    assert service.saved() == ['Saved while the session ended.', SAVED]


def test_a_reader_that_keeps_the_write_log_busy_costs_the_record_but_no_time(service):
    reading, done = threading.Event(), threading.Event()
    store = service.start().memory_store()
    store.finish_check()
    assert service.save('Saved before the session ended.')['ok']

    def read():
        with store.database.query_snapshot() as reader:
            assert reader.has_records()
            reading.set()
            assert done.wait(20)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(read)
        assert reading.wait(10)
        # Only this test goes on after the exit, so it lets the reader go then.
        assert service.end_session(seconds=.3, on_exit=done.set)[0] == (0, False)


def test_the_end_of_the_session_lets_a_stop_that_is_closing_memory_finish(service, monkeypatch):
    began, release, close = threading.Event(), threading.Event(), MemoryStore.close

    def slow(self):
        began.set()
        assert release.wait(10)
        close(self)

    service.start().memory_store().finish_check()
    monkeypatch.setattr(MemoryStore, 'close', slow)
    with ThreadPoolExecutor(max_workers=2) as pool:
        stopping = pool.submit(service.stop)
        assert began.wait(10)
        ending = pool.submit(service.end_session)
        time.sleep(.2)
        assert not ending.done()
        release.set()
        assert ending.result(20) == [(0, True)]
        stopping.result(20)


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
