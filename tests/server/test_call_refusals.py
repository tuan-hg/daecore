"""Every cause that turns a call away or ends it, met through the service's own HTTP application.

Real: the application with its ticket check, the MCP library, the request layer, the guard and the tools.
Planted: each cause, at the place that finds it. ``tests/relay/contract`` drives the relay's own causes.
"""
from __future__ import annotations

import functools
import json
import re
import shlex
import threading
import time
from contextlib import closing, contextmanager

import anyio.from_thread
import httpx
import pytest

from daecore._exclusive_lock import (
    ExecutionQueueLockError,
    LifecycleLockError,
    OperationAdmissionLockError,
)
from daecore.relay_support import protocol
from daecore.server.lifecycle import get_context
from daecore.server.refusals import CALL_CODES, LOOK_FIRST, failure_codes, next_step
from daecore.server.tool_calls import worker
from tests._helpers.deadlines import use_call_clock
from tests._server_test_helpers import _BASIC_TOML, close_server, configured_server
from tests.relay.contract.test_delivery import MEANWHILE
from tests.server._auth_support import ticket_header
from tests.server.test_read_refusals import CASES as REPORTED_CAUSES
from tests.server.test_read_refusals import _settle
from tests.server.test_update_read_window import mcp_request

SECRET = 'refusal-test'
BODY = 'The release build signs every program before it is uploaded.'


class Service:
    """The service's application as a program reaches it, one request at a time."""

    def __init__(self, portal, client, registry):
        self._portal, self._client, self._registry = portal, client, registry

    def send(self, method, params, *, ticket=True):
        frame, standard = mcp_request(1, method, params)
        sent = {**standard, **(ticket_header(self._registry, SECRET) if ticket else {})}
        response = self._portal.call(functools.partial(self._client.post, '/mcp', json=frame, headers=sent))
        if 'text/event-stream' not in response.headers['content-type']:
            return response.json()
        frames = [json.loads(line.removeprefix('data:')) for line in response.text.splitlines() if line.startswith('data:')]
        return next(row for row in frames if row.get('id') == 1)

    def call(self, tool, *, meta=None, **arguments):
        return self.send('tools/call', {'name': tool, 'arguments': arguments, **({'_meta': meta} if meta else {})})

    def save(self, **changes):
        return self.call('remember', **{'content': BODY, 'model': None, **changes})


@pytest.fixture
def service():
    from daecore.daemon.attachments import AttachmentRegistry, install_registry
    from daecore.server import application

    configured_server(_BASIC_TOML)
    registry = install_registry(AttachmentRegistry())
    registry.install_attach_token(SECRET)
    app = application.create_application().streamable_http_app()
    with anyio.from_thread.start_blocking_portal() as portal, \
            portal.wrap_async_context_manager(app.router.lifespan_context(app)), \
            portal.wrap_async_context_manager(httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url='http://127.0.0.1:7424', timeout=60)) as client:
        yield Service(portal, client, registry)
    close_server()


def failure(answer: dict) -> dict:
    """What a program reads of a failed call: the error's data or, in a tool's own reply, its error object."""
    if 'error' in answer:
        return answer['error']['data'] | {'message': answer['error']['message']}
    assert answer['result'].get('isError') is True, answer
    return json.loads(answer['result']['content'][0]['text'])['error']


def saved() -> list[str]:
    """The text of every memory in the store."""
    from daecore.memory.store import MemoryStore

    with closing(MemoryStore(get_context().config())) as store:
        return [record.content for record in store.list_records()]


def audit_rows() -> list[dict]:
    from daecore.paths import home

    log = home() / 'mcp_events.jsonl'
    rows = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()] if log.exists() else []
    return [row for row in rows if row['kind'] in {'read_audit', 'write_audit'}]


# ---- What plants each cause, for a call of any tool that reads or saves memory.

def _switch(state):
    return lambda monkeypatch: monkeypatch.setattr('daecore.enablement.sentinel_state', lambda *, scope: state)


def _maintenance(_monkeypatch):
    from daecore.daemon.quiescence import get_quiescence_controller

    get_quiescence_controller().request_quiescence('an update')


def _admission(answer):
    """Another holder keeps the admission lease, or its lock fails."""
    def plant(monkeypatch):
        def acquire(**_options):
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr('daecore.operations.admission.acquire_operation_admission_lease', acquire)
    return plant


def _barrier(name, answer):
    def plant(monkeypatch):
        from daecore.operations import barriers

        monkeypatch.setattr(barriers.installed(), name, answer, raising=True)
    return plant


def _another_account():
    from daecore.lifecycle_gate import MaintenanceDecision
    from daecore.private_files import ControlCustodyError

    return MaintenanceDecision(active=True, cause=ControlCustodyError('refused', 'a control folder', 'write'))


def _set_aside(monkeypatch):
    from daecore.home_pointer import SetAsideHome
    from daecore.paths import home

    monkeypatch.setattr('daecore.home_pointer.set_aside_home', lambda: SetAsideHome(home(), None))


def _unregistered(monkeypatch):
    monkeypatch.setattr('daecore.operations.registry.MCP_ENTRYPOINT_OPERATION_TYPES', {})


def _stopping(monkeypatch):
    from daecore.server.work import ServingClosed

    @contextmanager
    def request():
        raise ServingClosed('the daemon is stopping; retry after it restarts')
        yield

    monkeypatch.setattr(get_context(), 'request', request)


def _unsafe_drive(monkeypatch):
    from daecore.storage.database import StoreFsUnsafeError

    def refuse(_config):
        raise StoreFsUnsafeError('rule=drive-remote')

    monkeypatch.setattr('daecore.storage.database.ensure_active_config_filesystems', refuse)


def _cold(component, *, downloading=False):
    def plant(monkeypatch):
        from daecore.server.readiness import PHASE_READY, POSTURE_FULL

        _settle(PHASE_READY, posture=POSTURE_FULL)
        monkeypatch.setattr(get_context(), 'cold_component', lambda: component)
        monkeypatch.setattr(get_context(), 'start_warm', lambda: None)
        monkeypatch.setattr('daecore.inference.model_status.models_staging_in_progress', lambda: downloading)
    return plant


def _body(act):
    """What happens in the worker just before the tool's own body."""
    def plant(monkeypatch):
        @contextmanager
        def before(*_args):
            act()
            yield

        monkeypatch.setattr('daecore.memory.publication.preparation_scope', before)
    return plant


def _crash():
    raise RuntimeError('a detail of the crash')


PLANTS = {
    'turned_off': _switch('disabled'),
    'on_off_unreadable': _switch('indeterminate'),
    'maintenance_active': _maintenance,
    'admission_busy': _admission(None),
    'operation_lock_failed': _admission(OperationAdmissionLockError('test', 13)),
    'lifecycle_lock_failed': _admission(LifecycleLockError('test', 13)),
    'execution_queue_lock_failed': _admission(ExecutionQueueLockError('test', 13)),
    'home_set_aside': _set_aside,
    'control_unsafe': _barrier('fence', _another_account),
    'uninstall_pending': _barrier('interrupted_uninstall', lambda: 'an uninstall stopped halfway'),
    'operation_refused': _unregistered,
    'service_stopping': _stopping,
    'unsafe_filesystem': _unsafe_drive,
    'index_building': _cold('index'),
    'models_warming': _cold('reranker'),
    'models_downloading': _cold('reranker', downloading=True),
    'internal_error': _body(_crash),
    **{reported[0]: plant for plant, reported in REPORTED_CAUSES.values() if plant is not None},
}


def _recall(service):
    return service.call('recall', query='how is the release built?')


def _too_often(service):
    service.call('revert_correction', correction_id='corr_' + 'a' * 64, model=None)
    return service.call('revert_correction', correction_id='corr_' + 'a' * 64, model=None)


# A cause that lies in the request itself.
REQUESTS = {
    'invalid_arguments': lambda service: service.call('recall', question='how is the release built?'),
    'unknown_tool': lambda service: service.call('memorize', text=BODY),
    'unknown_method': lambda service: service.send('memories/list', {}),
    'invalid_request': lambda service: service.call('health', meta={protocol.TOOL_TIMEOUT_META_KEY: 'soon'}),
    'not_authenticated': lambda service: service.send('tools/call', {'name': 'health', 'arguments': {}}, ticket=False),
}


@contextmanager
def _out_of_time(monkeypatch):
    """A call's body has started and still runs when its time is over. It ends with the block."""
    entered, release, offset, wait = threading.Event(), threading.Event(), [0.0], worker.wait

    def hold():
        entered.set()
        release.wait(30)

    def expire_once_started(futures, **_options):
        assert entered.wait(30)
        offset[0] = 60.0
        return wait(futures, timeout=.001)

    _body(hold)(monkeypatch)
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30.0)
    use_call_clock(monkeypatch, lambda: time.perf_counter() + offset[0])
    monkeypatch.setattr(worker, 'wait', expire_once_started)
    try:
        yield
    finally:
        release.set()


def drive(code, service, monkeypatch) -> dict:
    if code in REQUESTS:
        return REQUESTS[code](service)
    if code == 'timed_out':
        with _out_of_time(monkeypatch):
            return _recall(service)
    if code == 'rate_limited':
        from daecore.server import rate_limit

        monkeypatch.setattr(rate_limit, 'CALLS_PER_MINUTE', 1)
        monkeypatch.setattr(get_context(), 'tool_limits', rate_limit.MCPRateLimiter())
        return _too_often(service)
    PLANTS[code](monkeypatch)
    return _recall(service)


DRIVEN = {*PLANTS, *REQUESTS, 'timed_out', 'rate_limited'}
# The relay gives these itself, when the service cannot answer.
FROM_THE_RELAY = {'not_ready', 'not_answered', 'wrong_service'}


def test_every_cause_has_a_driver():
    assert DRIVEN | FROM_THE_RELAY == CALL_CODES and not DRIVEN & FROM_THE_RELAY


def test_every_cause_the_relay_can_name_is_driven_through_a_relay():
    """Not in ``tests/relay/contract``, where a release needs every test to run with two relays."""
    driven = {fields['code'] for *_rest, fields in MEANWHILE} | {'not_answered', 'invalid_request'}
    assert driven == protocol.RELAY_REFUSALS.keys() - {'not_authenticated'}, 'only the service refuses a ticket'


@pytest.mark.parametrize('code', sorted(DRIVEN))
def test_a_call_that_is_turned_away_says_why_and_what_follows(service, monkeypatch, code):
    told = failure(drive(code, service, monkeypatch))
    assert told['code'] == code, told
    usual = next_step(code)
    assert (told['retryable'], told['action_by']) == (usual.retryable, usual.by), told
    assert told['message'] and told['action'].endswith('.'), told
    assert 'unconfirmed' not in told
    # A program calls again on this field alone, so no cause that waiting cannot pass may carry it.
    if 'retry_after_ms' in told:
        assert told['retryable'] is True and type(told['retry_after_ms']) is int and told['retry_after_ms'] > 0, told
    if code not in {'unknown_method', 'not_authenticated'}:
        # The log keeps the class of a crash, which no reply shows.
        assert audit_rows()[-1]['code'] == (code if code != 'internal_error' else 'RuntimeError')


@pytest.mark.parametrize('code', ['service_stopping', 'internal_error'])
def test_a_request_that_names_no_tool_fails_with_the_same_fields(service, monkeypatch, code):
    from daecore.server.work import ServingClosed

    exc = ServingClosed('the daemon is stopping') if code == 'service_stopping' else RuntimeError('a detail of the crash')
    monkeypatch.setattr(get_context(), 'request', _raising(exc))
    told = failure(service.send('resources/read', {'uri': 'daecore://capabilities'}))
    usual = next_step(code)
    assert (told['code'], told['retryable'], told['action_by'], told['action']) == (code, usual.retryable, usual.by, usual.action)
    assert 'a detail of the crash' not in json.dumps(told)


# What a call waits out: Daecore promises that none of these changed anything.
PASSING = ('maintenance_active', 'admission_busy', 'service_stopping')


@pytest.mark.parametrize('code', PASSING)
def test_a_save_that_daecore_asks_to_repeat_is_saved_once(service, monkeypatch, code):
    from daecore.daemon.quiescence import reset_quiescence_controller_for_tests

    with monkeypatch.context() as planted:
        PLANTS[code](planted)
        told = failure(service.save())
    assert told['code'] == code and told['retry_after_ms'] == protocol.RETRY_AFTER_MS
    reset_quiescence_controller_for_tests()
    assert saved() == []
    answer = service.save()
    assert json.loads(answer['result']['content'][0]['text'])['outcome'] == 'created', answer
    assert saved() == [BODY]


LOADING = ('index_building', 'models_warming', 'models_downloading')


@pytest.mark.parametrize('code', LOADING)
def test_a_save_needs_neither_models_nor_an_index(service, monkeypatch, code):
    PLANTS[code](monkeypatch)
    answer = service.save()
    assert json.loads(answer['result']['content'][0]['text'])['outcome'] == 'created', answer
    assert saved() == [BODY]


@pytest.mark.parametrize('code', LOADING)
def test_a_search_that_meets_a_loading_service_leaves_no_trace_of_a_recall(service, monkeypatch, code):
    from daecore.observability import rolling

    service.save()
    store = get_context().memory_store()
    before = store.database.activity_revision(), len(rolling.RECALLS.entries())
    told = failure(drive(code, service, monkeypatch))
    assert told['code'] == code and told['retry_after_ms'] >= protocol.RETRY_AFTER_MS
    assert (store.database.activity_revision(), len(rolling.RECALLS.entries())) == before


def _raising(exc):
    def fail(*_args, **_kwargs):
        raise exc
    return fail


def _after_the_save(monkeypatch, exc):
    monkeypatch.setattr('daecore.server.reads.write_reply.complete_write_reply', _raising(exc))


def test_a_known_failure_after_the_save_says_that_the_change_may_be_saved(service, monkeypatch):
    from daecore.server.work import ServingClosed

    with monkeypatch.context() as planted:
        _after_the_save(planted, ServingClosed('the daemon is stopping'))
        told = failure(service.save())
    assert (told['code'], told['unconfirmed'], told['retryable']) == ('service_stopping', True, True)
    # A program calls again on that field alone, without asking whether its change is there.
    assert 'retry_after_ms' not in told
    assert told['message'].endswith('The change may already be saved.')
    assert saved() == [BODY]
    again = json.loads(service.save()['result']['content'][0]['text'])
    assert again['retry']['replayed'] is True and saved() == [BODY]


def _busy():
    from daecore.memory.canonical.access_lock import StoreAccessBusyError

    return StoreAccessBusyError('the store is busy')


def test_a_busy_store_denies_the_change_only_before_it_is_saved(service, monkeypatch):
    with monkeypatch.context() as planted:
        planted.setattr('daecore.memory.store.MemoryStore.remember', _raising(_busy()))
        before = failure(service.save())
    assert before['code'] == 'memory_store_busy' and 'unconfirmed' not in before and saved() == []
    with monkeypatch.context() as planted:
        _after_the_save(planted, _busy())
        after = failure(service.save())
    assert (after['code'], after['unconfirmed']) == ('mutation_outcome_unconfirmed', True)
    assert 'did not apply' not in after['message'] and saved() == [BODY]


def test_a_save_that_meets_a_loading_model_is_asked_for_again_and_saved_once(service, monkeypatch):
    from daecore.inference.model.registry import ModelStagingInProgress

    with monkeypatch.context() as planted:
        planted.setattr('daecore.memory.store.MemoryStore.remember', _raising(ModelStagingInProgress('still downloading')))
        told = failure(service.save())
    assert (told['code'], 'unconfirmed' in told) == ('models_downloading', False) and told['retry_after_ms'] > 0
    assert saved() == []
    answer = json.loads(service.save()['result']['content'][0]['text'])
    assert answer['outcome'] == 'created' and 'retry' not in answer and saved() == [BODY]


def test_a_crash_after_the_body_has_ended_still_says_that_the_change_may_be_saved(service, monkeypatch):
    with monkeypatch.context() as planted:
        planted.setattr('daecore.server.tool_calls.audit.record_call', _raising(RuntimeError('a detail of the crash')))
        told = failure(service.save())
    assert (told['code'], told['unconfirmed']) == ('internal_error', True) and saved() == [BODY]


def test_a_crash_says_whether_the_change_may_be_saved(service, monkeypatch):
    with monkeypatch.context() as planted:
        PLANTS['internal_error'](planted)
        before = failure(service.save())
    assert before['code'] == 'internal_error' and 'unconfirmed' not in before and saved() == []
    with monkeypatch.context() as planted:
        _after_the_save(planted, RuntimeError('a detail of the crash'))
        after = failure(service.save())
    assert (after['code'], after['unconfirmed']) == ('internal_error', True)
    assert after['message'].endswith('The change may already be saved.') and saved() == [BODY]
    assert 'a detail of the crash' not in json.dumps([before, after])


REFERENCE = [{'reference': 'build.py', 'disappearance': 'b' * 16}]


@pytest.fixture(params=['note', 'acknowledgment'])
def annotation(request, service):
    """A change of one saved memory, and whether an identical call is safe: it makes an acknowledgment once more, and
    reports any other change that it finds saved."""
    memory = json.loads(service.save()['result']['content'][0]['text'])
    change = {'id': memory['id'], 'memory_revision': memory['memory_revision'], 'content': 'A note.', 'model': None}
    if request.param == 'note':
        return change | {'operation': 'add'}, True
    return change | {'operation': 'acknowledge', 'references': REFERENCE}, False


def test_a_change_that_ran_out_of_time_says_whether_repeating_it_is_safe(service, monkeypatch, annotation):
    change, safe = annotation
    with _out_of_time(monkeypatch):
        told = failure(service.call('annotate_memory', **change))
    assert (told['code'], told['unconfirmed'], told['retryable']) == ('timed_out', True, safe)
    assert 'retry_after_ms' not in told
    assert ('identical retry within the hour is safe' in told['message']) is safe
    assert (told['action'] == LOOK_FIRST.action) is not safe


@pytest.mark.parametrize('code', ['service_stopping', 'internal_error'])
def test_a_failure_while_saving_never_asks_to_repeat_an_acknowledgment(service, monkeypatch, annotation, code):
    from daecore.request_deadline import note_saving
    from daecore.server.work import ServingClosed

    def fail_while_saving():
        note_saving()
        raise ServingClosed('the daemon is stopping') if code == 'service_stopping' else RuntimeError('a crash')

    change, safe = annotation
    _body(fail_while_saving)(monkeypatch)
    told = failure(service.call('annotate_memory', **change))
    assert (told['code'], told['unconfirmed']) == (code, True) and 'retry_after_ms' not in told
    assert told['message'].endswith('The change may already be saved.')
    if safe:
        assert told['action'] == next_step(code).action
    else:
        assert (told['action'], told['retryable']) == (LOOK_FIRST.action, False)


def test_the_log_says_which_calls_a_program_made(service):
    service.call('health')
    service.call('health', meta={protocol.PROGRAM_META_KEY: True})
    service.call('health', meta={protocol.PROGRAM_META_KEY: 'yes'})
    assert [row.get('program') for row in audit_rows()] == [None, True, None]


def test_every_command_a_next_step_names_is_one_that_daecore_has():
    from daecore.cli.parser.builder import build_parser

    parser = build_parser()
    commands = {command for code in failure_codes() for command in re.findall(r'`(daecore [^`]+)`', next_step(code).action)}
    assert len(commands) > 5
    for command in commands:
        parser.parse_args(shlex.split(re.sub(r'<[^>]+>', 'D:/Daecore', command))[1:])
