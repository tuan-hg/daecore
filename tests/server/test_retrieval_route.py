"""Authenticated retrieval route and full-response demand-span tests."""
from __future__ import annotations

import asyncio
import json

import pytest

from daecore.daemon.attachments import AttachmentRegistry, install_registry
from daecore.retrieval.contracts import (
    RETRIEVAL_RESPONSE_SCHEMA_VERSION,
    RetrievalRequest,
    RetrievalResponse,
)
from daecore.server import attachments as server_attachments
from daecore.server import maintenance as server_maintenance
from daecore.server.http import builder as server_http
from tests._helpers.memory_revisions import ABSENT_REVISION

_TOKEN = 'retrieval-route-token'
# Long enough for a loaded machine to reach the step a test blocks, which
# then outlasts it.
_DEADLINE_SEC = 1.0


def _build_app(monkeypatch):
    from starlette.applications import Starlette

    inner = Starlette()
    monkeypatch.setattr(server_maintenance, 'maintenance_admission_refusal', lambda: None)
    return server_http.wrap_http_app(inner)


def _drive(*args, **kwargs):
    return asyncio.run(_drive_async(*args, **kwargs))


async def _drive_async(
    app,
    payload,
    *,
    token=_TOKEN,
    path='/retrieval',
    raw_body: bytes | None = None,
    declared_length: int | None = -1,
):
    body = json.dumps(payload).encode('utf-8') if raw_body is None else raw_body
    headers = [(b'content-type', b'application/json')]
    if declared_length is not None:
        length = len(body) if declared_length == -1 else declared_length
        headers.append((b'content-length', str(length).encode()))
    if token is not None:
        from tests.server._auth_support import ticket_header_bytes

        headers.append(ticket_header_bytes(server_attachments.attachment_registry(), token))

    async def run():
        messages = []
        sent = False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {'type': 'http.request', 'body': body, 'more_body': False}
            return {'type': 'http.disconnect'}

        async def send(message):
            messages.append(dict(message))

        scope = {
            'type': 'http',
            'http_version': '1.1',
            'method': 'GET' if path == '/health' else 'POST',
            'path': path,
            'raw_path': path.encode(),
            'query_string': b'',
            'headers': headers,
            'scheme': 'http',
            'server': ('127.0.0.1', 7424),
            'client': ('127.0.0.1', 1234),
            'root_path': '',
        }
        await app(scope, receive, send)
        return messages

    messages = await run()
    status = next(
        message['status']
        for message in messages
        if message['type'] == 'http.response.start'
    )
    raw = b''.join(
        message.get('body', b'')
        for message in messages
        if message['type'] == 'http.response.body'
    )
    return status, json.loads(raw)


@pytest.fixture
def registry():
    installed = install_registry(AttachmentRegistry())
    installed.install_attach_token(_TOKEN)
    return installed


def test_http_retrieval_refuses_an_active_integrity_breach(monkeypatch, registry):
    from daecore.assurance.integrity.breach import BreachWatcher
    from daecore.paths import home
    from daecore.server.lifecycle import get_context
    from daecore.server.reads import execution as read_execution

    get_context().config()
    BreachWatcher(home()).record_page_integrity_failure('storage_breach_detected')
    executed = []

    def execute(parsed):
        executed.append(parsed.mode)
        return read_execution.RetrievalExecution(
            request=parsed, response=RetrievalResponse.failure(parsed, mode=parsed.mode, error='read executed', code='test_read'),
        )

    monkeypatch.setattr(read_execution, 'execute_retrieval', execute)
    status, payload = _drive(_build_app(monkeypatch), RetrievalRequest.search('query').to_payload())
    assert executed == [], 'the HTTP content path bypassed the integrity gate'
    assert status == 503
    assert payload['code'] == 'breach_active'
    assert 'doctor' in payload['error']


@pytest.mark.parametrize('mode', ['search', 'inspect'])
def test_http_readiness_gate_precedes_model_work_and_allows_inspection(monkeypatch, registry, mode):
    import threading

    from daecore.inference import profile as execution_profile
    from daecore.inference.model import registry as model_registry
    from daecore.server.lifecycle import get_context
    from daecore.server.reads import execution as read_execution
    from tests._helpers.evidence_ids import mem_ref

    serving = get_context()
    serving.config()
    entered, release = threading.Event(), threading.Event()
    executed = []

    def warm():
        entered.set()
        assert release.wait(5)

    def execute(parsed):
        executed.append(parsed.mode)
        return read_execution.RetrievalExecution(
            request=parsed, response=RetrievalResponse.failure(parsed, mode=parsed.mode, error='read executed', code='test_read'),
        )

    monkeypatch.setattr(execution_profile, 'active_profile', lambda *_a, **_k: execution_profile.ActiveProfile(execution_profile.FLOOR_PROFILE, 'record', None, None))
    monkeypatch.setattr(model_registry, 'embed_bundle', lambda _model: None)
    monkeypatch.setattr(serving, 'warm', warm)
    monkeypatch.setattr(
        serving, 'cold_component', lambda: None if release.is_set() else 'recall-path',
    )
    monkeypatch.setattr(read_execution, 'execute_retrieval', execute)
    serving.readiness.begin()
    try:
        assert entered.wait(5)
        request = RetrievalRequest.search('query') if mode == 'search' else RetrievalRequest.inspect(mem_ref('example'))
        status, payload = _drive(_build_app(monkeypatch), request.to_payload())
        if mode == 'search':
            assert executed == [], 'the HTTP search ran before model warm-up finished'
            assert status == 503 and payload['code'] == 'models_warming'
            assert payload['retryable'] is True
        else:
            assert status == 500 and payload['code'] == 'test_read', payload
            assert executed == ['inspect']
    finally:
        release.set()


def _empty_search_reply(parsed):
    """A search that answered with nothing to show."""
    return RetrievalResponse.success_search(
        parsed,
        items=[], pending=[],
        selection={'policy': 'relevance-threshold', 'status': 'calibration_unavailable',
                   'depth': 0, 'calibration_id': None, 'estimated_precision': None},
        ranking={
            'pipeline': 'hybrid_rerank',
            'fusion': 'rrf',
            'embedder': 'embedder',
            'reranker': 'reranker',
            'reranker_state': 'not_run_no_candidates',
            'generation': 1,
            'index_signature': 'a' * 16,
            'memory_pipeline': None,
            'identity': 'f' * 64,
        },
        channels={
            'corpus': {
                'attempted': True, 'delivered': 0, 'degraded': False, 'reason': None,
            },
            'memory': {
                'attempted': True, 'delivered': 0, 'degraded': False, 'reason': None,
            },
        },
    )


def test_route_runs_one_typed_request_inside_the_public_request_span(
    tmp_path,
    monkeypatch,
    registry,
) -> None:
    from daecore.server.reads import execution as read_execution

    request = RetrievalRequest.search('query', cwd=str(tmp_path))
    observed = []

    def execute(parsed):
        observed.append(registry.snapshot()['active_requests'])
        return read_execution.RetrievalExecution(request=parsed, response=_empty_search_reply(parsed))

    monkeypatch.setattr(read_execution, 'execute_retrieval', execute)
    app = _build_app(monkeypatch)

    status, payload = _drive(app, request.to_payload())

    assert status == 200
    assert payload['ok'] is True
    assert observed == [1]
    assert registry.snapshot()['active_requests'] == 0


def test_route_refuses_missing_attachment_identity(tmp_path, monkeypatch, registry) -> None:
    app = _build_app(monkeypatch)
    request = RetrievalRequest.search('query', cwd=str(tmp_path))

    status, payload = _drive(app, request.to_payload(), token=None)

    # The authentication gate answers before the route: no span opened and
    # the refusal is the transport's typed envelope, not a retrieval failure.
    from daecore.relay_support.protocol import UNAUTHENTICATED_KIND

    assert status == 401
    assert payload == {'error': 'authentication required', 'kind': UNAUTHENTICATED_KIND}
    assert registry.snapshot()['active_requests'] == 0


def test_route_returns_a_versioned_usage_refusal(monkeypatch, registry) -> None:
    app = _build_app(monkeypatch)

    status, payload = _drive(app, {'schema_version': 999, 'mode': 'search'})

    assert status == 400
    assert payload['schema_version'] == RETRIEVAL_RESPONSE_SCHEMA_VERSION
    assert payload['ok'] is False
    assert payload['code'] == 'invalid_request'


@pytest.mark.parametrize('json_mode', [False, True])
def test_search_inspect_explains_an_unsupported_id_over_http(monkeypatch, registry, capsys, json_mode):
    from types import SimpleNamespace

    from daecore import exit_codes
    from daecore.cli.commands.retrieval.search import cmd_search
    from daecore.daemon import retrieval_client

    app = _build_app(monkeypatch)

    def retrieve(request, **_):
        status, payload = _drive(app, request.to_payload())
        assert status == 400 and payload['code'] == 'invalid_reference'
        return RetrievalResponse.from_payload(payload)

    monkeypatch.setattr(retrieval_client, 'execute_daemon_retrieval', retrieve)
    code = cmd_search(SimpleNamespace(inspect='evt_abcdef12', json=json_mode))
    captured = capsys.readouterr()
    assert code == exit_codes.USAGE
    message = ' '.join(captured.err.split())
    if json_mode:
        payload = json.loads(captured.out)
        assert payload['code'] == 'invalid_reference'
        message = payload['error']
    assert ('evt_abcdef12 is a memory history entry. `daecore search --inspect` takes saved memories (mem_ IDs) '
            'or agent memories (imp_ IDs) or workspace passages (corp_ IDs) or workspace files and headings '
            '(doc_ IDs).') in message


@pytest.mark.parametrize(
    'exc, code, status_code',
    [
        ('identity', 'invalid_reference', 400),
        ('continuation', 'invalid_continuation', 400),
        ('stale', 'stale_reference', 404),
    ],
)
def test_search_errors_keep_the_search_response_mode(
    tmp_path,
    monkeypatch,
    registry,
    exc,
    code,
    status_code,
) -> None:
    from daecore.evidence_identity import MalformedEvidenceReference
    from daecore.memory.evidence_inspection import (
        InvalidContinuation,
        StaleEvidenceReference,
    )
    from daecore.server.reads import execution as read_execution

    error = {
        'identity': MalformedEvidenceReference('bad reference'),
        'continuation': InvalidContinuation('bad cursor'),
        'stale': StaleEvidenceReference('stale reference'),
    }[exc]
    monkeypatch.setattr(
        read_execution,
        'execute_retrieval',
        lambda _request: (_ for _ in ()).throw(error),
    )
    app = _build_app(monkeypatch)

    status, payload = _drive(
        app,
        RetrievalRequest.search('query', cwd=str(tmp_path)).to_payload(),
    )

    assert status == status_code
    assert payload['mode'] == 'search'
    assert payload['code'] == code


def test_route_rejects_an_oversize_declared_body_before_execution(
    tmp_path,
    monkeypatch,
    registry,
) -> None:
    from daecore.server.reads import execution as read_execution

    monkeypatch.setattr(
        read_execution,
        'execute_retrieval',
        lambda _request: pytest.fail('oversize input must not execute'),
    )
    app = _build_app(monkeypatch)

    status, payload = _drive(
        app,
        RetrievalRequest.search('query', cwd=str(tmp_path)).to_payload(),
        declared_length=65_537,
    )

    assert status == 413
    assert payload['code'] == 'request_too_large'


def test_route_stream_limit_holds_without_a_content_length(monkeypatch, registry) -> None:
    app = _build_app(monkeypatch)

    status, payload = _drive(
        app,
        None,
        raw_body=b'x' * 65_537,
        declared_length=None,
    )

    assert status == 413
    assert payload['code'] == 'request_too_large'


def test_inspection_access_failure_is_retryable_over_http(monkeypatch, registry):
    from daecore.server.reads import execution as read_execution
    from tests._helpers.evidence_ids import corp_ref

    def unavailable(_request):
        raise read_execution.InspectionUnavailable('workspace access could not be read; retry shortly')

    monkeypatch.setattr(read_execution, 'execute_retrieval', unavailable)
    status, payload = _drive(_build_app(monkeypatch), RetrievalRequest.inspect(corp_ref('access')).to_payload())
    assert status == 503
    assert payload['ok'] is False and payload['mode'] == 'inspect'
    assert payload['code'] == 'inspection_unavailable' and payload['retryable'] is True


def test_an_unreadable_workspace_registry_answers_inspection_as_it_answers_search(monkeypatch, registry):
    from daecore.server.reads import execution as read_execution
    from daecore.server.scoping import WorkspaceRegistryUnavailable
    from tests._helpers.evidence_ids import corp_ref

    def unreadable(_request):
        raise WorkspaceRegistryUnavailable('the workspace registry could not be read')

    monkeypatch.setattr(read_execution, 'execute_retrieval', unreadable)
    status, payload = _drive(_build_app(monkeypatch), RetrievalRequest.inspect(corp_ref('access')).to_payload())
    assert status == 500
    assert (payload['code'], payload['retryable']) == ('workspace_registry_unavailable', False)


@pytest.fixture
def runtime_probe(monkeypatch):
    """Observe real worker ownership independently of disk admission and models."""
    import threading
    from contextlib import contextmanager
    from types import SimpleNamespace

    from daecore.observability import event_log
    from daecore.operations import runtime
    from daecore.relay_support import protocol
    from daecore.server import content_access
    from daecore.server.lifecycle import get_context

    probe = SimpleNamespace(scopes=[], events=[], settled=threading.Event())
    serving = get_context()
    request_scope = serving.request

    @contextmanager
    def request():
        with request_scope():
            probe.scopes.append('serving')
            try:
                yield
            finally:
                probe.scopes.remove('serving')

    @contextmanager
    def admit(operation_type, **kwargs):
        probe.scopes.append('admission')
        try:
            yield
        finally:
            probe.scopes.remove('admission')

    def event(kind, level, **fields):
        probe.events.append({'kind': kind, 'level': level, **fields})
        if fields.get('outcome') == 'late_finished':
            probe.settled.set()
        return True

    monkeypatch.setattr(serving, 'request', request)
    monkeypatch.setattr(runtime, 'operation_scope', admit)
    monkeypatch.setattr(content_access, 'check_content_access', lambda *a, **kw: None)
    monkeypatch.setattr(event_log, 'append_daemon_event', event)
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '5')
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30)
    return probe


@pytest.mark.parametrize('admission_seconds', [5, 31])
@pytest.mark.parametrize('admitted', [True, False])
def test_http_worker_keeps_the_original_deadline_after_scheduling_and_admission(
    monkeypatch, registry, runtime_probe, admission_seconds, admitted,
):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from types import SimpleNamespace

    from daecore.inference.execution import request_budget
    from daecore.operations import runtime
    from daecore.operations.contract import Initiator
    from daecore.operations.errors import OperationRefusal, OperationRefusedError
    from daecore.operations.registry import HTTP_ENTRYPOINT_OPERATION_TYPES
    from daecore.server import tool_runtime
    from daecore.server.reads import execution as read_execution

    clock = [1000.0]
    seen = []
    monkeypatch.setattr(tool_runtime, 'time', SimpleNamespace(perf_counter=lambda: clock[0]))
    from daecore import request_deadline as deadlines
    monkeypatch.setattr(deadlines, 'time', tool_runtime.time)

    class ScheduledExecutor(ThreadPoolExecutor):
        def submit(self, fn, *args, **kwargs):
            clock[0] += 2
            future = super().submit(fn, *args, **kwargs)
            future.exception(timeout=2)
            return future

    @contextmanager
    def admit(operation_type, **kwargs):
        assert operation_type == HTTP_ENTRYPOINT_OPERATION_TYPES['/retrieval']
        assert kwargs['initiator'] == Initiator.HTTP
        assert kwargs['timeout_sec'] == 28
        clock[0] += admission_seconds
        if not admitted:
            raise OperationRefusedError(OperationRefusal(
                code='operation.admission_busy', requested_operation=operation_type,
                reason='installation maintenance is still active', blocked_by='installation maintenance',
                posture='offline', retryable=True, retry_after_class='after-maintenance',
                recovery_action=None, correlation_id=None,
            ))
        yield

    def execute(parsed):
        seen.append(request_budget().deadline)
        return read_execution.RetrievalExecution(parsed, RetrievalResponse.failure(
            parsed, mode=parsed.mode, error='executed', code='test_read',
        ))

    monkeypatch.setattr(tool_runtime, 'ThreadPoolExecutor', ScheduledExecutor)
    monkeypatch.setattr(runtime, 'operation_scope', admit)
    monkeypatch.setattr(read_execution, 'execute_retrieval', execute)
    request = RetrievalRequest.search('query')
    status, payload = _drive(_build_app(monkeypatch), request.to_payload())
    if admission_seconds < 30 and admitted:
        assert status == 500 and payload['code'] == 'test_read' and seen == [1030.0]
    elif admission_seconds < 30:
        assert status == 503 and seen == [] and payload['code'] == 'operation_refused'
        assert payload['error'] == 'installation maintenance is still active'
        assert runtime_probe.events == []
    else:
        assert seen == []
        assert status == 503 and payload['code'] == 'deadline_exceeded'
        assert payload['request'] == request.to_payload() and payload['items'] == []
        assert payload['error'] == 'Retrieval timed out after 30 seconds. Retry once; if it repeats, run `daecore doctor`.'
    assert runtime_probe.scopes == []


@pytest.mark.parametrize('mode', ['search', 'inspect'])
def test_http_deadline_replies_while_the_actual_body_still_owns_its_scopes(
    monkeypatch, registry, runtime_probe, mode,
):
    import threading

    from daecore.relay_support import protocol
    from daecore.server.reads import execution as read_execution

    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', _DEADLINE_SEC)

    def execute(parsed):
        entered.set()
        assert release.wait(3)
        return read_execution.RetrievalExecution(parsed, RetrievalResponse.failure(
            parsed, mode=parsed.mode, error='late result', code='test_read',
        ))

    monkeypatch.setattr(read_execution, 'execute_retrieval', execute)
    request = (RetrievalRequest.search('query') if mode == 'search' else
               RetrievalRequest.inspect('mem_' + 'a' * 64, cursor='opaque-cursor'))
    try:
        status, payload = _drive(_build_app(monkeypatch), request.to_payload())
        assert entered.is_set()
        assert status == 503 and payload['mode'] == mode and payload['retryable'] is True
        assert payload['code'] == 'deadline_exceeded' and payload['request'] == request.to_payload()
        assert not payload['ok'] and not payload.get('items') and not payload.get('inspection')
        assert runtime_probe.scopes == ['serving', 'admission']
        assert registry.snapshot()['active_requests'] == 0
        timeout, = runtime_probe.events
        assert timeout['kind'] == 'retrieval.runtime' and timeout['route'] == '/retrieval'
        assert timeout['outcome'] == 'timed_out' and timeout['active_timed_workers'] == 1
        assert 'execute' in timeout['stuck_at']
    finally:
        release.set()
        assert runtime_probe.settled.wait(3)
    assert runtime_probe.scopes == []
    assert [event['outcome'] for event in runtime_probe.events] == ['timed_out', 'late_finished']


@pytest.mark.parametrize('error_kind', ['timeout', 'accelerator'])
def test_http_worker_errors_are_not_relabelled_as_the_tool_deadline(
    monkeypatch, registry, runtime_probe, error_kind,
):
    from daecore.inference.failures import AcceleratorError
    from daecore.server.reads import execution as read_execution

    error = (TimeoutError('upstream timed out') if error_kind == 'timeout' else
             AcceleratorError('gpu_execution_timeout', provider='CUDAExecutionProvider', operation='run'))

    def execute(_parsed):
        raise error

    monkeypatch.setattr(read_execution, 'execute_retrieval', execute)
    status, payload = _drive(_build_app(monkeypatch), RetrievalRequest.search('query').to_payload())
    assert status == (500 if error_kind == 'timeout' else 503)
    assert payload['code'] == ('retrieval_failed' if error_kind == 'timeout' else 'gpu_execution_timeout')
    assert payload['error'] == str(error)
    assert runtime_probe.events == [] and runtime_probe.scopes == []


@pytest.mark.parametrize('kind', ['admission', 'model-execution', 'model-execution-while-ranking'])
def test_a_failed_coordination_lock_is_the_daemons_fault_not_unavailability(monkeypatch, registry, runtime_probe,
                                                                             kind):
    import errno

    from daecore._exclusive_lock import ExecutionQueueLockError, OperationAdmissionLockError
    from daecore.server.reads import execution as read_execution

    error, code = {
        'admission': (OperationAdmissionLockError.from_fault('operation admission lock', OSError(errno.EACCES, 'denied')),
                      'operation_lock_failed'),
        'model-execution': (ExecutionQueueLockError('native', errno.EACCES, 5), 'execution_queue_lock_failed'),
        'model-execution-while-ranking': (ExecutionQueueLockError('native', errno.EACCES, 5),
                                          'execution_queue_lock_failed'),
    }[kind]

    def execute(*_args, **_kwargs):
        raise error

    if kind == 'model-execution-while-ranking':
        # Deep inside a real retrieval: no index fault or degraded channel stands in for it.
        monkeypatch.setattr(read_execution, 'search_channels', execute)
    else:
        monkeypatch.setattr(read_execution, 'execute_retrieval', execute)
    status, payload = _drive(_build_app(monkeypatch), RetrievalRequest.search('query').to_payload())
    assert status == 500
    # The fault's own text, which names the repair.
    assert (payload['code'], payload['retryable'], payload['error']) == (code, False, str(error))
    assert payload['error'].endswith(f'{error.action}.')


def test_cancelled_http_wait_keeps_the_original_deadline_and_slot_until_completion(monkeypatch, runtime_probe):
    import threading
    from types import SimpleNamespace

    from daecore.server import tool_runtime

    entered, release, watchdog_started, watchdog_done = (threading.Event() for _ in range(4))
    clock = [1000.0]
    waits = []
    real_wait = threading.Event.wait
    monkeypatch.setattr(tool_runtime, 'time', SimpleNamespace(perf_counter=lambda: clock[0]))
    from daecore import request_deadline as deadlines
    monkeypatch.setattr(deadlines, 'time', tool_runtime.time)

    def watch_wait(event, timeout=None):
        if threading.current_thread().name.startswith('daecore-timeout-hard-exit-'):
            waits.append(timeout)
            watchdog_started.set()
            try:
                return real_wait(event, timeout)
            finally:
                watchdog_done.set()
        return real_wait(event, timeout)

    monkeypatch.setattr(threading.Event, 'wait', watch_wait)

    def execute():
        entered.set()
        assert release.wait(3)

    async def run():
        task = asyncio.create_task(tool_runtime.run_http_tool('/retrieval', execute))
        assert await asyncio.to_thread(entered.wait, 2)
        clock[0] += 8
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await asyncio.to_thread(watchdog_started.wait, 2)
        assert waits == [27]  # The original 30 seconds minus eight, then five seconds of grace.
        assert runtime_probe.scopes == ['serving', 'admission']
        assert runtime_probe.events == []

    try:
        asyncio.run(run())
    finally:
        release.set()
        assert runtime_probe.settled.wait(3) and watchdog_done.wait(3)
    assert runtime_probe.scopes == []
    assert [event['outcome'] for event in runtime_probe.events] == ['late_finished']


def test_cancelled_queued_http_future_never_runs_or_arms_containment(monkeypatch, runtime_probe):
    import threading
    from concurrent.futures import Future

    from daecore.server import tool_runtime

    queued = Future()
    submitted = asyncio.Event()

    class QueuedExecutor:
        def __init__(self, **_kwargs):
            pass

        def submit(self, fn):
            submitted.set()
            return queued

        def shutdown(self, **_kwargs):
            pass

    real_start = threading.Thread.start

    def start(thread):
        assert not thread.name.startswith('daecore-timeout-hard-exit-')
        return real_start(thread)

    monkeypatch.setattr(tool_runtime, 'ThreadPoolExecutor', QueuedExecutor)
    monkeypatch.setattr(threading.Thread, 'start', start)

    async def run():
        task = asyncio.create_task(tool_runtime.run_http_tool('/retrieval', lambda: pytest.fail('queued body ran')))
        await submitted.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert queued.cancelled() and not queued.set_running_or_notify_cancel()
    assert runtime_probe.events == [] and runtime_probe.scopes == []


@pytest.mark.parametrize('end_wait', ['timeout', 'cancel'])
def test_mcp_and_http_share_capacity_until_the_actual_http_body_ends(
    monkeypatch, registry, runtime_probe, end_wait,
):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from daecore.relay_support import protocol
    from daecore.server import health, tool_runtime
    from daecore.server.reads import execution as read_execution

    release = threading.Event()
    entered = [threading.Event() for _ in range(4)]
    monkeypatch.setattr(protocol, 'MAX_INFLIGHT_REQUESTS', 4)
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', _DEADLINE_SEC if end_wait == 'timeout' else 5)
    monkeypatch.setattr(health, 'build_health_snapshot', lambda **kw: {'pid': 123, 'version': '0.2.0'})

    def hold(index):
        entered[index].set()
        assert release.wait(4)

    def mcp(index):
        with tool_runtime.request_deadline(time.perf_counter(), 5):
            return tool_runtime.run_mcp_tool('health', None, lambda: hold(index))

    def execute(parsed):
        hold(3)
        return read_execution.RetrievalExecution(parsed, RetrievalResponse.failure(
            parsed, mode=parsed.mode, error='executed', code='test_read',
        ))

    monkeypatch.setattr(read_execution, 'execute_retrieval', execute)
    app = _build_app(monkeypatch)
    request = RetrievalRequest.search('query').to_payload()

    async def run():
        task = asyncio.create_task(_drive_async(app, request))
        assert await asyncio.to_thread(entered[3].wait, 2)
        if end_wait == 'timeout':
            status, payload = await task
            assert status == 503 and payload['code'] == 'deadline_exceeded'
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert runtime_probe.scopes.count('serving') == 4
        monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', .1)
        queued = asyncio.create_task(_drive_async(app, request))
        await asyncio.sleep(.01)
        status, payload = await asyncio.wait_for(_drive_async(app, {}, path='/health', token=None), 1)
        assert status == 200 and payload['pid'] == 123
        status, payload = await queued
        assert status == 503 and payload['code'] == 'deadline_exceeded'
        # The second search in a row to run out of time is told retrying will not help.
        assert payload['retryable'] is (end_wait != 'timeout') and payload['request'] == request
        assert ('retrying will not help; run `daecore doctor`' in payload['error']) is (end_wait == 'timeout')
        assert runtime_probe.scopes.count('serving') == 4

    with ThreadPoolExecutor(max_workers=3) as callers:
        futures = [callers.submit(mcp, index) for index in range(3)]
        try:
            assert all(event.wait(2) for event in entered[:3])
            asyncio.run(run())
        finally:
            release.set()
            for future in futures:
                future.result(3)
            assert runtime_probe.settled.wait(3)
    assert runtime_probe.scopes == []
    assert sum(event['outcome'] == 'late_finished' for event in runtime_probe.events) == 1
    # Capacity is free again; the deadline that refused the queued call must not race this read.
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30)
    status, payload = _drive(app, request)
    assert status == 500 and payload['code'] == 'test_read'


@pytest.mark.parametrize('mode', ['search', 'inspect'])
def test_only_a_search_that_runs_out_of_time_counts_toward_repeating_timeouts(
    monkeypatch, registry, runtime_probe, mode,
):
    """`daecore search --inspect` reads one item and searches nothing, so its timeouts never count as searches."""
    import threading

    from daecore.observability.rolling import search_timeouts
    from daecore.relay_support import protocol
    from daecore.server.reads import execution as read_execution
    from tests._helpers.evidence_ids import mem_ref

    release = threading.Event()
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', _DEADLINE_SEC)

    def execute(parsed):
        release.wait(4)
        return read_execution.RetrievalExecution(parsed, RetrievalResponse.failure(
            parsed, mode=parsed.mode, error='late', code='test_read',
        ))

    monkeypatch.setattr(read_execution, 'execute_retrieval', execute)
    request = RetrievalRequest.search('query') if mode == 'search' else RetrievalRequest.inspect(mem_ref('example'))
    try:
        status, payload = _drive(_build_app(monkeypatch), request.to_payload())
    finally:
        release.set()
        assert runtime_probe.settled.wait(3)
    assert status == 503 and payload['code'] == 'deadline_exceeded' and payload['retryable'] is True
    assert search_timeouts()['count'] == (1 if mode == 'search' else 0)


@pytest.mark.parametrize('replies', [True, False], ids=['replies', 'refused'])
def test_only_a_search_command_that_replies_ends_a_run_of_search_timeouts(tmp_path, monkeypatch, registry, replies):
    """A refused search returns in time without searching, so it says nothing about whether searches answer."""
    from daecore.observability.rolling import record_search_timeout, search_timeouts
    from daecore.server.reads import execution as read_execution

    record_search_timeout(None)
    record_search_timeout(None)

    def execute(parsed):
        return read_execution.RetrievalExecution(request=parsed, response=_empty_search_reply(parsed) if replies else (
            RetrievalResponse.failure(parsed, mode='search', error='Shorten the question.', code='query_too_long')))

    monkeypatch.setattr(read_execution, 'execute_retrieval', execute)
    status, _payload = _drive(_build_app(monkeypatch), RetrievalRequest.search('query', cwd=str(tmp_path)).to_payload())

    assert status == (200 if replies else 500)
    assert search_timeouts()['count'] == (0 if replies else 2)


def test_stuck_http_body_exits_the_process_with_124(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = r'''
import asyncio
import os
import threading
from contextlib import contextmanager
from starlette.applications import Starlette
from daecore.daemon.attachments import AttachmentRegistry, install_registry
from daecore.operations import runtime
from daecore.relay_support import protocol
from daecore.retrieval.contracts import RetrievalRequest
from daecore.server import content_access, maintenance
from daecore.server.http.builder import wrap_http_app
from daecore.server.reads import execution as read_execution
from tests.server._auth_support import ticket_header_bytes

@contextmanager
def admit(*args, **kwargs):
    yield
runtime.operation_scope = admit
content_access.check_content_access = lambda *a, **kw: None
maintenance.maintenance_admission_refusal = lambda: None
protocol.TOOL_TIMEOUT_SEC = .5
os.environ['DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC'] = '.1'
registry = install_registry(AttachmentRegistry())
registry.install_attach_token('test-token')
def stuck(parsed):
    print('body entered', flush=True)
    threading.Event().wait(30)
read_execution.execute_retrieval = stuck
app = wrap_http_app(Starlette())
import json
body = json.dumps(RetrievalRequest.search('query').to_payload()).encode()
scope = {'type': 'http', 'http_version': '1.1', 'method': 'POST', 'path': '/retrieval',
         'raw_path': b'/retrieval', 'query_string': b'', 'scheme': 'http', 'root_path': '',
         'server': ('127.0.0.1', 7424), 'client': ('127.0.0.1', 1234),
         'headers': [ticket_header_bytes(registry, 'test-token'), (b'content-type', b'application/json')]}
async def main():
    sent = False
    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {'type': 'http.request', 'body': body, 'more_body': False}
        return {'type': 'http.disconnect'}
    async def send(message):
        if message['type'] == 'http.response.start':
            assert message['status'] == 503
    await app(scope, receive, send)
    print('timeout returned', flush=True)
    await asyncio.sleep(30)
asyncio.run(main())
'''
    result = subprocess.run(
        [sys.executable, '-c', script], cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, 'DAECORE_HOME': str(tmp_path)}, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 124, (result.stdout, result.stderr)
    assert result.stdout.splitlines() == ['body entered', 'timeout returned']


def _one_memory_search(parsed, *, confident):
    """A search that delivers one saved memory, which the selector marks confident or not."""
    from daecore.server.reads import execution as read_execution

    probability = .9 if confident else .2
    item = {
        'reference': 'mem_' + 'a' * 64, 'kind': 'owned_memory', 'channel': 'memory',
        'memory_revision': ABSENT_REVISION,
        'rank': 1, 'score': .9, 'score_kind': 'reranker', 'excerpt': 'evidence',
        'source': None, 'source_path': None, 'section_path': None, 'origin': 'authored',
        'annotations': [], 'evidence': {},
        'fused_rank': 0, 'hybrid_rank': 0, 'pending_projection': False,
        'usefulness_probability': probability, 'selection_confident': confident, 'search_text_id': None,
        'provenance': [], 'provenance_count': 1, 'original_length': 8,
        'truncated': False, 'origin_workspace_ids': None, 'recorded_at': None, 'time_basis': None, 'created_at': None,
    }
    selection = {'policy': 'relevance-threshold', 'status': 'confident' if confident else 'low_confidence_best_available',
                 'depth': 1, 'calibration_id': 'b' * 64, 'estimated_precision': probability}
    response = RetrievalResponse.success_search(
        parsed, items=[item], pending=[], selection=selection,
        ranking={'pipeline': 'hybrid_rerank', 'fusion': 'rrf', 'embedder': 'embedder',
                 'reranker': 'reranker', 'reranker_state': 'served', 'generation': 1,
                 'index_signature': 'a' * 16, 'memory_pipeline': 'memory_hybrid', 'identity': 'f' * 64},
        channels={name: {'attempted': True, 'delivered': int(name == 'memory'),
                         'degraded': False, 'reason': None} for name in ('corpus', 'memory')},
    )
    return read_execution.RetrievalExecution(parsed, response, bundle={
        'query': parsed.query, 'selection': selection,
        'items': [{**item, 'memory_id': item['reference']}],
    })


@pytest.mark.parametrize('block_at', ['retrieval', 'encoding', 'finished_late'])
def test_late_success_records_no_recall_return(monkeypatch, registry, runtime_probe, block_at):
    import threading
    import time
    from types import SimpleNamespace

    from starlette.responses import JSONResponse

    from daecore.relay_support import protocol
    from daecore.server import recall_returns, tool_runtime
    from daecore.server.reads import execution as read_execution

    entered, release = threading.Event(), threading.Event()
    recorded = []
    slow = [True]
    offset = [0.0]
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', _DEADLINE_SEC)
    monkeypatch.setattr(recall_returns, 'record_written', lambda recalled, serving: recorded.append(recalled))
    monkeypatch.setattr(tool_runtime, 'time', SimpleNamespace(perf_counter=lambda: time.perf_counter() + offset[0]))
    from daecore import request_deadline as deadlines
    monkeypatch.setattr(deadlines, 'time', tool_runtime.time)

    def block():
        if slow[0]:
            if block_at == 'finished_late':
                # The body completes past the deadline without blocking, so its waiter
                # finds a finished future rather than observing the timeout first.
                offset[0] += 60
                return
            entered.set()
            assert release.wait(3)

    def execute(parsed):
        if block_at in ('retrieval', 'finished_late'):
            block()
        return _one_memory_search(parsed, confident=True)

    render = JSONResponse.render

    def encode(response, content):
        if block_at == 'encoding' and content.get('ok') is True:
            block()
        return render(response, content)

    monkeypatch.setattr(JSONResponse, 'render', encode)
    monkeypatch.setattr(read_execution, 'execute_retrieval', execute)
    app = _build_app(monkeypatch)
    request = RetrievalRequest.search('query').to_payload()
    try:
        status, payload = _drive(app, request)
        assert (block_at == 'finished_late' or entered.is_set())
        assert status == 503 and payload['code'] == 'deadline_exceeded'
        assert recorded == []
    finally:
        release.set()
        if block_at != 'finished_late':
            assert runtime_probe.settled.wait(3)
    assert recorded == []
    slow[0] = False
    status, payload = _drive(app, request)
    assert status == 200 and RetrievalResponse.from_payload(payload).ok
    assert len(recorded) == 1 and recorded[0].requester == 'cli'
    assert recorded[0].links[0]['selection_confident'] is True


def test_a_search_the_selector_did_not_mark_confident_is_still_recorded(monkeypatch, registry, runtime_probe):
    from daecore.server import recall_returns
    from daecore.server.reads import execution as read_execution

    recorded = []
    monkeypatch.setattr(recall_returns, 'record_written', lambda recalled, serving: recorded.append(recalled))
    monkeypatch.setattr(read_execution, 'execute_retrieval', lambda parsed: _one_memory_search(parsed, confident=False))
    status, payload = _drive(_build_app(monkeypatch), RetrievalRequest.search('query').to_payload())
    assert status == 200 and RetrievalResponse.from_payload(payload).selection['status'] == 'low_confidence_best_available'
    # The reply counts as a recall return; its result is not confident, so it can never count as a distinct one.
    assert len(recorded) == 1
    assert [(link['memory_id'], link['selection_confident']) for link in recorded[0].links] == [
        ('mem_' + 'a' * 64, False)]


@pytest.mark.parametrize('code,retryable,expected_status', [
    ('gpu_request_deadline', True, 503), ('gpu_execution_timeout', False, 500),
    ('invalid_request', False, 400),
])
def test_returned_failure_survives_http_status_and_cli_client_decoding(
    monkeypatch, registry, runtime_probe, code, retryable, expected_status,
):
    import io
    from types import SimpleNamespace
    from urllib.error import HTTPError

    from daecore.daemon import pidfile, retrieval_client, trust
    from daecore.server.reads import execution as read_execution

    request = RetrievalRequest.search('query')
    expected = RetrievalResponse.failure(request, mode='search', code=code,
                                         retryable=retryable, error='execution refused')
    monkeypatch.setattr(read_execution, 'execute_retrieval', lambda parsed: read_execution.RetrievalExecution(parsed, expected))
    monkeypatch.setattr(retrieval_client, 'ensure_daemon_for_demand',
                        lambda **kw: ('https://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False))
    monkeypatch.setattr(pidfile, 'read_pidfile', lambda _: SimpleNamespace(
        kind='current', state='running', complete_current_identity=True, pid=123,
        fields={'host': '127.0.0.1', 'port': 7424, 'attach_token': _TOKEN},
    ))
    monkeypatch.setattr(trust, 'daemon_health',
                        lambda *a, **kw: {'pid': 123, 'version': '0.2.0', 'drain': {}})
    monkeypatch.setattr(retrieval_client, 'credential_header', lambda *a, **kw: {})
    app = _build_app(monkeypatch)
    paths = []

    def post(http_request, **_kwargs):
        route = http_request.full_url.removeprefix('https://127.0.0.1:7424')
        paths.append(route)
        if route == '/retrieval':
            status, payload = _drive(app, json.loads(http_request.data))
            assert status == expected_status
            raise HTTPError(http_request.full_url, status, 'refused', {},
                            io.BytesIO(json.dumps(payload).encode()))
        raw = b'{"attachment_id":"lease"}' if route == '/attach' else b'{"released":true}'
        response = io.BytesIO(raw)
        response.status = 200
        return response

    monkeypatch.setattr(retrieval_client, 'urlopen', post)
    assert retrieval_client.execute_daemon_retrieval(request) == expected
    assert paths == ['/attach', '/retrieval', '/attach/release']
    assert runtime_probe.events == []
