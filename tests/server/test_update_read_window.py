"""The authenticated fence handshake pins and releases real read-only state."""
from __future__ import annotations

import asyncio
import io
import json
import threading
import time
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from urllib.error import HTTPError

import httpx
import pytest
from mcp.shared.exceptions import MCPError
from starlette.applications import Starlette

from daecore.daemon import drain, fence, process_control, quiescence
from daecore.daemon.attachments import AttachmentRegistry, install_registry
from daecore.daemon.maintenance import identity as maintenance_identity
from daecore.daemon.maintenance.records import MaintenancePhase
from daecore.operations.context import current_operation_context
from daecore.operations.contract import Initiator
from daecore.operations.frozen_read import FrozenReadRefused
from daecore.operations.runtime import operation_scope
from daecore.relay_support import identity, protocol
from daecore.server import maintenance, update_window
from daecore.server.frozen_reads import FrozenReads
from daecore.server.http.builder import wrap_http_app
from tests._helpers.replies import internal_packet, rendered
from tests.server._auth_support import ticket_header
from tests.server.test_frozen_reads import frozen_world as frozen_world


@pytest.fixture
def window(canonical_store_authority, request, monkeypatch):
    world = request.getfixturevalue('frozen_world')
    world.view.close()
    current_operation_context().release_admission_lease()
    scenario = getattr(request, 'param', None)
    owner_config = world.serving.config()
    if scenario == 'index-location':
        from daecore.storage.index import connections, generations

        owner_config = replace(owner_config, index_path=owner_config.index_path.with_name('requested-index.db'))
        with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
            target = generations.begin_generation(owner_config.index_path)
            with closing(connections.open_db(world.serving.config().index_path)) as source:
                with closing(connections.open_db(target)) as destination:
                    source.backup(destination)
            generations.commit_generation(owner_config.index_path, target)
    elif scenario == 'signature':
        owner_config = replace(owner_config, registry_signature='c' * 16)
    if scenario == 'generation':
        from daecore.storage.index import connections, generations

        with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
            target = generations.begin_generation(world.serving.config().index_path)
            with closing(connections.open_db(world.serving.config().index_path)) as source:
                with closing(connections.open_db(target)) as destination:
                    source.backup(destination)
                    destination.execute("UPDATE chunks SET corpus_state='sealed', corpus_state_reason='superseded' "
                                        "WHERE id=?", (world.chunk_id,))
                    destination.commit()
            generations.commit_generation(world.serving.config().index_path, target)
    monkeypatch.setattr(update_window, 'utc_now', lambda: world.clock[0])
    monkeypatch.setattr(maintenance_identity, 'utc_now', lambda: world.clock[0])
    monkeypatch.setattr(process_control, 'resolve_endpoint', lambda: ('https://127.0.0.1:12348',
                                                                     '127.0.0.1', 12348, False))
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_args: False)
    registry = install_registry(AttachmentRegistry())
    registry.install_attach_token('fixture-secret')
    monkeypatch.setattr(identity, 'daemon_secret_for', lambda *_args: 'fixture-secret')
    monkeypatch.setattr(identity, 'credential_header', lambda *_args, **_kwargs:
                        ticket_header(registry, 'fixture-secret'))
    app = wrap_http_app(Starlette())
    stopped = []
    if scenario == 'retained':
        from daecore import lifecycle_gate

        monkeypatch.setattr(identity, 'tcp_alive', lambda *_args: not stopped)
        monkeypatch.setattr(process_control, 'daemon_health', lambda *_a, **_k: {'version': 'test', 'pid': 101, 'drain': {}})
        monkeypatch.setattr(process_control, 'owned_daemon_pid', lambda *_a, **_k: 101)
        original_identity = lifecycle_gate.process_start_identity
        monkeypatch.setattr(lifecycle_gate, 'process_start_identity',
                            lambda pid: 'retained-fixture' if pid == 101 else original_identity(pid))

        def stop(_host, _port, pid, _start):
            assert world.serving._frozen_reads is None
            stopped.append(pid)
            return True

        monkeypatch.setattr(process_control, 'stop_drained_daemon', stop)
        monkeypatch.setattr(process_control, 'wait_for_endpoint_down', lambda *_a, **_k: True)

    async def post(payload, headers=None, route=protocol.UPDATE_WINDOW_ROUTE):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            return await client.post(route, json=payload,
                                     headers=headers or ticket_header(registry, 'fixture-secret'))

    calls = []
    intercept = [None]

    def send(request, *, timeout):
        payload = json.loads(request.data)
        calls.append(payload)
        from urllib.parse import urlparse

        response = asyncio.run(post(payload, dict(request.header_items()), urlparse(request.full_url).path))
        body = response.json()
        if intercept[0] is not None:
            body = intercept[0](payload, body)
        if response.status_code != 200:
            raise HTTPError(request.full_url, response.status_code, 'fixture refusal', {}, None)
        result = io.BytesIO(json.dumps(body).encode())
        result.status = 200
        return result

    monkeypatch.setattr(identity, 'urlopen', send)

    def quiesce(intent, *, timeout_sec):
        body, status = maintenance.quiesce_for_maintenance(
            {'intent_hash': intent.intent_hash, 'correlation_id': intent.correlation_id},
            timeout_sec=timeout_sec)
        assert status == 200 and body['quiesced']
        # This branch exercises the handshake independently of process control.
        # The retained scenario uses the real entry and authenticated routes.
        return fence.DaemonStopResult(False, 'in-process serving fixture')

    monkeypatch.setattr(fence, 'quiesce_and_stop_daemon', quiesce)
    events = [dict(kind='update.phase_duration', update_id='prior', phase=phase, duration_ms=1000)
              for phase in ('fence_entry', 'fence_to_checkpoint_manifest', 'manifest_to_cutover',
                            'cutover_to_reopen', 'restart')]
    result = dict(id='prior', status='committed', daemon_restarted=True)
    operation_type = (scenario if scenario and scenario.startswith('daecore.')
                      else 'daecore.internal.runtime.update')
    with operation_scope(operation_type, initiator=Initiator.INTERNAL) as operation:
        owner = fence.enter_offline_maintenance(
            owner_config, operation_context=operation,
            operation_journal_kind='runtime-update-v1', operation_journal_id='fixture-update',
            update_read_measurement=(events, result) if scenario == 'retained' else None)
        payload = dict(version=protocol.UPDATE_WINDOW_VERSION, action='open',
                       operation_id=owner.manifest.operation_id, manifest_hash=owner.manifest.manifest_hash,
                       intent_hash=owner.intent.intent_hash, correlation_id=owner.intent.correlation_id,
                       retry_after_sec=5, timeout_sec=1,
                       sources=maintenance_identity.frozen_read_sources(owner_config))
        try:
            yield SimpleNamespace(world=world, owner=owner, calls=calls, intercept=intercept,
                                  post=post, payload=payload, events=events, result=result, stopped=stopped)
        finally:
            world.serving.update_window.handle(dict(payload, action='close'), view_factory=FrozenReads, timeout_sec=3)
            if operation.offline_ready and owner.lease.read_decision().active:
                owner.defer_to_recovery()
            else:
                owner.lease.release()


def open_window(window, **kwargs):
    return window.owner.open_read_window('127.0.0.1', 12348, events=window.events,
                                        result=window.result, timeout_sec=1, **kwargs)


@pytest.mark.parametrize('window', ['retained'], indirect=True)
def test_normal_entry_retains_reads_then_stops_the_exact_daemon_before_cutover(window):
    assert window.owner._daemon_lock is None
    assert window.stopped == []
    view = window.world.serving.update_window.view()
    assert internal_packet(view.call('inspect', id=window.world.record.id))['ok']
    window.owner.mark_cutover()
    assert window.owner.manifest.phase is MaintenancePhase.CUTOVER
    assert window.stopped == [101]
    assert window.owner._daemon_lock is not None
    with pytest.raises(MCPError, match='updating'):
        view.call('health')


@pytest.mark.parametrize('window', ['retained'], indirect=True)
def test_lost_close_acknowledgement_prevents_stop_and_cutover_until_retried(window):
    def lost_close(payload, body):
        if payload.get('action') == 'close':
            raise TimeoutError('close acknowledgement lost')
        return body

    window.intercept[0] = lost_close
    with pytest.raises(TimeoutError, match='acknowledgement lost'):
        window.owner.mark_cutover()
    assert window.stopped == []
    assert window.owner.manifest.phase is MaintenancePhase.FENCED
    window.intercept[0] = None
    window.owner.mark_cutover()
    assert window.stopped == [101]
    assert window.owner.manifest.phase is MaintenancePhase.CUTOVER


def test_recovery_closes_a_quiesced_daemon_even_before_the_open_handshake(window):
    assert window.world.serving.update_window.view() is None
    body, status = maintenance.quiesce_for_maintenance({
        'intent_hash': window.owner.intent.intent_hash,
        'correlation_id': window.owner.intent.correlation_id}, timeout_sec=1)
    assert status == 200 and body['quiesced'], body
    # A request delayed behind recovery must not create a new snapshot.
    assert open_window(window) is None
    assert window.world.serving.update_window.view() is None


def test_handshake_binds_the_fenced_snapshot_and_retains_real_reads(window):
    answer = open_window(window)
    assert answer is not None, window.calls
    assert answer['state'] == 'open' and answer['retry_after_sec'] == 5
    assert answer['operation_id'] == window.owner.manifest.operation_id
    view = window.world.serving.update_window.view()
    packet = internal_packet(view.call('inspect', id=window.world.record.id, workspaces='all'))
    assert packet['ok'], packet
    assert answer == open_window(window)
    assert window.world.serving.update_window.view() is view
    window.owner.close_read_window()
    with pytest.raises(MCPError, match='updating'):
        view.call('health')


def mcp_request(request_id, method, params):
    """A sessionless client request, independent of the relay implementation."""
    frame = {'jsonrpc': '2.0', 'id': request_id, 'method': method, 'params': {**params, '_meta': {
        'io.modelcontextprotocol/protocolVersion': '2026-07-28',
        'io.modelcontextprotocol/clientInfo': {'name': 'test-client', 'version': '1'},
        'io.modelcontextprotocol/clientCapabilities': {},
    }}}
    headers = {'Content-Type': 'application/json', 'Accept': 'application/json, text/event-stream',
               'MCP-Protocol-Version': '2026-07-28', 'Mcp-Method': method}
    if 'name' in params:
        headers['Mcp-Name'] = params['name']
    elif 'uri' in params:
        headers['Mcp-Name'] = params['uri']
    return frame, headers


def test_http_routes_only_the_approved_reads_through_the_frozen_view(window, monkeypatch):
    from daecore.observability import rolling
    from daecore.server import application
    from daecore.server.attachments import attachment_registry
    from tests.server.test_frozen_reads import _tool, arguments

    assert open_window(window)['state'] == 'open'
    app = application.create_application(application.AgentFeatures(classifier_installed=True)).streamable_http_app()
    before = (window.world.store.backend.activity_revision(), rolling.MCP_CALLS.entries(), rolling.RECALLS.entries())
    monkeypatch.setenv('DAECORE_PROFILE_RECALL', '1')

    async def call(client, method, params):
        frame, headers = mcp_request(1, method, params)
        response = await client.post('/mcp', json=frame, headers={
            **headers, **ticket_header(attachment_registry(), 'fixture-secret')})
        assert response.status_code == 200, response.text
        if 'text/event-stream' in response.headers['content-type']:
            frames = [json.loads(line.removeprefix('data:')) for line in response.text.splitlines()
                      if line.startswith('data:')]
            return next(row for row in frames if row.get('id') == 1)
        return response.json()

    async def exercise():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url='http://127.0.0.1:7424'
        ) as client:
            answer = await call(client, 'tools/call', {'name': 'inspect', 'arguments': {
                'id': window.world.record.id, 'workspaces': 'all'}})
            packet = json.loads(answer['result']['content'][0]['text'])
            assert not answer['result'].get('isError'), answer
            assert packet['content'] == window.world.record.content
            assert window.world.record.id.startswith(packet['id'])
            for name in ('recall', 'browse', 'browse_words', 'health'):
                answer = await call(client, 'tools/call', {'name': _tool(name),
                                                           'arguments': arguments(window.world, name)})
                assert 'error' not in answer and not answer['result'].get('isError'), answer
                if name == 'recall':
                    assert 'Rebuild the cache nightly.' in answer['result']['content'][0]['text']
            for name in ('remember', 'fetch_stats', 'not_a_tool'):
                refused = await call(client, 'tools/call', {'name': name, 'arguments': {}})
                assert refused['error'] == protocol.update_window_refusal(5), refused
            refused = await call(client, 'resources/read', {'uri': 'daecore://capabilities'})
            assert refused['error'] == protocol.update_window_refusal(5)
            assert 'result' in await call(client, 'server/discover', {})
            attach = await client.post(protocol.ATTACH_ROUTE_ACQUIRE, json={'kind': 'conversation'},
                                       headers=ticket_header(attachment_registry(), 'fixture-secret'))
            assert attach.status_code == 503 and 'attachment_id' not in attach.json()
            assert protocol.supports_update_window(attach.json()['capabilities'])

    asyncio.run(exercise())
    assert drain.get_controller().state is drain.DrainState.DRAINED
    assert before == (window.world.store.backend.activity_revision(), rolling.MCP_CALLS.entries(), rolling.RECALLS.entries())


def test_close_waits_for_the_actual_http_reply_to_finish(window):
    from concurrent.futures import ThreadPoolExecutor

    from daecore.server import application
    from daecore.server.attachments import attachment_registry

    assert open_window(window)['state'] == 'open'
    app = application.create_application(application.AgentFeatures(classifier_installed=True)).streamable_http_app()
    entered, release = threading.Event(), threading.Event()
    messages = []

    async def drive():
        frame, client_headers = mcp_request(7, 'tools/call', {
            'name': 'inspect', 'arguments': {'id': window.world.record.id}})
        raw, sent = json.dumps(frame).encode(), False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {'type': 'http.request', 'body': raw, 'more_body': False}
            await asyncio.Event().wait()

        async def send(message):
            if message['type'] == 'http.response.body' and message.get('body'):
                entered.set()
                assert await asyncio.to_thread(release.wait, 5)
            messages.append(message)

        headers = {**client_headers, **ticket_header(attachment_registry(), 'fixture-secret'),
                   'Host': '127.0.0.1:7424', 'Content-Length': str(len(raw))}
        scope = {'type': 'http', 'http_version': '1.1', 'method': 'POST', 'path': '/mcp',
                 'raw_path': b'/mcp', 'query_string': b'', 'scheme': 'http', 'root_path': '',
                 'server': ('127.0.0.1', 7424), 'client': ('127.0.0.1', 1234),
                 'headers': [(k.lower().encode(), v.encode()) for k, v in headers.items()]}
        async with app.router.lifespan_context(app):
            await app(scope, receive, send)

    with ThreadPoolExecutor(1) as callers:
        running = callers.submit(asyncio.run, drive())
        try:
            assert entered.wait(3)
            with pytest.raises(fence.MaintenanceFenceError, match='did not acknowledge'):
                window.owner.close_read_window(timeout_sec=.05)
            assert window.owner._read_window is not None
        finally:
            release.set()
        running.result(timeout=4)
    window.owner.close_read_window(timeout_sec=1)
    assert window.owner._read_window is None
    assert messages[-1]['type'] == 'http.response.body' and not messages[-1].get('more_body')


@pytest.mark.parametrize('already_open', [False, True])
def test_missing_measurement_keeps_the_offline_path_without_capture(window, already_open):
    if already_open:
        assert open_window(window)['state'] == 'open'
    window.calls.clear()
    window.events.pop()
    assert open_window(window) is None
    assert [row['action'] for row in window.calls] == (['close'] if already_open else [])


@pytest.mark.parametrize('window', ['generation'], indirect=True)
def test_capture_uses_the_published_generation_and_keeps_resident_models(window):
    assert open_window(window)['state'] == 'open'
    view = window.world.serving.update_window.view()
    assert view.searcher() is not window.world.searcher
    assert view.searcher().generation == window.owner.manifest.frozen_identity.index_generation
    assert view.searcher().reranker is window.world.searcher.reranker
    reply = view.call('inspect', id=window.world.chunk_id, workspaces='all')
    assert internal_packet(reply)['ok'] and rendered(reply)['archived'] is True


@pytest.mark.parametrize('window', ['index-location', 'signature'], indirect=True)
def test_cached_serving_config_cannot_acknowledge_another_snapshot(window):
    assert open_window(window) is None
    assert window.world.serving.update_window.handle(window.payload, view_factory=FrozenReads)[0]['state'] == 'closed'


@pytest.mark.parametrize('key', ['index_file', 'store_file', 'index_generation'])
def test_capture_checks_the_actual_reader_sources(window, key):
    payload = dict(window.payload, sources={**window.payload['sources'], key: 'another source'})
    response = asyncio.run(window.post(payload))
    assert response.status_code == 200 and response.json()['state'] == 'closed'


def test_a_replayed_grant_cannot_change_its_source_binding(window):
    assert open_window(window)['state'] == 'open'
    payload = dict(window.payload, sources={**window.payload['sources'], 'store_file': 'another store'})
    response = asyncio.run(window.post(payload))
    assert response.status_code == 409
    assert 'sources changed' in response.json()['error']
    assert open_window(window)['state'] == 'open'


@pytest.mark.parametrize('already_open', [False, True])
def test_a_lost_source_proof_falls_back_only_after_any_existing_pin_closes(window, monkeypatch, already_open):
    if already_open:
        assert open_window(window)['state'] == 'open'
    window.calls.clear()

    def unreadable(_config):
        raise OSError('source pointer is unreadable')

    monkeypatch.setattr(maintenance_identity, 'frozen_read_sources', unreadable)
    assert open_window(window) is None
    assert [row['action'] for row in window.calls] == (['close'] if already_open else [])


def test_an_unknown_predecessor_route_keeps_the_offline_path(window, monkeypatch):
    def old_runtime(request, **_kwargs):
        raise HTTPError(request.full_url, 404, 'old runtime', {}, None)

    monkeypatch.setattr(identity, 'urlopen', old_runtime)
    assert open_window(window) is None
    assert window.world.serving.update_window.view() is None


def test_a_lost_capture_ack_requires_a_bound_close_before_fallback(window):
    def lose_open(payload, body):
        if payload['action'] == 'open':
            raise TimeoutError('response lost after capture')
        return body

    window.intercept[0] = lose_open
    assert open_window(window) is None
    assert [row['action'] for row in window.calls] == ['open', 'close']
    with pytest.raises(RuntimeError, match='updating'):
        window.world.serving.update_window.view()


def test_capture_cannot_bypass_http_authentication(window):
    response = asyncio.run(window.post(window.payload, {'Authorization': 'Bearer invalid'}))
    assert response.status_code == 401
    assert window.world.serving.update_window.view() is None


@pytest.mark.parametrize('field,value', [('manifest_hash', 'f' * 64), ('operation_id', 'other'),
                                        ('intent_hash', 'a' * 64), ('correlation_id', 'b' * 32)])
def test_capture_requires_the_exact_fenced_operation(window, field, value):
    response = asyncio.run(window.post(dict(window.payload, **{field: value})))
    assert response.status_code == 409, response.json()
    assert window.world.serving.update_window.view() is None


def test_capture_requires_both_drain_and_background_quiescence(window):
    drain.get_controller().reopen_after_failed_maintenance()
    response = asyncio.run(window.post(window.payload))
    assert response.status_code == 409
    drain.get_controller().request_drain()
    drain.get_controller().wait_for_drain(timeout_sec=0)
    quiescence.get_quiescence_controller().reopen_after_failed_maintenance()
    response = asyncio.run(window.post(window.payload))
    assert response.status_code == 409


def test_capture_requires_the_main_exclusive_admission_lock(window):
    window.owner.operation_context.release_admission_lease()
    response = asyncio.run(window.post(window.payload))
    assert response.status_code == 409


@pytest.mark.parametrize('phase', ['cutover', 'rollback'])
def test_capture_refuses_later_phases_even_with_their_current_manifest_hash(window, phase):
    if phase == 'cutover':
        window.owner.mark_cutover()
    else:
        window.owner.begin_rollback(reason='fixture rollback')
    response = asyncio.run(window.post(dict(window.payload, manifest_hash=window.owner.manifest.manifest_hash)))
    assert response.status_code == 409
    assert window.world.serving.update_window.view() is None


def test_close_tombstone_prevents_a_delayed_capture(window):
    response = asyncio.run(window.post(dict(window.payload, action='close')))
    assert response.json()['state'] == 'closed'
    assert open_window(window) is None
    assert window.world.serving.update_window.view() is None


def test_closure_ack_waits_for_the_actual_reader_and_blocks_cutover(window):
    assert open_window(window)['state'] == 'open'
    view = window.world.serving.update_window.view()
    entered, release = threading.Event(), threading.Event()
    results = []

    def body():
        entered.set()
        assert release.wait(5)

    def reader():
        try:
            view.submit('browse', body).result()
        except RuntimeError as exc:
            results.append(str(exc))

    worker = threading.Thread(target=reader)
    worker.start()
    try:
        assert entered.wait(2)
        with pytest.raises(fence.MaintenanceFenceError):
            window.owner.close_read_window(timeout_sec=0.01)
        assert window.owner.manifest.phase is MaintenancePhase.FENCED
        assert worker.is_alive()
    finally:
        release.set()
        worker.join(3)
    assert not worker.is_alive() and results and 'updating' in results[0]
    window.owner.close_read_window()
    window.owner.mark_cutover()
    assert window.owner.manifest.phase is MaintenancePhase.CUTOVER


def test_owner_loss_revokes_an_idle_view_without_a_request_or_restart(window):
    assert open_window(window)['state'] == 'open'
    view = window.world.serving.update_window.view()
    window.owner.lease.release()
    # Joining the idle watcher proves it observed lease loss, not merely that
    # a subsequent request noticed it. The server still owns the reader drain.
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            view.capability.read_time('health', now=window.world.at)
        except RuntimeError:
            break
        threading.Event().wait(0.02)
    else:
        pytest.fail('owner loss did not close the idle capability')
    view.close(timeout=2)


def test_recovery_can_quiesce_the_retained_daemon_after_owner_loss(window):
    from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease

    assert open_window(window)['state'] == 'open'
    view = window.world.serving.update_window.view()
    window.owner.lease.release()
    attempt = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='daecore.internal.runtime.update')
    assert attempt.lease is not None
    with attempt.lease:
        body, status = maintenance.quiesce_for_maintenance(
            {'intent_hash': window.owner.intent.intent_hash,
             'correlation_id': window.owner.intent.correlation_id}, timeout_sec=1)
        assert status == 200 and body['quiesced'], body
        with pytest.raises(RuntimeError, match='updating'):
            view.capability.read_time('health', now=window.world.at)
        # Only closure is allowed: adoption never reuses the old grant.
        response = asyncio.run(window.post(window.payload))
        assert response.json()['state'] == 'closed'


def test_due_forget_closes_the_negotiated_window(window, monkeypatch):
    due = window.world.at + timedelta(seconds=1)
    monkeypatch.setattr(update_window, 'unresolved_forget_requests',
                        lambda _config: [SimpleNamespace(status='pending', execute_after=due)])
    assert open_window(window)['forget_at'].startswith('2026-10-09T10:00:01')
    view = window.world.serving.update_window.view()
    window.world.clock[0] = due
    with pytest.raises(MCPError, match='updating'):
        view.call('recall', query='cache', workspaces='all')
    assert open_window(window) is None


@pytest.mark.parametrize('window', ['daecore.cli.store.restore'], indirect=True)
def test_other_offline_operations_never_gain_a_read_window(window):
    response = asyncio.run(window.post(window.payload))
    assert response.status_code == 409
    assert window.world.serving.update_window.view() is None
    with pytest.raises(fence.MaintenanceFenceError, match='only the original fenced update'):
        open_window(window)
    assert window.calls == []


@pytest.mark.parametrize('field,value', [
    ('snapshot_sha256', 'f' * 64), ('frozen_at', '2026-10-09T09:00:00Z'),
    ('operation_id', 'other'), ('manifest_hash', 'f' * 64),
    ('retry_after_sec', 90), ('forget_at', 'damaged'),
])
def test_an_unbound_capture_ack_is_released_before_offline_fallback(window, field, value):
    window.intercept[0] = lambda payload, body: (
        dict(body, **{field: value}) if payload['action'] == 'open' else body)
    assert open_window(window) is None
    assert [row['action'] for row in window.calls] == ['open', 'close']
    with pytest.raises(RuntimeError, match='updating'):
        window.world.serving.update_window.view()


def test_an_unknown_release_outcome_cannot_authorize_cutover(window):
    assert open_window(window)['state'] == 'open'
    window.intercept[0] = lambda _payload, body: dict(body, operation_id='wrong-update')
    with pytest.raises(fence.MaintenanceFenceError, match='invalid frozen read acknowledgement'):
        window.owner.mark_cutover()
    assert window.owner.manifest.phase is MaintenancePhase.FENCED
    window.intercept[0] = None
    window.owner.mark_cutover()
    assert window.owner.manifest.phase is MaintenancePhase.CUTOVER


def test_a_capture_timeout_retains_ownership_until_actual_cleanup(window, monkeypatch):
    from contextlib import contextmanager

    entered, release = threading.Event(), threading.Event()
    original = window.world.serving.inspection_store

    @contextmanager
    def blocked_store():
        entered.set()
        assert release.wait(5)
        with original() as store:
            yield store

    monkeypatch.setattr(window.world.serving, 'inspection_store', blocked_store)
    try:
        response = asyncio.run(window.post(dict(window.payload, timeout_sec=0.01)))
        assert entered.wait(1)
        assert response.status_code == 409
        assert 'not finished closing' in response.json()['error']
    finally:
        release.set()
    response = asyncio.run(window.post(dict(window.payload, action='close')))
    assert response.status_code == 200 and response.json()['state'] == 'closed'


def test_capture_settles_late_serving_work_before_pinning(window):
    entered, release = threading.Event(), threading.Event()

    def late_work():
        entered.set()
        assert release.wait(3)

    window.world.serving.run_background('fixture-late-work', late_work)
    try:
        assert entered.wait(1)
        response = asyncio.run(window.post(dict(window.payload, timeout_sec=0.01)))
        assert response.status_code == 200 and response.json()['state'] == 'closed'
        assert window.world.serving.update_window.view() is None
    finally:
        release.set()


def test_each_reply_rechecks_ownership_even_if_the_idle_watcher_is_delayed(window, monkeypatch):
    start = threading.Thread.start
    monkeypatch.setattr(threading.Thread, 'start', lambda thread: (
        None if thread.name == 'daecore-frozen-forget' else start(thread)))
    assert open_window(window)['state'] == 'open'
    view = window.world.serving.update_window.view()
    with pytest.raises(FrozenReadRefused, match='updating') as refused:
        view.submit('browse', lambda: window.owner.lease.release()).result()
    assert refused.value.error == protocol.update_window_refusal(5)
    with pytest.raises(FrozenReadRefused, match='updating'):
        window.world.serving.update_window.view()


@pytest.mark.parametrize('probe', ['admission', 'lifecycle'])
def test_a_failed_ownership_probe_closes_the_view_as_daecores_own_error(window, monkeypatch, probe):
    import errno
    import os

    from daecore._exclusive_lock import LifecycleLockError, LockFault, OperationAdmissionLockError
    from daecore.lifecycle_gate import MaintenanceDecision

    start = threading.Thread.start
    monkeypatch.setattr(threading.Thread, 'start', lambda thread: (
        None if thread.name == 'daecore-frozen-forget' else start(thread)))
    assert open_window(window)['state'] == 'open'
    view = window.world.serving.update_window.view()
    denial = PermissionError(errno.EACCES, os.strerror(errno.EACCES))
    if probe == 'admission':
        name, working = 'exclusive_admission_held', update_window.exclusive_admission_held

        def denied():
            raise OperationAdmissionLockError.from_fault('operation admission lock', denial)
    else:
        name, working = 'read_lifecycle_decision', update_window.read_lifecycle_decision

        def denied():
            # A lease the reader could not check fails closed and keeps its fault.
            return MaintenanceDecision(active=True, retryable=True, reason='cannot verify',
                                       fault=LifecycleLockError.from_fault('lifecycle lease', denial))

    monkeypatch.setattr(update_window, name, denied)
    # Never "updating, retry": the reply and the next request both carry the operator's fault.
    with pytest.raises(LockFault):
        view.submit('browse', lambda: None).result()
    with pytest.raises(LockFault):
        window.world.serving.update_window.view()
    frame = {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {'name': 'browse', 'arguments': {}}}
    response = asyncio.run(window.post(frame, route=protocol.MCP_ROUTE))
    error = response.json()['error']
    assert response.status_code == 500
    assert (error['code'], error['data']['code'], error['data']['retryable'], error['data']['action_by']) == (
        -32040, {'admission': 'operation_lock_failed', 'lifecycle': 'lifecycle_lock_failed'}[probe], False, 'operator')
    # The view stays closed once the probe works again.
    monkeypatch.setattr(update_window, name, working)
    with pytest.raises(FrozenReadRefused, match='updating'):
        window.world.serving.update_window.view()


@pytest.mark.parametrize('action', [[], {}, None, True, 'resume'])
def test_malformed_actions_never_capture(window, action):
    response = asyncio.run(window.post(dict(window.payload, action=action)))
    assert response.status_code == 400
    assert window.world.serving.update_window.view() is None


@pytest.mark.parametrize('version', [True, 1.0, 2, None, '1'])
def test_unknown_handshake_versions_never_capture(window, version):
    response = asyncio.run(window.post(dict(window.payload, version=version)))
    assert response.status_code == 400
    assert window.world.serving.update_window.view() is None


@pytest.mark.parametrize('timeout', [True, -1, 301, None, 10 ** 400])
def test_malformed_wait_budgets_refuse_without_capture(window, timeout):
    response = asyncio.run(window.post(dict(window.payload, timeout_sec=timeout)))
    assert response.status_code == 400
    assert window.world.serving.update_window.view() is None


def test_a_waiting_writer_is_not_proof_of_exclusive_admission(isolated_control):
    from daecore.operations.lease import acquire_operation_admission_lease, exclusive_admission_held

    assert not exclusive_admission_held()
    shared = acquire_operation_admission_lease(exclusive=False)
    waiting, won, finish = threading.Event(), threading.Event(), threading.Event()
    failures = []

    def writer():
        try:
            lease = acquire_operation_admission_lease(exclusive=True, timeout_sec=3, on_wait=waiting.set)
            assert lease is not None
            with lease:
                won.set()
                assert finish.wait(3)
        except BaseException as exc:  # noqa: BLE001 - report a worker assertion on the test thread
            failures.append(exc)

    worker = threading.Thread(target=writer)
    worker.start()
    try:
        assert waiting.wait(1)
        assert not exclusive_admission_held()  # The priority gate is held; the main lock is shared.
        shared.release()
        assert won.wait(1)
        assert exclusive_admission_held()
    finally:
        shared.release()
        finish.set()
        worker.join(3)
    assert not worker.is_alive() and not failures
    assert not exclusive_admission_held()
