"""HTTP routes, authentication, completed-response spans and drain gates."""
from __future__ import annotations

import json

from daecore.daemon.identity import (
    REPLACEMENT_REQUEST_SCHEMA,
)
from daecore.relay import (
    ATTACH_ROUTE_ACQUIRE,
    ATTACH_ROUTE_CHALLENGE,
    ATTACH_ROUTE_READY,
    ATTACH_ROUTE_RELEASE,
    ATTACH_ROUTE_RENEW,
    CHALLENGE_BODY_LIMIT,
    CHALLENGE_TTL_SEC,
    DRAIN_REFUSAL_ERROR,
    HEALTH_ROUTE,
    MCP_ROUTE,
    public_health_view,
)
from daecore.server import attachments as server_attachments
from daecore.server import health as server_health
from daecore.server import http_admission as server_http_admission
from daecore.server import maintenance as server_maintenance
from daecore.server.auth_gate import (
    PRINCIPAL_SCOPE_KEY,
    SCOPE_CONTENT,
    AuthenticationGateASGI,
)
from daecore.server.lifecycle import get_context


def wrap_http_app(app):
    """Attach daemon routes, authentication, demand accounting, and drain gates.

    Each SDK application gets its own routes and admission cache. Authentication
    runs before request spans or demand; health and administration stay reachable
    during drain without keeping the daemon alive.
    """
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from daecore.daemon.drain import get_controller
    from daecore.daemon.version_policy import is_downgrade
    from daecore.operations.errors import OperationRefusedError

    maintenance_cache = server_http_admission._MaintenanceAdmissionCache(
        server_maintenance.maintenance_admission_refusal,
    )

    class _DrainGateMW(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            controller = get_controller()
            path = request.url.path
            # /admin/* and /health bypass the drain gate so the
            # explicit updater and monitoring tools stay reachable
            # while the daemon is shutting down.
            if path.startswith('/admin/') or path in {
                HEALTH_ROUTE, ATTACH_ROUTE_READY, ATTACH_ROUTE_CHALLENGE,
            }:
                # Health, readiness, and the credential challenge are
                # diagnostic or credential observations. None of them may
                # create demand or join the drain counter; only /attach
                # itself becomes a lease. A draining daemon still answers
                # challenges so an authenticated frame can reach its
                # drain refusal instead of an anonymous 401.
                return await call_next(request)
            maintenance = await maintenance_cache.get()
            if maintenance is not None or not controller.is_accepting_requests():
                if maintenance is not None:
                    return JSONResponse(maintenance, status_code=503)
                return JSONResponse(
                    {
                        'error': DRAIN_REFUSAL_ERROR,
                        'state': controller.state.value,
                    },
                    status_code=503,
                )
            if request.method == 'GET':
                # A streamable-HTTP GET is the long-lived server->client
                # listen stream, not work: it must neither hold the
                # demand lifetime (an idle host with an open stream would
                # make the daemon resident) nor enter the drain counter
                # (a held stream would pin wait_for_drain to its force
                # timeout). Every content tool call is a POST and gets
                # the full admitted span. New streams are still refused
                # above once a drain begins.
                return await call_next(request)
            if not controller.try_admit_request():
                return JSONResponse(
                    {
                        'error': DRAIN_REFUSAL_ERROR,
                        'state': controller.state.value,
                    },
                    status_code=503,
                )
            # Admission opens the request span; the OUTER pure-ASGI
            # wrapper closes it once the response has fully completed.
            # BaseHTTPMiddleware's call_next returns at response START
            # (header time) — for the SSE tool surface that is BEFORE
            # the tool body runs, so ending the span here would let the
            # final-detach grace (and a drain) treat an executing tool
            # as finished and shut the daemon down mid-call.
            span = request.scope.get('daecore.request_span')
            registry = server_attachments._attachment_registry()
            try:
                if registry is not None:
                    registry.begin_request()
            except BaseException:
                # Drain admission and lifetime admission form one span.
                # If lifetime accounting cannot open, release the drain
                # count immediately or every replacement will wait on a
                # request that never reached the application.
                controller.finish_request()
                raise
            if isinstance(span, dict):
                span['admitted'] = True
                return await call_next(request)
            # No outer wrapper (direct app use in tests): close inline.
            try:
                return await call_next(request)
            finally:
                controller.finish_request()
                if registry is not None:
                    registry.end_request()

    app.add_middleware(_DrainGateMW)

    class _RequestSpanASGI:
        """Outermost ASGI wrapper owning request-span RELEASE.

        The span ends only when the response has fully completed — the
        final body message is sent, or the request coroutine unwinds
        (client disconnect, exception) — never at header time. Release
        is idempotent and fires only for spans the drain gate admitted.
        """

        def __init__(self, app):
            self._app = app

        def __getattr__(self, name):
            # Tests and tooling reach Starlette attributes (routes,
            # add_middleware) through the wrapper.
            return getattr(self._app, name)

        async def __call__(self, scope, receive, send):
            if scope.get('type') != 'http':
                await self._app(scope, receive, send)
                return
            span = {'admitted': False, 'ended': False}
            scope['daecore.request_span'] = span
            from daecore.server.response_write import RESPONSE_WRITE_SCOPE_KEY, ResponseWrite

            written = ResponseWrite() if scope.get('path') in (MCP_ROUTE, '/retrieval') and scope.get('method') == 'POST' else None
            if written is not None:
                scope[RESPONSE_WRITE_SCOPE_KEY] = written
            response_status, content_type = 0, ''

            def _end_span():
                if span['ended'] or not span['admitted']:
                    return
                span['ended'] = True
                get_controller().finish_request()
                registry = server_attachments._attachment_registry()
                if registry is not None:
                    registry.end_request()

            async def _send(message):
                nonlocal response_status, content_type
                await send(message)
                if written is not None:
                    if message.get('type') == 'http.response.start':
                        response_status = message['status']
                        content_type = dict(message.get('headers', ())).get(b'content-type', b'').decode('ascii')
                    elif message.get('type') == 'http.response.body':
                        written.append(message.get('body', b''))
                if (
                    message.get('type') == 'http.response.body'
                    and not message.get('more_body', False)
                ):
                    if written is not None:
                        await written.finish(content_type=content_type, status=response_status)
                    _end_span()

            try:
                await self._app(scope, receive, _send)
            finally:
                if written is not None:
                    written.close()
                _end_span()

    async def _admin_replace(request):
        try:
            payload = await request.json()
        except Exception:  # noqa: BLE001 untriaged
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        import asyncio as _asyncio
        loop = _asyncio.get_running_loop()

        def _replace_sync():
            controller = get_controller()
            # The versioned replacement request: schema 1 may carry the
            # candidate runtime's validated identity, which is evidence
            # this daemon verifies before honoring the drain — never
            # authority to select a runtime. A body without a schema is
            # the plain drain request restorations and shutdowns send.
            # An unknown schema fails closed: this daemon cannot know
            # what a future request shape obligates it to check.
            schema = payload.get('schema')
            if schema is not None and (
                type(schema) is not int
                or schema != REPLACEMENT_REQUEST_SCHEMA
            ):
                return ({
                    'error': 'unsupported replacement request schema',
                    'schema': schema,
                }, 400)
            target_version = payload.get('target_version')
            if target_version is not None and not isinstance(
                target_version, str,
            ):
                return ({
                    'error': 'target_version must be a string',
                }, 400)
            from daecore import __version__

            current = __version__
            if target_version and is_downgrade(target_version, current):
                return ({
                    'error': 'downgrade refused',
                    'current': current,
                    'target': target_version,
                }, 409)
            triggered = controller.request_drain()
            if triggered:
                server_maintenance.publish_pidfile_state_draining()
            final = controller.wait_for_drain(
                timeout_sec=controller.force_close_timeout_sec,
            )
            return ({
                'state': final.value,
                'triggered': triggered,
                'current_version': current,
                'target_version': target_version,
            }, 200)

        try:
            body, status = await loop.run_in_executor(
                None,
                lambda: server_http_admission._run_http_operation('/admin/replace', _replace_sync),
            )
        except OperationRefusedError as exc:
            return server_http_admission._http_operation_refusal(exc)
        return JSONResponse(body, status_code=status)

    async def _admin_maintenance_quiesce(request):
        try:
            payload = await request.json()
        except Exception:  # noqa: BLE001 untriaged
            payload = {}
        import asyncio as _asyncio
        loop = _asyncio.get_running_loop()
        requested_timeout = payload.get('timeout_sec') if isinstance(payload, dict) else None
        try:
            timeout_sec = float(requested_timeout)
        except (TypeError, ValueError):
            timeout_sec = 30.0
        timeout_sec = min(300.0, max(0.0, timeout_sec))
        try:
            body, status = await loop.run_in_executor(
                None,
                lambda: server_http_admission._run_http_operation(
                    '/admin/maintenance/quiesce',
                    lambda: server_maintenance.quiesce_for_maintenance(
                        payload,
                        timeout_sec=timeout_sec,
                    ),
                ),
            )
        except OperationRefusedError as exc:
            return server_http_admission._http_operation_refusal(exc)
        return JSONResponse(body, status_code=status)

    async def _admin_maintenance_reopen(request):
        try:
            payload = await request.json()
        except Exception:  # noqa: BLE001 untriaged
            payload = {}
        import asyncio as _asyncio
        loop = _asyncio.get_running_loop()
        try:
            body, status = await loop.run_in_executor(
                None,
                lambda: server_http_admission._run_http_operation(
                    '/admin/maintenance/reopen',
                    lambda: server_maintenance.reopen_after_failed_maintenance(payload),
                ),
            )
        except OperationRefusedError as exc:
            return server_http_admission._http_operation_refusal(exc)
        return JSONResponse(body, status_code=status)

    async def _health(request):
        # Build the snapshot OFF the event loop (like the admin routes):
        # even with the accelerator detection cached, the pidfile
        # read + drain/update lookups are blocking I/O, and /health must
        # stay responsive for concurrent /mcp requests + the drain gate.
        import asyncio as _asyncio
        import functools as _functools

        # Two tiers of one document: an unauthenticated reader gets the
        # identity fields the relay and launcher need to recognize a
        # Daecore daemon; the credential unlocks everything else. The
        # tier is decided first so the public read never computes the
        # posture block it would discard.
        authenticated = request.scope.get(PRINCIPAL_SCOPE_KEY) is not None
        build = _functools.partial(server_health._build_health_snapshot, include_private=authenticated)
        loop = _asyncio.get_running_loop()
        try:
            snap = await loop.run_in_executor(
                None,
                lambda: server_http_admission._run_http_operation(HEALTH_ROUTE, build),
            )
        except OperationRefusedError as exc:
            return server_http_admission._http_operation_refusal(exc)
        if not authenticated:
            return JSONResponse(public_health_view(snap))
        return JSONResponse(snap)

    async def _attach_route(request):
        return await server_attachments._handle_attach_request(request, JSONResponse, action='acquire')

    async def _attach_renew(request):
        return await server_attachments._handle_attach_request(request, JSONResponse, action='renew')

    async def _attach_release(request):
        return await server_attachments._handle_attach_request(request, JSONResponse, action='release')

    async def _attach_ready(request):
        return await server_attachments._handle_attach_request(request, JSONResponse, action='ready')

    async def _attach_challenge(request):
        """Answer a client nonce with this run's challenge answer.

        Public by design: it carries no content, proves nothing about the
        caller, and is how every credential is obtained. It bypasses the
        drain gate so a draining daemon can still be addressed by an
        authenticated frame, and it never counts as demand.
        """
        registry = server_attachments._attachment_registry()
        if registry is None:
            return JSONResponse(
                {'error': 'attachment registry unavailable', 'retryable': True},
                status_code=503,
            )
        # The only anonymous route that runs handler code reads a body,
        # so the body is bounded while it is read.
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > CHALLENGE_BODY_LIMIT:
                return JSONResponse({'error': 'invalid challenge nonce'}, status_code=400)
        try:
            payload = json.loads(bytes(body))
        except ValueError:  # a malformed body is a bad nonce
            payload = {}
        nonce = payload.get('nonce') if isinstance(payload, dict) else None
        answer = registry.issue_challenge(nonce)
        if answer is None:
            return JSONResponse({'error': 'invalid challenge nonce'}, status_code=400)
        return JSONResponse({'nonce': answer, 'ttl_sec': CHALLENGE_TTL_SEC})

    async def _retrieval(request):
        """Authenticated one-shot CLI retrieval over the daemon authority."""
        from daecore.retrieval.contracts import (
            RetrievalContractError,
            RetrievalRequest,
            RetrievalResponse,
        )

        # Content routes accept exactly one credential shape: the gate's
        # principal. There is no direct-call path into this handler.
        if not server_attachments._request_principal_has(request, SCOPE_CONTENT):
            return JSONResponse(
                RetrievalResponse.failure(
                    None,
                    mode='search',
                    error='retrieval authentication failed',
                    code='authentication_failed',
                ).to_payload(),
                status_code=403,
            )
        raw_length = request.headers.get('content-length')
        try:
            content_length = int(raw_length) if raw_length is not None else 0
        except ValueError:
            content_length = -1
        if content_length < 0 or content_length > 65_536:
            return JSONResponse(
                RetrievalResponse.failure(
                    None,
                    mode='search',
                    error='retrieval request body is too large',
                    code='request_too_large',
                ).to_payload(),
                status_code=413,
            )
        try:
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > 65_536:
                    return JSONResponse(
                        RetrievalResponse.failure(
                            None,
                            mode='search',
                            error='retrieval request body is too large',
                            code='request_too_large',
                        ).to_payload(),
                        status_code=413,
                    )
                body.extend(chunk)
            payload = json.loads(bytes(body))
        except (UnicodeError, ValueError):
            payload = None

        mode = (
            'inspect'
            if isinstance(payload, dict) and payload.get('mode') == 'inspect'
            else 'search'
        )
        parsed = None
        try:
            parsed = RetrievalRequest.from_payload(payload)
        except RetrievalContractError as exc:
            return JSONResponse(
                RetrievalResponse.failure(
                    None,
                    mode=mode,
                    error=str(exc),
                    code='invalid_request',
                ).to_payload(),
                status_code=400,
            )

        import asyncio as _asyncio

        from daecore.evidence_identity import EvidenceIdentityError
        from daecore.inference.model.registry import ModelStagingInProgress
        from daecore.memory.evidence_inspection import (
            InvalidContinuation,
            StaleEvidenceReference,
        )
        from daecore.server.reads.service import InspectionUnavailable, execute_retrieval

        serving = get_context()

        def _execute_retrieval():
            from daecore.server.tool_runtime import check_content_access

            with serving.request():
                check_content_access('retrieval', breach_check=True, content_readiness=parsed.mode == 'search')
                execution = execute_retrieval(parsed)
                from daecore.server.response_write import prepare_return

                return prepare_return(
                    execution.response.to_payload(), bundle=execution.bundle,
                    request=request, requester='cli',
                    retrieval_identity=(execution.response.ranking or {}).get('identity'),
                    eligible=(execution.response.ok and parsed.mode == 'search'
                              and execution.bundle is not None
                              and execution.bundle['selection']['status'] == 'confident'),
                )

        try:
            response_payload = await _asyncio.get_running_loop().run_in_executor(
                None,
                lambda: server_http_admission._run_http_operation(
                    '/retrieval',
                    _execute_retrieval,
                ),
            )
        except InvalidContinuation as exc:
            response_payload = RetrievalResponse.failure(
                parsed,
                mode=parsed.mode,
                error=str(exc),
                code='invalid_continuation',
            ).to_payload()
            return JSONResponse(response_payload, status_code=400)
        except EvidenceIdentityError as exc:
            response_payload = RetrievalResponse.failure(
                parsed,
                mode=parsed.mode,
                error=str(exc),
                code='invalid_reference',
            ).to_payload()
            return JSONResponse(response_payload, status_code=400)
        except InspectionUnavailable as exc:
            response_payload = RetrievalResponse.failure(
                parsed,
                mode=parsed.mode,
                error=str(exc),
                code='inspection_unavailable',
                retryable=True,
            ).to_payload()
            return JSONResponse(response_payload, status_code=503)
        except StaleEvidenceReference as exc:
            response_payload = RetrievalResponse.failure(
                parsed,
                mode=parsed.mode,
                error=str(exc),
                code='stale_reference',
            ).to_payload()
            return JSONResponse(response_payload, status_code=404)
        except OperationRefusedError as exc:
            response_payload = RetrievalResponse.failure(
                parsed,
                mode=parsed.mode,
                error=str(exc),
                code='operation_refused',
                retryable=True,
            ).to_payload()
            return JSONResponse(response_payload, status_code=503)
        except ModelStagingInProgress as exc:
            response_payload = RetrievalResponse.failure(
                parsed,
                mode=parsed.mode,
                error=str(exc),
                code='model_staging',
                retryable=True,
            ).to_payload()
            return JSONResponse(response_payload, status_code=503)
        except Exception as exc:  # noqa: BLE001 - closed daemon envelope
            from daecore.server.tool_runtime import content_error

            refusal = content_error('retrieval', 'cli', exc)
            if refusal is not None:
                data = refusal.data or {}
                code = next((code for flag, code in (
                    ('breach_active', 'breach_active'),
                    ('breach_gate_undecidable', 'breach_gate_undecidable'),
                    ('store_locked', 'store_locked'),
                    ('index_building', 'index_building'),
                    ('models_missing', 'models_missing'),
                    ('models_staging', 'model_staging'),
                    ('models_warming', 'models_warming'),
                    ('daemon_stopping', 'daemon_stopping'),
                ) if data.get(flag)), data.get('failure_class') or 'content_refused')
                return JSONResponse(RetrievalResponse.failure(
                    parsed, mode=parsed.mode, error=refusal.message, code=code,
                    retryable=bool(data.get('retryable', False)),
                ).to_payload(), status_code=503)
            response_payload = RetrievalResponse.failure(
                parsed,
                mode=parsed.mode,
                error=f'{type(exc).__name__}: {exc}',
                code='retrieval_failed',
            ).to_payload()
            return JSONResponse(response_payload, status_code=500)
        return JSONResponse(response_payload)

    app.routes.append(
        Route(ATTACH_ROUTE_ACQUIRE, _attach_route, methods=['POST']),
    )
    app.routes.append(
        Route(ATTACH_ROUTE_RENEW, _attach_renew, methods=['POST']),
    )
    app.routes.append(
        Route(ATTACH_ROUTE_RELEASE, _attach_release, methods=['POST']),
    )
    app.routes.append(
        Route(ATTACH_ROUTE_READY, _attach_ready, methods=['POST']),
    )
    app.routes.append(
        Route(ATTACH_ROUTE_CHALLENGE, _attach_challenge, methods=['POST']),
    )
    app.routes.append(
        Route('/retrieval', _retrieval, methods=['POST']),
    )
    app.routes.append(
        Route('/admin/replace', _admin_replace, methods=['POST']),
    )
    app.routes.append(
        Route(
            '/admin/maintenance/quiesce',
            _admin_maintenance_quiesce,
            methods=['POST'],
        ),
    )
    app.routes.append(
        Route(
            '/admin/maintenance/reopen',
            _admin_maintenance_reopen,
            methods=['POST'],
        ),
    )
    app.routes.append(
        Route(HEALTH_ROUTE, _health, methods=['GET']),
    )

    # The authentication gate is outermost: a refused request never opens
    # a request span, never enters the drain counter, and never becomes
    # demand. Bearer tickets are verified by the registry against this
    # run's secret and its accepted-ticket set. Outside a serve context
    # there is no registry and every credential fails closed.
    def _verify_ticket(ticket: str) -> bool:
        registry = server_attachments._attachment_registry()
        return registry is not None and registry.ticket_valid(ticket)

    return AuthenticationGateASGI(
        _RequestSpanASGI(app),
        verify_ticket=_verify_ticket,
    )
