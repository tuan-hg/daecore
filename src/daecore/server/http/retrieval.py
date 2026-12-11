"""The authenticated one-shot retrieval route the CLI uses."""
from __future__ import annotations

import json

from starlette.responses import JSONResponse

from daecore import exception_text
from daecore.evidence_identity import EvidenceIdentityError
from daecore.inference.model.registry import ModelStagingInProgress
from daecore.memory.evidence_inspection import (
    InvalidContinuation,
    StaleEvidenceReference,
)
from daecore.operations.errors import OperationRefusedError
from daecore.request_deadline import RequestDeadlineExceeded, note_answered
from daecore.server import attachments as server_attachments
from daecore.server.auth_gate import SCOPE_CONTENT
from daecore.server.reads.execution import InspectionUnavailable
from daecore.server.scoping import WorkspaceRegistryUnavailable
from daecore.server.tool_codes import MCP_TOOL_LOCK_FAULT_ERROR_CODE
from daecore.server.tool_runtime import run_http_tool


async def retrieval(request):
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

    def _execute_retrieval():
        from daecore.server.content_access import check_content_access
        from daecore.server.reads.execution import execute_retrieval

        check_content_access('retrieval', breach_check=True, content_readiness=parsed.mode == 'search')
        from daecore.memory.publication import preparation_scope
        from daecore.server.lifecycle import get_context
        from daecore.server.publication import PUBLICATION_HEADER, issue_ticket

        serving = get_context()
        with preparation_scope(serving.config(), serving.memory_store(prepare=False)):
            execution = execute_retrieval(parsed)
            from daecore.server.response_write import prepare_return

            response_payload = prepare_return(
                execution.response.to_payload(), bundle=execution.bundle,
                request=request, requester='cli',
                retrieval_identity=(execution.response.ranking or {}).get('identity'),
                eligible=(execution.response.ok and parsed.mode == 'search'
                          and execution.bundle is not None and bool(execution.bundle['items'])),
            )
            # JSONResponse encodes here, inside the same timed and admitted worker.
            status = 200
            if not execution.response.ok:
                status = 503 if execution.response.retryable else 500
                if execution.response.code == 'invalid_request':
                    status = 400
            response = JSONResponse(response_payload, status_code=status)
            fallback = JSONResponse(RetrievalResponse.failure(
                parsed, mode=parsed.mode, error='The prepared evidence is no longer available for publication.',
                code='content_publication_changed', retryable=True,
            ).to_payload())
            ticket = issue_ticket(response.body.decode('utf-8'), fallback.body.decode('utf-8'))
            if ticket is not None:
                response.headers[PUBLICATION_HEADER.decode('ascii')] = ticket
            if status == 200 and parsed.mode == 'search':
                # Only a search that replied ends a run of search timeouts; a refusal says nothing about time.
                note_answered()
            return response

    try:
        return await run_http_tool('/retrieval', _execute_retrieval, search=parsed.mode == 'search')
    except RequestDeadlineExceeded as exc:
        from daecore.observability.rolling import describe_search_timeouts

        timeouts = exc.search_timeouts
        repeating = timeouts is not None and timeouts['repeating']
        error = (f'Retrieval timed out after {exc.timeout_sec:g} seconds. {describe_search_timeouts(timeouts)}, '
                 'so retrying will not help; run `daecore doctor`.' if repeating else str(exc))
        return JSONResponse(RetrievalResponse.failure(
            parsed, mode=parsed.mode, error=error, retryable=not repeating,
            code='deadline_exceeded',
        ).to_payload(), status_code=503)
    except InvalidContinuation as exc:
        response_payload = RetrievalResponse.failure(
            parsed,
            mode=parsed.mode,
            error=str(exc),
            code='invalid_continuation',
        ).to_payload()
        return JSONResponse(response_payload, status_code=400)
    except EvidenceIdentityError as exc:
        from daecore.term import reference_reason

        response_payload = RetrievalResponse.failure(
            parsed,
            mode=parsed.mode,
            error=reference_reason(exc),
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
    except WorkspaceRegistryUnavailable as exc:
        # As a search reports it: the operator repairs the registry, so a retry alone cannot help.
        return JSONResponse(RetrievalResponse.failure(
            parsed, mode=parsed.mode, error=str(exc), code=exc.code,
        ).to_payload(), status_code=500)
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
        from daecore.server.content_access import content_error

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
            ) if data.get(flag)), data.get('code') or data.get('failure_class') or 'content_refused')
            # A failed coordination lock is the daemon's own fault, not a temporary unavailability.
            status = 500 if refusal.code == MCP_TOOL_LOCK_FAULT_ERROR_CODE else 503
            return JSONResponse(RetrievalResponse.failure(
                parsed, mode=parsed.mode, error=refusal.message, code=code,
                retryable=bool(data.get('retryable', False)),
            ).to_payload(), status_code=status)
        response_payload = RetrievalResponse.failure(
            parsed,
            mode=parsed.mode,
            error=exception_text.reason(exc),
            code='retrieval_failed',
        ).to_payload()
        return JSONResponse(response_payload, status_code=500)
