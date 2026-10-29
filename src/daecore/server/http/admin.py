"""Administration routes: runtime replacement, stop requests and maintenance quiescence."""
from __future__ import annotations

from starlette.background import BackgroundTask
from starlette.responses import JSONResponse

from daecore.daemon import drain
from daecore.daemon.identity import REPLACEMENT_REQUEST_SCHEMA
from daecore.daemon.version_policy import is_downgrade
from daecore.server import maintenance as server_maintenance
from daecore.server.http import admission as server_http_admission


async def admin_replace(request):
    from daecore.operations.errors import OperationRefusedError

    try:
        payload = await request.json()
    except ValueError:  # a malformed body reads as an empty request
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    import asyncio as _asyncio
    loop = _asyncio.get_running_loop()

    def _replace_sync():
        controller = drain.get_controller()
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


async def admin_exit(request):
    """Finish this daemon's own shutdown once the reply is sent.

    The caller holds the drain it needs. Exiting from inside needs no signal,
    so this also stops a daemon whose process cannot be pinned.
    """
    from daecore.daemon import attachments
    from daecore.operations.errors import OperationRefusedError

    registry = attachments.get_registry()
    if registry is None:
        return JSONResponse({'error': 'no daemon lifetime registry'}, status_code=503)
    import asyncio as _asyncio
    loop = _asyncio.get_running_loop()
    try:
        body, status = await loop.run_in_executor(
            None,
            lambda: server_http_admission._run_http_operation(
                '/admin/exit', lambda: ({'state': 'exiting'}, 202),
            ),
        )
    except OperationRefusedError as exc:
        return server_http_admission._http_operation_refusal(exc)
    return JSONResponse(body, status_code=status,
                        background=BackgroundTask(registry.request_exit, 'stop request'))


async def maintenance_quiesce(request):
    from daecore.operations.errors import OperationRefusedError

    try:
        payload = await request.json()
    except ValueError:  # a malformed body reads as an empty request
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


async def maintenance_reopen(request):
    from daecore.operations.errors import OperationRefusedError

    try:
        payload = await request.json()
    except ValueError:  # a malformed body reads as an empty request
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


async def maintenance_read_window(request):
    import asyncio
    import math

    from daecore.operations.errors import OperationRefusedError
    from daecore.relay_support.protocol import UPDATE_WINDOW_ROUTE
    from daecore.server.frozen_reads import FrozenReads
    from daecore.server.lifecycle import get_context

    try:
        payload = await request.json()
    except ValueError:
        payload = {}
    timeout = payload.get('timeout_sec', 30.0) if isinstance(payload, dict) else 30.0
    if type(timeout) not in (int, float) or not 0 <= timeout <= 300 or not math.isfinite(timeout):
        return JSONResponse({'error': 'invalid update read-window timeout'}, status_code=400)
    try:
        body, status = await asyncio.get_running_loop().run_in_executor(
            None, lambda: server_http_admission._run_http_operation(
                UPDATE_WINDOW_ROUTE,
                lambda: get_context().update_window.handle(payload, view_factory=FrozenReads,
                                                          timeout_sec=timeout)))
    except OperationRefusedError as exc:
        return server_http_admission._http_operation_refusal(exc)
    return JSONResponse(body, status_code=status)
