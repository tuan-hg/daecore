"""HTTP/stdio transport entry points and idle-tracking bridge for the MCP server.

Defines `run_http` and `run_stdio` (the two process-level entry points), the
boot helpers shared by both transports, the ASGI middleware that drives idle
tracking, the `/health` and `/admin/replace` admin routes, and the health
snapshot builder.

Primitive idle-tracking state (`_last_request_at`, `_active_request_count`,
`_idle_track_lock`, `_daemon_started_mono`, `_daemon_started_wall`) is owned
by `daecore.server` (the package `__init__`). Functions here that read or write
those values fetch the live module object from `sys.modules` at call time so
that test monkeypatches applied to `daecore.server.<name>` are visible without
any extra indirection.

This module must NOT import from `daecore.server` at module load time — doing
so would create a circular import because `daecore.server.__init__` imports
from here.
"""
from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from daecore import envconf
from daecore.daemon.identity import RELAY_PROTOCOL_VERSION, runtime_fingerprint

# ---------------------------------------------------------------------------
# Internal helpers — access server-owned state at call time via sys.modules
# to stay compatible with monkeypatching in tests.
# ---------------------------------------------------------------------------

def _server_mod():
    """Return the live ``daecore.server`` module object."""
    return sys.modules['daecore.server']


# ---------------------------------------------------------------------------
# Boot sequence helpers
# ---------------------------------------------------------------------------

def _background_warmup() -> None:
    """Threaded wrapper around `_warmup`.

    `_warmup` acquires `_singleton_lock` per critical section (singleton
    init, stale-check flag, swap). The whole body is not wrapped under an
    outer lock because parallel sub-threads inside warmup (embedder +
    reranker) call `_get_model` which also acquires the lock; an outer
    RLock held by this thread would deadlock the children.

    Boots the live-reindex watcher after warmup completes. Starting the
    Observer mid-rebuild would queue events against a searcher about to
    be swapped out — post-warmup start ensures events apply after the swap.
    """
    from daecore.server.lifecycle import _profile, _warmup
    from daecore.server.watcher import _start_file_watcher

    t0 = time.perf_counter()
    try:
        _warmup()
        dt = time.perf_counter() - t0
        _profile('warmup_outer', dt * 1000)
        print(f"daecore: warmup complete in {dt:.1f}s", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 — warmup is best-effort
        # Log but never fail. First tool call falls back to lazy init.
        print(f"daecore: warmup skipped ({exc})", file=sys.stderr)
    # Start the file watcher post-warmup. If a background-rebuild is
    # still mid-flight, watcher events queue on `_rebuild_lock` and
    # apply right after the swap — exactly the desired ordering.
    try:
        t = time.perf_counter()
        _start_file_watcher()
        _profile('file_watcher_start', (time.perf_counter() - t) * 1000)
    except Exception as exc:  # noqa: BLE001
        print(f"daecore: file watcher boot failed ({exc})", file=sys.stderr)


def _common_boot() -> None:
    """Eager-warmup + query-log prune shared by stdio and http entries.

    Centralised so adding a new transport doesn't drift the boot
    sequence. Warmup runs in a daemon thread because cold ONNX load
    can exceed the MCP `initialize` deadline.
    """
    from daecore.security.lock_state import snapshot as _lock_snapshot

    # Locked startup is a content-blind diagnostic plane. Do not warm models,
    # inspect or prune query text, execute forgets, capture store drift, or
    # start the file watcher. The HTTP health/admin routes are registered by
    # the caller without any of these content-plane hooks.
    if _lock_snapshot().locked:
        return

    from daecore.observability import query_log
    from daecore.server.lifecycle import _profile

    if bool(envconf.get('DAECORE_EAGER_LOAD')):
        threading.Thread(
            target=_background_warmup,
            name='daecore-warmup',
            daemon=True,
        ).start()
    try:
        t = time.perf_counter()
        dropped = query_log.prune_stale()
        _profile('query_log_prune', (time.perf_counter() - t) * 1000)
        if dropped:
            print(f"daecore: pruned {dropped} stale query log entries", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001
        print(f"daecore: query log prune skipped ({exc})", file=sys.stderr)
    # Autonomous scheduled-forget catch-up. A forget whose execute_after
    # elapsed while the daemon was down fires here on the next boot — the
    # startup sweep + the throttled MCP/CLI entry check together ARE the
    # periodic tick (no separate scheduler thread). Best-effort + idempotent:
    # the helper never raises into boot, and a swallowed error retries on the
    # next activity. No throttle on startup — every boot is a real check.
    try:
        from daecore.memory.forget import maybe_sweep_due
        from daecore.server import _get_config, _get_memory_store

        t = time.perf_counter()
        # Sweep on the daemon's store so the deletions project live rather
        # than waiting for a manual refresh. Factory, not an instance: boot
        # must not pay for opening the store when no forget is due.
        swept = maybe_sweep_due(
            _get_config(), trigger='autonomous', store_factory=_get_memory_store,
        )
        _profile('forget_startup_sweep', (time.perf_counter() - t) * 1000)
        if swept:
            print(
                f"daecore: executed {len(swept)} due forget operation(s) on startup",
                file=sys.stderr,
            )
    except Exception as exc:  # noqa: BLE001 — boot must survive a forget hiccup
        print(f"daecore: startup forget sweep skipped ({exc})", file=sys.stderr)
    # Boot-time drift snapshot (full three-axis + seed). The daemon has the
    # master key bootstrapped by now, so the classifier axis is cheap. Records
    # what drifted for doctor/reconcile to act on; execution is a separate,
    # daemon-owned step, not run here. Best-effort like the sweep above — a
    # swallowed error retries on the next boot, and detection never blocks it.
    try:
        from daecore.daemon.drift_state import capture as _capture_drift
        from daecore.server import _get_config

        t = time.perf_counter()
        _capture_drift(_get_config(), source='daemon', include_store_axis=True)
        _profile('drift_snapshot', (time.perf_counter() - t) * 1000)
    except Exception as exc:  # noqa: BLE001 — boot must survive a detection hiccup
        print(f"daecore: startup drift snapshot skipped ({exc})", file=sys.stderr)


# ---------------------------------------------------------------------------
# Transport entry points
# ---------------------------------------------------------------------------

def run_stdio() -> None:
    """Console-script entry: `daecore-mcp`.

    The MCP `initialize` handshake must complete within the client's
    `startup_timeout_sec` (Codex: 60s). Warmup loads ONNX models and may
    rebuild the index — easily >60s on Windows cold start. Runs it in a
    daemon thread so the handshake is unblocked; tool calls that land
    during warmup wait on `_singleton_lock` instead of on stdio.

    Durable lifecycle gate: if `daecore disable` has been called,
    exit 0 silently with one stderr line. The MCP client surfaces the
    clean disconnect rather than blocking on a half-warm server.
    """
    try:
        from daecore.sentinel.lifecycle import is_disabled_any
        project_root = Path(os.environ.get('CLAUDE_PROJECT_DIR') or os.getcwd())
        if is_disabled_any(project_root=project_root):
            print(
                'daecore: disabled by lifecycle sentinel — '
                'run `daecore enable` to restore. (See `daecore status`.)',
                file=sys.stderr,
            )
            return
    except Exception as exc:  # noqa: BLE001
        # Never block startup on a lifecycle check failure — fail open.
        print(f"daecore: lifecycle check failed ({exc}); continuing startup", file=sys.stderr)

    _common_boot()
    _server_mod().mcp.run(transport='stdio')


def run_http(host: str = '127.0.0.1', port: int = 7424) -> None:
    """Daemon entry: serve MCP over `streamable-http` on `host:port`.

    Pairs with `cmd_serve` (CLI) and the auto-spawn launcher. Localhost
    bind is enforced by the CLI; this function only flips FastMCP's
    settings and starts the transport. Idle shutdown is driven by the
    CLI's watcher thread reading the module globals updated here.
    """
    mod = _server_mod()
    mod.mcp.settings.host = host
    mod.mcp.settings.port = port
    _register_idle_tracking_once()
    _register_admin_routes_once()
    _common_boot()
    mod.mcp.run(transport='streamable-http')


# ---------------------------------------------------------------------------
# Idle-tracking start-time helpers
# ---------------------------------------------------------------------------

def _ensure_daemon_start_times() -> None:
    """Idempotent capture of the daemon's start instants."""
    mod = _server_mod()
    if mod._daemon_started_mono is None:
        mod._daemon_started_mono = time.monotonic()
        mod._daemon_started_wall = time.time()


# ---------------------------------------------------------------------------
# In-flight request counter — written by ASGI middleware, read by watcher
# ---------------------------------------------------------------------------

def _mark_request_start() -> None:
    """Idle-tracker hook. Counts in-flight requests; updates last-seen ts."""
    mod = _server_mod()
    with mod._idle_track_lock:
        mod._active_request_count += 1
        mod._last_request_at = time.monotonic()


def _mark_request_end() -> None:
    """Pair of `_mark_request_start`; decrements in-flight count."""
    mod = _server_mod()
    with mod._idle_track_lock:
        if mod._active_request_count > 0:
            mod._active_request_count -= 1
        mod._last_request_at = time.monotonic()


def _get_active_request_count() -> int:
    """Snapshot of the in-flight request counter for the drain controller.

    The drain wait loop polls this every 50 ms; the lock keeps the read
    consistent with the increment/decrement pair in `_mark_request_*`.
    """
    mod = _server_mod()
    with mod._idle_track_lock:
        return mod._active_request_count


def _get_active_request_count_excluding_current() -> int:
    """Drain predicate for handlers whose own request is counted in-flight."""
    return max(0, _get_active_request_count() - 1)


def maintenance_admission_refusal() -> dict[str, object] | None:
    """Return a structured content-admission refusal for durable maintenance."""
    from daecore.daemon.spawn_guard import maintenance_intent_spawn_refusal

    decision = maintenance_intent_spawn_refusal()
    if decision is None:
        return None
    return {
        "kind": "daecore.lifecycle.maintenance",
        "error": "installation maintenance is active",
        **decision.as_dict(),
    }


class _MaintenanceAdmissionCache:
    """Keep durable-intent reads off the event loop and out of the hot path."""

    def __init__(
        self,
        reader: Callable[[], dict[str, object] | None],
        *,
        ttl_sec: float = 0.1,
    ) -> None:
        self._reader = reader
        self._ttl_sec = ttl_sec
        self._refresh_lock = asyncio.Lock()
        self._cached: dict[str, object] | None = None
        self._has_cached_value = False
        self._expires_at = 0.0

    def _fresh_value(self) -> tuple[bool, dict[str, object] | None]:
        if not self._has_cached_value or time.monotonic() >= self._expires_at:
            return False, None
        return True, None if self._cached is None else dict(self._cached)

    async def get(self) -> dict[str, object] | None:
        fresh, value = self._fresh_value()
        if fresh:
            return value
        async with self._refresh_lock:
            fresh, value = self._fresh_value()
            if fresh:
                return value
            loop = asyncio.get_running_loop()
            refreshed = await loop.run_in_executor(None, self._reader)
            self._cached = None if refreshed is None else dict(refreshed)
            self._has_cached_value = True
            self._expires_at = time.monotonic() + self._ttl_sec
            return None if self._cached is None else dict(self._cached)


# ---------------------------------------------------------------------------
# ASGI middleware registration — idle tracking
# ---------------------------------------------------------------------------

def _register_idle_tracking_once() -> None:
    """Install ASGI middleware that bumps the idle tracker per request.

    FastMCP builds the Starlette app lazily via `streamable_http_app()`;
    wrapping that builder ensures every reconnect picks up the
    middleware. Stdio mode never calls this — `_last_request_at` stays
    None and the idle-watcher is never started in stdio mode.
    """
    mod = _server_mod()
    if mod._idle_tracking_registered:
        return
    mod._idle_tracking_registered = True

    try:
        original_app_builder = mod.mcp.streamable_http_app
    except AttributeError:
        return

    def _wrapped_app_builder(*a, **kw):
        app = original_app_builder(*a, **kw)
        from starlette.middleware.base import BaseHTTPMiddleware

        class _IdleMW(BaseHTTPMiddleware):
            async def dispatch(self, request, call_next):
                _mark_request_start()
                try:
                    return await call_next(request)
                finally:
                    _mark_request_end()

        app.add_middleware(_IdleMW)
        return app

    mod.mcp.streamable_http_app = _wrapped_app_builder


# ---------------------------------------------------------------------------
# ASGI middleware registration — admin routes + drain gate
# ---------------------------------------------------------------------------

def quiesce_for_maintenance(
    payload: dict,
    *,
    controller=None,
    quiescence_controller=None,
    get_active_count=None,
    timeout_sec: float = 30.0,
) -> tuple[dict, int]:
    """Close admission and prove daemon background mutation is quiescent."""
    from daecore.daemon.drain import DrainState, get_controller
    from daecore.daemon.maintenance.intent import (
        MaintenanceIntentIntegrityError,
        read_maintenance_intent,
    )
    from daecore.daemon.maintenance.quiescence import get_quiescence_controller

    drain = controller or get_controller()
    quiescence = quiescence_controller or get_quiescence_controller()
    active_count = get_active_count or _get_active_request_count_excluding_current
    if not isinstance(payload, dict):
        payload = {}
    expected_hash = payload.get('intent_hash')
    expected_correlation = payload.get('correlation_id')
    try:
        intent = read_maintenance_intent()
    except MaintenanceIntentIntegrityError as exc:
        return ({
            'quiesced': False,
            'error': 'maintenance intent is invalid',
            'reason': str(exc),
        }, 409)
    if intent is None:
        return ({
            'quiesced': False,
            'error': 'maintenance intent is missing',
        }, 409)
    if (
        expected_hash != intent.intent_hash
        or expected_correlation != intent.correlation_id
    ):
        return ({
            'quiesced': False,
            'error': 'maintenance intent identity mismatch',
        }, 409)

    triggered = drain.request_drain()
    final = drain.wait_for_drain(active_count, timeout_sec=timeout_sec)
    if final is not DrainState.DRAINED:
        if triggered:
            drain.reopen_after_failed_maintenance()
        return ({
            'quiesced': False,
            'drain_state': final.value,
            'triggered': triggered,
            'error': 'accepted content calls did not drain',
        }, 409)

    quiescence.request_quiescence(
        f'{intent.operation} ({intent.correlation_id})'
    )
    quiesced = quiescence.wait_for_quiescence(timeout_sec=timeout_sec)
    snapshot = quiescence.snapshot()
    body = {
        'quiesced': quiesced,
        'drain_state': final.value,
        'triggered': triggered,
        'operation': intent.operation,
        'correlation_id': intent.correlation_id,
        'active_background_units': [
            {'name': name, 'count': count}
            for name, count in snapshot.active_units
        ],
    }
    if not quiesced:
        body['error'] = 'background mutation did not quiesce'
        if triggered:
            drain.reopen_after_failed_maintenance()
        return body, 409
    return body, 200

def _register_admin_routes_once() -> None:
    """Install drain-gate middleware + `/admin/replace` route on the Starlette app.

    Composes with `_register_idle_tracking_once`; both wrap
    `mcp.streamable_http_app` so the chain of wrappers stays additive.
    Idempotent — multiple calls leave the existing wrap in place.

    The drain gate runs FIRST on the request path (Starlette runs the
    last-added middleware first) so requests blocked during DRAINING
    never bump the in-flight counter.  The `/admin/*` prefix bypasses
    the gate; the replace endpoint must remain reachable mid-drain to
    serve idempotent retries from the auto-update poller.
    """
    mod = _server_mod()
    if mod._admin_routes_registered:
        return
    mod._admin_routes_registered = True

    try:
        original_app_builder = mod.mcp.streamable_http_app
    except AttributeError:
        return

    def _wrapped_app_builder(*a, **kw):
        app = original_app_builder(*a, **kw)
        from starlette.middleware.base import BaseHTTPMiddleware
        from starlette.responses import JSONResponse
        from starlette.routing import Route

        from daecore.daemon.drain import (
            _is_downgrade,
            get_controller,
        )

        maintenance_cache = _MaintenanceAdmissionCache(
            maintenance_admission_refusal,
        )

        class _DrainGateMW(BaseHTTPMiddleware):
            async def dispatch(self, request, call_next):
                controller = get_controller()
                path = request.url.path
                # /admin/* and /health bypass the drain gate so the
                # auto-update poller and monitoring tools stay reachable
                # while the daemon is shutting down.
                if path.startswith('/admin/') or path == '/health':
                    return await call_next(request)
                maintenance = await maintenance_cache.get()
                if maintenance is not None:
                    return JSONResponse(maintenance, status_code=503)
                if not controller.is_accepting_requests():
                    return JSONResponse(
                        {
                            'error': 'daemon draining',
                            'state': controller.state.value,
                        },
                        status_code=503,
                    )
                return await call_next(request)

        app.add_middleware(_DrainGateMW)

        async def _admin_replace(request):
            controller = get_controller()
            try:
                payload = await request.json()
            except Exception:  # noqa: BLE001
                payload = {}
            if not isinstance(payload, dict):
                payload = {}
            target_version = payload.get('target_version')
            current = _daecore_version_inline()
            if target_version and _is_downgrade(target_version, current):
                return JSONResponse(
                    {
                        'error': 'downgrade refused',
                        'current': current,
                        'target': target_version,
                    },
                    status_code=409,
                )
            triggered = controller.request_drain()
            import asyncio as _asyncio
            loop = _asyncio.get_running_loop()

            final = await loop.run_in_executor(
                None,
                lambda: controller.wait_for_drain(
                    _get_active_request_count_excluding_current,
                ),
            )
            return JSONResponse({
                'state': final.value,
                'triggered': triggered,
                'current_version': current,
                'target_version': target_version,
            })

        async def _admin_maintenance_quiesce(request):
            try:
                payload = await request.json()
            except Exception:  # noqa: BLE001
                payload = {}
            import asyncio as _asyncio
            loop = _asyncio.get_running_loop()
            body, status = await loop.run_in_executor(
                None,
                lambda: quiesce_for_maintenance(payload),
            )
            return JSONResponse(body, status_code=status)

        async def _health(request):
            # Build the snapshot OFF the event loop (like the admin/salience
            # routes): even with the accelerator detection cached, the pidfile
            # read + drain/update lookups are blocking I/O, and /health must
            # stay responsive for concurrent /mcp requests + the drain gate.
            import asyncio as _asyncio
            loop = _asyncio.get_running_loop()
            snap = await loop.run_in_executor(None, _build_health_snapshot)
            return JSONResponse(snap)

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
            Route('/health', _health, methods=['GET']),
        )

        async def _salience_evaluate(request):
            try:
                payload = await request.json()
            except Exception:  # noqa: BLE001
                payload = {}
            import asyncio as _asyncio
            loop = _asyncio.get_running_loop()
            # Recall is blocking I/O — run the evaluate off the event loop so
            # concurrent requests and the drain controller are not stalled.
            body = await loop.run_in_executor(
                None, lambda: _salience_evaluate_sync(payload),
            )
            return JSONResponse(body)

        async def _salience_reset(request):
            try:
                payload = await request.json()
            except Exception:  # noqa: BLE001
                payload = {}
            session_id = payload.get('session_id') if isinstance(payload, dict) else None
            return JSONResponse(_salience_reset_sync(session_id))

        app.routes.append(
            Route('/salience/evaluate', _salience_evaluate, methods=['POST']),
        )
        app.routes.append(
            Route('/salience/reset', _salience_reset, methods=['POST']),
        )
        return app

    mod.mcp.streamable_http_app = _wrapped_app_builder


# ---------------------------------------------------------------------------
# Health snapshot — /health endpoint payload builder
# ---------------------------------------------------------------------------

_ACCEL_INFO_CACHE: dict | None = None
_ACCEL_INFO_DONE = False
# Serializes first-call detection: without it, concurrent /health GETs during
# startup each spawn the (blocking, subprocess-heavy) accelerator probe.
_ACCEL_INFO_LOCK = threading.Lock()
_ACCEL_LABELS = {
    'DmlExecutionProvider': 'DirectML',
    'CUDAExecutionProvider': 'CUDA',
    'ROCMExecutionProvider': 'ROCm',
    'CoreMLExecutionProvider': 'CoreML',
}


def _accelerator_info_cached() -> dict | None:
    """Accelerator providers/label, detected ONCE per process and cached.

    The accelerated-provider set + GPU hardware are static for a daemon's
    lifetime, but `detect_accelerator_status()` spawns blocking subprocesses
    (nvidia-smi, PowerShell Get-CimInstance, an onnxruntime probe). Re-running
    it on every `/health` GET would stall the asyncio event loop — and the
    `/health` route is exactly what the visibility surfaces (status, the refresh
    notice) poll on a 1s budget. Detect once, reuse.
    """
    global _ACCEL_INFO_CACHE, _ACCEL_INFO_DONE
    if _ACCEL_INFO_DONE:  # fast path: settled state needs no lock
        return _ACCEL_INFO_CACHE
    with _ACCEL_INFO_LOCK:
        if _ACCEL_INFO_DONE:  # re-check: another thread may have detected it while this thread waited
            return _ACCEL_INFO_CACHE
        try:
            from daecore.inference.accelerator import (
                detect_accelerator_status as _detect_accel,
            )
            provs = list(_detect_accel().accelerated_providers)
            label = (
                ', '.join(_ACCEL_LABELS.get(p, p) for p in provs) if provs else 'CPU'
            )
            _ACCEL_INFO_CACHE = {'providers': provs, 'label': label}
        except Exception:  # noqa: BLE001
            _ACCEL_INFO_CACHE = None
        _ACCEL_INFO_DONE = True
        return _ACCEL_INFO_CACHE


def _build_health_snapshot() -> dict:
    """Compose the /health response payload.

    Pulls live tracking state under the idle-track lock, drain
    controller state from the singleton, and the last update event
    via the auto_update reader.  Failure-tolerant: optional
    sub-components that raise degrade to ``None`` so /health stays
    serializable even when one subsystem is broken.
    """
    _ensure_daemon_start_times()
    mod = _server_mod()
    started_wall = mod._daemon_started_wall or time.time()
    started_mono = mod._daemon_started_mono or time.monotonic()
    now_mono = time.monotonic()
    uptime = max(0.0, now_mono - started_mono)

    with mod._idle_track_lock:
        in_flight = mod._active_request_count
        last_req_mono = mod._last_request_at
    last_request_at_wall = None
    if last_req_mono is not None:
        last_request_at_wall = started_wall + (last_req_mono - started_mono)

    drain_block: dict
    try:
        from daecore.daemon.drain import get_controller as _drain_get
        controller = _drain_get()
        drain_block = {'state': controller.state.value}
    except Exception as exc:  # noqa: BLE001
        drain_block = {'state': 'unknown', 'error': str(exc)}

    last_update: dict | None
    try:
        from daecore.daemon.auto_update import read_update_history
        history = read_update_history(limit=1)
        last_update = history[0] if history else None
    except Exception:  # noqa: BLE001
        last_update = None

    # daecore_home exposes the daemon's resolved DAECORE_HOME so external
    # callers (notably the shadow-replay smoke harness) can defend against the
    # singleton-attach trap: when a launcher silently reuses a stale daemon
    # bound to the right port but the wrong DAECORE_HOME, this field makes
    # the mismatch detectable without admin-route access.
    from daecore.paths import home as _daecore_home_path
    from daecore.security.lock_state import snapshot as _lock_snapshot

    _locked = _lock_snapshot()

    # --- fail-soft visibility fields ---
    # Each wrapped independently so /health stays JSON-serializable even
    # when one subsystem is broken.

    models_warm: bool
    try:
        from daecore.server.lifecycle import _recall_path_is_warm as _warm_pred
        models_warm = bool(_warm_pred())
    except Exception:  # noqa: BLE001
        models_warm = False

    # Static per process — detected once + cached so /health never re-spawns the
    # GPU-detection subprocesses on the event loop.
    accelerator_info = _accelerator_info_cached()

    idle_timeout_sec: int | None
    try:
        import json as _json_idle

        from daecore.paths import home as _ph
        _pid_path = _ph() / 'daemon.pid'
        _pid_data = _json_idle.loads(_pid_path.read_text(encoding='utf-8'))
        _raw_timeout = _pid_data.get('idle_timeout_sec')
        idle_timeout_sec = int(_raw_timeout) if _raw_timeout is not None else None
    except Exception:  # noqa: BLE001
        idle_timeout_sec = None

    return {
        'version': _daecore_version_inline(),
        'runtime_fingerprint': runtime_fingerprint(),
        # Relay <-> daemon wire-protocol version. The launcher relay adopts a
        # post-update daemon of the SAME protocol without the host re-spawning
        # it; a bump signals an incompatible relay that must be replaced.
        'protocol_version': RELAY_PROTOCOL_VERSION,
        'daecore_home': str(_daecore_home_path()),
        'started_at': started_wall,
        'uptime_sec': uptime,
        'in_flight': in_flight,
        'last_request_at': last_request_at_wall,
        'drain': drain_block,
        'last_update': last_update,
        'last_index_duration_ms': _read_last_index_duration_ms(),
        'models_warm': models_warm,
        'accelerator': accelerator_info,
        'idle_timeout_sec': idle_timeout_sec,
        'locked': {
            'active': _locked.locked,
            'reason': _locked.reason,
            'recovery': (
                'check the OS keychain, then run `daecore doctor`'
                if _locked.locked else None
            ),
        },
    }


def _read_last_index_duration_ms() -> float | None:
    """Read the most recent full-index duration without mutating SQLite state."""
    from daecore.security.lock_state import snapshot as _lock_snapshot

    if _lock_snapshot().locked:
        return None
    try:
        mod = _server_mod()
        config = mod._get_config()
        from daecore import storage
        from daecore.storage.index_generations import index_exists
        if not index_exists(Path(config.index_path)):
            return None
        from daecore.retrieval.indexer import LAST_INDEX_DURATION_MS_META

        conn = storage.open_db_readonly(config.index_path)
        try:
            row = conn.execute(
                'SELECT value FROM daecore_meta WHERE key = ?',
                (LAST_INDEX_DURATION_MS_META,),
            ).fetchone()
            if row is None:
                return None
            try:
                return float(row[0])
            except (TypeError, ValueError):
                return None
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 — /health must survive broken index/config state.
        return None


# ---------------------------------------------------------------------------
# Salience evaluate / reset — module-level decision logic (the testable
# surface; the Starlette route closures are thin wrappers over these)
# ---------------------------------------------------------------------------

_SALIENCE_EMPTY = {
    'system_reminder': '', 'fired_rule_ids': [], 'fired_record_ids': [],
    'token_cost': 0, 'reasons': [], 'skipped': True,
}


def _salience_evaluate_sync(payload: dict) -> dict:
    """Evaluate one ``/salience/evaluate`` request → JSON-serializable response.

    Gate order: ``[salience] enabled`` (kill switch) → recall-path warmth (the
    ``daemon_cold`` guard, which also starts a background warmup) →
    build the situation → ``engine.evaluate``. The disabled and cold paths both
    return a skip envelope (empty reminder + ``skip_reason``) so the host falls
    back to the legacy reflex without needing to distinguish them.
    """
    from daecore.security.lock_state import snapshot as _lock_snapshot

    if _lock_snapshot().locked:
        return {
            **_SALIENCE_EMPTY,
            'skip_reason': 'store_locked',
            'reasons': [
                'master key unavailable; check the OS keychain, then run '
                '`daecore doctor`'
            ],
        }
    mod = _server_mod()
    config = mod._get_config()
    if not config.salience.enabled:
        return {**_SALIENCE_EMPTY, 'skip_reason': 'disabled'}
    from daecore.storage.fs_safety import (
        StoreFsUnsafeError,
        ensure_active_config_filesystems,
    )
    try:
        ensure_active_config_filesystems(config)
    except StoreFsUnsafeError as exc:
        return {
            **_SALIENCE_EMPTY,
            'skip_reason': 'store_fs_unsafe',
            'reasons': [str(exc)],
        }
    if not mod._recall_path_is_warm():
        mod._start_salience_warm()
        return {**_SALIENCE_EMPTY, 'skip_reason': 'daemon_cold'}
    if not isinstance(payload, dict):
        payload = {}
    from daecore.salience.situation import build_situation, channel_of
    situation = build_situation(payload)
    eval_start = time.perf_counter()
    result = mod._get_salience_engine().evaluate(situation)
    duration_ms = int((time.perf_counter() - eval_start) * 1000)
    # Audit every real gate outcome (fire/nudge/skip) so firing behavior is
    # observable and the nudge cooldown is tunable. The disabled/daemon_cold
    # early returns above are NOT decisions and are intentionally not logged.
    # Best-effort: an audit-write failure must never break the firing response.
    try:
        from daecore.observability import salience_audit
        salience_audit.append_decision(
            decision=result.decision,
            top_score=result.top_score,
            token_cost=result.token_cost,
            fired=len(result.fired_record_ids),
            fired_facets=result.fired_content_types,
            fired_classes=result.fired_epistemic_classes,
            fired_record_ids=result.fired_record_ids,
            duration_ms=duration_ms,
            reasons=result.reasons,
            session_id=situation.session_id,
            zone=situation.zone,
            channel=channel_of(situation),
            corpus_workspace_unresolved=result.corpus_workspace_unresolved,
        )
    except Exception:  # noqa: BLE001 — audit logging is best-effort, never fatal.
        pass
    return {
        'system_reminder': result.system_reminder,
        'fired_rule_ids': list(result.fired_rule_ids),
        'fired_record_ids': list(result.fired_record_ids),
        'token_cost': result.token_cost,
        'reasons': list(result.reasons),
        'skipped': result.skipped,
        'skip_reason': result.skip_reason,
        'decision': result.decision,
    }


def _salience_reset_sync(session_id: str | None) -> dict:
    """Clear one session's firing window (PreCompact budget reset).

    Reads the engine singleton directly so a reset for a process that never
    fired does not construct the store/backend just to clear nothing."""
    from daecore.security.lock_state import snapshot as _lock_snapshot

    if _lock_snapshot().locked:
        return {
            'ok': False,
            'session_id': session_id,
            'skipped': True,
            'skip_reason': 'store_locked',
        }

    from daecore.server import _state as _sal_state
    engine = _sal_state._salience_engine
    if engine is not None:
        engine.reset_session(session_id)
    return {'ok': True, 'session_id': session_id}


# ---------------------------------------------------------------------------
# Version helper
# ---------------------------------------------------------------------------

def _daecore_version_inline() -> str:
    """Read the package version without importing the CLI module.

    The CLI's `_daecore_version()` does the same lookup but pulls
    argparse + a large dependency surface; the daemon prefers the
    smaller `importlib.metadata` path so the admin endpoint stays
    importable from a minimal subprocess context.
    """
    try:
        from importlib.metadata import version as _v
        return _v('daecore')
    except Exception:  # noqa: BLE001
        return '0.0.0'
