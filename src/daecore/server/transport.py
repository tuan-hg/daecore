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

def _background_boot(*, start_lifecycle_services: bool = True) -> None:
    """Optional model warmup, then daemon-owned background sync services.

    `_warmup` acquires `_singleton_lock` per critical section (singleton
    init, stale-check flag, swap). The whole body is not wrapped under an
    outer lock because parallel sub-threads inside warmup (embedder +
    reranker) call `_get_model` which also acquires the lock; an outer
    RLock held by this thread would deadlock the children.

    Model warmup is a default-on latency optimization with an explicit
    `DAECORE_EAGER_LOAD=0` opt-out. The watcher and native-memory sync are NOT
    optimizations — they are the automatic corpus and mirror synchronization
    services of the singleton HTTP daemon — so that process starts them
    regardless of eager-load preference. A direct stdio process follows the
    same warmup preference but never claims these installation-global
    lifecycle services.

    Watcher start stays after warmup: starting the Observer mid-rebuild
    would queue events against a searcher about to be swapped out. When
    warmup is skipped there is no swap to order against, and a
    background-rebuild still in flight is handled by `_rebuild_lock`.
    """
    from daecore.server.lifecycle import _profile, _warmup
    from daecore.server.watcher import (
        _start_file_watcher,
        _start_native_memory_sync,
    )

    if bool(envconf.get('DAECORE_EAGER_LOAD')):
        t0 = time.perf_counter()
        try:
            _warmup()
            dt = time.perf_counter() - t0
            _profile('warmup_outer', dt * 1000)
            print(f"daecore: warmup complete in {dt:.1f}s", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001 — warmup is best-effort
            # Log but never fail. First tool call falls back to lazy init.
            print(f"daecore: warmup skipped ({exc})", file=sys.stderr)
    if start_lifecycle_services:
        try:
            t = time.perf_counter()
            _start_file_watcher()
            _profile('file_watcher_start', (time.perf_counter() - t) * 1000)
        except Exception as exc:  # noqa: BLE001
            print(f"daecore: file watcher boot failed ({exc})", file=sys.stderr)
        # Sibling to the watcher, never nested inside it: a corpus-watching
        # failure must not strand mirrored native memory.
        try:
            t = time.perf_counter()
            _start_native_memory_sync()
            _profile('native_memory_sync_start', (time.perf_counter() - t) * 1000)
        except Exception as exc:  # noqa: BLE001
            print(f"daecore: native memory sync boot failed ({exc})", file=sys.stderr)


def _common_boot(*, start_lifecycle_services: bool = True) -> None:
    """Eager-warmup + query-log prune shared by stdio and http entries.

    Centralised so adding a new transport doesn't drift the boot sequence.
    ``start_lifecycle_services`` is true only for the singleton HTTP daemon.
    Warmup runs in a daemon thread because cold ONNX load can exceed the MCP
    `initialize` deadline.
    """
    from daecore.security.lock_state import snapshot as _lock_snapshot

    # Locked startup is a content-blind diagnostic plane. Do not warm models,
    # inspect or prune query text, execute forgets, capture store drift, or
    # start the file watcher. The HTTP health/admin routes are registered by
    # the caller without any of these content-plane hooks.
    if _lock_snapshot().locked:
        return

    # Pair recovery must finish before startup mutates or accepts any content
    # plane. In particular, a directly launched daemon must not initialize the
    # store while another live process is between runtime/index pointer moves.
    _reassert_execution_profile()

    # Establish the canonical memory plane before the daemon accepts content
    # requests. This is an admitted mutation, not a side effect of health:
    # fresh encrypted homes may need a key and initial schema, while existing
    # stores are only opened and validated.
    try:
        from daecore.daemon.maintenance.quiescence import background_mutation_unit
        from daecore.server import _get_memory_store

        with background_mutation_unit("memory-store-initialize") as admitted:
            if admitted:
                _get_memory_store().list_records(include_inactive=True)
    except Exception as exc:  # noqa: BLE001 - health reports an unavailable plane
        print(f"daecore: memory store initialization skipped ({exc})", file=sys.stderr)

    from daecore.server.lifecycle import _profile

    # Arm the cold-model admission gate for recall-class tools. Daemon serve
    # paths only: from here a cold singleton means a real multi-second ONNX
    # load that must never run inside a tool deadline (the post-timeout
    # watchdog would hard-exit the daemon mid-load and loop the next call
    # into the same fate). CLI/direct/test callers never arm it.
    try:
        from daecore.server.tool_runtime import enable_warm_admission_gate
        enable_warm_admission_gate()
    except Exception as exc:  # noqa: BLE001 — availability gate is optional
        print(f"daecore: warm admission gate not armed ({exc})", file=sys.stderr)

    # Keep model staging silent for the whole server process. A warmup-thread
    # download writes to an undrained pipe; progress output there fills the OS
    # buffer and blocks the bind path.
    try:
        from daecore.inference.model.assets import suppress_staging_progress
        suppress_staging_progress()
    except Exception as exc:  # noqa: BLE001 — quieting is best-effort
        print(f"daecore: staging progress not suppressed ({exc})", file=sys.stderr)

    # Always start the boot thread: it decides internally whether to warm
    # models. Only the singleton HTTP daemon also owns the file watcher and
    # native-memory sync; those services never depend on eager-load preference.
    threading.Thread(
        target=lambda: _background_boot(
            start_lifecycle_services=start_lifecycle_services,
        ),
        name='daecore-boot',
        daemon=True,
    ).start()
    # Query telemetry is retained indefinitely; boot performs no telemetry
    # maintenance (rotation archives rolls at append time, nothing prunes).
    # Autonomous scheduled-forget catch-up. A forget whose execute_after
    # elapsed while the daemon was down fires here on the next boot — the
    # startup sweep + the throttled MCP/CLI entry check together ARE the
    # periodic tick (no separate scheduler thread). Best-effort + idempotent:
    # the helper never raises into boot, and a swallowed error retries on the
    # next activity. No throttle on startup — every boot is a real check.
    try:
        from daecore.daemon.maintenance.quiescence import background_mutation_unit
        from daecore.memory.forget import maybe_sweep_due
        from daecore.server import _get_config, _get_memory_store

        t = time.perf_counter()
        # Sweep on the daemon's store so the deletions project live rather
        # than waiting for a manual refresh. Factory, not an instance: boot
        # must not pay for opening the store when no forget is due.
        with background_mutation_unit("due-forget-sweep") as admitted:
            swept = (
                maybe_sweep_due(
                    _get_config(),
                    trigger='autonomous',
                    store_factory=_get_memory_store,
                )
                if admitted
                else []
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
    clean disconnect rather than blocking on a half-warm server. An
    UNREADABLE sentinel refuses the same way (fail closed): this server
    admits mutation traffic, so a fence that cannot be ruled out must not
    be served through.
    """
    from daecore.daemon.spawn_guard import (
        maintenance_artifact_spawn_refusal,
        render_daemon_spawn_refusal,
    )

    maintenance = maintenance_artifact_spawn_refusal()
    if maintenance is not None:
        render_daemon_spawn_refusal(maintenance)
        return

    try:
        from daecore.sentinel.lifecycle import sentinel_state_any
        project_root = Path(os.environ.get('CLAUDE_PROJECT_DIR') or os.getcwd())
        state = sentinel_state_any(project_root=project_root)
    except Exception as exc:  # noqa: BLE001
        # A gate that cannot run is the same ambiguity as an unreadable
        # sentinel: fail CLOSED. This server admits remember/supersede
        # traffic and entry-path forget sweeps, so it must not start against
        # a workspace whose fence cannot be ruled out.
        print(
            f'daecore: lifecycle check failed ({exc}) — failing closed; '
            f'see `daecore status`',
            file=sys.stderr,
        )
        return
    if state != 'enabled':
        print(
            'daecore: disabled by lifecycle sentinel — '
            'run `daecore enable` to restore. (See `daecore status`.)'
            if state == 'disabled'
            else 'daecore: the disable sentinel could not be read — failing '
            'closed; run `daecore status` and check permissions under the '
            'Daecore home directory.',
            file=sys.stderr,
        )
        return

    _common_boot(start_lifecycle_services=False)
    _server_mod().mcp.run(transport='stdio')


def run_http(host: str = '127.0.0.1', port: int = 7424) -> None:
    """Daemon entry: serve MCP over `streamable-http` on `host:port`.

    Pairs with `cmd_serve` (CLI) and the auto-spawn launcher. Localhost
    bind is enforced by the CLI; this function passes the endpoint to
    MCPServer and starts the transport. Idle shutdown is driven by the
    CLI's watcher thread reading the module globals updated here.
    """
    mod = _server_mod()
    from daecore.server import _state as _server_state

    _server_state._lifecycle_stopping.clear()
    _register_idle_tracking_once()
    _register_admin_routes_once()
    _common_boot(start_lifecycle_services=True)
    try:
        mod.mcp.run(transport='streamable-http', host=host, port=port)
    finally:
        from daecore.server.watcher import _stop_file_watchers

        _stop_file_watchers()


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



def maintenance_admission_refusal() -> dict[str, object] | None:
    """Return a structured content-admission refusal for durable maintenance."""
    from daecore.daemon.spawn_guard import maintenance_artifact_spawn_refusal

    decision = maintenance_artifact_spawn_refusal()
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

    MCPServer builds the Starlette app lazily via `streamable_http_app()`;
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

_maintenance_quiesce_lock = threading.Lock()
# Set by a reopen request to pre-empt an in-flight quiesce's waits: the
# reopen POST arrives precisely when the quiesce outcome is unknown to the
# coordinator, and its short client timeout must not expire against a lock
# held across the full drain + quiescence budget — that would escalate a
# clean provisional abort into an armed maintenance fence.
_maintenance_quiesce_cancel = threading.Event()


def _run_http_operation(path: str, fn):
    """Execute one registered lifecycle route under central admission."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import HTTP_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    operation_type = HTTP_ENTRYPOINT_OPERATION_TYPES.get(
        path,
        f"daecore.http.unknown.{path.strip('/').replace('/', '.') or 'root'}",
    )
    with operation_scope(operation_type, initiator=Initiator.HTTP):
        return fn()


def _http_operation_refusal(exc):
    from starlette.responses import JSONResponse

    return JSONResponse(exc.refusal.as_dict(), status_code=503)


def _drain_delivery_receipts(_budget_seconds: float) -> None:
    """Invalidate pre-maintenance delivery receipts and advance the epoch.

    Fail-soft by construction. Every failure mode here — no store, no key,
    an unwritable epoch — costs pending deliveries their lifecycle credit
    and nothing else, which is the safe direction: credit is withheld, never
    granted against state that has since changed.
    """
    try:
        from daecore.server.delivery import drain_and_advance_epoch

        # Always advance. The volatile outstanding set is intentionally lost
        # on restart, while a relay may still hold a sealed token from the old
        # epoch.
        drain_and_advance_epoch(_server_mod()._get_memory_store())
    except Exception:  # noqa: BLE001 — never fail a quiesce over receipt credit
        pass


def _quiesce_for_maintenance_unlocked(
    payload: dict,
    *,
    controller=None,
    quiescence_controller=None,
    timeout_sec: float = 30.0,
) -> tuple[dict, int]:
    """Close admission and prove daemon background mutation is quiescent."""
    from daecore.daemon.drain import DrainState, get_controller
    from daecore.daemon.maintenance.intent import (
        MaintenanceIntentIntegrityError,
        read_maintenance_intent,
    )
    from daecore.daemon.maintenance.manifest import (
        MaintenanceManifestIntegrityError,
        MaintenancePhase,
        read_maintenance_manifest,
    )
    from daecore.daemon.maintenance.quiescence import get_quiescence_controller

    drain = controller or get_controller()
    quiescence = quiescence_controller or get_quiescence_controller()
    started_at = time.monotonic()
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
    try:
        manifest = read_maintenance_manifest()
    except MaintenanceManifestIntegrityError as exc:
        return ({
            'quiesced': False,
            'error': 'maintenance manifest is invalid',
            'reason': str(exc),
        }, 409)
    if manifest is None:
        return ({
            'quiesced': False,
            'error': 'maintenance manifest is missing',
        }, 409)
    if (
        manifest.phase is not MaintenancePhase.ENTERING
        or manifest.intent_hash != intent.intent_hash
        or manifest.intent_correlation_id != intent.correlation_id
    ):
        return ({
            'quiesced': False,
            'error': 'maintenance manifest is not an exact entering operation',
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
    final = drain.wait_for_drain(
        timeout_sec=timeout_sec,
        cancel_event=_maintenance_quiesce_cancel,
    )
    if final is not DrainState.DRAINED:
        if triggered:
            drain.reopen_after_failed_maintenance()
        return ({
            'quiesced': False,
            'drain_state': final.value,
            'triggered': triggered,
            'error': (
                'quiescence cancelled by a reopen request'
                if _maintenance_quiesce_cancel.is_set()
                else 'accepted content calls did not drain'
            ),
        }, 409)

    # Admission is closed, so no further delivery receipt can be issued;
    # settle or invalidate the outstanding ones before background mutation
    # quiesces. Advancing the epoch here is what stops a token minted under
    # the pre-maintenance store from being credited against the post-
    # maintenance one. Bounded and fail-soft: receipt credit is never worth
    # failing a maintenance quiesce over.
    _drain_delivery_receipts(
        max(0.0, timeout_sec - (time.monotonic() - started_at))
    )

    quiescence.request_quiescence(
        f'{intent.operation} ({intent.correlation_id})'
    )
    remaining = max(0.0, timeout_sec - (time.monotonic() - started_at))
    quiesced = quiescence.wait_for_quiescence(
        timeout_sec=remaining,
        cancel_event=_maintenance_quiesce_cancel,
    )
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
        body['error'] = (
            'quiescence cancelled by a reopen request'
            if _maintenance_quiesce_cancel.is_set()
            else 'background mutation did not quiesce'
        )
        quiescence.reopen_after_failed_maintenance()
        if triggered:
            drain.reopen_after_failed_maintenance()
        return body, 409
    return body, 200


def quiesce_for_maintenance(
    payload: dict,
    *,
    controller=None,
    quiescence_controller=None,
    timeout_sec: float = 30.0,
) -> tuple[dict, int]:
    """Serialize maintenance quiescence against a concurrent cancellation."""
    with _maintenance_quiesce_lock:
        # A fresh quiesce owns the window: a cancel flag left over from an
        # earlier reopen (its target quiesce already unwound) is stale.
        _maintenance_quiesce_cancel.clear()
        return _quiesce_for_maintenance_unlocked(
            payload,
            controller=controller,
            quiescence_controller=quiescence_controller,
            timeout_sec=timeout_sec,
        )


def _reopen_after_failed_maintenance_unlocked(
    payload: dict,
    *,
    controller=None,
    quiescence_controller=None,
) -> tuple[dict, int]:
    """Cancel only the exact provisional quiescence for an entering operation."""
    from daecore.daemon.drain import get_controller
    from daecore.daemon.maintenance.intent import (
        MaintenanceIntentIntegrityError,
        read_maintenance_intent,
    )
    from daecore.daemon.maintenance.manifest import (
        MaintenanceManifestIntegrityError,
        MaintenancePhase,
        read_maintenance_manifest,
    )
    from daecore.daemon.maintenance.quiescence import get_quiescence_controller

    drain = controller or get_controller()
    quiescence = quiescence_controller or get_quiescence_controller()
    if not isinstance(payload, dict):
        payload = {}
    try:
        intent = read_maintenance_intent()
        manifest = read_maintenance_manifest()
    except (MaintenanceIntentIntegrityError, MaintenanceManifestIntegrityError) as exc:
        return ({
            'reopened': False,
            'error': 'maintenance artifacts are invalid',
            'reason': str(exc),
        }, 409)
    if intent is None or manifest is None:
        return ({
            'reopened': False,
            'error': 'maintenance intent and manifest are required',
        }, 409)
    if (
        payload.get('intent_hash') != intent.intent_hash
        or payload.get('correlation_id') != intent.correlation_id
        or manifest.intent_hash != intent.intent_hash
        or manifest.intent_correlation_id != intent.correlation_id
    ):
        return ({
            'reopened': False,
            'error': 'maintenance artifact identity mismatch',
        }, 409)
    # A quiesce is provisional exactly while no frozen identity has been
    # sealed: ENTERING is the live case, RECOVERY_REQUIRED the durably
    # marked one after a failed entry. Once an identity is frozen, real
    # maintenance owns the installation and the drain must stand.
    if (
        manifest.phase not in {
            MaintenancePhase.ENTERING,
            MaintenancePhase.RECOVERY_REQUIRED,
        }
        or manifest.frozen_identity is not None
    ):
        return ({
            'reopened': False,
            'error': 'only provisional maintenance quiescence can be cancelled',
        }, 409)
    quiescence.reopen_after_failed_maintenance()
    drain.reopen_after_failed_maintenance()
    return ({
        'reopened': True,
        'operation': intent.operation,
        'correlation_id': intent.correlation_id,
    }, 200)


def reopen_after_failed_maintenance(
    payload: dict,
    *,
    controller=None,
    quiescence_controller=None,
) -> tuple[dict, int]:
    """Cancel an in-flight quiesce, then serialize the state restoration."""
    # Pre-empt rather than queue: signal any in-flight quiesce to abort its
    # waits so the lock frees within a poll slice, keeping this handler well
    # inside the coordinator's short reopen timeout.
    _maintenance_quiesce_cancel.set()
    try:
        with _maintenance_quiesce_lock:
            return _reopen_after_failed_maintenance_unlocked(
                payload,
                controller=controller,
                quiescence_controller=quiescence_controller,
            )
    finally:
        _maintenance_quiesce_cancel.clear()

def _register_admin_routes_once() -> None:
    """Install drain-gate middleware + `/admin/replace` route on the Starlette app.

    Composes with `_register_idle_tracking_once`; both wrap
    `mcp.streamable_http_app` so the chain of wrappers stays additive.
    Idempotent — multiple calls leave the existing wrap in place.

    The drain gate runs FIRST on the request path (Starlette runs the
    last-added middleware first) so requests blocked during DRAINING
    never bump the in-flight counter.  The `/admin/*` prefix bypasses
    the gate; the replace endpoint must remain reachable mid-drain to
    serve idempotent retries from the explicit updater.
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
        from daecore.operations.errors import OperationRefusedError

        maintenance_cache = _MaintenanceAdmissionCache(
            maintenance_admission_refusal,
        )

        class _DrainGateMW(BaseHTTPMiddleware):
            async def dispatch(self, request, call_next):
                controller = get_controller()
                path = request.url.path
                # /admin/* and /health bypass the drain gate so the
                # explicit updater and monitoring tools stay reachable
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
                if not controller.try_admit_request():
                    return JSONResponse(
                        {
                            'error': 'daemon draining',
                            'state': controller.state.value,
                        },
                        status_code=503,
                    )
                try:
                    return await call_next(request)
                finally:
                    controller.finish_request()

        app.add_middleware(_DrainGateMW)

        async def _admin_replace(request):
            try:
                payload = await request.json()
            except Exception:  # noqa: BLE001
                payload = {}
            if not isinstance(payload, dict):
                payload = {}
            import asyncio as _asyncio
            loop = _asyncio.get_running_loop()

            def _replace_sync():
                controller = get_controller()
                target_version = payload.get('target_version')
                current = _daecore_version_inline()
                if target_version and _is_downgrade(target_version, current):
                    return ({
                        'error': 'downgrade refused',
                        'current': current,
                        'target': target_version,
                    }, 409)
                triggered = controller.request_drain()
                final = controller.wait_for_drain()
                return ({
                    'state': final.value,
                    'triggered': triggered,
                    'current_version': current,
                    'target_version': target_version,
                }, 200)

            try:
                body, status = await loop.run_in_executor(
                    None,
                    lambda: _run_http_operation('/admin/replace', _replace_sync),
                )
            except OperationRefusedError as exc:
                return _http_operation_refusal(exc)
            return JSONResponse(body, status_code=status)

        async def _admin_maintenance_quiesce(request):
            try:
                payload = await request.json()
            except Exception:  # noqa: BLE001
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
                    lambda: _run_http_operation(
                        '/admin/maintenance/quiesce',
                        lambda: quiesce_for_maintenance(
                            payload,
                            timeout_sec=timeout_sec,
                        ),
                    ),
                )
            except OperationRefusedError as exc:
                return _http_operation_refusal(exc)
            return JSONResponse(body, status_code=status)

        async def _admin_maintenance_reopen(request):
            try:
                payload = await request.json()
            except Exception:  # noqa: BLE001
                payload = {}
            import asyncio as _asyncio
            loop = _asyncio.get_running_loop()
            try:
                body, status = await loop.run_in_executor(
                    None,
                    lambda: _run_http_operation(
                        '/admin/maintenance/reopen',
                        lambda: reopen_after_failed_maintenance(payload),
                    ),
                )
            except OperationRefusedError as exc:
                return _http_operation_refusal(exc)
            return JSONResponse(body, status_code=status)

        async def _health(request):
            # Build the snapshot OFF the event loop (like the admin/salience
            # routes): even with the accelerator detection cached, the pidfile
            # read + drain/update lookups are blocking I/O, and /health must
            # stay responsive for concurrent /mcp requests + the drain gate.
            import asyncio as _asyncio
            loop = _asyncio.get_running_loop()
            try:
                snap = await loop.run_in_executor(
                    None,
                    lambda: _run_http_operation('/health', _build_health_snapshot),
                )
            except OperationRefusedError as exc:
                return _http_operation_refusal(exc)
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
            Route(
                '/admin/maintenance/reopen',
                _admin_maintenance_reopen,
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
            try:
                body = await loop.run_in_executor(
                    None,
                    lambda: _run_http_operation(
                        '/salience/evaluate',
                        lambda: _salience_evaluate_sync(payload),
                    ),
                )
            except OperationRefusedError as exc:
                return _http_operation_refusal(exc)
            return JSONResponse(body)

        async def _salience_reset(request):
            try:
                payload = await request.json()
            except Exception:  # noqa: BLE001
                payload = {}
            session_id = payload.get('session_id') if isinstance(payload, dict) else None
            import asyncio as _asyncio
            loop = _asyncio.get_running_loop()
            try:
                body = await loop.run_in_executor(
                    None,
                    lambda: _run_http_operation(
                        '/salience/reset',
                        lambda: _salience_reset_sync(session_id),
                    ),
                )
            except OperationRefusedError as exc:
                return _http_operation_refusal(exc)
            return JSONResponse(body)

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
_LAST_INDEX_DURATION_CACHE_LOCK = threading.Lock()
_LAST_INDEX_DURATION_CACHE_KEY: tuple[str, int] | None = None
_LAST_INDEX_DURATION_CACHE_VALUE: float | None = None
_ACCEL_LABELS = {
    'DmlExecutionProvider': 'DirectML',
    'CUDAExecutionProvider': 'CUDA',
    'ROCMExecutionProvider': 'ROCm',
    'CoreMLExecutionProvider': 'CoreML',
}


def _execution_profile_health() -> dict | None:
    """The profile authority's snapshot for `/health`; never raises.

    Cheap by construction (see `status_snapshot`): one stat against a parsed
    memo plus in-memory breaker state. `None` means the snapshot itself could
    not be produced — a distinct, visible state rather than a fabricated one.
    """
    try:
        from daecore.inference.profile import status_snapshot

        return status_snapshot(include_live=True)
    except Exception:  # noqa: BLE001 — /health must always render
        return None


def _reassert_execution_profile() -> None:
    """Boot-time convergence and realization check for the recorded profile.

    Completes or abandons a crashed transition journal, then verifies this
    process's in-process ONNX provider list actually realizes the recorded
    mode. A mismatch is persisted as a profile-wide suspect marker naming the
    repair; a clean match clears a stale one. Never re-derives the profile
    from whatever provider happens to import.
    """
    from daecore.inference import profile as execution_profile
    from daecore.inference.profile import transition as profile_transition

    recovered = None
    if profile_transition.journal_path().exists():
        from daecore.operations.contract import Initiator
        from daecore.operations.registry import INTERNAL_OPERATION_TYPES
        from daecore.operations.runtime import operation_scope

        with operation_scope(
            INTERNAL_OPERATION_TYPES['execution-profile-transition'],
            initiator=Initiator.INTERNAL,
        ):
            recovered = profile_transition.recover_incomplete_transition()
    if recovered:
        print(
            f"daecore: profile transition {recovered} at boot",
            file=sys.stderr,
        )
    active = execution_profile.active_profile()
    if active.provenance != 'record':
        if active.detail:
            print(
                f"daecore: execution profile serves the CPU floor "
                f"({active.provenance}): {active.detail}",
                file=sys.stderr,
            )
        return
    try:
        import importlib.metadata as metadata

        import onnxruntime as ort

        providers = tuple(ort.get_available_providers())
    except Exception as exc:  # noqa: BLE001 — an unreadable runtime is itself suspect
        execution_profile.record_suspect(
            'profile',
            f'ONNX runtime could not be inspected at boot '
            f'({type(exc).__name__}: {exc}); repair: '
            f'{execution_profile.PROFILE_STATE_REPAIR}',
        )
        return
    record = active.record
    assert record is not None
    mismatches: list[str] = []
    expected_version = str(record.active_runtime['onnx_runtime_version'])
    if str(ort.__version__) != expected_version:
        mismatches.append(
            f'ONNX Runtime is {ort.__version__}, expected {expected_version}'
        )
    expected_distribution = str(record.active_runtime['distribution'])
    try:
        distribution_version = metadata.version(expected_distribution)
    except metadata.PackageNotFoundError:
        mismatches.append(f'{expected_distribution} is not installed')
    else:
        if distribution_version != expected_version:
            mismatches.append(
                f'{expected_distribution} is {distribution_version}, '
                f'expected {expected_version}'
            )
    recorded_target = record.active_runtime.get('runtime_target')
    if recorded_target is not None:
        try:
            target_matches = Path(str(recorded_target)).resolve() == Path(
                sys.prefix
            ).resolve()
        except OSError:
            target_matches = False
        if not target_matches:
            mismatches.append('this process is not running from the recorded runtime')
    # The runtime flavor is part of the profile identity, not merely an
    # available option. CPU, DirectML, and CUDA packages share one import
    # namespace; exact lead-provider equality catches an overlay installed in
    # the wrong order instead of accepting whichever extra provider appears.
    expected_lead = {
        'cpu': 'CPUExecutionProvider',
        'cuda': 'CUDAExecutionProvider',
        'dml': 'DmlExecutionProvider',
    }[active.profile.mode]
    realized_lead = (
        'CUDAExecutionProvider' if 'CUDAExecutionProvider' in providers
        else 'DmlExecutionProvider' if 'DmlExecutionProvider' in providers
        else 'CPUExecutionProvider' if 'CPUExecutionProvider' in providers
        else None
    )
    if realized_lead != expected_lead:
        mismatches.append(
            f'recorded profile is {active.profile.profile_id} but this runtime '
            f'realizes {realized_lead or "no supported provider"}, expected '
            f'{expected_lead}'
        )
    if mismatches:
        reason = '; '.join(mismatches) + (
            f'; repair: {execution_profile.PROFILE_STATE_REPAIR}'
        )
        print(f"daecore: {reason}", file=sys.stderr)
        execution_profile.record_suspect('profile', reason)
        return
    if record is not None and 'profile' in (record.suspect or {}):
        # The recorded mode's requirement is realized again; only the
        # boot-scoped profile marker clears — role-scoped degradations stay.
        execution_profile.clear_suspect('profile')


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


def _read_generation_state() -> tuple[int | None, float | None]:
    """The served index generation and when its pointer was installed.

    Deliberately CHEAP: this reads the generation pointer — a few dozen bytes
    of JSON — and never opens the index. `/health` is polled on a ~1s budget by
    the status and refresh-notice surfaces, so an index open (or worse, an
    integrity check) on this path would stall the event loop.

    The index location comes from the already-published daemon config when
    there is one, read WITHOUT ``_state._singleton_lock``. That lock is held
    across the multi-second model/store construction in server/lifecycle, so
    acquiring it here would stall a /health GET through a cold load — the same
    lock-free discipline the model_residency block follows. The read is a
    single atomic attribute lookup on already-published state. Before the
    config is published, the installation default location is used.

    Deliberately NOT memoized, unlike the accelerator block above: that is
    static for a process lifetime, whereas the generation changes on every
    flip. Caching it would make the one field whose purpose is observing flips
    report a stale generation.
    """
    from daecore.storage.index_generations import (
        observed_index_base,
        served_generation_state,
    )

    try:
        from daecore.server import _state
        config = getattr(_state, '_config', None)
        base = observed_index_base(config)
    except Exception:  # noqa: BLE001 — /health must stay serializable
        return (None, None)
    return served_generation_state(base)


def _build_health_snapshot() -> dict:
    """Compose the /health response payload.

    Pulls live tracking state under the idle-track lock, drain
    controller state from the singleton, and the last update event
    via the update-history reader.  Failure-tolerant: optional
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
        from daecore.daemon.update import read_update_history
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

    # Component residency booleans — purely explanatory visibility for the
    # status and doctor surfaces. These must NEVER feed a resource budget: the
    # free-memory probe (daecore.operations.resource_posture) is the sole
    # authority on whether a build fits. Read WITHOUT _state._singleton_lock: that
    # lock is held across the multi-second model/store construction in
    # server/lifecycle, so acquiring it here would stall a /health GET through a
    # cold load. Each read is a single atomic `is not None` check on
    # already-published state, safe to observe lock-free — the same lock-free
    # shape as the models_warm read above.
    try:
        from daecore.server import _state as _residency_state
        _embedder_resident = _residency_state._model is not None
        _searcher = _residency_state._searcher
        _searcher_resident = _searcher is not None
        _reranker_resident = (
            _searcher is not None
            and bool(getattr(_searcher, '_reranker_warmed', False))
        )
    except Exception:  # noqa: BLE001 — /health must stay serializable if state is broken
        _embedder_resident = _reranker_resident = _searcher_resident = False
    try:
        from daecore.memory import engine as _mem_engine
        _write_classifier_resident = bool(_mem_engine._write_classifier_loaded)
    except Exception:  # noqa: BLE001 — independent path; a broken read degrades to False
        _write_classifier_resident = False
    model_residency = {
        'embedder': _embedder_resident,
        # The reranker is owned by SemanticSearcher but initializes and primes
        # independently. A resident session alone cannot claim warmth because
        # DirectML can defer material work until first inference.
        'reranker': _reranker_resident,
        # Compatibility/readiness component. It is not counted as an inference
        # model by the human formatter.
        'searcher': _searcher_resident,
        'write_classifier': _write_classifier_resident,
    }

    # Static per process — detected once + cached so /health never re-spawns the
    # GPU-detection subprocesses on the event loop.
    accelerator_info = _accelerator_info_cached()

    # Served-generation observability. Pointer-only read: no index open, no
    # memoization (see _read_generation_state).
    generation, last_flip = _read_generation_state()

    try:
        from daecore.server.watcher import watcher_health_snapshot

        live_updates = watcher_health_snapshot()
    except Exception:  # noqa: BLE001 - health remains available if watcher state is broken
        live_updates = None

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
        'pid': os.getpid(),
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
        'last_index_duration_ms': _read_last_index_duration_ms(
            served_generation=generation,
        ),
        'models_warm': models_warm,
        'model_residency': model_residency,
        'accelerator': accelerator_info,
        # The execution-profile authority's bounded snapshot: persisted state
        # (one stat against a parse memo) plus this process's live breaker
        # state. No hashing, no hardware probes, no model execution.
        'execution_profile': _execution_profile_health(),
        # Which index generation is served, and when its pointer was installed
        # (the last atomic flip). None before anything is published, and in the
        # fail-closed state where the pointer no longer resolves.
        'generation': generation,
        'last_flip': last_flip,
        'idle_timeout_sec': idle_timeout_sec,
        'live_updates': live_updates,
        'locked': {
            'active': _locked.locked,
            'reason': _locked.reason,
            'recovery': (
                'check the OS keychain, then run `daecore doctor`'
                if _locked.locked else None
            ),
        },
    }


def _load_last_index_duration_ms(index_path: Path) -> tuple[bool, float | None]:
    """Return ``(stable_read, value)`` from one read-only index open."""
    try:
        from daecore import storage
        from daecore.storage.index_generations import index_exists

        if not index_exists(index_path):
            return True, None
        from daecore.retrieval.indexer import LAST_INDEX_DURATION_MS_META

        conn = storage.open_db_readonly(index_path)
        try:
            row = conn.execute(
                'SELECT value FROM daecore_meta WHERE key = ?',
                (LAST_INDEX_DURATION_MS_META,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return True, None
        try:
            return True, float(row[0])
        except (TypeError, ValueError):
            return True, None
    except Exception:  # noqa: BLE001 - health remains available on an index fault
        return False, None


def _read_last_index_duration_ms(
    *,
    served_generation: int | None = None,
) -> float | None:
    """Read one immutable generation's build duration without SQLite writes.

    Opening an encrypted index is too expensive for every ``/health`` poll.
    A published generation is immutable, so its duration can be retained until
    the generation pointer changes. Reads without a generation remain
    uncached because they lack that invalidation proof.
    """
    from daecore.security.lock_state import snapshot as _lock_snapshot

    if _lock_snapshot().locked:
        return None
    try:
        mod = _server_mod()
        config = mod._get_config()
        index_path = Path(config.index_path)
    except Exception:  # noqa: BLE001 — /health must survive broken index/config state.
        return None

    if served_generation is None:
        return _load_last_index_duration_ms(index_path)[1]

    cache_key = (
        os.path.normcase(str(index_path.absolute())),
        int(served_generation),
    )
    global _LAST_INDEX_DURATION_CACHE_KEY, _LAST_INDEX_DURATION_CACHE_VALUE
    with _LAST_INDEX_DURATION_CACHE_LOCK:
        if _LAST_INDEX_DURATION_CACHE_KEY == cache_key:
            return _LAST_INDEX_DURATION_CACHE_VALUE
        stable_read, value = _load_last_index_duration_ms(index_path)
        if stable_read:
            _LAST_INDEX_DURATION_CACHE_KEY = cache_key
            _LAST_INDEX_DURATION_CACHE_VALUE = value
        return value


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
            fired_standings=result.fired_standings,
            fired_record_ids=result.fired_record_ids,
            duration_ms=duration_ms,
            reasons=result.reasons,
            session_id=situation.session_id,
            zone=situation.zone,
            channel=channel_of(situation),
            corpus_workspace_unresolved=result.corpus_workspace_unresolved,
            monitor_candidates=result.monitor_candidates,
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
