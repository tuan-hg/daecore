"""HTTP/stdio transport entry points for the MCP server.

Defines `run_http` and `run_stdio` (the two process-level entry points), the
boot helpers shared by both transports, the drain-gate middleware, the
`/health`, `/admin/*`, and `/attach*` routes, and the health snapshot builder.

Process start anchors (`_daemon_started_mono`, `_daemon_started_wall`) are
owned by `daecore.server` (the package `__init__`). Functions here that read
or write those values fetch the live module object from `sys.modules` at call
time so that test monkeypatches applied to `daecore.server.<name>` are visible
without any extra indirection.

This module must NOT import from `daecore.server` at module load time — doing
so would create a circular import because `daecore.server.__init__` imports
from here.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from daecore.daemon.identity import (
    REPLACEMENT_REQUEST_SCHEMA,
    runtime_fingerprint,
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
    LIFECYCLE_MAINTENANCE_KIND,
    MCP_ROUTE,
    RECEIPT_ACK_METHOD,
    RELAY_PROTOCOL_VERSION,
    public_health_view,
)
from daecore.server.auth_gate import (
    PRINCIPAL_SCOPE_KEY,
    SCOPE_ATTACH,
    SCOPE_CONTENT,
    AuthenticationGateASGI,
    refusal_snapshot,
)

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
    """Daemon-owned background services and noncritical housekeeping.

    Model warm-up is owned by the readiness coordinator
    (`daecore.server.readiness`), which resolves the installed model posture
    and drives the critical recall warm on its own thread. This thread owns
    the installation-global lifecycle services (file watcher and native-memory
    sync) plus catch-up housekeeping that must never delay the HTTP bind. A
    direct stdio process skips only the singleton lifecycle services.
    """
    from daecore.server.lifecycle import _profile
    from daecore.server.watcher import (
        _start_file_watcher,
        _start_native_memory_sync,
    )

    if start_lifecycle_services:
        # Hardware/provider discovery can spawn PowerShell, nvidia-smi, and
        # ONNX Runtime probes. Populate its process-static cache here, off the
        # listener and /health paths; health must remain a cheap identity
        # boundary even while this optional detail is still unknown.
        try:
            _accelerator_info_cached()
        except Exception as exc:  # noqa: BLE001 - visibility is noncritical
            print(f"daecore: accelerator visibility skipped ({exc})", file=sys.stderr)
        # Recognising a managed host's sandbox on the private-posture read
        # needs the host inventory planned, which parses every host file.
        # Plan it here, off the /health path, so a read only compares stamps.
        try:
            t = time.perf_counter()
            _host_sandboxes_cached(wait=True)
            _profile('host_sandboxes_plan', (time.perf_counter() - t) * 1000)
        except Exception as exc:  # noqa: BLE001 - a grant then reads as exposure
            print(f"daecore: host sandbox recognition skipped ({exc})", file=sys.stderr)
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
    _run_boot_housekeeping(_profile)


def _run_boot_housekeeping(profile) -> None:
    """Converge erasure and drift evidence off the listener bind path.

    The MCP guard independently checks due forgets before every tool body, so
    moving this startup sweep to the background does not let an overdue record
    be served. It only prevents store scans and drift capture from making the
    relay look dead before the HTTP listener exists.
    """
    try:
        from daecore.memory.erasure_ledger import (
            daecore_home_for,
            erasure_ledger_path,
        )
        from daecore.server import _get_config, _get_memory_store

        t = time.perf_counter()
        config = _get_config()
        if erasure_ledger_path(daecore_home_for(config)).exists():
            # MemoryStore owns the one synchronous due-request + generation
            # convergence gate. Boot only activates that same boundary early.
            _get_memory_store()
        profile('erasure_startup_convergence', (time.perf_counter() - t) * 1000)
    except Exception as exc:  # noqa: BLE001 — tool entry remains fail-closed
        print(
            f"daecore: startup erasure convergence deferred ({exc})",
            file=sys.stderr,
        )

    try:
        from daecore.daemon.drift_state import capture as _capture_drift
        from daecore.server import _get_config

        t = time.perf_counter()
        _capture_drift(_get_config(), source='daemon', include_store_axis=True)
        profile('drift_snapshot', (time.perf_counter() - t) * 1000)
    except Exception as exc:  # noqa: BLE001 — boot must survive a detection hiccup
        print(f"daecore: startup drift snapshot skipped ({exc})", file=sys.stderr)


def _common_boot(*, start_lifecycle_services: bool = True) -> None:
    """Shared session boot: read-only model opens, store plane, readiness.

    Centralised so adding a new transport doesn't drift the boot sequence.
    ``start_lifecycle_services`` is true only for the singleton HTTP daemon.
    The readiness coordinator drives warm-up on its own thread because a cold
    ONNX load can exceed the MCP `initialize` deadline.
    """
    # Session startup opens verified installed models only. Arm process-wide
    # read-only model opens FIRST so no boot or request path can download,
    # stage, or repair model artifacts; preparation belongs to install,
    # update, and explicit `daecore models prepare`.
    from daecore.inference.model.assets import enforce_read_only_model_home
    from daecore.security.lock_state import snapshot as _lock_snapshot
    enforce_read_only_model_home()

    from daecore.server.readiness import get_coordinator

    # Locked startup is a content-blind diagnostic plane. Do not warm models,
    # inspect or prune query text, execute forgets, capture store drift, or
    # start the file watcher. The HTTP health/admin routes are registered by
    # the caller without any of these content-plane hooks. Readiness still
    # reaches a terminal state so the attachment boundary fails clearly.
    lock_snap = _lock_snapshot()
    if lock_snap.locked:
        get_coordinator().begin(
            locked_reason=str(getattr(lock_snap, 'reason', None) or 'store locked'),
        )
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

    # Arm the cold-model admission gate for recall-class tools. Daemon serve
    # paths only: from here a cold singleton means a real multi-second ONNX
    # load that must never run inside a tool deadline (the post-timeout
    # watchdog would hard-exit the daemon mid-load and loop the next call
    # into the same fate). CLI/direct/test callers never arm it.
    from daecore.server.tool_runtime import enable_warm_admission_gate
    enable_warm_admission_gate()

    # Keep model staging silent for the whole server process. A warmup-thread
    # download writes to an undrained pipe; progress output there fills the OS
    # buffer and blocks the bind path.
    try:
        from daecore.inference.model.assets import suppress_staging_progress
        suppress_staging_progress()
    except Exception as exc:  # noqa: BLE001 — quieting is best-effort
        print(f"daecore: staging progress not suppressed ({exc})", file=sys.stderr)

    # One readiness owner drives the critical recall warm-up (or the
    # model-free / integrity-failure resolution) off the request path.
    # Recall-class admission waits on its completion event; conversation
    # attachment remains independent so diagnostics stay resident.
    get_coordinator().begin()

    # The boot thread owns the file watcher and native-memory sync of the
    # singleton HTTP daemon; readiness above owns model warm-up.
    background = threading.Thread(
        target=lambda: _background_boot(
            start_lifecycle_services=start_lifecycle_services,
        ),
        name='daecore-boot',
        daemon=True,
    )
    try:
        background.start()
    except RuntimeError as exc:
        # Watchers and startup catch-up are noncritical. A process that has
        # already settled its store and readiness posture must still serve
        # diagnostics/content rather than fail before binding because the OS
        # could not allocate one housekeeping thread.
        print(f'daecore: background boot skipped ({exc})', file=sys.stderr)
    # Query telemetry is retained indefinitely; boot performs no telemetry
    # maintenance (rotation archives rolls at append time, nothing prunes).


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
    MCPServer and starts the transport. Lifetime is owned by the daemon's
    attachment registry: public requests and attachment leases hold the
    process open, and the final detach drives shutdown through the drain
    machinery.
    """
    mod = _server_mod()
    from daecore.server import _state as _server_state

    _server_state._lifecycle_stopping.clear()
    _register_admin_routes_once()
    _common_boot(start_lifecycle_services=True)
    try:
        mod.mcp.run(transport='streamable-http', host=host, port=port)
    finally:
        # A direct signal/console stop may bypass the admin drain route. Close
        # admission here as well so any readiness long-polls wake on their
        # next one-second slice, then join the attachment executors before
        # normal interpreter teardown (ThreadPoolExecutor workers are not
        # daemon threads and otherwise can delay exit for the full 60s cap).
        try:
            from daecore.daemon.drain import get_controller

            get_controller().request_drain()
        except Exception:  # noqa: BLE001 - shutdown still must continue
            pass
        _shutdown_attach_executors()
        from daecore.server.watcher import _stop_file_watchers

        _stop_file_watchers()


# ---------------------------------------------------------------------------
# Daemon start-time helpers
# ---------------------------------------------------------------------------

def _ensure_daemon_start_times() -> None:
    """Idempotent capture of the daemon's start instants."""
    mod = _server_mod()
    if mod._daemon_started_mono is None:
        mod._daemon_started_mono = time.monotonic()
        mod._daemon_started_wall = time.time()


def _attachment_registry():
    """The daemon's attachment registry, or None outside a serve context."""
    try:
        from daecore.daemon.attachments import get_registry

        return get_registry()
    except Exception:  # noqa: BLE001 — transports must serve without a registry
        return None


def _publish_pidfile_state_draining() -> None:
    """Advertise the drain in the pidfile without losing identity fields."""
    _publish_pidfile_state('draining')


def _publish_pidfile_state_running() -> None:
    """Restore the running pidfile state after a cancelled provisional drain."""
    _publish_pidfile_state('running')


# The pidfile this daemon actually published. `serve` binds it before boot so
# state transitions follow a `--pidfile` override instead of writing drain
# states into the default location (which may not be this daemon's record).
_PIDFILE_PATH: Path | None = None


def set_pidfile_path(path: Path) -> None:
    """Bind the daemon's published pidfile for state transitions."""
    global _PIDFILE_PATH
    _PIDFILE_PATH = path


def _publish_pidfile_state(state: str) -> None:
    try:
        import os as _os

        from daecore.daemon.pidfile import transition_state
        from daecore.paths import home

        path = _PIDFILE_PATH if _PIDFILE_PATH is not None else home() / 'daemon.pid'
        if not path.exists():
            # Not yet published: the bind-time writer thread is the only
            # first publisher, and it re-checks the drain state after
            # writing, so a pre-publication drain is not lost.
            return
        transition_state(path, state, pid=_os.getpid())
    except Exception:  # noqa: BLE001 — advisory state, never a drain failure
        pass


_ATTACH_READY_WAIT_CAP_SEC = 60.0

# Readiness handlers block worker threads for up to the long-poll cap, while
# lease acquire/renew/release must stay prompt enough to cancel the 30-second
# final-detach grace. Separate pools prevent a burst of readiness observers
# from starving the lifetime-control calls that keep their sessions alive.
_ATTACH_READY_EXECUTOR: ThreadPoolExecutor | None = None
_ATTACH_CONTROL_EXECUTOR: ThreadPoolExecutor | None = None
_ATTACH_EXECUTOR_LOCK = threading.Lock()


def _attach_executor(action: str) -> ThreadPoolExecutor:
    global _ATTACH_CONTROL_EXECUTOR, _ATTACH_READY_EXECUTOR
    with _ATTACH_EXECUTOR_LOCK:
        if action == 'ready':
            if _ATTACH_READY_EXECUTOR is None:
                _ATTACH_READY_EXECUTOR = ThreadPoolExecutor(
                    max_workers=16, thread_name_prefix='daecore-attach-ready',
                )
            return _ATTACH_READY_EXECUTOR
        if _ATTACH_CONTROL_EXECUTOR is None:
            _ATTACH_CONTROL_EXECUTOR = ThreadPoolExecutor(
                max_workers=4, thread_name_prefix='daecore-attach-control',
            )
        return _ATTACH_CONTROL_EXECUTOR


def _shutdown_attach_executors() -> None:
    """Join the two bounded attachment lanes during ordinary server exit."""
    global _ATTACH_CONTROL_EXECUTOR, _ATTACH_READY_EXECUTOR
    with _ATTACH_EXECUTOR_LOCK:
        executors = (_ATTACH_CONTROL_EXECUTOR, _ATTACH_READY_EXECUTOR)
        _ATTACH_CONTROL_EXECUTOR = None
        _ATTACH_READY_EXECUTOR = None
    for executor in executors:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)


def reset_transport_for_tests() -> None:
    """Clear process-owned transport state between test examples."""
    global _PIDFILE_PATH
    _shutdown_attach_executors()
    _PIDFILE_PATH = None


def _coerce_wait_sec(raw, default: float) -> float:
    """One tolerant wait-budget parse for the attachment surface.

    Invalid shapes fall back to the default instead of escaping as an
    unhandled 500; an explicit 0 means "answer immediately" and must not be
    or-swallowed into the cap.
    """
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _attach_ready_wait(wait_sec: float) -> dict | None:
    """Wait on the shared readiness state in drain-aware slices.

    Bounded by the caller's requested budget and the cap; aborts early when
    the drain gate stops accepting work so a readiness long-poll can never
    hold a replacement drain to its force-close timeout. ``None`` means the
    daemon began draining while the observation was pending.
    """
    from daecore.daemon.drain import get_controller
    from daecore.server.readiness import get_coordinator

    coordinator = get_coordinator()
    budget = max(0.0, min(float(wait_sec), _ATTACH_READY_WAIT_CAP_SEC))
    if not get_controller().is_accepting_requests():
        return None
    initial = coordinator.snapshot()
    if not coordinator.begun or initial.terminal or budget <= 0:
        return initial.payload()
    deadline = time.monotonic() + budget
    while True:
        if not get_controller().is_accepting_requests():
            return None
        remaining = deadline - time.monotonic()
        snap = coordinator.wait(min(1.0, max(0.0, remaining)))
        if snap.terminal or remaining <= 0:
            return snap.payload()
        if not get_controller().is_accepting_requests():
            return None


def _request_principal_has(request, scope_name: str) -> bool:
    """Whether the authentication gate resolved a principal holding ``scope_name``.

    The gate stores its verdict in the ASGI scope before any route runs; a
    request that reached a handler through the gate therefore already proved
    its credential. Only a direct handler call, which no gate preceded, lacks
    the key.
    """
    scope = getattr(request, 'scope', None)
    principal = scope.get(PRINCIPAL_SCOPE_KEY) if isinstance(scope, dict) else None
    return principal is not None and scope_name in principal.scopes


async def _handle_attach_request(request, json_response, *, action: str):
    """Attachment-control endpoint bodies behind the authentication gate.

    Possession of the pidfile-published attachment token is the identity
    proof; loopback origin, PID, and MCP client metadata are never identity.
    The gate is the only verifier: a request reaches this handler carrying
    the principal the gate resolved into the ASGI scope, and a request that
    carries none is refused here as defense in depth, never re-checked
    against a header.
    """
    registry = _attachment_registry()
    if registry is None:
        return json_response(
            {'error': 'attachment registry unavailable', 'retryable': True},
            status_code=503,
        )
    if not _request_principal_has(request, SCOPE_ATTACH):
        return json_response(
            {'error': 'attachment authentication failed'}, status_code=403,
        )
    try:
        payload = await request.json()
    except Exception:  # noqa: BLE001 — tolerate empty bodies
        payload = {}
    if not isinstance(payload, dict):
        payload = {}

    import asyncio as _asyncio

    from daecore.operations.errors import OperationRefusedError

    loop = _asyncio.get_running_loop()
    route = {
        'acquire': ATTACH_ROUTE_ACQUIRE,
        'renew': ATTACH_ROUTE_RENEW,
        'release': ATTACH_ROUTE_RELEASE,
        'ready': ATTACH_ROUTE_READY,
    }[action]

    def _sync():
        from daecore.daemon.attachments import ATTACHMENT_KINDS

        # The readiness waits run OUTSIDE central admission: the maintenance
        # coordinator waits on live admission holders before arming its
        # fence, so a long-poll held inside operation_scope would delay
        # maintenance entry by up to the full readiness budget. The drain
        # gate has already applied the maintenance refusal to this route;
        # the admitted section is only the bounded-short registry action.
        if action == 'ready':
            maintenance = maintenance_admission_refusal()
            if maintenance is not None:
                # Readiness is observational, but a wait that starts after a
                # durable maintenance fence can never become useful in this
                # daemon generation. Refuse before occupying a long-poll
                # worker; the operation scope below remains the final race
                # check when maintenance begins during the wait.
                return maintenance, 503
            wait_value = _coerce_wait_sec(
                payload.get('wait_sec'), _ATTACH_READY_WAIT_CAP_SEC,
            )
            readiness = _attach_ready_wait(wait_value)
            if readiness is None:
                from daecore.daemon.drain import get_controller

                return {
                    'error': DRAIN_REFUSAL_ERROR,
                    'state': get_controller().state.value,
                    'retryable': True,
                }, 503
            return _run_http_operation(route, lambda: ({'readiness': readiness}, 200))
        if action == 'acquire':
            kind = payload.get('kind')
            if kind not in ATTACHMENT_KINDS:
                return {'error': f'unknown attachment kind: {kind!r}'}, 400

            def _acquire_admitted():
                from daecore.server.readiness import get_coordinator

                lease = registry.acquire(kind)
                if lease is None:
                    return {'error': 'daemon shutting down', 'retryable': True}, 503
                # A host session is demand even while models warm or the
                # content plane is locked. Readiness remains a separate
                # observation/tool-admission concern; coupling it to the
                # lease would make the diagnostic daemon kill itself because
                # no client could attach to a terminally failed posture.
                readiness = get_coordinator().snapshot().payload()
                return {**lease, 'readiness': readiness}, 200

            return _run_http_operation(route, _acquire_admitted)
        attachment_id = payload.get('attachment_id')
        if not isinstance(attachment_id, str) or not attachment_id:
            return {'error': 'attachment_id is required'}, 400

        def _lease_admitted():
            if action == 'renew':
                lease = registry.renew(attachment_id)
                if lease is None:
                    return {'error': 'unknown or expired attachment'}, 404
                return lease, 200
            released = registry.release(attachment_id)
            return {'released': released}, 200

        return _run_http_operation(route, _lease_admitted)

    try:
        body, status = await loop.run_in_executor(_attach_executor(action), _sync)
    except OperationRefusedError as exc:
        return _http_operation_refusal(exc)
    return json_response(body, status_code=status)


def maintenance_admission_refusal() -> dict[str, object] | None:
    """Return a structured content-admission refusal for durable maintenance."""
    from daecore.daemon.spawn_guard import maintenance_artifact_spawn_refusal

    decision = maintenance_artifact_spawn_refusal()
    if decision is None:
        return None
    return {
        "kind": LIFECYCLE_MAINTENANCE_KIND,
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


def _drain_delivery_receipts(
    budget_seconds: float,
    *,
    path: str,
    cancel_event: threading.Event | None = None,
) -> dict | None:
    """Settle outstanding delivery receipts for a bounded window, then
    advance the epoch and count what was forfeited.

    Runs after public admission closed, so no new receipt can be issued
    once the policy starts. Fail-soft by construction: the drain itself
    never fails over receipt credit. A ``cancel_event`` that ends the policy
    early means the drain is being reopened, and the tokens stay settleable.
    Any other failure — no store, no key, an unwritable epoch — leaves the
    epoch un-advanced, so a token minted by this daemon could still be
    credited by its successor; that is named on stderr rather than hidden,
    because it is the one outcome the policy exists to prevent. Returns the
    settlement report, or None on failure.
    """
    try:
        from daecore.server.delivery import settle_and_advance

        # The policy owns issuance closure as its first step. A store that
        # cannot be resolved here could not have minted a receipt either, so
        # nothing is left open on that failure path.
        return settle_and_advance(
            _server_mod()._get_memory_store(),
            budget_seconds,
            path=path,
            cancel_event=cancel_event,
        )
    except Exception as exc:  # noqa: BLE001 — never fail a drain over receipt credit
        print(
            f"daecore: delivery-receipt settlement skipped on the {path} drain "
            f"({type(exc).__name__}); the receipt epoch did not advance",
            file=sys.stderr,
        )
        return None


def _reopen_receipt_issuance() -> None:
    """Resume receipt issuance after a planned drain was cancelled."""
    try:
        from daecore.server.delivery import reopen_issuance

        reopen_issuance()
    except Exception:  # noqa: BLE001 — a reopen never fails over receipt state
        pass


def _receipt_ack_window_open() -> bool:
    """Whether a planned drain's settlement window is admitting acks."""
    try:
        from daecore.server.delivery import settlement_window_open

        return bool(settlement_window_open())
    except Exception:  # noqa: BLE001 — an unreadable window is a closed one
        return False


async def _receipt_ack_admitted_during_drain(request) -> bool:
    """Whether this request is a receipt acknowledgement the settlement
    window admits past the drain and maintenance gates.

    Only while a window is open, and only for a body whose JSON-RPC method
    is the acknowledgement. The sessionless era's ``Mcp-Method`` header is a
    cheap early reject, never the admission itself: it is caller-supplied,
    and a frame the SDK routes onto the legacy session path is never
    cross-checked against it downstream. Anything else stays behind the
    gates, and outside the window even an acknowledgement does.
    """
    if not _receipt_ack_window_open():
        return False
    declared = request.headers.get('mcp-method')
    if declared is not None and declared != RECEIPT_ACK_METHOD:
        return False
    return await _receipt_ack_in_body(request)


async def _receipt_ack_in_body(request) -> bool:
    """The legacy-session identification: one small JSON body read.

    Starlette replays a body read in middleware to the application, so the
    acknowledgement handler still receives it.
    """
    try:
        raw = await request.body()
        if len(raw) > 65536:
            return False
        frame = json.loads(raw.decode('utf-8'))
    except Exception:  # noqa: BLE001 — not an acknowledgement
        return False
    return isinstance(frame, dict) and frame.get('method') == RECEIPT_ACK_METHOD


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
    if triggered:
        # Same advisory publication as /admin/replace: the pidfile must not
        # keep saying 'running' while the drain gate refuses every request.
        _publish_pidfile_state_draining()
    final = drain.wait_for_drain(
        timeout_sec=timeout_sec,
        cancel_event=_maintenance_quiesce_cancel,
    )
    if final is not DrainState.DRAINED:
        if triggered and drain.reopen_after_failed_maintenance():
            _publish_pidfile_state_running()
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
    # settle the outstanding ones for a bounded window before background
    # mutation quiesces, then advance the epoch. The advance is what stops a
    # token minted under the pre-maintenance store from being credited
    # against the post-maintenance one. Bounded and fail-soft: receipt
    # credit is never worth failing a maintenance quiesce over.
    receipts = _drain_delivery_receipts(
        max(0.0, timeout_sec - (time.monotonic() - started_at)),
        path='maintenance',
        cancel_event=_maintenance_quiesce_cancel,
    )

    try:
        quiescence.request_quiescence(
            f'{intent.operation} ({intent.correlation_id})'
        )
        remaining = max(0.0, timeout_sec - (time.monotonic() - started_at))
        quiesced = quiescence.wait_for_quiescence(
            timeout_sec=remaining,
            cancel_event=_maintenance_quiesce_cancel,
        )
        snapshot = quiescence.snapshot()
    except BaseException:
        # Issuance closed for a maintenance that is now not going to happen,
        # and the failure this becomes carries no reopen of its own; without
        # this the daemon would keep serving and mint no receipt again.
        _reopen_receipt_issuance()
        raise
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
        'receipts': receipts,
    }
    if not quiesced:
        body['error'] = (
            'quiescence cancelled by a reopen request'
            if _maintenance_quiesce_cancel.is_set()
            else 'background mutation did not quiesce'
        )
        quiescence.reopen_after_failed_maintenance()
        _reopen_receipt_issuance()
        if triggered and drain.reopen_after_failed_maintenance():
            _publish_pidfile_state_running()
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
    _reopen_receipt_issuance()
    if drain.reopen_after_failed_maintenance():
        _publish_pidfile_state_running()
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
    """Install the gates plus the admin, health, and attachment routes.

    Wraps `mcp.streamable_http_app` so every reconnect picks the routes up.
    Idempotent — multiple calls leave the existing wrap in place.

    Outermost is the authentication gate: every route except the public
    health tier requires this run's attach secret, and a refused request is
    answered before any span, drain accounting, or demand exists. Inside it
    the drain gate runs on the request path so requests blocked during
    DRAINING never register as in-flight work. The `/admin/*` prefix and
    `/health` bypass the drain gate (the replace endpoint must remain
    reachable mid-drain for idempotent updater retries), and neither counts
    as demand toward the attachment lifetime: only admitted public content
    requests and explicit attachment leases hold the daemon open.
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
                    # A planned drain keeps the acknowledgement path open for
                    # its bounded settlement window: the receipt was issued
                    # under this daemon's epoch and the store is still this
                    # daemon's to settle. Only the quiesce and replacement
                    # handlers open that window, after the content drain, so
                    # the exemption cannot precede a drain, and it is weighed
                    # only for a request one of the two gates is about to
                    # refuse, so the serving path pays nothing for it. Not
                    # demand, not drain work — the window's own in-flight
                    # count and the settle's quiescence enrolment cover it.
                    if (
                        request.method == 'POST'
                        and path == MCP_ROUTE
                        and await _receipt_ack_admitted_during_drain(request)
                    ):
                        return await call_next(request)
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
                registry = _attachment_registry()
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

                def _end_span():
                    if span['ended'] or not span['admitted']:
                        return
                    span['ended'] = True
                    get_controller().finish_request()
                    registry = _attachment_registry()
                    if registry is not None:
                        registry.end_request()

                async def _send(message):
                    await send(message)
                    if (
                        message.get('type') == 'http.response.body'
                        and not message.get('more_body', False)
                    ):
                        _end_span()

                try:
                    await self._app(scope, receive, _send)
                finally:
                    _end_span()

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
                current = _daecore_version_inline()
                if target_version and _is_downgrade(target_version, current):
                    return ({
                        'error': 'downgrade refused',
                        'current': current,
                        'target': target_version,
                    }, 409)
                from daecore.server.delivery import (
                    RECEIPT_SETTLEMENT_BUDGET_SECONDS,
                )

                triggered = controller.request_drain()
                if triggered:
                    _publish_pidfile_state_draining()
                # Accepted calls and the receipt settlement share the one
                # force-close budget, so the replacement is answered inside a
                # bound the launcher waits out before it may terminate the
                # process. Every planned serving replacement settles what it
                # can and advances the epoch before the successor binds, so a
                # token minted by this daemon is never credited by the next.
                final = controller.wait_for_drain(
                    timeout_sec=max(
                        0.0,
                        controller.force_close_timeout_sec
                        - RECEIPT_SETTLEMENT_BUDGET_SECONDS,
                    ),
                )
                receipts = None
                if triggered:
                    receipts = _drain_delivery_receipts(
                        RECEIPT_SETTLEMENT_BUDGET_SECONDS, path='replace',
                    )
                return ({
                    'state': final.value,
                    'triggered': triggered,
                    'current_version': current,
                    'target_version': target_version,
                    'receipts': receipts,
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
            build = _functools.partial(_build_health_snapshot, include_posture=authenticated)
            loop = _asyncio.get_running_loop()
            try:
                snap = await loop.run_in_executor(
                    None,
                    lambda: _run_http_operation(HEALTH_ROUTE, build),
                )
            except OperationRefusedError as exc:
                return _http_operation_refusal(exc)
            if not authenticated:
                return JSONResponse(public_health_view(snap))
            return JSONResponse(snap)

        async def _attach_route(request):
            return await _handle_attach_request(request, JSONResponse, action='acquire')

        async def _attach_renew(request):
            return await _handle_attach_request(request, JSONResponse, action='renew')

        async def _attach_release(request):
            return await _handle_attach_request(request, JSONResponse, action='release')

        async def _attach_ready(request):
            return await _handle_attach_request(request, JSONResponse, action='ready')

        async def _attach_challenge(request):
            """Answer a client nonce with this run's challenge answer.

            Public by design: it carries no content, proves nothing about the
            caller, and is how every credential is obtained. It bypasses the
            drain gate so a draining daemon can still be addressed by an
            authenticated frame, and it never counts as demand.
            """
            registry = _attachment_registry()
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
            if not _request_principal_has(request, SCOPE_CONTENT):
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
            from daecore.server.search.service import execute_retrieval

            def _execute_retrieval():
                # Retrieval is a content boundary. Apply any due permanent
                # erasure before either relevance or exact inspection can
                # observe the store, matching the MCP tool guard.
                from daecore.server.tool_runtime import (
                    _dispatch_autonomous_forget_sweep,
                )

                _dispatch_autonomous_forget_sweep()
                return execute_retrieval(parsed).response.to_payload()

            try:
                response_payload = await _asyncio.get_running_loop().run_in_executor(
                    None,
                    lambda: _run_http_operation(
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
            registry = _attachment_registry()
            return registry is not None and registry.ticket_valid(ticket)

        return AuthenticationGateASGI(
            _RequestSpanASGI(app),
            verify_ticket=_verify_ticket,
        )

    mod.mcp.streamable_http_app = _wrapped_app_builder


# ---------------------------------------------------------------------------
# Health snapshot — /health endpoint payload builder
# ---------------------------------------------------------------------------

_ACCEL_INFO_CACHE: dict | None = None
_ACCEL_INFO_DONE = False
# Serializes first-call detection: without it, concurrent /health GETs during
# startup each spawn the (blocking, subprocess-heavy) accelerator probe.
_ACCEL_INFO_LOCK = threading.Lock()
# The managed hosts' sandbox principals: planned once at daemon start and
# re-planned in the background when a host artifact changes on disk (see
# `_host_sandboxes_cached`).
_HOST_SANDBOXES_LOCK = threading.Lock()
_HOST_SANDBOXES_STAMP: tuple | None = None
_HOST_SANDBOXES_CACHE: tuple[tuple[str, str], ...] = ()
_HOST_SANDBOXES_PLANNING = False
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

    Converges a dead-owned transition journal where doing so is coherent
    (the activation owner's boot policy), then verifies this process's
    in-process ONNX provider list actually realizes the recorded mode. A
    mismatch is persisted as a profile-wide suspect marker naming the repair;
    a clean match clears a stale one. Never re-derives the profile from
    whatever provider happens to import. A journal owned by a live transition
    — the normal state while an update verifies this very daemon — defers to
    that owner and serves normally.
    """
    from daecore.daemon import activation
    from daecore.inference import profile as execution_profile

    recovered = deferred = None
    if activation.journal_path().exists():
        from daecore.operations.contract import Initiator
        from daecore.operations.registry import INTERNAL_OPERATION_TYPES
        from daecore.operations.runtime import operation_scope

        with operation_scope(
            INTERNAL_OPERATION_TYPES['execution-profile-transition'],
            initiator=Initiator.INTERNAL,
        ):
            recovered, deferred = activation.recover_at_daemon_boot()
    if recovered:
        print(
            f"daecore: runtime transition {recovered} at boot",
            file=sys.stderr,
        )
    if deferred:
        print(
            f"daecore: runtime transition recovery deferred: {deferred}",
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
    # A recorded profile from a superseded milestone may name classifier
    # realizations the pinned bundle no longer serves; that is the
    # classifier analogue of a stale corpus realization and is repaired by
    # an ordinary update, which converges the mode to its successor.
    if not execution_profile.is_selectable(active.profile.profile_id):
        from daecore.inference.classifier import CLASSIFIER_BUNDLE

        served = {entry.key for entry in CLASSIFIER_BUNDLE.realizations}
        stale = sorted({
            str(active.profile.placement(role).realization)
            for role in (
                execution_profile.ModelRole.BULK_CLASSIFICATION,
                execution_profile.ModelRole.WRITE_CLASSIFICATION,
            )
            if active.profile.placement(role).realization not in served
        })
        if stale:
            successor = execution_profile.successor_for(active.profile)
            mismatches.append(
                f'recorded profile {active.profile.profile_id} names classifier '
                f'realizations this runtime does not serve ({", ".join(stale)}); '
                f'its mode now maps to {successor.profile_id}'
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


def _host_artifact_stamp() -> tuple:
    """Path and mtime of every host artifact the setup inventory manages.

    Which hosts Daecore manages changes only when one of these files does,
    so the stamp is the invalidation key for the sandbox set below. A path
    that cannot be resolved or read stamps as absent rather than failing
    the read.
    """
    from daecore.setup.hosts import HOST_INTEGRATIONS

    stamp: list[tuple[str, int | None]] = []
    for entry in HOST_INTEGRATIONS:
        for artifact in entry.artifacts:
            try:
                paths = entry.artifact_paths(artifact)
            except ValueError:
                stamp.append((f'{entry.key}:{artifact.relpath}', None))
                continue
            for path in paths:
                try:
                    stamp.append((str(path), path.stat().st_mtime_ns))
                except OSError:
                    stamp.append((str(path), None))
    return tuple(stamp)


def _plan_host_sandboxes(stamp: tuple) -> None:
    """Plan the managed hosts' sandboxes and publish them for ``stamp``.

    A planning fault trusts no sandbox, so its grant then reads as exposure
    rather than as silently private.
    """
    global _HOST_SANDBOXES_CACHE, _HOST_SANDBOXES_PLANNING, _HOST_SANDBOXES_STAMP
    try:
        from daecore.setup.assurance_provider import managed_host_sandboxes

        sandboxes = tuple(
            (sandbox.principal, sandbox.label)
            for sandbox in managed_host_sandboxes()
        )
    except Exception:  # noqa: BLE001 - an unplannable inventory trusts no sandbox
        sandboxes = ()
    with _HOST_SANDBOXES_LOCK:
        _HOST_SANDBOXES_CACHE = sandboxes
        _HOST_SANDBOXES_STAMP = stamp
        _HOST_SANDBOXES_PLANNING = False


def _host_sandboxes_cached(
    *,
    wait: bool = False,
    platform: str = os.name,
) -> tuple[tuple[str, str], ...]:
    """Sandbox principals of the managed hosts, as ``(principal, label)``.

    Deciding which hosts are managed plans the whole host inventory, which
    parses every host file — seconds on a large Codex ``config.toml`` — far
    beyond what an authenticated ``/health`` read may cost while ``status``
    and the relay poll it. The daemon therefore plans once at start
    (``wait=True``) and a read never plans: it compares the host artifacts'
    mtimes with the planned stamp, and a moved artifact starts one
    background re-plan while the read serves the last planned set, so a
    ``daecore setup`` that connects a host is recognised on a later read
    without a restart. Only Windows has host sandboxes to recognise; an
    unreadable inventory, or a process that never planned, trusts none.
    """
    global _HOST_SANDBOXES_PLANNING
    if platform != 'nt':
        return ()
    try:
        stamp = _host_artifact_stamp()
    except Exception:  # noqa: BLE001 - an unreadable inventory trusts no sandbox
        return ()
    with _HOST_SANDBOXES_LOCK:
        if stamp == _HOST_SANDBOXES_STAMP:
            return _HOST_SANDBOXES_CACHE
        if _HOST_SANDBOXES_PLANNING and not wait:
            return _HOST_SANDBOXES_CACHE
        _HOST_SANDBOXES_PLANNING = True
        current = _HOST_SANDBOXES_CACHE
    if wait:
        _plan_host_sandboxes(stamp)
        with _HOST_SANDBOXES_LOCK:
            return _HOST_SANDBOXES_CACHE
    threading.Thread(
        target=_plan_host_sandboxes,
        args=(stamp,),
        name='daecore-host-sandboxes',
        daemon=True,
    ).start()
    return current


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


def _accelerator_info_snapshot() -> dict | None:
    """Return only a settled accelerator observation; never run detection.

    ``/health`` is the relay's process-identity boundary and is polled on a
    short timeout. It must not synchronously spawn hardware probes. The
    background boot thread owns cache population; until then the optional
    field is honestly unavailable.
    """
    return _ACCEL_INFO_CACHE if _ACCEL_INFO_DONE else None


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


def _build_health_snapshot(*, include_posture: bool = True) -> dict:
    """Compose the /health response payload.

    ``include_posture`` is False for the public tier, whose projection drops
    the posture block; the filesystem inspection is then skipped entirely.

    Pulls demand-lifetime and drain state from their singletons, plus the last
    update event via the update-history reader. Failure-tolerant: optional
    sub-components that raise degrade to ``None`` so /health stays
    serializable even when one subsystem is broken.
    """
    _ensure_daemon_start_times()
    mod = _server_mod()
    started_wall = mod._daemon_started_wall or time.time()
    started_mono = mod._daemon_started_mono or time.monotonic()
    now_mono = time.monotonic()
    uptime = max(0.0, now_mono - started_mono)

    drain_block: dict
    try:
        from daecore.daemon.drain import get_controller as _drain_get
        controller = _drain_get()
        drain_block = {'state': controller.state.value}
    except Exception as exc:  # noqa: BLE001
        drain_block = {'state': 'unknown', 'error': str(exc)}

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
    accelerator_info = _accelerator_info_snapshot()

    # Served-generation observability. Pointer-only read: no index open, no
    # memoization (see _read_generation_state).
    generation, last_flip = _read_generation_state()

    try:
        from daecore.server.watcher import watcher_health_snapshot

        live_updates = watcher_health_snapshot()
    except Exception:  # noqa: BLE001 - health remains available if watcher state is broken
        live_updates = None

    # Demand-lifetime facts: content-free counts and posture only — no lease
    # ids or tokens ever leave the process.
    attachments_block: dict | None
    registry = _attachment_registry()
    try:
        attachments_block = registry.snapshot() if registry is not None else None
    except Exception:  # noqa: BLE001
        attachments_block = None
    in_flight: int
    try:
        from daecore.daemon.drain import get_controller as _inflight_get
        in_flight = _inflight_get().active_request_count
    except Exception:  # noqa: BLE001
        in_flight = 0

    readiness_block: dict | None
    try:
        from daecore.server.readiness import get_coordinator as _readiness_get
        readiness_block = _readiness_get().snapshot().payload()
    except Exception:  # noqa: BLE001
        readiness_block = None

    # Private filesystem posture of the home, relay directory, and pidfile.
    # Observed on authenticated reads so Doctor and ``status`` see an exposure
    # the moment it appears; never repaired from here. The public tier drops
    # the block, so an anonymous read never pays for it.
    posture_block: dict | None = None
    if include_posture:
        # The declared principals come from configuration and the recognised
        # host sandboxes from the managed-host plan. A fault in either must
        # not hide an exposure, so it leaves the built-in trusted set in
        # place and the posture is still reported.
        trusted_principals: tuple[str, ...] = ()
        try:
            from daecore.security.posture import configured_trusted_principals
            from daecore.server import _get_config

            trusted_principals = configured_trusted_principals(_get_config())
        except Exception:  # noqa: BLE001 - a declared grant then reads as exposure
            pass
        try:
            from daecore.security.posture import inspect_posture

            posture_block = inspect_posture(
                _daecore_home_path(),
                trusted_principals=trusted_principals,
                host_sandboxes=_host_sandboxes_cached(),
            ).as_dict()
        except Exception as exc:  # noqa: BLE001
            posture_block = {'error': str(exc)}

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
        'attachments': attachments_block,
        'readiness': readiness_block,
        'drain': drain_block,
        # Content-free refusal tallies from the authentication gate; a
        # non-zero unauthenticated MCP count means a host relay predates
        # transport authentication and that host must reconnect.
        'transport': refusal_snapshot(),
        'posture': posture_block,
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

        # The daemon is reading the generation it serves, so a live WAL is the
        # normal state. The forensic default would refuse it and health would
        # report an unstable read on every healthy index.
        conn = storage.open_db_readonly(index_path, allow_wal=True)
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
