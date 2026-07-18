"""Runtime guardrails for MCP tool handlers.

IDE clients are inconsistent about request deadlines. Codex currently has a
client-side timeout; Claude Code can wait indefinitely. Daecore therefore owns
the tool deadline at the server boundary so a slow retrieval/write path returns
a structured MCP error instead of hanging the client forever.
"""
from __future__ import annotations

import functools
import os
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, TypeVar

try:
    from mcp.shared.exceptions import McpError
    from mcp.types import ErrorData
except ImportError:  # pragma: no cover - exercised only under lightweight test stubs
    class ErrorData:  # type: ignore[no-redef]
        def __init__(self, *, code: int, message: str, data: Any | None = None):
            self.code = code
            self.message = message
            self.data = data

    class McpError(Exception):  # type: ignore[no-redef]
        def __init__(self, error: ErrorData):
            super().__init__(error.message)
            self.error = error

_T = TypeVar('_T')

MCP_TOOL_TIMEOUT_ERROR_CODE = -32030
MCP_TOOL_BUSY_ERROR_CODE = -32031
MCP_TOOL_CONFIG_ERROR_CODE = -32032
MCP_TOOL_STORE_LOCKED_ERROR_CODE = -32033
MCP_TOOL_MIGRATION_REQUIRED_ERROR_CODE = -32034
MCP_TOOL_MAINTENANCE_ERROR_CODE = -32035
MCP_TOOL_OPERATION_REFUSED_ERROR_CODE = -32036
MCP_TOOL_TIMEOUT_HARD_EXIT_CODE = 124
_DEFAULT_TIMEOUT_SEC = 30.0
_DEFAULT_TIMEOUT_HARD_EXIT_SEC = 5.0
_MAX_ACTIVE_TIMED_WORKERS = 4

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_TIMED_WORKERS = 0
_PROCESS_SESSION_ID = str(uuid.uuid4())


def harden_registered_tool_arguments(fastmcp: Any) -> None:
    """Make every registered FastMCP argument model reject unknown fields."""
    manager = getattr(fastmcp, '_tool_manager', None)
    if manager is None:
        return
    tools = getattr(manager, '_tools', None)
    if not isinstance(tools, dict):
        raise RuntimeError('FastMCP tool registry is unavailable')
    for name, tool in tools.items():
        metadata = getattr(tool, 'fn_metadata', None)
        model = getattr(metadata, 'arg_model', None)
        if model is None:
            raise RuntimeError(f'FastMCP tool {name!r} has no argument model')
        model.model_config['extra'] = 'forbid'
        model.model_rebuild(force=True)
        parameters = model.model_json_schema(by_alias=True)
        if parameters.get('additionalProperties') is not False:
            raise RuntimeError(
                f'FastMCP tool {name!r} did not reject unknown arguments'
            )
        tool.parameters = parameters


def mcp_tool_guard(
    tool_name: str,
    *,
    breach_check: bool = False,
) -> Callable[[Callable[..., _T]], Callable[..., _T]]:
    """Wrap a synchronous MCP tool with a Daecore-owned execution timeout.

    Recall-class tools pass ``breach_check=True`` so an active
    ``~/.daecore/.breach_active`` sentinel refuses the call BEFORE any
    cache / search work runs. Without this gate the chain-break
    breach state is detected by ChainIntegrityReconciler but the
    actual recall hot path still serves stale (potentially tampered)
    rows.
    """

    def _decorate(fn: Callable[..., _T]) -> Callable[..., _T]:
        @functools.wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> _T:
            ctx = _extract_ctx(args, kwargs)
            return run_mcp_tool(
                tool_name,
                ctx,
                lambda: fn(*args, **kwargs),
                breach_check=breach_check,
            )

        return _wrapped

    return _decorate


def _assert_tool_store_unlocked(tool_name: str) -> None:
    """Keep health available and refuse all content before any other probe."""
    if tool_name == 'health':
        return
    from daecore.security.lock_state import StoreLockedError, assert_unlocked

    try:
        assert_unlocked()
    except StoreLockedError as exc:
        raise McpError(ErrorData(
            code=MCP_TOOL_STORE_LOCKED_ERROR_CODE,
            message=str(exc),
            data={
                'store_locked': True,
                'recovery': 'check the OS keychain, then run `daecore doctor`',
            },
        )) from exc


def _assert_recall_breach_gate(tool_name: str) -> None:
    """Refuse recall when the daemon-global breach sentinel is active.

    Reads the sentinel directly so this gate works even if the daemon
    has not yet wired a BreachWatcher into its main loop. The sentinel
    file (``~/.daecore/.breach_active``) is plaintext by design so it
    survives encrypted-store unreadability.

    Fail-CLOSED on every exception path. If the breach module cannot be
    imported, the home path cannot be resolved, or the watcher raises
    an unexpected error, recall is refused via a structured
    :class:`McpError` rather than bypassed. Bypassing the gate when its
    state is undecidable would let a corrupt-venv or partial-install
    state silently serve recall past tamper detection — the exact
    failure mode the gate exists to prevent.
    """
    try:
        from daecore.archon.breach import BreachRefusedError, BreachWatcher
        from daecore.paths import home as _home
        watcher = BreachWatcher(_home())
        watcher.assert_recall_allowed()
    except BreachRefusedError as exc:
        raise McpError(ErrorData(
            code=MCP_TOOL_CONFIG_ERROR_CODE,
            message=(
                f'{tool_name}: recall refused — Archon breach active. '
                f'Operator must run `daecore archon acknowledge` to clear. '
                f'Detail: {exc.state.detail!r}'
            ),
            data={
                'breach_active': True,
                'kind': exc.state.kind,
                'stream': exc.state.stream,
                'detected_at': exc.state.detected_at,
            },
        )) from exc
    except Exception as exc:  # noqa: BLE001 — fail-closed on undecidable gate
        raise McpError(ErrorData(
            code=MCP_TOOL_CONFIG_ERROR_CODE,
            message=(
                f'{tool_name}: recall refused — breach gate could not be '
                f'evaluated ({type(exc).__name__}: {exc!s}). Refusing to '
                f'serve recall while the gate is undecidable.'
            ),
            data={
                'breach_gate_undecidable': True,
                'reason': type(exc).__name__,
            },
        )) from exc


def _dispatch_autonomous_forget_sweep() -> None:
    """Fire a throttled due-forget sweep off the MCP request path.

    Every MCP tool call is an activation opportunity: a forget that came
    due while the daemon was idle (or down) should execute on the next
    daecore activity of any kind. The watermark read + store lock + delete
    must NOT block the recall, so the sweep runs in a daemon thread. The
    helper is throttled (one real check per window per home) and idempotent;
    a concurrent recall and a concurrent sweep serialize on the store lock.
    Wrapped fail-soft so a forget hiccup never disturbs the tool call.
    """
    try:
        import daecore.server as _server
        from daecore.memory.forget import (
            ENTRY_SWEEP_THROTTLE_SECONDS,
            maybe_sweep_due,
        )

        config = _server._get_config()

        def _run() -> None:
            from daecore.daemon.maintenance.quiescence import (
                background_mutation_unit,
            )

            try:
                with background_mutation_unit("due-forget-sweep") as admitted:
                    if not admitted:
                        return
                    # Sweep on the daemon's own store so deletions enqueue their
                    # projection obligations where the drainer reads them. Passed
                    # as a factory: this fires on every tool call, and the store
                    # must not be opened unless a forget is actually due.
                    maybe_sweep_due(
                        config,
                        trigger='autonomous',
                        throttle_seconds=ENTRY_SWEEP_THROTTLE_SECONDS,
                        store_factory=_server._get_memory_store,
                    )
                    _server._notify_projection_drainer()
            except Exception:  # noqa: BLE001 — best-effort background sweep
                pass

        threading.Thread(
            target=_run,
            name='daecore-forget-entry-sweep',
            daemon=True,
        ).start()
    except Exception:  # noqa: BLE001 — never disturb the tool path
        pass


_legacy_backlog_clean_homes: set[str] = set()


def _pending_legacy_entries_cached(home) -> list:
    """Legacy-backlog gate probe with a sticky clean verdict per home.

    The retired write-queue files can only disappear (the one-time
    migration removes them; nothing recreates them), so a home proven
    clean once stays clean for this process — no re-read/re-parse on every
    ``remember``. A home WITH a backlog is never cached: the gate must
    observe the migration clearing it.
    """
    from daecore.store.legacy import pending_legacy_entries

    key = str(home)
    if key in _legacy_backlog_clean_homes:
        return []
    pending = pending_legacy_entries(home)
    if not pending:
        _legacy_backlog_clean_homes.add(key)
    return pending


def run_mcp_tool(
    tool_name: str,
    ctx: Any | None,
    fn: Callable[[], _T],
    *,
    breach_check: bool = False,
) -> _T:
    """Run ``fn`` under the configured native MCP tool deadline."""
    def _run_guarded() -> _T:
        from daecore.operations.contract import Initiator
        from daecore.operations.errors import OperationRefusedError
        from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES
        from daecore.operations.runtime import operation_scope

        operation_type = MCP_ENTRYPOINT_OPERATION_TYPES.get(
            tool_name,
            f'daecore.mcp.unknown.{tool_name}',
        )
        try:
            with operation_scope(operation_type, initiator=Initiator.MCP):
                if tool_name == 'health':
                    return fn()

                from daecore.daemon.maintenance.quiescence import (
                    background_mutation_unit,
                )

                with background_mutation_unit("mcp-tool-execution") as admitted:
                    if not admitted:
                        raise McpError(ErrorData(
                            code=MCP_TOOL_MAINTENANCE_ERROR_CODE,
                            message=(
                                'Daecore content work is paused for '
                                'installation maintenance'
                            ),
                            data={
                                'maintenance_active': True,
                                'retryable': True,
                            },
                        ))
                    _assert_tool_store_unlocked(tool_name)
                    if breach_check:
                        _assert_recall_breach_gate(tool_name)
                    import daecore.server as _server
                    from daecore.storage.fs_safety import (
                        ensure_active_config_filesystems,
                    )

                    config = _server._get_config()
                    ensure_active_config_filesystems(config)
                    if tool_name == 'remember':
                        from pathlib import Path

                        memory_root = getattr(config, 'memory_root', None)
                        if memory_root is not None:
                            pending = _pending_legacy_entries_cached(
                                Path(memory_root).parent,
                            )
                            if pending:
                                raise McpError(ErrorData(
                                    code=MCP_TOOL_MIGRATION_REQUIRED_ERROR_CODE,
                                    message=(
                                        'remember refused: retired acknowledged '
                                        'writes must be absorbed before new writes '
                                        'are accepted'
                                    ),
                                    data={
                                        'migration_required': True,
                                        'pending_legacy_writes': len(pending),
                                        'action_hint': (
                                            'Stop the daemon, run `daecore store '
                                            'encrypt-index` to review, then apply '
                                            'with `--no-dry-run`.'
                                        ),
                                    },
                                ))
                    _dispatch_autonomous_forget_sweep()
                    return fn()
        except OperationRefusedError as exc:
            raise _operation_refusal_error(exc) from exc

    timeout_sec = _resolve_timeout_seconds()
    client_id = _client_id(ctx)
    if timeout_sec <= 0:
        try:
            return _run_guarded()
        except Exception as exc:
            if isinstance(exc, McpError):
                raise
            known_error = _known_tool_error(tool_name, client_id, exc)
            if known_error is not None:
                raise known_error from exc
            raise

    if not _acquire_worker_slot():
        _emit_tool_busy_event(tool_name, client_id)
        raise _busy_error(tool_name, client_id)

    started = time.perf_counter()
    executor = ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix=f'daecore-mcp-{_safe_thread_name(tool_name)}',
    )
    future = executor.submit(_run_guarded)
    try:
        result = future.result(timeout=timeout_sec)
    except FutureTimeout as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000
        hard_exit_after_sec = _resolve_timeout_hard_exit_seconds()
        _emit_tool_timeout_event(
            tool_name,
            client_id,
            timeout_sec,
            elapsed_ms,
            hard_exit_after_sec=hard_exit_after_sec,
        )
        future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        hard_exit_cancel = _schedule_timeout_hard_exit(
            tool_name,
            client_id,
            hard_exit_after_sec,
        )
        _release_slot_when_done(
            future,
            tool_name,
            client_id,
            started,
            hard_exit_cancel=hard_exit_cancel,
        )
        raise _timeout_error(tool_name, client_id, timeout_sec, elapsed_ms) from exc
    except Exception as exc:
        executor.shutdown(wait=False, cancel_futures=True)
        _release_worker_slot()
        if isinstance(exc, McpError):
            raise
        known_error = _known_tool_error(tool_name, client_id, exc)
        if known_error is not None:
            raise known_error from exc
        raise
    except BaseException:
        executor.shutdown(wait=False, cancel_futures=True)
        _release_worker_slot()
        raise

    executor.shutdown(wait=False, cancel_futures=True)
    _release_worker_slot()
    return result


def _operation_refusal_error(exc) -> McpError:
    refusal = exc.refusal
    code = (
        MCP_TOOL_MAINTENANCE_ERROR_CODE
        if refusal.code in {"operation.maintenance_active", "operation.admission_busy"}
        else MCP_TOOL_OPERATION_REFUSED_ERROR_CODE
    )
    return McpError(ErrorData(
        code=code,
        message=refusal.reason,
        data=refusal.as_dict(),
    ))


def _resolve_timeout_seconds() -> float:
    """Resolve timeout with env > config > default precedence."""
    if 'DAECORE_MCP_TOOL_TIMEOUT_SEC' in os.environ:
        try:
            from daecore import envconf

            return max(0.0, float(envconf.get('DAECORE_MCP_TOOL_TIMEOUT_SEC')))
        except Exception:  # noqa: BLE001
            return _DEFAULT_TIMEOUT_SEC

    try:
        import daecore.server as _server

        config = _server._get_config()
        mcp_section = getattr(config, 'mcp', None)
        cfg_timeout = getattr(mcp_section, 'tool_timeout_sec', None)
        if cfg_timeout is not None:
            return max(0.0, float(cfg_timeout))
    except Exception:  # noqa: BLE001
        pass
    return _DEFAULT_TIMEOUT_SEC


def _resolve_timeout_hard_exit_seconds() -> float:
    """Resolve post-timeout daemon hard-exit grace.

    A Python thread cannot be force-cancelled safely. If a native MCP tool
    exceeds its server deadline, the response returns promptly, but the worker
    may keep burning CPU. The daemon therefore gives late finishers a short
    grace period and then lets the OS terminate the process.
    """
    if 'DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC' in os.environ:
        try:
            return max(0.0, float(os.environ['DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC']))
        except Exception:  # noqa: BLE001
            return _DEFAULT_TIMEOUT_HARD_EXIT_SEC
    return _DEFAULT_TIMEOUT_HARD_EXIT_SEC


def _extract_ctx(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any | None:
    if 'ctx' in kwargs:
        return kwargs['ctx']
    for value in reversed(args):
        if hasattr(value, 'session'):
            return value
    return None


def _client_id(ctx: Any | None) -> str:
    runtime = 'unknown'
    session = _PROCESS_SESSION_ID
    if ctx is not None:
        sess = getattr(ctx, 'session', None)
        if sess is not None:
            params = getattr(sess, 'client_params', None)
            info = getattr(params, 'clientInfo', None) if params is not None else None
            name = getattr(info, 'name', None) if info is not None else None
            if name:
                runtime = '-'.join(str(name).lower().split()) or 'unknown'
            existing = getattr(sess, '_daecore_session_id', None)
            if existing is None:
                existing = str(uuid.uuid4())
                try:
                    sess._daecore_session_id = existing
                except Exception:  # noqa: BLE001
                    existing = session
            session = existing
    return f'{runtime}:{session}'


def _acquire_worker_slot() -> bool:
    global _ACTIVE_TIMED_WORKERS
    with _ACTIVE_LOCK:
        if _ACTIVE_TIMED_WORKERS >= _MAX_ACTIVE_TIMED_WORKERS:
            return False
        _ACTIVE_TIMED_WORKERS += 1
        return True


def _release_worker_slot() -> None:
    global _ACTIVE_TIMED_WORKERS
    with _ACTIVE_LOCK:
        _ACTIVE_TIMED_WORKERS = max(0, _ACTIVE_TIMED_WORKERS - 1)


def _release_slot_when_done(
    future: Future,
    tool_name: str,
    client_id: str,
    started: float,
    *,
    hard_exit_cancel: threading.Event | None = None,
) -> None:
    def _wait() -> None:
        try:
            future.result()
        except BaseException:
            pass
        finally:
            if hard_exit_cancel is not None:
                hard_exit_cancel.set()
            elapsed_ms = (time.perf_counter() - started) * 1000
            _release_worker_slot()
            _emit_late_finish_event(tool_name, client_id, elapsed_ms)

    thread = threading.Thread(
        target=_wait,
        name=f'daecore-timeout-release-{_safe_thread_name(tool_name)}',
        daemon=True,
    )
    thread.start()


def _schedule_timeout_hard_exit(
    tool_name: str,
    client_id: str,
    hard_exit_after_sec: float,
) -> threading.Event:
    cancel = threading.Event()

    def _watchdog() -> None:
        if cancel.wait(timeout=hard_exit_after_sec):
            return
        _emit_tool_timeout_hard_exit_event(tool_name, client_id, hard_exit_after_sec)
        _hard_exit(MCP_TOOL_TIMEOUT_HARD_EXIT_CODE)

    threading.Thread(
        target=_watchdog,
        name=f'daecore-timeout-hard-exit-{_safe_thread_name(tool_name)}',
        daemon=True,
    ).start()
    return cancel


def _hard_exit(code: int) -> None:
    os._exit(code)  # noqa: SLF001 - intentional process containment boundary


def _safe_thread_name(tool_name: str) -> str:
    safe = ''.join(ch if ch.isalnum() or ch in {'-', '_'} else '-' for ch in tool_name)
    return safe[:40] or 'tool'


def _timeout_error(
    tool_name: str,
    client_id: str,
    timeout_sec: float,
    elapsed_ms: float,
) -> McpError:
    return McpError(
        ErrorData(
            code=MCP_TOOL_TIMEOUT_ERROR_CODE,
            message='Daecore MCP tool timed out',
            data={
                'tool': tool_name,
                'client_id': client_id,
                'timeout_sec': timeout_sec,
                'duration_ms': round(elapsed_ms, 1),
                'action_hint': (
                    'Retry once. If the timeout repeats, run `daecore doctor --fix` '
                    'or restart the Daecore daemon; inspect ~/.daecore/mcp_events.jsonl '
                    'for mcp_tool_timed_out records.'
                ),
            },
        )
    )


def _busy_error(tool_name: str, client_id: str) -> McpError:
    return McpError(
        ErrorData(
            code=MCP_TOOL_BUSY_ERROR_CODE,
            message='Daecore MCP tool worker pool is saturated',
            data={
                'tool': tool_name,
                'client_id': client_id,
                'active_timed_workers': _MAX_ACTIVE_TIMED_WORKERS,
                'action_hint': (
                    'Previous timed-out tool calls are still running. Restart the '
                    'Daecore daemon if this persists.'
                ),
            },
        )
    )


def _known_tool_error(tool_name: str, client_id: str, exc: Exception) -> McpError | None:
    try:
        from daecore import storage
        from daecore.storage.fs_safety import StoreFsUnsafeError
    except Exception:  # noqa: BLE001
        return None

    if isinstance(exc, StoreFsUnsafeError):
        detail = ' '.join(str(exc).splitlines())
        return McpError(
            ErrorData(
                code=MCP_TOOL_CONFIG_ERROR_CODE,
                message=f'{tool_name}: {detail}',
                data={
                    'tool': tool_name,
                    'client_id': client_id,
                    'error_type': exc.__class__.__name__,
                    'detail': detail,
                    'action_hint': (
                        'Relocate the store with `daecore store relocate '
                        '--to <local path>`, then retry the tool.'
                    ),
                },
            )
        )

    if isinstance(exc, storage.SchemaMismatchError | storage.EmbedderMismatchError):
        _emit_tool_config_error_event(tool_name, client_id, exc)
        return McpError(
            ErrorData(
                code=MCP_TOOL_CONFIG_ERROR_CODE,
                message='Daecore MCP tool cannot use the current index',
                data={
                    'tool': tool_name,
                    'client_id': client_id,
                    'error_type': exc.__class__.__name__,
                    'detail': str(exc),
                    'action_hint': (
                        'Run `daecore refresh` under the active config, or align '
                        'the configured embedder with the existing index.'
                    ),
                },
            )
        )
    return None


def _emit_tool_timeout_event(
    tool_name: str,
    client_id: str,
    timeout_sec: float,
    elapsed_ms: float,
    *,
    hard_exit_after_sec: float,
) -> None:
    try:
        from daecore.observability.event_log import append_mcp_event

        append_mcp_event(
            'mcp_tool_timed_out',
            'error',
            tool=tool_name,
            client_id=client_id,
            timeout_sec=timeout_sec,
            duration_ms=round(elapsed_ms, 1),
            active_timed_workers=_active_worker_count(),
            hard_exit_after_sec=hard_exit_after_sec,
            action_hint=(
                'native MCP tool deadline fired; daemon will hard-exit if the '
                'worker does not finish within the hard-exit grace'
            ),
        )
    except Exception:  # noqa: BLE001
        pass


def _emit_tool_timeout_hard_exit_event(
    tool_name: str,
    client_id: str,
    hard_exit_after_sec: float,
) -> None:
    try:
        from daecore.observability.event_log import append_mcp_event

        append_mcp_event(
            'mcp_tool_timeout_hard_exit',
            'error',
            tool=tool_name,
            client_id=client_id,
            hard_exit_after_sec=hard_exit_after_sec,
            exit_code=MCP_TOOL_TIMEOUT_HARD_EXIT_CODE,
            action_hint='MCP tool worker exceeded hard-exit grace; launcher should respawn daemon',
        )
    except Exception:  # noqa: BLE001
        pass


def _emit_tool_config_error_event(tool_name: str, client_id: str, exc: Exception) -> None:
    try:
        from daecore.observability.event_log import append_mcp_event

        append_mcp_event(
            'mcp_tool_config_error',
            'error',
            tool=tool_name,
            client_id=client_id,
            error_type=exc.__class__.__name__,
            detail=str(exc),
            action_hint='run `daecore refresh` under the active config',
        )
    except Exception:  # noqa: BLE001
        pass


def _emit_tool_busy_event(tool_name: str, client_id: str) -> None:
    try:
        from daecore.observability.event_log import append_mcp_event

        append_mcp_event(
            'mcp_tool_busy',
            'error',
            tool=tool_name,
            client_id=client_id,
            active_timed_workers=_MAX_ACTIVE_TIMED_WORKERS,
            action_hint='restart the daemon; timed-out workers are still running',
        )
    except Exception:  # noqa: BLE001
        pass


def _emit_late_finish_event(tool_name: str, client_id: str, elapsed_ms: float) -> None:
    try:
        from daecore.observability.event_log import append_mcp_event

        append_mcp_event(
            'mcp_tool_late_finished',
            'warn',
            tool=tool_name,
            client_id=client_id,
            duration_ms=round(elapsed_ms, 1),
            action_hint='a tool finished after its native timeout; inspect prior timeout event',
        )
    except Exception:  # noqa: BLE001
        pass


def _active_worker_count() -> int:
    with _ACTIVE_LOCK:
        return _ACTIVE_TIMED_WORKERS


def _reset_tool_runtime_for_tests() -> None:
    global _ACTIVE_TIMED_WORKERS
    with _ACTIVE_LOCK:
        _ACTIVE_TIMED_WORKERS = 0


__all__ = [
    'MCP_TOOL_BUSY_ERROR_CODE',
    'MCP_TOOL_CONFIG_ERROR_CODE',
    'MCP_TOOL_MAINTENANCE_ERROR_CODE',
    'MCP_TOOL_OPERATION_REFUSED_ERROR_CODE',
    'MCP_TOOL_TIMEOUT_HARD_EXIT_CODE',
    'MCP_TOOL_TIMEOUT_ERROR_CODE',
    'mcp_tool_guard',
    'run_mcp_tool',
]
