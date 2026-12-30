"""Manual daecore-mcp command and source entry point.

Managed host registrations run the Rust program directly. This command adds
operator controls and connection history. It validates the chosen endpoint
before passing the original host pipes to the same verified program. Explicit
debug mode runs the MCP server in process.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import uuid
from pathlib import Path


def _find_daecore_root(script: Path) -> Path:
    """Find the nearest parent containing `src/daecore/`."""
    for parent in script.resolve().parents:
        if (parent / "src" / "daecore").is_dir():
            return parent
    raise SystemExit(
        f"mcp_launcher: cannot locate `src/daecore/` upward from "
        f"{script}; is this script being run from a Daecore checkout?"
    )


def _prepend_pythonpath(path: Path) -> None:
    """Make a source checkout importable to this process and spawned daemons."""
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)

    existing = os.environ.get("PYTHONPATH")
    parts = existing.split(os.pathsep) if existing else []
    if path_text not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([path_text, *parts])


def _env_get(name: str):
    """Read a Daecore env var after the package is importable."""
    from daecore import envconf

    return envconf.get(name)


def _launcher_action_hint(host: str, port: int) -> str:
    return (
        "action_hint: run `daecore restart`, then retry the MCP client. "
        f"If {host}:{port} is owned by another local process, stop that process "
        "or set a free [setup.daemon] port in daecore.toml and run `daecore setup`."
    )


def _print_launcher_failure(message: str, host: str, port: int) -> None:
    from daecore.relay_support.diagnostics import stderr_note

    stderr_note(message, bounded=True)
    stderr_note(_launcher_action_hint(host, port), bounded=True)


def _bootstrap_source_checkout(script: Path) -> None:
    """Apply source-checkout path setup for direct-script invocation.

    Configuration is the installation authority's job — the launcher never
    locates or bakes a config path; it only anchors the working directory.
    """
    daecore_root = _find_daecore_root(script)
    _prepend_pythonpath(daecore_root / "src")
    os.chdir(daecore_root)


def _update_in_progress() -> bool:
    """True while `daecore update` holds the update lock with a live pid.

    A host launching a relay mid-update would re-lock the very executables
    the updater must replace (relays respawn within seconds of a sweep —
    observed live), failing the install with EPERM. Hosts get a clean
    refusal instead and reconnect after the update finishes. The relay owns
    the reader and its liveness rule
    (``daecore.relay_support.start_barriers.update_in_progress``);
    the probe deliberately differs from process control's liveness check,
    which grants a Windows ACCESS_DENIED carve-out for daemons a sandboxed
    host cannot inspect — an update-lock holder is always this user's own
    updater.
    """
    from daecore.paths import home
    from daecore.relay_support.start_barriers import update_in_progress

    return update_in_progress(home())


def _render_uninstall_spawn_refusal():
    """Render and return the durable uninstall barrier, when present."""
    from daecore.daemon.spawn_guard import (
        render_daemon_spawn_refusal,
        uninstall_spawn_refusal,
    )

    refusal = uninstall_spawn_refusal()
    if refusal is not None:
        render_daemon_spawn_refusal(refusal, bounded=True)
    return refusal


def _render_maintenance_spawn_refusal():
    """Render and return the durable maintenance barrier, when present."""
    from daecore.daemon.spawn_guard import (
        maintenance_artifact_spawn_refusal,
        render_daemon_spawn_refusal,
    )

    refusal = maintenance_artifact_spawn_refusal()
    if refusal is not None:
        render_daemon_spawn_refusal(refusal, bounded=True)
    return refusal


def _lifecycle_state() -> str:
    """Composed disable-sentinel state for this launcher (user + project)."""
    from daecore.enablement import sentinel_state_any

    try:
        return sentinel_state_any(project_root=Path.cwd())
    except Exception:  # noqa: BLE001 — a probe that cannot run is the same ambiguity
        return 'indeterminate'


def _exit_if_lifecycle_disabled() -> None:
    """Exit cleanly before a disabled (or unreadable) launcher can proxy or spawn."""
    from daecore.relay_support.diagnostics import stderr_note

    state = _lifecycle_state()
    if state == 'enabled':
        return
    from daecore.relay_support.protocol import STAYS_OFF_NOTICE, TURNED_OFF_NOTICE

    stderr_note(f"daecore: {TURNED_OFF_NOTICE if state == 'disabled' else STAYS_OFF_NOTICE}.", bounded=True)
    raise SystemExit(0)


def _run_in_process_stdio() -> None:
    """Serve MCP in-process over stdio for explicit DAECORE_DAEMON_MODE=off."""
    from daecore.server.transport import run_stdio
    run_stdio()


def _route_and_run() -> None:
    """Dispatch by `DAECORE_DAEMON_MODE`. The single decision point.

    auto (default) — probe for a running daemon; spawn one if absent; proxy.
    off            — run in-process over stdio (operator's explicit choice).
    force          — proxy to daemon; fail hard if not reachable.
    """
    from daecore.relay_support.environment import capture_handoffs

    capture_handoffs()
    from daecore.relay_support.diagnostics import stderr_note

    _exit_if_lifecycle_disabled()
    if _update_in_progress():
        if _env_get('DAECORE_DAEMON_MODE').lower() != 'off':
            # The shared relay authenticates every request and can discover a
            # retained read window. Its update guard prevents demand-starting.
            _run_proxy_hard()
            return
        stderr_note(
            "daecore launcher: a daecore update is in progress; "
            "retry after it completes.",
            bounded=True,
        )
        sys.exit(2)

    # A completed full uninstall/purge is durable state, not a transient
    # peer-startup lease. Refuse it before DAECORE_DAEMON_MODE=off can start an
    # in-process server and before any spawn-lock path runs. The lock itself is
    # external, but this ordering also preserves the precise structured reason
    # instead of appending a misleading "failed to bind" error.
    if _render_uninstall_spawn_refusal() is not None:
        sys.exit(2)
    # The relay hand-off above runs no Daecore work; from here this process admits operations.
    from daecore.daemon import operation_hooks

    operation_hooks.install()
    from daecore.daemon.automatic_recovery import (
        attempt_automatic_maintenance_recovery,
    )

    attempt_automatic_maintenance_recovery()
    if _render_maintenance_spawn_refusal() is not None:
        sys.exit(2)

    mode = _env_get('DAECORE_DAEMON_MODE').lower()
    if mode == "off":
        _run_in_process_stdio()
        return

    from daecore.daemon import spawning, trust
    from daecore.relay_support import identity

    try:
        url, host, port, explicit_url = trust.resolve_endpoint()
    except (TypeError, ValueError) as exc:
        stderr_note(f'daecore launcher: the Daecore address setting is invalid ({exc}).', bounded=True)
        sys.exit(2)

    if identity.tcp_alive(host, port):
        if trust.daemon_trusted(host, port, explicit_url=explicit_url):
            _run_proxy_hard(url, host, port, explicit_url=explicit_url)
            return
        if mode == "force":
            _print_launcher_failure(
                f"daecore launcher: the Daecore at {host}:{port} does not match this "
                "launcher's installation; refusing to connect.",
                host,
                port,
            )
            sys.exit(2)

    if mode == "force":
        _print_launcher_failure(
            f"daecore launcher: DAECORE_DAEMON_MODE=force, but Daecore is not running at {host}:{port}.",
            host,
            port,
        )
        sys.exit(2)

    if explicit_url:
        _print_launcher_failure(
            f"daecore launcher: nothing answers at the configured Daecore address "
            f"{host}:{port}; start Daecore there and retry.",
            host,
            port,
        )
        sys.exit(2)

    if not spawning.spawn_and_wait(host, port, explicit_url, recover_untrusted=True):
        _print_launcher_failure(
            f"daecore launcher: Daecore did not become ready at {host}:{port}.",
            host,
            port,
        )
        sys.exit(2)

    _run_proxy_hard(url, host, port, explicit_url=explicit_url)


def _active_maintenance_correlation_id() -> str | None:
    """Return a validated active maintenance identity without mutating it."""
    try:
        from daecore.daemon.maintenance.intent import read_maintenance_intent

        intent = read_maintenance_intent()
    except Exception:  # noqa: BLE001 - corrupt state is not planned downtime
        return None
    return None if intent is None else intent.correlation_id


class _RelayTelemetry:
    """Persisted continuity records for one relay pump lifetime.

    The relay itself never imports daecore, so it only signals ``outage`` /
    ``recovered`` pump facts; this recorder — living on the launcher side,
    where daecore imports are ordinary — turns them into the durable
    ``mcp_connection_*`` and ``mcp_continuity.*`` records that ``daecore
    status`` and the tool-transport health contract read. One connection row
    spans the whole pump (the transport is a POST per frame, so the host
    session is the only meaningful connection unit). Every write is
    best-effort: telemetry must never take down the transport.
    """

    def __init__(self, url: str) -> None:
        self._url = url
        self._connection_id = str(uuid.uuid4())
        self._started = time.perf_counter()
        self._continuity_id: str | None = None
        self._maintenance_id: str | None = None
        self._closed = False

    def opened(self) -> None:
        try:
            from daecore.observability.mcp_connections import record_connection_opened

            record_connection_opened(
                self._connection_id, url=self._url, launcher_pid=os.getpid(),
            )
        except Exception:  # noqa: BLE001 - launcher telemetry is best-effort
            pass

    def __call__(self, event: str, **fields) -> None:
        """Record a change the connection program reported."""
        if event == 'outage':
            self._record_outage(fields.get('reason') or 'daemon unreachable')
        elif event == 'recovered':
            self._record_recovered()


    def closed(self, *, reason: str, level: str, error: str | None = None) -> None:
        """Record the pump's end: continuity fact first, then the close row.

        A clean stdio close is the host detaching; anything else is an
        unhealed interruption and keeps (or opens) the outage/planned episode
        so a restart of the relay can correlate its recovery.
        """
        if self._closed:
            return
        self._closed = True
        if reason == 'stdio_closed':
            self._record_continuity('detached', correlation_id=self._continuity_id)
            self._continuity_id = None
            self._maintenance_id = None
        else:
            self._record_outage(reason)
        try:
            from daecore.observability.mcp_connections import record_connection_closed

            record_connection_closed(
                self._connection_id,
                reason=reason,
                level=level,
                error=error,
                duration_ms=(time.perf_counter() - self._started) * 1000,
            )
        except Exception:  # noqa: BLE001 - launcher telemetry is best-effort
            pass

    def _record_outage(self, reason: str) -> None:
        if self._continuity_id is None:
            self._continuity_id = str(uuid.uuid4())
            self._maintenance_id = _active_maintenance_correlation_id()
        kind = 'planned' if self._maintenance_id is not None else 'outage'
        self._record_continuity(
            kind,
            correlation_id=self._continuity_id,
            maintenance_correlation_id=self._maintenance_id,
            reason=reason,
        )

    def _record_recovered(self) -> None:
        if self._continuity_id is None:
            return
        self._record_continuity('recovered', correlation_id=self._continuity_id)
        self._continuity_id = None
        self._maintenance_id = None

    @staticmethod
    def _record_continuity(
        kind: str,
        *,
        correlation_id: str | None = None,
        maintenance_correlation_id: str | None = None,
        reason: str | None = None,
    ) -> None:
        try:
            from daecore.observability.mcp_connections import (
                ContinuityKind,
                record_continuity_event,
            )

            record_continuity_event(
                ContinuityKind(kind),
                correlation_id=correlation_id,
                maintenance_correlation_id=maintenance_correlation_id,
                reason=reason,
            )
        except Exception:  # noqa: BLE001 - launcher telemetry is best-effort
            pass


def start_parent_watchdog() -> None:
    """A host can die while another process still holds its input pipe open.

    Watch the manual command's parent. Rust watches this process in turn.
    """
    from daecore.relay_support import diagnostics

    try:
        ppid = os.getppid()
    except OSError:
        return
    if ppid <= 0:
        return
    if os.name == "nt":
        import ctypes

        synchronize = 0x00100000  # SYNCHRONIZE
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(synchronize, False, ppid)
        if not handle:
            return

        def _wait_for_parent() -> None:
            infinite = 0xFFFFFFFF
            kernel32.WaitForSingleObject(handle, infinite)
            diagnostics.stderr_note("daecore relay: host process exited; shutting down.", bounded=True)
            os._exit(0)
    else:
        def _wait_for_parent() -> None:
            while True:
                try:
                    if os.getppid() != ppid:
                        break
                except OSError:
                    break
                time.sleep(5.0)
            diagnostics.stderr_note("daecore relay: host process exited; shutting down.", bounded=True)
            os._exit(0)

    watchdog = threading.Thread(
        target=_wait_for_parent, name="daecore-relay-parent-watchdog",
        daemon=True,
    )
    try:
        watchdog.start()
    except RuntimeError:
        # This is a second lifetime signal. Stdio EOF remains authoritative,
        # so thread exhaustion degrades orphan detection rather than killing
        # the MCP transport before it can initialize.
        return


def _run_connection(*, url, host, port, explicit_url, observer) -> None:
    """Only the compiled program reads MCP traffic. Its stderr carries bounded diagnostics."""
    import subprocess

    from daecore.daemon import runtime
    from daecore.relay_support import diagnostics, environment, protocol
    from daecore.runtime_use import runtime_popen
    from daecore.subprocesses import no_window_kwargs

    selected = runtime.selected_native_relay()
    if selected is None:
        raise RuntimeError('No verified connection program. Run daecore update and retry.')
    command = list(selected.command)
    env = environment.child_environment()
    if url is not None:
        # Give a cold start the settings file's port without marking an
        # inferred local service as an explicit endpoint. If the helper
        # resolves a different endpoint it must refuse before connecting.
        if not explicit_url:
            env['DAECORE_DAEMON_PORT'] = str(port)
        command.extend(('--console', protocol.endpoint_digest(url, host, port, explicit_url)))

    start_parent_watchdog()
    with runtime_popen(command, env=env, stderr=subprocess.PIPE, **no_window_kwargs()) as process:
        try:
            for raw in iter(lambda: process.stderr.readline(16384), b''):
                note = raw.rstrip(b'\r\n')
                if observer is not None and note in (b'daecore.console:outage', b'daecore.console:recovered'):
                    try:
                        observer(note.split(b':')[1].decode('ascii'))
                    except Exception:  # noqa: BLE001 - optional telemetry cannot interrupt an agent session
                        pass
                else:
                    diagnostics.stderr_note(note.decode('utf-8', 'replace'), bounded=True)
            if process.wait() != 0:
                raise RuntimeError('the connection program stopped. Run daecore doctor.')
        finally:
            if process.poll() is None:
                process.kill()


def _run_proxy_hard(
    url: str | None = None,
    host: str | None = None,
    port: int | None = None,
    *,
    explicit_url: bool = False,
) -> None:
    """During an update let the program discover the retained read window itself."""
    from daecore import exception_text
    from daecore.relay_support.diagnostics import stderr_note

    telemetry = _RelayTelemetry(url) if url is not None else None
    try:
        if telemetry:
            telemetry.opened()
        _run_connection(url=url, host=host, port=port, explicit_url=explicit_url, observer=telemetry)
    except Exception as exc:  # noqa: BLE001 - fail closed and report the launch failure to the operator
        reason = exception_text.reason(exc)
        if telemetry:
            telemetry.closed(reason='proxy_failed', level='error', error=reason)
        target = f' to {url}' if url else ''
        stderr_note(f"daecore launcher: connection{target} failed ({reason}).", bounded=True)
        sys.exit(2)
    if telemetry:
        telemetry.closed(reason='stdio_closed', level='info')


def main() -> None:
    """Console-script entry point for `daecore-mcp`.

    Configuration resolves through the installation authority, so no
    config discovery happens here; dispatch is by `DAECORE_DAEMON_MODE`
    (auto / off / force).
    """
    _route_and_run()


def run_source_entrypoint(script: Path) -> None:
    """Run an explicitly selected source-checkout script."""
    _bootstrap_source_checkout(script)
    _route_and_run()


if __name__ == "__main__":
    if __package__:
        main()
    else:
        run_source_entrypoint(Path(__file__))
