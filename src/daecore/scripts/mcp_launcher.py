"""MCP launcher for a Daecore source checkout.

MCP configs call this script through any suitable Python executable
instead of depending on a generated virtualenv console script.

Path resolution:
  - Wheel-shipped console script: `daecore-mcp` selects the current runtime
    through `_daecore_entry`, then calls this module's `main`.
  - Source checkout: `<repo>/src/daecore/scripts/mcp_launcher.py` or
    the repo-root convenience copy `<repo>/scripts/mcp_launcher.py`
    may be invoked directly with any Python interpreter.

Strategy: anchor on the checkout directory that contains the `src/daecore/`
package. The package import path and chdir target both follow from it, so the
launcher works regardless of checkout depth. Runtime configuration resolves
independently from `<home>/daecore.toml`.

The launcher is an adapter: it keeps the entry point, the lifecycle and
update refusals, routing, the in-process debug mode, the relay hand-off, and
continuity telemetry. Daemon liveness, identity, replacement, and spawn are
owned by ``daecore.daemon.process_control`` and called through its interface.

Daemon-or-stdio routing
-----------------------

  auto (default)    — Probe for a Daecore HTTP daemon on the configured
                      address. If alive, run as a stdio↔HTTP proxy
                      forwarding MCP JSON-RPC. If absent, detach-spawn
                      `daecore serve`, wait for it to bind, then proxy.
                      The daemon stays alive while connected host sessions
                      hold renewable attachments, then stops after the final
                      detach grace unless configured to remain resident. This
                      collapses per-call cold starts to a TCP handshake.
  off               — Skip daemon entirely; run `run_stdio()` in this
                      process. Identical to the pre-daemon behaviour
                      and the right choice when a debugger needs the
                      server in the same process.
  force             — Assume daemon is up; proxy directly. Fail if not.
                      Use when a system service supervises the daemon
                      and silent respawns would mask the supervision
                      problem.

Env contract:

  DAECORE_DAEMON_MODE        auto | off | force   (default: auto)
  DAECORE_DAEMON_URL         override daemon URL (default: from pidfile)
  DAECORE_DAEMON_PORT        port hint when no pidfile yet (default: 7424)
  DAECORE_SPAWN_TIMEOUT      seconds to wait for spawn (default: 60)
  DAECORE_HOME               override pidfile dir (default: ~/.daecore)
"""
from __future__ import annotations

import os
import sys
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
        "or set DAECORE_DAEMON_PORT to a free localhost port."
    )


def _print_launcher_failure(message: str, host: str, port: int) -> None:
    print(message, file=sys.stderr)
    print(_launcher_action_hint(host, port), file=sys.stderr)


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
    the reader and its liveness rule (``daecore.relay.update_in_progress``);
    the probe deliberately differs from process control's liveness check,
    which grants a Windows ACCESS_DENIED carve-out for daemons a sandboxed
    host cannot inspect — an update-lock holder is always this user's own
    updater.
    """
    from daecore.paths import home
    from daecore.relay import update_in_progress

    return update_in_progress(home())


def _render_uninstall_spawn_refusal():
    """Render and return the durable uninstall barrier, when present."""
    from daecore.daemon.spawn_guard import (
        render_daemon_spawn_refusal,
        uninstall_spawn_refusal,
    )

    refusal = uninstall_spawn_refusal()
    if refusal is not None:
        render_daemon_spawn_refusal(refusal)
    return refusal


def _render_maintenance_spawn_refusal():
    """Render and return the durable maintenance barrier, when present."""
    from daecore.daemon.spawn_guard import (
        maintenance_artifact_spawn_refusal,
        render_daemon_spawn_refusal,
    )

    refusal = maintenance_artifact_spawn_refusal()
    if refusal is not None:
        render_daemon_spawn_refusal(refusal)
    return refusal


def _lifecycle_state() -> str:
    """Composed disable-sentinel state for this launcher (user + project)."""
    from daecore.sentinel.lifecycle import sentinel_state_any

    try:
        return sentinel_state_any(project_root=Path.cwd())
    except Exception:  # noqa: BLE001 — a probe that cannot run is the same ambiguity
        return 'indeterminate'


def _exit_if_lifecycle_disabled() -> None:
    """Exit cleanly before a disabled (or unreadable) launcher can proxy or spawn."""
    state = _lifecycle_state()
    if state == 'enabled':
        return
    print(
        'daecore: disabled by lifecycle sentinel — '
        'run `daecore enable` to restore. (See `daecore status`.)'
        if state == 'disabled'
        else 'daecore: the disable sentinel could not be read — failing '
        'closed; run `daecore status` and check permissions under the '
        'Daecore home directory.',
        file=sys.stderr,
    )
    raise SystemExit(0)


def _run_in_process_stdio() -> None:
    """Serve MCP in-process over stdio for explicit DAECORE_DAEMON_MODE=off."""
    from daecore.server import run_stdio
    run_stdio()


def _route_and_run() -> None:
    """Dispatch by `DAECORE_DAEMON_MODE`. The single decision point.

    auto (default) — probe for a running daemon; spawn one if absent; proxy.
    off            — run in-process over stdio (operator's explicit choice).
    force          — proxy to daemon; fail hard if not reachable.
    """
    _exit_if_lifecycle_disabled()
    if _update_in_progress():
        print(
            "daecore launcher: a daecore update is in progress; "
            "retry after it completes.",
            file=sys.stderr,
        )
        sys.exit(2)

    # A completed full uninstall/purge is durable state, not a transient
    # peer-startup lease. Refuse it before DAECORE_DAEMON_MODE=off can start an
    # in-process server and before any spawn-lock path runs. The lock itself is
    # external, but this ordering also preserves the precise structured reason
    # instead of appending a misleading "failed to bind" error.
    if _render_uninstall_spawn_refusal() is not None:
        sys.exit(2)
    from daecore.daemon.maintenance.automatic import (
        attempt_automatic_maintenance_recovery,
    )

    attempt_automatic_maintenance_recovery()
    if _render_maintenance_spawn_refusal() is not None:
        sys.exit(2)

    mode = _env_get('DAECORE_DAEMON_MODE').lower()
    if mode == "off":
        _run_in_process_stdio()
        return

    from daecore import relay
    from daecore.daemon import process_control as control

    try:
        url, host, port, explicit_url = control.resolve_endpoint()
    except (TypeError, ValueError) as exc:
        print(f'daecore launcher: invalid daemon endpoint ({exc}).', file=sys.stderr)
        sys.exit(2)

    if relay.tcp_alive(host, port):
        if control.daemon_trusted(host, port, explicit_url=explicit_url):
            _run_proxy_hard(url, host, port, explicit_url=explicit_url)
            return
        if mode == "force":
            _print_launcher_failure(
                f"daecore launcher: daemon at {host}:{port} is alive but does not "
                f"match the current launcher environment; refusing to proxy.",
                host,
                port,
            )
            sys.exit(2)
        if not control.recover_untrusted_daemon(host, port):
            _print_launcher_failure(
                f"daecore launcher: daemon at {host}:{port} is alive but does not "
                f"match the current launcher environment or health contract and "
                f"could not be replaced automatically.",
                host,
                port,
            )
            sys.exit(2)

    if mode == "force":
        _print_launcher_failure(
            f"daecore launcher: DAECORE_DAEMON_MODE=force but no daemon at {host}:{port}.",
            host,
            port,
        )
        sys.exit(2)

    if explicit_url:
        _print_launcher_failure(
            f"daecore launcher: explicit daemon endpoint {host}:{port} is "
            "unavailable; start that endpoint and retry.",
            host,
            port,
        )
        sys.exit(2)

    with control.spawn_lock(timeout_sec=5.0) as held:
        if not held:
            if not control.wait_for_daemon(
                host,
                port,
                timeout_sec=control.peer_spawn_wait_timeout(),
                explicit_url=explicit_url,
            ):
                _print_launcher_failure(
                    "daecore launcher: spawn lock unavailable and no peer daemon became "
                    "ready; refusing in-process fallback.",
                    host,
                    port,
                )
                sys.exit(2)
        elif relay.tcp_alive(host, port):
            if not control.daemon_trusted(host, port, explicit_url=explicit_url):
                _print_launcher_failure(
                    f"daecore launcher: daemon at {host}:{port} is still alive "
                    f"but untrusted after recovery.",
                    host,
                    port,
                )
                sys.exit(2)
        elif not control.spawn_and_wait(host, port, explicit_url):
            _print_launcher_failure(
                f"daecore launcher: daemon failed to bind {host}:{port} after "
                f"retries.",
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
        except Exception:  # noqa: BLE001 untriaged
            pass

    def __call__(self, event: str, **fields) -> None:
        """Relay observer entry point (see ``relay.run_relay``)."""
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
        except Exception:  # noqa: BLE001 untriaged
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
        except Exception:  # noqa: BLE001 untriaged
            pass


def _run_proxy_hard(
    url: str,
    host: str,
    port: int,
    *,
    explicit_url: bool = False,
) -> None:
    """Run the native-free relay protocol over this process's stdio.

    One transport implementation serves both the stable relay copy and this
    console entry point: the launcher keeps its richer pre-attach discipline
    (trust checks, replacement, spawn lock) and the persisted continuity
    telemetry, then hands the pump to the relay protocol, which owns
    reconnection, daemon recovery, and the at-most-once ``tools/call``
    contract. Hard errors replace silent in-process fallback so orphaned
    in-process daecore instances cannot accumulate.
    """
    from daecore import relay
    from daecore.daemon import process_control as control

    spawn_timeout = control.peer_spawn_wait_timeout()
    telemetry = _RelayTelemetry(url)

    try:
        relay._force_utf8_stdio()
        relay._start_parent_watchdog()
        relay.start_readiness_reporter(
            host, port, spawn_timeout, label='daecore launcher',
        )
        telemetry.opened()
        relay.run_relay(
            url=url, host=host, port=port, spawn_timeout=spawn_timeout,
            observer=telemetry, hold_conversation=True,
            allow_spawn=not explicit_url, explicit=explicit_url,
        )
    except Exception as exc:  # noqa: BLE001 untriaged
        telemetry.closed(
            reason='proxy_failed',
            level='error',
            error=f"{exc.__class__.__name__}: {exc}",
        )
        print(
            f"daecore launcher: relay to {url} failed ({exc.__class__.__name__}: {exc}).",
            file=sys.stderr,
        )
        sys.exit(2)
    telemetry.closed(reason='stdio_closed', level='info')


def main() -> None:
    """Console-script entry point for `daecore-mcp`.

    Configuration resolves through the installation authority, so no
    config discovery happens here; dispatch is by `DAECORE_DAEMON_MODE`
    (auto / off / force).
    """
    _route_and_run()


def _run_module_or_source_script(script: Path) -> None:
    """Dispatch `python -m ...` as installed module, source paths as checkout."""
    try:
        _find_daecore_root(script)
    except SystemExit:
        main()
        return
    _bootstrap_source_checkout(script)
    _route_and_run()


def run_source_entrypoint(script: Path) -> None:
    """Run a thin source-checkout entry point through the shared dispatcher."""
    _run_module_or_source_script(script)


if __name__ == "__main__":
    _run_module_or_source_script(Path(__file__))
