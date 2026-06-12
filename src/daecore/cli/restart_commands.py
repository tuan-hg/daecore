"""`daecore restart` — swap the daemon in place; connected hosts stay attached.

Host MCP sessions terminate at the relay (the stdio<->HTTP proxy), never at
the daemon itself, so replacing the daemon does not invalidate any host
connection. Relays running the reconnect loop ride the swap and the next
tool call lands on the fresh daemon — no `/mcp` reconnect, no host restart.

The verb composes the launcher's own lifecycle primitives (graceful drain
request, pidfile-proven termination, spawn-with-backoff, fingerprint-validated
health) so restart can never drift from what the launcher itself trusts when
it decides whether a daemon is healthy.
"""
from __future__ import annotations

import sys

from daecore.cli.update_commands import (
    _BOLD,
    _CYAN,
    _DIM,
    _GREEN,
    _Step,
    _c,
    _enable_windows_vt,
)


def _fingerprint_tag(payload: dict | None) -> str:
    if not isinstance(payload, dict):
        return 'unreachable'
    fingerprint = payload.get('runtime_fingerprint')
    version = payload.get('version')
    tag = str(fingerprint)[:8] if fingerprint else 'unknown'
    return f'{tag} (v{version})' if version else tag


def cmd_restart(args) -> int:
    """Drain and terminate the running daemon, spawn a fresh one, and verify
    the new runtime fingerprint answers on /health. A daemon that is not
    running is simply started — restart is idempotent toward 'running'."""
    import time

    from daecore.scripts.mcp_launcher import (
        _health_claims_daecore,
        _pidfile_claims_daemon,
        _pidfile_daemon_pid,
        _pidfile_path,
        _read_daemon_health,
        _request_daemon_replace,
        _resolve_daemon_url,
        _spawn_and_wait_with_backoff,
        _tcp_alive,
        _terminate_pid,
        _wait_for_tcp_down,
    )

    _enable_windows_vt()
    url, host, port, explicit_url = _resolve_daemon_url()
    old_health = _read_daemon_health(host, port)

    print()
    print(f'{_c(_CYAN + _BOLD, "◆ daecore restart")} {_c(_DIM, f"{host}:{port}")}')
    print(f'  {_c(_DIM, "running".ljust(14))} {_fingerprint_tag(old_health)}')
    print()

    t_start = time.monotonic()

    if _tcp_alive(host, port):
        # Termination needs PROOF the port is ours: either the health
        # endpoint answers as Daecore, or the pidfile passes the launcher's
        # full identity check (interpreter, config, runtime fingerprint).
        # A bare host/port pidfile match is not proof — a stale file plus a
        # recycled PID would have restart killing an unrelated process.
        claims_daecore = _health_claims_daecore(old_health)
        if not claims_daecore and not _pidfile_claims_daemon(host, port):
            print(
                f'ERROR: {host}:{port} is bound, but neither /health nor a '
                f'trusted pidfile proves it is a daecore daemon — refusing to '
                f'terminate. Stop that process manually, or point '
                f'DAECORE_DAEMON_PORT at a free port.',
                file=sys.stderr,
            )
            return 1
        with _Step('drain and stop daemon') as step:
            if claims_daecore:
                _request_daemon_replace(host, port)
            pid = _pidfile_daemon_pid(host, port)
            if pid is None:
                print(_c(
                    _DIM,
                    '    no live pidfile claims this port — if the wait below '
                    'fails, another process owns it',
                ), flush=True)
            if pid is not None and not _terminate_pid(pid):
                print(f'ERROR: daemon pid {pid} did not terminate.', file=sys.stderr)
                return 1
            if not _wait_for_tcp_down(host, port):
                print(
                    f'ERROR: {host}:{port} still bound after termination; '
                    f'another process may own the port.',
                    file=sys.stderr,
                )
                return 1
            try:
                _pidfile_path().unlink(missing_ok=True)
            except OSError:
                pass
            step.done()
    else:
        _Step('drain and stop daemon').skip('not running')

    with _Step('spawn daemon') as step:
        if not _spawn_and_wait_with_backoff(host, port, explicit_url):
            print(
                f'ERROR: a fresh daemon never became healthy on {host}:{port}.',
                file=sys.stderr,
            )
            return 1
        step.done()

    new_health = _read_daemon_health(host, port)
    elapsed = time.monotonic() - t_start
    print()
    print(f'{_c(_GREEN + _BOLD, "✔ restart complete")} {_c(_DIM, f"in {elapsed:.1f}s")}')
    print(f'  {_c(_DIM, "was".ljust(14))} {_fingerprint_tag(old_health)}')
    print(f'  {_c(_DIM, "now".ljust(14))} {_fingerprint_tag(new_health)}')
    print(_c(
        _DIM,
        '  connected hosts reattach through their relay on the next tool call.',
    ))
    return 0


__all__ = ['cmd_restart']
