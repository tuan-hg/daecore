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

from daecore import term
from daecore.cli import exit_codes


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

    url, host, port, explicit_url = _resolve_daemon_url()
    old_health = _read_daemon_health(host, port)

    term.header('daecore restart', f'{host}:{port}', stream=sys.stdout)
    term.step('info', 'running', detail=_fingerprint_tag(old_health), stream=sys.stdout)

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
            return exit_codes.FAILED
        with term.task('drain and stop daemon', stream=sys.stdout) as step:
            if claims_daecore:
                _request_daemon_replace(host, port)
            pid = _pidfile_daemon_pid(host, port)
            if pid is None:
                _note = (
                    '    no live pidfile claims this port — if the wait below '
                    'fails, another process owns it'
                )
                print(term.style(_note, 'dim', stream=sys.stdout), flush=True)
            if pid is not None and not _terminate_pid(pid):
                step.stop('fail', detail='did not terminate')
                print(f'ERROR: daemon pid {pid} did not terminate.', file=sys.stderr)
                return exit_codes.FAILED
            if not _wait_for_tcp_down(host, port):
                step.stop('fail', detail='port still bound')
                print(
                    f'ERROR: {host}:{port} still bound after termination; '
                    f'another process may own the port.',
                    file=sys.stderr,
                )
                return exit_codes.FAILED
            try:
                _pidfile_path().unlink(missing_ok=True)
            except OSError:
                pass
            step.stop('ok')
    else:
        # Not wrapped in `with`: render the skip line directly rather than
        # entering a live task just to skip it.
        term.step('skip', 'drain and stop daemon', detail='not running',
                  stream=sys.stdout)

    with term.task('spawn daemon', stream=sys.stdout) as step:
        if not _spawn_and_wait_with_backoff(host, port, explicit_url):
            step.stop('fail', detail='never became healthy')
            print(
                f'ERROR: a fresh daemon never became healthy on {host}:{port}.',
                file=sys.stderr,
            )
            return exit_codes.FAILED
        step.stop('ok')

    new_health = _read_daemon_health(host, port)
    elapsed = time.monotonic() - t_start
    term.summary('restart complete', elapsed=f'in {elapsed:.1f}s', stream=sys.stdout)
    term.step('info', 'was', detail=_fingerprint_tag(old_health), stream=sys.stdout)
    term.step('ok', 'now', detail=_fingerprint_tag(new_health), stream=sys.stdout)
    _reattach_note = (
        '  connected hosts reattach through their relay on the next tool call.'
    )
    print(term.style(_reattach_note, 'dim', stream=sys.stdout))
    return exit_codes.OK


__all__ = ['cmd_restart']
