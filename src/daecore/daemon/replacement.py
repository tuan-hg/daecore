"""Asking a daemon proven to be this installation's to leave, and stopping it when it does not.

``POST /admin/replace`` sits behind the authentication gate, and a strictly newer daemon refuses with 409 before
any drain. ``daecore restart``, lifecycle enable and disable, relocation, activation and the maintenance fence all
stop the daemon here.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Literal

from daecore.daemon import admin_request, trust
from daecore.relay_support import identity, processes
from daecore.relay_support.diagnostics import stderr_note

# Replacement waits for accepted calls within the daemon's 30 s force-close
# budget. A caller must allow that whole interval before termination.
REPLACE_REQUEST_TIMEOUT_SEC = 35.0
# A daemon asked to exit can spend its 30 s quiescence budget on background
# work before it closes, so the caller waits that long before any signal.
EXIT_REQUEST_GRACE_SEC = 35.0


def request_replacement(
    host: str,
    port: int,
    *,
    expected_pid: int,
    target_version: str | None = None,
    timeout: float = REPLACE_REQUEST_TIMEOUT_SEC,
    explain: Callable[[str], None] | None = None,
) -> Literal["accepted", "refused", "unavailable", "unproven"]:
    """Ask a live Daecore daemon to enter its replacement drain state.

    ``target_version`` is the validated identity of the runtime that will
    replace the daemon; the daemon compares it against its own active version
    and refuses a strictly older candidate before any drain begins. The
    identity is evidence the daemon verifies, never authority to select a
    runtime. Passing ``None`` sends a plain drain request with no candidate
    claim — the shape a transaction restoration or lifecycle shutdown uses,
    because neither replaces the daemon with a candidate it advertises.

    ``expected_pid`` binds the secret proof to the process the caller will
    stop. Returns ``'unproven'`` when that process cannot be authenticated,
    ``'accepted'`` when it acknowledged the drain, ``'refused'`` when it
    rejected the candidate as a downgrade, and ``'unavailable'`` when the
    authenticated request could not be delivered or answered. Neither
    ``'unproven'`` nor ``'refused'`` permits the caller to terminate it.
    ``explain`` receives the reason for ``'unproven'``, for a log.
    """
    from daecore.daemon.identity import REPLACEMENT_REQUEST_SCHEMA

    payload: dict = {"schema": REPLACEMENT_REQUEST_SCHEMA}
    if target_version:
        payload["target_version"] = target_version
    outcome = _ask(host, port, "/admin/replace", payload, expected_pid=expected_pid, timeout=timeout, explain=explain)
    return "unavailable" if outcome == "unanswered" else outcome


def request_exit(
    host: str, port: int, *, expected_pid: int, timeout: float = trust.IDENTITY_PROOF_TIMEOUT_SEC,
) -> Literal["accepted", "unanswered", "unavailable", "unproven"]:
    """Ask the daemon whose drain the caller holds to finish its own shutdown.

    The daemon exits from inside, after its ordinary quiescence and cleanup, so
    no signal is needed. ``'unavailable'`` means it answered without accepting,
    including a daemon without the route; ``'unanswered'`` means no reply came,
    so it may have received the request and be exiting.
    """
    outcome = _ask(host, port, "/admin/exit", {}, expected_pid=expected_pid, timeout=timeout)
    return "unavailable" if outcome == "refused" else outcome


def _ask(
    host: str, port: int, route: str, payload: dict, *, expected_pid: int, timeout: float,
    explain: Callable[[str], None] | None = None,
) -> Literal["accepted", "refused", "unanswered", "unavailable", "unproven"]:
    """Send one admin request to the process the caller will stop, and name what came of it."""
    reply = admin_request.send(host, port, route, payload, expected_pid=expected_pid, timeout=timeout)
    if reply.unproven:
        if explain is not None:
            explain(reply.unproven)
        return "unproven"
    if reply.status is None:
        return "unanswered"
    if reply.status == 409:
        return "refused"
    return "accepted" if reply.succeeded else "unavailable"


def stop_drained_daemon(host: str, port: int, pid: int, start: str | None) -> bool:
    """Stop the daemon whose drain the caller holds; True once its process is gone.

    It is first asked to exit on its own, which needs no signal. Only a process
    still running after that grace is signalled: through a pin on Windows and
    Linux, and after a fresh check of its start on macOS, which has no pin.
    A request left without a reply gets the same grace, since the daemon may
    have received it; one the daemon declined is signalled at once.
    """
    if (request_exit(host, port, expected_pid=pid) in {"accepted", "unanswered"}
            and processes.wait_for_process_exit(pid, EXIT_REQUEST_GRACE_SEC)):
        return True
    return terminate(pid, start)


def terminate(pid: int, start: str | None) -> bool:
    """Stop the daemon process whose identity the caller proved; True once it is gone.

    ``start`` is the start token that process published in its pidfile (see
    :func:`published_start_token`). Only the process it names is signalled; a
    PID that now names another process means the daemon has already exited.
    Without a token nothing proves which process the PID names, so its exit is
    only awaited.
    """
    if not processes.valid_process_start_token(start):
        return processes.wait_for_process_exit(pid)
    return processes.stop_process(pid, start, timeout=3.0)


def wait_for_endpoint_down(host: str, port: int, timeout_sec: float = 10.0) -> bool:
    """Poll until the daemon port is no longer accepting TCP connections."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if not identity.tcp_alive(host, port, timeout=0.5):
            return True
        time.sleep(0.1)
    return not identity.tcp_alive(host, port, timeout=0.5)


def recover_untrusted_daemon(host: str, port: int) -> bool:
    """Replace a live Daecore daemon that fails trust or health checks.

    Auto mode is shared by Codex, Claude Code and other MCP clients.
    A daemon from a different interpreter/config must not brick every client
    on the shared port; but this owner also must not touch arbitrary
    localhost services. Recovery therefore requires two independent
    observations: the live endpoint identifies itself as Daecore, and the
    local pidfile names that same live PID. The replacement request must also
    authenticate that process through its secret proof. A stale pidfile or
    public health alone never authorizes a signal. A daemon that refuses the
    replacement as a downgrade is left untouched; converging the pointer is
    the update owner's job.
    """
    health = trust.proof_health(host, port)
    if not identity.health_identifies_daecore(health):
        return False

    pid = trust.owned_daemon_pid(host, port, health=health)
    if pid is None:
        return False
    start = trust.published_start_token(pid)

    stderr_note(
        f"daecore: replacing Daecore at {host}:{port} because it "
        "does not match the current launcher environment.",
        bounded=True,
    )
    candidate_version = trust.serving_version()
    if candidate_version is None:
        stderr_note(
            "daecore: replacement refused because the active runtime "
            "version could not be verified; run `daecore update`.",
            bounded=True,
        )
        return False
    reasons: list[str] = []
    drain = request_replacement(
        host, port, expected_pid=pid, target_version=candidate_version, explain=reasons.append,
    )
    if drain == "unproven":
        stderr_note(
            f"daecore: Daecore identity could not be authenticated ({'; '.join(reasons)}); no process "
            "was terminated. Inspect `daecore status` before retrying.",
            bounded=True,
        )
        return False
    if drain == "refused":
        stderr_note(
            "daecore: the running Daecore is newer than the active "
            "runtime; run `daecore update` to bring the runtime up to date.",
            bounded=True,
        )
        return False
    if not stop_drained_daemon(host, port, pid, start):
        return False
    if not wait_for_endpoint_down(host, port):
        return False
    try:
        from daecore.daemon.pidfile import remove_pidfile

        if not remove_pidfile(trust.pidfile_path(), expected_pid=pid):
            return False
    except OSError:
        return False
    return True


__all__ = [
    'EXIT_REQUEST_GRACE_SEC',
    'REPLACE_REQUEST_TIMEOUT_SEC',
    'recover_untrusted_daemon',
    'request_exit',
    'request_replacement',
    'stop_drained_daemon',
    'terminate',
    'wait_for_endpoint_down',
]
