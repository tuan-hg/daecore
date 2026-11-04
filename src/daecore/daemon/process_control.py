"""Daemon process control: liveness, identity, replacement, and spawn.

One owner decides whether the process bound on the daemon endpoint is this
installation's daemon, asks it to drain, terminates it, waits for it to
leave, and spawns a replacement under the spawn lock with backoff. The
``daecore-mcp`` launcher, ``daecore restart``, lifecycle enable/disable,
install readiness, relocation, activation, and the maintenance fence are
adapters over this interface; none of them needs a private name from here.

Wire and persisted facts this module honors: ``<home>/daemon.pid`` through
:mod:`daecore.daemon.pidfile` (states ``running``, ``draining``, the attach
secret), the daemon's ``/health`` document, ``POST /admin/replace`` behind
the authentication gate (a strictly newer daemon refuses with 409 before any
drain), the user-wide ``spawn.lock`` in the lifecycle control namespace,
the shared daemon boot log, and ``runtime/current`` as the interpreter the
next spawn must serve. Transport primitives (TCP probe, health read, health
identity, endpoint ladder) are public helpers of the relay's identity module
and are called through it so one stub covers every caller.
"""
from __future__ import annotations

import contextlib
import math
import os
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, NamedTuple

from daecore import envconf, exception_text
from daecore.paths import home, paths_equal
from daecore.relay_support import (
    identity,
    processes,
    protocol,
    runtime_selection,
    spawn_tracking,
    startup,
    startup_files,
)
from daecore.relay_support.diagnostics import stderr_note
from daecore.relay_support.environment import child_environment

# Replacement waits for accepted calls within the daemon's 30 s force-close
# budget. A caller must allow that whole interval before termination.
REPLACE_REQUEST_TIMEOUT_SEC = 35.0
# A daemon asked to exit can spend its 30 s quiescence budget on background
# work before it closes, so the caller waits that long before any signal.
EXIT_REQUEST_GRACE_SEC = 35.0
# Destructive control proves a daemon's identity before asking it to stop:
# both health observations and the credential challenge get this short budget,
# so a daemon busy with startup work is waited out rather than left unproven.
IDENTITY_PROOF_TIMEOUT_SEC = 5.0

_HEALTH_TIMEOUT_SEC = 2.0


# === Endpoint and pidfile =====================================================


@dataclass
class SpawnBudget:
    """Track an overall launcher-spawn deadline across retry attempts."""

    total_seconds: float = 30.0
    started_at: float = field(default_factory=lambda: time.monotonic())

    @property
    def exceeded(self) -> bool:
        return self.remaining() <= 0.0

    def elapsed(self) -> float:
        return max(0.0, time.monotonic() - self.started_at)

    def remaining(self) -> float:
        return max(0.0, float(self.total_seconds) - self.elapsed())

    def cap_timeout(self, requested_seconds: float) -> float:
        """Return the lower of the per-attempt timeout and remaining budget."""
        return max(0.0, min(float(requested_seconds), self.remaining()))


def budget_exceeded_message(host: str, port: int) -> str:
    return (
        "LAUNCHER_SPAWN_BUDGET_EXCEEDED: Daecore daemon did not become "
        f"healthy at {host}:{port} within the overall launcher spawn budget. "
        "action_hint: pair daemon-kill with /mcp reconnect, then retry the MCP client."
    )



def pidfile_path() -> Path:
    """This installation's ``daemon.pid``."""
    return identity.pidfile_path(home())


def resolve_endpoint() -> tuple[str, str, int, bool]:
    """Return ``(url, host, port, explicit)`` for the daemon to probe or proxy.

    The relay owns the ladder (``DAECORE_DAEMON_URL`` → pidfile →
    ``DAECORE_DAEMON_PORT``); every trust decision here is made on exactly the
    endpoint a relay is later handed. Past the ladder the CLI uses the settings
    file's ``[setup.daemon] port``, the port setup writes into every host.
    """
    return identity.resolve_daemon_url(home(), default_port=_probe_port)


def settings_daemon_port() -> int:
    """The ``[setup.daemon] port`` the settings file names (default 7424)."""
    from daecore.setup.config import load_setup_config

    return load_setup_config().daemon_port


def _probe_port() -> int:
    # No daemon starts from settings that cannot be resolved, and a running one
    # is found through its pidfile first, so probes and repairs such as
    # checkpoint restore look on the default port instead of failing.
    from daecore.config import ConfigError

    try:
        return settings_daemon_port()
    except (ConfigError, OSError):
        return protocol.DEFAULT_DAEMON_PORT


def pidfile_record():
    """Return the classified pidfile record, or None if absent or corrupt.

    Preserve ``kind`` instead of flattening to fields: current records may be
    adopted, while newer records are replacement-only evidence. Losing
    that label would let a future schema silently inherit this runtime's trust.
    Tolerates a partial file because publication is write-then-rename.
    """
    try:
        from daecore.daemon.pidfile import read_pidfile

        return read_pidfile(pidfile_path())
    except (OSError, ValueError, ImportError):
        return None


def daemon_health(
    host: str,
    port: int,
    *,
    secret: str | None = None,
    timeout: float = _HEALTH_TIMEOUT_SEC,
) -> dict | None:
    """Fetch the daemon's ``/health`` document, or None when unavailable.

    Without ``secret`` the daemon serves its public identity tier, which is
    enough for discovery and PID comparison. Destructive control also needs
    the secret proof in :func:`request_replacement`. With the pidfile attach
    secret the relay mints a ticket and the full document is served.
    """
    return identity.read_daemon_health(host, port, timeout=timeout, secret=secret)


def proof_health(host: str, port: int) -> dict | None:
    """``/health`` for an identity proof that may stop the daemon, waiting out a busy one."""
    return identity.await_daemon_health(host, port, timeout=IDENTITY_PROOF_TIMEOUT_SEC, read=daemon_health)


def _env_get(name: str):
    return envconf.get(name)


# === Process liveness =========================================================


def _paths_match(left: str | Path, right: str | Path) -> bool:
    """``paths_equal`` over user-expanded spellings: pidfiles, PYTHONPATH
    entries, and configuration identities may carry ``~``."""
    return paths_equal(Path(left).expanduser(), Path(right).expanduser())


_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_SYNCHRONIZE = 0x00100000
_WAIT_OBJECT_0 = 0x00000000
_WAIT_TIMEOUT = 0x00000102


def _open_windows_process(pid: int, access: int):
    """Best-effort Windows process handle plus the OpenProcess error code.

    ``access`` is the caller's exact right set: a handle used only to read a
    property needs less than one that will be waited on, and each caller keeps
    the narrowest mask that answers its own question.
    """
    if os.name != "nt":
        return None, None
    try:
        import ctypes
    except ImportError:
        return None, None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(access, False, pid)
    if handle:
        return handle, 0
    return None, ctypes.get_last_error()


def _windows_process_handle(pid: int):
    """Query-only Windows process handle for executable lookup."""
    handle, _error = _open_windows_process(pid, _PROCESS_QUERY_LIMITED_INFORMATION)
    return handle


def _windows_liveness_handle_with_error(pid: int):
    """Waitable Windows process handle plus the OpenProcess error code.

    SYNCHRONIZE rides along with the query right because deciding liveness
    requires waiting on the process object, not merely opening it.
    """
    return _open_windows_process(
        pid, _PROCESS_QUERY_LIMITED_INFORMATION | _SYNCHRONIZE
    )


def _close_windows_handle(handle) -> None:
    if os.name == "nt" and handle:
        import ctypes
        ctypes.windll.kernel32.CloseHandle(handle)


def _windows_process_object_exited(handle) -> bool | None:
    """Whether a waitable process handle is signaled (the process exited).

    Returns None when the wait itself could not decide, which the caller must
    treat as unknown rather than as either verdict.
    """
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    result = kernel32.WaitForSingleObject(handle, 0)
    if result == _WAIT_OBJECT_0:
        return True
    if result == _WAIT_TIMEOUT:
        return False
    return None


# The kernel's process table, shared by the two readers below.
_PROCESS_TABLE = Path("/proc")


def process_alive(pid: int) -> bool:
    """Return true when ``pid`` is currently alive without killing it.

    Windows keeps a process object -- and its pid -- valid while any handle to
    it remains open, so ``OpenProcess`` succeeding proves only that the pid is
    still addressable, not that the process still runs. The wait below is what
    separates the two: a signaled process object has already exited.

    POSIX needs the same separation for a different reason: ``os.kill(pid,
    0)`` keeps succeeding for a child that has exited and not yet been
    reaped, so a daemon this process spawned would read as running forever
    once it stopped, and termination would report failure after stopping it.

    Undecidable answers stay on the conservative side and report alive.
    Reporting a live daemon as dead would let a second one spawn past the
    pidfile ownership check; reporting a dead one as alive only costs a wait.
    ``ERROR_ACCESS_DENIED`` means the process exists but a sandboxed client
    cannot inspect it: treated as live so the pidfile interpreter and config
    checks decide whether the daemon is trusted.
    """
    if pid <= 0:
        return False
    if os.name == "nt":
        handle, error = _windows_liveness_handle_with_error(pid)
        if not handle:
            return error == 5
        try:
            exited = _windows_process_object_exited(handle)
        finally:
            _close_windows_handle(handle)
        return exited is not True
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return not _exited_unreaped(pid)


def _exited_unreaped(pid: int) -> bool:
    """Whether the process table reports this pid as exited but not reaped.

    Only a definite answer counts: where the table is unreadable, or an entry
    is not the shape this expects, the conservative answer above stands. A
    platform without this table keeps the previous behaviour, so a caller
    there still waits out its timeout rather than acting on a guess. The name
    in an entry can carry spaces and parentheses of its own, so the state code
    is read from the last closing parenthesis rather than by counting fields.
    """
    try:
        entry = (_PROCESS_TABLE / str(pid) / "stat").read_text(
            encoding="ascii", errors="replace",
        )
    except OSError:
        return False
    # The executable name sits in parentheses and may itself contain spaces
    # and parentheses, so the state code follows the LAST closing one.
    _, closed, rest = entry.rpartition(")")
    fields = rest.split()
    return bool(closed) and bool(fields) and fields[0] == "Z"


def _process_executable(pid: int) -> str | None:
    """Best-effort executable path lookup for the daemon process."""
    if os.name == "nt":
        handle = _windows_process_handle(pid)
        if not handle:
            return None
        try:
            import ctypes
            from ctypes import wintypes

            size = wintypes.DWORD(32768)
            buffer = ctypes.create_unicode_buffer(size.value)
            ok = ctypes.windll.kernel32.QueryFullProcessImageNameW(
                handle,
                0,
                buffer,
                ctypes.byref(size),
            )
            return buffer.value if ok else None
        finally:
            _close_windows_handle(handle)

    proc_exe = _PROCESS_TABLE / str(pid) / "exe"
    try:
        return os.readlink(proc_exe)
    except OSError:
        return None


def wait_for_process_exit(pid: int, timeout_sec: float = 3.0) -> bool:
    """Poll until a process exits."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if not process_alive(pid):
            return True
        time.sleep(0.1)
    return not process_alive(pid)


# === Runtime identity =========================================================


def _selected_runtime_python(selection: runtime_selection.RuntimeSelection | None = None) -> str | None:
    """Return the serving interpreter; committed state without one refuses."""
    from daecore.relay_support.runtime_selection import select_runtime

    if selection is None:
        selection = select_runtime(home())
    target = selection.require_target()
    if target is None:
        return None
    return str(target / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))


def python_environment_matches(claimed: Path, expected: Path, *, paths_match) -> bool:
    """Compare one Python environment under the caller's path-evidence policy.

    Startup compares this process strictly. Process control separately selects
    the installed runtime. Only the Windows console/GUI alias rule is shared.
    """
    import os

    if paths_match(claimed, expected):
        return True
    if os.name != 'nt':
        return False
    python_bins = {'python.exe', 'pythonw.exe'}
    if not {claimed.name.lower(), expected.name.lower()} <= python_bins:
        return False
    return paths_match(claimed.parent, expected.parent)


def _same_python_environment(executable: str) -> bool:
    """Return true when a daemon Python belongs to the expected runtime.

    When an update flips ``runtime/current`` to a side-by-side venv, that
    runtime becomes the expected daemon owner. Falling back to this process's
    own interpreter in that state would keep an old daemon trusted forever.
    """
    daemon_python = Path(executable)
    try:
        expected_runtime_python = _selected_runtime_python()
    except runtime_selection.DaemonRuntimeError:
        return False
    expected_python = (
        Path(expected_runtime_python)
        if expected_runtime_python is not None
        else Path(sys.executable)
    )
    return python_environment_matches(daemon_python, expected_python, paths_match=_paths_match)


def _expected_runtime_fingerprint() -> str | None:
    """Return the fingerprint of the runtime the next spawn would serve."""
    # A refused selection is not unknown fingerprint evidence. Keep it out
    # of the tolerance below so identity callers cannot accept arbitrary code.
    target_python = _selected_runtime_python()
    try:
        from daecore.daemon.identity import (
            runtime_fingerprint,
            runtime_fingerprint_for_install,
        )

        if target_python is not None:
            # A separate target install exists: its identity is the only
            # authoritative one. When resolution fails (interrupted install,
            # ambiguous or unreadable dist-info), return None — "unknown", which
            # `_runtime_fingerprint_matches` treats as a match — rather than
            # falling back to this process's OWN fingerprint: it may be a source
            # checkout or an older seed environment, and a wrong expected value
            # would reject a healthy daemon and churn kill/respawn on every
            # relay connection.
            return runtime_fingerprint_for_install(
                Path(target_python).parent.parent,
            )
        # No separate target install: this environment IS the runtime.
        return runtime_fingerprint()
    except Exception:  # noqa: BLE001 - an unresolvable identity reads unknown, never a wrong value
        return None


def _runtime_fingerprint_matches(value) -> bool:
    """True when ``value`` describes the same installed Daecore runtime."""
    try:
        expected = _expected_runtime_fingerprint()
    except runtime_selection.DaemonRuntimeError:
        return False
    if expected is None:
        return True
    return isinstance(value, str) and value == expected


def _pidfile_claims_daemon(
    host: str,
    port: int,
    *,
    adopt_compatible: bool = False,
    health: dict | None = None,
    record=None,
) -> bool:
    """Verify that the pidfile describes the daemon bound on `host:port`.

    ``adopt_compatible`` (reconnect/adoption path) skips ONLY the exact
    install-fingerprint clause: a post-update daemon legitimately has a new
    fingerprint, and a long-lived relay may hold the OLD expected value — so
    without this the adoption would reject the very daemon it must adopt.
    Ownership is still proven by the pid being alive, the host/port match,
    the same Python environment, and the config match; wire-protocol
    compatibility is enforced separately by
    `_health_claims_compatible_runtime`. On the default path the fingerprint
    check stays exact (and is also independently enforced by
    `_health_claims_current_runtime`). When a live health observation is
    available, its PID must name the same process as this pidfile; otherwise a
    stale, recycled PID could be paired with an unrelated listener at the same
    endpoint."""
    record = pidfile_record() if record is None else record
    if record is None or record.kind != 'current':
        return False
    pidfile = record.fields
    try:
        raw_pid = pidfile["pid"]
        raw_port = pidfile["port"]
        if isinstance(raw_pid, bool) or isinstance(raw_port, bool):
            return False
        pid = int(raw_pid)
        claimed_port = int(raw_port)
    except (KeyError, TypeError, ValueError):
        return False
    if (
        pid <= 0
        or not 1 <= claimed_port <= 65535
        or str(pidfile.get("host")) != host
        or claimed_port != port
    ):
        return False
    if not process_alive(pid):
        return False
    if health is not None:
        try:
            health_pid = int(health["pid"])
        except (KeyError, TypeError, ValueError):
            return False
        if health_pid != pid:
            return False

    executable = pidfile.get("python_executable") or _process_executable(pid)
    if executable and not _same_python_environment(str(executable)):
        return False

    claimed_config = pidfile.get("config")
    # The singleton belongs to one installation home. Serve stamps the stable
    # authority path, which does not change when the first workspace is
    # registered or when the authority bytes are edited.
    from daecore.config import authority_config_path

    expected_config = str(authority_config_path())
    if not claimed_config or not _paths_match(str(claimed_config), expected_config):
        return False
    if not adopt_compatible and not _runtime_fingerprint_matches(
        pidfile.get("runtime_fingerprint")
    ):
        return False
    return True


def _health_claims_current_runtime(payload: dict | None) -> bool:
    """True when daemon health is Daecore and from this installed runtime."""
    return identity.health_identifies_daecore(payload) and _runtime_fingerprint_matches(
        payload.get("runtime_fingerprint") if isinstance(payload, dict) else None
    )


def _protocol_version_matches(value) -> bool:
    """True when ``value`` is this relay's wire-protocol version."""
    return (
        not isinstance(value, bool)
        and isinstance(value, int)
        and value == protocol.RELAY_PROTOCOL_VERSION
    )


def _health_claims_compatible_runtime(payload: dict | None) -> bool:
    """True when a daemon is safe to ADOPT on reconnect: a Daecore daemon whose
    relay ``protocol_version`` matches the current one.

    Unlike ``_health_claims_current_runtime`` (exact install fingerprint, used
    for the initial route + the replacement decision), this accepts a DIFFERENT
    install of the SAME wire protocol, so an old relay can adopt a post-update
    daemon in place — the relay is a transport-only proxy (tools live in the
    daemon), and the existing reconnect path already replays the handshake and
    nudges the host to re-list tools. A daemon that omits ``protocol_version``
    is not adopted. Ownership (``_pidfile_claims_daemon``) is enforced
    separately by the caller — this only governs the runtime-identity half."""
    if not identity.health_identifies_daecore(payload):
        return False
    return _protocol_version_matches(
        payload.get("protocol_version") if isinstance(payload, dict) else None
    )


def daemon_trusted(
    host: str, port: int, *, explicit_url: bool, adopt_compatible: bool = False,
) -> bool:
    """TCP liveness, ownership, and HTTP health checks for daemon routing.

    An explicit operator endpoint is trusted as soon as it accepts TCP. For
    this installation's endpoint the pidfile must own the live process and
    the health document must identify Daecore on the expected runtime.
    ``adopt_compatible`` switches the runtime-identity gate from exact-install
    to wire-protocol compatibility. It is True ONLY on the reconnect/adoption
    path, so an old relay can adopt a post-update daemon of the same protocol;
    the initial route and the replacement decision keep the exact-install
    check so a fresh relay still evicts a stale cross-version daemon.
    Ownership is enforced either way."""
    if not identity.tcp_alive(host, port):
        return False
    if explicit_url:
        return True
    health_ok = (
        _health_claims_compatible_runtime if adopt_compatible
        else _health_claims_current_runtime
    )
    health = daemon_health(host, port)
    return _pidfile_claims_daemon(
        host,
        port,
        adopt_compatible=adopt_compatible,
        health=health,
    ) and health_ok(health)


def owned_daemon_pid(
    host: str,
    port: int,
    *,
    health: dict | None = None,
) -> int | None:
    """Return a live pidfile PID bound to ``host:port``.

    When the endpoint supplied a Daecore health snapshot, its process id must
    match too. This is a discovery check; destructive callers must also prove
    the secret for this PID through :func:`request_replacement`.
    """
    record = pidfile_record()
    if record is None or record.kind not in {'current', 'unsupported'}:
        return None
    pidfile = record.fields
    try:
        raw_pid = pidfile["pid"]
        raw_port = pidfile["port"]
        if isinstance(raw_pid, bool) or isinstance(raw_port, bool):
            return None
        pid = int(raw_pid)
        claimed_port = int(raw_port)
    except (KeyError, TypeError, ValueError):
        return None
    if (
        pid <= 0
        or not 1 <= claimed_port <= 65535
        or str(pidfile.get("host")) != host
        or claimed_port != port
    ):
        return None
    if health is not None:
        try:
            raw_health_pid = health['pid']
            if isinstance(raw_health_pid, bool):
                return None
            health_pid = int(raw_health_pid)
        except (KeyError, TypeError, ValueError):
            return None
        if health_pid != pid:
            return None
    if not process_alive(pid):
        return None
    return pid


def published_start_token(pid: int) -> str | None:
    """The start token daemon ``pid`` published for itself in this installation's pidfile.

    Read it together with the proof of that PID and before any drain: a
    draining daemon removes its pidfile while it can still be running, and
    :func:`terminate` signals only the process this token names.
    """
    record = pidfile_record()
    if record is None or record.kind not in {'current', 'unsupported'}:
        return None
    raw_pid, token = record.fields.get('pid'), record.fields.get('process_start_token')
    if isinstance(raw_pid, bool) or raw_pid != pid or not processes.valid_process_start_token(token):
        return None
    return token


def owned_daemon_start() -> tuple[int, str] | None:
    """The running installation daemon, bound to its native process start.

    Passive observation reuses routing's home/environment ownership checks;
    a live PID alone does not make a retained scan current.
    """
    record = pidfile_record()
    if record is None or record.state != 'running' or not record.complete_current_identity:
        return None
    fields = record.fields
    if not _pidfile_claims_daemon(fields['host'], fields['port'], adopt_compatible=True, record=record):
        return None
    token = fields.get('process_start_token')
    if not processes.valid_process_start_token(token) or processes.process_start_token(record.pid) != token:
        return None
    return record.pid, token


def serving_version() -> str | None:
    """The Daecore version the next daemon spawn would serve, or ``None``.

    The shared selection wins over the package importing this module. Only
    an installation without managed evidence uses this distribution. Refused
    selection or unreadable target metadata returns ``None`` so a caller
    cannot terminate a daemon under a version claim for different code.
    """
    try:
        target_python = _selected_runtime_python()
    except runtime_selection.DaemonRuntimeError:
        return None
    if target_python is not None:
        from daecore.daemon.identity import runtime_version_for_install

        # The selector resolved the venv already. Resolving its interpreter
        # would follow ordinary POSIX venv symlinks into the base installation.
        target_root = Path(target_python).parent.parent
        observed = runtime_version_for_install(target_root)
        if observed is not None:
            return observed
        # A journaled activation binds the active receipt to one exact runtime
        # target. It is a safe repair fallback when that target's dist-info is
        # temporarily unreadable; a receipt for any other target proves
        # nothing about what restart would spawn.
        try:
            from daecore.daemon.update_state import read_update_state

            receipt = read_update_state()
            receipt_target = (
                Path(receipt.runtime_target).resolve()
                if receipt is not None
                else None
            )
        except (OSError, ValueError):
            return None
        return (
            receipt.installed_version
            if receipt is not None and receipt_target == target_root
            else None
        )
    try:
        from importlib.metadata import version

        return version("daecore")
    except Exception:  # noqa: BLE001 - a version probe must never block recovery
        return None


# === Replacement and termination ==============================================


def request_replacement(
    host: str,
    port: int,
    *,
    expected_pid: int,
    target_version: str | None = None,
    timeout: float = REPLACE_REQUEST_TIMEOUT_SEC,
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
    """
    from daecore.daemon.identity import REPLACEMENT_REQUEST_SCHEMA

    payload: dict = {"schema": REPLACEMENT_REQUEST_SCHEMA}
    if target_version:
        payload["target_version"] = target_version
    outcome = _post_admin(host, port, "/admin/replace", payload, expected_pid=expected_pid, timeout=timeout)
    return "unavailable" if outcome == "unanswered" else outcome


def request_exit(
    host: str, port: int, *, expected_pid: int, timeout: float = IDENTITY_PROOF_TIMEOUT_SEC,
) -> Literal["accepted", "unanswered", "unavailable", "unproven"]:
    """Ask the daemon whose drain the caller holds to finish its own shutdown.

    The daemon exits from inside, after its ordinary quiescence and cleanup, so
    no signal is needed. ``'unavailable'`` means it answered without accepting,
    including a daemon without the route; ``'unanswered'`` means no reply came,
    so it may have received the request and be exiting.
    """
    outcome = _post_admin(host, port, "/admin/exit", {}, expected_pid=expected_pid, timeout=timeout)
    return "unavailable" if outcome == "refused" else outcome


def _post_admin(
    host: str, port: int, route: str, payload: dict, *, expected_pid: int, timeout: float,
) -> Literal["accepted", "refused", "unanswered", "unavailable", "unproven"]:
    """POST ``payload`` to an authenticated admin ``route`` of the proven daemon.

    ``'unanswered'`` means no reply arrived, so the daemon may have acted on it.
    """
    import json as _json
    from urllib.error import HTTPError, URLError
    from urllib.request import Request

    from daecore.relay_support.identity import urlopen

    # Admin routes sit behind the authentication gate. The credential is a
    # per-request ticket minted from the secret the daemon published, after
    # that daemon proved the secret through the challenge; a listener that
    # fails the proof is not one this owner may direct.
    budget = min(timeout, IDENTITY_PROOF_TIMEOUT_SEC)
    secret = identity.daemon_secret_for(host, port, expected_pid=expected_pid, timeout=budget)
    if secret is None:
        return "unproven"
    credential = identity.credential_header(host, port, secret, timeout=budget)
    if credential is None:
        return "unproven"
    request = Request(
        protocol.http_url(host, port, route),
        data=_json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **credential},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - localhost daemon
            response.read(65536)
            return "accepted" if 200 <= response.status < 300 else "unavailable"
    except HTTPError as exc:
        return "refused" if exc.code == 409 else "unavailable"
    except (OSError, TimeoutError, URLError):
        return "unanswered"


def stop_drained_daemon(host: str, port: int, pid: int, start: str | None) -> bool:
    """Stop the daemon whose drain the caller holds; True once its process is gone.

    It is first asked to exit on its own, which needs no signal and so also
    works where a process cannot be pinned (macOS). Only a process still
    running after that grace is signalled, where a pin makes signalling safe.
    A request left without a reply gets the same grace, since the daemon may
    have received it; one the daemon declined is signalled at once.
    """
    if (request_exit(host, port, expected_pid=pid) in {"accepted", "unanswered"}
            and wait_for_process_exit(pid, EXIT_REQUEST_GRACE_SEC)):
        return True
    return terminate(pid, start)


def terminate(pid: int, start: str | None) -> bool:
    """Stop the daemon process whose identity the caller proved; True once it is gone.

    ``start`` is the start token that process published in its pidfile (see
    :func:`published_start_token`). Only the process it names is signalled; a
    PID that now names another process means the daemon has already exited.
    Without a token the PID cannot be pinned, so its exit is only awaited.
    """
    if not processes.valid_process_start_token(start):
        return wait_for_process_exit(pid)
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

    Auto mode is shared by Codex, Claude Code, Cursor, and other MCP clients.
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
    health = proof_health(host, port)
    if not identity.health_identifies_daecore(health):
        return False

    pid = owned_daemon_pid(host, port, health=health)
    if pid is None:
        return False
    start = published_start_token(pid)

    stderr_note(
        f"daecore: replacing Daecore at {host}:{port} because it "
        "does not match the current launcher environment.",
        bounded=True,
    )
    candidate_version = serving_version()
    if candidate_version is None:
        stderr_note(
            "daecore: replacement refused because the active runtime "
            "version could not be verified; run `daecore update`.",
            bounded=True,
        )
        return False
    drain = request_replacement(
        host, port, expected_pid=pid, target_version=candidate_version,
    )
    if drain == "unproven":
        stderr_note(
            "daecore: Daecore identity could not be authenticated; no process "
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

        if not remove_pidfile(pidfile_path(), expected_pid=pid):
            return False
    except OSError:
        return False
    return True


# === Spawn ====================================================================


def _windows_daemon_interpreter(executable: Path) -> DaemonInterpreter:
    """Bypass a valid venv, otherwise use only its console redirector."""
    if executable.name.lower() == 'pythonw.exe':
        executable = executable.with_name('python.exe')
    base = runtime_selection.venv_base_python(executable.parent.parent)
    if base is not None:
        return DaemonInterpreter(python=str(base), pyvenv_launcher=str(executable))
    return DaemonInterpreter(str(executable))


class DaemonInterpreter(NamedTuple):
    """The interpreter a spawn runs and, on Windows, the venv launcher it
    stands in for (``None`` when it runs a venv stub or a plain interpreter)."""

    python: str
    pyvenv_launcher: str | None = None
    managed: bool = False


def daemon_interpreter() -> DaemonInterpreter:
    """Resolve the daemon interpreter together with its venv launcher.

    One choice, made once. The shared selector chooses intact current, the
    update target, then the newest verified eligible managed runtime;
    committed evidence without an intact target refuses, and only an
    installation without managed evidence uses this process's interpreter.
    On Windows the base interpreter is chosen in place of the venv stub and
    the stub is carried along with whether this is a managed selection. The
    child environment follows that choice even if the runtime pointer
    changes before spawn.
    """
    selection = runtime_selection.select_runtime(home())
    target_python = _selected_runtime_python(selection)
    candidate = Path(target_python) if target_python is not None else Path(sys.executable)
    if os.name == "nt":
        return _windows_daemon_interpreter(candidate)._replace(
            managed=target_python is not None,
        )
    return DaemonInterpreter(
        str(candidate), managed=target_python is not None,
    )


def _remove_shadowing_pythonpath_entries(env: dict[str, str]) -> None:
    """Drop every PYTHONPATH entry that carries an importable ``daecore``.

    However the spawner acquired its own package, a source checkout on
    ``PYTHONPATH`` or another install directory, any such entry would shadow
    the managed runtime's code inside the daemon.
    """
    existing = env.get("PYTHONPATH")
    if not existing:
        return
    kept = [
        part for part in existing.split(os.pathsep)
        if part and not (Path(part).expanduser() / "daecore" / "__init__.py").is_file()
    ]
    if kept:
        env["PYTHONPATH"] = os.pathsep.join(kept)
    else:
        env.pop("PYTHONPATH", None)


def daemon_spawn_env(interpreter: DaemonInterpreter) -> dict[str, str]:
    """Build the detached daemon env without leaking dev source into stable runtimes.

    A side-by-side runtime is the isolation boundary: when the daemon will run
    the managed target, every ``PYTHONPATH`` entry that carries a ``daecore``
    package (the source checkout this process imported from, or any other)
    is removed from the child's environment so the daemon serves only the
    selected runtime's code. The selection carries both this isolation rule
    and the Windows venv launcher hint; no mutable pointer is re-read here.
    An inherited launcher hint cannot override the selected interpreter.
    Managed starts also use -I: neither the working directory nor Python's
    environment and user-site imports may override that selected package.
    """
    env = child_environment()
    from daecore.daemon.runtime import recorded_seed_venv

    if (seed := recorded_seed_venv()) is not None:
        env['DAECORE_SEED_VENV'] = str(seed)
    env.pop("__PYVENV_LAUNCHER__", None)
    if interpreter.pyvenv_launcher:
        env["__PYVENV_LAUNCHER__"] = interpreter.pyvenv_launcher
    if interpreter.managed:
        _remove_shadowing_pythonpath_entries(env)
    return env


def _is_spawn_process_monitor(value: object) -> bool:
    """Whether a spawn result can report that its child has exited.

    Direct spawns return ``subprocess.Popen``. A Windows spawner inside a
    host Job Object uses the WMI broker and returns a PID-backed monitor with
    the same ``poll()`` boundary. Treating only ``Popen`` as a child made a
    successful broker spawn look like a maintenance refusal, so the spawner
    abandoned readiness immediately while the daemon was still starting.
    """
    return callable(getattr(value, 'poll', None))


def spawn_detached(
    host: str,
    port: int,
    *,
    install_transaction_id: str | None = None,
):
    """Spawn `daecore serve` as a detached background process.

    Stdin/stdout are redirected to DEVNULL so the daemon never inherits
    the stdio MCP transport a launcher is about to use; stderr is
    appended to the shared daemon boot log so a spawn that dies before
    (or after) binding leaves a diagnosable artifact.
    On Windows, a spawner inside a host-owned Job Object delegates creation
    to the native-free WMI broker; an uncontained spawner uses ordinary
    detached creation. This prevents host teardown from killing the daemon,
    while CREATE_NEW_PROCESS_GROUP still prevents Ctrl+C from propagating.
    POSIX uses `start_new_session` for the same effect. The full env is
    forwarded so DAECORE_HOME / PYTHONPATH propagate — otherwise a
    custom-pathed spawner would spawn a daemon reading stale defaults.
    Returns an attempt monitor carrying child liveness and the typed startup
    outcome. The readiness waiter closes its private reservation afterward.
    When lifecycle maintenance or a peer startup owns the external lease, returns
    its structured decision and does not create a process. ``daecore serve``
    independently acquires the STARTUP lease, closing the advisory
    check-to-spawn race. Package callers use ``spawn_and_wait`` so this
    low-level creation step runs inside the spawn election.
    """
    from daecore.daemon.spawn_guard import (
        daemon_spawn_refusal,
        render_daemon_spawn_refusal,
    )

    refusal = daemon_spawn_refusal(
        install_transaction_id=install_transaction_id,
    )
    if refusal is not None:
        render_daemon_spawn_refusal(refusal, bounded=True)
        return refusal

    interpreter = daemon_interpreter()
    daemon_python = interpreter.python
    arguments = ('serve', '--host', host, '--port', str(port))
    if interpreter.managed:
        cmd = [daemon_python, '-I', '-m', 'daecore.cli', *arguments]
    else:
        from daecore.subprocesses import python_module_command

        cmd = python_module_command('daecore.cli', *arguments,
                                    python=interpreter.pyvenv_launcher or daemon_python)
        cmd[0] = daemon_python

    spawn_env = daemon_spawn_env(interpreter)
    if install_transaction_id is not None:
        from daecore.daemon.uninstall_transaction import INSTALL_TRANSACTION_ENV_VAR

        spawn_env[INSTALL_TRANSACTION_ENV_VAR] = install_transaction_id

    boot_log = startup_files.open_daemon_boot_log(cmd, home())
    accepted, process = startup.spawn_daemon_process(
        cmd,
        env=spawn_env,
        cwd=os.getcwd(),
        boot_log=boot_log,
    )
    if not accepted:
        raise OSError("Windows job-isolated daemon broker could not start")
    return process


def _startup_lease_released() -> bool:
    """Whether the local daemon finished its guarded startup publication."""
    try:
        from daecore.lifecycle_gate import (
            LifecycleGateError,
            LifecycleMode,
            read_lifecycle_decision,
        )
    except ImportError:
        return False
    try:
        decision = read_lifecycle_decision()
        if not decision.active:
            return True
        if decision.mode is LifecycleMode.STARTUP:
            return False
        if decision.mode in {LifecycleMode.MAINTENANCE, LifecycleMode.HOST_CONFIG}:
            # The daemon is already identity-verified. A maintenance lease is
            # not unfinished startup publication; the request path owns the
            # typed maintenance refusal instead of making the caller wait
            # until its cold-start budget expires.
            return True
        return False
    except (LifecycleGateError, OSError):
        # Readiness is a positive proof. An unreadable control lease cannot
        # turn a still-starting daemon into a successful restart or MCP route.
        return False


def wait_for_daemon(
    host: str,
    port: int,
    timeout_sec: float,
    *,
    explicit_url: bool = False,
    adopt_compatible: bool = False,
    spawned_process: object | None = None,
) -> bool:
    """Poll until TCP, ownership, health, and startup publication are ready.

    TCP can bind before the daemon's pidfile writer replaces stale state.
    Waiting for the same trust predicate used before proxying prevents a
    false ownership failure immediately after a successful spawn. The
    pidfile writer also launches background services before releasing the
    external STARTUP lease. Waiting for that release prevents a successful
    restart or MCP demand-start from handing its very next request to a
    daemon that still refuses normal admission as startup maintenance.

    ``adopt_compatible`` is forwarded to :func:`daemon_trusted`: True on
    the reconnect/adoption path so a post-update daemon of the same protocol is
    accepted; False (default) keeps the exact-install check for fresh spawns.
    A typed peer-startup or handoff outcome keeps the wait alive. A refusal,
    failure, or unclassified child exit ends it. Exit codes alone cannot
    distinguish a peer from a disabled installation or a brokered failure.
    """
    deadline = time.monotonic() + timeout_sec
    tcp_seen = False
    while time.monotonic() < deadline:
        disposition = spawn_tracking.spawn_wait_disposition(spawned_process)
        if disposition == 'stop':
            return False
        if not tcp_seen and identity.tcp_alive(host, port, timeout=1.0):
            tcp_seen = True
        trusted = tcp_seen and daemon_trusted(
            host, port, explicit_url=explicit_url, adopt_compatible=adopt_compatible,
        )
        if trusted and (explicit_url or _startup_lease_released()):
            return True
        if disposition == 'unknown':
            return False
        time.sleep(0.25)
    return False


@contextlib.contextmanager
def spawn_lock(timeout_sec: float = 5.0) -> Iterator[bool]:
    """Hold the user-wide spawn lock for the block; yield whether it was won.

    The OS owns the lock for the handle's lifetime: a slow startup cannot
    lose it to an age heuristic, and a crashed owner releases it immediately.
    The file stays in the control namespace so concurrent readers always
    lock the same inode. Its bytes are diagnostic, not ownership evidence.
    A caller that cannot acquire it waits for the peer daemon instead.
    """
    from daecore._exclusive_lock import LockHeldError, acquire_exclusive
    from daecore.lifecycle_gate import spawn_lock_path

    lockfile = spawn_lock_path()
    deadline = time.monotonic() + timeout_sec
    last_permission_error: PermissionError | None = None
    with contextlib.ExitStack() as held:
        while time.monotonic() < deadline:
            try:
                # The relay's kernel elects; the package's record (pid, then UTC time) is diagnostic only.
                held.enter_context(acquire_exclusive(lockfile, lock=startup.take_spawn_lock))
            except (LockHeldError, PermissionError) as exc:
                if isinstance(exc, PermissionError):
                    last_permission_error = exc
                time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
            except OSError as exc:
                stderr_note(
                    f"daecore: cannot acquire spawn lock {lockfile} "
                    f"({exception_text.reason(exc)}).",
                    bounded=True,
                )
                break
            else:
                yield spawn_tracking.settle_pending_spawn(home())
                return
        if last_permission_error is not None:
            stderr_note(
                f"daecore: cannot acquire spawn lock {lockfile} "
                f"({exception_text.reason(last_permission_error)}).",
                bounded=True,
            )
        yield False


def _spawn_timeout() -> float:
    """``DAECORE_SPAWN_TIMEOUT`` read as the relay reads it: anything but a finite number means the default."""
    try:
        seconds = float(_env_get('DAECORE_SPAWN_TIMEOUT'))
    except (TypeError, ValueError):
        seconds = math.nan
    return seconds if math.isfinite(seconds) else float(envconf.REGISTRY['DAECORE_SPAWN_TIMEOUT'].default)


def peer_spawn_wait_timeout() -> float:
    """Bounded wait budget when another spawner owns the spawn lock."""
    return min(_spawn_timeout(), 300.0)


def wait_for_peer_daemon(
    host: str,
    port: int,
    *,
    explicit_url: bool = False,
    timeout_sec: float | None = None,
    install_transaction_id: str | None = None,
) -> bool:
    """Adopt a peer only after the same identity/publication proof as a spawn.

    A loser's election grants no right to create or replace a process. The
    winner's private outcome channel is not shared: failed or uncertain peer
    starts remain bounded by this readiness deadline, without a second child.
    """
    from daecore.daemon.spawn_guard import (
        daemon_spawn_refusal,
        is_peer_startup,
        render_daemon_spawn_refusal,
    )

    refusal = daemon_spawn_refusal(install_transaction_id=install_transaction_id)
    if refusal is not None and not is_peer_startup(refusal):
        render_daemon_spawn_refusal(refusal, bounded=True)
        return False
    timeout = peer_spawn_wait_timeout()
    if timeout_sec is not None:
        timeout = min(timeout, max(0.0, timeout_sec))
    deadline = time.monotonic() + timeout
    remaining = timeout
    while remaining > 0:
        if not wait_for_daemon(
            host, port, timeout_sec=remaining, explicit_url=explicit_url,
        ):
            break
        # Ordinary readiness permits maintenance around a running daemon.
        # A new adoption must still be admitted after the wait, since disable
        # or destructive maintenance may have begun during peer startup.
        refusal = daemon_spawn_refusal(install_transaction_id=install_transaction_id)
        if refusal is None:
            return True
        if not is_peer_startup(refusal):
            render_daemon_spawn_refusal(refusal, bounded=True)
            return False
        time.sleep(min(.25, max(0.0, deadline - time.monotonic())))
        remaining = max(0.0, deadline - time.monotonic())
    pending = spawn_tracking.pending_spawn_message(home())
    if pending:
        stderr_note(pending, bounded=True)
        return False
    stderr_note(
        f'daecore: another Daecore start failed or timed out — '
        f'Daecore did not become ready at {host}:{port} within {timeout:g}s; '
        f'check {startup_files.boot_log_path(home())}', bounded=True,
    )
    return False


def spawn_and_wait(
    host: str,
    port: int,
    explicit_url: bool,
    *,
    install_transaction_id: str | None = None,
    budget_sec: float | None = None,
    recover_untrusted: bool = False,
) -> bool:
    """Own the spawn election, then start or adopt one verified daemon.

    Every package caller enters here without already holding spawn.lock.
    Losers only wait; the winner rechecks admission and the endpoint, then
    holds the same user-wide lock as the relay through its complete attempt.
    Demand callers may request ownership-proven stale-daemon recovery inside
    that election, so a loser cannot terminate the elected peer.

    One accepted child can receive three readiness intervals (1, 2, and 4
    times DAECORE_SPAWN_TIMEOUT, each capped at 300 seconds). They never
    create another child. ``budget_sec`` (default
    DAECORE_LAUNCHER_SPAWN_BUDGET_SEC) bounds startup. An explicit caller budget
    also includes election and stale-daemon recovery. Without that deadline,
    a completed graceful recovery retains a fresh configured startup allowance
    and losing the election uses the independent peer-wait allowance.
    """
    from daecore.daemon.spawn_guard import (
        daemon_spawn_refusal,
        is_peer_startup,
        render_daemon_spawn_refusal,
    )

    _ATTEMPT_CEILING = 300.0
    base_timeout = _spawn_timeout()
    budget = SpawnBudget(
        float(_env_get('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC'))
        if budget_sec is None
        else max(0.0, float(budget_sec))
    )
    spawned_process = None
    awaiting_peer = False
    with contextlib.ExitStack() as cleanup:
        if budget.exceeded:
            stderr_note(budget_exceeded_message(host, port), bounded=True)
            return False
        elected = cleanup.enter_context(spawn_lock(timeout_sec=budget.cap_timeout(5.0)))
        if not elected:
            return wait_for_peer_daemon(
                host, port, explicit_url=explicit_url,
                timeout_sec=budget.remaining() if budget_sec is not None else None,
                install_transaction_id=install_transaction_id,
            )
        refusal = daemon_spawn_refusal(install_transaction_id=install_transaction_id)
        if refusal is not None:
            if is_peer_startup(refusal):
                return wait_for_peer_daemon(
                    host, port, explicit_url=explicit_url,
                    timeout_sec=budget.remaining() if budget_sec is not None else None,
                    install_transaction_id=install_transaction_id,
                )
            render_daemon_spawn_refusal(refusal, bounded=True)
            return False
        if recover_untrusted and identity.tcp_alive(host, port):
            if not daemon_trusted(host, port, explicit_url=explicit_url):
                # Election and identity probes can exhaust an explicit caller
                # deadline. Never begin a destructive drain after it expires.
                if budget_sec is not None and budget.exceeded:
                    stderr_note(budget_exceeded_message(host, port), bounded=True)
                    return False
                if not recover_untrusted_daemon(host, port):
                    stderr_note(f'daecore: Daecore at {host}:{port} could not be replaced safely.', bounded=True)
                    return False
                if budget_sec is None:
                    # Graceful drain can consume the whole default startup
                    # allowance. Once it stops the old daemon, retain the same
                    # startup opportunity that the former outer callers gave it.
                    budget = SpawnBudget(budget.total_seconds)
        for attempt in range(1, 4):  # 3 attempts total
            if budget.exceeded:
                stderr_note(budget_exceeded_message(host, port), bounded=True)
                return False
            if attempt > 1:
                # Don't re-spawn if a previous attempt's daemon eventually bound
                # while the spawner was waiting between attempts.
                if identity.tcp_alive(host, port):
                    ready = wait_for_daemon(
                        host, port,
                        timeout_sec=budget.cap_timeout(min(base_timeout * (2 ** (attempt - 1)), _ATTEMPT_CEILING)),
                        explicit_url=explicit_url,
                        spawned_process=spawned_process,
                    )
                    return ready
            if spawned_process is None and not awaiting_peer and not identity.tcp_alive(host, port):
                if budget.exceeded:
                    stderr_note(budget_exceeded_message(host, port), bounded=True)
                    return False
                try:
                    spawn_refusal = (
                        spawn_detached(
                            host,
                            port,
                            install_transaction_id=install_transaction_id,
                        )
                        if install_transaction_id is not None
                        else spawn_detached(host, port)
                    )
                except runtime_selection.DaemonRuntimeError as exc:
                    stderr_note(f'daecore: Daecore start refused — {exc}', bounded=True)
                    return False
                if _is_spawn_process_monitor(spawn_refusal):
                    spawned_process = spawn_refusal
                    cleanup.callback(spawn_tracking.finish_spawn_attempt, spawned_process)
                elif spawn_refusal is not None:
                    if is_peer_startup(spawn_refusal):
                        return wait_for_peer_daemon(
                            host, port, explicit_url=explicit_url,
                            timeout_sec=budget.remaining() if budget_sec is not None else None,
                            install_transaction_id=install_transaction_id,
                        )
                    return False
                else:
                    # Acceptance without a monitor is uncertainty, not proof
                    # that no child exists. Further intervals only wait.
                    awaiting_peer = True
            timeout = budget.cap_timeout(min(base_timeout * (2 ** (attempt - 1)), _ATTEMPT_CEILING))
            if timeout <= 0:
                stderr_note(budget_exceeded_message(host, port), bounded=True)
                return False
            wait_kwargs = {
                'timeout_sec': timeout,
                'explicit_url': explicit_url,
            }
            if spawned_process is not None:
                wait_kwargs['spawned_process'] = spawned_process
            if wait_for_daemon(host, port, **wait_kwargs):
                # The bounded wait already checks ownership, runtime, health and
                # startup publication. A second probe can transiently fail after
                # that success, outside the wait's retry and deadline handling.
                return True
            if spawn_tracking.spawn_wait_disposition(spawned_process) != 'wait':
                stderr_note(
                    'daecore: Daecore refused or exited during startup; check '
                    f'{startup_files.boot_log_path(home())} for the startup result.',
                    bounded=True,
                )
                return False
            stderr_note(
                f"daecore:attempt {attempt} timed out after {timeout:.0f}s; "
                f"{'retrying' if attempt < 3 else 'giving up'}.",
                bounded=True,
            )
            if budget.exceeded:
                stderr_note(budget_exceeded_message(host, port), bounded=True)
                return False
        return False


__all__ = [
    'DaemonInterpreter',
    'daemon_health',
    'daemon_interpreter',
    'daemon_spawn_env',
    'daemon_trusted',
    'owned_daemon_pid',
    'peer_spawn_wait_timeout',
    'pidfile_path',
    'pidfile_record',
    'process_alive',
    'recover_untrusted_daemon',
    'request_exit',
    'request_replacement',
    'resolve_endpoint',
    'serving_version',
    'spawn_and_wait',
    'spawn_detached',
    'spawn_lock',
    'stop_drained_daemon',
    'terminate',
    'wait_for_daemon',
    'wait_for_endpoint_down',
    'wait_for_peer_daemon',
    'wait_for_process_exit',
]
