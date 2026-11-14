"""Whether the process on the daemon endpoint is this installation's daemon.

Two independent observations decide it: ``<home>/daemon.pid`` through :mod:`daecore.daemon.pidfile` (states
``running`` and ``draining``, the attach secret) and the daemon's ``/health`` document, read against
``runtime/current`` as the interpreter the next spawn must serve. Transport primitives (TCP probe, health read,
health identity, endpoint ladder) are public helpers of the relay's identity module and are called through it
so one stub covers every caller.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from daecore.paths import home, paths_equal
from daecore.relay_support import identity, processes, protocol, runtime_selection

# Destructive control proves a daemon's identity before asking it to stop:
# both health observations and the credential challenge get this short budget,
# so a daemon busy with startup work is waited out rather than left unproven.
IDENTITY_PROOF_TIMEOUT_SEC = 5.0
_HEALTH_TIMEOUT_SEC = 2.0
_UNPUBLISHED_PROBE_SEC = 0.25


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
    the secret proof in :func:`replacement.request_replacement`. With the pidfile attach
    secret the relay mints a ticket and the full document is served.
    """
    return identity.read_daemon_health(host, port, timeout=timeout, secret=secret)


def proof_health(host: str, port: int) -> dict | None:
    """``/health`` for an identity proof that may stop the daemon, waiting out a busy one."""
    return identity.await_daemon_health(host, port, timeout=IDENTITY_PROOF_TIMEOUT_SEC, read=daemon_health)


def endpoint_taken(host: str, port: int) -> bool:
    """Whether something listens on ``host:port``, after a wait fit for what is expected there.

    A closed port can use up the whole wait, about two seconds on Windows, while
    any listener answers within milliseconds. So the usual wait is kept for a
    live daemon published on this endpoint, which must never read as stopped,
    and the short one is spent only when nothing is published there.
    """
    record = pidfile_record()
    published = None if record is None else _pid_published_for(record.fields, host, port)
    if published is not None and processes.pid_is_alive(published):
        return identity.tcp_alive(host, port)
    return identity.tcp_alive(host, port, timeout=_UNPUBLISHED_PROBE_SEC)


def _paths_match(left: str | Path, right: str | Path) -> bool:
    """``paths_equal`` over user-expanded spellings: pidfiles, PYTHONPATH
    entries, and configuration identities may carry ``~``."""
    return paths_equal(Path(left).expanduser(), Path(right).expanduser())


def selected_runtime_python(selection: runtime_selection.RuntimeSelection | None = None) -> str | None:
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
        expected_runtime_python = selected_runtime_python()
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
    target_python = selected_runtime_python()
    try:
        from daecore.daemon.identity import runtime_fingerprint, runtime_fingerprint_for_install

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


def _pid_published_for(pidfile: dict, host: str, port: int) -> int | None:
    """The pid a pidfile publishes for exactly ``host:port``, or None."""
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
    return pid


def _health_names_pid(health: dict | None, pid: int) -> bool:
    """Whether a health document, when there is one, names this process."""
    if health is None:
        return True
    try:
        raw_pid = health["pid"]
        return not isinstance(raw_pid, bool) and int(raw_pid) == pid
    except (KeyError, TypeError, ValueError):
        return False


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
    pid = _pid_published_for(record.fields, host, port)
    if pid is None or not processes.pid_is_alive(pid) or not _health_names_pid(health, pid):
        return False

    pidfile = record.fields
    executable = pidfile.get("python_executable") or processes.process_executable(pid)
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
    the secret for this PID through :func:`replacement.request_replacement`.
    """
    record = pidfile_record()
    if record is None or record.kind not in {'current', 'unsupported'}:
        return None
    pid = _pid_published_for(record.fields, host, port)
    if pid is None or not _health_names_pid(health, pid) or not processes.pid_is_alive(pid):
        return None
    return pid


def published_start_token(pid: int) -> str | None:
    """The start token daemon ``pid`` published for itself in this installation's pidfile.

    Read it together with the proof of that PID and before any drain: a
    draining daemon removes its pidfile while it can still be running, and
    :func:`replacement.terminate` signals only the process this token names.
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
        target_python = selected_runtime_python()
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
            from daecore.daemon.update.state import read_update_state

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


__all__ = [
    'IDENTITY_PROOF_TIMEOUT_SEC',
    'daemon_health',
    'endpoint_taken',
    'daemon_trusted',
    'owned_daemon_pid',
    'owned_daemon_start',
    'pidfile_path',
    'pidfile_record',
    'proof_health',
    'published_start_token',
    'python_environment_matches',
    'resolve_endpoint',
    'selected_runtime_python',
    'serving_version',
    'settings_daemon_port',
]
