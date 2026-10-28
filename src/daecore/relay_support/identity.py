"""What the relay knows about the local daemon and runtime before it talks to them.

Home and disable sentinels, the pidfile and lock records, the daemon endpoint and whether Daecore answers
there, attachment credentials, the process start token, and which managed runtime a start would launch.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from daecore import file_probe, runtime_use
from daecore.relay_support import custody, diagnostics, protocol


def tls_client_context(certificate: str):
    """Trust only the daemon certificate obtained through local file custody."""
    import ssl

    if not isinstance(certificate, str) or not certificate or len(certificate) > 8192:
        raise OSError('daemon TLS identity is missing or malformed')
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.check_hostname = False  # The exact local certificate is the authority.
    context.load_verify_locations(cadata=certificate)
    return context


def endpoint_certificate(host: str, port: int, *, record=None) -> str:
    """Read one endpoint-bound pin, without querying an unproved listener."""
    record = _read_pidfile_record() if record is None else record
    fields = {} if record is None else record.get('fields', {})
    if (record is None or record.get('kind') != 'current'
            or not same_daemon_endpoint(host, port, fields.get('host', ''), fields.get('port', 0))):
        raise OSError('daemon TLS identity does not describe this endpoint')
    certificate = fields.get('tls_certificate')
    if not isinstance(certificate, str) or not certificate or len(certificate) > 8192:
        raise OSError('daemon TLS identity is unavailable; update the relay and restart the daemon')
    return certificate


def endpoint_identity(host: str, port: int, *, pidfile=None) -> tuple[str, str]:
    """Return a pin and attach secret from the same endpoint identity snapshot."""
    record = _read_pidfile_record() if pidfile is None else read_pidfile_record(pidfile)
    if record is None:
        raise OSError('daemon identity is unavailable')
    certificate = endpoint_certificate(host, port, record=record)
    secret = record['fields'].get('attach_token')
    if not _usable_attach_token(secret):
        raise OSError('daemon attach authority is unavailable')
    return certificate, secret


def urlopen(request, timeout=None, *, certificate=None):
    """Open pinned TLS without proxies, redirects, or an HTTP downgrade."""
    from urllib.parse import urlparse
    from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, build_opener

    url = request if isinstance(request, str) else request.full_url
    if urlparse(url).scheme != 'https':
        raise OSError('local daemon traffic requires pinned HTTPS')
    host, port = protocol.parse_host_port(url)
    context = tls_client_context(certificate if certificate is not None else endpoint_certificate(host, port))

    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    opener = build_opener(ProxyHandler({}), HTTPSHandler(context=context), NoRedirect())
    return opener.open(request, timeout=timeout)


def _build_request(url: str, *, data=None, headers=None, method=None):
    from urllib.request import Request

    return Request(url, data=data, headers=headers or {}, method=method)


def acquire_ticket_detail(
    host: str,
    port: int,
    secret: str,
    *,
    timeout: float = 2.0,
    certificate: str | None = None,
) -> tuple[str | None, str]:
    """Challenge the daemon at ``host:port``; return ``(ticket, reason)``.

    ``ticket`` is ``None`` when the listener cannot be reached
    (``TICKET_UNREACHABLE``), has no challenge route (``TICKET_NO_ROUTE``),
    answers with something that is not a challenge (``TICKET_MALFORMED``), or
    answers with a proof that does not match ``secret`` (``TICKET_UNPROVEN``).
    In every one of those cases nothing derived from the secret has left this
    process, and the caller must not send content to that listener.
    """
    from urllib.error import HTTPError

    nonce = protocol.new_nonce()
    request = _build_request(
        protocol.http_url(host, port, protocol.ATTACH_ROUTE_CHALLENGE),
        data=json.dumps({"nonce": nonce}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=max(0.1, timeout), certificate=certificate) as response:  # noqa: S310 - localhost daemon
            if int(response.status) != 200:
                return None, protocol.TICKET_MALFORMED
            payload = json.loads(response.read(65_536).decode("utf-8"))
    except HTTPError as exc:
        return None, protocol.TICKET_NO_ROUTE if exc.code == 404 else protocol.TICKET_UNREACHABLE
    except OSError:
        return None, protocol.TICKET_UNREACHABLE
    except (UnicodeError, ValueError):
        return None, protocol.TICKET_MALFORMED
    if not isinstance(payload, dict):
        return None, protocol.TICKET_MALFORMED
    answer = payload.get("nonce")
    if not protocol.is_nonce(answer):
        return None, protocol.TICKET_MALFORMED
    ticket = protocol.ticket_from_challenge(secret, nonce, answer)
    if ticket is None:
        return None, protocol.TICKET_UNPROVEN
    return ticket, protocol.TICKET_OK


def credential_header_detail(
    host: str,
    port: int,
    secret: str,
    *,
    timeout: float = 2.0,
    certificate: str | None = None,
) -> tuple[dict[str, str] | None, str]:
    """One request's ``Authorization`` header plus the acquisition reason."""
    ticket, reason = acquire_ticket_detail(host, port, secret, timeout=timeout, certificate=certificate)
    return (None if ticket is None else protocol.ticket_header(ticket)), reason


def credential_header(
    host: str,
    port: int,
    secret: str,
    *,
    timeout: float = 2.0,
) -> dict[str, str] | None:
    """One request's ``Authorization`` header, or ``None`` when unproven."""
    return credential_header_detail(host, port, secret, timeout=timeout)[0]


# The directory the MCP host spawned this relay in == the workspace the user is
# editing. Captured ONCE at import (the relay never chdir's), so concurrent
# two-repo sessions each run a SEPARATE relay process whose launch cwd is its
# own workspace -- the per-request signal that scopes the shared-singleton
# daemon to each session's own workspace, independent of every other session's
# requests. Stamped onto each forwarded request as ``params._meta.cwd`` (see
# _stamp_transport_meta).
# Stdlib-only (a plain string) -- importing daecore to resolve this would
# re-lock the native .pyd, defeating the whole point of keeping this
# stdlib-only.
try:
    _LAUNCH_CWD: str | None = str(Path.cwd().resolve())
except OSError:
    _LAUNCH_CWD = None

# --------------------------------------------------------------------------- #
# Inlined home / pidfile / url resolution (stdlib-only duplicates of
# daecore.paths.home and mcp_launcher._read_pidfile / _resolve_daemon_url).
# --------------------------------------------------------------------------- #

def daecore_home() -> Path:
    """Resolve the Daecore home: ``DAECORE_HOME`` when set to a non-blank
    value, else ``~/.daecore``.

    ``daecore.paths.home`` delegates here so the relay, the daemon, and the
    CLI resolve one directory. The directory is not created; callers create
    on demand.
    """
    return resolve_home_override(os.environ.get("DAECORE_HOME", ""))


def resolve_home_override(value: str) -> Path:
    """Interpret one home setting, including the explicit blank/default case."""
    override = value.strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".daecore"


def user_sentinel_path(home: Path) -> Path:
    """The installation-wide disable sentinel."""
    return home / protocol.SENTINEL_FILENAME


def project_sentinel_path(home: Path, project_root: Path) -> Path:
    """The workspace-scoped disable sentinel: a file under ``home`` named for
    the workspace's resolved folder, so nothing is written in the workspace."""
    folder = os.path.normcase(str(project_root.resolve()))
    name = hashlib.sha256(folder.encode("utf-8")).hexdigest()
    return home / protocol.DISABLED_WORKSPACES_DIRNAME / name


def disable_sentinel_state(paths) -> str:
    """Compose the tri-state disable probe over sentinel ``paths``.

    A readable sentinel anywhere is ``disabled``. Otherwise a path the
    filesystem would not answer for (permission fault, damaged storage) leaves
    the composition ``indeterminate``, because the fence the operator may have
    set there cannot be ruled out by the paths that did read cleanly; only
    when every path is definitely absent is the state ``enabled``.
    ``Path.exists()`` swallows those faults into ``False``, so the stat runs
    directly. Gates that admit a spawn, a serve, or a mutation treat
    ``indeterminate`` as fenced.
    """
    state = "enabled"
    for candidate in paths:
        try:
            candidate.stat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            state = "indeterminate"
            continue
        return "disabled"
    return state


def pidfile_path(home: Path) -> Path:
    """The daemon's published identity record under ``home``."""
    return home / protocol.PIDFILE_NAME


def _pidfile_path() -> Path:
    return pidfile_path(daecore_home())


def read_lock_state(path: Path) -> dict | None:
    """Return a held-handle lock's JSON state, or None if absent or corrupt.

    A reader must never unlink the persistent OS-lock inode. Only the lock
    owner publishes active/idle state; deleting the file could let another
    holder lock a replacement inode while the first still holds the old one.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# The largest PID the process probes accept: a Windows DWORD, a POSIX pid_t.
_PID_MAX = 0xFFFFFFFF if os.name == "nt" else 2**31 - 1


def pid_is_alive(pid) -> bool:
    """Whether ``pid`` names a live process, probed with the minimal right.

    Windows: ``OpenProcess(SYNCHRONIZE)``; a handle means alive and is closed
    at once. Never ``os.kill`` there: signal 0 can terminate the target instead
    of probing it. POSIX: ``os.kill(pid, 0)``; ``ProcessLookupError`` is gone,
    ``PermissionError`` is alive but unsignalable, a clean return is alive.
    Non-integer, boolean, non-positive and out-of-range values are never alive.
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or not 0 < pid <= _PID_MAX:
        return False
    if os.name == "nt":
        import ctypes

        synchronize = 0x00100000  # SYNCHRONIZE
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            return False
        kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def read_pidfile_record(path: Path) -> dict | None:
    """Read and classify the pidfile at ``path``; None if absent, unreadable,
    or malformed."""
    try:
        raw = custody.read_identity_bytes(path).decode('utf-8')
    except (OSError, UnicodeError):
        return None
    return protocol.parse_pidfile_document(raw)


def _read_pidfile_record() -> dict | None:
    return read_pidfile_record(_pidfile_path())


def _read_pidfile() -> dict | None:
    """Return the pidfile's field dict or None if absent / corrupt.

    Tolerates a partial / mid-write file (the daemon writes-then-renames, but a
    relay on a slow filesystem could race the rename window). Always the
    record's field dict.
    """
    record = _read_pidfile_record()
    return None if record is None else record["fields"]


def _daemon_generation_from_pidfile(url: str) -> tuple[str, int, str, str, str] | None:
    """Return the daemon generation serving ``url``, if the pidfile proves it.

    The relay cannot import daemon identity helpers. The pidfile is the daemon's
    stdlib-readable generation marker; when a long-lived relay sees it change for
    the same host/port, its cached MCP session id is stale before the next POST.
    """
    pidfile = _read_pidfile()
    if not pidfile:
        return None
    try:
        url_host, url_port = protocol.parse_host_port(url)
        pid_host = str(pidfile["host"])
        pid_port = int(pidfile["port"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if pid_host != url_host or pid_port != url_port:
        return None

    pid = pidfile.get("pid")
    started_at = pidfile.get("started_at")
    runtime_fingerprint = pidfile.get("runtime_fingerprint")
    if pid is None and started_at is None and runtime_fingerprint is None:
        return None
    return (
        pid_host,
        pid_port,
        "" if pid is None else str(pid),
        "" if started_at is None else str(started_at),
        "" if runtime_fingerprint is None else str(runtime_fingerprint),
    )


def resolve_daemon_url(
    home: Path, *, default_port: Callable[[], int] | None = None,
) -> tuple[str, str, int, bool]:
    """Return ``(url, host, port, explicit)`` for the daemon to probe or proxy.

    Order: ``DAECORE_DAEMON_URL`` -> the pidfile under ``home`` -> the default
    loopback host with ``DAECORE_DAEMON_PORT``, else ``default_port()``, else
    7424. ``default_port`` is read only when nothing earlier answers. The last
    element marks an explicit operator override, trusted as an operator
    decision and never authorizing a local spawn. An explicit bare root URL
    gains ``/mcp``; a path the operator chose is kept. A malformed URL or port
    raises ``ValueError`` so callers report it instead of probing a guess.
    """
    explicit_url = os.environ.get("DAECORE_DAEMON_URL", "").strip()
    if explicit_url:
        host, port = protocol.parse_host_port(explicit_url)
        return protocol.ensure_mcp_path(explicit_url), host, port, True

    record = read_pidfile_record(pidfile_path(home))
    pidfile = None if record is None else record["fields"]
    if pidfile and "host" in pidfile and "port" in pidfile:
        try:
            host = str(pidfile["host"])
            raw_port = pidfile["port"]
            if isinstance(raw_port, bool):
                raise ValueError("boolean port")
            port = int(raw_port)
            if not host or not 1 <= port <= 65535:
                raise ValueError("invalid endpoint")
            return protocol.http_url(host, port, protocol.MCP_ROUTE), host, port, False
        except (TypeError, ValueError, OverflowError):
            pass

    port = configured_daemon_port(default_port)
    url = protocol.http_url(protocol.DEFAULT_DAEMON_HOST, port, protocol.MCP_ROUTE)
    return url, protocol.DEFAULT_DAEMON_HOST, port, False


def configured_daemon_port(default_port: Callable[[], int] | None = None) -> int:
    """``DAECORE_DAEMON_PORT``, else ``default_port()``, else 7424.

    A malformed ``DAECORE_DAEMON_PORT`` raises ``ValueError``.
    """
    raw_port = os.environ.get("DAECORE_DAEMON_PORT", "").strip()
    if not raw_port:
        return protocol.DEFAULT_DAEMON_PORT if default_port is None else default_port()
    try:
        port = int(raw_port)
    except ValueError as exc:
        raise ValueError("DAECORE_DAEMON_PORT must be an integer port") from exc
    if not 1 <= port <= 65535:
        raise ValueError("DAECORE_DAEMON_PORT must be between 1 and 65535")
    return port


def _resolve_daemon_url() -> tuple[str, str, int, bool]:
    return resolve_daemon_url(daecore_home())


def tcp_alive(host: str, port: int, timeout: float = 2.0) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def read_daemon_health(
    host: str,
    port: int,
    timeout: float = 1.0,
    *,
    secret: str | None = None,
) -> dict | None:
    """Read the health document, native-free.

    Without ``secret`` the daemon serves the public identity tier only; with
    the current run's attach secret a ticket is minted first and the full
    document is served. A listener that fails the challenge yields ``None``.
    """
    headers = None
    if secret:
        headers = credential_header(host, port, secret, timeout=max(0.1, timeout))
        if headers is None:
            return None
    request = _build_request(
        protocol.http_url(host, port, protocol.HEALTH_ROUTE), headers=headers, method='GET',
    )
    try:
        with urlopen(request, timeout=max(0.1, timeout)) as response:  # noqa: S310
            if int(response.status) != 200:
                return None
            payload = json.loads(response.read(65_536).decode('utf-8'))
    except (OSError, UnicodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


# A failed identity-proof read is retried after this pause while its budget lasts.
_PROOF_RETRY_PAUSE_SEC = 0.2


def await_daemon_health(
    host: str,
    port: int,
    *,
    timeout: float,
    read: Callable[..., dict | None] | None = None,
) -> dict | None:
    """The health document for an identity proof that may stop the daemon.

    A daemon busy with startup work answers ``/health`` late, so a failed read
    is retried until ``timeout`` passes instead of reading one late answer as a
    listener that never proves itself. A port nobody listens on ends the wait
    at once. ``read`` is the single-attempt reader, ``read_daemon_health`` by
    default.
    """
    read = read_daemon_health if read is None else read
    deadline = time.monotonic() + timeout
    while True:
        health = read(host, port, timeout=max(0.1, deadline - time.monotonic()))
        # The liveness probe and the pause before the next read spend the same budget.
        spare = deadline - time.monotonic() - _PROOF_RETRY_PAUSE_SEC
        if health is not None or spare <= 0 or not tcp_alive(host, port, timeout=spare):
            return health
        time.sleep(_PROOF_RETRY_PAUSE_SEC)


def health_identifies_daecore(payload: dict | None) -> bool:
    """Whether a ``/health`` document names a Daecore daemon.

    Identity is a non-empty ``version``, a ``drain`` object, and a positive
    integer ``pid``; callers compare that pid with the pidfile before trusting
    the listener.
    """
    if not isinstance(payload, dict):
        return False
    raw_pid = payload.get('pid')
    return (
        isinstance(payload.get('version'), str)
        and bool(payload.get('version'))
        and isinstance(payload.get('drain'), dict)
        and not isinstance(raw_pid, bool)
        and isinstance(raw_pid, int)
        and raw_pid > 0
    )


def _local_daemon_identity(host: str, port: int) -> bool:
    """Prove the local listener and pidfile describe one Daecore process."""
    health = read_daemon_health(host, port)
    if not health_identifies_daecore(health):
        return False
    record = _read_pidfile_record()
    if record is None or record.get('kind') != 'current':
        return False
    fields = record.get('fields')
    if not isinstance(fields, dict):
        return False
    raw_pid = fields.get('pid')
    if (
        isinstance(raw_pid, bool)
        or not isinstance(raw_pid, int)
        or raw_pid <= 0
        or health.get('pid') != raw_pid
    ):
        return False
    if 'host' in fields or 'port' in fields:
        try:
            published_host = str(fields['host'])
            raw_port = fields['port']
            if isinstance(raw_port, bool):
                return False
            published_port = int(raw_port)
        except (KeyError, TypeError, ValueError, OverflowError):
            return False
        if not same_daemon_endpoint(
            host, port, published_host, published_port,
        ):
            return False
    return True


def same_daemon_endpoint(
    requested_host: str,
    requested_port: int,
    published_host: str,
    published_port: int,
) -> bool:
    """Match the published bind without substituting another loopback listener."""
    try:
        equal_port = (not isinstance(requested_port, bool) and not isinstance(published_port, bool)
                      and int(requested_port) == int(published_port))
    except (TypeError, ValueError, OverflowError):
        return False
    if not equal_port:
        return False

    def _host(value: str) -> str:
        return str(value).strip().strip('[]').rstrip('.').casefold()

    requested = _host(requested_host)
    published = _host(published_host)
    return requested == published


def _usable_attach_token(value) -> bool:
    """Whether a pidfile value is safe to place in an HTTP header."""
    if not isinstance(value, str) or not value:
        return False
    try:
        value.encode('ascii')
    except UnicodeEncodeError:
        return False
    return True


def attachment_credentials(
    host: str,
    port: int,
    *,
    states: tuple[str, ...] = (protocol.PIDFILE_STATE_RUNNING,),
    expected_pid: int | None = None,
    timeout: float | None = None,
) -> tuple[str, int, str] | None:
    """Return credentials only for the daemon named by one pidfile snapshot.

    A stale pidfile plus a newly occupied port is not identity. Verify the
    listener's health PID against the PID from this same document before any
    ticket derived from the secret can leave the relay. ``states`` is the set
    of pidfile states the caller accepts: leases need a running daemon, while
    frame credentials also cover a draining one. With ``timeout`` the health
    read waits out a busy daemon for that long; without it one read answers.
    """
    record = _read_pidfile_record()
    if (
        record is None
        or record.get("kind") != "current"
        or record.get("state") not in states
    ):
        return None
    fields = record.get("fields")
    if not isinstance(fields, dict):
        return None
    try:
        published_host = str(fields["host"])
        raw_port = fields["port"]
        if isinstance(raw_port, bool):
            raise ValueError("boolean port")
        published_port = int(raw_port)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    token = fields.get("attach_token")
    if (
        not published_host.strip()
        or not 1 <= published_port <= 65535
        or not same_daemon_endpoint(host, port, published_host, published_port)
        or not _usable_attach_token(token)
    ):
        return None
    raw_pid = fields.get("pid")
    if isinstance(raw_pid, bool) or not isinstance(raw_pid, int) or raw_pid <= 0:
        return None
    if expected_pid is not None and raw_pid != expected_pid:
        return None
    health = (
        read_daemon_health(published_host, published_port)
        if timeout is None
        else await_daemon_health(published_host, published_port, timeout=timeout)
    )
    if not health_identifies_daecore(health) or health.get("pid") != raw_pid:
        return None
    return published_host, published_port, token


# Attach secret per daemon endpoint. Filled from one proved pidfile snapshot
# (``attachment_credentials`` binds the health PID to the document) and
# forgotten on a typed 401 so the next frame re-reads the pidfile once. A
# draining daemon still answers its drain gate only to an authenticated
# frame, so the secret resolves for ``draining`` records too; lease
# acquisition keeps its ``running``-only rule.
_SECRET_CACHE: dict[tuple[str, int], str] = {}
_SECRET_STATES = (protocol.PIDFILE_STATE_RUNNING, protocol.PIDFILE_STATE_DRAINING)


def daemon_secret_for(
    host: str, port: int, *, expected_pid: int | None = None, timeout: float | None = None,
) -> str | None:
    """The attach secret for the running or draining daemon proven at ``host:port``.

    First-party control callers (replace, maintenance fence, retrieval) mint
    their tickets from this; it applies the same pidfile-to-health identity
    proof the relay applies before any credential leaves the process.
    Destructive callers supply ``expected_pid`` to bind that proof to the
    process they captured before asking it to drain, and their proof budget
    as ``timeout`` so a busy daemon is waited out rather than left unproven.
    """
    credentials = attachment_credentials(
        host, port, states=_SECRET_STATES, expected_pid=expected_pid, timeout=timeout,
    )
    return None if credentials is None else credentials[2]


def _secret_credential(host: str, port: int) -> str | None:
    key = (host, port)
    secret = _SECRET_CACHE.get(key)
    if secret is None:
        credentials = attachment_credentials(host, port, states=_SECRET_STATES)
        if credentials is None:
            return None
        secret = credentials[2]
        _SECRET_CACHE[key] = secret
    return secret


def _forget_secret(host: str, port: int) -> None:
    _SECRET_CACHE.pop((host, port), None)


def read_runtime_pointer(link: Path, *, max_bytes: int | None = None) -> Path | None:
    """Read ``runtime/current``: a symlink (POSIX) or a UTF-8 text marker (Windows).

    A broken symlink still yields its dead target so a caller can classify the
    install as broken rather than absent. An empty marker, a directory, or an
    unreadable file is ``None``. Relative symlinks are relative to the pointer's
    parent; text markers must contain an absolute path.
    """
    try:
        if file_probe.path_is_symlink(link):
            value = os.readlink(link)
            if max_bytes is not None and len(value.encode('utf-8')) > max_bytes:
                return None
            target = Path(value)
            return target if target.is_absolute() else link.parent / target
        if file_probe.path_is_file(link):
            if max_bytes is None:
                text = link.read_text(encoding="utf-8").strip()
            else:
                with link.open('rb') as handle:
                    raw = handle.read(max_bytes + 1)
                if len(raw) > max_bytes:
                    return None
                text = raw.decode('utf-8').strip()
            target = Path(text) if text else None
            return target if target is not None and target.is_absolute() else None
    except (OSError, ValueError):
        return None
    return None


def _installed_sites(root: Path) -> list[Path]:
    """Venv layouts, without hiding an unreadable directory as an empty one."""
    sites = [root / "Lib" / "site-packages"]
    for base in ("lib", "lib64"):
        try:
            children = list((root / base).iterdir())
        except FileNotFoundError:
            continue
        sites.extend(
            path / "site-packages" for path in sorted(children)
            if path.name.startswith("python") and file_probe.path_is_dir(path)
        )
    return sites


def installed_package_root(runtime_root: Path) -> Path | None:
    """The one installed ``daecore`` package tree under a runtime, found without
    trusting distribution metadata."""
    try:
        root = Path(runtime_root).expanduser().resolve()
        sites = list(dict.fromkeys(
            site.resolve() for site in _installed_sites(root)
            if file_probe.path_is_file(site / "daecore" / "__init__.py")
        ))
        if len(sites) != 1:
            return None
        package = (sites[0] / "daecore").resolve()
        return package if package.is_relative_to(root) else None
    except (OSError, ValueError, RuntimeError):
        return None


def installed_distribution_evidence(runtime_root: Path) -> tuple[Path, str, str] | None:
    """``(package_root, version, RECORD)`` for the single complete Daecore
    distribution under a runtime, or ``None``."""
    package_root = installed_package_root(runtime_root)
    if package_root is None:
        return None
    try:
        dist_dirs = [
            path for path in package_root.parent.iterdir()
            if path.name.startswith("daecore-") and path.name.endswith(".dist-info") and file_probe.path_is_dir(path)
        ]
        if len(dist_dirs) != 1 or not dist_dirs[0].resolve().is_relative_to(runtime_root.resolve()):
            return None
        metadata_text = (dist_dirs[0] / "METADATA").read_text(encoding="utf-8")
        record = (dist_dirs[0] / "RECORD").read_text(encoding="utf-8")
    except (OSError, ValueError, RuntimeError):
        return None
    version = next(
        (
            line.partition(":")[2].strip()
            for line in metadata_text.splitlines()
            if line.lower().startswith("version:")
        ),
        "",
    )
    if not version:
        return None
    return package_root, version, record


def venv_base_python(runtime_root: Path) -> Path | None:
    """Read the venv's base interpreter without executing a redirector."""
    try:
        entries = dict(
            (key.strip().lower(), value.strip())
            for line in (runtime_root / 'pyvenv.cfg').read_text(encoding='utf-8').splitlines()
            for key, sep, value in (line.partition('='),) if sep
        )
        home = Path(entries.get('home', ''))
        if not home.is_absolute():
            return None
        version = entries.get('version_info') or entries.get('version', '')
        parts = version.split('.')
        versioned = (f'python{parts[0]}.{parts[1]}',) if len(parts) >= 2 and all(part.isdigit() for part in parts[:2]) else ()
        names = ('python.exe',) if os.name == 'nt' else (*versioned, 'python', 'python3')
        for name in names:
            candidate = home / name
            if file_probe.path_is_file(candidate):
                base = candidate.resolve()
                if not file_probe.path_exists(base.parent / 'pyvenv.cfg') and not file_probe.path_exists(base.parent.parent / 'pyvenv.cfg'):
                    return base
    except (OSError, ValueError, RuntimeError, UnicodeError):
        pass
    return None


def runtime_target_problem(target: Path, runtime_root: Path) -> str | None:
    """The structural launch predicate; None means an intact, anchored runtime.

    The entry stub duplicates this stdlib rule. Shared fixture tests bind the
    two implementations; neither imports or executes a candidate's package.
    """
    try:
        if not target.is_absolute():
            return "target path is not absolute"
        if target.name.endswith(".gc-tmp"):
            return "target is a retired runtime"
        # Resolve the home, but do not allow a runtime-directory junction to
        # move the authority boundary outside it.
        root = runtime_root.parent.resolve() / runtime_root.name
        resolved = target.resolve()
        if resolved.parent != root or not resolved.name.startswith("daecore-"):
            return "target is not an immediate managed runtime child"
        if resolved.name.endswith(".gc-tmp"):
            return "target is a retired runtime"
        if not file_probe.path_is_dir(resolved):
            return "target directory is missing"
        binaries = (
            ("Scripts/python.exe", "Scripts/daecore.exe", "Scripts/daecore-mcp.exe")
            if os.name == "nt" else ("bin/python", "bin/daecore", "bin/daecore-mcp")
        )
        missing = [name for name in binaries if not file_probe.path_is_file(resolved / name)]
        if missing:
            return "missing " + ", ".join(missing)
        if venv_base_python(resolved) is None:
            return "pyvenv.cfg does not name an available base interpreter"
        evidence = installed_distribution_evidence(resolved)
        if evidence is None:
            return "installed package or unique versioned distribution metadata is unavailable"
        if not evidence[2].strip():
            return "distribution RECORD is empty"
    except (OSError, ValueError, RuntimeError) as exc:
        return f"target cannot be inspected ({diagnostics.exception_reason(exc)})"
    return None


def _names_runtime_entry(target: Path, runtime_root: Path) -> bool:
    """Whether a recorded update target is an entry of this home's runtime directory.

    A relative or uninspectable path counts as one, so damaged evidence is
    never read as a fresh install.
    """
    try:
        if not target.is_absolute():
            return True
        # Evidence is what the receipt names, even when that entry is now
        # an escaping link. Launch validity is a separate resolved-path check.
        if target.parent == runtime_root:
            return True
        root = runtime_root.parent.resolve() / runtime_root.name
        return target.parent.resolve() == root or target.resolve().parent == root
    except (OSError, ValueError, RuntimeError):
        return True


def _managed_evidence_mtime(home: Path) -> int | None:
    """Newest surviving managed evidence, or None when ordering is unprovable."""
    root = home / "runtime"
    timestamps: list[int] = []
    root_present = False
    try:
        for path in (root, root / "current", home / "update-state.json"):
            try:
                stamp = path.lstat().st_mtime_ns
            except FileNotFoundError:
                continue
            timestamps.append(stamp)
            if path == root:
                root_present = True
        try:
            entries = list(root.iterdir())
        except FileNotFoundError:
            if root_present:
                return None  # a broken directory link or a concurrent removal
            entries = []
        timestamps.extend(
            path.lstat().st_mtime_ns for path in entries
            if path.name.startswith("daecore-")
        )
    except OSError:
        return None
    return max(timestamps, default=None)


class DaemonRuntimeError(RuntimeError):
    """A managed installation cannot safely select its serving runtime."""


class RuntimeSelection:
    """One observation: a managed target, a fresh install, or a refusal."""

    def __init__(
        self, target: Path | None, managed: bool, problems: tuple[str, ...] = (),
        evidence_mtime: int | None = None,
    ):
        self.target = target
        self.managed = managed
        self.problems = problems
        self.evidence_mtime = evidence_mtime

    def require_target(self) -> Path | None:
        """Return the serving target, or None only for an unmanaged install."""
        if self.target is None and self.managed:
            raise DaemonRuntimeError(
                self.refusal() + ". To repair, restore access to unreadable managed state, "
                "reinstall the Daecore launcher from a valid package source, then run `daecore update`."
            )
        return self.target

    def refusal(self) -> str:
        return "No intact managed runtime is available: " + "; ".join(self.problems)


def select_runtime(home: Path, *, skip_current: bool = False) -> RuntimeSelection:
    """Select current, the committed update target, then newest verified eligible runtime.

    An existing current entry, a named update target, or unreadable managed
    state commits this installation to managed code. With no such evidence,
    stray candidate directories belong to an uncommitted first update and
    cannot displace the seed. Mtime orders the final scan; names break ties
    in ascending order. Custody skips current when looking for its repair.
    """
    root = home / "runtime"
    current = root / "current"
    problems: list[str] = []
    managed = False
    try:
        current.lstat()
    except FileNotFoundError:
        problems.append("runtime/current: missing")
    except OSError as exc:
        managed = True
        problems.append(f"runtime/current: unreadable ({diagnostics.exception_reason(exc)})")
    else:
        managed = True
        if not skip_current:
            target = read_runtime_pointer(current)
            problem = runtime_target_problem(target, root) if target is not None else "unreadable or invalid pointer"
            if problem is None:
                return RuntimeSelection(target.resolve(), True)
            problems.append(f"runtime/current: {problem}")

    update_target = None
    try:
        payload = json.loads((home / "update-state.json").read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("not a JSON object")
        raw = payload.get("runtime_target")
        if raw is not None and not isinstance(raw, str):
            raise ValueError("runtime_target is not a path")
        # Every installation's release check records the interpreter it runs
        # from here, managed or not. Only an entry of this home's runtime
        # directory commits the installation to managed code.
        if raw and raw.strip() and _names_runtime_entry(Path(raw), root):
            update_target = Path(raw)
            managed = True
    except FileNotFoundError:
        # A dangling receipt link is damaged evidence, not a fresh install.
        try:
            (home / "update-state.json").lstat()
        except FileNotFoundError:
            problems.append("update-state.json: missing")
        except OSError as exc:
            managed = True
            problems.append(f"update-state.json: unreadable ({diagnostics.exception_reason(exc)})")
        else:
            managed = True
            problems.append("update-state.json: broken link")
    except (OSError, ValueError) as exc:
        managed = True
        problems.append(f"update-state.json: unreadable or malformed ({diagnostics.exception_reason(exc)})")
    if update_target is not None:
        problem = runtime_target_problem(update_target, root) or runtime_use.runtime_fallback_problem(update_target)
        if problem is None:
            return RuntimeSelection(update_target.resolve(), True)
        problems.append(f"update-state.json runtime_target: {problem}")

    try:
        entries = [path for path in root.iterdir() if path.name.startswith("daecore-")]
    except FileNotFoundError:
        entries = []
        try:
            root.lstat()
        except FileNotFoundError:
            pass
        except OSError:
            managed = True
        else:
            managed = True
    except OSError as exc:
        managed = True
        problems.append(f"runtime/daecore-*: directory unreadable ({diagnostics.exception_reason(exc)})")
        return RuntimeSelection(None, managed, tuple(problems), _managed_evidence_mtime(home))
    if not managed:
        return RuntimeSelection(None, False)
    candidates = []
    for path in entries:
        try:
            candidates.append((-path.lstat().st_mtime_ns, path.name, path))
        except OSError as exc:
            problems.append(f"runtime/{path.name}: unreadable ({diagnostics.exception_reason(exc)})")
    for _mtime, _name, target in sorted(candidates):
        problem = runtime_target_problem(target, root) or runtime_use.runtime_fallback_problem(target)
        if problem is None:
            return RuntimeSelection(target.resolve(), True)
        problems.append(f"runtime/{target.name}: {problem}")
    problems.append("runtime/daecore-*: no verified eligible candidate")
    return RuntimeSelection(None, True, tuple(problems), _managed_evidence_mtime(home))


def _current_runtime_python(selection: RuntimeSelection) -> Path | None:
    """Select the managed interpreter; only a seed-only install returns None.

    Broken or unreadable managed state is never permission to run the seed's
    package. Runtime selection and its repair policy have this single owner.
    """
    target = selection.require_target()
    return target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python') if target else None


@contextlib.contextmanager
def _spawn_process_handle(pid: int):
    """Pin a Windows process object for identity checks and termination."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4)]
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    handle = kernel.OpenProcess(0x00100000 | 0x1000 | 1, False, pid)
    if not handle:
        if ctypes.get_last_error() == 87:
            raise ProcessLookupError(pid)
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(value) for value in times)):
            raise ctypes.WinError(ctypes.get_last_error())
        start = str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
        yield kernel, handle, start
    finally:
        kernel.CloseHandle(handle)


def process_start_token(pid: int) -> str | None:
    """A start token, empty for a confirmed exit, or None if unobservable."""
    try:
        if os.name == 'nt':
            with _spawn_process_handle(pid) as (kernel, handle, start):
                return '' if kernel.WaitForSingleObject(handle, 0) == 0 else start
        if sys.platform == 'darwin':
            import ctypes
            import errno

            # proc_pidinfo(PROC_PIDTBSDINFO), from sys/proc_info.h.
            class BsdInfo(ctypes.Structure):
                _fields_ = [
                    ('flags', ctypes.c_uint32), ('status', ctypes.c_uint32),
                    ('exit_status', ctypes.c_uint32), ('pid', ctypes.c_uint32),
                    ('parent', ctypes.c_uint32), ('credentials', ctypes.c_uint32 * 7),
                    ('command', ctypes.c_char * 16), ('name', ctypes.c_char * 32),
                    ('terminal', ctypes.c_uint32 * 6),
                    ('start_seconds', ctypes.c_uint64), ('start_microseconds', ctypes.c_uint64),
                ]

            library = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
            query = library.proc_pidinfo
            query.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
            query.restype = ctypes.c_int
            info = BsdInfo()
            if query(pid, 3, 0, ctypes.byref(info), ctypes.sizeof(info)) != ctypes.sizeof(info):
                # It answers ESRCH once the process is gone and reaped.
                return '' if ctypes.get_errno() == errno.ESRCH else None
            if info.status == 5:  # SZOMB
                return ''
            if info.pid != pid or not info.start_seconds or info.start_microseconds >= 1_000_000:
                return None
            return str(info.start_seconds * 1_000_000 + info.start_microseconds)
        # Linux start ticks plus boot identity survive PID reuse and reboot.
        stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if stat[0] == 'Z':
            return ''
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip() + ':' + stat[19]
    except ProcessLookupError:
        return ''
    except (OSError, ValueError, IndexError):
        if os.name != 'nt':
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return ''
            except OSError:
                pass
        # A failed Windows OpenProcess/GetProcessTimes query is not proof of
        # exit. The handle helper reports only ERROR_INVALID_PARAMETER as gone.
        return None


def valid_process_start_token(token) -> bool:
    """Only a native token can prove that a pidfile names another incarnation."""
    if not isinstance(token, str):
        return False
    ticks = token
    if os.name != 'nt' and sys.platform != 'darwin':
        boot, separator, ticks = token.partition(':')
        try:
            if not separator or str(uuid.UUID(boot)) != boot:
                return False
        except ValueError:
            return False
    return (
        0 < len(ticks) <= 20 and ticks.isascii() and ticks.isdecimal()
        and str(int(ticks)) == ticks and 0 < int(ticks) < 2**64
    )


def stop_process(pid: int, start: str, *, timeout: float) -> bool:
    """Stop the process ``pid`` that started at ``start``; True once it is gone.

    The process is pinned before it is signalled, by a handle on Windows and a
    pidfd on Linux, and its start token is rechecked through that pin, so a
    PID that now names another process is never signalled: the process
    ``start`` names has already exited. Where nothing can pin it (macOS, or a
    kernel without pidfds) no signal is safe, so its exit is only awaited. An
    unobservable token signals nothing.
    """
    import signal

    if os.name == 'nt':
        try:
            with _spawn_process_handle(pid) as (kernel, handle, observed):
                if observed != start or kernel.WaitForSingleObject(handle, 0) == 0:
                    return True
                kernel.TerminateProcess(handle, 1)
                return kernel.WaitForSingleObject(handle, int(timeout * 1000)) == 0
        except ProcessLookupError:
            return True
        except OSError:
            return False
    pin = None
    try:
        if hasattr(os, 'pidfd_open'):
            try:
                pin = os.pidfd_open(pid)
            except ProcessLookupError:
                return True
            except OSError:
                pass
        if pin is not None:
            import select

            observed = process_start_token(pid)
            if observed is None:
                return False
            if observed != start:
                return True
            signal.pidfd_send_signal(pin, signal.SIGTERM)
            return bool(select.select([pin], [], [], timeout)[0])
        deadline = time.monotonic() + timeout
        while process_start_token(pid) in (start, None):
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.1)
        return True
    except ProcessLookupError:
        return True
    except OSError:
        return False
    finally:
        if pin is not None:
            os.close(pin)
