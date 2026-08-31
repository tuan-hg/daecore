"""MCP launcher for a Daecore source checkout.

MCP configs call this script through any suitable Python executable
instead of depending on a generated virtualenv console script.

Path resolution:
  - Wheel-shipped console script: `daecore-mcp` entrypoint runs
    `daecore.scripts.mcp_launcher:main` from the installed package.
  - Source checkout: `<repo>/src/daecore/scripts/mcp_launcher.py` or
    the repo-root convenience copy `<repo>/scripts/mcp_launcher.py`
    may be invoked directly with any Python interpreter.

Strategy: anchor DAECORE_ROOT on the directory that contains the
`src/daecore/` package. The package import path and chdir target both follow
from DAECORE_ROOT, so the launcher works regardless of checkout depth. Runtime
configuration resolves independently from `<home>/daecore.toml`.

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

import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

_DAEMON_PYVENV_LAUNCHER: str | None = None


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
    src_root = daecore_root / "src"
    globals()["DAECORE_ROOT"] = daecore_root
    globals()["SRC_ROOT"] = src_root
    _prepend_pythonpath(src_root)
    os.chdir(daecore_root)


def _remove_pythonpath_entry(env: dict[str, str], path: Path) -> None:
    """Remove one source path from an env copy's PYTHONPATH."""
    existing = env.get("PYTHONPATH")
    if not existing:
        return
    target = str(path)
    kept = [part for part in existing.split(os.pathsep) if part and not _paths_match(part, target)]
    if kept:
        env["PYTHONPATH"] = os.pathsep.join(kept)
    else:
        env.pop("PYTHONPATH", None)


def _daecore_home() -> Path:
    from daecore.paths import home
    return home()


def _pidfile_path() -> Path:
    return _daecore_home() / "daemon.pid"


def _spawn_lock_path() -> Path:
    # The launch race is user-wide, just like the lifecycle lease. Keeping
    # this lock inside DAECORE_HOME lets a post-purge client recreate the home
    # before the external uninstall tombstone refuses its child. Use the same
    # non-removable control namespace so home overrides cannot create parallel
    # spawn domains and a refused startup remains genuinely write-free there.
    from daecore.daemon.lifecycle_gate import lifecycle_control_dir

    return lifecycle_control_dir() / "spawn.lock"


def _update_lock_path() -> Path:
    return _daecore_home() / "update.lock"


def _read_update_lock_state() -> dict | None:
    """Return parsed `update.lock` JSON state, or None if absent/corrupt.

    Never mutates or removes the file -- the OS-held lock
    (`update.acquire_update_lock`) is the only party allowed to
    release it; a reader that unlinked on a parse miss could let a second
    updater create+lock a NEW inode while the first is still mid-install.
    """
    try:
        return json.loads(_update_lock_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _update_lock_pid_is_alive(pid: int) -> bool:
    """Liveness probe for the pid recorded in `update.lock`'s JSON state.

    Mirrors `daecore.daemon.filelock.pid_is_alive` --
    duplicated rather than imported. This launcher is a thin, stdlib-only
    script that must never import daemon modules, and the daemon-side
    reader must not import this launcher script either, so each side
    keeps its own copy; keep the two bodies in sync if either changes.

    Deliberately separate from `_process_alive` (used for the daemon pidfile arm
    trust, below): that helper requests PROCESS_QUERY_LIMITED_INFORMATION
    and treats a Windows ACCESS_DENIED as "alive" -- a carve-out for
    daemons a sandboxed MCP host cannot inspect. An update-lock holder is
    always this host's own spawned updater (same user), so the minimal
    SYNCHRONIZE right is enough and a plain OpenProcess failure means
    dead; no ACCESS_DENIED carve-out applies here.

    Windows: `OpenProcess(SYNCHRONIZE, False, pid)` -- a nonzero handle
    means the pid is a live process (closed immediately; this is a probe,
    not a retained handle). Never `os.kill` on Windows: signal 0 there can
    actually terminate the target instead of merely probing it.

    POSIX: `os.kill(pid, 0)` -- `ProcessLookupError` means the pid is
    gone, `PermissionError` means it exists but signaling it needs a
    privilege this process lacks (still alive), and a clean return also
    means alive.
    """
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        synchronize = 0x00100000  # SYNCHRONIZE -- minimal right, just probing liveness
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


def _update_in_progress() -> bool:
    """True while `daecore update` holds the update lock with a live pid.

    A host launching a relay mid-update would re-lock the very executables
    the updater must replace (relays respawn within seconds of a sweep —
    observed live), failing the install with EPERM. Hosts get a clean
    refusal instead and reconnect after the update finishes.

    In-progress is decided by the lock's JSON state, never by mtime: the
    lock reads as held IFF its ``state`` is ``"active"`` AND the recorded
    pid is still alive (`_update_lock_pid_is_alive`). A crashed updater
    leaves `state: active` behind with a pid that no longer runs -- the OS
    already released the file lock when that process died, so this reads
    False, and the file is NEVER unlinked here: the lock's own acquire/
    release protocol (`update.acquire_update_lock`/`HeldFileLock`) owns
    its lifecycle end to end, and a reader that deleted it could let a
    second updater create+lock a NEW inode while the first is still
    installing -- the exact race an OS-held lock exists to prevent. An
    idle, absent, or unparseable lock also reads False.
    """
    state = _read_update_lock_state()
    if not isinstance(state, dict) or state.get("state") != "active":
        return False
    try:
        pid = int(state.get("pid"))
    except (TypeError, ValueError):
        return False
    return _update_lock_pid_is_alive(pid)


def _read_pidfile():
    """Return the classified pidfile record, or None if absent / corrupt.

    Preserve ``kind`` instead of flattening to fields: current records may be
    adopted, while legacy/newer records are replacement-only evidence. Losing
    that label would let a future schema silently inherit this runtime's trust.
    Tolerates a partial file because publication is write-then-rename.
    """
    try:
        from daecore.daemon.pidfile import read_pidfile

        parsed = read_pidfile(_pidfile_path())
    except (OSError, ValueError, ImportError):
        return None
    return parsed


def _ensure_mcp_path(url: str) -> str:
    """Normalise a daemon URL to include the /mcp path.

    If the URL has no path or just '/', append '/mcp'. URLs that already
    carry a path (e.g. '/mcp', '/v1/mcp') are returned unchanged — the
    operator may proxy the MCP endpoint under a non-default prefix and
    that decision must be respected.
    """
    from urllib.parse import urlparse, urlunparse
    parsed = urlparse(url)
    if parsed.path in ('', '/'):
        return urlunparse(parsed._replace(path='/mcp'))
    return url


def _resolve_daemon_url() -> tuple[str, str, int, bool]:
    """Return `(url, host, port)` for the daemon to probe / proxy.

    Order: env override → pidfile → defaults. Fallback matters when
    no daemon is running yet — the launcher needs a target for the
    spawn it's about to start, and the daemon's default port has to
    match where the launcher will probe. The final boolean marks an
    explicit URL override, which is trusted as an operator decision.

    Explicit URLs are normalised: a bare root URL such as
    ``http://127.0.0.1:7424`` or ``http://127.0.0.1:7424/`` has '/mcp'
    appended so the native-free relay POSTs to the correct endpoint instead
    of receiving a 404 from the root handler.
    """
    explicit_url = _env_get('DAECORE_DAEMON_URL')
    if explicit_url:
        host, port = _parse_host_port(explicit_url)
        normalized = _ensure_mcp_path(explicit_url)
        return normalized, host, port, True

    pidfile_record = _read_pidfile()
    pidfile = None if pidfile_record is None else pidfile_record.fields
    if pidfile and "host" in pidfile and "port" in pidfile:
        try:
            host = str(pidfile["host"])
            raw_port = pidfile["port"]
            if isinstance(raw_port, bool):
                raise ValueError('boolean port')
            port = int(raw_port)
            if not host or not 1 <= port <= 65535:
                raise ValueError('invalid endpoint')
        except (TypeError, ValueError):
            pass
        else:
            from daecore._http_endpoint import http_url

            return http_url(host, port, '/mcp'), host, port, False

    host = "127.0.0.1"
    raw_port = _env_get('DAECORE_DAEMON_PORT')
    if isinstance(raw_port, bool):
        raise ValueError('DAECORE_DAEMON_PORT must be an integer port')
    port = int(raw_port)
    if not 1 <= port <= 65535:
        raise ValueError('DAECORE_DAEMON_PORT must be between 1 and 65535')
    from daecore._http_endpoint import http_url

    return http_url(host, port, '/mcp'), host, port, False


def _parse_host_port(url: str) -> tuple[str, int]:
    """Extract `(host, port)` from a `http://host:port/...` URL."""
    from urllib.parse import urlparse
    parsed = urlparse(url)
    if parsed.scheme not in {'http', 'https'} or parsed.hostname is None:
        raise ValueError('daemon URL must be an absolute http(s) URL')
    try:
        port = parsed.port if parsed.port is not None else 7424
    except ValueError as exc:
        raise ValueError('daemon URL carries an invalid port') from exc
    if not 1 <= port <= 65535:
        raise ValueError('daemon URL port must be between 1 and 65535')
    return parsed.hostname, port


def _tcp_alive(host: str, port: int, timeout: float = 2.0) -> bool:
    """TCP-probe the daemon bind. Cheaper than an MCP handshake."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _paths_match(left: str | Path, right: str | Path) -> bool:
    """Compare paths robustly across symlinks and missing files."""
    try:
        return Path(left).expanduser().resolve() == Path(right).expanduser().resolve()
    except OSError:
        return Path(left).expanduser() == Path(right).expanduser()


def _same_python_environment(executable: str) -> bool:
    """Return true when a daemon Python belongs to the expected runtime.

    When an update flips ``runtime/current`` to a side-by-side venv, that
    runtime becomes the expected daemon owner. Falling back to the launcher's
    own interpreter in that state would keep an old daemon trusted forever.
    """
    daemon_python = Path(executable)
    expected_runtime_python = _current_target_python()
    expected_python = (
        Path(expected_runtime_python)
        if expected_runtime_python is not None
        else Path(sys.executable)
    )
    if _paths_match(daemon_python, expected_python):
        return True
    if os.name == "nt":
        python_bins = {"python.exe", "pythonw.exe"}
        if daemon_python.name.lower() in python_bins and expected_python.name.lower() in python_bins:
            return _paths_match(daemon_python.parent, expected_python.parent)
    return False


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


def _windows_process_handle_with_error(pid: int):
    """Query-only Windows process handle plus the OpenProcess error code."""
    return _open_windows_process(pid, _PROCESS_QUERY_LIMITED_INFORMATION)


def _windows_liveness_handle_with_error(pid: int):
    """Waitable Windows process handle plus the OpenProcess error code.

    SYNCHRONIZE rides along with the query right because deciding liveness
    requires waiting on the process object, not merely opening it.
    """
    return _open_windows_process(
        pid, _PROCESS_QUERY_LIMITED_INFORMATION | _SYNCHRONIZE
    )


def _windows_process_handle(pid: int):
    """Best-effort Windows process handle for executable lookup."""
    handle, _error = _windows_process_handle_with_error(pid)
    return handle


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


def _process_alive(pid: int) -> bool:
    """Return true when `pid` is currently alive without killing it.

    Windows keeps a process object -- and its pid -- valid while any handle to
    it remains open, so ``OpenProcess`` succeeding proves only that the pid is
    still addressable, not that the process still runs. The wait below is what
    separates the two: a signaled process object has already exited.

    Undecidable answers stay on the conservative side and report alive.
    Reporting a live daemon as dead would let a second one spawn past the
    pidfile ownership check; reporting a dead one as alive only costs a wait.
    """
    if pid <= 0:
        return False
    if os.name == "nt":
        handle, error = _windows_liveness_handle_with_error(pid)
        if not handle:
            # ERROR_ACCESS_DENIED means the process exists but this sandboxed
            # client cannot inspect it. Treat that as live and let the pidfile
            # interpreter/config checks decide whether the daemon is trusted.
            return error == 5
        try:
            exited = _windows_process_object_exited(handle)
        finally:
            _close_windows_handle(handle)
        return exited is not True
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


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

    proc_exe = Path("/proc") / str(pid) / "exe"
    try:
        return os.readlink(proc_exe)
    except OSError:
        return None


def _pidfile_claims_daemon(
    host: str,
    port: int,
    *,
    adopt_compatible: bool = False,
    health: dict | None = None,
) -> bool:
    """Verify that the pidfile describes the daemon bound on `host:port`.

    ``adopt_compatible`` (reconnect/adoption path) skips ONLY the exact
    install-fingerprint clause: a post-update daemon legitimately has a new
    fingerprint, and `_current_runtime_fingerprint()` is lru-cached to the OLD
    value in the long-lived relay — so without this the adoption would reject
    the very daemon it must adopt. Ownership is still proven by the pid being
    alive, the host/port match, the same Python environment, and the config
    match; wire-protocol compatibility is enforced separately by
    `_health_claims_compatible_runtime`. On the default path the fingerprint
    check stays exact (and is also independently enforced by
    `_health_claims_current_runtime`). When a live health observation is
    available, its PID must name the same process as this pidfile; otherwise a
    stale, recycled PID could be paired with an unrelated listener at the same
    endpoint."""
    pidfile_record = _read_pidfile()
    if pidfile_record is None or pidfile_record.kind != 'current':
        return False
    pidfile = pidfile_record.fields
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
    if not _process_alive(pid):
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
    from daecore.config.authority import authority_config_path

    expected_config = str(authority_config_path())
    if not claimed_config or not _paths_match(str(claimed_config), expected_config):
        return False
    if not adopt_compatible and not _runtime_fingerprint_matches(
        pidfile.get("runtime_fingerprint")
    ):
        return False
    return True


def _current_runtime_fingerprint() -> str | None:
    """Return the fingerprint of the runtime this launcher will serve."""
    try:
        from daecore.daemon.identity import (
            runtime_fingerprint,
            runtime_fingerprint_for_install,
        )

        target_python = _current_target_python()
        if target_python is not None:
            # A separate target install exists: its identity is the only
            # authoritative one. When resolution fails (interrupted install,
            # ambiguous or unreadable dist-info), return None — "unknown", which
            # `_runtime_fingerprint_matches` treats as a match — rather than
            # falling back to the launcher's OWN fingerprint: the launcher may
            # be a source checkout or an older seed environment, and a wrong
            # expected value would reject a healthy daemon and churn
            # kill/respawn on every relay connection.
            return runtime_fingerprint_for_install(
                Path(target_python).parent.parent,
            )
        # No separate target install: the launcher's environment IS the runtime.
        return runtime_fingerprint()
    except Exception:
        return None


def _runtime_fingerprint_matches(value) -> bool:
    """True when ``value`` describes the same installed Daecore runtime."""
    expected = _current_runtime_fingerprint()
    if expected is None:
        return True
    return isinstance(value, str) and value == expected


def _target_has_daecore(target: Path) -> bool:
    """Return True iff ``target`` contains one complete Daecore distribution.

    Defense-in-depth: ``install_side_by_side`` flips ``runtime/current`` only
    after ``pip install daecore`` succeeds, so in the standard install flow
    the pointer never references a daecore-less venv. The check guards
    operator edits, partial restores, and third-party flips that bypass the
    install primitive. The identity owner performs a filesystem-only check;
    no target code is imported or executed on this spawn path.
    """
    from daecore.daemon.identity import installed_distribution_is_valid

    return installed_distribution_is_valid(target)


def _windows_base_python_for_venv(executable: Path) -> tuple[str, str] | None:
    """Return `(base_python, pyvenv_launcher)` for a Windows venv executable.

    Windows venv ``python.exe`` / ``pythonw.exe`` are redirector stubs. Spawning
    the stub as a long-lived daemon leaves two ``daecore serve`` processes in
    ``ps``: the venv stub plus the real base interpreter. Launching the base
    interpreter directly with ``__PYVENV_LAUNCHER__`` preserves venv import
    semantics while leaving only the actual daemon process visible.
    """
    if os.name != "nt":
        return None
    launcher = executable
    if launcher.name.lower() == "python.exe":
        pythonw = launcher.with_name("pythonw.exe")
        if pythonw.is_file():
            launcher = pythonw

    pyvenv_cfg = launcher.parent.parent / "pyvenv.cfg"
    if not pyvenv_cfg.is_file():
        return None

    home_value: str | None = None
    try:
        for line in pyvenv_cfg.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip().lower() == "home":
                home_value = value.strip()
                break
    except OSError:
        return None
    if not home_value:
        return None

    base = Path(home_value) / launcher.name
    if base.is_file():
        return str(base), str(launcher)

    base_executable = getattr(sys, "_base_executable", None)
    if base_executable:
        candidate = Path(base_executable).with_name(launcher.name)
        if candidate.is_file():
            return str(candidate), str(launcher)
    return None


def _windows_daemon_python(executable: Path) -> str:
    """Choose a Windows daemon interpreter without leaving a venv stub process."""
    global _DAEMON_PYVENV_LAUNCHER
    base = _windows_base_python_for_venv(executable)
    if base is not None:
        daemon_python, launcher_hint = base
        _DAEMON_PYVENV_LAUNCHER = launcher_hint
        return daemon_python

    _DAEMON_PYVENV_LAUNCHER = None
    if executable.name.lower() == "python.exe":
        pythonw = executable.with_name("pythonw.exe")
        if pythonw.is_file():
            return str(pythonw)
    return str(executable)


def _daemon_python_executable() -> str:
    """Resolve the interpreter the spawned daemon should run under.

    Resolution order:
      1. ``runtime.current_target()`` — when ``update.install_side_by_side`` has
         pointed ``runtime/current`` at a freshly installed side-by-side
         venv, that venv's interpreter wins. Both the interpreter file
         and an importable ``daecore`` are validated before returning;
         a stale, partial, or operator-edited target silently falls
         through to step 2 rather than blocking daemon spawn.
      2. Launcher's own ``sys.executable``, with the Windows ``pythonw.exe``
         swap for detached daemons.

    Without step 1, an update can flip ``runtime/current`` to a new venv
    while every subsequent daemon spawn keeps using the launcher's
    interpreter — update reports success but the live daemon never
    actually changes version.
    """
    try:
        from daecore.daemon import runtime as _runtime
        target = _runtime.current_target()
    except Exception:
        target = None
    if target is not None:
        candidate = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if candidate.is_file() and _target_has_daecore(target):
            if os.name == "nt":
                return _windows_daemon_python(candidate)
            return str(candidate)

    launcher_python = Path(sys.executable)
    if os.name == "nt":
        return _windows_daemon_python(launcher_python)
    return sys.executable


def _current_target_python() -> str | None:
    """Return the active side-by-side runtime interpreter, if any."""
    try:
        from daecore.daemon import runtime as _runtime
        target = _runtime.current_target()
    except Exception:
        return None
    if target is None:
        return None
    candidate = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if candidate.is_file() and _target_has_daecore(target):
        return str(candidate)
    return None


def _daemon_spawn_env(daemon_python: str) -> dict[str, str]:
    """Build the detached daemon env without leaking dev source into stable runtimes."""
    env = os.environ.copy()
    launcher_hint = globals().get("_DAEMON_PYVENV_LAUNCHER")
    if os.name == "nt" and launcher_hint:
        env["__PYVENV_LAUNCHER__"] = str(launcher_hint)

    current_target_python = _current_target_python()
    target_pythonw = (
        str(Path(current_target_python).with_name("pythonw.exe"))
        if current_target_python is not None
        else None
    )
    is_current_target = (
        current_target_python is not None
        and (
            _paths_match(daemon_python, current_target_python)
            or (launcher_hint is not None and _paths_match(launcher_hint, current_target_python))
            or (
                launcher_hint is not None
                and target_pythonw is not None
                and _paths_match(launcher_hint, target_pythonw)
            )
        )
    )
    if is_current_target:
        # A side-by-side runtime is the isolation boundary. Remove the package
        # root that imported this launcher even when it arrived through
        # ``python -m daecore`` rather than direct-script bootstrap (the latter
        # is the only path that defines ``SRC_ROOT``).
        _remove_pythonpath_entry(env, Path(__file__).resolve().parents[2])
        source_root = globals().get("SRC_ROOT")
        if isinstance(source_root, Path):
            _remove_pythonpath_entry(env, source_root)
    return env


def _daemon_alive_and_trusted(
    host: str, port: int, *, explicit_url: bool, adopt_compatible: bool = False,
) -> bool:
    """TCP liveness, ownership, and HTTP health checks for daemon routing.

    ``adopt_compatible`` switches the runtime-identity gate from exact-install
    (``_health_claims_current_runtime``) to wire-protocol compatibility
    (``_health_claims_compatible_runtime``). It is True ONLY on the
    reconnect/adoption path, so an old relay can adopt a post-update daemon of
    the same protocol; the initial route + replacement decision keep the
    exact-install check so a fresh relay still evicts a stale cross-version
    daemon. Ownership (``_pidfile_claims_daemon``) is enforced either way."""
    if not _tcp_alive(host, port):
        return False
    if explicit_url:
        return True
    health_ok = (
        _health_claims_compatible_runtime if adopt_compatible
        else _health_claims_current_runtime
    )
    health = _read_daemon_health(host, port)
    return _pidfile_claims_daemon(
        host,
        port,
        adopt_compatible=adopt_compatible,
        health=health,
    ) and health_ok(health)


def _admin_endpoint(host: str, port: int, path: str) -> str:
    """Return a localhost daemon admin URL for ``path``."""
    from daecore._http_endpoint import http_url

    return http_url(host, port, path)


def _read_daemon_health(host: str, port: int, timeout: float = 2.0) -> dict | None:
    """Fetch ``/health`` from a bound daemon, returning parsed JSON if valid."""
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    request = Request(_admin_endpoint(host, port, "/health"), method="GET")
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - localhost daemon
            if response.status != 200:
                return None
            payload = json.loads(response.read(65536).decode("utf-8"))
    except (HTTPError, OSError, TimeoutError, URLError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _health_claims_daecore(payload: dict | None) -> bool:
    """True when a health payload looks like Daecore's daemon endpoint."""
    if not isinstance(payload, dict):
        return False
    drain = payload.get("drain")
    raw_pid = payload.get('pid')
    return (
        isinstance(payload.get("version"), str)
        and bool(payload.get("version"))
        and isinstance(drain, dict)
        and not isinstance(raw_pid, bool)
        and isinstance(raw_pid, int)
        and raw_pid > 0
    )


def _health_claims_current_runtime(payload: dict | None) -> bool:
    """True when daemon health is Daecore and from this installed runtime."""
    return _health_claims_daecore(payload) and _runtime_fingerprint_matches(
        payload.get("runtime_fingerprint") if isinstance(payload, dict) else None
    )


def _current_protocol_version() -> int | None:
    """This relay's wire-protocol version, or None if unavailable."""
    try:
        from daecore.daemon.identity import RELAY_PROTOCOL_VERSION
        return RELAY_PROTOCOL_VERSION
    except Exception:
        return None


def _protocol_version_matches(value) -> bool:
    """True when ``value`` is this relay's wire-protocol version."""
    expected = _current_protocol_version()
    return (
        expected is not None
        and not isinstance(value, bool)
        and isinstance(value, int)
        and value == expected
    )


def _health_claims_compatible_runtime(payload: dict | None) -> bool:
    """True when a daemon is safe to ADOPT on reconnect: a Daecore daemon whose
    relay ``protocol_version`` matches the current one.

    Unlike ``_health_claims_current_runtime`` (exact install fingerprint, used
    for the initial route + the replacement decision), this accepts a DIFFERENT
    install of the SAME wire protocol, so an old relay can adopt a post-update
    daemon in place — the relay is a transport-only proxy (tools live in the
    daemon), and the existing reconnect path already replays the handshake and
    nudges the host to re-list tools. Falls back to the exact fingerprint when
    the daemon omits ``protocol_version`` (a pre-enhancement daemon), so
    adoption never widens trust beyond the original behavior on an older
    daemon. Ownership (``_pidfile_claims_daemon``) is enforced separately by
    the caller — this only governs the runtime-identity half."""
    if not _health_claims_daecore(payload):
        return False
    pv = payload.get("protocol_version") if isinstance(payload, dict) else None
    if pv is not None:
        return _protocol_version_matches(pv)
    return _runtime_fingerprint_matches(
        payload.get("runtime_fingerprint") if isinstance(payload, dict) else None
    )


def _request_daemon_replace(
    host: str,
    port: int,
    *,
    target_version: str | None = None,
    timeout: float = 5.0,
) -> str:
    """Ask a live Daecore daemon to enter its replacement drain state.

    ``target_version`` is the validated identity of the runtime that will
    replace the daemon; the daemon compares it against its own active version
    and refuses a strictly older candidate before any drain begins. The
    identity is evidence the daemon verifies, never authority to select a
    runtime. Passing ``None`` sends a plain drain request with no candidate
    claim — the shape a transaction restoration or lifecycle shutdown uses,
    because neither replaces the daemon with a candidate it advertises.

    Returns ``'accepted'`` when the daemon acknowledged the drain,
    ``'refused'`` when it rejected the candidate as a downgrade, and
    ``'unavailable'`` when the request could not be delivered or answered.
    A refusal means the daemon was left untouched; the caller must not
    proceed to terminate it.
    """
    import json as _json
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    from daecore.daemon.identity import REPLACEMENT_REQUEST_SCHEMA

    payload: dict = {"schema": REPLACEMENT_REQUEST_SCHEMA}
    if target_version:
        payload["target_version"] = target_version
    request = Request(
        _admin_endpoint(host, port, "/admin/replace"),
        data=_json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - localhost daemon
            response.read(65536)
            return "accepted" if 200 <= response.status < 300 else "unavailable"
    except HTTPError as exc:
        return "refused" if exc.code == 409 else "unavailable"
    except (OSError, TimeoutError, URLError):
        return "unavailable"


def _pidfile_daemon_pid(
    host: str,
    port: int,
    *,
    health: dict | None = None,
) -> int | None:
    """Return a live pidfile PID bound to ``host:port``.

    When the endpoint supplied a Daecore health snapshot, its process id must
    match too. This closes the stale-pidfile/recycled-PID window before any
    destructive caller signals the process.
    """
    pidfile_record = _read_pidfile()
    if pidfile_record is None or pidfile_record.kind not in {
        'current', 'legacy', 'unsupported',
    }:
        return None
    pidfile = pidfile_record.fields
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
    if not _process_alive(pid):
        return None
    return pid


def _terminate_pid(pid: int) -> bool:
    """Best-effort termination for a daemon process proven by pidfile+health."""
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    if _wait_for_process_down(pid, timeout_sec=3.0):
        return True
    if os.name == "nt" and _terminate_pid_windows(pid):
        return _wait_for_process_down(pid, timeout_sec=3.0)
    return not _process_alive(pid)


def _wait_for_process_down(pid: int, timeout_sec: float = 3.0) -> bool:
    """Poll until a process exits."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if not _process_alive(pid):
            return True
        time.sleep(0.1)
    return not _process_alive(pid)


def _terminate_pid_windows(pid: int) -> bool:
    """Windows fallback termination when os.kill cannot stop the process."""
    if os.name != "nt":
        return False
    try:
        import ctypes
    except ImportError:
        return _taskkill_pid_windows(pid)

    process_terminate = 0x0001
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(process_terminate, False, pid)
    if handle:
        try:
            if kernel32.TerminateProcess(handle, 1):
                return True
        finally:
            kernel32.CloseHandle(handle)
    return _taskkill_pid_windows(pid)


def _taskkill_pid_windows(pid: int) -> bool:
    """Last-resort Windows process termination via taskkill."""
    if os.name != "nt":
        return False
    try:
        result = subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _wait_for_tcp_down(host: str, port: int, timeout_sec: float = 10.0) -> bool:
    """Poll until the daemon port is no longer accepting TCP connections."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if not _tcp_alive(host, port, timeout=0.5):
            return True
        time.sleep(0.1)
    return not _tcp_alive(host, port, timeout=0.5)


def _launcher_package_version() -> str | None:
    """The Daecore version the next launcher spawn would serve, or ``None``.

    A side-by-side ``runtime/current`` target wins over the package importing
    this launcher, exactly as it does in :func:`_daemon_python_executable`.
    Falling back to this distribution is correct only when no usable managed
    target exists. Unreadable target metadata returns ``None`` so a caller
    cannot terminate a daemon under a version claim for different code.
    """
    target_python = _current_target_python()
    if target_python is not None:
        from daecore.daemon.identity import runtime_version_for_install

        try:
            target_root = Path(target_python).resolve().parent.parent
        except OSError:
            return None
        observed = runtime_version_for_install(target_root)
        if observed is not None:
            return observed
        # A journaled activation binds the active receipt to one exact runtime
        # target. It is a safe repair fallback when that target's dist-info is
        # temporarily unreadable; a receipt for any other target proves
        # nothing about what restart would spawn.
        try:
            from daecore.daemon.update import read_update_state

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


def _recover_untrusted_daemon(host: str, port: int) -> bool:
    """Replace a live Daecore daemon that fails trust or health checks.

    Auto mode is shared by Codex, Claude Code, Cursor, and other MCP clients.
    A daemon from a different interpreter/config must not brick every client
    on the shared port; but the launcher also must not touch arbitrary
    localhost services. Recovery therefore requires two independent
    observations: the live endpoint identifies itself as Daecore, and the
    local pidfile names that same live PID. A stale pidfile alone never
    authorizes a signal.
    """
    health = _read_daemon_health(host, port)
    health_claims_daecore = _health_claims_daecore(health)
    if not health_claims_daecore:
        return False

    pid = _pidfile_daemon_pid(
        host,
        port,
        health=health,
    )
    if pid is None:
        return False

    print(
        f"daecore launcher: replacing daemon at {host}:{port} because it "
        "does not match the current launcher environment.",
        file=sys.stderr,
    )
    candidate_version = _launcher_package_version()
    if candidate_version is None:
        print(
            "daecore launcher: replacement refused because the active runtime "
            "version could not be verified; run `daecore update`.",
            file=sys.stderr,
        )
        return False
    if (
        _request_daemon_replace(host, port, target_version=candidate_version)
        == "refused"
    ):
        # The daemon proved it is newer than the runtime this launcher would
        # spawn. Replacing it would be a downgrade; converging the pointer is
        # the update owner's job, so leave the daemon untouched.
        print(
            "daecore launcher: the running daemon is newer than the active "
            "runtime; run `daecore update` to converge them.",
            file=sys.stderr,
        )
        return False
    if not _terminate_pid(pid):
        return False
    if not _wait_for_tcp_down(host, port):
        return False
    try:
        from daecore.daemon.pidfile import remove_pidfile

        if not remove_pidfile(_pidfile_path(), expected_pid=pid):
            return False
    except OSError:
        return False
    return True


def _wait_for_daemon(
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

    ``adopt_compatible`` is forwarded to ``_daemon_alive_and_trusted``: True on
    the reconnect/adoption path so a post-update daemon of the same protocol is
    accepted; False (default) keeps the exact-install check for fresh spawns.
    """
    deadline = time.monotonic() + timeout_sec
    tcp_seen = False
    while time.monotonic() < deadline:
        if not tcp_seen and _tcp_alive(host, port, timeout=1.0):
            tcp_seen = True
        trusted = tcp_seen and _daemon_alive_and_trusted(
            host, port, explicit_url=explicit_url, adopt_compatible=adopt_compatible,
        )
        if trusted and (explicit_url or _startup_lease_released()):
            return True
        if (
            spawned_process is not None
            and spawned_process.poll() is not None  # type: ignore[attr-defined]
        ):
            # The child can reject configuration or another startup preflight
            # before binding. Waiting the full cold-model budget after its
            # process has already exited only hides the real failure.
            if _tcp_alive(host, port, timeout=1.0):
                return _daemon_alive_and_trusted(
                    host,
                    port,
                    explicit_url=explicit_url,
                    adopt_compatible=adopt_compatible,
                )
            return False
        time.sleep(0.25)
    return False


def _startup_lease_released() -> bool:
    """Whether the local daemon finished its guarded startup publication."""
    try:
        from daecore.daemon.lifecycle_gate import (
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
            # typed maintenance refusal instead of making the launcher wait
            # until its cold-start budget expires.
            return True
        return False
    except (LifecycleGateError, OSError):
        # Readiness is a positive proof. An unreadable control lease cannot
        # turn a still-starting daemon into a successful restart or MCP route.
        return False


def _is_spawn_process_monitor(value: object) -> bool:
    """Whether a spawn result can report that its child has exited.

    Direct spawns return ``subprocess.Popen``. A Windows launcher inside a
    host Job Object uses the WMI broker and returns a PID-backed monitor with
    the same ``poll()`` boundary. Treating only ``Popen`` as a child made a
    successful broker spawn look like a maintenance refusal, so the launcher
    abandoned readiness immediately while the daemon was still starting.
    """
    return callable(getattr(value, 'poll', None))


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


def _lifecycle_disabled() -> bool:
    """True when this launcher must not proxy or spawn.

    Indeterminate fails CLOSED: the daemon this launcher would admit serves
    mutation tools and runs entry-path forget sweeps, so it must not start
    against a workspace whose fence cannot be ruled out. Recovery stays with
    the CLI (`daecore status` / `daecore enable`), which keeps its own
    fail-closed gate and reachable recovery verbs.
    """
    return _lifecycle_state() != 'enabled'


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


_BOOT_LOG_ROTATE_BYTES = 1_000_000


def _daemon_boot_log_path() -> Path:
    return _daecore_home() / "daemon-boot.log"


def _open_daemon_boot_log(cmd: list[str]):
    """Open the shared daemon boot log for a spawned daemon's stderr, or None.

    Boot failures used to be unobservable: the daemon's stderr went to
    DEVNULL, so an import error, a bind failure, a native crash, or an
    external process kill left no artifact anywhere — faulthandler,
    atexit, and the CLI crash handler all live inside the process and
    cannot record a death the process does not get to handle. Appending
    stderr to a bounded shared log makes a dead spawn diagnosable after
    the fact.

    Best-effort by design: any failure returns None and the caller falls
    back to DEVNULL — observability must never block a spawn. Rotation
    keeps one ``.1`` backup once the log passes the size cap; a failed
    rotation (Windows holds the file locked while a live daemon still
    owns the handle) degrades to appending in place. Concurrent spawns
    append to the same log; each starts with its own header line.
    """
    path = _daemon_boot_log_path()
    try:
        try:
            if path.stat().st_size > _BOOT_LOG_ROTATE_BYTES:
                os.replace(path, path.with_name(path.name + ".1"))
        except OSError:
            pass
        handle = open(path, "ab")
    except OSError:
        return None
    try:
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        handle.write(
            f"--- spawn {stamp} spawner_pid={os.getpid()} cmd={cmd}\n".encode(
                "utf-8", "replace",
            )
        )
        handle.flush()
    except OSError:
        try:
            handle.close()
        except OSError:
            pass
        return None
    return handle


def _spawn_daemon_detached(
    host: str,
    port: int,
    *,
    install_transaction_id: str | None = None,
):
    """Spawn `daecore serve` as a detached background process.

    Stdin/stdout are redirected to DEVNULL so the daemon never inherits
    the stdio MCP transport this launcher is about to use; stderr is
    appended to the shared daemon boot log so a spawn that dies before
    (or after) binding leaves a diagnosable artifact.
    On Windows, a launcher inside a host-owned Job Object delegates creation
    to the native-free WMI broker; an uncontained launcher uses ordinary
    detached creation. This prevents host teardown from killing the daemon,
    while CREATE_NEW_PROCESS_GROUP still prevents Ctrl+C from propagating.
    POSIX uses `start_new_session` for the same effect. The launcher's
    full env is forwarded so DAECORE_HOME / PYTHONPATH propagate —
    otherwise a custom-pathed launcher would spawn a daemon reading
    stale defaults.
    Returns the detached ``Popen`` handle after creating the child so the
    bounded readiness wait can stop immediately if startup exits. When
    lifecycle maintenance or a peer startup owns the external lease, returns
    its structured decision and does not create a process. ``daecore serve``
    independently acquires the STARTUP lease, closing the advisory
    check-to-spawn race.
    """
    from daecore.daemon.spawn_guard import (
        daemon_spawn_refusal,
        render_daemon_spawn_refusal,
    )

    refusal = daemon_spawn_refusal(
        install_transaction_id=install_transaction_id,
    )
    if refusal is not None:
        render_daemon_spawn_refusal(refusal)
        return refusal

    daemon_python = _daemon_python_executable()
    cmd = [
        daemon_python, "-m", "daecore.cli", "serve",
        "--host", host,
        "--port", str(port),
    ]

    spawn_env = _daemon_spawn_env(daemon_python)
    if install_transaction_id is not None:
        from daecore.daemon.uninstall_transaction import INSTALL_TRANSACTION_ENV_VAR

        spawn_env[INSTALL_TRANSACTION_ENV_VAR] = install_transaction_id

    boot_log = _open_daemon_boot_log(cmd)
    from daecore.scripts import mcp_relay

    accepted, process = mcp_relay._spawn_daemon_process(
        cmd,
        env=spawn_env,
        cwd=os.getcwd(),
        boot_log=boot_log,
    )
    if not accepted:
        raise OSError("Windows job-isolated daemon broker could not start")
    return process


def _acquire_spawn_lock(timeout_sec: float = 5.0) -> int | None:
    """Best-effort file lock so concurrent launchers don't double-spawn.

    Two launchers booting in parallel both probe → both miss → both
    spawn → second one fails to bind the port → daemon exit code 2 →
    second launcher proxies to first daemon. The lock collapses that
    race so only one launcher attempts the spawn. Stale-lock guard
    drops a lockfile older than 60s — the previous holder crashed
    without releasing.
    """
    lockfile = _spawn_lock_path()
    try:
        lockfile.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(
            f"daecore launcher: cannot create spawn lock directory "
            f"{lockfile.parent} ({exc.__class__.__name__}: {exc}).",
            file=sys.stderr,
        )
        return None
    deadline = time.monotonic() + timeout_sec
    last_permission_error: PermissionError | None = None
    while time.monotonic() < deadline:
        try:
            fd = os.open(str(lockfile), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            return fd
        except FileExistsError:
            try:
                age = time.time() - lockfile.stat().st_mtime
                if age > 60:
                    lockfile.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            time.sleep(0.1)
        except PermissionError as exc:
            # Windows can briefly deny access while another process is closing
            # or unlinking the lock. Treat that like a contended lock and keep
            # polling until the bounded acquisition deadline.
            last_permission_error = exc
            try:
                age = time.time() - lockfile.stat().st_mtime
                if age > 60:
                    lockfile.unlink(missing_ok=True)
            except OSError:
                pass
            time.sleep(0.1)
        except OSError as exc:
            print(
                f"daecore launcher: cannot acquire spawn lock {lockfile} "
                f"({exc.__class__.__name__}: {exc}).",
                file=sys.stderr,
            )
            return None
    if last_permission_error is not None:
        print(
            f"daecore launcher: cannot acquire spawn lock {lockfile} "
            f"({last_permission_error.__class__.__name__}: {last_permission_error}).",
            file=sys.stderr,
        )
    return None


def _release_spawn_lock(fd: int) -> None:
    """Close + unlink the spawn lock. Pair with `_acquire_spawn_lock`."""
    try:
        os.close(fd)
    except OSError:
        pass
    try:
        _spawn_lock_path().unlink(missing_ok=True)
    except OSError:
        pass


def _peer_spawn_wait_timeout() -> float:
    """Bounded wait budget when another launcher owns the spawn lock."""
    try:
        return min(float(_env_get('DAECORE_SPAWN_TIMEOUT')), 300.0)
    except (TypeError, ValueError):
        return 60.0


def _run_in_process_stdio() -> None:
    """Serve MCP in-process over stdio for explicit DAECORE_DAEMON_MODE=off."""
    from daecore.server import run_stdio
    run_stdio()


def _spawn_and_wait_with_backoff(
    host: str,
    port: int,
    explicit_url: bool,
    *,
    install_transaction_id: str | None = None,
    budget_sec: float | None = None,
) -> bool:
    """Spawn the daemon and wait for bind; retry with exponential backoff.

    Why backoff: cold ONNX/sqlite_vec loads can spike past the configured
    DAECORE_SPAWN_TIMEOUT on a busy or slow disk. A single attempt is
    fail-fast in a way that surprises operators when the daemon WOULD have
    come up given more time. Three attempts with exponential backoff caps
    total wait at ~7x the per-attempt timeout (1+2+4) while staying
    bounded so a genuinely broken install fails before frustrating the
    operator further. A hard per-attempt ceiling of 300s prevents an
    operator-configured DAECORE_SPAWN_TIMEOUT=600 from inflating the
    total wait to 70 minutes.
    """
    from daecore.launcher.spawn_budget import SpawnBudget, budget_exceeded_message

    _ATTEMPT_CEILING = 300.0
    base_timeout = float(_env_get('DAECORE_SPAWN_TIMEOUT'))
    budget = SpawnBudget(
        float(_env_get('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC'))
        if budget_sec is None
        else max(0.0, float(budget_sec))
    )
    for attempt in range(1, 4):  # 3 attempts total
        if budget.exceeded:
            print(budget_exceeded_message(host, port), file=sys.stderr)
            return False
        if attempt > 1:
            # Don't re-spawn if a previous attempt's daemon eventually bound
            # while the launcher was waiting between attempts.
            if _tcp_alive(host, port):
                return _daemon_alive_and_trusted(host, port, explicit_url=explicit_url)
        spawned_process = None
        if not _tcp_alive(host, port):
            spawn_refusal = (
                _spawn_daemon_detached(
                    host,
                    port,
                    install_transaction_id=install_transaction_id,
                )
                if install_transaction_id is not None
                else _spawn_daemon_detached(host, port)
            )
            if _is_spawn_process_monitor(spawn_refusal):
                spawned_process = spawn_refusal
            elif spawn_refusal is not None:
                refusal_mode = getattr(spawn_refusal, 'mode', None)
                refusal_mode = getattr(refusal_mode, 'value', refusal_mode)
                if refusal_mode != 'startup':
                    # Destructive maintenance and durable uninstall barriers
                    # are terminal. A peer STARTUP owner is different: that
                    # process is already doing the work this launcher needs,
                    # so keep the existing bounded wait/backoff path.
                    return False
        timeout = budget.cap_timeout(min(base_timeout * (2 ** (attempt - 1)), _ATTEMPT_CEILING))
        if timeout <= 0:
            print(budget_exceeded_message(host, port), file=sys.stderr)
            return False
        wait_kwargs = {
            'timeout_sec': timeout,
            'explicit_url': explicit_url,
        }
        if spawned_process is not None:
            wait_kwargs['spawned_process'] = spawned_process
        if _wait_for_daemon(host, port, **wait_kwargs):
            return _daemon_alive_and_trusted(host, port, explicit_url=explicit_url)
        exit_code = (
            spawned_process.poll()  # type: ignore[attr-defined]
            if spawned_process is not None
            else None
        )
        if exit_code is not None:
            print(
                'daecore launcher: daemon exited during startup '
                f'(exit {exit_code}); check '
                f'{_daemon_boot_log_path()} for the startup refusal.',
                file=sys.stderr,
            )
            return False
        print(
            f"daecore launcher: attempt {attempt} timed out after {timeout:.0f}s; "
            f"{'retrying' if attempt < 3 else 'giving up'}.",
            file=sys.stderr,
        )
        if budget.exceeded:
            print(budget_exceeded_message(host, port), file=sys.stderr)
            return False
    return False


# Stable daemon-service control surface for coordinators outside this launcher.
# The launcher keeps its internal names because they are used throughout its
# own transport flow; these public functions are the supported cross-module
# boundary.
def daemon_pidfile_path() -> Path:
    return _pidfile_path()


def resolve_daemon_endpoint() -> tuple[str, str, int, bool]:
    return _resolve_daemon_url()


def daemon_endpoint_alive(host: str, port: int, timeout: float = 2.0) -> bool:
    return _tcp_alive(host, port, timeout=timeout)


def read_daemon_health(host: str, port: int, timeout: float = 2.0) -> dict | None:
    return _read_daemon_health(host, port, timeout=timeout)


def health_identifies_daecore(payload: dict | None) -> bool:
    return _health_claims_daecore(payload)


def daemon_process_id(
    host: str,
    port: int,
    *,
    health: dict | None = None,
) -> int | None:
    return _pidfile_daemon_pid(host, port, health=health)


def terminate_daemon_process(pid: int) -> bool:
    return _terminate_pid(pid)


def wait_for_daemon_endpoint_down(
    host: str,
    port: int,
    timeout_sec: float = 10.0,
) -> bool:
    return _wait_for_tcp_down(host, port, timeout_sec=timeout_sec)


def daemon_alive_and_trusted(
    host: str,
    port: int,
    *,
    explicit_url: bool = False,
) -> bool:
    return _daemon_alive_and_trusted(host, port, explicit_url=explicit_url)


def spawn_and_wait_for_daemon(
    host: str,
    port: int,
    explicit_url: bool,
    *,
    budget_sec: float | None = None,
) -> bool:
    return _spawn_and_wait_with_backoff(
        host,
        port,
        explicit_url,
        budget_sec=budget_sec,
    )


def ensure_daemon_for_demand(
    *,
    budget_sec: float | None = None,
) -> tuple[str, str, int, bool]:
    """Return one trusted endpoint, demand-starting or replacing if needed.

    This is the package-backed counterpart of the native-free relay's route.
    CLI retrieval uses it so process identity, stale-runtime replacement, and
    startup budgeting keep one owner.
    """
    total_budget = (
        float(_env_get('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC'))
        if budget_sec is None
        else max(0.0, float(budget_sec))
    )
    deadline = time.monotonic() + total_budget

    def remaining() -> float:
        return max(0.0, deadline - time.monotonic())

    url, host, port, explicit_url = _resolve_daemon_url()
    if _daemon_alive_and_trusted(host, port, explicit_url=explicit_url):
        return url, host, port, explicit_url
    if explicit_url:
        # An explicit endpoint belongs to its operator. Never turn an
        # unreachable remote URL into authority to start a local process.
        raise RuntimeError(
            f'explicit daemon endpoint {host}:{port} is unavailable'
        )

    from daecore.daemon.maintenance.automatic import (
        attempt_automatic_maintenance_recovery,
    )

    attempt_automatic_maintenance_recovery()
    if _daemon_alive_and_trusted(host, port, explicit_url=False):
        return url, host, port, explicit_url

    lock_timeout = min(5.0, remaining())
    if lock_timeout <= 0:
        raise RuntimeError('daemon demand-start deadline expired before spawn')
    lock_fd = _acquire_spawn_lock(timeout_sec=lock_timeout)
    if lock_fd is None:
        wait_budget = min(_peer_spawn_wait_timeout(), remaining())
        if wait_budget > 0 and _wait_for_daemon(
            host,
            port,
            timeout_sec=wait_budget,
            explicit_url=False,
        ):
            return url, host, port, explicit_url
        raise RuntimeError(
            'daemon spawn lock was unavailable and no peer daemon became ready'
        )
    try:
        # The first probe preceded lock acquisition. Recheck under the lock so
        # concurrent CLI and MCP demand-starts converge on one process.
        if _daemon_alive_and_trusted(host, port, explicit_url=False):
            return url, host, port, explicit_url
        if _tcp_alive(host, port) and not _recover_untrusted_daemon(host, port):
            raise RuntimeError(
                f'daemon at {host}:{port} is live but could not be replaced safely'
            )
        spawn_budget = remaining()
        if spawn_budget <= 0:
            raise RuntimeError('daemon demand-start deadline expired before spawn')
        if not _spawn_and_wait_with_backoff(
            host,
            port,
            False,
            budget_sec=spawn_budget,
        ):
            raise RuntimeError(f'daemon did not become ready at {host}:{port}')
        return url, host, port, explicit_url
    finally:
        _release_spawn_lock(lock_fd)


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

    try:
        url, host, port, explicit_url = _resolve_daemon_url()
    except (TypeError, ValueError) as exc:
        print(f'daecore launcher: invalid daemon endpoint ({exc}).', file=sys.stderr)
        sys.exit(2)

    if _tcp_alive(host, port):
        if _daemon_alive_and_trusted(host, port, explicit_url=explicit_url):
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
        if not _recover_untrusted_daemon(host, port):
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

    lock_fd = _acquire_spawn_lock(timeout_sec=5.0)
    if lock_fd is None:
        if _wait_for_daemon(
            host,
            port,
            timeout_sec=_peer_spawn_wait_timeout(),
            explicit_url=explicit_url,
        ):
            _run_proxy_hard(url, host, port, explicit_url=explicit_url)
            return
        _print_launcher_failure(
            "daecore launcher: spawn lock unavailable and no peer daemon became "
            "ready; refusing in-process fallback.",
            host,
            port,
        )
        sys.exit(2)
    try:
        if _tcp_alive(host, port):
            if not _daemon_alive_and_trusted(host, port, explicit_url=explicit_url):
                _print_launcher_failure(
                    f"daecore launcher: daemon at {host}:{port} is still alive "
                    f"but untrusted after recovery.",
                    host,
                    port,
                )
                sys.exit(2)
        else:
            if not _spawn_and_wait_with_backoff(host, port, explicit_url):
                _print_launcher_failure(
                    f"daecore launcher: daemon failed to bind {host}:{port} after "
                    f"retries.",
                    host,
                    port,
                )
                sys.exit(2)
    finally:
        if lock_fd is not None:
            _release_spawn_lock(lock_fd)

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
        except Exception:  # noqa: BLE001
            pass

    def __call__(self, event: str, **fields) -> None:
        """Relay observer entry point (see ``mcp_relay.run_relay``)."""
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
        except Exception:  # noqa: BLE001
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
        except Exception:  # noqa: BLE001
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
    from daecore.scripts import mcp_relay

    spawn_timeout = _peer_spawn_wait_timeout()
    telemetry = _RelayTelemetry(url)

    try:
        mcp_relay._force_utf8_stdio()
        mcp_relay._start_parent_watchdog()
        mcp_relay.start_readiness_reporter(
            host, port, spawn_timeout, label='daecore launcher',
        )
        telemetry.opened()
        mcp_relay.run_relay(
            url=url, host=host, port=port, spawn_timeout=spawn_timeout,
            observer=telemetry, hold_conversation=True,
            allow_spawn=not explicit_url,
        )
    except Exception as exc:  # noqa: BLE001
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
