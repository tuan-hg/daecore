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
                      The daemon stays alive across client spawns and
                      self-shuts after idle, so per-spawn cold-start
                      (ONNX load + BM25 hydration) collapses from
                      minutes to a TCP handshake.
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
        "action_hint: run `daecore doctor --fix`, then retry the MCP client. "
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


def _read_pidfile() -> dict | None:
    """Return parsed pidfile or None if absent / corrupt.

    Tolerates a partial / mid-write file because the daemon uses
    write-then-rename for atomicity; a launcher started mid-write on
    a slow filesystem could still race the rename window.
    """
    try:
        return json.loads(_pidfile_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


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
    appended so that the MCP streamable_http_client POSTs to the correct
    endpoint instead of receiving a 404 from the root handler.
    """
    explicit_url = _env_get('DAECORE_DAEMON_URL')
    if explicit_url:
        host, port = _parse_host_port(explicit_url)
        normalized = _ensure_mcp_path(explicit_url)
        return normalized, host, port, True

    pidfile = _read_pidfile()
    if pidfile and "host" in pidfile and "port" in pidfile:
        host = str(pidfile["host"])
        port = int(pidfile["port"])
        return f"http://{host}:{port}/mcp", host, port, False

    host = "127.0.0.1"
    port = int(_env_get('DAECORE_DAEMON_PORT'))
    return f"http://{host}:{port}/mcp", host, port, False


def _parse_host_port(url: str) -> tuple[str, int]:
    """Extract `(host, port)` from a `http://host:port/...` URL."""
    from urllib.parse import urlparse
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 7424
    return host, port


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


def _pidfile_claims_daemon(host: str, port: int, *, adopt_compatible: bool = False) -> bool:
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
    `_health_claims_current_runtime`)."""
    pidfile = _read_pidfile()
    if not pidfile:
        return False
    try:
        pid = int(pidfile["pid"])
        claimed_port = int(pidfile["port"])
    except (KeyError, TypeError, ValueError):
        return False
    if str(pidfile.get("host")) != host or claimed_port != port:
        return False
    if not _process_alive(pid):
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
    """Return True iff ``target`` (a venv root) contains an importable daecore.

    Defense-in-depth: ``install_side_by_side`` flips ``runtime/current`` only
    after ``pip install daecore`` succeeds, so in the standard install flow
    the pointer never references a daecore-less venv. The check guards
    operator edits, partial restores, and third-party flips that bypass the
    install primitive. Cheap filesystem glob — no subprocess cost on
    every daemon spawn.
    """
    site_packages_init = ("daecore", "__init__.py")
    if os.name == "nt":
        return (target / "Lib" / "site-packages" / Path(*site_packages_init)).exists()
    # POSIX layouts vary by minor version (``lib/python3.12/...``) and by
    # 64-bit-only distros (``lib64/...``); glob handles both.
    for base in ("lib", "lib64"):
        if any((target / base).glob(f"python*/site-packages/{site_packages_init[0]}/{site_packages_init[1]}")):
            return True
    return False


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
    return _pidfile_claims_daemon(
        host, port, adopt_compatible=adopt_compatible,
    ) and health_ok(
        _read_daemon_health(host, port)
    )


def _admin_endpoint(host: str, port: int, path: str) -> str:
    """Return a localhost daemon admin URL for ``path``."""
    return f"http://{host}:{port}{path}"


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
    return isinstance(payload.get("version"), str) and isinstance(drain, dict)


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
    return expected is not None and isinstance(value, int) and value == expected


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


def _request_daemon_replace(host: str, port: int, timeout: float = 5.0) -> bool:
    """Ask a live Daecore daemon to enter its replacement drain state."""
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    body = b"{}"
    request = Request(
        _admin_endpoint(host, port, "/admin/replace"),
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - localhost daemon
            response.read(65536)
            return 200 <= response.status < 300
    except (HTTPError, OSError, TimeoutError, URLError):
        return False


def _pidfile_daemon_pid(host: str, port: int) -> int | None:
    """Return the pidfile PID if it points at the daemon bound on host:port."""
    pidfile = _read_pidfile()
    if not pidfile:
        return None
    try:
        pid = int(pidfile["pid"])
        claimed_port = int(pidfile["port"])
    except (KeyError, TypeError, ValueError):
        return None
    if str(pidfile.get("host")) != host or claimed_port != port:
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


def _recover_untrusted_daemon(host: str, port: int) -> bool:
    """Replace a live Daecore daemon that fails trust or health checks.

    Auto mode is shared by Codex, Claude Code, Cursor, and other MCP clients.
    A daemon from a different interpreter/config must not brick every client
    on the shared port; but the launcher also must not touch arbitrary
    localhost services. Recovery is therefore gated by either Daecore's health
    endpoint or a trusted pidfile pointing at the same host/port.
    """
    health = _read_daemon_health(host, port)
    health_claims_daecore = _health_claims_daecore(health)
    pidfile_claims_daecore = _pidfile_claims_daemon(host, port)
    if not health_claims_daecore and not pidfile_claims_daecore:
        return False

    pid = _pidfile_daemon_pid(host, port)
    if pid is None:
        return False

    reason = (
        "it is not responding to Daecore health checks"
        if not health_claims_daecore
        else "it does not match the current launcher environment"
    )
    print(
        f"daecore launcher: replacing daemon at {host}:{port} because {reason}.",
        file=sys.stderr,
    )
    if health_claims_daecore:
        _request_daemon_replace(host, port)
    if not _terminate_pid(pid):
        return False
    if not _wait_for_tcp_down(host, port):
        return False
    try:
        _pidfile_path().unlink(missing_ok=True)
    except OSError:
        pass
    return True


def _wait_for_daemon(
    host: str,
    port: int,
    timeout_sec: float,
    *,
    explicit_url: bool = False,
    adopt_compatible: bool = False,
    spawned_process: subprocess.Popen | None = None,
) -> bool:
    """Poll until TCP is bound, ownership is trusted, and health responds.

    TCP can bind before the daemon's pidfile writer replaces stale state.
    Waiting for the same trust predicate used before proxying prevents a
    false ownership failure immediately after a successful spawn.

    ``adopt_compatible`` is forwarded to ``_daemon_alive_and_trusted``: True on
    the reconnect/adoption path so a post-update daemon of the same protocol is
    accepted; False (default) keeps the exact-install check for fresh spawns.
    """
    deadline = time.monotonic() + timeout_sec
    tcp_seen = False
    while time.monotonic() < deadline:
        if not tcp_seen and _tcp_alive(host, port, timeout=1.0):
            tcp_seen = True
        if tcp_seen and _daemon_alive_and_trusted(
            host, port, explicit_url=explicit_url, adopt_compatible=adopt_compatible,
        ):
            return True
        if spawned_process is not None and spawned_process.poll() is not None:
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
    Windows uses DETACHED_PROCESS + CREATE_NEW_PROCESS_GROUP so the
    daemon survives the launcher's exit and Ctrl+C doesn't propagate;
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
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": boot_log if boot_log is not None else subprocess.DEVNULL,
        "close_fds": True,
        "cwd": os.getcwd(),
        "env": spawn_env,
    }

    if os.name == "nt":
        kwargs["creationflags"] = (
            subprocess.DETACHED_PROCESS  # type: ignore[attr-defined]
            | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        kwargs["start_new_session"] = True

    try:
        return subprocess.Popen(cmd, **kwargs)
    finally:
        if boot_log is not None:
            try:
                boot_log.close()
            except OSError:
                pass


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


_PROXY_LIVENESS_INTERVAL_SEC_DEFAULT = 5.0
_PROXY_LIVENESS_MAX_FAILURES_DEFAULT = 2


def _proxy_liveness_config() -> tuple[float, int]:
    """`(interval_sec, max_failures)` for the proxy daemon-liveness watchdog.

    Launcher-local tunables read straight from the environment (the thin
    pre-daemon launcher needs no envconf wiring). `interval_sec <= 0` disables
    the watchdog. Defaults: probe every 5s, give up after 2 consecutive misses
    (~10s) — fast enough to feel like a timeout, slow enough to ride out a
    transient GC pause.
    """
    try:
        interval = float(
            os.environ.get('DAECORE_PROXY_LIVENESS_INTERVAL_SEC', '')
            or _PROXY_LIVENESS_INTERVAL_SEC_DEFAULT
        )
    except ValueError:
        interval = _PROXY_LIVENESS_INTERVAL_SEC_DEFAULT
    try:
        failures = int(
            os.environ.get('DAECORE_PROXY_LIVENESS_MAX_FAILURES', '')
            or _PROXY_LIVENESS_MAX_FAILURES_DEFAULT
        )
    except ValueError:
        failures = _PROXY_LIVENESS_MAX_FAILURES_DEFAULT
    return interval, max(1, failures)


async def _proxy_daemon_liveness_watchdog(
    host, port, on_unreachable, interval_sec, max_failures
):
    """Trip `on_unreachable` when the daemon PROCESS dies under an open proxy.

    `_run_proxy` is a pass-through pump with no per-request deadline; if the
    daemon exits mid-connection the pump blocks on a half-open socket until the
    OS TCP timeout (minutes/never on Windows). This TCP-probes the bind on an
    interval: a dead process REFUSES the connection,
    so `max_failures` consecutive misses trip a clean teardown. A slow-but-alive
    daemon still ACCEPTS the probe, so a merely-busy daemon (e.g. a 40s tool
    call) is never killed — only one that has actually exited.
    """
    import anyio

    failures = 0
    while True:
        await anyio.sleep(interval_sec)
        alive = await anyio.to_thread.run_sync(_tcp_alive, host, port)
        if alive:
            failures = 0
            continue
        failures += 1
        if failures >= max_failures:
            on_unreachable()
            return


_PROXY_RECONNECT_WINDOW_SEC_DEFAULT = 30.0
_PROXY_HEALTHY_SESSION_SEC = 10.0
# While `daecore update` is in flight the daemon is intentionally down until the
# install finishes (pip/uv + Windows Defender easily exceeds the 30s default
# window). The relay extends its reconnect window to this while update.lock is
# held, so it waits out the update and adopts the new-version daemon instead of
# giving up and forcing the host to /mcp. Bounded so a stale lock can't hang the
# relay forever (_update_in_progress reads a crashed updater's leftover
# `state: active` lock as not-held once its pid is dead, never by mtime age).
_UPDATE_RECONNECT_WINDOW_SEC = 300.0

# Replay policy is FAIL-CLOSED: after a daemon swap, only protocol-level
# requests (tools/list, prompts/list, ping, ...) are replayed. Every
# tools/call fails back to the host with a retry-me error — daecore recalls
# are not pure reads (retrieval ACTIVATES returned memory records, writing
# RECALLED lifecycle events the promotion machinery trusts as evidence), so
# replaying one that may have already applied would double-count. The host
# retries cheaply; the memory lifecycle stays honest.


def _reconnect_window_sec() -> float:
    """Total seconds the relay keeps retrying a lost daemon connection.
    `<= 0` disables reconnection (single-shot teardown)."""
    try:
        return float(
            os.environ.get("DAECORE_PROXY_RECONNECT_WINDOW_SEC", "")
            or _PROXY_RECONNECT_WINDOW_SEC_DEFAULT
        )
    except ValueError:
        return _PROXY_RECONNECT_WINDOW_SEC_DEFAULT


def _session_message_root(message):
    """Return the JSON-RPC payload across MCP SDK message shapes.

    MCP 1 wrapped the payload in a Pydantic RootModel; MCP 2 stores the
    concrete request/response/notification/error directly.
    """
    payload = getattr(message, "message", None)
    return getattr(payload, "root", payload)


class _RelayState:
    """Protocol state the relay carries ACROSS daemon connections.

    The host runs the MCP `initialize` handshake once, against whichever
    daemon was alive first; a replacement daemon knows nothing about that
    session. The relay therefore captures the handshake and replays it on
    every reconnect, under a synthetic request id the host never sees.
    Pending requests are tracked so a mid-swap call can be replayed (reads)
    or failed honestly (writes).
    """

    def __init__(self) -> None:
        self.initialize_request = None
        self.initialized_notification = None
        self.pending: dict = {}
        self.synthetic_ids: set = set()
        # One transport outage may span several failed reconnect attempts.
        # Keep its opaque identity until a real pump recovers or the host
        # detaches, so health accounting never mistakes close volume for
        # independent faults.
        self.continuity_id: str | None = None
        self.maintenance_correlation_id: str | None = None

    def observe_downstream(self, message) -> None:
        root = _session_message_root(message)
        method = getattr(root, "method", None)
        request_id = getattr(root, "id", None)
        if method is not None and request_id is not None:
            self.pending[request_id] = message
            if method == "initialize":
                self.initialize_request = message
        elif method == "notifications/initialized":
            self.initialized_notification = message

    def should_forward_upstream(self, message) -> bool:
        """False for responses to the relay's own synthetic replay requests —
        the host never issued those ids and must never see them."""
        root = _session_message_root(message)
        method = getattr(root, "method", None)
        request_id = getattr(root, "id", None)
        if (
            request_id is not None
            and method is None
            and request_id in self.synthetic_ids
        ):
            self.synthetic_ids.discard(request_id)
            return False
        return True

    def mark_delivered(self, message) -> None:
        """Settle pending AFTER the frame reached the host. Settling before
        delivery would lose the call entirely if teardown lands between the
        pop and the send — the request would be neither replayed nor failed
        on the next reconnect."""
        root = _session_message_root(message)
        if getattr(root, "method", None) is None:
            request_id = getattr(root, "id", None)
            if request_id is not None:
                self.pending.pop(request_id, None)

    @staticmethod
    def is_replay_safe(message) -> bool:
        """True only for protocol-level requests; every tools/call fails
        back to the host instead (see the replay-policy note above)."""
        root = _session_message_root(message)
        return getattr(root, "method", None) != "tools/call"

    def split_pending(self):
        """(replayable, fail-back). The captured initialize request is
        excluded — the handshake replay answers it separately."""
        init_root = _session_message_root(self.initialize_request)
        init_id = getattr(init_root, "id", None)
        replayable, fail_back = [], []
        for request_id, message in list(self.pending.items()):
            if request_id == init_id:
                continue
            (replayable if self.is_replay_safe(message) else fail_back).append(message)
        return replayable, fail_back


def _is_session_terminated_error(message) -> bool:
    """True for the in-band JSONRPCError (code 32600, "Session terminated")
    the streamable-HTTP client synthesizes when the daemon answers a POST
    with 404 — the session id predates a daemon swap. The SDK never raises
    for this case, and a replacement daemon on the same port revives TCP
    before the liveness watchdog can trip, so this response is the ONLY
    signal the relay gets. Forwarding it verbatim would wedge the session
    permanently: every later call re-POSTs the same dead session id.

    The text match is deliberately SUBSTRING, not equality: SDK paths vary
    the sentinel ("Session terminated", "Session terminated by server"),
    and a missed variant recreates the permanent wedge, while a false
    positive merely costs one bounded reconnect answered with an honest
    retry-me. The positive-32600 code requirement keeps ordinary JSON-RPC
    errors (negative codes) out regardless of their text."""
    root = _session_message_root(message)
    error = getattr(root, "error", None)
    if error is None:
        return False
    return (
        getattr(error, "code", None) == 32600
        and "session terminated" in str(getattr(error, "message", "")).lower()
    )


def _ensure_daemon_for_reconnect(
    host: str, port: int, explicit_url: bool, timeout_sec: float,
) -> bool:
    """Bring a trusted daemon back for a mid-session reconnect (sync; runs in
    a worker thread). Mirrors `_route_and_run`'s spawn discipline, scaled to
    the reconnect window.

    Adoption path: ``adopt_compatible=True`` so the relay accepts a post-update
    daemon of the SAME wire protocol (different install) instead of rejecting it
    on a fingerprint mismatch — that, plus the existing handshake replay +
    tools/list_changed nudge, is what makes a `daecore update` reconnect
    transparently without the host re-running `/mcp`."""
    if _lifecycle_disabled():
        return False
    if _render_uninstall_spawn_refusal() is not None:
        return False
    if _tcp_alive(host, port):
        return _daemon_alive_and_trusted(
            host, port, explicit_url=explicit_url, adopt_compatible=True,
        )
    lock_fd = _acquire_spawn_lock(timeout_sec=5.0)
    if lock_fd is None:
        return _wait_for_daemon(
            host,
            port,
            timeout_sec=min(timeout_sec, _peer_spawn_wait_timeout()),
            explicit_url=explicit_url,
            adopt_compatible=True,
        )
    try:
        if not _tcp_alive(host, port):
            spawn_result = _spawn_daemon_detached(host, port)
            if not isinstance(spawn_result, subprocess.Popen):
                return False
            return _wait_for_daemon(
                host, port, timeout_sec=timeout_sec, explicit_url=explicit_url,
                adopt_compatible=True, spawned_process=spawn_result,
            )
        return _wait_for_daemon(
            host, port, timeout_sec=timeout_sec, explicit_url=explicit_url,
            adopt_compatible=True,
        )
    finally:
        _release_spawn_lock(lock_fd)


async def _replay_session_start(state, up_read, up_write, timeout_sec: float = 15.0):
    """Re-run the captured MCP handshake against a fresh daemon session.

    Returns the daemon's initialize RESPONSE message (needed when the host's
    own handshake died unanswered). Raises TimeoutError when the daemon never
    answers — retryable upstream.
    """
    import anyio
    from mcp.shared.message import SessionMessage
    from mcp.types import JSONRPCRequest

    captured_root = _session_message_root(state.initialize_request)
    synthetic_id = f"daecore-relay-reinit-{uuid.uuid4().hex[:8]}"
    state.synthetic_ids.add(synthetic_id)
    request = JSONRPCRequest(
        jsonrpc="2.0",
        id=synthetic_id,
        method="initialize",
        params=captured_root.params,
    )
    await up_write.send(SessionMessage(message=request))
    response = None
    early_frames: list = []
    with anyio.fail_after(timeout_sec):
        async for message in up_read:
            if isinstance(message, Exception):
                raise message
            root = _session_message_root(message)
            is_reply = getattr(root, "method", None) is None
            if is_reply and getattr(root, "id", None) == synthetic_id:
                state.synthetic_ids.discard(synthetic_id)
                response = message
                break
            # Anything else the daemon emits before answering the handshake
            # (log notifications, server-initiated requests) belongs to the
            # host — buffered, never dropped.
            early_frames.append(message)
    if state.initialized_notification is not None:
        await up_write.send(state.initialized_notification)
    return response, early_frames


async def _resume_after_reconnect(state, up_write, down_write, init_response) -> None:
    """Reconcile a daemon swap with the host: answer a died-mid-handshake
    initialize, fail pending writes honestly, replay pending reads, and nudge
    the host to re-query the tool list (the new daemon may expose a different
    surface)."""
    from mcp.shared.message import SessionMessage
    from mcp.types import (
        ErrorData,
        JSONRPCError,
        JSONRPCNotification,
    )

    init_root = _session_message_root(state.initialize_request)
    init_id = getattr(init_root, "id", None)
    if init_id is not None and init_id in state.pending and init_response is not None:
        state.pending.pop(init_id, None)
        rewritten = _session_message_root(init_response).model_copy(
            update={"id": init_id},
        )
        await down_write.send(SessionMessage(message=rewritten))

    replayable, fail_back = state.split_pending()
    # A positively-present disable sentinel changes the honest advice: no
    # retry can succeed against the fence, so the error names it instead of
    # looping the agent. Indeterminate keeps the retry wording — a transient
    # sentinel-read blip should be retried.
    if _lifecycle_state() == 'disabled':
        fail_back_message = (
            "Daecore is disabled; tool calls are fenced until the operator "
            "runs `daecore enable`."
        )
    else:
        fail_back_message = (
            "daecore daemon was slow or unreachable; the call is "
            "unconfirmed -- retry it"
        )
    for message in fail_back:
        request_id = _session_message_root(message).id
        state.pending.pop(request_id, None)
        error = JSONRPCError(
            jsonrpc="2.0",
            id=request_id,
            error=ErrorData(
                code=-32000,
                message=fail_back_message,
            ),
        )
        await down_write.send(SessionMessage(message=error))
    for message in replayable:
        await up_write.send(message)
    notify = JSONRPCNotification(
        jsonrpc="2.0", method="notifications/tools/list_changed",
    )
    await down_write.send(SessionMessage(message=notify))


async def _run_proxy_session(url: str, down_read, down_write, state) -> str:
    """Bridge stdio MCP ↔ HTTP MCP for the lifetime of ONE daemon connection.

    Every JSON-RPC frame on stdin is forwarded to the daemon over HTTP and
    vice versa; MCP session affinity comes from `streamable_http_client`.
    Returns the close reason: 'stdio_closed' is terminal (the host went
    away); everything else is a candidate for reconnection.
    """
    import anyio
    from mcp.client.streamable_http import streamable_http_client

    connection_id = str(uuid.uuid4())
    started = time.perf_counter()
    close_reason = "stdio_closed"
    close_level = "info"
    close_error: str | None = None
    # Healthy-session accounting starts when the PUMP starts, never at the
    # handshake: a daemon that burns the replay timeout before dying must
    # not look like a recovered outage.
    pump_started: float | None = None
    _record_proxy_connection_opened(connection_id, url)
    try:
        async with streamable_http_client(url) as (up_read, up_write):
            if state.initialize_request is not None:
                init_response, early_frames = await _replay_session_start(
                    state, up_read, up_write,
                )
                for frame in early_frames:
                    if state.should_forward_upstream(frame):
                        await down_write.send(frame)
                        state.mark_delivered(frame)
                await _resume_after_reconnect(state, up_write, down_write, init_response)
            pump_started = time.perf_counter()
            _mark_proxy_continuity_recovered(state)
            async with anyio.create_task_group() as tg:
                def _on_daemon_unreachable():
                    # The liveness watchdog saw the daemon process exit while
                    # this connection was open. Tear the session down cleanly
                    # so the resilient loop reconnects (and respawns the
                    # daemon) instead of blocking on the dead transport.
                    nonlocal close_error, close_level, close_reason
                    close_reason = "daemon_unreachable"
                    close_level = "warn"
                    close_error = (
                        "daemon became unreachable mid-connection; tore down "
                        "the session so the relay reconnects and respawns it"
                    )
                    tg.cancel_scope.cancel()

                async def _server_to_downstream():
                    nonlocal close_error, close_level, close_reason
                    try:
                        async for msg in up_read:
                            if isinstance(msg, Exception):
                                close_reason = "upstream_exception"
                                close_level = "warn"
                                close_error = f"{msg.__class__.__name__}: {msg}"
                                break
                            if _is_session_terminated_error(msg):
                                # Dropped, not forwarded: the pending request
                                # stays unsettled, so the reconnect path fails
                                # it back honestly (or replays a protocol
                                # request) under a fresh session.
                                close_reason = "session_terminated"
                                close_level = "warn"
                                close_error = (
                                    "daemon rejected the relay's session id "
                                    "(daemon likely replaced); reconnecting"
                                )
                                break
                            if not state.should_forward_upstream(msg):
                                continue
                            await down_write.send(msg)
                            state.mark_delivered(msg)
                        if close_reason == "stdio_closed":
                            close_reason = "daemon_closed"
                    finally:
                        tg.cancel_scope.cancel()

                async def _downstream_to_server():
                    try:
                        async for msg in down_read:
                            state.observe_downstream(msg)
                            await up_write.send(msg)
                    finally:
                        tg.cancel_scope.cancel()

                tg.start_soon(_server_to_downstream)
                tg.start_soon(_downstream_to_server)
                _interval_sec, _max_failures = _proxy_liveness_config()
                if _interval_sec > 0:
                    _host, _port = _parse_host_port(url)
                    tg.start_soon(
                        _proxy_daemon_liveness_watchdog,
                        _host, _port, _on_daemon_unreachable,
                        _interval_sec, _max_failures,
                    )
    except BaseException as exc:
        # ExceptionGroup from streamable_http_client's internal task group
        # surfaces HERE (entry or exit), not inside this task group — this is
        # the immediate-RST-at-SSE-open path that used to kill the relay.
        close_reason = "proxy_failed"
        close_level = "error"
        close_error = f"{exc.__class__.__name__}: {exc}"
        if not isinstance(exc, Exception):
            raise
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000
        _record_proxy_continuity_close(state, close_reason)
        _record_proxy_connection_closed(
            connection_id,
            reason=close_reason,
            level=close_level,
            error=close_error,
            duration_ms=elapsed_ms,
        )
    pump_duration = (
        time.perf_counter() - pump_started if pump_started is not None else 0.0
    )
    return close_reason, pump_duration


async def _run_proxy_resilient(url: str, explicit_url: bool = False) -> None:
    """Keep the host's stdio side alive across daemon swaps.

    The stdio connection IS the host's MCP session; only the HTTP side ever
    needs to die. Any non-terminal session close enters a bounded reconnect:
    backoff, bring the daemon back through the launcher's own trust path,
    re-handshake, resume. The window is per OUTAGE — a session that stays up
    past the healthy threshold resets it, so a flapping daemon still
    exhausts the budget instead of retrying forever.
    """
    import anyio
    from mcp.server.stdio import stdio_server

    state = _RelayState()
    host, port = _parse_host_port(url)
    window_sec = _reconnect_window_sec()
    async with stdio_server() as (down_read, down_write):
        outage_started: float | None = None
        backoff = 0.25
        while True:
            reason, pump_duration = await _run_proxy_session(
                url, down_read, down_write, state,
            )
            now = time.monotonic()
            if reason == "stdio_closed":
                return
            if pump_duration >= _PROXY_HEALTHY_SESSION_SEC:
                outage_started = None
                backoff = 0.25
            if window_sec <= 0:
                raise RuntimeError(
                    f"daemon connection closed ({reason}); reconnect disabled"
                )
            if outage_started is None:
                outage_started = now
            # An in-flight `daecore update` deliberately keeps the daemon down
            # until the install finishes; extend the window so the relay waits
            # it out and adopts the new daemon rather than giving up (-> /mcp).
            effective_window = (
                max(window_sec, _UPDATE_RECONNECT_WINDOW_SEC)
                if _update_in_progress() else window_sec
            )
            if now - outage_started > effective_window:
                raise RuntimeError(
                    f"daemon unreachable for {effective_window:.0f}s ({reason}); giving up"
                )
            print(
                f"daecore launcher: daemon connection lost ({reason}); reconnecting...",
                file=sys.stderr,
            )
            await anyio.sleep(backoff)
            backoff = min(backoff * 2, 5.0)
            remaining = max(2.0, effective_window - (time.monotonic() - outage_started))
            daemon_ready = await anyio.to_thread.run_sync(
                _ensure_daemon_for_reconnect, host, port, explicit_url, remaining,
            )
            if not daemon_ready:
                print(
                    "daecore launcher: daemon not back yet; retrying within the window...",
                    file=sys.stderr,
                )


def _record_proxy_connection_opened(connection_id: str, url: str) -> None:
    """Best-effort connection-open telemetry for the launcher proxy."""
    try:
        from daecore.observability.mcp_connections import record_connection_opened

        record_connection_opened(connection_id, url=url, launcher_pid=os.getpid())
    except Exception:  # noqa: BLE001
        pass


def _active_maintenance_correlation_id() -> str | None:
    """Return a validated active maintenance identity without mutating it."""
    try:
        from daecore.daemon.maintenance.intent import read_maintenance_intent

        intent = read_maintenance_intent()
    except Exception:  # noqa: BLE001 - corrupt state is not planned downtime
        return None
    return None if intent is None else intent.correlation_id


def _mark_proxy_continuity_recovered(state: _RelayState) -> None:
    if state.continuity_id is None:
        return
    _record_proxy_continuity_event(
        "recovered",
        correlation_id=state.continuity_id,
    )
    state.continuity_id = None
    state.maintenance_correlation_id = None


def _record_proxy_continuity_close(state: _RelayState, reason: str) -> None:
    if reason == "stdio_closed":
        _record_proxy_continuity_event(
            "detached",
            correlation_id=state.continuity_id,
        )
        state.continuity_id = None
        state.maintenance_correlation_id = None
        return
    if state.continuity_id is None:
        state.continuity_id = str(uuid.uuid4())
        state.maintenance_correlation_id = _active_maintenance_correlation_id()
    continuity_kind = (
        "planned" if state.maintenance_correlation_id is not None else "outage"
    )
    _record_proxy_continuity_event(
        continuity_kind,
        correlation_id=state.continuity_id,
        maintenance_correlation_id=state.maintenance_correlation_id,
        reason=reason,
    )


def _record_proxy_continuity_event(
    kind: str,
    *,
    correlation_id: str | None = None,
    maintenance_correlation_id: str | None = None,
    reason: str | None = None,
) -> None:
    """Best-effort content-free continuity telemetry for the relay."""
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


def _record_proxy_connection_closed(
    connection_id: str,
    *,
    reason: str,
    level: str,
    error: str | None,
    duration_ms: float,
) -> None:
    """Best-effort connection-close telemetry for the launcher proxy."""
    try:
        from daecore.observability.mcp_connections import record_connection_closed

        record_connection_closed(
            connection_id,
            reason=reason,
            level=level,
            error=error,
            duration_ms=duration_ms,
        )
    except Exception:  # noqa: BLE001
        pass


def _spawn_and_wait_with_backoff(
    host: str,
    port: int,
    explicit_url: bool,
    *,
    install_transaction_id: str | None = None,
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
    budget = SpawnBudget(float(_env_get('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC')))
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
            if isinstance(spawn_refusal, subprocess.Popen):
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
        if spawned_process is not None and spawned_process.poll() is not None:
            print(
                'daecore launcher: daemon exited during startup '
                f'(exit {spawned_process.returncode}); check '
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


def pidfile_identifies_daemon(host: str, port: int) -> bool:
    return _pidfile_claims_daemon(host, port)


def daemon_process_id(host: str, port: int) -> int | None:
    return _pidfile_daemon_pid(host, port)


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
) -> bool:
    return _spawn_and_wait_with_backoff(host, port, explicit_url)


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
    if _render_maintenance_spawn_refusal() is not None:
        sys.exit(2)

    mode = _env_get('DAECORE_DAEMON_MODE').lower()
    if mode == "off":
        _run_in_process_stdio()
        return

    url, host, port, explicit_url = _resolve_daemon_url()

    if _tcp_alive(host, port):
        if _daemon_alive_and_trusted(host, port, explicit_url=explicit_url):
            _run_proxy_hard(url, explicit_url)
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

    lock_fd = _acquire_spawn_lock(timeout_sec=5.0)
    if lock_fd is None:
        if _wait_for_daemon(
            host,
            port,
            timeout_sec=_peer_spawn_wait_timeout(),
            explicit_url=explicit_url,
        ):
            _run_proxy_hard(url, explicit_url)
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

    _run_proxy_hard(url, explicit_url)


def _run_proxy_hard(url: str, explicit_url: bool = False) -> None:
    """Run the stdio↔HTTP proxy; exit with code 2 on import or runtime fault.

    Hard errors replace silent in-process fallback so orphaned in-process
    daecore instances cannot accumulate when the proxy path is unavailable.
    """
    try:
        import anyio
    except ImportError:
        print(
            "daecore launcher: `anyio` unavailable; cannot run proxy.",
            file=sys.stderr,
        )
        sys.exit(2)

    try:
        anyio.run(_run_proxy_resilient, url, explicit_url)
    except Exception as exc:  # noqa: BLE001
        print(
            f"daecore launcher: proxy to {url} failed ({exc.__class__.__name__}: {exc}).",
            file=sys.stderr,
        )
        sys.exit(2)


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
