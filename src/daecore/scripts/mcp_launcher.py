"""MCP launcher for a Daecore source checkout.

MCP configs call this script through any suitable Python executable
instead of depending on a generated virtualenv console script.

Path resolution:
  - Wheel-shipped console script: `daecore-mcp` entrypoint runs
    `daecore.scripts.mcp_launcher:main` from the installed package.
  - Source checkout: `<repo>/src/daecore/scripts/mcp_launcher.py` or
    the repo-root convenience copy `<repo>/scripts/mcp_launcher.py`
    may be invoked directly with any Python interpreter; `daecore.toml` is
    resolved by walking upward from DAECORE_ROOT.

Strategy: anchor DAECORE_ROOT on the directory that contains the
`src/daecore/` package. Walk upward from DAECORE_ROOT to find `daecore.toml`;
first hit wins. The package import path and chdir target both follow
from DAECORE_ROOT, so the launcher works regardless of checkout depth.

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
    """Apply source-checkout path/config setup for direct-script invocation."""
    daecore_root = _find_daecore_root(script)
    src_root = daecore_root / "src"
    globals()["DAECORE_ROOT"] = daecore_root
    globals()["SRC_ROOT"] = src_root
    _prepend_pythonpath(src_root)

    config = _find_config(daecore_root=daecore_root)
    if config is not None:
        os.environ.setdefault("DAECORE_CONFIG", str(config))
        os.chdir(config.parent)
    else:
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


def _find_config(daecore_root: Path | None = None) -> Path | None:
    """Locate `daecore.toml`. Resolution order:

    1. Explicit `DAECORE_CONFIG` env var (operator override).
    2. cwd parents (operator's workspace — works for pipx-installed
       launchers called from a workspace dir).
    3. DAECORE_ROOT parents (source-checkout layout); only consulted
       when `daecore_root` is provided (script-mode invocation).
    """
    explicit = _env_get('DAECORE_CONFIG')
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file():
            return path
    cwd = Path.cwd().resolve()
    for parent in (cwd, *cwd.parents):
        candidate = parent / "daecore.toml"
        if candidate.is_file():
            return candidate
    if daecore_root is not None:
        for parent in (daecore_root, *daecore_root.parents):
            candidate = parent / "daecore.toml"
            if candidate.is_file():
                return candidate
    return None


def _daecore_home() -> Path:
    from daecore.paths import home
    return home()


def _pidfile_path() -> Path:
    return _daecore_home() / "daemon.pid"


def _spawn_lock_path() -> Path:
    return _daecore_home() / "spawn.lock"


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
    appended so that the MCP streamablehttp_client POSTs to the correct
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

    When auto-update flips ``runtime/current`` to a side-by-side venv, that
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


def _windows_process_handle_with_error(pid: int):
    """Best-effort Windows process handle plus the OpenProcess error code."""
    if os.name != "nt":
        return None, None
    try:
        import ctypes
    except ImportError:
        return None, None
    process_query_limited_information = 0x1000
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(
        process_query_limited_information,
        False,
        pid,
    )
    if handle:
        return handle, 0
    return None, ctypes.get_last_error()


def _windows_process_handle(pid: int):
    """Best-effort Windows process handle for liveness/executable checks."""
    handle, _error = _windows_process_handle_with_error(pid)
    return handle


def _close_windows_handle(handle) -> None:
    if os.name == "nt" and handle:
        import ctypes
        ctypes.windll.kernel32.CloseHandle(handle)


def _process_alive(pid: int) -> bool:
    """Return true when `pid` is currently alive without killing it."""
    if pid <= 0:
        return False
    if os.name == "nt":
        handle, error = _windows_process_handle_with_error(pid)
        if not handle:
            # ERROR_ACCESS_DENIED means the process exists but this sandboxed
            # client cannot inspect it. Treat that as live and let the pidfile
            # interpreter/config checks decide whether the daemon is trusted.
            return error == 5
        _close_windows_handle(handle)
        return True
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


def _pidfile_claims_daemon(host: str, port: int) -> bool:
    """Verify that the pidfile describes the daemon bound on `host:port`."""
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
    expected_config = _env_get('DAECORE_CONFIG')
    if expected_config:
        if not claimed_config or not _paths_match(str(claimed_config), expected_config):
            return False
    if not _runtime_fingerprint_matches(pidfile.get("runtime_fingerprint")):
        return False
    return True


def _current_runtime_fingerprint() -> str | None:
    """Return this launcher's Daecore package fingerprint, if available."""
    try:
        from daecore.daemon.identity import runtime_fingerprint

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
      1. ``runtime.current_target()`` — when ``auto_update.flip_to`` has
         pointed ``runtime/current`` at a freshly installed side-by-side
         venv, that venv's interpreter wins. Both the interpreter file
         and an importable ``daecore`` are validated before returning;
         a stale, partial, or operator-edited target silently falls
         through to step 2 rather than blocking daemon spawn.
      2. Launcher's own ``sys.executable``, with the Windows ``pythonw.exe``
         swap for detached daemons.

    Without step 1, auto-update can flip ``runtime/current`` to a new venv
    while every subsequent daemon spawn keeps using the launcher's
    interpreter — upgrade reports success but the live daemon never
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
        # Source-checkout launchers prepend `<repo>/src` so direct-script dev
        # launches work. A side-by-side runtime is the isolation boundary;
        # carrying that PYTHONPATH forward would make the "stable" daemon
        # import the live checkout anyway.
        source_root = globals().get("SRC_ROOT")
        if isinstance(source_root, Path):
            _remove_pythonpath_entry(env, source_root)
    return env


def _daemon_alive_and_trusted(host: str, port: int, *, explicit_url: bool) -> bool:
    """TCP liveness, ownership, and HTTP health checks for daemon routing."""
    if not _tcp_alive(host, port):
        return False
    if explicit_url:
        return True
    return _pidfile_claims_daemon(host, port) and _health_claims_current_runtime(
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
) -> bool:
    """Poll until TCP is bound, ownership is trusted, and health responds.

    TCP can bind before the daemon's pidfile writer replaces stale state.
    Waiting for the same trust predicate used before proxying prevents a
    false ownership failure immediately after a successful spawn.
    """
    deadline = time.monotonic() + timeout_sec
    tcp_seen = False
    while time.monotonic() < deadline:
        if not tcp_seen and _tcp_alive(host, port, timeout=1.0):
            tcp_seen = True
        if tcp_seen and _daemon_alive_and_trusted(host, port, explicit_url=explicit_url):
            return True
        time.sleep(0.25)
    return False


def _spawn_daemon_detached(host: str, port: int) -> None:
    """Spawn `daecore serve` as a detached background process.

    Stdio handles are redirected to DEVNULL so the daemon never
    inherits the stdio MCP transport this launcher is about to use.
    Windows uses DETACHED_PROCESS + CREATE_NEW_PROCESS_GROUP so the
    daemon survives the launcher's exit and Ctrl+C doesn't propagate;
    POSIX uses `start_new_session` for the same effect. The launcher's
    full env is forwarded so DAECORE_CONFIG / DAECORE_LORA_* / PYTHONPATH
    propagate — otherwise a custom-pathed launcher would spawn a
    daemon reading stale defaults.
    """
    daemon_python = _daemon_python_executable()
    cmd = [
        daemon_python, "-m", "daecore.cli", "serve",
        "--host", host,
        "--port", str(port),
    ]

    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "cwd": os.getcwd(),
        "env": _daemon_spawn_env(daemon_python),
    }

    if os.name == "nt":
        kwargs["creationflags"] = (
            subprocess.DETACHED_PROCESS  # type: ignore[attr-defined]
            | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        kwargs["start_new_session"] = True

    subprocess.Popen(cmd, **kwargs)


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


async def _run_proxy(url: str) -> None:
    """Bridge stdio MCP ↔ HTTP MCP for the lifetime of one client connection.

    The launcher becomes a pass-through: every JSON-RPC frame on
    stdin is forwarded to the daemon over HTTP; every frame returned
    by the daemon is written to stdout. MCP session affinity is
    preserved by `streamablehttp_client` — each connection gets its
    own session id from the daemon.
    """
    import anyio
    from mcp.client.streamable_http import streamablehttp_client
    from mcp.server.stdio import stdio_server

    connection_id = str(uuid.uuid4())
    started = time.perf_counter()
    close_reason = "stdio_closed"
    close_level = "info"
    close_error: str | None = None
    _record_proxy_connection_opened(connection_id, url)
    try:
        async with streamablehttp_client(url) as (up_read, up_write, _get_session_id):
            async with stdio_server() as (down_read, down_write):
                async with anyio.create_task_group() as tg:
                    def _on_daemon_unreachable():
                        # The liveness watchdog saw the daemon process exit while
                        # this connection was open. Tear the proxy down cleanly so
                        # the client reconnects (and the launcher respawns the
                        # daemon) instead of blocking on the dead transport.
                        nonlocal close_error, close_level, close_reason
                        close_reason = "daemon_unreachable"
                        close_level = "warn"
                        close_error = (
                            "daemon became unreachable mid-connection; tore down "
                            "proxy so the client reconnects and respawns it"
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
                                await down_write.send(msg)
                            if close_reason == "stdio_closed":
                                close_reason = "daemon_closed"
                        finally:
                            tg.cancel_scope.cancel()

                    async def _downstream_to_server():
                        try:
                            async for msg in down_read:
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
        close_reason = "proxy_failed"
        close_level = "error"
        close_error = f"{exc.__class__.__name__}: {exc}"
        raise
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000
        _record_proxy_connection_closed(
            connection_id,
            reason=close_reason,
            level=close_level,
            error=close_error,
            duration_ms=elapsed_ms,
        )


def _record_proxy_connection_opened(connection_id: str, url: str) -> None:
    """Best-effort connection-open telemetry for the launcher proxy."""
    try:
        from daecore.observability.mcp_connections import record_connection_opened

        record_connection_opened(connection_id, url=url, launcher_pid=os.getpid())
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


def _spawn_and_wait_with_backoff(host: str, port: int, explicit_url: bool) -> bool:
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
        if not _tcp_alive(host, port):
            _spawn_daemon_detached(host, port)
        timeout = budget.cap_timeout(min(base_timeout * (2 ** (attempt - 1)), _ATTEMPT_CEILING))
        if timeout <= 0:
            print(budget_exceeded_message(host, port), file=sys.stderr)
            return False
        if _wait_for_daemon(host, port, timeout_sec=timeout, explicit_url=explicit_url):
            return _daemon_alive_and_trusted(host, port, explicit_url=explicit_url)
        print(
            f"daecore launcher: attempt {attempt} timed out after {timeout:.0f}s; "
            f"{'retrying' if attempt < 3 else 'giving up'}.",
            file=sys.stderr,
        )
        if budget.exceeded:
            print(budget_exceeded_message(host, port), file=sys.stderr)
            return False
    return False


def _route_and_run() -> None:
    """Dispatch by `DAECORE_DAEMON_MODE`. The single decision point.

    auto (default) — probe for a running daemon; spawn one if absent; proxy.
    off            — run in-process over stdio (operator's explicit choice).
    force          — proxy to daemon; fail hard if not reachable.
    """
    mode = _env_get('DAECORE_DAEMON_MODE').lower()
    if mode == "off":
        _run_in_process_stdio()
        return

    url, host, port, explicit_url = _resolve_daemon_url()

    if _tcp_alive(host, port):
        if _daemon_alive_and_trusted(host, port, explicit_url=explicit_url):
            _run_proxy_hard(url)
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
            _run_proxy_hard(url)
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

    _run_proxy_hard(url)


def _run_proxy_hard(url: str) -> None:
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
        anyio.run(_run_proxy, url)
    except Exception as exc:  # noqa: BLE001
        print(
            f"daecore launcher: proxy to {url} failed ({exc.__class__.__name__}: {exc}).",
            file=sys.stderr,
        )
        sys.exit(2)


def main() -> None:
    """Console-script entry point for `daecore-mcp`.

    Resolves `daecore.toml` via the cwd-walk path only (the package is
    already importable in console-script mode, so the source-checkout
    sys.path tampering isn't needed). Then chdirs into config.parent and
    dispatches by `DAECORE_DAEMON_MODE` (auto / off / force).
    """
    config = _find_config()
    if config is not None:
        os.environ.setdefault("DAECORE_CONFIG", str(config))
        os.chdir(config.parent)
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


if __name__ == "__main__":
    _run_module_or_source_script(Path(__file__))
