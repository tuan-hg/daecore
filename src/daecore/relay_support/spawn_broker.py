"""Dispatch a tracked Windows daemon outside the host job through one private request."""
from __future__ import annotations

import base64
import json
import os
import sys
import time
import uuid
from pathlib import Path

from daecore import file_probe
from daecore.relay_support import (
    diagnostics,
    environment,
    identity,
    processes,
    spawn_records,
    spawn_tracking,
    startup_files,
)


def _optional_executable(candidate: Path, *, require_access: bool = False) -> bool:
    """An optional launcher candidate may fail without hiding later choices.

    Selected runtime validation is a different contract and never uses this
    fallback. PATH discovery also requires executable access; explicit launcher
    and interpreter candidates retain their existing file-only admission.
    """
    try:
        return file_probe.path_is_file(candidate) and (not require_access or os.access(candidate, os.X_OK))
    except OSError:
        return False



def find_executable(name: str, *, path: str | None = None) -> str | None:
    """Resolve only explicit absolute executable paths or absolute PATH entries.

    Windows' implicit working-directory search and relative PATH entries let
    repository files impersonate system probes and runtime installers.
    """
    selected = Path(name).expanduser()
    if selected.is_absolute():
        return str(selected) if _optional_executable(selected, require_access=True) else None
    if selected.name != name:
        return None
    suffixes = ['']
    if os.name == 'nt':
        extensions = os.environ.get('PATHEXT', '.COM;.EXE;.BAT;.CMD').split(os.pathsep)
        suffixes += [ext for ext in extensions if ext.startswith('.') and ext[1:].isalnum()
                     and not name.lower().endswith(ext.lower())]
    for directory in (os.environ.get('PATH', os.defpath) if path is None else path).split(os.pathsep):
        if not directory or not Path(directory).is_absolute():
            continue
        for suffix in suffixes:
            candidate = Path(directory) / (name + suffix)
            if _optional_executable(candidate, require_access=True):
                return str(candidate)
    return None



_SPAWN_REQUEST_ARG = "--daecore-daemon-spawn-request"



_SPAWN_REQUEST_SCHEMA = 2



_SPAWN_REQUEST_MAX_BYTES = 1_048_576



_SPAWN_REQUEST_STALE_SEC = 300.0



_SPAWN_RESULT_WAIT_SEC = 5.0






def _spawn_request_path() -> Path:
    directory = identity.daecore_home() / "relay"
    directory.mkdir(parents=True, exist_ok=True)
    cutoff = time.time() - _SPAWN_REQUEST_STALE_SEC
    try:
        candidates = tuple(file_probe.path_glob(directory, ".daemon-spawn-*.json"))
    except OSError:
        candidates = ()
    for candidate in candidates:
        try:
            if candidate.stat().st_mtime < cutoff:
                candidate.unlink(missing_ok=True)
        except OSError:
            pass
    return directory / (
        f".daemon-spawn-{os.getpid()}-{uuid.uuid4().hex}.json"
    )



def _write_spawn_request(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: str | None,
    boot_log_path: str | None,
) -> Path:
    path = _spawn_request_path()
    # An explicit path selected by the caller may be relative; automatic bare
    # names still use only absolute PATH entries, never an implicit cwd search.
    program = Path(cmd[0]).expanduser()
    if program.name != cmd[0]:
        program = Path(os.path.abspath(program))
    executable = find_executable(str(program), path=env.get('PATH'))
    if executable is None:
        raise OSError(f'daemon executable is not in an explicit runtime or absolute PATH: {cmd[0]}')
    payload = json.dumps({
        "schema": _SPAWN_REQUEST_SCHEMA,
        "cmd": [executable, *cmd[1:]],
        "env": dict(env),
        # WMI supplies its own working directory to the broker. Preserve the
        # caller's directory so every relative path override keeps its meaning.
        "cwd": os.path.abspath(cwd) if cwd is not None else os.getcwd(),
        "boot_log": os.path.abspath(boot_log_path) if boot_log_path is not None else None,
        "reservation": str(spawn_records.pending_spawn_path(identity.daecore_home())),
    }, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    if len(payload) > _SPAWN_REQUEST_MAX_BYTES:
        raise OSError("daemon spawn environment exceeds the bounded request size")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path



def _spawn_result_path(request_path: Path) -> Path:
    return request_path.with_name(f"{request_path.stem}-result.json")



def _write_spawn_result(request_path: Path, *, pid: int | None) -> None:
    """Publish whether the outside-job broker created a daemon child."""
    result = _spawn_result_path(request_path)
    temporary = result.with_name(
        f"{result.stem}-{uuid.uuid4().hex}.json"
    )
    payload = json.dumps(
        {
            "schema": _SPAWN_REQUEST_SCHEMA,
            "accepted": pid is not None,
            "pid": pid,
        },
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, result)
    except OSError:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass



class _WindowsPidProcess:
    """Minimal ``Popen.poll`` equivalent for an outside-job child PID."""

    def __init__(self, pid: int) -> None:
        self.pid = pid

    def poll(self) -> int | None:
        if os.name != "nt":
            return None
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [
                wintypes.DWORD,
                wintypes.BOOL,
                wintypes.DWORD,
            ]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.WaitForSingleObject.restype = wintypes.DWORD
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            handle = kernel32.OpenProcess(0x00100000, False, self.pid)
            if not handle:
                # ERROR_INVALID_PARAMETER means the PID no longer exists.
                return 0 if ctypes.get_last_error() == 87 else None
            try:
                wait = kernel32.WaitForSingleObject(handle, 0)
                return 0 if wait == 0 else None
            finally:
                kernel32.CloseHandle(handle)
        except (AttributeError, OSError, TypeError, ValueError):
            # An unverifiable child is treated as running: never double-spawn.
            return None



def relay_artifact_path() -> Path:
    """The standalone relay file the Windows broker runs, resolved at each dispatch.

    From the package this is the generated ``daecore/relay.py`` beside this
    package; the generated relay returns its own file instead, so a published
    copy under ``<home>/relay/`` launches itself (``scripts/relay_bundle.py``).
    """
    return Path(__file__).resolve().parent.parent / "relay.py"



def _broker_python() -> Path:
    base = getattr(sys, "_base_executable", None)
    executable = (
        Path(base) if isinstance(base, str) and _optional_executable(Path(base))
        else Path(sys.executable)
    )
    if executable.name.lower() == "pythonw.exe":
        executable = executable.with_name("python.exe")
    return executable.absolute()



def _wait_spawn_broker_result(request):
    result_path = _spawn_result_path(request)
    deadline = time.monotonic() + _SPAWN_RESULT_WAIT_SEC
    while time.monotonic() < deadline:
        try:
            raw_result = result_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            time.sleep(0.05)
            continue
        except (OSError, UnicodeError):
            try:
                result_path.unlink(missing_ok=True)
            except OSError:
                pass
            return True, None
        try:
            result_path.unlink()
        except OSError:
            pass
        try:
            result = json.loads(raw_result)
        except ValueError:
            return True, None
        if (
            not isinstance(result, dict)
            or set(result) != {"schema", "accepted", "pid"}
            or result.get("schema") != _SPAWN_REQUEST_SCHEMA
            or type(result.get("accepted")) is not bool
        ):
            return True, None
        if not result["accepted"]:
            return False, None
        pid = result.get("pid")
        if type(pid) is not int or not 0 < pid <= processes.PID_MAX:
            return True, None
        return True, _WindowsPidProcess(pid)
    # WMI accepted the broker but its child result is unknown. Treat that
    # as a live unobservable process so the caller never double-spawns.
    return True, None



def _spawn_broker_invocation(powershell, broker_command):
    # The broker uses a console interpreter with explicit no-window flags;
    # it never relies on a GUI venv redirector's error behavior.
    source = (
        "$ErrorActionPreference='Stop';"
        "$s=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly "
        # WMI's ErrorMode uses its own value map: critical=2, GP=8, open=16.
        "-Property @{CreateFlags=[uint32]134218240;ShowWindow=[uint16]0;ErrorMode=[uint16]26};"
        "$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
        "-Arguments @{CommandLine=$env:DAECORE_WMI_SPAWN_COMMAND;ProcessStartupInformation=$s};"
        "if([int]$r.ReturnValue -ne 0){exit 3}"
    )
    encoded = base64.b64encode(source.encode("utf-16-le")).decode("ascii")
    broker_env = environment.child_environment()
    broker_env["DAECORE_WMI_SPAWN_COMMAND"] = broker_command
    command = [powershell, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded]
    return command, broker_env



def _spawn_via_windows_broker(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: str | None,
    boot_log_path: str | None,
) -> tuple[bool, object | None]:
    """Ask WMI to create a broker outside the host's Job Object.

    Microsoft documents ``Win32_Process.Create`` children as outside the
    caller's job. The command line carries only this script and a private
    request path; the exact daemon environment stays in that short-lived file
    rather than becoming process-list data.
    """
    import subprocess

    request = _write_spawn_request(
        cmd, env=env, cwd=cwd, boot_log_path=boot_log_path,
    )
    broker_command = subprocess.list2cmdline([
        str(_broker_python()),
        str(relay_artifact_path()),
        _SPAWN_REQUEST_ARG,
        str(request),
    ])
    powershell = find_executable("powershell.exe") or find_executable("pwsh.exe")
    if powershell is None:
        request.unlink(missing_ok=True)
        return False, None
    command, broker_env = _spawn_broker_invocation(powershell, broker_command)
    accepted = False
    try:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=10,
            env=broker_env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode == 3:
            return False, None
        accepted = True
        if completed.returncode != 0:
            return True, None
        return _wait_spawn_broker_result(request)
    except subprocess.TimeoutExpired:
        # The WMI request may have created a broker before its client timed
        # out. Preserve the request and wait; a second launcher is unsafe.
        accepted = True
        return True, None
    except OSError:
        return False, None
    finally:
        if not accepted:
            try:
                request.unlink(missing_ok=True)
            except OSError:
                pass



def _parse_spawn_broker_request(raw, request_path):
    """Validate one consumed request without consulting the broker service's home."""
    if len(raw) > _SPAWN_REQUEST_MAX_BYTES:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError):
        return None
    if not isinstance(data, dict) or set(data) != {
        "schema", "cmd", "env", "cwd", "boot_log", "reservation",
    }:
        return None
    cmd = data.get("cmd")
    env = data.get("env")
    cwd = data.get("cwd")
    boot_log_path = data.get("boot_log")
    reservation = data.get("reservation")
    if (
        data.get("schema") != _SPAWN_REQUEST_SCHEMA
        or not isinstance(cmd, list)
        or not cmd
        or not all(isinstance(item, str) and item for item in cmd)
        or not isinstance(env, dict)
        or not all(isinstance(key, str) and isinstance(value, str)
                   for key, value in env.items())
        or (cwd is not None and not isinstance(cwd, str))
        or (boot_log_path is not None and not isinstance(boot_log_path, str))
        or not isinstance(reservation, str)
    ):
        return None
    reservation_path = Path(reservation)
    if not reservation_path.is_absolute() or reservation_path.name != 'spawn-pending.json':
        return None
    try:
        # Preserve the external-control invariant without consulting the WMI
        # service's home or control environment. This validation creates nothing.
        control = startup_files.validate_external_control_dir(reservation_path.parent, (request_path.parent.parent,))
    except (OSError, RuntimeError, ValueError):
        return None
    reservation_path = control / reservation_path.name
    return cmd, env, cwd, boot_log_path, reservation_path



def _run_daemon_spawn_broker(request_path: Path) -> int:
    """Consume one private request and start the daemon outside the host job."""
    environment.capture_handoffs()
    import subprocess

    try:
        raw = request_path.read_bytes()
    except OSError:
        return 2
    finally:
        try:
            request_path.unlink(missing_ok=True)
        except OSError:
            pass
    parsed = _parse_spawn_broker_request(raw, request_path)
    if parsed is None:
        return 2
    cmd, env, cwd, boot_log_path, reservation_path = parsed
    try:
        attempt = spawn_tracking._channel_attempt(env.get(spawn_tracking.SPAWN_OUTCOME_ENV, ''), request_path.parent.parent)
        state = spawn_tracking._live_spawn_state(attempt, reservation_path=reservation_path)
        if not state.get('reserved'):
            raise ValueError('daemon spawn reservation is missing')
    except (OSError, ValueError, TypeError, KeyError, RecursionError, RuntimeError):
        _write_spawn_result(request_path, pid=None)
        return 1
    stderr = subprocess.DEVNULL
    log_handle = None
    if boot_log_path:
        try:
            log_handle = open(boot_log_path, "ab")
            stderr = log_handle
        except OSError:
            pass
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": stderr,
        "close_fds": True,
        "env": env,
        "cwd": cwd,
    }
    if os.name == "nt":
        kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
            | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        kwargs["start_new_session"] = True
    try:
        process = spawn_tracking.tracked_daemon_popen(cmd, reservation_path=reservation_path, **kwargs)
    except OSError as exc:
        if log_handle is not None:
            try:
                log_handle.write(
                    f"daecore: could not launch the Daecore process: {diagnostics.exception_diagnostic(exc)}\n".encode(
                        "utf-8", "replace",
                    )
                )
                log_handle.flush()
            except OSError:
                pass
        _write_spawn_result(request_path, pid=None)
        return 1
    finally:
        if log_handle is not None:
            try:
                log_handle.close()
            except OSError:
                pass
    _write_spawn_result(request_path, pid=process.pid)
    return 0
