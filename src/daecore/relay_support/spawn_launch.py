"""Start Daecore's service: the command that runs it, and its process outside the program that asked."""
from __future__ import annotations

import contextlib
import os
from pathlib import Path

from daecore.relay_support import (
    diagnostics,
    environment,
    home_location,
    processes,
    runtime_selection,
    spawn_broker,
    spawn_records,
    spawn_tracking,
)


def _command_key(prefix: list[str]) -> tuple[str, ...]:
    """Return a platform-normalized identity for one spawn prefix."""
    first = os.path.normcase(os.path.abspath(os.path.expanduser(prefix[0])))
    return (first, *prefix[1:])


def _daecore_serve_commands(selection: runtime_selection.RuntimeSelection | None = None) -> list[list[str]]:
    """Select only the managed runtime, or public launchers for a seed install.

    Public launchers retain their entry stub. Fallback is permitted only when
    the previous launcher could not create a child at all.
    """
    commands: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    def add(prefix: list[str]) -> None:
        prefix = [os.path.abspath(os.path.expanduser(prefix[0])), *prefix[1:]]
        key = _command_key(prefix)
        if key not in seen:
            seen.add(key)
            commands.append(prefix)

    if selection is None:
        selection = runtime_selection.select_runtime(home_location.daecore_home())
    current_python = runtime_selection.runtime_python(selection)
    if current_python is not None:
        return [[str(current_python), "-I", "-m", "daecore.cli"]]

    explicit = os.environ.get("DAECORE_CLI", "").strip()
    if explicit and spawn_broker._optional_executable(Path(explicit).expanduser()):
        add([str(Path(explicit).expanduser())])

    found = spawn_broker.find_executable("daecore")
    if found:
        add([found])
    return commands


def _relay_spawn_env(prefix: list[str]) -> dict[str, str]:
    env = environment.child_environment()
    env.pop('__PYVENV_LAUNCHER__', None)
    if prefix[1:] == ['-I', '-m', 'daecore.cli']:
        env.pop('PYTHONPATH', None)
    return env


def _windows_process_in_job() -> bool:
    """Whether this process belongs to any Windows Job Object.

    MCP hosts commonly place stdio servers in a kill-on-close job. A child
    inherits that job unless every job in the parent chain permits explicit
    breakaway; console detachment alone does not change that ownership.
    """
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.IsProcessInJob.argtypes = [
            wintypes.HANDLE,
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.BOOL),
        ]
        kernel32.IsProcessInJob.restype = wintypes.BOOL
        in_job = wintypes.BOOL()
        queried = kernel32.IsProcessInJob(
            kernel32.GetCurrentProcess(), None, ctypes.byref(in_job),
        )
        return bool(queried and in_job.value)
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def service_command(cmd: list[str], env: dict[str, str]) -> list[str]:
    """Select the managed service image before either direct or broker launch.

    Keep the original venv as the Python environment and runtime pin. The
    Windows relay normally names its redirector, while the package has
    already selected the base interpreter and supplied its venv hint.
    """
    python = Path(cmd[0])
    if cmd[1:5] != ['-I', '-m', 'daecore.cli', 'serve'] or not python.is_absolute():
        return cmd
    if os.name == 'nt' and '__PYVENV_LAUNCHER__' not in env:
        image = _image_behind_redirector(python)
        if image is None:
            return cmd
        env['__PYVENV_LAUNCHER__'] = str(python)
    else:
        image = processes.named_interpreter(python)
    return [str(image), *cmd[1:]]


def _image_behind_redirector(python: Path) -> Path | None:
    """The named image of the interpreter that a Windows venv's ``python.exe`` hands over to, if there is one."""
    if python.name.lower() != 'python.exe' or python.parent.name.lower() != 'scripts':
        return None
    base = runtime_selection.venv_base_python(python.parent.parent)
    if base is None:
        return None
    image = processes.named_interpreter(base)
    return None if image == base else image


def spawn_daemon_process(
    cmd: list[str],
    *,
    env: dict[str, str] | None,
    boot_log,
    startup_allowance_sec: float = spawn_records.SPAWN_RECOVERY_WAIT_SEC,
) -> tuple[bool, object | None]:
    """Start the service in the current folder: directly, or through the WMI broker inside a job.

    Returns whether it was started, with the attempt that tracks it."""
    child_env = environment.child_environment(env, handoff={
        name: env[name] for name in ('DAECORE_INSTALL_TRANSACTION_ID', 'DAECORE_SEED_VENV')
        if env is not None and name in env
    })
    cmd = service_command(cmd, child_env)
    with _closed_afterwards(boot_log):
        attempt = _reserved_attempt(child_env, startup_allowance_sec)
        launch, trouble = ((_launch_by_broker, 'the start broker failed') if _windows_process_in_job()
                           else (_launch_directly, 'the daemon could not be started'))
        try:
            started, attempt.process = launch(cmd, child_env, boot_log)
        except spawn_broker.SpawnRequestWithdrawn:
            # Nothing can start from the request any more; the caller reports why.
            attempt.close()
            raise
        except OSError as exc:
            attempt.close()
            diagnostics.stderr_note(f'daecore relay: {trouble}: {diagnostics.exception_reason(exc)}', bounded=True)
            return False, None
    if not started:
        attempt.close()
        return False, None
    return True, attempt


@contextlib.contextmanager
def _closed_afterwards(boot_log):
    """The child holds its own handle on the log, so a fault in closing ours says nothing about the start."""
    try:
        yield
    finally:
        if boot_log is not None:
            with contextlib.suppress(OSError):
                boot_log.close()


def _reserved_attempt(env: dict[str, str], allowance_sec: float) -> spawn_tracking.DaemonSpawnAttempt:
    """An attempt that other starts can see before its process exists."""
    attempt = spawn_tracking.DaemonSpawnAttempt(env)
    try:
        attempt.reserve(allowance_sec)
    except OSError:
        attempt.close()
        raise
    return attempt


def _launch_by_broker(cmd: list[str], env: dict[str, str], boot_log) -> tuple[bool, object | None]:
    log_path = None
    if boot_log is not None:
        # The broker opens the log itself.
        log_path = str(Path(boot_log.name))
        boot_log.close()
    return spawn_broker._spawn_via_windows_broker(cmd, env=env, cwd=None, boot_log_path=log_path)


def _launch_directly(cmd: list[str], env: dict[str, str], boot_log) -> tuple[bool, object | None]:
    import subprocess

    if os.name == 'nt':
        detached = {'creationflags': (
            subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
            | subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_BREAKAWAY_FROM_JOB
        )}
    else:
        detached = {'start_new_session': True}
    return True, spawn_tracking.tracked_daemon_popen(
        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=boot_log if boot_log is not None else subprocess.DEVNULL,
        close_fds=True, env=env, **detached,
    )
