"""Platform controls and bounded diagnostics for child processes."""
from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from daecore import file_probe, runtime_use
from daecore.relay_support.environment import child_environment

# Loading the large, standalone relay through runpy leaves much less private
# memory resident on Windows. Keep the path out of the code, preserve script
# argv and isolate imports from the host's working directory and PYTHONPATH.
WINDOWS_RELAY_LOADER = (
    '-I', '-c', "import runpy, sys; del sys.argv[0]; runpy.run_path(sys.argv[0], run_name='__main__')",
)

FAILURE_LOGS_KEPT = 5
_MAX_FAILURE_LOGS = 4096
_FAILURE_CENSUS_SECONDS = 2.0
_FAILURE_LOG = re.compile(r'failure-([0-9]{20})(?:-[a-z0-9_]{8})?\.log\Z')


def executable_path(name: str) -> str:
    """Resolve a helper from explicit absolute PATH entries, never cwd."""
    from daecore.relay_support.spawn_broker import find_executable

    executable = find_executable(name)
    if executable is None:
        raise FileNotFoundError(f'no executable in absolute PATH directories: {name}')
    return executable


def python_command(script: str, *, python: str | None = None) -> list[str]:
    """Isolate a helper's imports, retaining only an explicitly selected package.

    The current interpreter uses the already loaded Daecore source, including
    an intentional checkout or user-site install. A different interpreter must
    use its own installed packages. Neither trusts cwd or inherited PYTHONPATH.
    """
    executable = python or sys.executable
    # Do not resolve interpreter symlinks: distinct POSIX venvs can share a base.
    if python is None or os.path.normcase(os.path.abspath(executable)) == os.path.normcase(os.path.abspath(sys.executable)):
        root = str(Path(__file__).resolve().parent.parent)
        script = f'import sys; sys.path.insert(0, {root!r})\n' + script
    return [executable, '-I', '-X', 'utf8', '-c', script]


def python_module_command(module: str, *arguments: str, python: str | None = None) -> list[str]:
    """Run an internal module under the same import policy as Python probes."""
    return [*python_command(
        f'import runpy; runpy.run_module({module!r}, run_name="__main__", alter_sys=True)',
        python=python,
    ), *arguments]


def runtime_check_command(script: str, *, python: str | None = None,
                          require_base: bool = False) -> tuple[list[str], dict[str, str]]:
    """Run an interpreter check in its own environment, including the Windows venv hint.

    Checks that must stop a native call need the actual interpreter's PID
    even without a named image. Ordinary checks keep their original command
    when no image is available.
    """
    command = python_command(script, python=python)
    env = child_environment()
    if require_base:
        env.pop('__PYVENV_LAUNCHER__', None)
    if os.name == 'nt':
        from daecore.relay_support.runtime_selection import venv_base_python
        from daecore.windows_processes import RUNTIME_CHECK, worker_image

        executable = Path(command[0])
        # Setup can be checking a different installation's launcher. Keep
        # that exact command so a broken redirector still fails the check.
        if not require_base and executable != Path(sys.executable):
            return command, env
        base = venv_base_python(executable.parent.parent)
        if base is not None:
            image = worker_image(base, RUNTIME_CHECK)
            if require_base or (image != base and executable.name.lower() == 'python.exe'
                                and executable.parent.name.lower() == 'scripts'):
                env['__PYVENV_LAUNCHER__'] = str(executable)
                command[0] = str(image)
        elif require_base and executable.parent.name.casefold() == 'scripts':
            raise OSError('probe interpreter has no verified venv base')
    return command, env


@contextmanager
def _failure_log_guard(directory: Path):
    """Serialize only publication and retention, after the transcript is copied."""
    from daecore.path_lock import serialized_path

    lock = directory / '.failure.lock'
    for path in (directory, lock):
        try:
            info = path.lstat()
        except FileNotFoundError:
            if path == lock:
                continue
            raise
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise OSError('failure-log storage was replaced or linked')
        if path == lock and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
            raise OSError('failure-log lock was replaced')
    with serialized_path(directory / 'failure', timeout_seconds=2.0):
        yield


def _failure_logs(directory: Path) -> tuple[list[tuple[int, Path]], bool]:
    logs = []
    complete = True
    deadline = time.monotonic() + _FAILURE_CENSUS_SECONDS
    with os.scandir(directory) as children:
        for child in children:
            if len(logs) >= _MAX_FAILURE_LOGS or time.monotonic() >= deadline:
                complete = False
                break
            match = _FAILURE_LOG.fullmatch(child.name)
            if match is None:
                continue
            try:
                # Windows DirEntry.stat omits link counts; use the full query
                # before treating a file as a completed, independently owned log.
                info = (directory / child.name).lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or getattr(info, 'st_file_attributes', 0) & 0x400:
                continue
            logs.append((int(match[1]), directory / child.name))
    return sorted(logs, reverse=True), complete


def _remove_failure_logs(logs):
    from daecore.operation_files import WorkResult

    results = []
    deadline = time.monotonic() + _FAILURE_CENSUS_SECONDS
    for _sequence, path in logs:
        if time.monotonic() >= deadline:
            results.append(WorkResult(path.parent, 'deferred', 'diagnostic cleanup budget exhausted'))
            break
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or getattr(info, 'st_file_attributes', 0) & 0x400:
                results.append(WorkResult(path, 'changed', 'diagnostic file was replaced'))
                continue
            path.unlink()
            results.append(WorkResult(path, 'removed', 'five newer command diagnostics are retained', info.st_size))
        except FileNotFoundError:
            results.append(WorkResult(path, 'absent', 'diagnostic was already removed'))
        except OSError as exc:
            results.append(WorkResult(path, 'failed', str(exc)))
    return tuple(results)


def collect_failure_logs(home: Path):
    """Retry completed diagnostic retention without another failing command."""
    from daecore.operation_files import WorkResult

    directory = Path(home) / 'update-errors'
    try:
        if not file_probe.path_exists(directory, follow_symlinks=False):
            return ()
        with _failure_log_guard(directory):
            logs, complete = _failure_logs(directory)
            # Five known newer files suffice to release an older diagnostic,
            # even when the bounded census has not reached every child yet.
            results = _remove_failure_logs(logs[FAILURE_LOGS_KEPT:])
            if not complete:
                results = (*results, WorkResult(directory, 'deferred', 'diagnostic inventory is incomplete'))
            return results
    except TimeoutError:
        return (WorkResult(directory, 'deferred', 'a command is publishing diagnostic output'),)
    except OSError as exc:
        return (WorkResult(directory, 'failed', str(exc)),)


def failure_output(transcript) -> str:
    """Keep complete failed-command output on disk and return a bounded tail.

    Each failure gets its own path so a later setup error cannot overwrite a
    compiler log. Empty output produces no log. Diagnostic failures never hide
    the command's error; callers still own its exit/timeout handling.
    """
    import shutil

    from daecore import paths
    from daecore.operation_files import WorkArea, sync_parent

    length = transcript.seek(0, os.SEEK_END)
    if not length:
        return ''
    transcript.seek(max(0, length - 4000))
    tail = transcript.read().decode('utf-8', errors='replace').replace('\r\n', '\n').strip()
    try:
        task_home = paths.home()
        directory = task_home / 'update-errors'
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        transcript.seek(0)
        with WorkArea.for_publication(task_home, directory / 'failure.log').atomic_file() as staged:
            shutil.copyfileobj(transcript, staged.handle)
            staged.handle.flush()
            os.fsync(staged.handle.fileno())
            with _failure_log_guard(directory):
                logs, complete = _failure_logs(directory)
                if not complete:
                    raise OSError('diagnostic inventory is incomplete; automatic maintenance will retry cleanup')
                sequence = max(time.time_ns(), logs[0][0] + 1 if logs else 0)
                log = directory / f'failure-{sequence:020d}.log'
                with staged.publication():
                    staged.path.rename(log)
                    sync_parent(log)
                # Ordering is monotonic even with an equal or backwards clock.
                # A competing writer never exposes an incomplete final log.
                cleanup = _remove_failure_logs(logs[FAILURE_LOGS_KEPT - 1:])
        location = f'Full output: {log}'
        if any(result.status in {'failed', 'deferred'} for result in cleanup):
            location += '\nOlder diagnostic cleanup is pending; automatic maintenance will retry.'
    except Exception as exc:  # noqa: BLE001 - saving diagnostics cannot replace the subprocess failure
        location = f'Full output could not be saved: {exc}'
    return '\n'.join(part for part in (tail, location) if part)


def no_window_kwargs() -> dict[str, int]:
    """Prevent a background child from allocating a Windows console window."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def stop_process_tree(child, failure: BaseException) -> None:
    """Reap a foreground helper and descendants, preserving a primary failure."""
    import signal

    # A POSIX group can outlive its leader and still owns descendants.
    if os.name == 'nt' and child.poll() is not None:
        return
    try:
        if os.name == 'nt':
            import psutil

            # Capture identities while the parent still connects the tree.
            # taskkill returning success requests termination; it does not
            # prove that every descendant has finished exiting.
            descendants = set()

            def remember_descendants():
                try:
                    descendants.update(psutil.Process(child.pid).children(recursive=True))
                except psutil.NoSuchProcess:
                    pass
                except psutil.Error as exc:
                    # An unavailable census cannot skip the independent tree
                    # termination attempt or discard children already captured.
                    failure.add_note(f'helper descendant inventory incomplete: {exc}')

            remember_descendants()
            try:
                subprocess.run([executable_path('taskkill'), '/PID', str(child.pid), '/T', '/F'],
                               capture_output=True, timeout=10, check=True, env=child_environment(), **no_window_kwargs())
            except (OSError, subprocess.SubprocessError):
                # A missing or failed taskkill must not leave the helper
                # alive or replace the original interruption/timeout.
                remember_descendants()
                child.kill()
                for descendant in descendants:
                    try:
                        descendant.kill()
                    except psutil.NoSuchProcess:
                        pass
            _, alive = psutil.wait_procs(descendants, timeout=10)
            if alive:
                raise RuntimeError(f'helper descendants still running: {[p.pid for p in alive]}') from None
        else:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except PermissionError:
                # macOS refuses to signal a group that holds an exited process not yet reaped, as the
                # leader is once it exits. Any other refusal is a failed cleanup.
                if sys.platform != 'darwin' or child.poll() is None:
                    raise
    except ProcessLookupError:
        pass
    except Exception as exc:  # noqa: BLE001 - preserve the primary failure through cleanup
        import logging

        detail = f'helper process-tree cleanup failed: {exc}'
        failure.add_note(detail)
        logging.getLogger(__name__).warning(detail)
    finally:
        try:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=10)
        except (OSError, subprocess.SubprocessError) as exc:
            failure.add_note(f'helper could not be reaped: {exc}')


def run_captured(command, *, env=None, cwd=None, timeout=None, max_output=8 * 1024 * 1024):
    """Capture a foreground helper; cancellation also stops its descendants.

    Files avoid pipe backpressure and bound the returned transcript. These
    helpers own no detached service; their entire process tree belongs to the
    calling operation.
    """
    import tempfile

    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
        child = runtime_use.runtime_popen(command, stdout=output, stderr=errors,
                                 stdin=subprocess.DEVNULL, env=child_environment(env), cwd=cwd,
                                 **(no_window_kwargs() if os.name == 'nt' else {'start_new_session': True}))
        try:
            code = child.wait(timeout=timeout)
        except BaseException as failure:
            stop_process_tree(child, failure)
            raise
        streams = []
        for handle in (output, errors):
            if handle.tell() > max_output:
                raise RuntimeError('helper output exceeded the capture limit')
            handle.seek(0)
            streams.append(handle.read().decode('utf-8', errors='replace'))
        return subprocess.CompletedProcess(command, code, *streams)


def console_handoff_kwargs() -> dict[str, object]:
    """Preserve the current streams, including a wizard's redirected child output."""
    kwargs: dict[str, object] = {}
    if os.name == 'nt':
        import ctypes

        console_window = ctypes.windll.kernel32.GetConsoleWindow
        console_window.restype = ctypes.c_void_p
        kwargs['creationflags'] = 0
        if not console_window():
            kwargs['creationflags'] = subprocess.CREATE_NO_WINDOW
    for name in ('stdin', 'stdout', 'stderr'):
        stream = getattr(sys, name, None)
        try:
            os.fstat(stream.fileno())
        except (AttributeError, OSError, TypeError, ValueError):
            stream = subprocess.DEVNULL
        kwargs[name] = stream
    return kwargs


def windowless_spawn_context():
    """Spawn background IPC workers without changing process-global settings."""
    if os.name == 'nt':
        return _WindowlessSpawnContext()
    import multiprocessing

    context = multiprocessing.get_context('spawn')
    # Copy the context instead of altering multiprocessing's cached instance.
    import copy

    context = copy.copy(context)
    context.Process = _PinnedProcess
    return context


if os.name == 'nt':
    import _winapi
    import msvcrt
    from multiprocessing import popen_spawn_win32, spawn, util
    from multiprocessing.context import SpawnContext, SpawnProcess, reduction, set_spawning_popen

    class _WindowlessPopen(popen_spawn_win32.Popen):
        """CPython's Windows spawn handshake with a windowless creation flag.

        Keep its venv redirector bypass: selecting a sibling pythonw redirector
        instead makes Process.pid and terminate() address the intermediary.
        This adapts CPython's multiprocessing.popen_spawn_win32 (PSF license);
        wait, terminate, handle duplication and close remain stdlib-owned.
        """

        def __init__(self, process_obj):
            prep_data = spawn.get_preparation_data(process_obj.name)
            read_handle, write_handle = _winapi.CreatePipe(None, 0)
            write_fd = msvcrt.open_osfhandle(write_handle, 0)
            command = spawn.get_command_line(parent_pid=os.getpid(), pipe_handle=read_handle)
            executable = spawn.get_executable()
            if popen_spawn_win32.WINENV and popen_spawn_win32._path_eq(executable, sys.executable):
                from daecore.windows_processes import worker_image

                command[0] = executable = str(worker_image(Path(sys._base_executable), process_obj.name))
                env = {**child_environment(), '__PYVENV_LAUNCHER__': sys.executable}
            else:
                env = child_environment()
            command_line = ' '.join(f'"{part}"' for part in command)
            with open(write_fd, 'wb', closefd=True) as to_child:
                try:
                    with runtime_use.runtime_child([sys.executable]) as options:
                        startup = options.get('startupinfo')
                        handle, thread, pid, _tid = _winapi.CreateProcess(
                            executable, command_line, None, None, startup is not None,
                            subprocess.CREATE_NO_WINDOW, env, None, startup,
                        )
                    _winapi.CloseHandle(thread)
                except BaseException:
                    _winapi.CloseHandle(read_handle)
                    raise
                self.pid = pid
                self.returncode = None
                self._handle = handle
                self.sentinel = int(handle)
                self.finalizer = util.Finalize(
                    self, popen_spawn_win32._close_handles, (self.sentinel, int(read_handle)),
                )
                set_spawning_popen(self)
                try:
                    reduction.dump(prep_data, to_child)
                    reduction.dump(process_obj, to_child)
                finally:
                    set_spawning_popen(None)

    class _WindowlessProcess(SpawnProcess):
        @staticmethod
        def _Popen(process_obj):
            return _WindowlessPopen(process_obj)

    class _WindowlessSpawnContext(SpawnContext):
        Process = _WindowlessProcess

else:
    from multiprocessing import popen_spawn_posix
    from multiprocessing.context import SpawnContext, SpawnProcess

    class _PinnedPopen(popen_spawn_posix.Popen):
        def _launch(self, process_obj):
            with runtime_use.runtime_child([sys.executable]) as options:
                self._fds.extend(options.get('pass_fds', ()))
                super()._launch(process_obj)

    class _PinnedProcess(SpawnProcess):
        @staticmethod
        def _Popen(process_obj):
            return _PinnedPopen(process_obj)



__all__ = [
    "collect_failure_logs", "console_handoff_kwargs", "failure_output",
    "no_window_kwargs", "run_captured", "windowless_spawn_context",
]
