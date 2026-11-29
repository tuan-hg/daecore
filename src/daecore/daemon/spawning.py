"""Starting the daemon: one election, one child, and readiness proven before anyone uses it.

The user-wide ``spawn.lock`` in the lifecycle control namespace elects one spawner, the shared daemon boot log
records its child, and the ``daecore-mcp`` launcher, ``daecore restart`` and install readiness all start here.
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
from typing import NamedTuple

from daecore import envconf, exception_text
from daecore.daemon import replacement, trust
from daecore.paths import home
from daecore.relay_support import (
    identity,
    runtime_selection,
    spawn_records,
    spawn_tracking,
    startup,
    startup_files,
)
from daecore.relay_support.diagnostics import stderr_note
from daecore.relay_support.environment import child_environment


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


def _env_get(name: str):
    return envconf.get(name)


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
    target_python = trust.selected_runtime_python(selection)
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
    from daecore.daemon.spawn_guard import daemon_spawn_refusal, render_daemon_spawn_refusal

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
        trusted = tcp_seen and trust.daemon_trusted(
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


#: How long a settled start's endpoint may take to close after its process exited.
_SETTLED_ENDPOINT_DOWN_SEC = 2.0


def settle_abandoned_start(host: str, port: int) -> bool:
    """Whether settling a recorded start left the endpoint free.

    A start whose spawner is gone can leave its process on the endpoint
    without a published identity, which no ownership proof can name.
    Settlement under the spawn election stops only such processes; a
    published daemon, or a listener no start recorded, keeps the endpoint.
    """
    if not spawn_records.pending_spawn_path(home()).exists():
        return False
    with spawn_lock() as settled:
        pass
    return settled and replacement.wait_for_endpoint_down(host, port, _SETTLED_ENDPOINT_DOWN_SEC)


def spawn_timeout() -> float:
    """``DAECORE_SPAWN_TIMEOUT`` read as the relay reads it: anything but a finite number means the default."""
    try:
        seconds = float(_env_get('DAECORE_SPAWN_TIMEOUT'))
    except (TypeError, ValueError):
        seconds = math.nan
    return seconds if math.isfinite(seconds) else float(envconf.REGISTRY['DAECORE_SPAWN_TIMEOUT'].default)


def peer_spawn_wait_timeout() -> float:
    """Bounded wait budget when another spawner owns the spawn lock."""
    return min(spawn_timeout(), 300.0)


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


# One accepted child gets this many readiness intervals, none longer than the ceiling.
_START_ATTEMPTS = 3
_ATTEMPT_CEILING_SEC = 300.0


class _DaemonStart:
    """One elected spawner: its budget, and the one child it may create."""

    def __init__(self, host, port, explicit_url, install_transaction_id, budget_sec, cleanup):
        self.host, self.port, self.explicit_url = host, port, explicit_url
        self.install_transaction_id = install_transaction_id
        self.caller_deadline = budget_sec is not None
        self.cleanup = cleanup
        self.base_timeout = spawn_timeout()
        self.budget = SpawnBudget(
            float(_env_get('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC'))
            if budget_sec is None
            else max(0.0, float(budget_sec))
        )
        self.spawned_process = None
        self.awaiting_peer = False

    def out_of_budget(self) -> bool:
        if not self.budget.exceeded:
            return False
        self._note_budget_exceeded()
        return True

    def _note_budget_exceeded(self) -> None:
        stderr_note(budget_exceeded_message(self.host, self.port), bounded=True)

    def follow_peer(self) -> bool:
        return wait_for_peer_daemon(
            self.host, self.port, explicit_url=self.explicit_url,
            timeout_sec=self.budget.remaining() if self.caller_deadline else None,
            install_transaction_id=self.install_transaction_id,
        )

    def clear_stale_daemon(self) -> bool:
        """Replace an untrusted daemon on the endpoint; False when that failed."""
        if (not identity.tcp_alive(self.host, self.port)
                or trust.daemon_trusted(self.host, self.port, explicit_url=self.explicit_url)):
            return True
        # Election and identity probes can exhaust an explicit caller
        # deadline. Never begin a destructive drain after it expires.
        if self.caller_deadline and self.out_of_budget():
            return False
        if not replacement.recover_untrusted_daemon(self.host, self.port):
            stderr_note(f'daecore: Daecore at {self.host}:{self.port} could not be replaced safely.', bounded=True)
            return False
        if not self.caller_deadline:
            # Graceful drain can consume the whole default startup
            # allowance. Once it stops the old daemon, retain the same
            # startup opportunity that the former outer callers gave it.
            self.budget = SpawnBudget(self.budget.total_seconds)
        return True

    def run_attempts(self) -> bool:
        for attempt in range(1, _START_ATTEMPTS + 1):
            if self.out_of_budget():
                return False
            allowance = min(self.base_timeout * (2 ** (attempt - 1)), _ATTEMPT_CEILING_SEC)
            # Don't re-spawn if a previous attempt's daemon eventually bound
            # while the spawner was waiting between attempts.
            if attempt > 1 and identity.tcp_alive(self.host, self.port):
                return wait_for_daemon(
                    self.host, self.port, timeout_sec=self.budget.cap_timeout(allowance),
                    explicit_url=self.explicit_url, spawned_process=self.spawned_process,
                )
            outcome = self._create_child()
            if outcome is None:
                outcome = self._await_readiness(attempt, allowance)
            if outcome is not None:
                return outcome
        return False

    def _create_child(self) -> bool | None:
        """Create the one child unless it exists or something listens; an answer ends the start."""
        from daecore.daemon.spawn_guard import is_peer_startup

        if self.spawned_process is not None or self.awaiting_peer or trust.endpoint_taken(self.host, self.port):
            return None
        if self.out_of_budget():
            return False
        try:
            created = (
                spawn_detached(self.host, self.port, install_transaction_id=self.install_transaction_id)
                if self.install_transaction_id is not None
                else spawn_detached(self.host, self.port)
            )
        except runtime_selection.DaemonRuntimeError as exc:
            stderr_note(f'daecore: Daecore start refused — {exc}', bounded=True)
            return False
        if _is_spawn_process_monitor(created):
            self.spawned_process = created
            self.cleanup.callback(spawn_tracking.finish_spawn_attempt, created)
            return None
        if created is None:
            # Acceptance without a monitor is uncertainty, not proof
            # that no child exists. Further intervals only wait.
            self.awaiting_peer = True
            return None
        return self.follow_peer() if is_peer_startup(created) else False

    def _await_readiness(self, attempt: int, allowance: float) -> bool | None:
        """Wait one interval for the daemon; None means the next attempt may run."""
        timeout = self.budget.cap_timeout(allowance)
        if timeout <= 0:
            self._note_budget_exceeded()
            return False
        wait_kwargs = {
            'timeout_sec': timeout,
            'explicit_url': self.explicit_url,
        }
        if self.spawned_process is not None:
            wait_kwargs['spawned_process'] = self.spawned_process
        if wait_for_daemon(self.host, self.port, **wait_kwargs):
            # The bounded wait already checks ownership, runtime, health and
            # startup publication. A second probe can transiently fail after
            # that success, outside the wait's retry and deadline handling.
            return True
        if spawn_tracking.spawn_wait_disposition(self.spawned_process) != 'wait':
            stderr_note(
                'daecore: Daecore refused or exited during startup; check '
                f'{startup_files.boot_log_path(home())} for the startup result.',
                bounded=True,
            )
            return False
        stderr_note(
            f"daecore:attempt {attempt} timed out after {timeout:.0f}s; "
            f"{'retrying' if attempt < _START_ATTEMPTS else 'giving up'}.",
            bounded=True,
        )
        return False if self.out_of_budget() else None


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

    with contextlib.ExitStack() as cleanup:
        start = _DaemonStart(host, port, explicit_url, install_transaction_id, budget_sec, cleanup)
        if start.out_of_budget():
            return False
        elected = cleanup.enter_context(spawn_lock(timeout_sec=start.budget.cap_timeout(5.0)))
        if not elected:
            return start.follow_peer()
        refusal = daemon_spawn_refusal(install_transaction_id=install_transaction_id)
        if refusal is not None:
            if is_peer_startup(refusal):
                return start.follow_peer()
            render_daemon_spawn_refusal(refusal, bounded=True)
            return False
        if recover_untrusted and not start.clear_stale_daemon():
            return False
        return start.run_attempts()


__all__ = [
    'DaemonInterpreter',
    'SpawnBudget',
    'budget_exceeded_message',
    'daemon_interpreter',
    'daemon_spawn_env',
    'peer_spawn_wait_timeout',
    'settle_abandoned_start',
    'spawn_and_wait',
    'spawn_detached',
    'spawn_lock',
    'spawn_timeout',
    'wait_for_daemon',
    'wait_for_peer_daemon',
]
