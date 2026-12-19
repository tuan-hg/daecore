"""What an installed runtime says about itself, and the setup it runs, always from its own packages.

This process's modules belong to the runtime it started from, so another runtime answers out of process, with
the import overrides that could redirect it to a source checkout removed.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryFile

from daecore import runtime_use, term
from daecore.cli import data
from daecore.package_install import runtime_executable
from daecore.relay_support.environment import child_environment
from daecore.subprocesses import console_handoff_kwargs, failure_output, no_window_kwargs


def installed_version(venv_root: Path) -> str | None:
    """The Daecore version ``venv_root`` reports, or ``None`` when its interpreter cannot answer."""
    try:
        proc = runtime_use.runtime_run(
            [str(runtime_executable(venv_root, 'python')), '-I', '-X', 'utf8', '-c',
             'import importlib.metadata as m; print(m.version("daecore"))'],
            capture_output=True, text=True, encoding='utf-8', errors='replace',
            env=isolated_environment(), **no_window_kwargs(),
        )
    except OSError:
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def isolated_environment(overrides: dict | None = None) -> dict[str, str]:
    """The user's environment without the Python import overrides.

    A development run may need ``PYTHONPATH`` to start from source, but a command for an installed runtime must
    import from the executable it names.
    """
    env = child_environment(handoff=overrides)
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    return env


def update_environment() -> dict[str, str]:
    """An isolated environment that also marks a child as part of this live update."""
    from daecore.daemon.update.ownership import update_convergence_environment

    return isolated_environment(update_convergence_environment())


def kept_stopped() -> bool:
    """Whether the operator disabled the whole installation, so an update must not start its service.

    A workspace-only disable must not stop other workspaces from regaining the shared service. An unreadable
    user sentinel fails closed and keeps the service stopped.
    """
    from daecore.enablement import sentinel_state

    return sentinel_state(scope='user') != 'enabled'


def connections_current(daecore: str) -> bool:
    """Whether the agent files Daecore owns match what this runtime's setup would write.

    Setup's host inventory is entirely user scoped, so the check needs no workspace.
    """
    proc = runtime_use.runtime_run(
        [daecore, 'setup', '--check'],
        capture_output=True, text=True,
        encoding='utf-8', errors='replace',
        env=update_environment(),
        **no_window_kwargs(),
    )
    return proc.returncode == 0


def rewrite_connections(daecore: str) -> int:
    """Have this runtime's setup rewrite the agent files Daecore owns, and return its exit code.

    Setup restores whatever sits inside Daecore's markers and preserves the user's content around it. ``--yes``
    also approves replacing unmarked content that collides with Daecore's entries. Both update paths use this
    one command, so what they may change cannot drift apart.
    """
    return run_quietly([daecore, 'setup', '--refresh-templates', '--yes'])


def run_quietly(command: list[str]) -> int:
    """Run one step in an installed runtime. Only a failure shows output: the end of it, with all of it in a log."""
    options = {**console_handoff_kwargs(), **no_window_kwargs()}
    # A failing build can print megabytes. Keep it off the heap.
    with TemporaryFile() as transcript:
        options.update(stdout=transcript, stderr=subprocess.STDOUT)
        proc = runtime_use.runtime_run(command, env=update_environment(), **options)
        detail = failure_output(transcript) if proc.returncode else ''
    if detail:
        with term.suspend_live_output(stream=sys.stdout):
            data.emit(detail + '\n', stream=sys.stderr, end='', flush=True)
    return proc.returncode


def versions_equal(left: str, right: str) -> bool:
    """PEP 440 equality, not string equality.

    One side comes from ``importlib.metadata`` (normalized at build time)
    and the other from the raw ``__version__`` literal, so a valid but
    non-canonical release string (``0.3.0-rc1`` vs ``0.3.0rc1``) must not
    fail the runtime-identity gate. Unparseable strings fall back to exact
    equality, keeping the gate fail-closed on a genuine mismatch."""
    if left == right:
        return True
    try:
        from packaging.version import Version

        return Version(left) == Version(right)
    except Exception:  # noqa: BLE001 - an unparseable version cannot match
        return False


__all__ = [
    'connections_current',
    'installed_version',
    'isolated_environment',
    'kept_stopped',
    'rewrite_connections',
    'run_quietly',
    'update_environment',
    'versions_equal',
]
