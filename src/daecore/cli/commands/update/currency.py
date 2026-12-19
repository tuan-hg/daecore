"""What an update should install, and whether the installation is already current.

This process's modules belong to the runtime it started from, so a probe of another runtime runs out of process, with
the import overrides that could redirect it to a source checkout removed.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from daecore import runtime_use
from daecore.package_install import runtime_executable as _exe
from daecore.relay_support.environment import child_environment
from daecore.subprocesses import no_window_kwargs


def venv_root_of(executable: str | Path | None = None) -> Path:
    """Root of the venv this CLI runs from (parent of Scripts/bin)."""
    exe = Path(executable or sys.executable).resolve()
    return exe.parent.parent


@dataclass(frozen=True)
class UpdatePlan:
    """What the handover decided before this runtime took over.

    ``source`` is the local source tree this update installs. Without one it installs the published release.
    """

    venv_root: Path
    source: str | None
    current_version: str
    version: str
    runtime_name: str
    wheels: tuple[str, ...] = ()
    core_identity: str | None = None
    core_built: str | None = None
    events: tuple[dict, ...] = ()
    repair_relay: bool = False


def build_plan(args) -> UpdatePlan:
    """Read the plan an update's handover wrote for this runtime."""
    path = getattr(args, 'handover', None)
    if not path:
        raise ValueError('an update starts from the Daecore command: run `daecore update`')
    from daecore import __version__

    try:
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        return UpdatePlan(
            venv_root=venv_root_of(),
            source=payload['source'],
            current_version=__version__,
            version=payload['version'],
            runtime_name=payload['runtime_name'],
            wheels=tuple(payload.get('wheels', ())),
            core_identity=payload.get('core_identity'),
            core_built=payload.get('core_built'),
            events=tuple(payload.get('events', ())),
            repair_relay=payload.get('repair_relay') is True,
        )
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError(f'the update plan could not be read: {exc}') from exc


def installed_version(venv_root: Path) -> str | None:
    """daecore version reported BY the target venv, queried out of process so a
    stale in-memory import (this process predates the install) can't answer for
    the freshly installed build. Best-effort: a missing/failed interpreter only
    forfeits the version line in the summary, never fails the update."""
    try:
        proc = runtime_use.runtime_run(
            [str(_exe(venv_root, 'python')), '-I', '-X', 'utf8', '-c',
             'import importlib.metadata as m; print(m.version("daecore"))'],
            capture_output=True, text=True, encoding='utf-8', errors='replace',
            env=isolated_runtime_env(), **no_window_kwargs(),
        )
    except OSError:
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def isolated_runtime_env(overrides: dict | None = None) -> dict[str, str]:
    """Environment for commands that must execute installed Daecore code.

    A development invocation may need ``PYTHONPATH`` to start from source, but
    update's post-install probes and convergence steps must import from the
    executable they target. Preserve the ordinary user environment while
    removing Python import overrides that could silently redirect that
    executable back into the source checkout.
    """
    env = child_environment(handoff=overrides)
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    return env


def update_convergence_env() -> dict[str, str]:
    """Mark candidate children that belong to this live update process."""
    from daecore.daemon.update.ownership import update_convergence_environment

    return update_convergence_environment()


def installation_fenced_for_update() -> bool:
    """Keep the shared daemon down only for the installation-wide fence.

    A workspace-only disable must not stop other workspaces from regaining the
    shared daemon after an installation update. An unreadable user sentinel
    fails closed and keeps the daemon stopped.
    """
    from daecore.enablement import sentinel_state

    return sentinel_state(scope='user') != 'enabled'


def templates_current(daecore_exe: str) -> bool:
    """True when installation-owned host templates need no refresh.

    Setup's host inventory is entirely user scoped. Its check and apply use
    the target runtime with no source Python overrides or temporary project.
    """
    proc = runtime_use.runtime_run(
        [daecore_exe, 'setup', '--check'],
        capture_output=True, text=True,
        encoding='utf-8', errors='replace',
        env=isolated_runtime_env(update_convergence_env()),
        **no_window_kwargs(),
    )
    return proc.returncode == 0


def code_current(source_hash: str | None, current_rt: Path | None) -> bool:
    """True when the active runtime already carries exactly this source tree:
    the recorded install fingerprint matches the tree AND is bound to the
    ACTIVE runtime target — after a side-by-side flip the marker names the
    flipped target, so a stale binding to the source venv can't make every
    post-flip run reinstall.

    Fail-safe toward DOING the update: any unknown (published spec — no
    inspectable tree, missing marker, marker bound to a different runtime)
    returns False, so the only path that skips the install is provably current.

    Deliberately CODE currency only. Stale host templates and pending
    fingerprint migrations are not code staleness — each converges through its
    own owner (`setup` or `refresh --all`) in ``cmd_update``; folding them in here
    made every run reinstall identical code without fixing what was actually
    stale."""
    if source_hash is None:
        return False
    from daecore.daemon.update.state import UpdateStateError, read_update_state
    try:
        state = read_update_state()
    except UpdateStateError:
        return False
    if state is None or state.source_kind != 'local' or state.source_hash != source_hash:
        return False
    return state.runtime_target == (str(current_rt) if current_rt is not None else '')


def published_code_current(
    target_version: str,
    current_rt: Path | None,
) -> bool:
    """True when the active managed runtime reports the published target's version.

    The version comes from the runtime, out of process. A local ``+src`` runtime
    reports its plain package version, so it counts as current at that version.
    """
    if current_rt is None:
        return False
    return installed_version(current_rt) == target_version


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
    'UpdatePlan',
    'build_plan',
    'code_current',
    'installation_fenced_for_update',
    'installed_version',
    'isolated_runtime_env',
    'published_code_current',
    'templates_current',
    'update_convergence_env',
    'venv_root_of',
    'versions_equal',
]
