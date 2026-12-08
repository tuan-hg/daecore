"""The tool seed's launcher: the ``_daecore_entry.py`` handoff its console wrapper runs.

The installer (pipx or uv) keeps a small environment, the tool seed, whose console wrapper runs the
standard-library module ``_daecore_entry.py`` before redirecting into the selected runtime. That module
must speak the selected runtime's launcher protocol. This module inspects the wrapper and the module
without running seed code, refreshes the module from a managed runtime, names the installer that owns the
seed, and notices a seed that an outside install made newer than the runtime.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe
from daecore._atomic_file import atomic_copy_file
from daecore.daemon._version_util import parse_version_tuple
from daecore.daemon.runtime._console_wrapper import launcher_seed_venv
from daecore.daemon.runtime._custody import RuntimeCustodyError, site_package_dirs
from daecore.relay_support.environment import handoff_value

SEED_ENV_VAR = 'DAECORE_SEED_VENV'
"""Set by the pipx entry stub when it re-execs into the active runtime: the
absolute path of the seed venv the invocation came through.

The redirect otherwise hides external package-manager updates forever: after
a `pipx upgrade`/`pipx install --force` the seed carries new code but
`runtime/current` still names the old runtime, every invocation lands in the
old code, and fingerprint detection runs THERE — where the stored
fingerprints match its own package, so nothing reads as drifted. Carrying
the seed identity across the redirect lets the running runtime compare
versions and report the drift; convergence stays on the managed path
(`daecore update` installs side-by-side and flips as usual)."""


@dataclass(frozen=True)
class SeedDrift:
    """The tool seed carries a NEWER base version than the active runtime.

    Only the newer direction is drift: an external install put code in the
    seed that the pointer redirect hides. The seed being OLDER is the
    designed steady state of side-by-side updates — the managed updater
    flips ``runtime/current`` and never touches the seed venv, so after the
    first update the seed trails the runtime for the install's lifetime.
    Reporting that would WARN forever with a "fix" that cannot converge it.
    """

    seed_version: str
    active_version: str


@dataclass(frozen=True)
class SeedLauncherStatus:
    """Read-only status of the stable console handoff owned by pipx."""

    launcher_executable: Path | None
    seed_venv: Path | None
    entry_path: Path | None
    protocol_version: int | None
    expected_protocol: int
    wrapper_current: bool
    current: bool
    detail: str


def _assigned_protocol(node: ast.stmt) -> int | None:
    """The positive integer a statement assigns to ``LAUNCHER_PROTOCOL_VERSION``, or None."""
    if not isinstance(node, ast.Assign) or len(node.targets) != 1:
        return None
    target, value = node.targets[0], node.value
    if not (isinstance(target, ast.Name) and target.id == 'LAUNCHER_PROTOCOL_VERSION'
            and isinstance(value, ast.Constant)):
        return None
    number = value.value
    return number if isinstance(number, int) and not isinstance(number, bool) and number > 0 else None


def entry_protocol(path: Path) -> int | None:
    """Read the launcher's integer protocol without executing seed code."""
    try:
        tree = ast.parse(path.read_text(encoding='utf-8'))
    except (OSError, SyntaxError, UnicodeError):
        return None
    for node in tree.body:
        protocol = _assigned_protocol(node)
        if protocol is not None:
            return protocol
    return None


def entry_module_path(venv: Path, *, require_existing: bool) -> Path | None:
    candidates = site_package_dirs(venv)
    for site in candidates:
        candidate = site / '_daecore_entry.py'
        if file_probe.path_is_file(candidate):
            return candidate
    if not require_existing:
        for site in candidates:
            if file_probe.path_is_dir(site):
                return site / '_daecore_entry.py'
    return None


def _expected_launcher_protocol() -> int:
    import _daecore_entry

    value = getattr(_daecore_entry, 'LAUNCHER_PROTOCOL_VERSION', None)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise RuntimeCustodyError(
            'the active runtime does not publish a launcher protocol'
        )
    return value


def _console_script(seed: Path) -> Path:
    """The console wrapper an installer puts in a seed environment."""
    return seed / ('Scripts/daecore.exe' if os.name == 'nt' else 'bin/daecore')


def _launcher_runs_its_seed(seed: Path) -> bool:
    """Whether the seed's own console wrapper runs the seed's own Python."""
    owner, _current, _detail = launcher_seed_venv(_console_script(seed))
    return owner is not None and owner.resolve() == seed


def recorded_seed_venv(environ=None) -> Path | None:
    """Resolve a seed hint against its installer, wrapper and this runtime.

    A directory alone is not provenance. Direct seed runs use their own venv;
    redirected runs must execute an intact runtime belonging to this home.
    """
    from _daecore_entry import seed_manager
    from daecore.paths import home
    from daecore.relay_support.runtime_selection import runtime_target_problem

    running = Path(sys.executable).absolute().parent.parent
    raw = (handoff_value(SEED_ENV_VAR) if environ is None else environ.get(SEED_ENV_VAR)) or ''
    raw = raw.strip()
    candidates = [Path(raw), running] if raw else [running]
    for candidate in candidates:
        try:
            if not candidate.is_absolute():
                continue
            candidate = candidate.resolve()
            if seed_manager(candidate) is None:
                continue
            if running.resolve() != candidate:
                if not _launcher_runs_its_seed(candidate):
                    continue
                if runtime_target_problem(running, home() / 'runtime') is not None:
                    continue
            return candidate
        except (OSError, ValueError, TypeError, KeyError, RecursionError, RuntimeError):
            continue
    return None


def seed_launcher_from_path(launcher: Path) -> Path | None:
    """Resolve a PATH command to its installer's stable in-environment script."""
    from _daecore_entry import seed_manager

    owner, current, _detail = launcher_seed_venv(launcher)
    if owner is None or not current or seed_manager(owner) is None:
        return None
    script = _console_script(owner)
    return script if file_probe.path_is_file(script) else None


def launcher_conflict_hint() -> str | None:
    """Explain a PATH conflict during an explicit installer handover."""
    from daecore.relay_support.spawn_broker import find_executable

    seed = recorded_seed_venv()
    command = find_executable('daecore')
    if seed is None or command is None:
        return None
    selected = _console_script(seed)
    resolved = seed_launcher_from_path(Path(command)) or Path(command)
    if resolved.resolve() == selected.resolve():
        return None
    return (f'This command uses {selected}, but PATH selects {command}. '
            'Use the chosen launcher explicitly and follow the installer-switching guide '
            'to resolve competing commands before relying on PATH. '
            'Keep the Daecore home; do not run `daecore uninstall` when switching installers.')


def launcher_removal_command() -> str | None:
    """The installer's command that removes the `daecore` command, or ``None`` when no tool
    environment names its installer. Read before uninstall removes the runtime evidence."""
    from _daecore_entry import seed_manager

    seed = recorded_seed_venv()
    manager = seed_manager(seed) if seed is not None else None
    return {'uv': 'uv tool uninstall daecore', 'pipx': 'pipx uninstall daecore'}.get(manager)


def can_remove_command_in_process() -> bool:
    """Whether a finished uninstall can remove the `daecore` command itself.

    Any system but Windows deletes the files of a running program, so the
    uninstall runs the installer's removal and reports its result. Windows
    refuses, so its launcher does it after the uninstall has exited.
    """
    return os.name != 'nt'


def remove_launcher_package(seed: Path) -> str | None:
    """Have the installer remove the `daecore` command now: ``None`` once its
    tool environment is gone, otherwise why it remains.

    The installer is looked up only in absolute PATH folders outside the
    environment it removes.
    """
    from _daecore_entry import seed_manager
    from daecore import exception_text
    from daecore.relay_support.spawn_broker import find_executable
    from daecore.subprocesses import run_captured

    manager = seed_manager(seed)
    found = find_executable(manager) if manager is not None else None
    if found is None or Path(found).resolve().is_relative_to(seed.resolve()):
        return 'its installer was not found on PATH'
    command = [found, 'tool', 'uninstall', 'daecore'] if manager == 'uv' else [found, 'uninstall', 'daecore']
    try:
        done = run_captured(command, timeout=600)
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        return f'{manager} could not run ({exception_text.reason(exc)})'
    if done.returncode != 0 or file_probe.path_exists(seed, follow_symlinks=False):
        said = (done.stderr or done.stdout).strip().splitlines()
        return f'{manager} did not remove it' + (f' ({said[-1]})' if said else '')
    return None


def seed_launcher_executable(launcher_executable: str | Path | None) -> Path | None:
    """The console wrapper to inspect: an explicit one, else the recorded seed's."""
    if launcher_executable is not None:
        return Path(launcher_executable)
    if (seed := recorded_seed_venv()) is not None:
        return _console_script(seed)
    return None


def inspect_seed_launcher(
    *,
    launcher_executable: str | Path | None = None,
    expected_protocol: int | None = None,
) -> SeedLauncherStatus:
    """Inspect the stable tool handoff without importing its Daecore package."""
    expected = expected_protocol or _expected_launcher_protocol()
    resolved = seed_launcher_executable(launcher_executable)
    if resolved is None:
        return SeedLauncherStatus(
            None, None, None, None, expected, False, False,
            'this invocation did not come through a managed tool seed',
        )
    seed, wrapper_current, detail = launcher_seed_venv(resolved)
    if launcher_executable is None and seed is not None:
        problem = _owner_problem(seed, resolved)
        if problem is not None:
            seed, detail = None, problem
    if seed is None:
        return SeedLauncherStatus(
            resolved, None, None, None, expected, wrapper_current, False, detail,
        )
    return _seed_status(resolved, seed, wrapper_current, expected)


def _owner_problem(seed: Path, launcher: Path) -> str | None:
    """Why the recorded seed's launcher does not run that seed's own Python, or None when it does."""
    try:
        matches = seed.resolve() == launcher.parent.parent.resolve()
    except (OSError, ValueError, RuntimeError) as exc:
        return f'launcher interpreter owner is unreadable: {exc}'
    if not matches:
        return 'launcher interpreter does not belong to the recorded tool seed'
    return None


def _seed_status(launcher: Path, seed: Path, wrapper_current: bool, expected: int) -> SeedLauncherStatus:
    """Whether the seed's handoff module speaks at least the launcher protocol this runtime expects."""
    entry = entry_module_path(seed, require_existing=True)
    protocol = entry_protocol(entry) if entry is not None else None
    # A newer launcher stays current across a rollback, and an older one keeps
    # working until the next update refreshes it. Neither is ever refused.
    current = wrapper_current and protocol is not None and protocol >= expected
    if not wrapper_current:
        detail = 'console wrapper does not target _daecore_entry'
    elif entry is None:
        detail = f'launcher entry module is missing from {seed}'
    elif protocol is None:
        detail = f'launcher protocol is unreadable at {entry}'
    elif protocol < expected:
        detail = f'launcher protocol {protocol} is older than {expected}; the next update refreshes it'
    else:
        detail = f'launcher protocol {protocol} is current'
    return SeedLauncherStatus(launcher, seed, entry, protocol, expected, wrapper_current, current, detail)


_RUN_LAUNCHER = (
    "import importlib.util, sys; "
    "spec = importlib.util.spec_from_file_location('_daecore_entry', sys.argv[1]); "
    "entry = importlib.util.module_from_spec(spec); "
    "sys.modules['_daecore_entry'] = entry; "
    "spec.loader.exec_module(entry); "
    "sys.argv = ['daecore', '--version']; "
    "entry.main()"
)


def check_launcher(source: Path, python: Path) -> None:
    """Compile and run a launcher on the Python it will live on, or refuse it.

    A launcher stays on whichever Python it was installed with, which can be older
    than any the release was tested on, so nothing else can vouch for it there.
    """
    from daecore.relay_support.environment import child_environment
    from daecore.subprocesses import no_window_kwargs

    try:
        done = subprocess.run(
            [str(python), '-I', '-B', '-c', _RUN_LAUNCHER, str(source)], capture_output=True, text=True,
            errors='replace', timeout=60, env=child_environment(), **no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeCustodyError(f'the new launcher could not be tried on {python}: {exc}') from exc
    if done.returncode != 0:
        raise RuntimeCustodyError(
            f'the new launcher failed on {python}, so the old one stays: {done.stderr.strip()[-500:]}'
        )


def _runtime_entry(target_runtime: Path) -> tuple[Path, int]:
    """The managed runtime's handoff module and the launcher protocol it speaks."""
    source = entry_module_path(target_runtime, require_existing=True)
    if source is None:
        raise RuntimeCustodyError(
            f'the managed runtime at {target_runtime} has no _daecore_entry module'
        )
    expected = entry_protocol(source)
    if expected is None:
        raise RuntimeCustodyError(f'the managed launcher module at {source} is invalid')
    return source, expected


def _require_refreshable(before: SeedLauncherStatus) -> None:
    """Refuse a seed that was not found, or whose console wrapper does not run the handoff module."""
    if before.seed_venv is None:
        raise RuntimeCustodyError(before.detail)
    if not before.wrapper_current:
        raise RuntimeCustodyError(
            f'{before.detail}; the stable console wrapper does not target '
            '_daecore_entry — reinstall the tool launcher once'
        )


def _install_entry(source: Path, seed_venv: Path) -> None:
    """Copy the runtime's handoff module into the seed, once it has run on the seed's own Python."""
    destination = entry_module_path(seed_venv, require_existing=False)
    if destination is None:
        raise RuntimeCustodyError(
            f'could not locate site-packages in launcher seed {seed_venv}'
        )
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.package_install import runtime_executable

    check_launcher(source, runtime_executable(seed_venv, 'python'))
    require_operation_authority(Authority.HOST_INTEGRATION, Effect.MUTATE)
    if not atomic_copy_file(source, destination):
        raise RuntimeCustodyError(
            f'could not atomically refresh launcher module {destination}'
        )


def refresh_seed_launcher(
    target_runtime: Path,
    *,
    launcher_executable: str | Path | None = None,
) -> SeedLauncherStatus:
    """Atomically refresh only the tool handoff module from ``target_runtime``.

    The pipx environment deliberately remains a seed. Its package version and
    optional dependencies are not a second runtime contract; only the tiny
    stdlib entry module and generated console wrapper must stay compatible.
    Inspection is read-only; ``Authority.HOST_INTEGRATION`` / ``Effect.MUTATE``
    is required immediately before the copy, which only follows a run of the new
    module on the seed's own Python. A newer launcher stays where it is.
    """
    source, expected = _runtime_entry(target_runtime)
    before = inspect_seed_launcher(
        launcher_executable=launcher_executable,
        expected_protocol=expected,
    )
    _require_refreshable(before)
    if before.protocol_version is not None and before.protocol_version > expected:
        return before
    _install_entry(source, before.seed_venv)
    after = inspect_seed_launcher(
        launcher_executable=before.launcher_executable,
        expected_protocol=expected,
    )
    if not after.current:
        raise RuntimeCustodyError(f'launcher verification failed: {after.detail}')
    return after


def publish_seed_launcher(target_runtime: Path) -> SeedLauncherStatus | None:
    """Refresh the tool handoff for ``target_runtime`` when this invocation has one.

    ``None`` when the process did not come through a managed tool seed: direct
    venv and source invocations have no handoff to maintain. Raises
    :class:`RuntimeCustodyError` when a seed exists but cannot be inspected or
    refreshed, so an update receipt can render the failed step.
    """
    if seed_launcher_executable(None) is None:
        return None
    return refresh_seed_launcher(target_runtime)


def _base_version(version: str) -> str:
    """PEP 440 public part. A `+local` label (e.g. the `+src<hash>` a
    source-tree install stamps) names a variant of the SAME release, so it
    never counts as seed drift."""
    return version.split('+', 1)[0]


def _seed_dist_version(venv: Path) -> str | None:
    """Version of the daecore distribution installed in ``venv``, read from
    the ``daecore-<version>.dist-info`` directory name under site-packages.

    A pure filesystem probe: nothing is executed or imported from the
    foreign venv, so a newer (or broken) seed can never crash the running
    process. None when the venv or its dist-info cannot be found.
    """
    for site in site_package_dirs(venv):
        try:
            infos = sorted(file_probe.path_glob(site, 'daecore-*.dist-info'))
        except OSError:
            continue
        for info in infos:
            version = info.name[len('daecore-'):-len('.dist-info')]
            if version:
                return version
    return None


def _active_version() -> str:
    """The running package's version."""
    from daecore import __version__
    return __version__


def detect_seed_drift(
    environ: dict | None = None,
    *,
    active_version: str | None = None,
) -> SeedDrift | None:
    """Detect a tool seed whose base version is NEWER than the running runtime.

    Returns None when the process was not redirected through the entry stub
    (``DAECORE_SEED_VENV`` unset — direct venv runs, the private
    ``python -m daecore.cli`` boundary, tests), when the seed version cannot
    be read or ordered, or when the seed is the same release or older.
    Public ``python -m daecore`` now uses the entry stub and carries the same
    seed evidence as the console script. Older-or-equal is not drift: the
    managed updater advances the runtime and never the seed, so the seed
    trailing the runtime is the permanent steady state after the first
    update — only a NEWER seed means an external install landed code the
    pointer redirect would otherwise hide forever. ``active_version``
    defaults to the running package's version.
    """
    raw = handoff_value(SEED_ENV_VAR) if environ is None else environ.get(SEED_ENV_VAR)
    if not raw or (seed := recorded_seed_venv(environ)) is None:
        return None
    seed_version = _seed_dist_version(seed)
    if not seed_version:
        return None
    active = active_version if active_version is not None else _active_version()
    if _base_version(seed_version) == _base_version(active):
        return None
    try:
        seed_newer = (
            parse_version_tuple(_base_version(seed_version))
            > parse_version_tuple(_base_version(active))
        )
    except Exception:  # noqa: BLE001 — unorderable versions cannot claim drift
        return None
    if not seed_newer:
        return None
    return SeedDrift(seed_version=seed_version, active_version=active)
