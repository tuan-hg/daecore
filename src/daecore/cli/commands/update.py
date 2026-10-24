"""`daecore update` — one-command version promotion, side-by-side.

This module is the update command's adapter: it resolves what should be
installed (a local source tree or the newest stable release), probes what is
already current, invokes the one owning transition interface —
``daecore.daemon.activation`` — with the resolved plan, and renders its typed
outcome. Activation stages and proves the candidate; the candidate's journaled
update transaction then owns the maintenance fence, daemon stop, the runtime
pointer flip, verification, commit, automatic predecessor restoration before
commit, and the daemon restart after it. Convergence that follows a committed
update — host templates, the stable tool launcher, package-data migrations,
and assurance intents — remains here because it is installation currency, not
transaction state.
Schema and embedder changes run the normal cache-aware ``refresh --all``
path. ``update`` never chooses ``refresh --all --cold`` because only the operator may request a
clean-room rebuild that discards reusable work.

Side-by-side, never in place: the update runs FROM the current runtime and
provisions a fresh ``~/.daecore/runtime/daecore-<version>/`` without touching
a single file in the running one. Because no busy executable is ever
overwritten, there is no detached handoff and no platform split — one
continuous process on Windows and POSIX alike. The first update from a
tool-only install provisions the side-by-side runtime root; every later
update installs beside the active runtime.

Self-replacement discipline still holds: this process's in-memory modules are
the OLD runtime's, so everything that must observe the candidate — model
preparation before activation, and the post-commit convergence steps (setup,
drift planning, migrations) — executes as a SUBPROCESS of the candidate
runtime's executables; nothing trusts in-process imports of daecore code to
describe the new runtime.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe, package_build, runtime_use, term
from daecore._atomic_file import atomic_copy_file
from daecore.cli import data
from daecore.daemon.profile_setup import reconcile_assurance_intents as _reconcile_assurance_intents
from daecore.package_install import runtime_executable as _exe
from daecore.relay_support.environment import child_environment
from daecore.relay_support.protocol import maintenance_refusal
from daecore.subprocesses import console_handoff_kwargs, no_window_kwargs

# Terminal presentation rides `daecore.term` exclusively: the captured
# install stages flow through one live phase group, with `term.step`/
# `summary`/`panel` for results. No cursor repositioning outside term's live
# regions. Routine child output is captured while the lifecycle row remains
# active; a child that genuinely needs the terminal temporarily suspends that
# row before it streams or prompts.

def _venv_root(executable: str | Path | None = None) -> Path:
    """Root of the venv this CLI runs from (parent of Scripts/bin)."""
    exe = Path(executable or sys.executable).resolve()
    return exe.parent.parent


def resolve_source(source: str | None) -> str:
    """Resolve an explicit local tree, its recorded predecessor, or PyPI.

    The state record lets a local-only / pipx-installed-from-path daecore run a
    bare `daecore update` without re-passing --source. ``--source`` is
    intentionally local-only; published version pins and rollback belong to
    neither this flag nor this command.

    The registry is not the fallthrough. A runtime installed from an exact
    local artifact — a custody-verified wheel, an editable checkout — has no
    recorded source tree either, and resolving it to the published name would
    silently replace the exact artifact under test with whatever a registry
    serves. The published path therefore requires positive evidence that an
    index resolved this installation; without it the update refuses and names
    the source the operator must supply."""
    if not source:
        from daecore.daemon import update, update_state
        try:
            state = update_state.read_update_state()
        except update_state.UpdateStateError as exc:
            raise ValueError(
                f'{exc}; remove {update_state.update_state_path()} and rerun '
                '`daecore update` to use PyPI, or pass '
                '`--source <local-tree>` to record a local source'
            ) from exc
        if state is not None and state.source_kind == 'artifact':
            raise ValueError('this runtime came from an exact artifact; pass --source <local-tree> to choose an update source')
        recorded = state.source_path if state is not None and state.source_kind == 'local' else None
        if recorded and file_probe.path_is_file(Path(recorded) / 'pyproject.toml'):
            # `cmd_update` renders the recalled tree as a visible info line
            # after its header — resolution itself stays silent.
            return str(Path(recorded).resolve())
        if recorded:
            raise ValueError(
                f'recorded local update source is unavailable: {recorded}; '
                'pass --source <local-tree>'
            )
        origin = update.direct_artifact_origin()
        if origin is not None:
            raise ValueError(
                f'this runtime was installed from {origin}, not from a package '
                'index, so an update cannot resolve a published replacement for '
                'it; pass --source <local-tree> to update from a source tree, '
                'or reinstall from the index first'
            )
        return 'daecore'
    src = Path(source).resolve()
    if not file_probe.path_exists(src / 'pyproject.toml'):
        raise ValueError(
            f'--source must name a local source tree with pyproject.toml; '
            f'{source!r} does not'
        )
    return str(src)


@dataclass
class UpdatePlan:
    venv_root: Path
    install_spec: str
    current_version: str


def build_plan(args) -> UpdatePlan:
    venv_root = _venv_root()
    install_spec = resolve_source(getattr(args, 'source', None))
    from daecore import __version__

    return UpdatePlan(
        venv_root=venv_root,
        install_spec=install_spec,
        current_version=__version__,
    )


def _installed_version(venv_root: Path) -> str | None:
    """daecore version reported BY the target venv, queried out of process so a
    stale in-memory import (this process predates the install) can't answer for
    the freshly installed build. Best-effort: a missing/failed interpreter only
    forfeits the version line in the summary, never fails the update."""
    try:
        proc = runtime_use.runtime_run(
            [str(_exe(venv_root, 'python')), '-I', '-X', 'utf8', '-c',
             'import importlib.metadata as m; print(m.version("daecore"))'],
            capture_output=True, text=True, encoding='utf-8', errors='replace',
            env=_isolated_runtime_env(), **no_window_kwargs(),
        )
    except OSError:
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _isolated_runtime_env(overrides: dict | None = None) -> dict[str, str]:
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


def _update_convergence_env() -> dict[str, str]:
    """Mark candidate children that belong to this live update process."""
    from daecore.daemon.update import update_convergence_environment

    return update_convergence_environment()


def _installation_fenced_for_update() -> bool:
    """Keep the shared daemon down only for the installation-wide fence.

    A workspace-only disable must not stop other workspaces from regaining the
    shared daemon after an installation update. An unreadable user sentinel
    fails closed and keeps the daemon stopped.
    """
    from daecore.enablement import sentinel_state

    return sentinel_state(scope='user') != 'enabled'


def _templates_current(daecore_exe: str) -> bool:
    """True when installation-owned host templates need no refresh.

    Setup's host inventory is entirely user scoped. Its check and apply use
    the target runtime with no source Python overrides or temporary project.
    """
    proc = runtime_use.runtime_run(
        [daecore_exe, 'setup', '--check'],
        capture_output=True, text=True,
        encoding='utf-8', errors='replace',
        env=_isolated_runtime_env(_update_convergence_env()),
        **no_window_kwargs(),
    )
    return proc.returncode == 0


def _code_current(source_hash: str | None, current_rt: Path | None) -> bool:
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
    from daecore.daemon.update_state import UpdateStateError, read_update_state
    try:
        state = read_update_state()
    except UpdateStateError:
        return False
    if state is None or state.source_kind != 'local' or state.source_hash != source_hash:
        return False
    return state.runtime_target == (str(current_rt) if current_rt is not None else '')


def _published_code_current(
    target_version: str,
    current_rt: Path | None,
) -> bool:
    """True when the active managed runtime is exactly the published target.

    A matching package version in the tool seed is insufficient: the first
    managed update must still migrate that seed into ``runtime/current``.
    Requiring both the runtime-directory identity and its out-of-process
    distribution version also prevents a same-base local ``+src`` runtime from
    being mistaken for the published artifact.
    """
    if current_rt is None:
        return False
    return _installed_version(current_rt) == target_version


def _versions_equal(left: str, right: str) -> bool:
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


@dataclass(frozen=True)
class _ReconcileAction:
    name: str
    command: tuple[str, ...]


_SAFE_RECONCILE_COMMANDS = frozenset({
    ('refresh', '--all'),
    ('update',),
})

# The bridge answer is a plan over already-persisted fingerprints: config
# load plus a handful of index/store meta reads, with no model work. The
# bound is generous because a cold candidate venv pays full interpreter and
# import start-up; a probe that cannot answer inside it is treated as failed
# and the update fails closed.
_DRIFT_PLAN_TIMEOUT_SEC = 300.0

# The internal `_drift-plan` protocol version this updater understands. A
# candidate emitting a different integer changed the protocol deliberately;
# the probe fails closed rather than guessing at its plan.
_DRIFT_PLAN_SCHEMA = 2


def _remaining_reconcile_rules(
    new_exe: str, cwd: str, *, expected_version: str | None,
) -> list[_ReconcileAction] | None:
    """Actions the NEW runtime still plans (``[]`` = provably
    nothing), or ``None`` on any probe failure.

    The probe is plan-only (the hidden ``_drift-plan`` bridge) and runs
    through the NEW runtime so the hint reflects the fingerprints the installed
    code actually carries, and it names the actual owning command.

    Fail closed on every irregular answer: a timeout, an exit code other than
    the plan verdicts (0 clean / 3 drift), stdout that is not exactly one JSON
    object, an unexpected protocol version, an answer from a runtime other
    than ``expected_version``, or a planned command outside the closed safe
    vocabulary."""
    if not isinstance(expected_version, str) or not expected_version:
        # Without an independently read distribution version, the caller
        # cannot prove that the subprocess answer came from the runtime it
        # intended to probe.
        return None
    cmd = [new_exe, '_drift-plan']
    try:
        proc = runtime_use.runtime_run(cmd, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', cwd=cwd,
                              env=_isolated_runtime_env(_update_convergence_env()),
                              timeout=_DRIFT_PLAN_TIMEOUT_SEC, **no_window_kwargs())
        if proc.returncode not in (0, 3):
            return None
        # One JSON object and nothing else: json.loads refuses trailing text,
        # and any leading chrome breaks the parse, so a noisy child cannot
        # smuggle a plan past this read.
        payload = json.loads(proc.stdout)
        if not isinstance(payload, dict):
            return None
        if payload.get('ok') is not True:
            return None
        if payload.get('schema_version') != _DRIFT_PLAN_SCHEMA:
            return None
        responder = payload.get('runtime_version')
        if not isinstance(responder, str) or not responder:
            return None
        if not _versions_equal(responder, expected_version):
            return None
        planned = payload.get('planned')
        if not isinstance(planned, list):
            return None
        drift = payload.get('drift')
        if not isinstance(drift, bool) or drift != bool(planned):
            return None
        if proc.returncode != (3 if drift else 0):
            return None
        actions: list[_ReconcileAction] = []
        for rule in planned:
            if not isinstance(rule, dict):
                return None
            name = rule.get('name')
            command = rule.get('command')
            if (
                not isinstance(name, str)
                or not name
                or not isinstance(command, list)
                or not command
                or not all(isinstance(part, str) and part for part in command)
            ):
                return None
            command_tuple = tuple(command)
            if command_tuple not in _SAFE_RECONCILE_COMMANDS:
                return None
            actions.append(_ReconcileAction(name, command_tuple))
        return actions
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _converge_data_migrations(
    new_exe: str,
    rules: list[_ReconcileAction] | None,
    *,
    expected_version: str | None,
    update_lock,
    skip_models: bool,
    restart_daemon: bool,
) -> tuple[bool, str | None]:
    """Use the same candidate-owned transaction for an already-current package."""
    if rules is None:
        return False, 'the runtime could not inspect required data migrations'
    if not rules:
        return True, None
    from types import SimpleNamespace

    from daecore.daemon import update_state, update_transaction
    from daecore.inference import profile

    candidate = Path(new_exe).resolve().parent.parent
    receipt = update_state.read_update_state()
    record = profile.load_state_strict()
    if receipt is None or record is None or expected_version is None:
        return False, 'installed runtime provenance is required before data migration'
    request = SimpleNamespace(
        candidate_version=expected_version, predecessor_exe=new_exe,
        requested_mode=record.requested_mode, requested_source=record.requested_source,
        skip_models=skip_models, restart_daemon=restart_daemon,
        new_update_state=update_state.update_state_payload(receipt),
    )
    update_transaction.verify_protocol(candidate)
    journal_id = update_transaction.prepare_request(request, candidate)
    outcome = update_transaction.dispatch(update_lock=update_lock, journal_id=journal_id)
    return outcome.status == 'committed', None if outcome.status == 'committed' else outcome.detail


def _run(
    cmd: list[str],
    *,
    check: bool = True,
    quiet: bool = False,
    env: dict | None = None,
    isolated_python: bool = False,
    cwd: Path | str | None = None,
) -> int:
    """Run a subprocess as one update step.

    ``quiet=True`` captures output and surfaces it only on failure — keeps the
    fast install steps to a single clean status line. ``quiet=False`` streams,
    used for the genuinely long rebuild so the operator sees progress.
    ``env`` is merged on top of the current environment when provided, not used
    as a full replacement (a bare env= dict would drop PATH and break discovery).
    ``isolated_python`` removes import-path overrides for commands that must run
    the installed runtime rather than this process's source checkout.
    """
    merged_env = (
        _isolated_runtime_env(env)
        if isolated_python
        else child_environment(handoff=env)
    )
    kwargs = console_handoff_kwargs()
    if quiet:
        from tempfile import TemporaryFile

        from daecore.subprocesses import failure_output

        # Compiler output can be large. Keep it off the heap and preserve one
        # complete log per failure, while the terminal shows only its final detail.
        with TemporaryFile() as transcript:
            kwargs.update(no_window_kwargs())
            kwargs.update(stdout=transcript, stderr=subprocess.STDOUT)
            proc = runtime_use.runtime_run(cmd, env=merged_env, cwd=cwd, **kwargs)
            if proc.returncode != 0:
                detail = failure_output(transcript)
                if detail:
                    with term.suspend_live_output(stream=sys.stdout):
                        data.emit(detail + '\n', stream=sys.stderr, end='', flush=True)
    else:
        # A subprocess inherits the physical console but cannot participate in
        # this process's Rich live-region registry. Release the update row
        # before an interactive child writes or prompts, then reclaim it when
        # the child exits. Automatic long-running children use quiet=True and
        # leave the outer update row as the sole loader.
        with term.suspend_live_output(stream=sys.stdout):
            proc = runtime_use.runtime_run(cmd, env=merged_env, cwd=cwd, **kwargs)
    if check and proc.returncode != 0:
        raise RuntimeError(f'command failed (exit {proc.returncode}): {" ".join(cmd)}')
    return proc.returncode


def _refresh_host_configs(exe: str) -> int:
    """Converge Daecore-owned host blocks through ``exe``.

    ``--force`` is safe here because setup rewrites only sentinel-owned blocks
    and preserves surrounding user content; files without a Daecore marker are
    not overwritten. Both no-install healing and post-install refresh use this
    exact command so their ownership semantics cannot drift. Managed update is
    installation-wide: the host inventory resolves only user-owned targets.
    """
    return _run(
        [exe, 'setup', '--refresh-templates', '--yes', '--force'],
        check=False,
        quiet=True,
        env=_update_convergence_env(),
        isolated_python=True,
    )


@contextmanager
def _build_source_wheels(install_spec: str):
    """Keep locally built distributions alive through installation, then clean up.

    A checkout includes the compiled companion; a standalone Daecore source
    archive does not. Build every local package present, without substituting a
    registry version when its build fails. Published installs have no local work.
    A compiled core whose inputs match a published build is reused rather than
    rebuilt; one built here is published by the update once a runtime it was
    installed into has been validated and selected.
    """
    if not file_probe.path_is_dir(install_spec):
        yield None
        return
    import shutil
    from tempfile import TemporaryDirectory

    from packaging.utils import parse_wheel_filename

    from daecore.daemon.maintenance.events import emit_maintenance_event, measure_update_phases
    from daecore.package_install import private_uv_project, require_uv
    from daecore.paths import home
    from daecore.work import WorkArea

    uv = require_uv(sys.executable)
    source = Path(install_spec).resolve()
    projects = [('daecore', source, 'Building the Python package')]
    native = source / 'core'
    core_identity = None
    binary_identity = None
    if file_probe.path_exists(native):
        if not file_probe.path_is_file(native / 'pyproject.toml'):
            raise RuntimeError(f'compiled source is incomplete: {native / "pyproject.toml"} is missing')
        projects.insert(0, ('daecore-core', native, 'Building the compiled core'))
        core_identity = package_build.native_core_identity(native)
        binary_identity = package_build.native_binary_identity(native)
    with WorkArea(home()).allocate('source-wheels', reason='local package installation finished') as work:
        wheel_dir = work.payload
        wheel_dir.mkdir(mode=0o700)
        cached = package_build.cached_core_wheel(core_identity) if core_identity else None
        if cached is not None:
            # The copy is the reuse; a failed copy is an ordinary cache miss.
            with term.task('Reusing the compiled core', stream=sys.stdout) as progress:
                if atomic_copy_file(cached, wheel_dir / cached.name):
                    # Retention follows use: a revision an operator returns to stays published.
                    with suppress(OSError):
                        os.utime(cached.parent)
                else:
                    progress.set_note('the published wheel could not be copied; rebuilding')
                    cached = None
        refreshed = (package_build.refresh_core_readme(native, binary_identity, wheel_dir)
                     if core_identity is not None and cached is None else None)
        if refreshed is not None:
            term.step('ok', 'Compiled core metadata refreshed', detail='verified binaries reused', stream=sys.stdout)
        if core_identity is not None:
            emit_maintenance_event('update.core_reuse', disposition=(
                'cached' if cached is not None else 'readme_only' if refreshed is not None else 'build_required'))
        for name, project, label in projects:
            if name == 'daecore-core' and (cached is not None or refreshed is not None):
                continue
            # uv builds in a private folder, so nothing but this process, which
            # holds the work allocation, ever writes into the shared work group.
            # The build runs on this runtime's interpreter, as the compiled
            # core's tags must match it, never on whichever Python uv finds, and
            # reads no uv settings from the folder the operator runs it in.
            with (term.task(label, stream=sys.stdout), measure_update_phases(
                    'source_build_core' if name == 'daecore-core' else 'source_build_python'),
                  TemporaryDirectory(prefix='daecore-build-', ignore_cleanup_errors=True) as staging,
                  private_uv_project() as uv_project):
                rc = _run(
                    [uv, 'build', '--wheel', '--python', sys.executable, '--out-dir', staging, str(project)],
                    check=False, quiet=True, env={'UV_PROJECT': str(uv_project),
                                                 'DAECORE_BUILD_TIMINGS': str(Path(staging) / 'components.json')},
                )
                if name == 'daecore-core':
                    _report_core_build_timings(Path(staging) / 'components.json')
                if rc == 0:
                    for wheel in file_probe.path_glob(Path(staging), '*.whl'):
                        shutil.move(wheel, wheel_dir / wheel.name)
            if rc != 0:
                raise RuntimeError(f'failed to build {name} from {project}; see the build error above')
        wheels = sorted(file_probe.path_glob(wheel_dir, '*.whl'))
        try:
            identities = [parse_wheel_filename(path.name) for path in wheels]
        except ValueError as exc:
            raise RuntimeError('source build produced an invalid wheel filename') from exc
        if sorted(item[0] for item in identities) != sorted(name for name, _, _ in projects):
            raise RuntimeError('source build did not produce exactly the requested local packages')
        version = next(str(item[1]) for item in identities if item[0] == 'daecore')
        core = None
        if core_identity is not None:
            if package_build.native_core_identity(native) != core_identity:
                raise RuntimeError('compiled source changed during its build; retry from stable inputs')
            built = None if cached is not None else next(
                path for path, item in zip(wheels, identities, strict=True) if item[0] == 'daecore-core'
            )
            core = package_build.CompiledCore(core_identity, built, binary_identity)
        yield tuple(str(path) for path in wheels), version, core


def _report_core_build_timings(path: Path) -> None:
    """Retain content-free component durations after disposable build logs close."""
    import math

    from daecore.daemon.maintenance.events import emit_maintenance_event

    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
        if payload.get('schema') != 1:
            return
        for component, duration in payload['durations_ms'].items():
            if (component in {'toolchain', 'source_downloads', 'compiler_environment', 'openssl',
                              'sqlcipher_generation', 'storage_driver', 'rust_and_packaging'}
                    and type(duration) in (int, float) and math.isfinite(duration) and duration >= 0):
                emit_maintenance_event('update.build_component', component=component, duration_ms=duration)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        pass  # Optional diagnostics never replace the build's own outcome.


def _runtime_pip_install(artifacts: tuple[str, ...], *, core_identity: str | None = None):
    """Bind both local wheels to the runtime installer.

    The installer reads the wheels from a private temporary copy made by the
    process that owns the shared work group, so no shared file is read from
    another process and the candidate never carries the copy. uv links every
    unchanged distribution from its cache and writes console scripts for the
    candidate interpreter, so an update whose dependencies did not change
    copies almost nothing; it resolves against uv's index settings.
    """
    def _install(venv_dir: Path, _target_version: str) -> None:
        from daecore.package_install import install_wheels

        python = str(_exe(venv_dir, 'python'))
        install_wheels(python, artifacts)
        if core_identity is not None:
            package_build.record_core_identity(venv_dir, core_identity)
    return _install


def _skip_models_refusal_reason(
    *,
    skip_models: bool,
    accelerator_pending: bool,
    profile_state_pending: bool,
    embedding_execution_change: bool,
) -> str | None:
    if skip_models and (
        accelerator_pending or profile_state_pending or embedding_execution_change
    ):
        return (
            '--skip-models cannot be used while the execution profile or its '
            'persisted state is changing; candidate model probes are an '
            'activation prerequisite'
        )
    return None


def _human_version(version: str | None) -> str | None:
    """Return the package version without a content-addressed source suffix."""
    if version is None:
        return None
    return version.partition('+src')[0]


def _update_receipt(
    version_before: str | None,
    version_after: str | None,
    elapsed: str,
    *,
    host_rc: int,
    restarted: bool,
    ok: bool,
    release_notes_url: str | None = None,
    flow=None,
    remains_disabled: bool = False,
    source_refresh: bool = False,
    index_rebuild: tuple[str, dict | None] | None = None,
) -> None:
    """Render one closing summary for the version transition and daemon state.

    A data migration failure is an update failure even when the runtime pointer
    already moved. It must not receive the same panel or wording as a fully
    converged update. ``index_rebuild`` is the restarted Daecore's
    :func:`~daecore.daemon.status.rebuild_outlook`: a rebuild the new version
    needs runs in the background, saying when live sync resumes, or a durable
    pause holds it and the receipt names the action."""
    if not ok:
        if host_rc:
            term.fix_hint('daecore setup', stream=sys.stdout)
        if flow is None:
            term.summary(
                'Update failed',
                elapsed=elapsed,
                ok=False,
                stream=sys.stdout,
            )
        return

    version_before = _human_version(version_before)
    version_after = _human_version(version_after)
    if version_before and version_after and version_before != version_after:
        ver = f'{version_before} {term.arrow(sys.stdout)} {version_after}'
    else:
        ver = version_after or version_before or 'unknown'
    if source_refresh and version_before == version_after:
        ver += f' {term.glyph("·", sys.stdout)} local source refreshed'
    rows = [('Version', ver, ('cyan', 'bold'))]
    if release_notes_url is not None:
        rows.append(('Release notes', release_notes_url))
    # The wordmark already names Daecore, so its state leads the row.
    if remains_disabled:
        rows.append(('Disabled', 'run `daecore enable` when ready'))
    elif restarted:
        rows.append(('Online', 'open agent sessions reconnect on their next request'))
    else:
        rows.append(('Stopped', 'starts on the next tool call'))
    outlook, pause = index_rebuild or (None, None)
    if outlook == 'background':
        rows.append(('Index', f'rebuilding in the background {term.glyph("·", sys.stdout)} '
                              'live sync resumes when it finishes'))
    if flow is not None:
        # The one work row spans the whole update; the verdict carries its time.
        flow.complete_stage(timed=False)
        term.brand_panel(rows, stream=sys.stdout)
    else:
        term.panel('Update Daecore', rows, stream=sys.stdout)
    if outlook == 'paused':
        # A durable pause keeps the rebuild from running by itself.
        term.step('warn', 'Index rebuild paused', detail=pause.get('detail') or None,
                  fix=pause.get('required_action') or None, stream=sys.stdout)
    if flow is None:
        term.summary(
            'Updated',
            elapsed=elapsed, stream=sys.stdout,
        )


def _index_rebuild_outlook() -> tuple[str, dict | None] | None:
    """What becomes of the index rebuild the restarted Daecore needs for the new version's policy."""
    from daecore.daemon.status import build_snapshot, rebuild_outlook

    try:
        return rebuild_outlook(build_snapshot())
    except Exception:  # noqa: BLE001 - a status probe never fails the receipt
        return None


def render_not_applied(outcome, *, flow=None) -> None:
    """An update that changed nothing: its cause once, then an honest verdict."""
    for note in outcome.notes:
        term.step('warn', 'Cleanup', detail=note, stream=sys.stderr)
    term.step('fail', 'Could not switch to the new version', detail=outcome.detail,
              fix=outcome.repair, stream=sys.stderr)
    if flow is not None:
        flow.finish('failed', title='Update not applied', detail='nothing changed')


def render_restored_failure(outcome, *, service: tuple[str, str | None], flow=None) -> None:
    """A failed update that restored the previous version. The update worker
    already showed the failing step and its cause where it happened; the
    command that brings Daecore back sits on its own ``fix:`` line."""
    for note in outcome.notes:
        term.step('warn', 'Recovery', detail=note, stream=sys.stdout)
    state, command = service
    detail = f'Previous version restored {term.glyph("·", sys.stdout)} {state}'
    if flow is not None:
        if command:
            term.fix_hint(command, stream=sys.stdout)
        flow.finish('failed', title='Update failed', detail=detail)
    else:
        term.step('fail', 'Update failed', detail=detail, fix=command, stream=sys.stderr)


def _restored_service(outcome, *, remains_disabled: bool, no_restart: bool) -> tuple[str, str | None]:
    """How Daecore was left after a restored update, and the command that resumes it."""
    if outcome.daemon_restarted:
        return 'Daecore is running it again', None
    if remains_disabled:
        return 'Daecore stays disabled', 'daecore enable'
    if no_restart:
        return 'Daecore was left stopped', 'daecore restart'
    return 'Daecore did not restart', 'daecore restart'


def _repair_models(args) -> int:
    """`update --models`: setup's model step for the installed version. Every
    model file is verified, a missing or damaged one is downloaded again and
    each model is probed; no update source is resolved and no code changes, so
    every installation can repair its models. On a GPU profile a maintenance
    lease refuses every other start until the test ends, and a running Daecore
    stops first: its models hold the device memory the probes need. A running
    Daecore then starts again to load the models."""
    from daecore import envconf, exit_codes
    from daecore._exclusive_lock import lock_fault
    from daecore.cli.commands.models import cmd_models_prepare
    from daecore.relay_support.protocol import MODEL_REPAIR_COMMAND

    if getattr(args, 'source', None) or getattr(args, 'skip_models', False):
        term.step('fail', '--models repairs the installed version on its own',
                  detail='leave out --source and --skip-models', stream=sys.stderr)
        return exit_codes.USAGE
    if getattr(args, 'classifier', None) is not None:
        from daecore.daemon.classifier_setup import configure_classifier

        return configure_classifier(args.classifier, assume_yes=bool(getattr(args, 'yes', False)),
                                    no_restart=bool(getattr(args, 'no_restart', False)))
    from daecore.daemon import runtime
    from daecore.daemon.activation import request_daemon_stop
    from daecore.daemon.status import build_snapshot
    from daecore.daemon.switching import restart_runtime_daemon
    from daecore.inference.profile import active_profile
    from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease

    lease = None
    if active_profile().profile.mode != 'cpu':
        # Held until the test ends, the maintenance lease refuses every other
        # start of Daecore and waits out one already under way.
        try:
            attempt = acquire_lifecycle_lease(
                LifecycleMode.MAINTENANCE, operation='model test',
                timeout_sec=float(envconf.get('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC')),
            )
            lease = attempt.lease
            if lease is None:
                raise RuntimeError(attempt.decision.reason or 'another lifecycle operation is active')
        except (OSError, RuntimeError, ValueError) as exc:
            if lock_fault(exc) is not None:
                raise  # A lock fault is the operator's to repair; the command boundary reports it.
            term.step('fail', 'Holding off other starts of Daecore', detail=term.reason(exc), stream=sys.stderr)
            return exit_codes.FAILED
    running = stopped = False
    rc = exit_codes.FAILED
    try:
        running = bool(build_snapshot().get('alive'))
        if lease is not None and running:
            # A stop can fail after Daecore exited, so once asked for it counts.
            stopped = True
            try:
                if request_daemon_stop():
                    term.step('info', 'Stopped Daecore', detail='its models hold GPU memory the model test needs',
                              stream=sys.stdout)
            except (OSError, RuntimeError) as exc:
                term.step('fail', 'Stopping Daecore', detail=term.reason(exc), stream=sys.stderr)
                return exit_codes.FAILED
        rc = cmd_models_prepare(args, rerun=MODEL_REPAIR_COMMAND)
    finally:
        if lease is not None:
            lease.release()
        # Daecore loads models only when it starts: a running one starts again
        # to use the repair, and one this step stopped starts again even after
        # a failure or an error. A stopped one loads them when next started.
        if (running and (stopped or rc in {exit_codes.OK, exit_codes.PARTIAL})
                and not getattr(args, 'no_restart', False) and not _installation_fenced_for_update()):
            current = runtime.current_target()
            daecore_exe = str(_exe(current if current is not None else _venv_root(), 'daecore'))
            if not restart_runtime_daemon(daecore_exe):
                term.step('fail', 'Restarting Daecore', detail='Daecore did not start again after the model test',
                          fix='daecore restart', stream=sys.stderr)
                rc = exit_codes.FAILED
    if rc in (exit_codes.OK, exit_codes.PARTIAL):
        from daecore.daemon.labeler import report_labeling

        report_labeling()
    return rc


def _unfinished_update_detail(
    *,
    host_rc: int = 0,
    relay_error: str | None = None,
    launcher_error: str | None = None,
    migration_error: str | None = None,
    intent_error: str | None = None,
    state_error: str | None = None,
) -> str:
    """Name every unfinished post-install step in one plain closing line."""
    unfinished: list[str] = []
    if host_rc:
        unfinished.append('agent connections')
    if relay_error is not None:
        unfinished.append('the MCP relay')
    if launcher_error is not None:
        unfinished.append('the Daecore command')
    if migration_error is not None:
        unfinished.append('stored data')
    if intent_error is not None:
        unfinished.append('health-check settings')
    if state_error is not None:
        unfinished.append('the installed-version record')
    joined = ', '.join(unfinished) if unfinished else 'final verification'
    return f'Daecore was installed, but setup did not finish: {joined}'


def _assurance_intent_reconciliation_pending() -> bool:
    """Return whether update-owned acceleration intent needs reconciliation."""
    from daecore.assurance.intent import (
        ActivationIntent,
        intent_registry_path,
        read_intent_registry,
    )

    registry = read_intent_registry(intent_registry_path())
    record = registry.records.get("models.acceleration")
    return (
        record is None
        or (
            record.source != "operator"
            and record.intent is not ActivationIntent.ENABLED
        )
    )



def _pending_update_target() -> Path | None:
    """The runtime dir a pending update record still names, if any."""
    from daecore.daemon import update_state

    state = update_state.read_pending_update_state()
    if state is None or not state.runtime_target:
        return None
    return Path(state.runtime_target)


def cmd_update(args) -> int:
    """Run a managed update, using a lifecycle rail for mutating convergence."""
    from daecore import exit_codes
    from daecore.daemon import switching, update

    rail = None
    preflight = ExitStack()
    # An explicit update has one authority window, including currency reads
    # and the no-op convergence path. Acquiring later would let a peer update
    # change runtime/profile/host state between planning and activation. This
    # is never a background poll: passive release awareness uses its own short
    # read-compare-write lock and cannot enter this command.
    update_lock = update.acquire_update_lock(switching.update_lock_path())
    if update_lock is None:
        term.step(
            'fail',
            'Another daecore update is already in flight',
            detail='wait for it to finish, then re-run `daecore update`',
            stream=sys.stderr,
        )
        return exit_codes.FAILED

    def _activate_flow(title: str):
        nonlocal rail
        if rail is None:
            preflight.close()
            rail = term.lifecycle(title, stream=sys.stdout)
            rail.__enter__()
        return rail

    try:
        if sys.stdout.isatty():
            checking = preflight.enter_context(term.ChildFlow(stream=sys.stdout))
            checking.stage('preflight', 'Checking the installed version and update requirements')
        from daecore.daemon.update_transaction import recover_pending

        recovered = recover_pending(update_lock=update_lock)
        if recovered is not None and recovered.status not in {'committed', 'failed-restored'}:
            term.step('fail', 'Update recovery', detail=recovered.detail, stream=sys.stderr)
            return exit_codes.FAILED
        with ExitStack() as build_resources:
            rc = _cmd_update(
                args, activate_flow=_activate_flow, update_lock=update_lock,
                build_resources=build_resources, finish_checking=preflight.close,
            )
        if rail is not None and not rail.finished:
            rail.finish(
                'complete' if rc == exit_codes.OK else 'failed',
                detail=(
                    'update finished without a final check'
                    if rc == exit_codes.OK
                    else 'update stopped before it finished; see the error above'
                ),
            )
        return rc
    finally:
        try:
            preflight.close()
            if rail is not None:
                rail.__exit__(*sys.exc_info())
        finally:
            update_lock.release()


def _cmd_update(
    args, *, activate_flow=None, update_lock, build_resources: ExitStack,
    finish_checking,
) -> int:
    """Explicitly update Daecore side-by-side, then converge host templates.

    Side-by-side, never in place: the update runs FROM the current
    runtime and provisions a fresh ``~/.daecore/runtime/daecore-<version>/``
    without touching a single file in the running one, so there is no busy-exe
    lock to dodge and no detached handoff on any platform. The first update
    from a tool-only install provisions the side-by-side runtime root; every
    later update installs beside the active runtime and flips.

    Package data migration is part of update completion. The freshly installed
    runtime runs the owning normal rebuild commands and must re-plan cleanly.
    Clean-room ``refresh --all --cold`` remains operator-triggered only.

    Exit codes: OK only after code, launcher, host configuration, and package
    data agree; FAILED when any installation or convergence step fails; USAGE
    for a bad ``--source``. ``--models`` runs only the model step and returns
    its code.
    """
    from daecore import exit_codes

    flow = None

    if getattr(args, 'classifier', None) is not None and not getattr(args, 'models', False):
        term.step('fail', '--classifier requires --models', stream=sys.stderr)
        return exit_codes.USAGE
    if getattr(args, 'models', False):
        finish_checking()
        return _repair_models(args)

    try:
        plan = build_plan(args)
    except ValueError as exc:
        term.step(
            'fail',
            'Update source could not be resolved',
            detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore update --help', stream=sys.stderr)
        term.summary('Update request refused', ok=False, stream=sys.stderr)
        return exit_codes.USAGE

    from daecore.config import load_authority, resolve_setting
    from daecore.daemon import runtime, update, update_state
    from daecore.inference.memory_budget import pin_gpu_reserve_mb

    pin_gpu_reserve_mb(resolve_setting(load_authority('ordinary').raw, 'resources.gpu_reserve_mb'))
    current_rt = runtime.current_target()
    from _daecore_entry import seed_manager

    adopting_runtime = current_rt is None and seed_manager(plan.venv_root) is not None
    # The pre-update executable: the active runtime's, or (first adoption) this
    # pipx venv's. Used only for the currency probe and the GPU-flavor carry-over.
    pre_venv = current_rt if current_rt is not None else plan.venv_root
    daecore_exe_pre = str(_exe(pre_venv, 'daecore'))

    reconcile_cwd = str(Path.cwd())

    # --- Live currency and runtime checks (before any install). ---
    # A bare explicit update always polls PyPI when it owns a published runtime;
    # updates.check controls passive notices only. Local trees use their
    # exact packaged bytes for install currency and committed Git revision only
    # for passive awareness.
    source_hash = package_build.source_tree_hash(plan.install_spec)
    pre_python = str(_exe(pre_venv, 'python'))
    from daecore.daemon import activation, switching
    from daecore.inference import profile as execution_profile
    from daecore.inference.accelerator import (
        runtime_install_plan,
        verify_runtime_provider,
    )

    profile_view = execution_profile.load_state()
    profile_record = profile_view.record
    profile_suspect = execution_profile.effective_suspect(execution_profile.active_profile()) is not None
    profile_activation_unproven = not execution_profile.activation_proven()
    try:
        (
            target_profile, requested_mode, requested_source, _,
        ) = execution_profile.select_update_target(None, profile_record, pre_python)
    except execution_profile.ProfileNotSupported as exc:
        term.step(
            'fail',
            'Accelerator override is not supported on this machine',
            detail=f'{exc}; the active runtime is unchanged',
            stream=sys.stderr,
        )
        term.fix_hint(
            f"daecore setup --accelerator <{'|'.join(exc.supported_modes)}>",
            stream=sys.stderr,
        )
        term.summary('Update request refused', ok=False, stream=sys.stderr)
        return exit_codes.USAGE
    except RuntimeError as exc:
        term.step(
            'fail',
            'Current accelerator could not be verified',
            detail=f'{exc}; the active runtime is unchanged',
            stream=sys.stderr,
        )
        term.fix_hint('daecore setup --accelerator <auto|cpu>', stream=sys.stderr)
        return exit_codes.FAILED
    target_accelerator_mode = target_profile.mode
    target_runtime_plan = runtime_install_plan(target_accelerator_mode)
    accelerator_satisfied, _accelerator_detail = verify_runtime_provider(
        target_runtime_plan,
        python_executable=pre_python,
    )
    accelerator_pending = not accelerator_satisfied
    # The record must exist and name the target profile; anything else is
    # state drift the candidate transaction converges under its own fence.
    profile_state_pending = update.profile_record_needs_rewrite(
        profile_record,
        target_profile=target_profile,
        requested_mode=requested_mode,
        requested_source=requested_source,
        current_runtime=current_rt,
        runtime_version=target_runtime_plan.runtime_version,
        runtime_distribution=execution_profile.distribution_for_mode(
            target_profile.mode,
        ),
        profile_suspect=profile_suspect,
    )
    # This is a read-only currency probe. The candidate's own planner repairs
    # missing execution stamps or changed embedding identity under its fence.
    try:
        served_embedding = update.index_embedding_identity()
    except update.ConfigUnavailableError as exc:
        term.step(
            'fail',
            'Configuration could not be loaded',
            detail=(
                f'{exc}; the update cannot prove embedding compatibility for '
                'the served index. Candidate convergence needs the same '
                'configuration. Fix the configuration '
                '(`daecore doctor`), then re-run `daecore update`'
            ),
            stream=sys.stderr,
        )
        return exit_codes.FAILED
    embedding_execution_change = update.embedding_transition_required(
        served_embedding, target_profile,
    )
    skip_models_refusal = _skip_models_refusal_reason(
        skip_models=bool(getattr(args, 'skip_models', False)),
        accelerator_pending=accelerator_pending,
        profile_state_pending=profile_state_pending,
        embedding_execution_change=embedding_execution_change,
    )
    if skip_models_refusal is not None:
        term.step(
            'fail', 'Model preparation cannot be skipped',
            detail=skip_models_refusal, stream=sys.stderr,
        )
        term.fix_hint('daecore update', stream=sys.stderr)
        return exit_codes.USAGE

    published_poll = None
    published_target_version: str | None = None
    code_current = _code_current(source_hash, current_rt)
    if source_hash is None:
        published_poll = update.poll_pypi_latest()
        if published_poll.error or published_poll.latest_version is None:
            term.step(
                'fail',
                'Could not resolve the latest stable PyPI release',
                detail=(
                    f'{published_poll.error or "no stable version returned"}; '
                    'the active runtime is unchanged'
                ),
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        active_version = _installed_version(pre_venv) or plan.current_version
        published_target_version = published_poll.latest_version
        if not update.version_is_newer(published_target_version, active_version):
            published_target_version = active_version
        code_current = _published_code_current(published_target_version, current_rt)

    seed_drift = None
    try:
        seed_drift = runtime.detect_seed_drift()
    except Exception:  # noqa: BLE001 — a seed probe must never wedge update
        seed_drift = None
    if seed_drift is not None:
        code_current = False

    runtime_repair_detail: str | None = None
    if code_current:
        try:
            update.validate_runtime_candidate(pre_venv)
        except RuntimeError as exc:
            runtime_repair_detail = str(exc)
    runtime_repair_pending = runtime_repair_detail is not None
    if code_current and runtime_repair_detail is None and profile_activation_unproven:
        runtime_repair_detail = (
            'execution profile has no completed provider-and-model proof'
        )
        runtime_repair_pending = True

    # The stable relay copy and the tool launcher must follow the active
    # runtime; custody reports which of them fell behind. An owned artifact
    # the runtime cannot vouch for is attempted too, so its publication fails
    # in the receipt instead of the update reporting success around it.
    launcher_pending = False
    relay_pending = False
    if current_rt is not None:
        artifacts = runtime.artifact_currency(current_rt)
        pending_artifacts = {*artifacts.stale, *artifacts.unassessable}
        launcher_pending = 'launcher' in pending_artifacts
        relay_pending = 'relay' in pending_artifacts

    templates_stale = False
    reconcile_pending = False
    try:
        intent_pending = _assurance_intent_reconciliation_pending()
    except (OSError, ValueError, RuntimeError):
        intent_pending = True
    reconcile_rules: list[_ReconcileAction] | None = []
    pre_installed_version = _installed_version(pre_venv)
    if code_current:
        templates_stale = not _templates_current(daecore_exe_pre)
        reconcile_rules = _remaining_reconcile_rules(
            daecore_exe_pre,
            reconcile_cwd,
            expected_version=pre_installed_version,
        )
        reconcile_pending = reconcile_rules is None or bool(reconcile_rules)

    if (
        code_current
        and not templates_stale
        and not reconcile_pending
        and not accelerator_pending
        and not runtime_repair_pending
        and not launcher_pending
        and not relay_pending
        and not intent_pending
        and not profile_state_pending
        and not embedding_execution_change
    ):
        finish_checking()
        version = _human_version(pre_installed_version)
        term.summary(
            'Daecore is already up to date' + (f' (v{version})' if version else ''),
            stream=sys.stdout,
        )
        return exit_codes.OK

    if activate_flow is not None:
        local = file_probe.path_is_dir(plan.install_spec)
        mode = 'source tree' if local else 'published package'
        flow = activate_flow(
            f'Updating from {plan.install_spec}' if local else 'Updating from the published package',
        )
        if not code_current:
            convergence_detail = 'code update required'
        elif runtime_repair_pending:
            convergence_detail = f'installed files need repair · {runtime_repair_detail}'
        elif accelerator_pending:
            convergence_detail = 'hardware support needs updating'
        else:
            convergence_detail = 'agent connections or stored data need updating'
        flow.stage(
            'resolved',
            'Verifying the update source',
            detail=f'{mode} · {plan.install_spec}',
        )
        flow.stage(
            'preflight',
            'Resolving required changes',
            detail=convergence_detail,
        )

    if (code_current and not accelerator_pending and not runtime_repair_pending
            and not profile_state_pending and not embedding_execution_change):
        # Nothing to install. Converge every remaining owned surface through
        # the active runtime; a run with nothing pending stays a one-line no-op.
        setup_rc = 0
        launcher_error: str | None = None
        if templates_stale:
            if flow is not None:
                flow.stage(
                    'apply',
                    'Updating agent connections',
                    detail='installed connection files need an update',
                )
            setup_rc = _refresh_host_configs(daecore_exe_pre)
            if setup_rc != 0:
                term.step(
                    'fail',
                    'Agent connection update',
                    detail=f'setup exited with code {setup_rc}',
                    stream=sys.stdout,
                )
                term.fix_hint(
                    'daecore setup --refresh-templates --yes --force',
                    stream=sys.stdout,
                )
        relay_error: str | None = None
        if relay_pending and current_rt is not None:
            try:
                runtime.publish_relay(current_rt)
            except RuntimeError as exc:
                relay_error = str(exc)
                term.step(
                    'fail', 'MCP relay update', detail=relay_error,
                    stream=sys.stderr,
                )
        if launcher_pending and current_rt is not None:
            try:
                runtime.publish_seed_launcher(current_rt)
            except RuntimeError as exc:
                launcher_error = str(exc)
                term.step(
                    'fail', 'Daecore command update', detail=launcher_error,
                    stream=sys.stderr,
                )
        migration_error: str | None = None
        if reconcile_pending:
            _ok, migration_error = _converge_data_migrations(
                daecore_exe_pre,
                reconcile_rules,
                expected_version=pre_installed_version,
                update_lock=update_lock,
                skip_models=bool(getattr(args, 'skip_models', False)),
                restart_daemon=not getattr(args, 'no_restart', False),
            )
            if migration_error is not None:
                term.step(
                    'fail', 'Stored data update', detail=migration_error,
                    stream=sys.stderr,
                )
        intent_error = _reconcile_assurance_intents() if intent_pending else None
        if intent_error is not None:
            term.step(
                'fail',
                'Health-check settings',
                detail=intent_error,
                stream=sys.stderr,
            )
        if (
            setup_rc != 0
            or relay_error is not None
            or launcher_error is not None
            or migration_error is not None
            or intent_error is not None
        ):
            detail = _unfinished_update_detail(
                host_rc=setup_rc,
                relay_error=relay_error,
                launcher_error=launcher_error,
                migration_error=migration_error,
                intent_error=intent_error,
            )
            if flow is None:
                term.summary(detail, ok=False, stream=sys.stdout)
            else:
                flow.finish('failed', detail=detail)
            return exit_codes.FAILED
        if flow is not None:
            term.brand_panel([('Version', _human_version(pre_installed_version) or 'unavailable', ('cyan', 'bold'))],
                             stream=sys.stdout)
            flow.finish('complete', title='Stored data updated' if reconcile_pending else 'Configuration refreshed')
        else:
            term.summary(f'Already up to date {term.glyph("·", sys.stdout)} {_human_version(pre_installed_version) or "version unavailable"}', ok=True, stream=sys.stdout)
        return exit_codes.OK

    if adopting_runtime:
        term.step(
            'info', 'Preparing managed updates',
            detail='creating the versioned install directory', stream=sys.stdout,
        )

    # --- Resolve the target: build the wheel (--source) or PyPI latest. ---
    t_start = time.monotonic()
    if flow is not None:
        # One work row stands for preparing, installing and verifying: it
        # settles once the receipt confirms success, under the verdict's time.
        flow.stage(
            'preflight',
            'Preparing the update',
            detail='building the local source or selecting the newest stable release',
            settled='New version installed and verified',
        )
    try:
        built = build_resources.enter_context(_build_source_wheels(plan.install_spec))
        if built is not None and package_build.source_tree_hash(plan.install_spec) != source_hash:
            raise RuntimeError('source files changed during the build; retry from a stable checkout')
    except RuntimeError as e:
        term.step(
            'fail', 'Could not build the update',
            detail=f'{e}; the current version is unchanged', stream=sys.stderr,
        )
        return exit_codes.FAILED
    core: package_build.CompiledCore | None = None
    if built is not None:
        artifacts, base_version, core = built
        candidate_version = base_version
        # A same-version rebuild of a local tree (changed source, unchanged
        # version) must still land in a fresh runtime dir rather than no-op on
        # the version match, so disambiguate the dir by a source-content hash.
        target_version = f'{base_version}+src{source_hash}' if source_hash else base_version
        pip_install = _runtime_pip_install(artifacts, core_identity=core.identity if core is not None else None)
    else:
        if published_target_version is None:
            term.step(
                'fail',
                'Could not resolve a published update target',
                detail='the current version is unchanged',
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        target_version = published_target_version
        candidate_version = published_target_version
        pip_install = None  # the default seam installs daecore==<version>

    # What the installer is asked to resolve, fixed BEFORE any flavor suffix is added.
    # The suffix names a directory, never a published distribution.
    requirement_version = target_version
    runtime_root = update.default_runtime_root()
    repair_needed = accelerator_pending or runtime_repair_pending
    if repair_needed:
        # A provider switch or same-version runtime repair must land beside the
        # active directory. The suffix names a directory only; the installer still receives
        # the real published/source version above.
        separator = '.' if '+' in target_version else '+'
        target_version = f'{target_version}{separator}{target_accelerator_mode}'
        protected = [
            target
            for target in (
                switching.durable_pending_target(),
                _pending_update_target(),
            )
            if target is not None
        ]
        try:
            target_version, naming_notes = update.resolve_candidate_target(
                runtime_root,
                target_version,
                current_runtime=current_rt,
                protected=protected,
            )
        except (OSError, RuntimeError) as exc:
            term.step('fail', 'Could not prepare the new version', detail=str(exc), stream=sys.stderr)
            return exit_codes.FAILED
        for level, label, detail in naming_notes:
            term.step(level, label, detail=detail, stream=sys.stdout)
    display_target_version = _human_version(target_version) or target_version

    term.step(
        'info',
        f'Installing Daecore {display_target_version}',
        detail='preparing and checking the new copy before switching',
        stream=sys.stdout,
    )

    def _notify(kind: str, label: str, detail: str | None = None) -> None:
        if kind == 'stage':
            # Subprocess work updates the one live row without claiming that
            # a major stage completed merely because another message arrived.
            term.step('info', label, detail=detail, stream=sys.stdout)
        elif kind == 'warn':
            term.step('warn', label, detail=detail, stream=sys.stdout)
        else:
            term.step('info', label, detail=detail, stream=sys.stdout)

    candidate_target = runtime_root / f'daecore-{target_version}'
    candidate_update_state = update_state.UpdateState(
        source_kind='local' if source_hash is not None else 'published',
        installed_version=candidate_version,
        runtime_target=str(candidate_target),
        source_path=plan.install_spec if source_hash is not None else None,
        source_hash=source_hash,
        source_revision=(
            update.committed_revision(plan.install_spec)
            if source_hash is not None else None
        ),
        checked_at=time.time(),
    )
    remains_disabled = _installation_fenced_for_update()
    request = activation.UpdateActivationRequest(
        target_version=target_version,
        candidate_version=candidate_version,
        requirement_version=requirement_version,
        runtime_root=runtime_root,
        requested_mode=requested_mode,
        requested_source=requested_source,
        skip_models=bool(getattr(args, 'skip_models', False)),
        restart_daemon=(
            not getattr(args, 'no_restart', False)
            and not remains_disabled
        ),
        predecessor_exe=daecore_exe_pre,
        new_update_state=update_state.update_state_payload(candidate_update_state),
        pip_install=pip_install,
        explicit_accelerator=False,
    )
    outcome = activation.run_update_transition(
        request,
        notify=_notify,
        update_lock=update_lock,
    )
    if (
        core is not None and core.built is not None and outcome.target_dir is not None
        and outcome.status in ('committed', 'committed-incomplete')
        and package_build.installed_core_identity(outcome.target_dir) == core.identity
    ):
        # Only now has a runtime carrying this core been validated and selected.
        # The runtime's own record says so, whether this run installed it, a
        # retry adopted it, or a recovered transition selected it.
        failure = package_build.store_core_wheel(core.identity, core.built, binary_identity=core.binary_identity)
        if failure is not None:
            term.step('warn', 'Compiled core not kept for reuse', detail=failure, stream=sys.stdout)

    if outcome.status == 'refused-maintenance':
        payload = outcome.maintenance_payload or {
            'operation': 'update',
            'reason': outcome.detail,
        }
        with term.suspend_live_output(stream=sys.stderr):
            data.emit(json.dumps(
                maintenance_refusal(**payload), sort_keys=True,
            ), stream=sys.stderr)
        if flow is not None:
            flow.finish('failed', detail='another maintenance operation is active')
        return exit_codes.FAILED
    if outcome.status in ('refused-state', 'refused-downgrade'):
        for note in outcome.notes:
            term.step('warn', 'Cleanup', detail=note, stream=sys.stderr)
        term.step(
            'fail',
            'Could not switch to the new version'
            if outcome.status == 'refused-state'
            else 'Older version refused',
            detail=outcome.detail,
            stream=sys.stderr,
        )
        if flow is not None:
            flow.finish(
                'failed',
                detail=(
                    'the new version is older than the running version'
                    if outcome.status == 'refused-downgrade'
                    else 'the new version could not be selected safely'
                ),
            )
        return exit_codes.FAILED
    if outcome.status == 'committed-incomplete':
        term.step('fail', 'New version selected; update completion needs a retry', detail=outcome.detail, stream=sys.stderr)
        term.fix_hint('daecore update', stream=sys.stderr)
        if flow is not None:
            flow.finish('failed', title='Update applied; completion needs attention', detail='Startup or cleanup remains incomplete')
        return exit_codes.FAILED
    if outcome.status == 'failed':
        render_not_applied(outcome, flow=flow)
        return exit_codes.FAILED
    if outcome.status == 'restoration-failed':
        # A failed restoration is never an ordinary update failure: the
        # transition journal still holds the exact predecessor, and the next
        # update resumes recovery rather than starting fresh.
        for note in outcome.notes:
            term.step('warn', 'Recovery', detail=note, stream=sys.stderr)
        term.step(
            'fail',
            'Update failed and the previous version was not fully restored',
            detail=outcome.detail,
            stream=sys.stderr,
        )
        term.fix_hint('daecore update', stream=sys.stderr)
        term.fix_hint('daecore doctor', stream=sys.stderr)
        if flow is not None:
            flow.finish(
                'failed',
                detail=(
                    'recovery is incomplete; the recovery record was kept'
                ),
            )
        return exit_codes.FAILED
    if outcome.status == 'failed-restored':
        render_restored_failure(outcome, flow=flow, service=_restored_service(
            outcome, remains_disabled=remains_disabled, no_restart=bool(getattr(args, 'no_restart', False)),
        ))
        return exit_codes.FAILED
    if outcome.status != 'committed':
        term.step(
            'fail',
            'Runtime activation returned an unrecognized outcome',
            detail=f'status {outcome.status!r}; the update did not converge',
            stream=sys.stderr,
        )
        if flow is not None:
            flow.finish('failed', detail='the updater returned an unknown result')
        return exit_codes.FAILED
    new_venv = outcome.target_dir
    assert new_venv is not None
    new_exe = str(_exe(new_venv, 'daecore'))
    if outcome.reused_existing:
        term.step(
            'info',
            'Prepared version reused',
            persistent=True,
            stream=sys.stdout,
        )

    # --- Post-commit convergence. The pair is committed and verified; these
    # steps make the rest of the installation current. A failure here is an
    # update failure, but it never rolls the committed pair back — a defect
    # after commit is corrected forward.
    state_error: str | None = None
    term.step('info', 'Verifying installation', detail='updating agent connections', stream=sys.stdout)
    host_rc = _refresh_host_configs(new_exe)
    if host_rc != 0:
        term.step(
            'fail',
            'Agent connection update',
            detail=f'setup exited with code {host_rc}',
            stream=sys.stdout,
        )
        term.fix_hint(
            'daecore setup --refresh-templates --yes --force',
            stream=sys.stdout,
        )

    term.step('info', 'Updating the Daecore command', detail='keeping the stable command current')
    launcher_error: str | None = None
    try:
        runtime.publish_seed_launcher(new_venv)
    except RuntimeError as exc:
        launcher_error = str(exc)
    if launcher_error is not None:
        term.step(
            'fail', 'Daecore command update', detail=launcher_error,
            stream=sys.stderr,
        )

    new_installed_version = _installed_version(new_venv)
    # The candidate verified data under its exclusive fence. New accepted
    # writes may accrue migration debt after reopening; that is not evidence
    # that the already-decided update failed and must not trigger a replay.
    migration_error = None

    intent_error = _reconcile_assurance_intents()
    if intent_error is not None:
        term.step(
            'fail',
            'Health-check settings',
            detail=intent_error,
            stream=sys.stderr,
        )

    # Provenance is part of the journaled commit. Read it back here rather than
    # publishing a second, non-transactional receipt after the commit point.
    term.step('info', 'Verifying the installed version', detail='reading back the update record')
    version_after = new_installed_version
    current_after = runtime.current_target()
    if version_after is None or current_after is None:
        state_error = 'the promoted runtime identity could not be read'
    else:
        try:
            state = update_state.read_update_state()
        except (OSError, update_state.UpdateStateError, ValueError) as exc:
            state_error = str(exc)
        else:
            expected_state = update_state.update_state_from_payload(
                request.new_update_state,
            )
            if (
                state is None
                or not update_state.same_update_provenance(state, expected_state)
                or Path(state.runtime_target).resolve() != current_after.resolve()
                or version_after != state.installed_version
            ):
                state_error = (
                    'the committed update receipt does not match the active runtime'
                )
    if state_error is not None:
        term.step(
            'fail',
            'Update receipt publication failed',
            detail=(
                f'{state_error}; the runtime was installed, but its source '
                'provenance was not recorded'
            ),
            stream=sys.stderr,
        )

    if (
        host_rc != 0
        or state_error is not None
        or launcher_error is not None
        or migration_error is not None
        or intent_error is not None
    ):
        final_rc = exit_codes.FAILED
    else:
        final_rc = exit_codes.OK

    total = term._fmt_secs(time.monotonic() - t_start)
    # Content-addressed source identity stays in the update-state receipt
    # and runtime directory; normal CLI copy shows the package version.
    display_version = display_target_version if source_hash else version_after
    _update_receipt(
        plan.current_version, display_version, total,
        host_rc=host_rc,
        restarted=outcome.daemon_restarted, ok=(final_rc == exit_codes.OK),
        release_notes_url=update.CHANGELOG_URL if source_hash is None else None,
        flow=flow,
        remains_disabled=remains_disabled,
        source_refresh=source_hash is not None,
        index_rebuild=(_index_rebuild_outlook()
                       if outcome.daemon_restarted and final_rc == exit_codes.OK else None),
    )
    if flow is not None:
        failure_detail = _unfinished_update_detail(
            host_rc=host_rc,
            launcher_error=launcher_error,
            migration_error=migration_error,
            intent_error=intent_error,
            state_error=state_error,
        )
        flow.finish(
            'complete' if final_rc == exit_codes.OK else 'failed',
            title='Updated' if final_rc == exit_codes.OK else 'Update applied; completion needs attention',
            detail=None if final_rc == exit_codes.OK else failure_detail,
        )
    return final_rc


__all__ = [
    'UpdatePlan', 'build_plan', 'cmd_update', 'resolve_source',
]
