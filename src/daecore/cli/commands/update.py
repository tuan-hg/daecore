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
import subprocess
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from daecore import file_probe, package_build, runtime_use, term
from daecore.cli import data, update_build, update_profile, update_receipt
from daecore.daemon.profile_setup import reconcile_assurance_intents as _reconcile_assurance_intents
from daecore.package_install import runtime_executable as _exe
from daecore.relay_support.environment import child_environment
from daecore.subprocesses import console_handoff_kwargs, no_window_kwargs

if TYPE_CHECKING:
    from daecore.daemon.activation import UpdateActivationRequest
    from daecore.daemon.switching import ActivationOutcome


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


def _reconcile_action(rule) -> _ReconcileAction | None:
    """Accept one named action only from the updater's closed command vocabulary."""
    if not isinstance(rule, dict):
        return None
    name = rule.get('name')
    command = rule.get('command')
    if not isinstance(name, str) or not name:
        return None
    if not isinstance(command, list) or not command:
        return None
    if not all(isinstance(part, str) and part for part in command):
        return None
    command_tuple = tuple(command)
    if command_tuple not in _SAFE_RECONCILE_COMMANDS:
        return None
    return _ReconcileAction(name, command_tuple)


def _reconcile_plan(payload, returncode: int, expected_version: str) -> list[_ReconcileAction] | None:
    """Bind a candidate's plan to its independently observed version and exit verdict."""
    if not isinstance(payload, dict):
        return None
    if payload.get('ok') is not True or payload.get('schema_version') != _DRIFT_PLAN_SCHEMA:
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
    if returncode != (3 if drift else 0):
        return None
    actions = []
    for rule in planned:
        action = _reconcile_action(rule)
        if action is None:
            return None
        actions.append(action)
    return actions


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
        return _reconcile_plan(json.loads(proc.stdout), proc.returncode, expected_version)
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


def _refresh_update_connections(exe: str) -> int:
    """Refresh owned host files and report the same repair on either update path."""
    rc = _refresh_host_configs(exe)
    if rc != 0:
        term.step(
            'fail', 'Agent connection update',
            detail=f'setup exited with code {rc}', stream=sys.stdout,
        )
        term.fix_hint('daecore setup --refresh-templates --yes --force', stream=sys.stdout)
    return rc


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


def _index_rebuild_outlook() -> tuple[str, dict | None] | None:
    """What becomes of the index rebuild the restarted Daecore needs for the new version's policy."""
    from daecore.daemon.status import build_snapshot, rebuild_outlook

    try:
        return rebuild_outlook(build_snapshot())
    except Exception:  # noqa: BLE001 - a status probe never fails the receipt
        return None


def _model_repair_lease():
    """Hold GPU model tests against other starts, preserving actionable lock faults."""
    from daecore import envconf, exit_codes
    from daecore._exclusive_lock import lock_fault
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
            return None, exit_codes.FAILED
    return lease, None


def _restart_after_model_repair(args, *, running: bool, stopped: bool, rc: int) -> int:
    """Restore a previously running daemon after the repair releases its lease."""
    from daecore import exit_codes
    from daecore.daemon import runtime
    from daecore.daemon.switching import restart_runtime_daemon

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
    return rc


def _repair_models(args) -> int:
    """`update --models`: setup's model step for the installed version. Every
    model file is verified, a missing or damaged one is downloaded again and
    each model is probed; no update source is resolved and no code changes, so
    every installation can repair its models. On a GPU profile a maintenance
    lease refuses every other start until the test ends, and a running Daecore
    stops first: its models hold the device memory the probes need. A running
    Daecore then starts again to load the models."""
    from daecore import exit_codes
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
    from daecore.daemon.activation import request_daemon_stop
    from daecore.daemon.status import build_snapshot

    lease, refusal = _model_repair_lease()
    if refusal is not None:
        return refusal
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
        rc = _restart_after_model_repair(args, running=running, stopped=stopped, rc=rc)
    if rc in (exit_codes.OK, exit_codes.PARTIAL):
        from daecore.daemon.labeler import report_labeling

        report_labeling()
    return rc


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


@dataclass(frozen=True)
class _InstalledUpdate:
    """Currency observations for the installation that already serves requests."""

    runtime: Path | None
    executable: str
    version: str | None
    templates_stale: bool
    relay_pending: bool
    launcher_pending: bool
    data_pending: bool
    reconcile_rules: list[_ReconcileAction] | None
    intent_pending: bool

    @property
    def current(self) -> bool:
        return not any((
            self.templates_stale, self.relay_pending, self.launcher_pending,
            self.data_pending, self.intent_pending,
        ))


@dataclass(frozen=True)
class _UpdateResolution:
    """The resolved source and the reasons a candidate runtime is needed."""

    plan: UpdatePlan
    installed: _InstalledUpdate
    source_hash: str | None
    adopting_runtime: bool
    execution: update_profile.ExecutionUpdate
    published_version: str | None
    code_current: bool
    runtime_repair_detail: str | None

    @property
    def runtime_repair_pending(self) -> bool:
        return self.runtime_repair_detail is not None

    @property
    def activation_required(self) -> bool:
        return any((
            not self.code_current, self.execution.accelerator_pending,
            self.runtime_repair_pending, self.execution.profile_state_pending,
            self.execution.embedding_execution_change,
        ))


@dataclass(frozen=True)
class _PreparedUpdate:
    """An activation request and the resources needed to finish that attempt."""

    request: UpdateActivationRequest
    core: package_build.CompiledCore | None
    display_version: str
    remains_disabled: bool
    started_at: float


def _inspect_update_currency(plan: UpdatePlan, args) -> _UpdateResolution | int:
    """Read source, runtime, model and installation currency under the update lock."""
    from daecore import exit_codes
    from daecore.config import load_authority, resolve_setting
    from daecore.daemon import runtime, update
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
    execution = update_profile.inspect_execution(pre_python, current_rt)
    if isinstance(execution, int):
        return execution
    skip_models_refusal = execution.models_refusal(skip_models=bool(getattr(args, 'skip_models', False)))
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
    if code_current and runtime_repair_detail is None and execution.activation_unproven:
        runtime_repair_detail = (
            'execution profile has no completed provider-and-model proof'
        )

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

    installed = _InstalledUpdate(
        runtime=current_rt, executable=daecore_exe_pre,
        version=pre_installed_version, templates_stale=templates_stale,
        relay_pending=relay_pending, launcher_pending=launcher_pending,
        data_pending=reconcile_pending, reconcile_rules=reconcile_rules,
        intent_pending=intent_pending,
    )
    return _UpdateResolution(
        plan=plan, installed=installed, source_hash=source_hash,
        adopting_runtime=adopting_runtime, execution=execution,
        published_version=published_target_version, code_current=code_current,
        runtime_repair_detail=runtime_repair_detail,
    )


def _begin_update_flow(resolved: _UpdateResolution, activate_flow):
    """Start visible progress only after the complete no-op check."""
    flow = None
    if activate_flow is not None:
        local = file_probe.path_is_dir(resolved.plan.install_spec)
        mode = 'source tree' if local else 'published package'
        flow = activate_flow(
            f'Updating from {resolved.plan.install_spec}' if local else 'Updating from the published package',
        )
        if not resolved.code_current:
            convergence_detail = 'code update required'
        elif resolved.runtime_repair_pending:
            convergence_detail = f'installed files need repair · {resolved.runtime_repair_detail}'
        elif resolved.execution.accelerator_pending:
            convergence_detail = 'hardware support needs updating'
        else:
            convergence_detail = 'agent connections or stored data need updating'
        flow.stage(
            'resolved',
            'Verifying the update source',
            detail=f'{mode} · {resolved.plan.install_spec}',
        )
        flow.stage(
            'preflight',
            'Resolving required changes',
            detail=convergence_detail,
        )
    return flow


def _publish_update_artifact(publish, runtime_dir: Path, label: str) -> str | None:
    """Publish one owned artifact and retain its failure in the completion verdict."""
    try:
        publish(runtime_dir)
    except RuntimeError as exc:
        error = str(exc)
        term.step('fail', label, detail=error, stream=sys.stderr)
        return error
    return None


def _reconcile_update_intents() -> str | None:
    """Use one reconciliation and diagnostic path before or after activation."""
    error = _reconcile_assurance_intents()
    if error is not None:
        term.step('fail', 'Health-check settings', detail=error, stream=sys.stderr)
    return error


def _converge_current_update(args, installed: _InstalledUpdate, update_lock, flow) -> int:
    """Refresh owned surfaces without reinstalling the current runtime."""
    from daecore import exit_codes
    from daecore.daemon import runtime

    # Nothing to install. Converge every remaining owned surface through
    # the active runtime; a run with nothing pending stays a one-line no-op.
    setup_rc = 0
    launcher_error: str | None = None
    if installed.templates_stale:
        if flow is not None:
            flow.stage(
                'apply',
                'Updating agent connections',
                detail='installed connection files need an update',
            )
        setup_rc = _refresh_update_connections(installed.executable)
    relay_error = None
    if installed.relay_pending and installed.runtime is not None:
        relay_error = _publish_update_artifact(runtime.publish_relay, installed.runtime, 'MCP relay update')
    if installed.launcher_pending and installed.runtime is not None:
        launcher_error = _publish_update_artifact(
            runtime.publish_seed_launcher, installed.runtime, 'Daecore command update',
        )
    migration_error: str | None = None
    if installed.data_pending:
        _ok, migration_error = _converge_data_migrations(
            installed.executable,
            installed.reconcile_rules,
            expected_version=installed.version,
            update_lock=update_lock,
            skip_models=bool(getattr(args, 'skip_models', False)),
            restart_daemon=not getattr(args, 'no_restart', False),
        )
        if migration_error is not None:
            term.step(
                'fail', 'Stored data update', detail=migration_error,
                stream=sys.stderr,
            )
    intent_error = _reconcile_update_intents() if installed.intent_pending else None
    issues = update_receipt.CompletionIssues(
        host_rc=setup_rc, relay_error=relay_error, launcher_error=launcher_error,
        migration_error=migration_error, intent_error=intent_error,
    )
    if issues.failed:
        detail = issues.detail()
        if flow is None:
            term.summary(detail, ok=False, stream=sys.stdout)
        else:
            flow.finish('failed', detail=detail)
        return exit_codes.FAILED
    if flow is not None:
        term.brand_panel([('Version', update_receipt.display_version(installed.version) or 'unavailable', ('cyan', 'bold'))],
                         stream=sys.stdout)
        flow.finish('complete', title='Stored data updated' if installed.data_pending else 'Configuration refreshed')
    else:
        term.summary(f'Already up to date {term.glyph("·", sys.stdout)} {update_receipt.display_version(installed.version) or "version unavailable"}', ok=True, stream=sys.stdout)
    return exit_codes.OK


def _prepare_update(args, resolved: _UpdateResolution, build_resources: ExitStack, flow) -> _PreparedUpdate | int:
    """Build the candidate while its source wheels remain owned by the command."""
    from daecore import exit_codes
    from daecore.daemon import activation, switching, update, update_state

    if resolved.adopting_runtime:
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
        built = build_resources.enter_context(update_build.source_wheels(resolved.plan.install_spec, run=_run))
        if built is not None and package_build.source_tree_hash(resolved.plan.install_spec) != resolved.source_hash:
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
        target_version = f'{base_version}+src{resolved.source_hash}' if resolved.source_hash else base_version
        pip_install = _runtime_pip_install(artifacts, core_identity=core.identity if core is not None else None)
    else:
        if resolved.published_version is None:
            term.step(
                'fail',
                'Could not resolve a published update target',
                detail='the current version is unchanged',
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        target_version = resolved.published_version
        candidate_version = resolved.published_version
        pip_install = None  # the default seam installs daecore==<version>

    # What the installer is asked to resolve, fixed BEFORE any flavor suffix is added.
    # The suffix names a directory, never a published distribution.
    requirement_version = target_version
    runtime_root = update.default_runtime_root()
    repair_needed = resolved.execution.accelerator_pending or resolved.runtime_repair_pending
    if repair_needed:
        # A provider switch or same-version runtime repair must land beside the
        # active directory. The suffix names a directory only; the installer still receives
        # the real published/source version above.
        separator = '.' if '+' in target_version else '+'
        target_version = f'{target_version}{separator}{resolved.execution.accelerator_mode}'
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
                current_runtime=resolved.installed.runtime,
                protected=protected,
            )
        except (OSError, RuntimeError) as exc:
            term.step('fail', 'Could not prepare the new version', detail=str(exc), stream=sys.stderr)
            return exit_codes.FAILED
        for level, label, detail in naming_notes:
            term.step(level, label, detail=detail, stream=sys.stdout)
    display_target_version = update_receipt.display_version(target_version) or target_version

    term.step(
        'info',
        f'Installing Daecore {display_target_version}',
        detail='preparing and checking the new copy before switching',
        stream=sys.stdout,
    )

    candidate_target = runtime_root / f'daecore-{target_version}'
    candidate_update_state = update_state.UpdateState(
        source_kind='local' if resolved.source_hash is not None else 'published',
        installed_version=candidate_version,
        runtime_target=str(candidate_target),
        source_path=resolved.plan.install_spec if resolved.source_hash is not None else None,
        source_hash=resolved.source_hash,
        source_revision=(
            update.committed_revision(resolved.plan.install_spec)
            if resolved.source_hash is not None else None
        ),
        checked_at=time.time(),
    )
    remains_disabled = _installation_fenced_for_update()
    request = activation.UpdateActivationRequest(
        target_version=target_version,
        candidate_version=candidate_version,
        requirement_version=requirement_version,
        runtime_root=runtime_root,
        requested_mode=resolved.execution.requested_mode,
        requested_source=resolved.execution.requested_source,
        skip_models=bool(getattr(args, 'skip_models', False)),
        restart_daemon=(
            not getattr(args, 'no_restart', False)
            and not remains_disabled
        ),
        predecessor_exe=resolved.installed.executable,
        new_update_state=update_state.update_state_payload(candidate_update_state),
        pip_install=pip_install,
        explicit_accelerator=False,
    )
    return _PreparedUpdate(
        request=request, core=core, display_version=display_target_version,
        remains_disabled=remains_disabled, started_at=t_start,
    )


def _notify_update(kind: str, label: str, detail: str | None = None) -> None:
    # Subprocess stages update the live row without claiming completion.
    term.step('warn' if kind == 'warn' else 'info', label, detail=detail, stream=sys.stdout)


def _publish_update_core(core: package_build.CompiledCore | None, outcome: ActivationOutcome) -> None:
    """Keep a built core only after the selected runtime proves its identity."""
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



def _finish_committed_update(resolved: _UpdateResolution, prepared: _PreparedUpdate, outcome: ActivationOutcome, flow) -> int:
    """Finish installation currency and read back the already committed receipt."""
    from daecore import exit_codes
    from daecore.daemon import runtime, update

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
    term.step('info', 'Verifying installation', detail='updating agent connections', stream=sys.stdout)
    host_rc = _refresh_update_connections(new_exe)

    term.step('info', 'Updating the Daecore command', detail='keeping the stable command current')
    launcher_error = _publish_update_artifact(runtime.publish_seed_launcher, new_venv, 'Daecore command update')

    new_installed_version = _installed_version(new_venv)
    # The candidate verified data under its exclusive fence. New accepted
    # writes may accrue migration debt after reopening; that is not evidence
    # that the already-decided update failed and must not trigger a replay.
    intent_error = _reconcile_update_intents()

    # Provenance is part of the journaled commit. Read it back here rather than
    # publishing a second, non-transactional receipt after the commit point.
    term.step('info', 'Verifying the installed version', detail='reading back the update record')
    version_after = new_installed_version
    current_after = runtime.current_target()
    state_error = _committed_receipt_error(
        prepared.request.new_update_state, version_after, current_after,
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

    issues = update_receipt.CompletionIssues(
        host_rc=host_rc, state_error=state_error, launcher_error=launcher_error,
        intent_error=intent_error,
    )
    final_rc = exit_codes.FAILED if issues.failed else exit_codes.OK

    total = term._fmt_secs(time.monotonic() - prepared.started_at)
    # Content-addressed source identity stays in the update-state receipt
    # and runtime directory; normal CLI copy shows the package version.
    display_version = prepared.display_version if resolved.source_hash else version_after
    update_receipt.render_receipt(update_receipt.UpdateReceipt(
        resolved.plan.current_version,
        display_version,
        total,
        host_rc=host_rc,
        restarted=outcome.daemon_restarted,
        ok=final_rc == exit_codes.OK,
        release_notes_url=update.CHANGELOG_URL if resolved.source_hash is None else None,
        remains_disabled=prepared.remains_disabled,
        source_refresh=resolved.source_hash is not None,
        index_rebuild=_index_rebuild_outlook()
                       if outcome.daemon_restarted and final_rc == exit_codes.OK else None,
    ), flow=flow)
    if flow is not None:
        flow.finish(
            'complete' if final_rc == exit_codes.OK else 'failed',
            title='Updated' if final_rc == exit_codes.OK else 'Update applied; completion needs attention',
            detail=None if final_rc == exit_codes.OK else issues.detail(),
        )
    return final_rc


def _committed_receipt_error(expected_payload, version: str | None, current_runtime: Path | None) -> str | None:
    """Compare the committed source record with the selected runtime identity."""
    from daecore.daemon import update_state

    if version is None or current_runtime is None:
        return 'the promoted runtime identity could not be read'
    try:
        state = update_state.read_update_state()
    except (OSError, update_state.UpdateStateError, ValueError) as exc:
        return str(exc)
    expected = update_state.update_state_from_payload(expected_payload)
    if (
        state is None
        or not update_state.same_update_provenance(state, expected)
        or Path(state.runtime_target).resolve() != current_runtime.resolve()
        or version != state.installed_version
    ):
        return 'the committed update receipt does not match the active runtime'
    return None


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

    resolved = _inspect_update_currency(plan, args)
    if isinstance(resolved, int):
        return resolved
    if not resolved.activation_required and resolved.installed.current:
        finish_checking()
        version = update_receipt.display_version(resolved.installed.version)
        term.summary(
            'Daecore is already up to date' + (f' (v{version})' if version else ''),
            stream=sys.stdout,
        )
        return exit_codes.OK

    flow = _begin_update_flow(resolved, activate_flow)
    if not resolved.activation_required:
        return _converge_current_update(args, resolved.installed, update_lock, flow)

    prepared = _prepare_update(args, resolved, build_resources, flow)
    if isinstance(prepared, int):
        return prepared
    from daecore.daemon import activation

    outcome = activation.run_update_transition(
        prepared.request, notify=_notify_update, update_lock=update_lock,
    )
    _publish_update_core(prepared.core, outcome)
    failure = update_receipt.render_activation_problem(
        outcome, flow=flow, remains_disabled=prepared.remains_disabled,
        no_restart=bool(getattr(args, 'no_restart', False)),
    )
    if failure is not None:
        return failure
    return _finish_committed_update(resolved, prepared, outcome, flow)


__all__ = [
    'UpdatePlan', 'build_plan', 'cmd_update', 'resolve_source',
]
