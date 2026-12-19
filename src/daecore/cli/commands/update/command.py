"""`daecore update` — one-command version promotion, side-by-side.

This module is the update command's adapter, and it runs inside the release being
installed. The launcher staged that release and its handover built this runtime, so
no old code decides anything here. It reads what the handover planned and what is
already current through ``daecore.cli.commands.update.currency``, invokes the one owning transition
interface — ``daecore.daemon.activation`` — with the resolved plan, and renders
its typed outcome. Activation stages and proves the candidate; the candidate's journaled
update transaction then owns the maintenance fence, daemon stop, the runtime
pointer flip, verification, commit, automatic predecessor restoration before
commit, and the daemon restart after it. Convergence that follows a committed
update — host templates, the stable tool launcher, package-data migrations,
and assurance intents — remains here because it is installation currency, not
transaction state.
Schema and embedder changes run the normal cache-aware ``refresh --all``
path. ``update`` never chooses ``refresh --all --cold`` because only the operator may request a
clean-room rebuild that discards reusable work.

Side-by-side, never in place: each runtime lives in its own
``~/.daecore/runtime/daecore-<version>/``, so no file of the running one is
touched and no busy executable is ever overwritten.
"""
from __future__ import annotations

import subprocess
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from daecore import package_build, runtime_use, term
from daecore.cli import data
from daecore.cli.commands.update import currency as update_currency
from daecore.cli.commands.update import hardware as update_profile
from daecore.cli.commands.update import model_repair
from daecore.cli.commands.update import receipt as update_receipt
from daecore.cli.commands.update import stored_data as update_reconcile
from daecore.daemon import runtime_change
from daecore.package_install import runtime_executable as _exe
from daecore.relay_support.environment import child_environment
from daecore.subprocesses import console_handoff_kwargs, no_window_kwargs

if TYPE_CHECKING:
    from daecore.daemon.activation import UpdateActivationRequest
    from daecore.daemon.runtime_switch import ActivationOutcome


# Terminal presentation rides `daecore.term` exclusively: the captured
# install stages flow through one live phase group, with `term.step`/
# `summary`/`panel` for results. No cursor repositioning outside term's live
# regions. Routine child output is captured while the lifecycle row remains
# active; a child that genuinely needs the terminal temporarily suspends that
# row before it streams or prompts.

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
        update_currency.isolated_runtime_env(env)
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

    Setup restores whatever sits inside Daecore's markers and preserves
    surrounding user content; ``--refresh-templates --yes`` also approves
    replacing unmarked content that collides with Daecore's entries. Both
    no-install healing and post-install refresh use this
    exact command so their ownership semantics cannot drift. Managed update is
    installation-wide: the host inventory resolves only user-owned targets.
    """
    return _run(
        [exe, 'setup', '--refresh-templates', '--yes'],
        check=False,
        quiet=True,
        env=update_currency.update_convergence_env(),
        isolated_python=True,
    )


def _refresh_update_connections(exe: str) -> int:
    """Refresh owned host files and report the same repair on either update path.

    Behind a finished uninstall only full setup may write agent files, and it rewrites them itself, so the
    update leaves them to it and names that step instead of failing on a refused refresh.
    """
    from daecore.daemon.uninstall_transaction import RecoveryStatus, inspect_uninstall_transaction

    recovery = inspect_uninstall_transaction()
    if recovery.status is RecoveryStatus.UNINSTALLED:
        return 0  # Full setup owns the agent files. The final startup check reports the block.
    rc = _refresh_host_configs(exe)
    if rc != 0:
        term.step(
            'fail', 'Agent connection update',
            detail=f'setup exited with code {rc}', stream=sys.stdout,
        )
        term.fix_hint('daecore setup --refresh-templates --yes', stream=sys.stdout)
    return rc


def _runtime_pip_install(artifacts: tuple[str, ...], *, core_identity: str | None = None,
                         source_runtime: Path | None = None):
    """Bind both local wheels to the runtime installer, for a runtime built here.

    The handover already built this release's runtime. This serves a second one, such
    as an accelerator flavor beside it. uv links every unchanged distribution from its
    cache, so an update whose dependencies did not change copies almost nothing.
    """
    def _install(venv_dir: Path, _target_version: str) -> None:
        from daecore.package_install import install_runtime

        python = str(_exe(venv_dir, 'python'))
        install_runtime(python, wheels=artifacts)
        if core_identity is not None:
            package_build.record_core_identity(venv_dir, core_identity)
        if source_runtime is not None and venv_dir != source_runtime:
            from daecore.source_build import inherit_relay_receipt

            inherit_relay_receipt(source_runtime, venv_dir)
    return _install


def _index_rebuild_outlook() -> tuple[str, dict | None] | None:
    """What becomes of the index rebuild the restarted Daecore needs for the new version's policy."""
    from daecore.daemon.status import build_snapshot, rebuild_outlook

    try:
        return rebuild_outlook(build_snapshot())
    except Exception:  # noqa: BLE001 - a status probe never fails the receipt
        return None


def cmd_update(args) -> int:
    """Run a managed update, using a lifecycle flow for mutating convergence."""
    from daecore import exit_codes
    from daecore.daemon.update import ownership as update_ownership

    flow = None
    preflight = ExitStack()
    # An explicit update has one authority window, including currency reads
    # and the no-op convergence path. Acquiring later would let a peer update
    # change runtime/profile/host state between planning and activation. This
    # is never a background poll: passive release awareness uses its own short
    # read-compare-write lock and cannot enter this command.
    update_lock = update_ownership.acquire_update_lock(update_ownership.update_lock_path())
    if update_lock is None:
        term.step(
            'fail',
            'Another daecore update is already in flight',
            detail='wait for it to finish, then re-run `daecore update`',
            stream=sys.stderr,
        )
        return exit_codes.FAILED

    def _activate_flow(title: str):
        nonlocal flow
        if flow is None:
            preflight.close()
            flow = term.lifecycle(title, stream=sys.stdout)
            flow.__enter__()
        return flow

    try:
        if sys.stdout.isatty():
            checking = preflight.enter_context(term.ChildFlow(stream=sys.stdout))
            checking.stage('preflight', 'Checking the installed version and update requirements')
        from daecore.daemon.update import dispatch as update_dispatch

        blocked = update_dispatch.unresolved_recovery(update_lock)
        if blocked is not None:
            term.step('fail', 'Update recovery', detail=blocked, stream=sys.stderr)
            return exit_codes.FAILED
        rc = _cmd_update(
            args, activate_flow=_activate_flow, update_lock=update_lock, finish_checking=preflight.close,
        )
        if flow is not None and not flow.finished:
            flow.finish(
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
            if flow is not None:
                flow.__exit__(*sys.exc_info())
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
    reconcile_rules: list[update_reconcile.ReconcileAction] | None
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

    plan: update_currency.UpdatePlan
    installed: _InstalledUpdate
    source_hash: str | None
    execution: update_profile.ExecutionUpdate
    published_version: str | None
    code_current: bool
    runtime_repair_detail: str | None

    @property
    def runtime_repair_pending(self) -> bool:
        return self.runtime_repair_detail is not None

    @property
    def index_offer(self) -> str:
        return f'Package index offered {term.version(self.plan.version)}' if self.published_version else ''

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


def _inspect_update_currency(plan: update_currency.UpdatePlan, args) -> _UpdateResolution | int:
    """Read source, runtime, model and installation currency under the update lock."""
    from daecore import exit_codes
    from daecore.config import load_authority, resolve_setting
    from daecore.daemon import candidate_checks, release_notices, runtime
    from daecore.inference.memory_budget import pin_gpu_reserve_mb

    pin_gpu_reserve_mb(resolve_setting(load_authority('ordinary').raw, 'resources.gpu_reserve_mb'))
    current_rt = runtime.current_target()
    # The pre-update executable. Used only for the currency probe and the
    # GPU-flavor carry-over.
    pre_venv = current_rt if current_rt is not None else plan.venv_root
    daecore_exe_pre = str(_exe(pre_venv, 'daecore'))

    reconcile_cwd = str(Path.cwd())

    # --- Live currency and runtime checks (before any install). ---
    # The launcher staged the newest stable release and this is it. Local trees
    # use their exact packaged bytes for install currency and committed Git
    # revision only for passive awareness. Only the plan says which this is: a
    # folder here that happens to be named after the package is never the source.
    source_hash = None
    if plan.source is not None:
        source_hash = package_build.source_tree_hash(plan.source)
        if source_hash is None:
            term.step('fail', 'Update source could not be resolved', detail=f'{plan.source} is no longer a source tree',
                      stream=sys.stderr)
            return exit_codes.FAILED
    pre_python = str(_exe(pre_venv, 'python'))
    published_target_version: str | None = None
    code_current = not plan.repair_relay and update_currency.code_current(source_hash, current_rt)
    pre_installed_version = update_currency.installed_version(pre_venv)
    if source_hash is None:
        active_version = pre_installed_version or plan.current_version
        published_target_version = plan.version
        if not release_notices.version_is_newer(published_target_version, active_version):
            published_target_version = active_version
        code_current = not plan.repair_relay and update_currency.published_code_current(published_target_version, current_rt)

    runtime_repair_detail: str | None = None
    if code_current:
        try:
            candidate_checks.validate_runtime_candidate(pre_venv)
        except RuntimeError as exc:
            runtime_repair_detail = str(exc)
    execution = update_profile.inspect_execution(
        pre_python, current_rt, replacing=not code_current or runtime_repair_detail is not None,
    )
    if isinstance(execution, int):
        return execution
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
        intent_pending = runtime_change.assurance_intent_pending()
    except (OSError, ValueError, RuntimeError):
        intent_pending = True
    reconcile_rules: list[update_reconcile.ReconcileAction] | None = []
    if code_current:
        templates_stale = not update_currency.templates_current(daecore_exe_pre)
        reconcile_rules = update_reconcile.remaining_reconcile_rules(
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
        plan=plan, installed=installed, source_hash=source_hash, execution=execution,
        published_version=published_target_version, code_current=code_current,
        runtime_repair_detail=runtime_repair_detail,
    )


def required_change(*, code_current: bool, repair_detail: str | None,
                    execution: update_profile.ExecutionUpdate) -> str:
    """What an update has to change, in the words its progress shows: the first reason that applies."""
    if not code_current:
        return 'code update required'
    if repair_detail is not None:
        return f'installed files need repair · {repair_detail}'
    if execution.timing and not execution.timing.cached:
        return 'checking whether searches run faster on the GPU'
    if execution.accelerator_pending:
        return 'hardware support needs updating'
    if execution.embedding_execution_change:
        return 'the search index needs rebuilding'
    if execution.profile_state_pending:
        return 'the recorded hardware setup needs updating'
    return 'agent connections or stored data need updating'


def _begin_update_flow(resolved: _UpdateResolution, activate_flow):
    """Start visible progress only after the complete no-op check."""
    flow = None
    if activate_flow is not None:
        source = resolved.plan.source
        title = f'Updating from {source}' if source else 'Updating from the published package'
        if resolved.runtime_repair_pending:
            title = f'Repairing {term.version(resolved.installed.version)}' if resolved.installed.version else 'Repairing Daecore'
        flow = activate_flow(title)
        if resolved.index_offer:
            term.step('info', resolved.index_offer, detail=f'selected {term.version(resolved.published_version)}',
                      persistent=True, stream=sys.stdout)
        convergence_detail = required_change(code_current=resolved.code_current,
                                             repair_detail=resolved.runtime_repair_detail,
                                             execution=resolved.execution)
        flow.stage(
            'resolved',
            'Verifying the update source',
            detail=f'source tree · {source}' if source else 'published package · daecore',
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
    error = runtime_change.reconcile_assurance_intents()
    if error is not None:
        term.step('fail', 'Health-check settings', detail=error, stream=sys.stderr)
    return error


def _show_gpu_timing_notice() -> None:
    """An update that installs nothing still reports an unresolved GPU timing."""
    from daecore.daemon.update.convergence import show_gpu_timing_notice
    from daecore.inference import profile
    from daecore.inference.hardware import detect_gpu_hardware

    show_gpu_timing_notice(profile.load_state().record, detect_gpu_hardware())


def _converge_current_update(args, installed: _InstalledUpdate, update_lock, flow) -> int:
    """Refresh owned surfaces without reinstalling the current runtime."""
    from daecore import exit_codes
    from daecore.daemon import runtime

    # Nothing to install. Converge every remaining owned surface through
    # the active runtime; a run with nothing pending stays a one-line no-op.
    setup_rc = 0
    launcher_error: str | None = None
    # Setup checks the selected program before touching any host file.
    # Repair the private copy first so one update can fix both.
    relay_error = None
    if installed.relay_pending and installed.runtime is not None:
        relay_error = _publish_update_artifact(runtime.publish_relay, installed.runtime, 'MCP relay update')
    if installed.templates_stale and relay_error is None:
        if flow is not None:
            flow.stage(
                'apply',
                'Updating agent connections',
                detail='installed connection files need an update',
            )
        setup_rc = _refresh_update_connections(installed.executable)
    if installed.launcher_pending and installed.runtime is not None:
        launcher_error = _publish_update_artifact(
            runtime.publish_seed_launcher, installed.runtime, 'Daecore command update',
        )
    migration_error: str | None = None
    if installed.data_pending:
        _ok, migration_error = update_reconcile.converge_data_migrations(
            installed.executable,
            installed.reconcile_rules,
            expected_version=installed.version,
            update_lock=update_lock,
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
    if (blocked := update_receipt.finish_blocked(installed.version, flow)) is not None:
        return blocked
    shown = update_receipt.display_version(installed.version)
    release = term.version(shown) if shown else 'version unavailable'
    if flow is not None:
        term.brand_panel(release, stream=sys.stdout)
        flow.finish('complete', title='Stored data updated' if installed.data_pending else 'Configuration refreshed')
    else:
        term.summary(f'Already up to date {term.glyph("·", sys.stdout)} {release}', ok=True, stream=sys.stdout)
    return exit_codes.OK


def _build_tree_wheels(args, plan, source_hash: str, current: Path | None):
    """This tree's wheels, for an installed tree whose update still needs a new runtime, or an exit code.

    The handover builds nothing for a tree already installed, because a current one needs nothing.
    A repair or an accelerator change beside it does, and only this runtime can tell.
    """
    from daecore import exit_codes, package_install, source_build
    from daecore.daemon.maintenance.events import emit_maintenance_event

    wheel_dir = Path(args.handover).parent / 'wheels'
    try:
        wheel_dir.mkdir()
        built = source_build.build_wheels(
            Path(plan.source), wheel_dir, uv=package_install.require_uv(sys.executable), python=sys.executable,
            current=current,
            say=lambda line: term.step('info', line, stream=sys.stdout),
        )
    except (OSError, RuntimeError) as exc:
        term.step('fail', 'Could not build the source tree', detail=str(exc), stream=sys.stderr)
        return exit_codes.FAILED
    if package_build.source_tree_hash(plan.source) != source_hash:
        term.step('fail', 'Source files changed during the build', detail='retry from a stable checkout',
                  stream=sys.stderr)
        return exit_codes.FAILED
    for event in built.events:
        emit_maintenance_event(**event)
    return replace(plan, wheels=built.wheels, core_identity=built.core_identity, core_built=built.core_built)


def _prepare_update(resolved: _UpdateResolution, flow, resources: ExitStack) -> _PreparedUpdate | int:
    """Name the runtime the handover built, and describe the move to it."""
    from daecore import exit_codes
    from daecore.daemon import activation, release_notices, runtime_install
    from daecore.daemon.update import state as update_state

    t_start = time.monotonic()
    execution = resolved.execution
    timing = execution.timing
    if not timing:
        update_receipt.show_installation_check(flow)
    plan = resolved.plan
    current = resolved.installed.runtime
    if (current and resolved.code_current and not resolved.runtime_repair_pending and resolved.source_hash is None
            and execution.measured_auto and (timing or execution.accelerator_pending)):
        # A plain update can be current on a local build with the same version as a published release.
        # Changing its provider must not silently replace those bytes or their source receipt.
        from daecore.daemon.profile_setup import same_release_request

        remains_disabled = update_currency.installation_fenced_for_update()
        try:
            request = resources.enter_context(same_release_request(
                current, current, execution.accelerator_mode, execution.requested_mode, execution.requested_source,
                timing, flow, restart_daemon=not remains_disabled,
            ))
        except (OSError, ValueError, RuntimeError) as exc:
            term.step('fail', 'Verifying the installed package', detail=term.reason(exc), stream=sys.stderr)
            return exit_codes.FAILED
        return _PreparedUpdate(request, None, request.candidate_version, remains_disabled, t_start)
    core: package_build.CompiledCore | None = None
    if resolved.source_hash is not None:
        candidate_version = plan.version
        target_version = plan.runtime_name
        if plan.core_identity is not None:
            core = package_build.CompiledCore(plan.core_identity, Path(plan.core_built) if plan.core_built else None)
        pip_install = _runtime_pip_install(plan.wheels, core_identity=plan.core_identity,
                                           source_runtime=plan.venv_root)
    else:
        if resolved.published_version is None:
            term.step(
                'fail',
                'Could not resolve a published update target',
                detail='the current version is unchanged',
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        target_version = plan.runtime_name
        candidate_version = resolved.published_version
        pip_install = None  # the default seam installs daecore==<version>

    # What the installer is asked to resolve, fixed BEFORE any flavor suffix is added.
    # The suffix names a directory, never a published distribution.
    requirement_version = resolved.published_version or target_version
    runtime_root = runtime_install.default_runtime_root()
    needs_sibling = execution.accelerator_pending
    if (needs_sibling and execution.measured_auto and execution.accelerator_mode == 'cpu'
            and not resolved.code_current and plan.venv_root != current):
        # A GPU predecessor may fail the CPU check while the handover's base is already correct.
        from daecore.inference.accelerator import runtime_install_plan, verify_runtime_provider

        needs_sibling = not verify_runtime_provider(
            runtime_install_plan('cpu'), python_executable=str(_exe(plan.venv_root, 'python')),
        )[0]
    if timing or needs_sibling or resolved.runtime_repair_pending:
        # A provider switch or same-version runtime repair must land beside the
        # active directory; the installer still receives the real version above.
        try:
            target_version, naming_notes = runtime_change.flavored_candidate(
                target_version,
                resolved.execution.accelerator_mode,
                current_runtime=resolved.installed.runtime,
            )
        except (OSError, RuntimeError) as exc:
            term.step('fail', 'Could not prepare the installation', detail=str(exc), stream=sys.stderr)
            return exit_codes.FAILED
        for level, label, detail in naming_notes:
            term.step(level, label, detail=detail, stream=sys.stdout)
    display_target_version = update_receipt.display_version(target_version) or target_version

    term.step(
        'info',
        'Checking the installation',
        stream=sys.stdout,
    )

    candidate_target = runtime_root / f'daecore-{target_version}'
    candidate_update_state = update_state.UpdateState(
        source_kind='local' if resolved.source_hash is not None else 'published',
        installed_version=candidate_version,
        runtime_target=str(candidate_target),
        source_path=resolved.plan.source,
        source_hash=resolved.source_hash,
        source_revision=(
            release_notices.committed_revision(resolved.plan.source)
            if resolved.source_hash is not None else None
        ),
        checked_at=time.time(),
    )
    if resolved.source_hash is None and current and candidate_target.resolve() == current.resolve():
        # An in-place profile or index repair preserves the selected installation's source.
        prior = update_state.read_update_state()
        if prior and Path(prior.runtime_target).resolve() == current.resolve() and prior.installed_version == candidate_version:
            candidate_update_state = replace(prior, checked_at=candidate_update_state.checked_at)
    remains_disabled = update_currency.installation_fenced_for_update()
    request = activation.UpdateActivationRequest(
        target_version=target_version,
        candidate_version=candidate_version,
        requirement_version=requirement_version,
        runtime_root=runtime_root,
        requested_mode=resolved.execution.requested_mode,
        requested_source=resolved.execution.requested_source,
        restart_daemon=not remains_disabled,
        predecessor_exe=resolved.installed.executable,
        new_update_state=update_state.update_state_payload(candidate_update_state),
        pip_install=pip_install,
        wheels=plan.wheels,
        # Ask the candidate to resolve the measured choice again on its own hardware.
        # The request remains auto, including when the user asked for auto explicitly.
        explicit_accelerator=resolved.execution.measured_auto,
        before_journal=timing.candidate_check(flow) if timing else None,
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
        failure = package_build.store_core_wheel(core.identity, core.built)
        if failure is not None:
            term.step('warn', 'Compiled core not kept for reuse', detail=failure, stream=sys.stdout)


def _finish_committed_update(resolved: _UpdateResolution, prepared: _PreparedUpdate, outcome: ActivationOutcome, flow) -> int:
    """Finish installation currency and read back the already committed receipt."""
    from daecore import exit_codes
    from daecore.daemon import release_notices, runtime

    new_venv = outcome.target_dir
    assert new_venv is not None
    new_exe = str(_exe(new_venv, 'daecore'))

    # --- Post-commit convergence. The pair is committed and verified; these
    # steps make the rest of the installation current. A failure here is an
    # update failure, but it never rolls the committed pair back — a defect
    # after commit is corrected forward.
    term.step('info', 'Verifying installation', detail='updating agent connections', stream=sys.stdout)
    host_rc = _refresh_update_connections(new_exe)

    term.step('info', 'Updating the Daecore command', detail='keeping the stable command current')
    launcher_error = _publish_update_artifact(runtime.publish_seed_launcher, new_venv, 'Daecore command update')

    new_installed_version = update_currency.installed_version(new_venv)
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

    total = term.fmt_secs(time.monotonic() - prepared.started_at)
    # Content-addressed source identity stays in the update-state receipt
    # and runtime directory; normal CLI copy shows the package version.
    display_version = prepared.display_version if resolved.source_hash else version_after
    if final_rc == exit_codes.OK and (blocked := update_receipt.finish_blocked(display_version, flow)) is not None:
        return blocked
    receipt = update_receipt.UpdateReceipt(
        resolved.installed.version,
        display_version,
        total,
        host_rc=host_rc,
        restarted=outcome.daemon_restarted,
        ok=final_rc == exit_codes.OK,
        repaired=resolved.runtime_repair_pending,
        release_notes_url=release_notices.CHANGELOG_URL if resolved.source_hash is None else None,
        remains_disabled=prepared.remains_disabled,
        source_refresh=resolved.source_hash is not None,
        index_rebuild=_index_rebuild_outlook()
                       if outcome.daemon_restarted and final_rc == exit_codes.OK else None,
    )
    update_receipt.render_receipt(receipt, flow=flow)
    if flow is not None:
        flow.finish(
            'complete' if final_rc == exit_codes.OK else 'failed',
            title=receipt.success_title if final_rc == exit_codes.OK else 'Update applied; completion needs attention',
            detail=None if final_rc == exit_codes.OK else issues.detail(),
        )
    return final_rc


def _committed_receipt_error(expected_payload, version: str | None, current_runtime: Path | None) -> str | None:
    """Prove the committed source record names the selected runtime and its package version.

    Only the receipt is read here: the caller already read the runtime pointer
    and the promoted version, and a second pointer read could disagree with it.
    """
    from daecore.daemon.update import state as update_state

    if version is None or current_runtime is None:
        return 'the promoted runtime identity could not be read'
    expected = update_state.update_state_from_payload(expected_payload)
    try:
        mismatch = runtime_change.RuntimeSelection(receipt=expected).mismatch()
    except (OSError, update_state.UpdateStateError, ValueError) as exc:
        return str(exc)
    # A matching receipt has the expected target and version: provenance compares both.
    if (
        mismatch is not None
        or Path(expected.runtime_target).resolve() != current_runtime.resolve()
        or version != expected.installed_version
    ):
        return 'the committed update receipt does not match the active runtime'
    return None


def _cmd_update(args, *, activate_flow=None, update_lock, finish_checking) -> int:
    """Explicitly update Daecore side-by-side, then converge host templates.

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
        return model_repair.repair_models(args)

    try:
        plan = update_currency.build_plan(args)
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

    from daecore.daemon.maintenance.events import emit_maintenance_event

    for event in plan.events:
        emit_maintenance_event(**event)
    resolved = _inspect_update_currency(plan, args)
    if isinstance(resolved, int):
        return resolved
    flow = None
    timing = resolved.execution.timing
    if timing:
        flow = _begin_update_flow(resolved, activate_flow)
        if (resolved.code_current and resolved.installed.runtime and not resolved.runtime_repair_pending
                and not resolved.execution.accelerator_pending):
            # Only a verified runtime of this release can time in place. Never change its packages.
            try:
                timing.measure(str(_exe(resolved.installed.runtime, 'python')), flow)
            except (OSError, ValueError, RuntimeError) as exc:
                term.step('fail', 'GPU timing', detail=term.reason(exc), stream=sys.stderr)
                return exit_codes.FAILED
        else:
            # A GPU win goes straight through the ordinary transaction with this same runtime.
            # A CPU win discards the unselected trial before any update record exists.
            resolved = _activate_update(args, resolved, flow, update_lock)
            if isinstance(resolved, int):
                return resolved
        pre_python = str(_exe(resolved.installed.runtime or plan.venv_root, 'python'))
        execution = update_profile.inspect_execution(pre_python, resolved.installed.runtime)
        if isinstance(execution, int):
            return execution
        if (not execution.measured_auto or execution.timing or execution.accelerator_mode != timing.selected_mode):
            term.step('fail', 'GPU timing changed during the update', fix='daecore update', stream=sys.stderr)
            return exit_codes.FAILED
        resolved = replace(resolved, execution=execution)
    if not resolved.activation_required and not resolved.installed.data_pending and resolved.installed.runtime:
        # A current package can be the first selected runtime or an installation whose reader needs repair.
        # A data migration enrolls the same runtime in its candidate transaction.
        from daecore.decoder_activation import enroll_reader

        with enroll_reader(resolved.installed.runtime):
            pass
    if not resolved.activation_required and resolved.installed.current:
        finish_checking()
        if not timing:
            _show_gpu_timing_notice()
        if (blocked := update_receipt.finish_blocked(resolved.installed.version, flow)) is not None:
            return blocked
        version = update_receipt.display_version(resolved.installed.version)
        if flow is not None:
            flow.finish('complete', title='Daecore is already up to date', detail=term.version(version) if version else None)
            return exit_codes.OK
        term.summary(
            'Daecore is already up to date' + (f' ({term.version(version)})' if version else '')
            + (f' · {resolved.index_offer}' if resolved.index_offer else ''),
            stream=sys.stdout,
        )
        return exit_codes.OK

    if flow is None:
        flow = _begin_update_flow(resolved, activate_flow)
    if not resolved.activation_required:
        if not timing:
            _show_gpu_timing_notice()
        return _converge_current_update(args, resolved.installed, update_lock, flow)

    return _activate_update(args, resolved, flow, update_lock)


def _activate_update(args, resolved, flow, update_lock) -> int | _UpdateResolution:
    """Finish one activation, returning its prepared source plan only when the GPU trial declined."""
    if resolved.source_hash is not None and not resolved.plan.wheels:
        plan = _build_tree_wheels(args, resolved.plan, resolved.source_hash, resolved.installed.runtime)
        if isinstance(plan, int):
            return plan
        resolved = replace(resolved, plan=plan)
    from daecore.daemon import activation

    with ExitStack() as resources:
        prepared = _prepare_update(resolved, flow, resources)
        if isinstance(prepared, int):
            return prepared
        outcome = activation.run_update_transition(
            prepared.request, notify=_notify_update, update_lock=update_lock,
        )
    if outcome.status == 'declined' and resolved.execution.timing:
        return resolved
    if outcome.status == 'trial-unavailable' and resolved.execution.timing:
        from daecore import exit_codes

        try:
            resolved.execution.timing.unavailable(outcome.detail)
        except (OSError, ValueError, RuntimeError) as exc:
            term.step('fail', 'GPU timing', detail=term.reason(exc), stream=sys.stderr)
            return exit_codes.FAILED
        return resolved
    _publish_update_core(prepared.core, outcome)
    failure = update_receipt.render_activation_problem(
        outcome, flow=flow, remains_disabled=prepared.remains_disabled,
    )
    if failure is not None:
        return failure
    return _finish_committed_update(resolved, prepared, outcome, flow)


__all__ = [
    'cmd_update',
]
