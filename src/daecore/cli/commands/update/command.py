"""`daecore update` — one-command version promotion, side-by-side.

This command runs inside the release being installed. The launcher staged that release and its handover built
this runtime, so no old code decides anything here. It reads the handover's plan, works out once what the
installation still needs, and takes one path: nothing to do, surfaces to bring back in step, or another runtime
through the one owning transition, ``daecore.daemon.activation``.

Activation stages and proves the candidate; the candidate's journaled update transaction then owns the
maintenance fence, daemon stop, the runtime pointer flip, verification, commit, automatic predecessor restoration
before commit, and the daemon restart after it. Schema and embedder changes run the normal cache-aware
``refresh --all`` path there. ``update`` never chooses ``refresh --all --cold`` because only the operator may
request a clean-room rebuild that discards reusable work.

Side-by-side, never in place: each runtime lives in its own ``~/.daecore/runtime/daecore-<version>/``, so no file
of the running one is touched and no busy executable is ever overwritten.
"""
from __future__ import annotations

import sys

from daecore import exit_codes, term
from daecore.cli.commands.update import activate, gpu_trial, model_repair, plan, receipt, surfaces
from daecore.cli.commands.update.needs import UpdateNeeds, inspect_needs
from daecore.cli.commands.update.screen import UpdateScreen, UpdateStopped, refuse, stop
from daecore.daemon.update import progress as update_progress


def cmd_update(args) -> int:
    """Explicitly update Daecore side by side, then bring the rest of the installation with it.

    Exit codes: OK only after code, launcher, host configuration, and package
    data agree; FAILED when any installation or convergence step fails; USAGE
    for a bad ``--source``. ``--models`` runs only the model step and returns
    its code.
    """
    from daecore.daemon.update import ownership

    # An explicit update has one authority window, including currency reads
    # and the no-op convergence path. Acquiring later would let a peer update
    # change runtime/profile/host state between planning and activation. This
    # is never a background poll: passive release awareness uses its own short
    # read-compare-write lock and cannot enter this command.
    lock = ownership.acquire_update_lock(ownership.update_lock_path())
    if lock is None:
        term.step(
            'fail',
            'Another daecore update is already in flight',
            detail='wait for it to finish, then re-run `daecore update`',
            stream=sys.stderr,
        )
        return exit_codes.FAILED
    try:
        with UpdateScreen() as screen:
            try:
                code = _update(args, lock, screen)
            except UpdateStopped as stopped:
                code = stopped.code
            screen.settle(code)
            return code
    finally:
        lock.release()


def _update(args, lock, screen: UpdateScreen) -> int:
    from daecore.daemon.update import dispatch

    blocked = dispatch.unresolved_recovery(lock)
    if blocked is not None:
        stop('The interrupted update is still unfinished', blocked)
    if getattr(args, 'models', False):
        screen.end_loader()
        return model_repair.repair_models(args)
    needs = inspect_needs(_handover_plan(args))
    timed = needs.execution.timing is not None
    if timed:
        code = gpu_trial.settle_timing(needs, lock, _begin(needs, screen))
        if code is not None:
            return code
        needs = gpu_trial.with_timed_device(needs)
    if needs.new_runtime:
        return activate.install(needs, lock, _begin(needs, screen))
    return _keep_runtime(needs, lock, screen, timed=timed)


def _handover_plan(args) -> plan.UpdatePlan:
    from daecore.daemon.maintenance.events import emit_maintenance_event

    try:
        planned = plan.build_plan(args)
    except ValueError as exc:
        refuse('Update source could not be resolved', str(exc), hint='daecore update --help')
    for event in planned.events:
        emit_maintenance_event(**event)
    return planned


def _begin(needs: UpdateNeeds, screen: UpdateScreen) -> term.LifecycleFlow:
    """Start visible progress, only once there is work to show. A flow an earlier step began goes on."""
    if screen.flow is not None:
        return screen.flow
    title, packages = needs.packages.title, needs.packages
    if needs.repairs:
        version = needs.installed.version
        title = f'Repairing {term.version(version)}' if version else 'Repairing Daecore'
    # Only a runtime's transaction has the numbered steps. Anything else is one or two quick files.
    numbered = needs.new_runtime or needs.execution.timing is not None or needs.installed.data_pending
    flow = screen.begin(title, numbered=numbered)
    if packages.offer:
        term.step('info', 'Your version is newer', detail=packages.offer, persistent=True, stream=sys.stdout)
    if numbered:
        update_progress.show(update_progress.CHECK, needs.change, began=screen.began)
    else:
        flow.stage('preflight', 'Checking what has changed', detail=needs.change)
    return flow


def _keep_runtime(needs: UpdateNeeds, lock, screen: UpdateScreen, *, timed: bool) -> int:
    """Nothing to install: bring back in step what fell behind, or say that nothing did."""
    from daecore.decoder_activation import enroll_reader

    installed = needs.installed
    if installed.runtime and not installed.data_pending:
        # A current package can be the first selected runtime or an installation whose reader needs repair.
        # A data migration enrolls the same runtime in its candidate transaction.
        with enroll_reader(installed.runtime):
            pass
    if installed.current:
        screen.end_loader()
    else:
        _begin(needs, screen)
    if not timed:
        _show_gpu_timing_notice()
    if installed.current:
        return _report_current(needs, screen.flow)
    return surfaces.converge(installed, lock, screen.flow)


def _show_gpu_timing_notice() -> None:
    """An update that installs nothing still reports an unresolved GPU timing."""
    from daecore.daemon.update.convergence import show_gpu_timing_notice
    from daecore.inference import profile
    from daecore.inference.hardware import detect_gpu_hardware

    show_gpu_timing_notice(profile.load_state().record, detect_gpu_hardware())


def _report_current(needs: UpdateNeeds, flow) -> int:
    if (blocked := receipt.finish_blocked(needs.installed.version, flow)) is not None:
        return blocked
    shown = receipt.display_version(needs.installed.version)
    version = term.version(shown) if shown else None
    if flow is not None:
        flow.finish('complete', title='Daecore is already up to date', detail=version)
        return exit_codes.OK
    term.summary(
        'Daecore is already up to date' + (f' ({version})' if version else '')
        + (f' · {needs.packages.offer}' if needs.packages.offer else ''),
        stream=sys.stdout,
    )
    return exit_codes.OK


__all__ = ['cmd_update']
