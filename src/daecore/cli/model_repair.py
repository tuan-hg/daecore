"""``daecore update --models``: repair the installed version's models without changing its code."""
from __future__ import annotations

import sys

from daecore import term
from daecore.cli import update_currency
from daecore.package_install import runtime_executable as _exe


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
    from daecore.daemon.runtime_switch import restart_runtime_daemon

    # Daecore loads models only when it starts: a running one starts again
    # to use the repair, and one this step stopped starts again even after
    # a failure or an error. A stopped one loads them when next started.
    if (running and (stopped or rc in {exit_codes.OK, exit_codes.PARTIAL})
            and not getattr(args, 'no_restart', False) and not update_currency.installation_fenced_for_update()):
        current = runtime.current_target()
        daecore_exe = str(_exe(current if current is not None else update_currency.venv_root_of(), 'daecore'))
        if not restart_runtime_daemon(daecore_exe):
            term.step('fail', 'Restarting Daecore', detail='Daecore did not start again after the model test',
                      fix='daecore restart', stream=sys.stderr)
            rc = exit_codes.FAILED
    return rc


def repair_models(args) -> int:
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


__all__ = [
    'repair_models',
]
