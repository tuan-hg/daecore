"""Operator forget and recovery CLI commands."""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

from daecore import term
from daecore.cli import exit_codes
from daecore.cli.common import _load_config
from daecore.memory.forget import (
    ForgetError,
    ForgetSelector,
    cancel_forget,
    execute_due_forgets,
    list_forgets,
    plan_forget,
    recover_forget_snapshot,
    schedule_forget,
)
from daecore.time_utils import format_time


def _selector_from_args(args) -> ForgetSelector:
    return ForgetSelector(
        workspace=args.workspace,
        before=args.before,
        all_records=bool(args.all),
    )


def _print_plan_warning(plan, *, connected: bool = False) -> None:
    selector_type = plan.selector['type']
    if not connected:
        term.header('Forget request', 'scheduled destruction', stream=sys.stdout)
    if selector_type == 'all':
        term.step(
            'warn',
            'Full generated-memory reset',
            detail=(
                f'will erase all {plan.record_count} generated-memory '
                'record(s) under this Daecore install'
            ),
            stream=sys.stdout,
        )
        term.step(
            'info',
            'OS keychain re-authentication is not available yet; '
            'exact typed confirmation is required.',
            persistent=True,
            stream=sys.stdout,
        )
    elif selector_type == 'workspace':
        workspace_label = plan.selector["workspace_id"]
        try:
            from daecore.workspace.registry import load_registry
            from daecore.workspace.scope import display_label

            registry = load_registry()
            entry = registry.get(workspace_label)
            if entry is not None:
                workspace_label = display_label(entry, registry)
        except (OSError, ValueError):
            pass
        term.step(
            'warn',
            'Workspace-selected generated-memory reset',
            detail=(
                f'will erase {plan.record_count} generated-memory record(s) '
                f'attributed to {workspace_label}'
            ),
            stream=sys.stdout,
        )
    else:
        term.step(
            'warn',
            'Time-bounded generated-memory reset',
            detail=(
                f'will erase {plan.record_count} generated-memory record(s) '
                f'created before {plan.selector["before"]}'
            ),
            stream=sys.stdout,
        )


def _render_failure(label: str, exc: Exception, *, fix: str) -> None:
    term.step('fail', label, detail=str(exc), stream=sys.stderr)
    term.fix_hint(fix, stream=sys.stderr)


def _schedule(args) -> int:
    config = _load_config(args)
    with term.lifecycle('Forget request', stream=sys.stdout) as flow:
        selector = _selector_from_args(args)
        flow.stage('resolved', 'Resolving destructive plan', detail='generated memory')
        try:
            plan = plan_forget(config, selector)
        except (ForgetError, OSError) as exc:
            _render_failure(
                'forget planning failed',
                exc,
                fix='daecore store forget --help',
            )
            flow.finish(
                'failed',
                detail='requested forget intent is ambiguous or unsafe; nothing changed',
            )
            return exit_codes.FAILED
        flow.stage(
            'preflight',
            'Reviewing blast radius',
            detail=f'{plan.record_count} record(s)',
        )
        _print_plan_warning(plan, connected=True)
        flow.stage('approval', 'Typed confirmation', detail='exact phrase required')
        confirmed = term.typed_confirm(
            'Confirm scheduled destruction',
            plan.confirmation_phrase,
            input_fn=input,
        )
        if not confirmed:
            term.step(
                'warn',
                'forget scheduling canceled',
                detail='confirmation did not match the required phrase',
                stream=sys.stderr,
            )
            flow.finish('interrupted', detail='no forget operation was scheduled')
            return exit_codes.FAILED
        flow.approval_granted(detail='typed confirmation matched')
        flow.stage('apply', 'Scheduling delayed destruction', detail='with recovery snapshot')
        try:
            result = schedule_forget(
                config,
                selector,
                confirmation=plan.confirmation_phrase,
            )
        except (ForgetError, OSError) as exc:
            _render_failure(
                'forget scheduling failed',
                exc,
                fix='daecore store forget --help',
            )
            flow.finish('failed', detail='forget operation was not scheduled')
            return exit_codes.FAILED
        flow.stage('verify', 'Schedule receipt', detail=result.forget_id)
        term.panel(
            'forget operation',
            [
                ('forget_id', result.forget_id),
                ('destruction_scheduled_for', format_time(result.execute_after)),
                ('recovery_snapshot_expires_at', format_time(result.recovery_expires_at)),
            ],
            stream=sys.stdout,
        )
        term.step(
            'info',
            'cancel within the delay window',
            detail=f'daecore store forget --cancel {result.forget_id}',
            persistent=True,
            stream=sys.stdout,
        )
        flow.finish('complete', detail=f'Forget scheduled · {result.forget_id}')
        return exit_codes.OK


def _status(args) -> int:
    config = _load_config(args)
    operations = list_forgets(config)
    target = args.status or None
    if target:
        operations = [
            operation for operation in operations
            if operation.forget_id == target
        ]
    if not operations:
        term.step('info', 'No pending forget operations.', stream=sys.stdout)
        term.summary('no forget operations pending', stream=sys.stdout)
        return 0
    term.header('Pending forget requests', stream=sys.stdout)
    for operation in operations:
        term.step(
            'info',
            f'{operation.forget_id} {operation.status}',
            detail=(
                f'records={operation.record_count} '
                f'execute_after={format_time(operation.execute_after)}'
            ),
            stream=sys.stdout,
        )
    term.summary(
        f'{len(operations)} forget operation(s) pending', stream=sys.stdout,
    )
    return 0


def _cancel(args) -> int:
    config = _load_config(args)
    try:
        operation = cancel_forget(config, args.cancel)
    except (ForgetError, OSError) as exc:
        _render_failure(
            'forget cancellation failed',
            exc,
            fix='daecore store forget --status',
        )
        return exit_codes.FAILED
    term.step('ok', f'canceled {operation.forget_id}', stream=sys.stdout)
    term.summary('forget operation cancelled', stream=sys.stdout)
    return 0


def _execute_due(args) -> int:
    config = _load_config(args)
    try:
        results = execute_due_forgets(config)
    except (ForgetError, OSError) as exc:
        _render_failure(
            'forget execution failed',
            exc,
            fix='daecore store forget --status',
        )
        return exit_codes.FAILED
    if not results:
        term.step('info', 'No due forget operations.', stream=sys.stdout)
        term.summary('no forget operations due', stream=sys.stdout)
        return 0
    for result in results:
        term.step(
            'ok',
            f'executed {result.forget_id}',
            detail=(
                f'records={result.record_count} '
                f'snapshot={result.snapshot_path}'
            ),
            stream=sys.stdout,
        )
    term.summary(
        f'executed {len(results)} forget operation(s)', stream=sys.stdout,
    )
    return 0


def cmd_forget(args) -> int:
    if args.status is not None:
        return _status(args)
    if args.cancel:
        return _cancel(args)
    if args.execute_due:
        return _execute_due(args)
    return _schedule(args)


def cmd_recover(args) -> int:
    config = _load_config(args)
    # Snapshot recovery is a bulk restore: it loads the whole pre-forget
    # snapshot, reads every existing record/edge, merges, and rewrites the
    # store under lock — indeterminate blocking work proportional to store
    # size, so it spins while it runs.
    with term.lifecycle('Memory recovery', stream=sys.stdout) as flow:
        flow.stage(
            'resolved',
            'Resolving recovery snapshot',
            detail=str(Path(args.snapshot)),
        )
        flow.stage(
            'apply',
            'Restoring forgotten records',
            detail='lock-protected merge and rewrite',
        )
        try:
            result, rc = _recover_snapshot_fenced(
                config,
                Path(args.snapshot),
                flow=flow,
            )
        except (ForgetError, OSError, RuntimeError) as exc:
            _render_failure(
                'forget recovery failed',
                exc,
                fix='daecore status',
            )
            flow.finish('failed', detail='recovery did not produce a receipt')
            return exit_codes.FAILED
        if rc != exit_codes.OK or result is None:
            flow.finish('failed', detail='recovery did not produce a receipt')
            return rc
        flow.stage(
            'verify',
            'Verifying recovery receipt',
            detail=f'{result.records_recovered} record(s)',
        )
        term.step(
            'ok',
            f'recovered {result.records_recovered} record(s)',
            detail=f'from {result.snapshot_path}',
            stream=sys.stdout,
        )
        record_label = (
            f'{result.records_recovered} record'
            f'{"" if result.records_recovered == 1 else "s"}'
        )
        flow.finish(
            'complete',
            detail=f'forget snapshot recovered · {record_label}',
        )
        return exit_codes.OK


def _recover_snapshot_fenced(config, snapshot: Path, *, flow):
    from daecore.daemon.maintenance.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.manifest import MaintenancePhase
    from daecore.operations.runtime import domain_operation_scope

    operation_type = 'daecore.cli.store.recover'
    journal_id = uuid.uuid4().hex
    with domain_operation_scope(operation_type) as operation:
        fence = enter_offline_maintenance(
            config,
            operation_context=operation,
            operation_journal_kind='forget-snapshot-recovery-v1',
            operation_journal_id=journal_id,
        )
        with fence:
            cutover_started = False

            def before_commit() -> None:
                nonlocal cutover_started
                fence.mark_cutover()
                from daecore.operations.contract import Authority, Effect

                fence.operation_context.require(
                    Authority.CANONICAL_STORE,
                    Effect.REPLACE,
                )
                cutover_started = True

            try:
                with term.task('Recovering snapshot', stream=sys.stdout) as task:
                    result = recover_forget_snapshot(
                        config,
                        snapshot,
                        before_commit=before_commit,
                    )
                    task.stop(detail=f'{result.records_recovered} record(s)')
            except BaseException as exc:
                if not cutover_started and fence.manifest.phase is MaintenancePhase.FENCED:
                    fence.verify_frozen_and_reopen(evidence={
                        'schema_version': 1,
                        'operation_type': operation_type,
                        'journal_id': journal_id,
                        'outcome': 'preflight-refused',
                        'error_type': type(exc).__name__,
                    })
                raise
            fence.verify_current_and_reopen(evidence={
                'schema_version': 1,
                'operation_type': operation_type,
                'journal_id': journal_id,
                'outcome': 'forget-snapshot-recovered',
                'records_recovered': result.records_recovered,
                'edges_recovered': result.edges_recovered,
            })
            return result, exit_codes.OK
