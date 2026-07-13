"""Operator forget and recovery CLI commands."""
from __future__ import annotations

import sys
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
        scope=args.scope,
        before=args.before,
        by=args.by,
        all_records=bool(args.all),
    )


def _print_plan_warning(plan) -> None:
    selector_type = plan.selector['type']
    term.header('daecore store forget', 'scheduled destruction', stream=sys.stdout)
    if selector_type == 'all':
        term.step(
            'fail',
            f'CRITICAL: This will erase ALL {plan.record_count} '
            'generated-memory record(s) under this Daecore install.',
            stream=sys.stdout,
        )
        term.step(
            'info',
            'Pre-Archon note: OS keychain re-auth is not wired yet; '
            'exact typed confirmation is required.',
            stream=sys.stdout,
        )
    elif selector_type == 'scope':
        term.step(
            'fail',
            f'WARNING: This will erase {plan.record_count} '
            f'generated-memory record(s) under scope {plan.selector["scope"]!r}.',
            stream=sys.stdout,
        )
    else:
        term.step(
            'fail',
            f'WARNING: This will erase {plan.record_count} '
            f'generated-memory record(s) with {plan.selector["by"]} before '
            f'{plan.selector["before"]}.',
            stream=sys.stdout,
        )
    print()
    print(f'To confirm, type exactly: {plan.confirmation_phrase}')


def _schedule(args) -> int:
    config = _load_config(args)
    try:
        selector = _selector_from_args(args)
        plan = plan_forget(config, selector)
        _print_plan_warning(plan)
        confirmation = input('> ')
        if confirmation != plan.confirmation_phrase:
            raise ForgetError('confirmation did not match the required phrase')
        result = schedule_forget(
            config,
            selector,
            confirmation=confirmation,
        )
    except (ForgetError, OSError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    term.summary('Forget scheduled', stream=sys.stdout)
    term.panel(
        'forget operation',
        [
            ('forget_id', result.forget_id),
            ('destruction_scheduled_for', format_time(result.execute_after)),
            ('recovery_snapshot_expires_at', format_time(result.recovery_expires_at)),
        ],
        stream=sys.stdout,
    )
    print(
        f'Run `daecore store forget --cancel {result.forget_id}` '
        'to abort within the delay window.'
    )
    return 0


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
        return 0
    term.header('daecore store forget', 'pending operations', stream=sys.stdout)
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
    return 0


def _cancel(args) -> int:
    config = _load_config(args)
    try:
        operation = cancel_forget(config, args.cancel)
    except (ForgetError, OSError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    term.step('ok', f'canceled {operation.forget_id}', stream=sys.stdout)
    return 0


def _execute_due(args) -> int:
    config = _load_config(args)
    try:
        results = execute_due_forgets(config)
    except (ForgetError, OSError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    if not results:
        term.step('info', 'No due forget operations.', stream=sys.stdout)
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
    try:
        with term.task('recovering snapshot', stream=sys.stdout) as t:
            result = recover_forget_snapshot(config, Path(args.snapshot))
            t.stop(detail=f'{result.records_recovered} record(s)')
    except (ForgetError, OSError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return exit_codes.FAILED
    term.step(
        'ok',
        f'recovered {result.records_recovered} record(s)',
        detail=f'from {result.snapshot_path}',
        stream=sys.stdout,
    )
    return exit_codes.OK
