"""Operator forget and recovery CLI commands."""
from __future__ import annotations

import sys
from pathlib import Path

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
from daecore.memory.schema import format_time


def _selector_from_args(args) -> ForgetSelector:
    return ForgetSelector(
        scope=args.scope,
        before=args.before,
        by=args.by,
        all_records=bool(args.all),
    )


def _print_plan_warning(plan) -> None:
    selector_type = plan.selector['type']
    if selector_type == 'all':
        print(
            f'CRITICAL: This will erase ALL {plan.record_count} '
            'generated-memory record(s) under this Daecore install.'
        )
        print(
            'Pre-Archon note: OS keychain re-auth is not wired yet; '
            'exact typed confirmation is required.'
        )
    elif selector_type == 'scope':
        print(
            f'WARNING: This will erase {plan.record_count} '
            f'generated-memory record(s) under scope {plan.selector["scope"]!r}.'
        )
    else:
        print(
            f'WARNING: This will erase {plan.record_count} '
            f'generated-memory record(s) with {plan.selector["by"]} before '
            f'{plan.selector["before"]}.'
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
    print(
        'Forget scheduled. Run '
        f'`daecore forget --cancel {result.forget_id}` '
        'to abort within the delay window.'
    )
    print(f'forget_id: {result.forget_id}')
    print(f'destruction_scheduled_for: {format_time(result.execute_after)}')
    print(f'recovery_snapshot_expires_at: {format_time(result.recovery_expires_at)}')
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
        print('No pending forget operations.')
        return 0
    for operation in operations:
        print(
            f'{operation.forget_id} {operation.status} '
            f'records={operation.record_count} '
            f'execute_after={format_time(operation.execute_after)}'
        )
    return 0


def _cancel(args) -> int:
    config = _load_config(args)
    try:
        operation = cancel_forget(config, args.cancel)
    except (ForgetError, OSError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    print(f'canceled {operation.forget_id}')
    return 0


def _execute_due(args) -> int:
    config = _load_config(args)
    try:
        results = execute_due_forgets(config)
    except (ForgetError, OSError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    if not results:
        print('No due forget operations.')
        return 0
    for result in results:
        print(
            f'executed {result.forget_id} records={result.record_count} '
            f'snapshot={result.snapshot_path}'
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
    try:
        result = recover_forget_snapshot(config, Path(args.snapshot))
    except (ForgetError, OSError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    print(
        f'recovered {result.records_recovered} record(s) from '
        f'{result.snapshot_path}'
    )
    return 0
