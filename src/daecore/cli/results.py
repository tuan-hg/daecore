"""Post-parse failures, rendered by the selected command's result owner.

This dispatch layer depends on commands. The JSON emitters it and those
commands share remain independent of command handlers.
"""
from __future__ import annotations

from contextlib import contextmanager

from daecore.cli import machine


def emit_command_failure(args, error: BaseException, *, code: str, outcome_unknown=False, **fields) -> None:
    """Render failures outside the handler using the selected surface's owner.

    An unexpected failure after a mutating handler starts cannot truthfully
    manufacture counts or claim no publication. That boundary uses an explicit
    unknown-outcome error instead of a success-shaped empty custody result.
    """
    from pathlib import Path

    route = args.cmd
    if route == 'memory':
        route += ' ' + getattr(args, route + '_cmd')
    from daecore.cli.common import shown_error

    message = shown_error(error, machine=True) or 'Command interrupted.'
    if route in machine.CONTRACTED:
        payload = {'ok': False, 'error': message, 'code': code, **fields}
        if route == 'status':
            from daecore.status.snapshot import STATUS_SCHEMA_VERSION

            payload['schema_version'] = STATUS_SCHEMA_VERSION
        elif route == 'sources':
            from daecore.status.sources import SOURCES_SCHEMA_VERSION

            payload['schema_version'] = SOURCES_SCHEMA_VERSION
        machine.emit_document(payload,
                      ndjson=bool(getattr(args, 'watch', False)))
        return
    if route == 'doctor':
        from daecore._exclusive_lock import lock_fault
        from daecore.cli.commands.doctor import emit_failure

        refusal = getattr(error, 'refusal', None)
        if (fault := lock_fault(error)) is not None:
            owner, action = 'operator', fault.action
        else:
            owner, action = (refusal.blocked_by, refusal.recovery_action) if refusal else (None, None)
        emit_failure(error, duration_ms=0, reason_code=code, owner=owner, action=action)
        return
    if route == 'search':
        from daecore.cli.commands.retrieval.search import _shown_payload
        from daecore.retrieval.contracts import RetrievalResponse

        payload = _shown_payload(RetrievalResponse.failure(None, mode='inspect' if args.inspect else 'search',
                                               error=message, code=code,
                                               retryable=bool(fields.get('retryable'))).to_payload())
    elif route in {'memory backup', 'memory restore'}:
        from daecore.cli.commands.memory.backup import (
            BackupOutcome,
            RestoreOutcome,
            restore_listing,
        )

        if route == 'memory restore' and not args.path:
            # Without a name, restore answers with its checkpoint list.
            payload = restore_listing(message)
        else:
            outcome = BackupOutcome if route == 'memory backup' else RestoreOutcome
            payload = outcome(False, Path(args.path), message).to_dict()
    elif route in {'memory export', 'memory import'}:
        from daecore.transfer.contracts import ExportOutcome, ImportOutcome

        outcome = ExportOutcome if route == 'memory export' else ImportOutcome
        payload = outcome(False, message, refusal_code=code).to_dict()
    elif route == 'relocate':
        from daecore.daemon.relocation.coordinator import RelocateResult
        from daecore.paths import home

        payload = RelocateResult(home(), Path(args.path or args.to), moved=False, dry_run=args.dry_run,
                                 detail=message).to_dict()
    else:
        raise ValueError(f'no machine failure contract for {route}')
    if outcome_unknown and route != 'search':
        payload = {'ok': False,
                   'error': message, 'code': code, 'outcome_unknown': True}
    else:
        from daecore._exclusive_lock import lock_fault

        if lock_fault(error) is not None:
            payload.setdefault('code', code)  # A failed lock names its code whatever the command's result shape.
    machine.emit_document({**payload, **fields})


@contextmanager
def result_boundary(args):
    """Cover parsed admission, execution and interruption; argparse stays separate."""
    if not getattr(args, 'json', False) and getattr(args, 'format', None) != 'json':
        yield
        return
    token = machine._result_started.set(False)
    try:
        yield
    except (Exception, KeyboardInterrupt) as exc:
        if not machine._result_started.get():
            from daecore._exclusive_lock import lock_fault

            refusal = getattr(exc, 'refusal', None)
            if (fault := lock_fault(exc)) is not None:
                code, fields = fault.code, {'retryable': fault.retryable}
            elif refusal:
                code, fields = refusal.code, {'retryable': refusal.retryable}
            else:
                code, fields = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'command_failed', {}
            try:
                emit_command_failure(args, fault or exc, code=code,
                                     outcome_unknown=getattr(args, '_daecore_handler_started', False), **fields)
            except Exception as output_error:  # noqa: BLE001 - output must not replace the original failure
                exc.add_note(f'machine failure output unavailable: {output_error}')
        raise
    finally:
        machine._result_started.reset(token)
