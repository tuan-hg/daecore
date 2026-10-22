"""Owned-memory correction commands."""
from __future__ import annotations

import sys
from contextlib import nullcontext

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.cli.commands.memory.common import _memory_store

REVERT_RESULT_SCHEMA_VERSION = 1


def cmd_correction_revert(args):
    """Undo a supersession at any time — operator parity for
    the agent-facing revert_correction MCP tool. Restores the target from
    its revert snapshot; cycles back an authored replacement. Idempotent.

    Human output is a rail; ``--json`` prints the revert record instead."""
    from daecore.cli.common import shown_error
    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    from daecore.memory.correction import CorrectionError, revert_correction
    from daecore.memory.store import MemoryStoreLockError, MemoryStoreLockTimeout

    json_mode = bool(getattr(args, 'json', False))
    retry = f'daecore memory revert {args.correction_id}'
    title = f'Reverting correction {args.correction_id}'
    with nullcontext() if json_mode else term.lifecycle(title, stream=sys.stdout) as flow:
        try:
            with term.loading('Restoring the earlier memory', flow=flow):
                result = revert_correction(
                    _memory_store(),
                    args.correction_id,
                    runtime='operator',
                    reason=args.reason,
                )
        except KeyboardInterrupt:
            note = 'completed revert may remain; inspect correction state before retry'
            if json_mode:
                machine.emit_error(note, schema_version=REVERT_RESULT_SCHEMA_VERSION, code='revert.interrupted')
            else:
                flow.finish('interrupted', detail=note)
            return exit_codes.INTERRUPTED
        except (MemoryStoreLockTimeout, StoreAccessBusyError, CorrectionError, OSError) as exc:
            if isinstance(exc, MemoryStoreLockTimeout | StoreAccessBusyError):
                code, label, detail, fix = 'store_busy', 'Memory store busy', shown_error(exc), retry
            elif isinstance(exc, MemoryStoreLockError):
                code, label, detail, fix = 'store_lock_failed', 'Memory store lock failed', str(exc), 'daecore doctor'
            elif isinstance(exc, CorrectionError):
                code, label, detail = 'refused', 'Correction could not be reverted', str(exc)
                fix = 'daecore memory revert --help'
            else:
                code, label, detail = 'store_io_failed', 'Memory store I/O failed', f'{exc}; write outcome may be partial'
                fix = retry
            if json_mode:
                machine.emit_error(detail, schema_version=REVERT_RESULT_SCHEMA_VERSION, code=f'revert.{code}')
            else:
                term.step('fail', label, detail=detail, fix=fix, stream=sys.stdout)
                flow.finish('failed', title='Revert may be incomplete' if code == 'store_io_failed' else 'Nothing reverted')
            return exit_codes.FAILED
        if json_mode:
            machine.emit_success(result, schema_version=REVERT_RESULT_SCHEMA_VERSION)
        else:
            restored = result.get('target_ids') or [result['target_id']]
            term.step('info', 'Restored', detail=', '.join(restored), persistent=True, stream=sys.stdout)
            if result.get('replacement_retired'):
                term.step('info', 'Replacement retired', detail=result.get('winner_id'), persistent=True,
                          stream=sys.stdout)
        # The operator CLI has no daemon embedder, so it cannot re-embed the restored
        # record inline the way the agent-facing MCP revert does. Lexical recall works
        # immediately; dense/hybrid recall of the reverted record returns after a reindex.
        term.step(
            'info', 'Lexical recall restored',
            detail='refresh restores semantic recall of the reverted record',
            fix='daecore refresh', persistent=True, stream=sys.stderr if json_mode else sys.stdout,
        )
        if flow is not None:
            flow.finish('complete', title='Correction reverted')
    return exit_codes.OK
