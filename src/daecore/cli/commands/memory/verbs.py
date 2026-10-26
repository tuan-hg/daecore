"""Owned-memory correction commands."""
from __future__ import annotations

import sys
from contextlib import ExitStack, nullcontext

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.cli.commands.memory.common import _memory_store, complete_memory_write
from daecore.cli.content_output import emit_content
from daecore.memory.publication import preparation_scope

REVERT_RESULT_SCHEMA_VERSION = 2


def cmd_correction_revert(args):
    """Cancel an isolated accidental correction and restore its prior states.

    A newly created replacement is removed; an existing replacement survives.

    Human output is a rail; ``--json`` prints the revert record instead."""
    from daecore.cli.common import shown_error
    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    from daecore.memory.canonical.errors import CancellationRecoveryPending, MemoryRecoveryRequired
    from daecore.memory.correction import CorrectionError, revert_correction
    from daecore.memory.store import MemoryStoreLockError, MemoryStoreLockTimeout

    json_mode = bool(getattr(args, 'json', False))
    retry = f'daecore memory revert {args.correction_id}'
    title = f'Reverting correction {args.correction_id}'
    with ExitStack() as resources, (nullcontext() if json_mode else term.lifecycle(title, stream=sys.stdout)) as flow:
        try:
            with term.loading('Restoring the earlier memory', flow=flow):
                store = _memory_store()

                def action():
                    resources.enter_context(preparation_scope(store.authority_config, store))
                    return revert_correction(store, args.correction_id, runtime='operator')

                result, warning = complete_memory_write(store, action)
        except KeyboardInterrupt:
            note = 'completed revert may remain; inspect correction state before retry'
            if json_mode:
                machine.emit_error(note, schema_version=REVERT_RESULT_SCHEMA_VERSION, code='revert.interrupted')
            else:
                flow.finish('interrupted', detail=note)
            return exit_codes.INTERRUPTED
        except (CancellationRecoveryPending, MemoryRecoveryRequired, MemoryStoreLockTimeout,
                StoreAccessBusyError, CorrectionError, OSError) as exc:
            if isinstance(exc, CancellationRecoveryPending):
                code, label, detail, fix = exc.code, 'Cancellation recovery pending', str(exc), retry
            elif isinstance(exc, MemoryRecoveryRequired):
                code, label, detail, fix = exc.code, 'Memory recovery required', str(exc), 'daecore doctor'
            elif isinstance(exc, MemoryStoreLockTimeout | StoreAccessBusyError):
                code, label, detail, fix = 'store_busy', 'Memory store busy', shown_error(exc), retry
            elif isinstance(exc, MemoryStoreLockError):
                code, label, detail, fix = 'store_lock_failed', 'Memory store lock failed', str(exc), 'daecore doctor'
            elif isinstance(exc, CorrectionError):
                code, label, detail = 'refused', 'Correction could not be reverted', str(exc)
                fix = 'daecore memory revert --help'
            else:
                code, label, detail = 'store_io_failed', 'Memory store I/O failed', f'{exc}; write outcome may be partial'
                fix = retry
            def failed(shown):
                if json_mode:
                    machine.emit_error(shown, schema_version=REVERT_RESULT_SCHEMA_VERSION, code=f'revert.{code}')
                else:
                    term.step('fail', label, detail=shown, fix=fix, stream=sys.stdout)
                    flow.finish('failed', title='Revert requires recovery' if code == 'correction_recovery_pending'
                                else 'Revert may be incomplete' if code == 'store_io_failed' else 'Nothing reverted')
            if isinstance(exc, CorrectionError):
                emit_content(lambda: failed(detail),
                             lambda: failed('The correction was refused; its details are no longer available.'))
            else:
                failed(detail)
            return exit_codes.FAILED
        def render():
            if json_mode:
                machine.emit_success({**result, **({'warnings': [warning]} if warning else {})},
                                     schema_version=REVERT_RESULT_SCHEMA_VERSION)
            else:
                restored = result.get('target_ids') or [result['target_id']]
                term.step('info', 'Restored', detail=', '.join(restored), persistent=True, stream=sys.stdout)
                if result.get('replacement_retired'):
                    term.step('info', 'Prior superseded state restored', detail=result.get('winner_id'), persistent=True,
                              stream=sys.stdout)
                if result.get('removed_count'):
                    term.step('info', 'Accidental replacement removed', persistent=True, stream=sys.stdout)
                if warning:
                    term.step('warn', 'The correction committed; store cleanup needs review', fix='daecore doctor',
                              persistent=True, stream=sys.stdout)

        def unavailable():
            if json_mode:
                machine.emit_success({'outcome': 'reverted', 'result_availability': 'unavailable'},
                                     schema_version=REVERT_RESULT_SCHEMA_VERSION)
            else:
                term.step('info', 'Correction reverted', detail='The state changed before its details could be shown.',
                          persistent=True, stream=sys.stdout)
        emit_content(render, unavailable)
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
