"""Owned-memory tier recovery and correction commands."""
from __future__ import annotations

import sys

from daecore import exit_codes, term
from daecore.cli import data
from daecore.cli.commands.memory.common import (
    _lifecycle_label,
    _memory_store,
    _render_store_busy,
    _render_store_io_failure,
    _render_write_refused,
)

TIER_RESULT_SCHEMA_VERSION = 1


def cmd_memory_tier(args):
    """Set one owned memory revision's tier mode. Audited and reversible.

    ``auto`` removes a pin and recomputes the effective tier from retained
    qualifying evidence. A tier change never revives a dormant revision.
    """
    from daecore.evidence_identity import (
        EvidenceIdentityError,
        EvidenceKind,
        require_canonical_kind,
    )
    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    from daecore.memory.records.lifecycle import tier_mode_from_user_value
    from daecore.memory.store import MemoryStoreLockTimeout, MemoryStoreWriteError

    json_mode = bool(getattr(args, 'json', False))
    try:
        resolved = tier_mode_from_user_value(args.mode)
        if resolved is None:
            raise ValueError('tier mode must be long or auto')
        reference = require_canonical_kind(
            args.id,
            EvidenceKind.MEMORY,
            operation='a tier change',
        ).text
    except EvidenceIdentityError as exc:
        if json_mode:
            from daecore.cli import machine

            machine.emit_error(
                str(exc), schema_version=TIER_RESULT_SCHEMA_VERSION, code='tier.invalid_reference',
            )
            return exit_codes.FAILED
        from daecore.cli.common import render_reference_refusal

        return render_reference_refusal(
            exc, command=f'daecore memory tier <reference> {args.mode}',
        )
    except ValueError as exc:
        if json_mode:
            from daecore.cli import machine

            machine.emit_error(
                str(exc), schema_version=TIER_RESULT_SCHEMA_VERSION, code='tier.invalid_mode',
            )
            return exit_codes.FAILED
        return _render_write_refused(
            exc, 'daecore memory tier <reference> long|auto',
        )
    except Exception as exc:  # noqa: BLE001 -- contracted CLI boundary
        if not json_mode:
            raise
        from daecore.cli import machine

        machine.emit_error(str(exc), schema_version=TIER_RESULT_SCHEMA_VERSION, code='tier.failed')
        return exit_codes.FAILED

    def _change_tier():
        store = _memory_store()
        try:
            record = store.set_tier_mode(reference, resolved)
        except BaseException:
            try:
                store.close()
            except Exception:  # noqa: BLE001 -- preserve the mutation failure
                pass
            raise
        try:
            store.close()
        except Exception:  # noqa: BLE001 -- tier commit already returned durably
            return record, 'store_close_failed_after_commit'
        return record, None

    try:
        record, close_warning = _change_tier()
        if json_mode:
            from daecore.time_utils import utc_now

            at = utc_now()
            payload = {
                'memory_id': record.id,
                'tier_mode': record.tier_mode.value,
                'effective_tier': record.effective_tier(at).value,
                'attention': record.attention_state(at).value,
            }
            if close_warning is not None:
                payload['warnings'] = [close_warning]
        else:
            human_summary = (
                f'{record.id}: {_lifecycle_label(record)} '
                '(tier changes never revive a dormant revision)'
            )
    except KeyboardInterrupt:
        message = 'the tier change may have completed; inspect the record before retry'
        if json_mode:
            from daecore.cli import machine

            machine.emit_error(
                message, schema_version=TIER_RESULT_SCHEMA_VERSION, code='tier.interrupted',
            )
        else:
            term.aborted(message, stream=sys.stderr)
        return exit_codes.INTERRUPTED
    except (MemoryStoreLockTimeout, StoreAccessBusyError) as exc:
        if json_mode:
            from daecore.cli import machine

            machine.emit_error(str(exc), schema_version=TIER_RESULT_SCHEMA_VERSION, code='tier.store_busy')
            return exit_codes.FAILED
        return _render_store_busy(exc, f'daecore memory tier {args.id} {args.mode}')
    except ValueError as exc:
        if json_mode:
            from daecore.cli import machine

            machine.emit_error(str(exc), schema_version=TIER_RESULT_SCHEMA_VERSION, code='tier.refused')
            return exit_codes.FAILED
        return _render_write_refused(
            exc, f'daecore memory tier {args.id} {args.mode}',
        )
    except (MemoryStoreWriteError, OSError) as exc:
        if json_mode:
            from daecore.cli import machine

            machine.emit_error(str(exc), schema_version=TIER_RESULT_SCHEMA_VERSION, code='tier.store_io_failed')
            return exit_codes.FAILED
        return _render_store_io_failure(
            exc, f'daecore memory tier {args.id} {args.mode}',
        )
    except Exception as exc:  # noqa: BLE001 -- contracted CLI boundary
        if not json_mode:
            raise
        from daecore.cli import machine

        machine.emit_error(str(exc), schema_version=TIER_RESULT_SCHEMA_VERSION, code='tier.failed')
        return exit_codes.FAILED
    if json_mode:
        from daecore.cli import machine

        machine.emit_success(payload, schema_version=TIER_RESULT_SCHEMA_VERSION)
    else:
        term.summary(human_summary, stream=sys.stdout)
        if close_warning is not None:
            term.step(
                'warn',
                'tier change committed; store handle close deferred',
                detail=close_warning,
                stream=sys.stderr,
            )
    return exit_codes.OK


def cmd_correction_revert(args):
    """Undo a supersession at any time — operator parity for
    the agent-facing revert_correction MCP tool. Restores the target from
    its revert snapshot; cycles back an authored replacement. Idempotent."""
    from daecore.memory.correction import CorrectionError, revert_correction
    from daecore.memory.store import MemoryStoreLockTimeout

    try:
        result = revert_correction(
            _memory_store(),
            args.correction_id,
            runtime='operator',
            reason=args.reason,
        )
    except KeyboardInterrupt:
        term.aborted(
            'completed revert may remain; inspect correction state before retry',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(
            exc, f'daecore memory revert {args.correction_id}',
        )
    except CorrectionError as exc:
        term.step(
            'fail', 'correction could not be reverted', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore memory revert --help', stream=sys.stderr)
        return exit_codes.FAILED
    except OSError as exc:
        return _render_store_io_failure(
            exc, f'daecore memory revert {args.correction_id}',
        )
    data.emit_json(result)
    # The operator CLI has no daemon embedder, so it cannot re-embed the restored
    # record inline the way the agent-facing MCP revert does. Lexical recall works
    # immediately; dense/hybrid recall of the reverted record returns after a reindex.
    term.step(
        'info', 'lexical recall restored',
        detail='refresh restores semantic recall of the reverted record',
        stream=sys.stderr,
    )
    term.fix_hint('daecore refresh', stream=sys.stderr)
    return exit_codes.OK
