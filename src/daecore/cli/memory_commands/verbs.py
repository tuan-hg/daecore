"""Generated-memory search, lifecycle, native-sync, and correction commands."""
from __future__ import annotations

import sys

from daecore import term
from daecore.cli import data, exit_codes
from daecore.cli.memory_commands.common import (
    _lifecycle_label,
    _memory_store,
    _render_store_busy,
    _render_store_io_failure,
    _render_store_read_io_failure,
    _render_write_refused,
)
from daecore.evidence_identity import abbreviate_many


def cmd_memory_search(args):
    """Search generated Daecore memory records."""
    from daecore.memory import MemoryTier, search_memory
    from daecore.memory.store import MemoryStoreLockTimeout

    tier = MemoryTier(args.tier) if args.tier else None
    # Tier is derived from the mode plus the clock, so it is not a search
    # argument: relevance is decided first and the operator's tier narrowing is
    # applied to the ranked list afterwards. The unfiltered pass is therefore
    # uncapped — capping before the filter would let a page of off-tier hits
    # starve the matches the operator actually asked for.
    try:
        from daecore.time_utils import utc_now

        now = utc_now()
        store = _memory_store(args)
        hits = search_memory(
            store,
            args.query,
            limit=None if tier else args.limit,
            include_dormant=not getattr(args, 'exclude_dormant', False),
            now=now,
        )
    except KeyboardInterrupt:
        # Read-only: there is no partial write to report, only an unrendered
        # result.
        term.aborted(
            'search interrupted before rendering; nothing was written',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(exc, 'daecore memory search <query>')
    except OSError as exc:
        return _render_store_read_io_failure(
            exc, 'daecore memory search <query>',
        )
    if tier:
        hits = [
            hit for hit in hits if hit.record.effective_tier(now) is tier
        ][:args.limit]
    if args.format == 'json':
        data.emit_json([
            {
                'id': hit.record.id,
                'score': hit.score,
                'reasons': hit.reasons,
                'record': hit.record.to_dict(),
            }
            for hit in hits
        ])
    elif not hits:
        term.step('info', 'no generated memory matched', stream=sys.stdout)
        term.summary('no matching memories found', stream=sys.stdout)
    else:
        lines: list[str] = []
        labels = abbreviate_many(hit.record.id for hit in hits)
        for hit, label in zip(hits, labels, strict=True):
            lines.extend([
                f"[{hit.score:.3f}] {label} "
                f"({_lifecycle_label(hit.record, now=now)})",
                f"  {hit.record.content}",
                f"  reasons: {', '.join(hit.reasons)}",
            ])
        data.emit('\n'.join(lines))
    return exit_codes.OK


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
    from daecore.memory.access_lock import StoreAccessBusyError
    from daecore.memory.lifecycle import tier_mode_from_user_value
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
                str(exc), schema_version=1, code='tier.invalid_reference',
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
                str(exc), schema_version=1, code='tier.invalid_mode',
            )
            return exit_codes.FAILED
        return _render_write_refused(
            exc, 'daecore memory tier <reference> long|auto',
        )
    except Exception as exc:  # noqa: BLE001 -- contracted CLI boundary
        if not json_mode:
            raise
        from daecore.cli import machine

        machine.emit_error(str(exc), schema_version=1, code='tier.failed')
        return exit_codes.FAILED

    def _change_tier():
        store = _memory_store(args)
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
                message, schema_version=1, code='tier.interrupted',
            )
        else:
            term.aborted(message, stream=sys.stderr)
        return exit_codes.INTERRUPTED
    except (MemoryStoreLockTimeout, StoreAccessBusyError) as exc:
        if json_mode:
            from daecore.cli import machine

            machine.emit_error(str(exc), schema_version=1, code='tier.store_busy')
            return exit_codes.FAILED
        return _render_store_busy(exc, f'daecore memory tier {args.id} {args.mode}')
    except ValueError as exc:
        if json_mode:
            from daecore.cli import machine

            machine.emit_error(str(exc), schema_version=1, code='tier.refused')
            return exit_codes.FAILED
        return _render_write_refused(
            exc, f'daecore memory tier {args.id} {args.mode}',
        )
    except (MemoryStoreWriteError, OSError) as exc:
        if json_mode:
            from daecore.cli import machine

            machine.emit_error(str(exc), schema_version=1, code='tier.store_io_failed')
            return exit_codes.FAILED
        return _render_store_io_failure(
            exc, f'daecore memory tier {args.id} {args.mode}',
        )
    except Exception as exc:  # noqa: BLE001 -- contracted CLI boundary
        if not json_mode:
            raise
        from daecore.cli import machine

        machine.emit_error(str(exc), schema_version=1, code='tier.failed')
        return exit_codes.FAILED
    if json_mode:
        from daecore.cli import machine

        machine.emit_success(payload, schema_version=1)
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


def cmd_memory_sync_native(args):
    """Synchronize consented Claude/Codex native-memory files."""
    from daecore.cli.common import _load_config
    from daecore.memory.native_import import sync_native_memory_sources
    from daecore.memory.store import MemoryStoreLockTimeout

    config = _load_config(args)

    def _sync():
        # Existing consent is installation-level, so one run reconciles every
        # opted-in source. The importer separately scopes --confirm-detected's
        # NEW Claude consent to config.repo_root.
        return sync_native_memory_sources(
            config,
            confirm_detected=args.confirm_detected,
        )

    def _render_lock_busy(exc: MemoryStoreLockTimeout) -> int:
        # Designed failure: another holder owns the store lock. Completed
        # imports remain valid; re-running converges.
        term.step(
            'fail',
            'memory store busy',
            detail=f'MemoryStoreLockTimeout: {exc}',
            stream=sys.stderr,
        )
        term.fix_hint('daecore memory sync-native', stream=sys.stderr)
        return exit_codes.FAILED

    if args.format == 'json':
        try:
            report = _sync()
        except MemoryStoreLockTimeout as exc:
            return _render_lock_busy(exc)
        except KeyboardInterrupt:
            term.aborted(
                'completed imports remain valid; synchronization is safe to re-run',
                stream=sys.stderr,
            )
            return exit_codes.INTERRUPTED
        payload = {
            'sources_detected': report.sources_detected,
            'sources_selected': report.sources_selected,
            'files_seen': report.files_seen,
            'records_imported': report.records_imported,
            'records_updated': report.records_updated,
            'records_withdrawn': report.records_withdrawn,
            'records_pending_removal': report.records_pending_removal,
            'transient_unavailable_sources': report.transient_unavailable_sources,
            'skipped_unchanged': report.skipped_unchanged,
            'skipped_tombstoned': report.skipped_tombstoned,
            'skipped_oversize': report.skipped_oversize,
            'errors': list(report.errors),
        }
        data.emit_json(payload)
        return exit_codes.OK if not report.errors else exit_codes.FAILED

    with term.lifecycle('Native memory sync', stream=sys.stdout) as flow:
        flow.stage(
            'resolved',
            'Resolving native-memory sources',
            detail='explicitly consented Claude and Codex files',
        )
        flow.stage(
            'apply',
            'Synchronizing native memory',
            detail=(
                'scan + import; retain records while a source is temporarily unavailable'
            ),
        )
        try:
            report = _sync()
        except MemoryStoreLockTimeout as exc:
            flow.finish('failed', detail='memory store lock is held')
            return _render_lock_busy(exc)
        except KeyboardInterrupt:
            flow.finish(
                'interrupted',
                detail=(
                    'completed imports remain valid; synchronization is safe to re-run'
                ),
            )
            return exit_codes.INTERRUPTED
        flow.stage(
            'verify',
            'Verifying synchronization receipt',
            detail=f'{report.files_seen} file(s) scanned',
        )
        term.step(
            'info', 'sources',
            detail=f'{report.sources_selected}/{report.sources_detected} selected',
            stream=sys.stdout,
        )
        term.step('info', 'files seen', detail=str(report.files_seen), stream=sys.stdout)
        records_detail = (
            f"{report.records_imported} imported, "
            f"{report.records_updated} updated, "
            f"{report.records_withdrawn} withdrawn, "
            f"{report.records_pending_removal} awaiting confirmation, "
            f"{report.skipped_unchanged} unchanged"
        )
        term.step('info', 'records', detail=records_detail, stream=sys.stdout)
        if report.transient_unavailable_sources:
            term.step(
                'warn',
                'source availability',
                detail=(
                    f'{report.transient_unavailable_sources} unavailable; '
                    'records retained for re-check'
                ),
                stream=sys.stdout,
            )
        if report.skipped_tombstoned:
            term.step(
                'info', 'tombstoned skips',
                detail=str(report.skipped_tombstoned), stream=sys.stdout,
            )
        if report.skipped_oversize:
            term.step(
                'warn', 'refused chunks',
                detail=(
                    f'{report.skipped_oversize} too large for one memory record; '
                    'split the source file'
                ),
                stream=sys.stdout,
            )
        if report.errors:
            term.step(
                'fail', 'native memory sync failed',
                detail='; '.join(str(error) for error in report.errors),
                stream=sys.stderr,
            )
            term.fix_hint('daecore memory sync-native', stream=sys.stderr)
            flow.finish(
                'failed',
                detail='one or more native sources remain out of sync',
            )
            return exit_codes.FAILED
        completion = 'native memories synchronized'
        if report.skipped_oversize:
            completion += (
                f'; {report.skipped_oversize} chunk(s) refused as too large'
            )
        flow.finish('complete', detail=completion)
        return exit_codes.OK


def cmd_correction_revert(args):
    """Undo a supersession at any time — operator parity for
    the agent-facing revert_correction MCP tool. Restores the target from
    its revert snapshot; cycles back an authored replacement. Idempotent."""
    from daecore.memory.correction import CorrectionError, revert_correction
    from daecore.memory.store import MemoryStoreLockTimeout

    try:
        result = revert_correction(
            _memory_store(args),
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
            exc, f'daecore memory revert-correction {args.correction_id}',
        )
    except CorrectionError as exc:
        term.step(
            'fail', 'correction could not be reverted', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore memory revert-correction --help', stream=sys.stderr)
        return exit_codes.FAILED
    except OSError as exc:
        return _render_store_io_failure(
            exc, f'daecore memory revert-correction {args.correction_id}',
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
