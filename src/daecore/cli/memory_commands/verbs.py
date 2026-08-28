"""Generated-memory verbs: maintain, remember, recall surfaces, lifecycle, and
correction revert."""
from __future__ import annotations

import sys

from daecore import term
from daecore.cli import data, exit_codes
from daecore.cli.memory_commands.common import (
    _lifecycle_label,
    _record_json,
    _registered_workspace_for,
    _render_store_busy,
    _render_store_io_failure,
    _render_store_read_io_failure,
    _render_write_refused,
)
from daecore.evidence_identity import abbreviate, abbreviate_many


def cmd_maintain(args):
    """Agent-facing maintenance report with safe generated artifacts."""
    import daecore.cli.memory_commands as _pkg
    from daecore.agentic import (
        maintenance_report,
        render_maintenance_markdown,
        write_safe_artifacts,
    )

    workspace = None
    if args.apply_safe:
        from daecore.cli.retrieval_commands import _refresh_workspace_root

        scoped_root = _refresh_workspace_root(args)
        try:
            workspace = _registered_workspace_for(scoped_root)
        except (OSError, ValueError) as exc:
            term.step(
                'fail', 'workspace registry unreadable', detail=str(exc),
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        if workspace is None:
            term.step(
                'fail', 'not inside a registered workspace',
                detail=(
                    f'{scoped_root} — --apply-safe writes maintenance '
                    'reports and golden-set candidates under the workspace '
                    'root. Run it from an absorbed workspace '
                    '(`daecore absorb <path>` registers one).'
                ),
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        if workspace.disabled:
            term.state_notice(
                'Workspace is disabled',
                detail=f'{workspace.display_name} is excluded from maintenance writes',
                action_label='enable',
                action=f'daecore enable {workspace.display_name}',
                stream=sys.stderr,
            )
            return exit_codes.DISABLED

    config = _pkg._load_config(args)
    if workspace is not None:
        from pathlib import Path

        workspace_root = Path(workspace.root_path).resolve()
        if Path(config.repo_root).resolve() != workspace_root:
            from daecore.config import load_config

            config = load_config(repo_root=workspace_root)

    report = maintenance_report(
        config,
        query_limit=args.query_limit,
        candidate_stale_days=args.candidate_stale_days,
        candidate_min_keep_confidence=args.candidate_min_keep_confidence,
        candidate_hygiene_limit=args.candidate_hygiene_limit,
    )
    artifact_result = None
    if args.apply_safe:
        from daecore.daemon.filelock import acquire_held_lock

        lock_path = config.repo_root / '.daecore' / 'maintenance' / 'apply.lock'
        lock = acquire_held_lock(lock_path)
        if lock is None:
            term.step(
                'fail', 'maintenance artifact writer busy',
                detail=str(lock_path), stream=sys.stderr,
            )
            term.fix_hint(
                'daecore memory maintain --apply-safe', stream=sys.stderr,
            )
            return exit_codes.FAILED
        try:
            with lock:
                artifact_result = write_safe_artifacts(
                    config,
                    report,
                    candidate_limit=args.candidate_limit,
                )
        except KeyboardInterrupt:
            term.aborted(
                'derived artifact outcome is unknown; inspect maintenance '
                'artifacts before retry',
                stream=sys.stderr,
            )
            return exit_codes.INTERRUPTED
        except OSError as exc:
            term.step(
                'fail',
                'maintenance artifact write failed',
                detail=f'{exc}; artifact outcome may be partial',
                stream=sys.stderr,
            )
            term.fix_hint(
                'daecore memory maintain --apply-safe', stream=sys.stderr,
            )
            return exit_codes.FAILED
    clean_report = {k: v for k, v in report.items() if not k.startswith('_')}
    if artifact_result is not None:
        clean_report['safe_artifacts'] = artifact_result
    if args.format == 'json':
        data.emit_json(clean_report)
    else:
        lines = [render_maintenance_markdown(report)]
        if artifact_result is not None:
            lines.append("## Safe artifacts")
            for path in artifact_result['written']:
                lines.append(f"- {path}")
        data.emit('\n'.join(lines))
    has_error = any(i.get('severity') == 'error' for i in report.get('issues', []))
    return exit_codes.FAILED if has_error and args.fail_on_error else exit_codes.OK


def cmd_remember(args):
    """Write or reinforce a generated Daecore memory record.

    Every new record begins in automatic mode, effectively short and active.
    """
    import daecore.cli.memory_commands as _pkg
    from daecore.memory.store import MemoryStoreLockTimeout

    # A CLI write carries its own workspace evidence: the directory the command
    # ran in. Outside every registered root the record is stored unattributed
    # rather than under a workspace this process never established.
    from daecore.workspace.scope import current_process_scope

    scope = current_process_scope()
    try:
        store = _pkg._memory_store(args)
        record = store.remember(
            args.content,
            producer_id=args.source,
            workspace_id=scope.workspace_id if scope.resolved else None,
        )
    except KeyboardInterrupt:
        term.aborted(
            'write outcome is unknown; inspect memory search before retry',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(exc, 'daecore remember <content>')
    except ValueError as exc:
        return _render_write_refused(exc, 'daecore remember <content>')
    except OSError as exc:
        return _render_store_io_failure(exc, 'daecore remember <content>')
    if args.format == 'json':
        data.emit_json(_record_json(record))
    else:
        from daecore.time_utils import utc_now

        now = utc_now()
        term.header('Saved memory', stream=sys.stdout)
        tier = record.effective_tier(now)
        attention = record.attention_state(now)
        term.summary(
            f"remembered {abbreviate(record.id)} "
            f"[{tier.value if tier else 'mirrored'}/"
            f"{record.tier_mode.value if record.tier_mode else 'none'}] "
            f"{attention.value if attention else ''}".strip(),
            stream=sys.stdout,
        )
        attribution = (
            scope.explain()
            if scope.resolved
            else f'unattributed — {scope.explain()}'
        )
        term.summary(
            f'workspace attribution: {attribution}', stream=sys.stdout,
        )
    return exit_codes.OK


def cmd_memory_search(args):
    """Search generated Daecore memory records."""
    import daecore.cli.memory_commands as _pkg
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
        store = _pkg._memory_store(args)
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


def _resolved_owned_reference(store, reference, *, operation: str, command: str):
    """Resolve a reference a user typed, or render the exact refusal.

    Returns ``(canonical, None)`` or ``(None, exit_code)``.
    """
    from daecore.cli.common import render_reference_refusal
    from daecore.evidence_identity import EvidenceIdentityError
    from daecore.memory.reference import resolve_owned_reference

    try:
        return resolve_owned_reference(store, reference, operation=operation), None
    except EvidenceIdentityError as exc:
        return None, render_reference_refusal(exc, command=command)


def cmd_memory_tier(args):
    """Set one owned memory revision's tier mode. Audited and reversible.

    ``auto`` removes a pin and recomputes the effective tier from retained
    qualifying evidence. A tier change never revives a dormant revision —
    use ``daecore memory revive`` for that.
    """
    import daecore.cli.memory_commands as _pkg
    from daecore.memory.lifecycle import tier_mode_from_user_value
    from daecore.memory.store import MemoryStoreLockTimeout

    resolved = tier_mode_from_user_value(args.mode)
    assert resolved is not None  # argparse owns the closed choices
    store = _pkg._memory_store(args)
    reference, refusal = _resolved_owned_reference(
        store, args.id, operation='a tier change',
        command=f'daecore memory tier <reference> {args.mode}',
    )
    if refusal is not None:
        return refusal
    try:
        record = store.set_tier_mode(reference, resolved)
    except KeyboardInterrupt:
        term.aborted(
            'the tier change may have completed; inspect the record before retry',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(exc, f'daecore memory tier {args.id} {args.mode}')
    except ValueError as exc:
        return _render_write_refused(
            exc, f'daecore memory tier {args.id} {args.mode}',
        )
    except OSError as exc:
        return _render_store_io_failure(
            exc, f'daecore memory tier {args.id} {args.mode}',
        )
    if args.format == 'json':
        data.emit_json(_record_json(record))
    else:
        term.summary(
            f'{abbreviate(record.id)}: {_lifecycle_label(record)} '
            '(tier changes never revive a dormant revision)',
            stream=sys.stdout,
        )
    return exit_codes.OK


def cmd_memory_revive(args):
    """Revive one owned memory revision, resetting its attention deadline.

    Revival does not change the tier, and it is not required to FIND a
    memory: dormant owned memory is always reactively searchable.
    """
    import daecore.cli.memory_commands as _pkg
    from daecore.memory.store import MemoryStoreLockTimeout

    store = _pkg._memory_store(args)
    reference, refusal = _resolved_owned_reference(
        store, args.id, operation='a revival',
        command='daecore memory revive <reference>',
    )
    if refusal is not None:
        return refusal
    try:
        record = store.revive(reference)
    except KeyboardInterrupt:
        term.aborted(
            'the revival may have completed; inspect the record before retry',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(exc, f'daecore memory revive {args.id}')
    except ValueError as exc:
        return _render_write_refused(exc, f'daecore memory revive {args.id}')
    except OSError as exc:
        return _render_store_io_failure(exc, f'daecore memory revive {args.id}')
    if args.format == 'json':
        data.emit_json(_record_json(record))
    else:
        term.summary(
            f'{abbreviate(record.id)}: {_lifecycle_label(record)} (tier unchanged)',
            stream=sys.stdout,
        )
    return exit_codes.OK


def cmd_memory_erase_query(args):
    """Erase one retained delivered-query occurrence and all its links.

    Operator-only and deliberately absent from the agent tool surface: this
    destroys evidence, and an agent must never be able to remove the record
    of what it was shown. Lifecycle credit already earned from that delivery
    stands — the typed event is the lifecycle record, and un-earning a past
    delivery would make the derivation depend on erased history.
    """
    import daecore.cli.memory_commands as _pkg
    from daecore.memory.store import MemoryStoreLockTimeout

    store = _pkg._memory_store(args)
    occurrence_id = args.occurrence_id
    occurrence = store.delivered_query(occurrence_id)
    if occurrence is None:
        term.step(
            'fail',
            'no retained delivered query with that id',
            detail=occurrence_id,
            stream=sys.stderr,
        )
        return exit_codes.FAILED
    links = occurrence.get('links') or []
    if not args.yes:
        term.step(
            'warn',
            'erasing removes the query text and all its result links',
            detail=(
                f"{occurrence_id}: {len(links)} link(s); "
                f"created {occurrence.get('created_at')}"
            ),
            stream=sys.stdout,
        )
        term.summary(
            f're-run with --yes to erase: '
            f'daecore memory erase-query {occurrence_id} --yes',
            stream=sys.stdout,
        )
        return exit_codes.OK
    try:
        erased = store.erase_delivered_query(occurrence_id)
    except KeyboardInterrupt:
        term.aborted(
            'the erasure may have completed; re-run to confirm',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(
            exc, f'daecore memory erase-query {occurrence_id} --yes',
        )
    except OSError as exc:
        return _render_store_io_failure(
            exc, f'daecore memory erase-query {occurrence_id} --yes',
        )
    if args.format == 'json':
        data.emit_json({
            'occurrence_id': occurrence_id,
            'erased': bool(erased),
            'links_removed': len(links),
        })
    else:
        term.summary(
            f'erased {occurrence_id} and {len(links)} result link(s); '
            'lifecycle credit already earned is unchanged',
            stream=sys.stdout,
        )
    return exit_codes.OK


def cmd_memory_sync_native(args):
    """Synchronize consented Claude/Codex native-memory files."""
    import daecore.cli.memory_commands as _pkg
    from daecore.memory.native_import import sync_native_memory_sources
    from daecore.memory.store import MemoryStoreLockTimeout

    config = _pkg._load_config(args)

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
    import daecore.cli.memory_commands as _pkg
    from daecore.memory.correction import CorrectionError, revert_correction
    from daecore.memory.store import MemoryStoreLockTimeout

    try:
        result = revert_correction(
            _pkg._memory_store(args),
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
