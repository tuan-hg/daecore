"""Generated-memory verbs: maintain, remember, recall surfaces, lifecycle, and
correction revert."""
from __future__ import annotations

import sys

from daecore import term
from daecore.cli import data, exit_codes, machine
from daecore.cli.memory_commands.common import (
    _record_json,
    _registered_workspace_for,
    _render_store_busy,
    _render_store_io_failure,
    _render_store_preview_io_failure,
    _render_write_refused,
)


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
                detail=(
                    f'{workspace.display_name} is excluded from maintenance writes'
                ),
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
            explicit_config = getattr(args, 'config', None)
            if explicit_config:
                import dataclasses

                config = dataclasses.replace(config, repo_root=workspace_root)
            else:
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
    """Write or reinforce a generated Daecore memory record."""
    import daecore.cli.memory_commands as _pkg
    from daecore.memory import MemoryStoreLockTimeout, MemoryTier

    try:
        store = _pkg._memory_store(args)
        record = store.remember(
            args.content,
            tier=MemoryTier(args.tier),
            producer_kind='agent_write',
            producer_id=args.source,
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
        term.header('Saved memory', stream=sys.stdout)
        term.summary(
            f"remembered {record.id} [{record.tier.value}] strength={record.strength:.3f}",
            stream=sys.stdout,
        )
    return exit_codes.OK


def cmd_memory_search(args):
    """Search generated Daecore memory records."""
    import daecore.cli.memory_commands as _pkg
    from daecore.memory import MemoryTier, search_memory

    store = _pkg._memory_store(args)
    tier = MemoryTier(args.tier) if args.tier else None
    hits = search_memory(
        store,
        args.query,
        tier=tier,
        limit=args.limit,
        include_dormant=bool(getattr(args, 'include_dormant', False)),
    )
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
        for hit in hits:
            lines.extend([
                f"[{hit.score:.3f}] {hit.record.id} "
                f"({hit.record.tier.value}, {hit.record.attention.value})",
                f"  {hit.record.content}",
                f"  reasons: {', '.join(hit.reasons)}",
            ])
        data.emit('\n'.join(lines))
    return exit_codes.OK


def cmd_brief(args):
    """Build a read-only agent-facing memory brief."""
    import daecore.cli.memory_commands as _pkg
    from daecore.memory import MemoryStoreLockTimeout, search_memory

    try:
        store = _pkg._memory_store(args)
        hits = search_memory(
            store,
            args.query,
            limit=args.limit,
            include_dormant=bool(getattr(args, 'include_dormant', False)),
        )
    except MemoryStoreLockTimeout as exc:
        term.step('fail', 'memory store busy', detail=str(exc), stream=sys.stderr)
        term.fix_hint(f'daecore brief {args.query}', stream=sys.stderr)
        return exit_codes.FAILED
    except KeyboardInterrupt:
        term.aborted('brief interrupted before rendering', stream=sys.stderr)
        return exit_codes.INTERRUPTED
    except OSError as exc:
        # brief is read-only: an I/O failure here never leaves partial writes.
        term.step(
            'fail',
            'memory store I/O failed',
            detail=f'{exc}; brief is read-only — no state changed',
            stream=sys.stderr,
        )
        term.fix_hint(f'daecore brief {args.query}', stream=sys.stderr)
        return exit_codes.FAILED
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
    else:
        lines = [f"# Daecore memory brief: {args.query}", ""]
        if not hits:
            lines.append('No generated memory matched.')
        for hit in hits:
            lines.extend([
                f"## {hit.record.id}",
                f"- tier: `{hit.record.tier.value}`",
                f"- score: `{hit.score:.3f}`",
                f"- strength: `{hit.record.strength:.3f}`",
                f"- reasons: `{', '.join(hit.reasons)}`",
                "",
                hit.record.content,
                "",
            ])
        data.emit('\n'.join(lines))
    return exit_codes.OK


def cmd_memory_activate(args):
    """Reinforce or weaken one generated memory record."""
    import daecore.cli.memory_commands as _pkg
    from daecore.memory import MemoryEventType, MemoryStoreLockTimeout

    try:
        record = _pkg._memory_store(args).activate(
            args.id,
            MemoryEventType(args.event),
            reason=args.reason,
            coactivated_ids=args.coactivate or [],
            operator_attributed=True,
        )
    except KeyError:
        term.step(
            'fail', 'memory record not found', detail=args.id, stream=sys.stderr,
        )
        term.fix_hint('daecore memory search <query>', stream=sys.stderr)
        term.step(
            'info', 'create a record', detail='daecore remember <content>',
            stream=sys.stderr,
        )
        return exit_codes.FAILED
    except KeyboardInterrupt:
        term.aborted(
            'completed activation may remain; inspect the record before retry',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(exc, f'daecore memory activate {args.id}')
    except OSError as exc:
        return _render_store_io_failure(
            exc, f'daecore memory activate {args.id}',
        )
    data.emit_json(record.to_dict())
    return exit_codes.OK


def cmd_memory_decay(args):
    """Apply or preview adaptive memory decay."""
    import daecore.cli.memory_commands as _pkg
    from daecore.memory import MemoryStoreLockTimeout, apply_decay

    try:
        report = apply_decay(_pkg._memory_store(args), apply=args.apply)
    except KeyboardInterrupt:
        term.aborted(
            'completed attention changes may remain; preview decay before retry',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(exc, 'daecore memory decay --apply')
    except OSError as exc:
        if args.apply:
            return _render_store_io_failure(exc, 'daecore memory decay --apply')
        return _render_store_preview_io_failure(exc, 'daecore memory decay')
    data.emit_json(report)
    return exit_codes.OK


def cmd_memory_synthesize(args):
    """Create coactivation synthesis candidates from repeated memory use."""
    import daecore.cli.memory_commands as _pkg
    from daecore.memory import MemoryStoreLockTimeout, synthesize_coactivations

    try:
        records = synthesize_coactivations(
            _pkg._memory_store(args),
            threshold=args.threshold,
            apply=args.apply,
        )
    except KeyboardInterrupt:
        term.aborted(
            'completed synthesis candidate may remain; preview synthesis before retry',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(exc, 'daecore memory synthesize --apply')
    except OSError as exc:
        if args.apply:
            return _render_store_io_failure(
                exc, 'daecore memory synthesize --apply',
            )
        return _render_store_preview_io_failure(
            exc, f'daecore memory synthesize --threshold {args.threshold}',
        )
    payload = [
        r.to_dict() if hasattr(r, 'to_dict') else r
        for r in records
    ]
    data.emit_json(payload)
    return exit_codes.OK


def cmd_memory_budget(args):
    """Report generated-memory working caps, bytes, and dormancy candidates."""
    import daecore.cli.memory_commands as _pkg
    from daecore.memory import memory_budget_report

    report = memory_budget_report(_pkg._memory_store(args))
    if args.format == 'json':
        data.emit_json(report)
        return exit_codes.OK
    lines = [
        '# Memory budget',
        f"- total_records: {report['total_records']}",
        f"- working_records: {report['working_records']}",
        f"- total_edges: {report['total_edges']}",
        f"- total_bytes: {report['total_bytes']}",
    ]
    for tier, detail in report['tiers'].items():
        lines.append(
            f"- {tier}: working={detail['working_count']}/{detail['working_cap']} "
            f"over={detail['over_working_cap']} "
            f"(evictable={detail['evictable_over_working_cap']} "
            f"protected={detail['protected_over_working_cap']}) "
            f"bytes={detail['bytes']}"
        )
    data.emit('\n'.join(lines))
    return exit_codes.OK


def cmd_memory_graph(args):
    """Report durable generated-memory coactivation edges and clusters."""
    import daecore.cli.memory_commands as _pkg
    from daecore.memory import memory_graph_report

    report = memory_graph_report(_pkg._memory_store(args))
    if args.format == 'json':
        data.emit_json(report)
        return exit_codes.OK
    lines = ['# Memory graph', f"- edge_count: {report['edge_count']}"]
    if not report['clusters']:
        lines.append('- No coactivation clusters found.')
    for cluster in report['clusters']:
        lines.append(
            f"- cluster size={cluster['size']} records={', '.join(cluster['record_ids'])}"
        )
    data.emit('\n'.join(lines))
    return exit_codes.OK


def cmd_memory_clear_flag(args):
    """Clear a false-positive content-safety scanner flag on one record.

    Operator-only, one record at a time -- no bulk ``--all``: an override of
    a safety gate should never be a blanket sweep. The store's atomic
    predicate-patch performs the mutation and appends the RESTAMPED audit
    event in one locked call. A record that does not exist and a record that
    exists but was never flagged are indistinguishable from the match
    predicate's zero-match result, so both report the same designed failure.
    """
    import daecore.cli.memory_commands as _pkg
    from daecore.memory import MemoryStoreLockTimeout
    from daecore.memory.schema import MemoryEventType, utc_now

    try:
        store = _pkg._memory_store(args)
        result = store.patch_matching_under_lock(
            match=lambda r: r.id == args.memory_id and (
                getattr(r, 'metadata', None) or {}
            ).get('scanner_flagged') is True,
            patch=lambda r: (
                r.metadata.pop('scanner_flagged', None),
                r.metadata.pop('scanner_matched_patterns', None),
            ),
            apply=True,
            event_type=MemoryEventType.RESTAMPED,
            reason='operator cleared scanner flag',
            now=utc_now(),
        )
    except KeyboardInterrupt:
        term.aborted(
            'completed flag-clear may remain; inspect the record before retry',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(exc, f'daecore memory clear-flag {args.memory_id}')
    except OSError as exc:
        return _render_store_io_failure(
            exc, f'daecore memory clear-flag {args.memory_id}',
        )

    if result['matched'] == 0:
        if args.json:
            machine.emit_error(
                'memory record not found or not flagged',
                schema_version=1,
                memory_id=args.memory_id,
            )
        else:
            term.step(
                'fail', 'memory record not found or not flagged',
                detail=args.memory_id, stream=sys.stderr,
            )
            term.fix_hint('daecore memory map --flagged', stream=sys.stderr)
        return exit_codes.FAILED

    if args.json:
        machine.emit_success(
            {'memory_id': args.memory_id, 'cleared': True}, schema_version=1,
        )
    else:
        term.header('Scanner flag cleared', stream=sys.stdout)
        term.step(
            'info', 'record already visible to direct-read surfaces',
            detail='daecore refresh --all also restores index-backed recall',
            stream=sys.stdout,
        )
        term.summary(f'cleared scanner flag on {args.memory_id}', stream=sys.stdout)
    return exit_codes.OK


def cmd_memory_compact(args):
    """Plan or apply safe generated-memory compaction."""
    import daecore.cli.memory_commands as _pkg
    from daecore.memory import MemoryStoreLockTimeout, memory_compaction_plan

    try:
        plan = memory_compaction_plan(_pkg._memory_store(args), apply=args.apply)
    except KeyboardInterrupt:
        term.aborted(
            'completed dormancy changes may remain; preview compaction before retry',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(exc, 'daecore memory compact --apply')
    except OSError as exc:
        if args.apply:
            return _render_store_io_failure(exc, 'daecore memory compact --apply')
        return _render_store_preview_io_failure(
            exc, f'daecore memory compact --format {args.format}',
        )
    if args.format == 'json':
        data.emit_json(plan)
        return exit_codes.OK
    data.emit('\n'.join([
        '# Memory compaction',
        f"- applied: {plan['applied']}",
        f"- synthesis_candidates: {len(plan['synthesis_candidates'])}",
        f"- dormancy_candidates: {len(plan['dormancy_candidates'])}",
        f"- dormant_ids: {len(plan['dormant_ids'])}",
    ]))
    return exit_codes.OK


def cmd_memory_sync_native(args):
    """Synchronize consented Claude/Codex native-memory files."""
    import daecore.cli.memory_commands as _pkg
    from daecore.memory import MemoryStoreLockTimeout
    from daecore.memory.native_import import sync_native_memory_sources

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
            'scanner_flagged': report.scanner_flagged,
            'scanner_unavailable': report.scanner_unavailable,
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
            'Synchronize native memory',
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
        if report.scanner_flagged or report.scanner_unavailable:
            scanner_detail = (
                f"{report.scanner_flagged} flagged, "
                f"{report.scanner_unavailable} admitted unscanned"
            )
            term.step('warn', 'scanner', detail=scanner_detail, stream=sys.stdout)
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


def cmd_memory(args):
    return args.memory_func(args)


def cmd_correction_revert(args):
    """Undo a supersession at any time — operator parity for
    the agent-facing revert_correction MCP tool. Restores the target from
    its revert snapshot; cycles back an authored replacement. Idempotent."""
    import daecore.cli.memory_commands as _pkg
    from daecore.memory import MemoryStoreLockTimeout
    from daecore.memory.correction import CorrectionError, revert_correction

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
