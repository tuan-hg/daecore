"""CLI wrapper for `daecore store rekey` (content-only memory-id rekey)."""
from __future__ import annotations

import argparse
import sys
import uuid

from daecore import term
from daecore.cli import exit_codes


def cmd_migrate_content_rekey(args: argparse.Namespace) -> int:
    """Handler for `daecore store rekey [--apply]`.

    Re-keys the store onto the content-only `memory_id`: same-content records
    written under different scopes/workspaces collapse onto one corroborated
    survivor. Dry run by default (census only); --apply folds + remaps under the
    store lock. Idempotent. Takes a backend-aware pre-apply backup. After
    --apply the operator MUST reproject the corpus index (record ids feed corpus
    chunk ids) via `daecore refresh`.
    """
    from daecore.cli.common import _load_config

    config = _load_config(args)
    if not args.apply:
        return _run_content_rekey(args, config=config)

    from daecore.daemon.maintenance.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.manifest import MaintenancePhase
    from daecore.operations.runtime import domain_operation_scope

    operation_type = 'daecore.cli.store.rekey.apply'
    journal_id = uuid.uuid4().hex
    try:
        with domain_operation_scope(operation_type) as operation:
            fence = enter_offline_maintenance(
                config,
                operation_context=operation,
                operation_journal_kind='content-id-rekey-v1',
                operation_journal_id=journal_id,
            )
            with fence:
                try:
                    rc, result = _run_content_rekey(
                        args,
                        config=config,
                        fence=fence,
                        return_result=True,
                    )
                except BaseException as exc:
                    if fence.manifest.phase in {
                        MaintenancePhase.FENCED,
                        MaintenancePhase.ROLLBACK,
                    }:
                        fence.verify_frozen_and_reopen(evidence={
                            'schema_version': 1,
                            'operation_type': operation_type,
                            'journal_id': journal_id,
                            'outcome': (
                                'preflight-refused'
                                if fence.manifest.phase is MaintenancePhase.FENCED
                                else 'rolled-back'
                            ),
                            'error_type': type(exc).__name__,
                        })
                    raise
                fence.verify_current_and_reopen(evidence={
                    'schema_version': 1,
                    'operation_type': operation_type,
                    'journal_id': journal_id,
                    'outcome': 'content-ids-rekeyed',
                    'merge_groups': int(result['merge_groups']),
                    'records_removed': int(result['records_removed']),
                    'records_rekeyed': int(result['records_rekeyed']),
                })
                return rc
    except Exception as exc:  # noqa: BLE001 -- CLI boundary
        term.step(
            'fail',
            'content rekey refused',
            detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore status', stream=sys.stderr)
        return exit_codes.FAILED


def _run_content_rekey(
    args: argparse.Namespace,
    *,
    config,
    fence=None,
    return_result: bool = False,
):
    from daecore.memory import MemoryStore
    from daecore.memory.migrations.content_migration import backup_store
    from daecore.memory.migrations.content_rekey import content_rekey

    store = MemoryStore(config)
    with term.lifecycle('daecore store rekey', stream=sys.stdout) as flow:
        flow.stage(
            'resolved',
            'Resolved content-id migration',
            detail='apply' if args.apply else 'dry-run',
        )
        if args.apply:
            flow.stage(
                'apply',
                'Create recovery backup',
                detail='before content rekey mutation',
            )
            backups = backup_store(
                store,
                store.memory_dir / 'backups' / 'content-rekey',
            )
            term.step(
                'ok',
                'memory-store backup',
                detail=(
                    f'{len(backups)} file(s): '
                    + '; '.join(str(path) for path in backups)
                ),
                persistent=True,
                stream=sys.stdout,
            )
            if fence is not None:
                fence.mark_cutover()
                from daecore.operations.contract import Authority, Effect

                fence.operation_context.require(
                    Authority.CANONICAL_STORE,
                    Effect.REPLACE,
                )
                fence.operation_context.require(
                    Authority.RECOVERY_ARTIFACT,
                    Effect.MUTATE,
                )
        result = content_rekey(store, apply=args.apply)
        mode = 'applied' if result['applied'] else 'dry-run'
        flow.stage(
            'apply' if result['applied'] else 'verify',
            f'Content rekey {mode}',
            detail=(
                f"merge_groups={result['merge_groups']}; "
                f"records_removed={result['records_removed']}; "
                f"records_rekeyed={result['records_rekeyed']}"
            ),
        )
        manual_review = result.get('manual_review') or []
        if manual_review:
            term.step(
                'warn',
                f'{len(manual_review)} merge group(s) require review',
                detail='mixed live/dead groups use the most-restrictive state',
                stream=sys.stdout,
            )
            for review in manual_review:
                term.step(
                    'info',
                    f"survivor {review['survivor_id']}",
                    detail=(
                        f"state={review['final_state']}; "
                        f"lifecycle={review['final_lifecycle_state']}; "
                        f"members={[m['id'] for m in review['members']]}"
                    ),
                    persistent=True,
                    stream=sys.stdout,
                )
        # A pure-rekey changes ids too (singletons move off their stale legacy id),
        # so reproject whenever ANY record was merged OR re-keyed.
        if result['applied'] and (
            result['merge_groups'] or result['records_rekeyed']
        ):
            term.step(
                'warn',
                'corpus projection is stale',
                detail='record ids changed',
                stream=sys.stdout,
            )
            term.fix_hint('daecore refresh', stream=sys.stdout)
        flow.finish(
            'complete',
            detail=(
                f"content ids reconciled; removed={result['records_removed']}; "
                f"rekeyed={result['records_rekeyed']}"
                if result['applied']
                else 'preview only; no changes applied'
            ),
        )
    if return_result:
        return exit_codes.OK, result
    return exit_codes.OK


__all__ = ['cmd_migrate_content_rekey']
