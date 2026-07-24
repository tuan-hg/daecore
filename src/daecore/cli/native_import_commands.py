"""Operator inventory and detach controls for native-memory imports."""

from __future__ import annotations

import sys

from daecore import term
from daecore.cli import data, exit_codes
from daecore.cli.approval import approve_binary
from daecore.cli.common import _load_config
from daecore.memory.native_import import (
    NativeDetachPlan,
    detach_native_import_family,
    list_native_import_families,
    plan_native_import_detach,
)


def _family_payload(family) -> dict[str, object]:
    return {
        'family': family.family,
        'kind': family.kind,
        'record_count': family.record_count,
        'source_paths': list(family.source_paths),
        'last_sync_at': family.last_sync_at,
        'consent_enabled': family.consent_enabled,
        'transient_unavailable_records': family.transient_unavailable_records,
    }


def _plan_payload(plan: NativeDetachPlan) -> dict[str, object]:
    return {
        'family': plan.family,
        'record_count': len(plan.record_ids),
        'record_ids': list(plan.record_ids),
        'source_paths': list(plan.source_paths),
        'consent_enabled': plan.consent_enabled,
    }


def _render_failure(args, label: str, detail: str) -> None:
    if args.format == 'json':
        data.emit_json({'ok': False, 'error': detail, 'operation': label})
        return
    term.step('fail', label, detail=detail, stream=sys.stderr)


def cmd_store_import_list(args) -> int:
    config = _load_config(args)
    try:
        families = list_native_import_families(config)
    except (OSError, RuntimeError, ValueError) as exc:
        _render_failure(args, 'native import inventory failed', str(exc))
        return exit_codes.FAILED
    if args.format == 'json':
        data.emit_json({'families': [_family_payload(family) for family in families]})
        return exit_codes.OK
    if not families:
        term.summary('no native import families', ok=True, stream=sys.stdout)
        return exit_codes.OK
    term.header('daecore store import list', stream=sys.stdout)
    for family in families:
        state = 'consented' if family.consent_enabled else 'detached'
        availability = (
            f'; unavailable={family.transient_unavailable_records}'
            if family.transient_unavailable_records
            else ''
        )
        term.step(
            'info',
            family.family,
            detail=(
                f'{family.record_count} record(s); {state}; '
                f'last_sync={family.last_sync_at or "never"}{availability}'
            ),
            stream=sys.stdout,
        )
        for source_path in family.source_paths:
            term.step('info', 'source', detail=source_path, stream=sys.stdout)
    return exit_codes.OK


def cmd_store_import_detach(args) -> int:
    config = _load_config(args)
    try:
        plan = plan_native_import_detach(config, args.family)
    except (OSError, RuntimeError, ValueError) as exc:
        _render_failure(args, 'cannot resolve import family', str(exc))
        return exit_codes.FAILED
    payload = _plan_payload(plan)
    if args.format == 'json' and args.dry_run:
        data.emit_json({'dry_run': True, 'plan': payload})
        return exit_codes.OK
    if args.format != 'json':
        term.header('daecore store import detach', 'dry-run' if args.dry_run else None)
        term.step(
            'info',
            plan.family,
            detail=f'{len(plan.record_ids)} record(s); consent will be revoked',
            stream=sys.stdout,
        )
        for source_path in plan.source_paths:
            term.step('info', 'source', detail=source_path, stream=sys.stdout)
    decision = approve_binary(
        prompt=(
            f'Detach {plan.family} and delete {len(plan.record_ids)} imported record(s)?'
        ),
        assume_yes=bool(args.yes),
        dry_run=bool(args.dry_run),
        stream=sys.stderr,
    )
    if args.dry_run:
        # The json + dry-run combination already emitted and returned above.
        term.summary('dry-run only; no consent or records changed', ok=True)
        return exit_codes.OK
    if not decision.approved:
        _render_failure(args, 'detach not approved', decision.detail)
        return decision.exit_code
    try:
        deleted = detach_native_import_family(config, plan)
    except (OSError, RuntimeError, ValueError) as exc:
        _render_failure(args, 'detach failed', str(exc))
        return exit_codes.FAILED
    if args.format == 'json':
        data.emit_json({'dry_run': False, 'plan': payload, 'records_deleted': deleted})
    else:
        term.summary(
            f'detached {plan.family}; deleted {deleted} imported record(s)',
            ok=True,
            stream=sys.stdout,
        )
    return exit_codes.OK


__all__ = ['cmd_store_import_detach', 'cmd_store_import_list']
