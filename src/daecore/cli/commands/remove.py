"""Workspace removal leaves memory ownership and source files alone."""
from __future__ import annotations

import sys
from contextlib import ExitStack

from daecore import exit_codes, term
from daecore.cli import machine

REMOVE_SCHEMA_VERSION = 2


def cmd_remove(args) -> int:
    from daecore.retrieval.workspace_withdrawal import finish_removal, plan_removal
    from daecore.storage.index.generations import GenerationLeaseHeldError
    from daecore.workspace.availability import RemovalDeferred, cancel_removal
    from daecore.workspace.recovery import (
        recover_workspace_configuration,
        require_settled_configuration,
    )
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import display_label, resolve_selector

    as_json = bool(getattr(args, 'json', False))
    dry_run = bool(getattr(args, 'dry_run', False))
    if dry_run and getattr(args, 'yes', False):
        message = '--dry-run cannot approve removal; omit --yes'
        if as_json:
            machine.emit_error(message, schema_version=REMOVE_SCHEMA_VERSION)
        else:
            term.step('fail', message, stream=sys.stderr)
        return exit_codes.USAGE
    entry = None
    try:
        if dry_run:
            require_settled_configuration()
        else:
            recover_workspace_configuration()
        registry = load_registry()
        entry = resolve_selector(registry, args.workspace)
        label = display_label(entry, registry)
        if getattr(args, 'cancel', False):
            if dry_run:
                result = {'workspace_id': entry.workspace_id, 'action': 'preview', 'change': 'cancel_removal',
                          'pending': entry.availability == 'removing', 'cancellation_applied': False}
            else:
                result = {'workspace_id': entry.workspace_id, 'cancellation_applied': cancel_removal(entry)}
        else:
            from daecore.approval import approve_binary
            from daecore.retrieval.rebuild import wait_for_manual_build
            from daecore.storage.index.generations import manual_build_priority

            plan = plan_removal(entry)
            if dry_run:
                result = {'workspace_id': entry.workspace_id, 'action': 'preview', 'change': 'remove',
                          'chunk_count': plan.inventory.chunk_count, 'document_count': len(plan.inventory.documents),
                          'documents': list(plan.inventory.documents), 'pending': entry.availability == 'removing',
                          'can_cancel': entry.availability == 'removing', 'original_files_untouched': True}
                if as_json:
                    machine.emit_success({'command': 'unregister', 'workspace': label, 'memories_retained': True,
                                          **result}, schema_version=REMOVE_SCHEMA_VERSION)
                else:
                    _render_plan(plan, label)
                    term.summary('Preview only; nothing removed.', stream=sys.stdout)
                return exit_codes.OK
            decision = None
            with ExitStack() as priority:
                def approve(count):
                    nonlocal decision
                    if decision is None:
                        _render_plan(plan, label)
                        decision = approve_binary(prompt=f'Remove {label} and its indexed file content from Daecore?',
                                                  assume_yes=bool(getattr(args, 'yes', False)),
                                                  dry_run=False, stream=sys.stderr)
                        if decision.approved:
                            priority.enter_context(manual_build_priority('workspace removal'))
                    return decision.approved

                result = wait_for_manual_build(lambda: finish_removal(entry, approve=approve, plan=plan))
            if result.get('cancelled'):
                detail = decision.detail or 'workspace removal was not approved'
                if as_json:
                    machine.emit_error(detail, schema_version=REMOVE_SCHEMA_VERSION,
                                       command='unregister', cancelled=True, pending=False)
                else:
                    term.step('skip', 'workspace removal not approved', detail=detail, stream=sys.stderr)
                return exit_codes.FAILED
    except Exception as exc:  # noqa: BLE001 - report failure without losing durable retry intent
        try:
            current = load_registry().get(entry.workspace_id) if entry is not None else None
            pending = current is not None and current.availability == 'removing'
        except (OSError, ValueError):
            pending = None
        result = {'ok': False, 'pending': pending, 'error': str(exc)}
        code = exit_codes.PARTIAL if pending or isinstance(exc, GenerationLeaseHeldError | RemovalDeferred) else exit_codes.FAILED
    else:
        result = {'ok': True,
                  'workspace': label, 'memories_retained': True, **result}
        code = exit_codes.OK
    if as_json:
        payload = {'command': 'unregister', **result}
        if payload.pop('ok'):
            machine.emit_success(payload, schema_version=REMOVE_SCHEMA_VERSION)
        else:
            machine.emit_error(payload.pop('error'), schema_version=REMOVE_SCHEMA_VERSION, **payload)
    elif result['ok']:
        if dry_run:
            term.step('info', 'Pending removal would be cancelled' if result['pending'] else 'No removal is pending')
            term.summary('Preview only; nothing changed.')
        elif getattr(args, 'cancel', False):
            term.step('ok', f'Removal cancelled for {label}' if result['cancellation_applied'] else 'No removal was pending',
                      detail='corpus stays unavailable until a successful refresh' if result['cancellation_applied'] else None)
        else:
            term.paragraph('Saved memories kept; original files untouched', indent=2)
            count = result['removed_chunks']
            term.summary(f"{label} removed: {count:,} file chunk{'' if count == 1 else 's'} removed from Daecore")
    else:
        term.step('warn' if result['pending'] else 'fail', 'Workspace removal incomplete',
                  detail=result['error'], stream=sys.stderr)
    return code


def _render_plan(plan, label: str) -> None:
    chunks, documents = plan.inventory.chunk_count, len(plan.inventory.documents)
    term.panel('workspace removal', [
        ('workspace', label), ('root', plan.entry.root_path),
        ('remove from Daecore', f'{chunks:,} file chunk{"" if chunks == 1 else "s"} {term.glyph("·", sys.stderr)} '
                               f'{documents:,} document{"" if documents == 1 else "s"}'),
        ('saved memories', 'kept with their provenance'),
        ('original files', 'untouched on disk'),
        ('removal pending', 'yes; can be cancelled before publication' if plan.entry.availability == 'removing' else 'no'),
    ], stream=sys.stderr)
