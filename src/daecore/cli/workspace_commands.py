"""Workspace removal leaves memory ownership and source files alone."""
from __future__ import annotations

import sys
from contextlib import ExitStack

from daecore import term
from daecore.cli import exit_codes, machine

UNREGISTER_SCHEMA_VERSION = 1


def cmd_unregister(args) -> int:
    from daecore.retrieval.workspace_withdrawal import finish_removal
    from daecore.storage.index_generations import GenerationLeaseHeldError
    from daecore.workspace.availability import RemovalDeferred, cancel_removal
    from daecore.workspace.config_transaction import recover_config_transaction
    from daecore.workspace.reattach import recover_reattach
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import display_label, resolve_selector

    as_json = bool(getattr(args, 'json', False))
    entry = None
    try:
        for recovery in (recover_config_transaction(), recover_reattach()):
            if recovery.status == 'corrupt':
                raise ValueError(f'configuration recovery is required: {recovery.detail}')
        registry = load_registry()
        entry = resolve_selector(registry, args.workspace)
        label = display_label(entry, registry)
        if getattr(args, 'cancel', False):
            result = {'workspace_id': entry.workspace_id, 'cancellation_applied': cancel_removal(entry)}
        else:
            from daecore.cli.approval import approve_binary
            from daecore.retrieval.rebuild import wait_for_manual_build
            from daecore.storage.index_generations import manual_build_priority

            decision = None
            with ExitStack() as priority:
                def approve(count):
                    nonlocal decision
                    if decision is None:
                        term.panel('workspace removal', [
                            ('workspace', label), ('root', entry.root_path), ('corpus chunks', str(count)),
                            ('retained', 'memories, memory provenance, and source files'),
                        ], stream=sys.stderr)
                        decision = approve_binary(prompt=f'Unregister {label} and remove its corpus?',
                                                  assume_yes=bool(getattr(args, 'yes', False)),
                                                  dry_run=False, stream=sys.stderr)
                        if decision.approved:
                            priority.enter_context(manual_build_priority('workspace removal'))
                    return decision.approved

                result = wait_for_manual_build(lambda: finish_removal(entry, approve=approve))
            if result.get('cancelled'):
                detail = decision.detail or 'workspace removal was not approved'
                if as_json:
                    machine.emit_error(detail, schema_version=UNREGISTER_SCHEMA_VERSION,
                                       command='unregister', cancelled=True, pending=False)
                else:
                    term.step('skip', 'workspace removal not approved', detail=detail, stream=sys.stderr)
                return exit_codes.FAILED
    except Exception as exc:  # noqa: BLE001 untriaged - CLI boundary: report failure without losing a durable retry intent.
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
            machine.emit_success(payload, schema_version=UNREGISTER_SCHEMA_VERSION)
        else:
            machine.emit_error(payload.pop('error'), schema_version=UNREGISTER_SCHEMA_VERSION, **payload)
    elif result['ok']:
        if getattr(args, 'cancel', False):
            term.step('ok', f'Removal cancelled for {label}' if result['cancellation_applied'] else 'No removal was pending',
                      detail='corpus stays unavailable until a successful refresh' if result['cancellation_applied'] else None)
        else:
            term.step('ok', f'Unregistered {label}',
                      detail=f"{result['removed_chunks']} corpus chunks removed; memories and source files retained")
    else:
        term.step('warn' if result['pending'] else 'fail', 'Workspace removal incomplete',
                  detail=result['error'], stream=sys.stderr)
    return code
