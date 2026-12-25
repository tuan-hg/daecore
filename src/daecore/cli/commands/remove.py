"""Workspace removal leaves memory ownership and source files alone."""
from __future__ import annotations

import sys
from contextlib import ExitStack, nullcontext
from functools import partial
from pathlib import Path

from daecore import exit_codes, term
from daecore.cli import machine


def cmd_remove(args) -> int:
    from daecore.retrieval.workspace_withdrawal import (
        find_leftover,
        finish_leftover_removal,
        finish_removal,
        plan_removal,
    )
    from daecore.storage.index.generations.lease import GenerationLeaseHeldError
    from daecore.workspace.availability import RemovalDeferred, cancel_removal
    from daecore.workspace.recovery import (
        recover_workspace_configuration,
        require_settled_configuration,
    )
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import (
        AmbiguousWorkspaceError,
        WorkspaceSelectorError,
        display_label,
        resolve_selector,
    )

    as_json = bool(getattr(args, 'json', False))
    dry_run = bool(getattr(args, 'dry_run', False))
    cancel = bool(getattr(args, 'cancel', False))
    if dry_run and getattr(args, 'yes', False):
        message = '--dry-run cannot approve removal; omit --yes'
        if as_json:
            machine.emit_error(message)
        else:
            term.step('fail', message, stream=sys.stderr)
        return exit_codes.USAGE
    title = (f'Previewing {"cancellation of " if cancel else ""}removal of {args.workspace}' if dry_run
             else f'Cancelling removal of {args.workspace}' if cancel else f'Removing {args.workspace}')
    # Human output is one flow; --json keeps stdout for its one envelope.
    out = sys.stderr if as_json else sys.stdout
    with nullcontext() if as_json else term.lifecycle(title, stream=out) as flow:
        entry = None
        try:
            if dry_run:
                require_settled_configuration()
            else:
                recover_workspace_configuration()
            registry = load_registry()
            leftover = None
            try:
                entry = resolve_selector(registry, args.workspace)
                label = display_label(entry, registry)
            except AmbiguousWorkspaceError:
                raise
            except WorkspaceSelectorError:
                with term.loading('Looking for what is left of it', flow=flow):
                    leftover = find_leftover(registry, args.workspace)
                if leftover is None:
                    raise
                entry, label = leftover.entry, leftover.label
            if cancel:
                if dry_run:
                    result = {'workspace_id': entry.workspace_id, 'action': 'preview', 'change': 'cancel_removal',
                              'pending': entry.availability == 'removing', 'cancellation_applied': False}
                else:
                    result = {'workspace_id': entry.workspace_id, 'cancellation_applied': cancel_removal(entry)}
            else:
                from daecore.approval import approve_binary
                from daecore.retrieval.rebuild import wait_for_manual_build
                from daecore.storage.index.generations.build_priority import manual_build_priority

                if leftover is not None:
                    plan, finish = leftover, partial(finish_leftover_removal, leftover)
                else:
                    with term.loading('Reading what the index holds of it', flow=flow):
                        plan = plan_removal(entry)
                    finish = partial(finish_removal, entry, plan=plan)
                if dry_run:
                    result = {'workspace_id': entry.workspace_id, 'action': 'preview', 'change': 'remove',
                              'chunk_count': plan.inventory.chunk_count,
                              'document_count': len(plan.inventory.documents),
                              'documents': list(plan.inventory.documents), 'pending': entry.availability == 'removing',
                              'can_cancel': entry.availability == 'removing', 'original_files_untouched': True}
                    if as_json:
                        machine.emit_success({'command': 'remove', 'workspace': label, 'memories_retained': True,
                                              **result})
                    else:
                        _render_plan(plan, label, stream=out)
                        flow.finish('complete', title='Preview only', detail=_UNCHANGED)
                    return exit_codes.OK
                assume_yes = bool(getattr(args, 'yes', False))
                decision = None
                with ExitStack() as priority:
                    def approve(count):
                        nonlocal decision
                        if decision is None:
                            from daecore.approval import ask

                            _render_plan(plan, label, stream=out)
                            decision = ask(flow, lambda: approve_binary(prompt=f'Remove {label} from Daecore?',
                                                                        assume_yes=assume_yes, dry_run=False,
                                                                        stream=out),
                                           step='Approve removal', stream=out)
                            if decision.approved:
                                if flow is not None:
                                    flow.stage('apply', 'Removing indexed content')
                                priority.enter_context(manual_build_priority('workspace removal'))
                        return decision.approved

                    result = wait_for_manual_build(lambda: finish(approve=approve))
                if result.get('cancelled'):
                    from daecore.approval import close_unapproved

                    if as_json:
                        machine.emit_error(decision.detail or 'workspace removal was not approved',
                                           command='remove', cancelled=True, pending=False)
                    else:
                        close_unapproved(flow, decision, title=_UNFINISHED, unchanged=_UNCHANGED)
                    return exit_codes.FAILED
        except Exception as exc:  # noqa: BLE001 - report failure without losing durable retry intent
            try:
                current = load_registry().get(entry.workspace_id) if entry is not None else None
                pending = current is not None and current.availability == 'removing'
            except (OSError, ValueError):
                pending = None
            result = {'ok': False, 'pending': pending, 'error': str(exc)}
            code = (exit_codes.PARTIAL if pending or isinstance(exc, GenerationLeaseHeldError | RemovalDeferred)
                    else exit_codes.FAILED)
        else:
            result = {'ok': True,
                      'workspace': label, 'memories_retained': True, **result}
            code = exit_codes.OK
        if as_json:
            payload = {'command': 'remove', **result}
            if payload.pop('ok'):
                machine.emit_success(payload)
            else:
                machine.emit_error(payload.pop('error'), **payload)
        elif result['ok']:
            if dry_run:
                flow.finish('complete', title='Preview only',
                            detail='a pending removal would be cancelled' if result['pending']
                            else 'no removal is pending')
            elif cancel:
                applied = result['cancellation_applied']
                flow.finish('complete', title=f'Removal cancelled for {label}' if applied else 'No removal was pending',
                            detail='its files return to search after the next successful refresh' if applied
                            else 'nothing changed')
            else:
                # The review already said what stays; the verdict confirms it.
                flow.finish('complete', title=f'{label} removed',
                            detail=f"{term.count(result['removed_chunks'], 'passage')} removed from Daecore; saved "
                                   'memories and the original files are kept')
        else:
            from daecore.workspace.scope import command_argument

            # A removal that stopped partway stays pending, and running it again finishes it. A failed preview
            # or cancellation changed nothing of its own, so it gives no such advice.
            removing = not (dry_run or cancel)
            again = f'; it stays pending, and `daecore remove {command_argument(args.workspace)}` finishes it'
            flow.finish('partial' if result['pending'] else 'failed',
                        title=_UNFINISHED if removing else 'Preview did not finish' if dry_run
                        else 'Cancellation did not finish',
                        detail=result['error'] + (again if result['pending'] and removing else ''))
    return code


_UNCHANGED = 'nothing was removed'
_UNFINISHED = 'Removal did not finish'


def _render_plan(plan, label: str, *, stream) -> None:
    """The removal as aligned rows, as setup's review shows its plan: what goes and what stays."""
    chunks, files = plan.inventory.chunk_count, len(plan.inventory.documents)
    dot = term.glyph('·', stream)
    unlisted = plan.entry.availability == 'unlisted'
    section = f' {dot} its section of daecore.toml' if unlisted and plan.in_settings else ''
    rows = [
        ('Workspace', label),
        ('Found', 'only what is left of it; the workspace list no longer names it') if unlisted
        else ('Folder', str(Path(plan.entry.root_path))),
        ('Removes', f'{term.count(files, "file")} {dot} {term.count(chunks, "passage")} from Daecore{section}'),
        ('Keeps', 'saved memories, and the original files on disk'),
    ]
    if plan.entry.availability == 'removing':
        rows.append(('Pending', 'an earlier removal; it can be cancelled until it finishes'))
    term.review(rows, stream=stream)
