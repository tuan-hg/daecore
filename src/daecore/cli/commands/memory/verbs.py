"""Owned-memory correction commands."""
from __future__ import annotations

import sys
from contextlib import ExitStack, nullcontext

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.cli.commands.memory.common import _memory_store, complete_memory_write
from daecore.cli.content_output import emit_content
from daecore.memory.publication import current_stamp, preparation_scope


def cmd_correction_revert(args):
    """Cancel an isolated accidental correction and restore its prior states.

    A newly created replacement is removed; an existing replacement survives.

    Human output is a flow; ``--json`` prints the revert record instead."""
    from daecore.cli.common import shown_error
    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    from daecore.memory.canonical.errors import CancellationRecoveryPending, MemoryRecoveryRequired
    from daecore.memory.correction import CorrectionError, revert_correction
    from daecore.memory.records.authorship import MemoryAuthor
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
                    # Resolve a short id and refuse a missing or inactive correction as the agent tool does.
                    prepared = prepare_memory_action(MemoryActionIntent.REVERT, store=store,
                                                     correction_id=args.correction_id)
                    if isinstance(prepared, MemoryActionRefusal):
                        raise CorrectionError(shown_error(prepared, machine=json_mode))
                    return revert_correction(store, prepared.correction_id, author=MemoryAuthor(client='operator'))

                result, warning = complete_memory_write(store, action)
        except KeyboardInterrupt:
            note = 'completed revert may remain; inspect correction state before retry'
            if json_mode:
                machine.emit_error(note, code='revert.interrupted')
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
                code, label, detail, fix = 'store_busy', 'Memory store busy', shown_error(exc, machine=json_mode), retry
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
                    machine.emit_error(shown, code=f'revert.{code}')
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
        shown = {'detail': None}

        def render():
            if json_mode:
                machine.emit_success({**result, **({'warnings': [warning]} if warning else {})})
            else:
                shown['detail'] = _show_reverted(result, warning)

        def unavailable():
            if json_mode:
                machine.emit_success({'outcome': 'reverted', 'result_availability': 'unavailable'})
            else:
                shown['detail'] = 'the state changed before its details could be shown'
        emit_content(render, unavailable)
        _finish_revert(flow, stream=sys.stderr if json_mode else sys.stdout, detail=shown['detail'])
    return exit_codes.OK


def _show_reverted(result: dict, warning) -> str:
    """Show what a revert leaves to review, and return what it did as its verdict says it."""
    restored = result.get('target_ids') or [result['target_id']]
    winner = result.get('winner_id') if result.get('replacement_retired') else None
    labels = _labels([*restored, *([winner] if winner else [])])
    done = f"{', '.join(labels[memory] for memory in restored)} restored"
    if result.get('removed_count'):
        done += '; the replacement the correction made is removed'
    if winner:
        # The correction had reopened a retired memory as its replacement; undoing it retires that memory again.
        done += f'; {labels[winner]} is retired again, as before the correction'
    if warning:
        term.step('warn', 'The correction committed; store cleanup needs review', fix='daecore doctor',
                  persistent=True, stream=sys.stdout)
    return done


def _finish_revert(flow, *, stream, detail: str | None = None) -> None:
    """Say how search finds the restored memory, then close the flow with what the revert did."""
    # The operator CLI has no daemon embedder, so it cannot re-embed the restored
    # record inline the way the agent-facing MCP revert does. Keyword search finds it
    # immediately; search by meaning finds it after a reindex.
    term.step('info', 'Search by meaning needs a refresh', detail='keyword search already finds the restored memory',
              fix='daecore refresh', persistent=True, stream=stream)
    if flow is not None:
        flow.finish('complete', title='Correction reverted', detail=detail)



def _correct_request(args):
    """The operation, memory IDs and new text the flags name; a mistaken shape refuses."""
    if args.replace is not None:
        operation, text = 'replace', args.replace
    elif args.merge is not None:
        operation, text = 'merge', args.merge
    else:
        operation, text = 'retire', None
    references = [reference.strip() for reference in args.ids]
    if operation == 'merge' and len(references) < 2:
        raise ValueError('--merge takes two or more memory IDs; use --replace or --retire for one')
    if operation != 'merge' and len(references) != 1:
        raise ValueError(f'--{operation} takes exactly one memory ID; use --merge for two or more')
    for index, reference in enumerate(references):
        if reference in references[:index]:
            raise ValueError(f'{reference} is named twice; name each memory once')
    if text is not None and not text.strip():
        raise ValueError(f'--{operation} needs the corrected text')
    return operation, references, text


def _correction_receipt(applied):
    """The committed outcome under the field names the MCP tool's receipt uses, and its records."""
    result = applied.result
    revisions = dict(result['memory_revisions'])
    receipt = {'tool': 'correct_memory', 'ok': True, 'outcome': applied.outcome,
               'correction_id': result['correction_id'], 'retired': applied.target_ids}
    if applied.winner_id is not None:
        receipt['id'] = applied.winner_id
        if applied.winner_id in revisions:
            receipt['memory_revision'] = revisions.pop(applied.winner_id)
    if revisions:
        receipt['memory_revisions'] = revisions
    if 'citations_carried' in result:
        receipt['citations_carried'] = list(result['citations_carried'])
        receipt['citations_dropped'] = [dict(entry) for entry in result['citations_dropped']]
    records = {*applied.target_ids, *revisions}
    if applied.winner_id is not None:
        records.add(applied.winner_id)
    return receipt, records


def _with_notes_left(store, action):
    """``action`` whose result also holds the notes each retired memory keeps, read after its commit and
    never stored with it. A read that fails leaves them out and says so; the correction stands."""
    from daecore.memory.records.annotations import notes_left

    def run():
        replayed, stored = action()
        # The notes shown are the ones read now, whatever a stored result holds.
        result = {key: value for key, value in stored.items() if key != 'notes_left'}
        try:
            left = notes_left(record for identity in result.get('retired', ())
                              if (record := store.get(identity)) is not None)
        except Exception:  # noqa: BLE001 - the committed correction is the result
            return replayed, {**result, 'notes_left_unavailable': True}
        return replayed, {**result, **({'notes_left': left} if left else {})}

    return run


def _close_quietly(store) -> None:
    """Release the store on any exit; a close failure never replaces the reported outcome."""
    try:
        store.close()
    except Exception:  # noqa: BLE001 - the reported outcome stands
        pass


def cmd_memory_correct(args):
    """Replace, retire or merge owned memory after showing what will change.

    It applies the same correction as the agents' tool, in one transaction
    with a one-hour receipt, so the identical command repeated within the hour
    reports the first result instead of applying it twice. Human output is a
    flow; ``--json`` prints the correction record instead and requires --yes.
    """
    from daecore.cli.common import shown_error
    from daecore.config import load_config
    from daecore.evidence_identity import EvidenceIdentityError, EvidenceKind
    from daecore.memory.canonical.access_lock import MEMORY_STORE_ACQUISITION_ERRORS
    from daecore.memory.canonical.errors import (
        MemoryRecoveryRequired,
        MemoryStoreLockError,
        MemoryWriteTimeError,
    )
    from daecore.memory.canonical.retry_outcomes import MutationInvocation, MutationRetryError
    from daecore.memory.citation_upkeep import index_document_judge
    from daecore.memory.correction import CorrectionTargetChangedError
    from daecore.memory.correction_dependencies import CorrectionIsolationError
    from daecore.memory.correction_request import (
        CorrectionRefused,
        CorrectionRequest,
        NamedReplacement,
        apply_correction,
        check_correction,
        replacement_content,
    )
    from daecore.memory.records.authorship import MemoryAuthor
    from daecore.memory.records.citations import CitationError
    from daecore.memory.records.contracts import memory_id
    from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
    from daecore.memory.records.revisions import MemoryRevisionError, RepairedMemoryReview
    from daecore.memory.reference import resolve_record_reference
    from daecore.workspace.registry import current_process_scope

    json_mode = bool(getattr(args, 'json', False))
    # The stamp taken before reading. A refusal names what was read then, so it is
    # checked against this stamp, never a later one the write step takes for itself.
    read = {}
    # The open flow, once there is one: a refusal inside it closes it, instead of leaving it to end as cancelled.
    opened = {'flow': None}

    def refused(message, code, *, fix='daecore memory correct --help', status=exit_codes.FAILED, guarded=False):
        def show(shown):
            if json_mode:
                machine.emit_error(shown, code=f'correct.{code}')
            elif opened['flow'] is not None:
                term.step('fail', 'Correction refused', detail=shown, fix=fix, stream=sys.stdout)
                opened['flow'].finish('failed', title=_CORRECTION_UNFINISHED, detail='nothing was corrected')
            else:
                term.step('fail', 'Nothing corrected', detail=shown, fix=fix, stream=sys.stdout)
        # A refusal that names stored memory is withheld if that memory was erased since it was read.
        if guarded:
            emit_content(lambda: show(message),
                         lambda: show('The correction was refused; its details are no longer available.'),
                         stamp=read.get('stamp'))
        else:
            show(message)
        return status

    try:
        operation, references, text = _correct_request(args)
    except ValueError as exc:
        return refused(str(exc), 'invalid_request', status=exit_codes.USAGE)
    if json_mode and not args.yes:
        return refused('--json applies the correction without a prompt, so it also requires --yes',
                       'confirmation_required', status=exit_codes.USAGE)

    title = {'replace': 'Replacing a memory', 'retire': 'Retiring a memory', 'merge': 'Merging memories'}[operation]
    with ExitStack() as resources, (nullcontext() if json_mode else term.lifecycle(title, stream=sys.stdout)) as flow:
        opened['flow'] = flow
        try:
            with term.loading('Reading the memories to correct', flow=flow):
                store = _memory_store()
                # Released on every exit, an interrupted prompt included; closing again
                # after the write's own close is harmless.
                resources.callback(_close_quietly, store)
                # Stamped before reading, so text erased meanwhile is never shown.
                resources.enter_context(preparation_scope(store.authority_config, store))
                read['stamp'] = current_stamp()
                ids, observed, missing = [], [], []
                for reference in references:
                    full = resolve_record_reference(store, reference, expected={EvidenceKind.MEMORY},
                                                    operation='memory correct')
                    current = store.observe(full)
                    ids.append(full)
                    if current is None:
                        missing.append(reference)
                    else:
                        observed.append(current)
                # The id the correction will give this text, so an existing memory is found as it will be.
                reused = store.observe(memory_id(replacement_content(
                    text, config=store.authority_config,
                    held=lambda key: store.database.get_record(key) is not None))) if text is not None else None

            scope = current_process_scope()
            workspace_id = scope.workspace_id if scope.resolved else None
            # The receipt names the command as typed, never the revisions this run
            # read: rerunning an interrupted command reports its first result.
            arguments = {'operation': operation, 'ids': ids, 'new_content': text, 'correction_reason': args.reason}

            def start_invocation():
                return MutationInvocation(store, 'correct_memory', arguments, agent='cli', workspace_id=workspace_id)

            def recorded(started):
                # A correction holds while its targets stay retired; a current one
                # means it was undone or overridden since, so its result is stale.
                if started.availability != 'unchanged' and any(
                        (state := store.observe(full)) is not None and state.record.is_current for full in ids):
                    raise CorrectionRefused('correction_no_longer_applies', (
                        'This identical command ran within the hour, but its correction no longer '
                        'holds: a target is current again. Nothing was applied.'))
                return True, {**started.replay, 'result_availability': started.availability}

            if missing:
                # A missing target cannot be reviewed, but the identical command may have
                # committed before it went missing: report that result instead.
                def action():
                    with start_invocation() as started:
                        if started.replay is None:
                            raise CorrectionRefused('not_found', f'memory record {missing[0]!r} not found.')
                        return recorded(started)

                with term.loading("Reading this command's earlier result", flow=flow):
                    (replayed, result), warning = complete_memory_write(store, _with_notes_left(store, action))
            else:
                # What this command shows is the reviewed state: a change after the
                # prompt refuses instead of applying to text nobody reviewed.
                if not json_mode and not emit_content(lambda: _show_review(observed, reused, text, args.reason),
                                                      lambda: False):
                    return refused('a memory changed before it could be shown; nothing was corrected',
                                   'content_unavailable', fix='run the command again to review the current text')
                # A retired target leaves nothing to approve: the identical command's earlier
                # result replays, or the shared checks refuse it. Otherwise those checks run
                # before the question, so a refusal never follows an approval.
                if all(current.record.is_current for current in observed):
                    check_correction(store, operation, ids, new_content=text, reason=args.reason)
                    # --json requires --yes, so only a person is asked.
                    if not json_mode:
                        from daecore.approval import approve_binary, ask, close_unapproved

                        question = _correction_question(operation, observed, reused)
                        decision = ask(flow, lambda: approve_binary(prompt=question, assume_yes=args.yes,
                                                                    dry_run=False, stream=sys.stdout),
                                       step='Approve correction', stream=sys.stdout)
                        if not decision.approved:
                            close_unapproved(flow, decision, title=_CORRECTION_UNFINISHED,
                                             unchanged='nothing was corrected')
                            return exit_codes.FAILED
                revisions = {full: current.memory_revision for full, current in zip(ids, observed, strict=True)}
                judge = index_document_judge(load_config().index_path, store=store)

                def action():
                    resources.enter_context(preparation_scope(store.authority_config, store))
                    with start_invocation() as started:
                        if started.replay is not None:
                            return recorded(started)
                        applied = apply_correction(
                            store, operation, ids,
                            CorrectionRequest(
                                reason=args.reason, expected_revisions=revisions, carry_citations=True,
                                author=MemoryAuthor(producer_id='cli', client='operator', workspace_id=workspace_id),
                                # Nothing new is cited, so no corpus target needs resolving.
                                corpus_resolver_for=lambda _inputs: (lambda _reference: None),
                                judge_documents=judge,
                            ),
                            # Text a stored memory already holds was shown above as that memory: it is the
                            # replacement the operator approved, named with the revision this command read.
                            new_content=text if reused is None else None,
                            replacement=(NamedReplacement(reused.record.id, reused.memory_revision)
                                         if reused is not None else None),
                        )
                        receipt, records = _correction_receipt(applied)
                        started.complete(receipt, records)
                        return False, receipt

                with term.loading('Applying the correction', flow=flow):
                    (replayed, result), warning = complete_memory_write(store, _with_notes_left(store, action))
        except KeyboardInterrupt:
            note = 'a completed correction may remain; inspect the memory before retrying'
            if json_mode:
                machine.emit_error(note, code='correct.interrupted')
            else:
                flow.finish('interrupted', detail=note)
            return exit_codes.INTERRUPTED
        except CorrectionHistoryError as exc:
            return refused(str(exc), exc.code, fix='review the connected correction history', guarded=True)
        except CorrectionRefused as exc:
            fix = ('rerun it with a different --reason to apply it again'
                   if exc.code == 'correction_no_longer_applies' else 'daecore memory correct --help')
            return refused(str(exc), exc.code, fix=fix, guarded=True)
        except MemoryRevisionError as exc:
            # The tool's own wording names its arguments; a rerun reviews the current text.
            message = str(exc) if isinstance(exc, RepairedMemoryReview) else 'A memory changed after the review; nothing was applied.'
            return refused(message, exc.code,
                           fix='run the command again to review the current text', guarded=True)
        except (CitationError, MemoryWriteTimeError, CorrectionTargetChangedError, CorrectionIsolationError,
                MutationRetryError) as exc:
            retryable = getattr(exc, 'retryable', False)
            return refused(str(exc), getattr(exc, 'code', 'refused'), guarded=True,
                           fix='retry the identical command' if retryable else 'daecore memory correct --help')
        except MemoryRecoveryRequired as exc:
            return refused(str(exc), exc.code, fix='daecore doctor')
        except MEMORY_STORE_ACQUISITION_ERRORS as exc:
            lock = isinstance(exc, MemoryStoreLockError)
            return refused(shown_error(exc, machine=json_mode), 'store_lock_failed' if lock else 'store_busy',
                           fix='daecore doctor' if lock else 'retry the identical command')
        # Last: the specific errors above are ValueErrors too. An identity refusal can
        # name stored ids, such as an ambiguous prefix's matches, so it is guarded.
        except EvidenceIdentityError as exc:
            return refused(shown_error(exc, machine=json_mode), 'invalid_request', guarded=True)
        except ValueError as exc:
            return refused(str(exc), 'invalid_request')

        shown = {'detail': None}

        def render():
            if json_mode:
                machine.emit_success({**result, 'replayed': replayed, **({'warnings': [warning]} if warning else {})})
                return
            shown['detail'] = _show_corrected(result, replayed)

        def unavailable():
            if json_mode:
                machine.emit_success({'outcome': result.get('outcome'), 'replayed': replayed,
                                      'result_availability': 'unavailable',
                                      **({'warnings': [warning]} if warning else {})})
            else:
                shown['detail'] = 'the state changed before its details could be shown'
        emit_content(render, unavailable)
        if not json_mode:
            _finish_correction(warning, flow=flow, detail=shown['detail'], replayed=replayed)
    return exit_codes.OK


_CORRECTION_UNFINISHED = 'Correction did not finish'


def _labels(ids) -> dict[str, str]:
    """Each memory id as screens show it: as short as it stays distinct among these."""
    from daecore.evidence_identity import abbreviate_many

    unique = list(dict.fromkeys(ids))
    return dict(zip(unique, abbreviate_many(unique), strict=True))


def _reviewed_ids(observed, reused) -> list[str]:
    return [current.record.id for current in observed] + ([reused.record.id] if reused is not None else [])


def _show_review(observed, reused, text, reason) -> bool:
    """Show what a correction will change before it is approved, as aligned rows: each memory under its id,
    the new text, and the reason."""
    labels = _labels(_reviewed_ids(observed, reused))
    rows = [('Memory' if current.record.is_current else 'Already retired',
             (labels[current.record.id], *(current.record.content.splitlines() or ['']))) for current in observed]
    if text is not None:
        rows.append(('New text', tuple(text.splitlines() or ['']) if reused is None
                     else (f'already saved as {labels[reused.record.id]}', *(text.splitlines() or ['']))))
    rows.append(('Reason', reason))
    term.review(rows, stream=sys.stdout)
    return True


def _correction_question(operation, observed, reused) -> str:
    """The one question that approves a reviewed correction, naming what it does."""
    labels = _labels(_reviewed_ids(observed, reused))
    first = labels[observed[0].record.id]
    if operation == 'merge':
        return f"Merge these {term.count(len(observed), 'memory', 'memories')} into the new text?"
    if operation == 'retire':
        return f'Retire {first}?' if len(observed) == 1 else f"Retire these {term.count(len(observed), 'memory', 'memories')}?"
    return f'Replace {first} with the new text?'


def _show_corrected(result: dict, replayed: bool) -> str:
    """Show what a correction leaves to do, and return what it did as its verdict says it."""
    if replayed and result.get('result_availability') != 'unchanged':
        term.step('warn', 'These memories changed since', detail='the verdict below is the result as first applied',
                  persistent=True, stream=sys.stdout)
    if result.get('notes_left'):
        term.step('warn', 'Notes stay on the retired memory', detail=', '.join(result['notes_left']),
                  fix='add what still holds to the new memory', persistent=True, stream=sys.stdout)
    elif result.get('notes_left_unavailable'):
        term.step('warn', 'Notes on the retired memories could not be read',
                  detail='check each one for notes worth carrying', fix='daecore search --inspect <id>',
                  persistent=True, stream=sys.stdout)
    retired = list(result.get('retired', ()))
    labels = _labels([*retired, *([result['id']] if result.get('id') else [])])
    named = ', '.join(labels[memory] for memory in retired)
    outcome = result.get('outcome')
    if outcome == 'replaced' and result.get('id'):
        done = f"{named} replaced by {labels[result['id']]}"
    elif outcome == 'merged' and result.get('id'):
        done = f"{term.count(len(retired), 'memory', 'memories')} merged into {labels[result['id']]}"
    elif outcome == 'retired':
        done = f'{named} retired'
    else:
        done = 'corrected'
    if replayed:
        done = f'the identical command ran within the hour, so nothing changed now: {done}'
    if result.get('correction_id'):
        # In backticks, the command stays on one line for copying.
        done += f"; `daecore memory revert {result['correction_id']}` undoes it"
    return done


def _finish_correction(warning, *, flow, detail: str | None = None, replayed: bool = False) -> None:
    """Close the correction's flow with what it did, noting a store cleanup left to review."""
    if warning:
        term.step('warn', 'The correction committed; store cleanup needs review', fix='daecore doctor',
                  persistent=True, stream=sys.stdout)
    flow.finish('complete', title='Already applied' if replayed else 'Correction applied', detail=detail)
