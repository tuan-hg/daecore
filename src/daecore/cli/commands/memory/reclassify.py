"""Terminal adapter for classifier-transition recovery."""

from __future__ import annotations

import sys

RECLASSIFY_RESULT_SCHEMA_VERSION = 1


def _emit_error(message: str, *, code: str, json_mode: bool, **details) -> None:
    if json_mode:
        from daecore.cli import machine

        machine.emit_error(
            message,
            schema_version=RECLASSIFY_RESULT_SCHEMA_VERSION,
            code=code,
            **details,
        )


def cmd_reclassify(args) -> int:
    """Preview or resume one classifier obligation owned by memory."""
    from daecore import exit_codes, term
    from daecore._exclusive_lock import lock_fault
    from daecore.cli import machine
    from daecore.config import load_config
    from daecore.daemon.classifier_transition import (
        execute_classifier_transition,
        preview_classifier_transition,
    )
    from daecore.memory.reclassification import (
        classifier_transition_payload,
        owed_classifier_transition,
    )

    json_mode = bool(getattr(args, 'json', False))
    dry_run = bool(getattr(args, 'dry_run', False))
    stream = sys.stderr if json_mode else sys.stdout
    try:
        config = load_config()
        from daecore.inference.memory_budget import pin_gpu_reserve_mb

        pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
        transition = owed_classifier_transition(config)
    except KeyboardInterrupt:
        message = 'classifier transition preflight was interrupted; nothing was changed'
        term.aborted(message, stream=sys.stderr)
        _emit_error(
            message,
            code='reclassify.interrupted',
            json_mode=json_mode,
        )
        return exit_codes.INTERRUPTED
    except Exception as exc:  # noqa: BLE001 -- contracted recovery boundary
        term.step(
            'fail',
            'Classifier transition journal unavailable',
            detail=str(exc),
            stream=sys.stderr,
        )
        _emit_error(
            str(exc),
            code='reclassify.preflight_failed',
            json_mode=json_mode,
        )
        return exit_codes.FAILED

    if transition is None:
        message = 'no classifier transition is owed by current store and index state'
        term.step('fail', 'Reclassification refused', detail=message, stream=sys.stderr)
        _emit_error(
            message,
            code='reclassify.not_owed',
            json_mode=json_mode,
        )
        return exit_codes.FAILED

    if dry_run:
        try:
            preview = preview_classifier_transition(config, transition)
        except KeyboardInterrupt:
            message = 'classifier transition preview was interrupted; nothing was changed'
            term.aborted(message, stream=sys.stderr)
            _emit_error(
                message,
                code='reclassify.interrupted',
                json_mode=json_mode,
            )
            return exit_codes.INTERRUPTED
        except Exception as exc:  # noqa: BLE001 -- contracted preview boundary
            term.step(
                'fail',
                'Classifier transition preview failed',
                detail=str(exc),
                stream=sys.stderr,
            )
            _emit_error(
                str(exc),
                code='reclassify.preview_failed',
                json_mode=json_mode,
            )
            return exit_codes.FAILED
        if json_mode:
            machine.emit_success(
                preview,
                schema_version=RECLASSIFY_RESULT_SCHEMA_VERSION,
            )
        else:
            term.summary(
                f"Owed classifier work "
                f"{preview['current_version'] or '(unanchored)'} → "
                f"{preview['target_version']}: "
                f"{term.count(preview['memory_records'], 'memory', 'memories')}, "
                f"{term.count(preview['corpus_rows'], 'chunk')}, "
                f"{preview['held_records']} held, "
                f"{preview['records_requiring_hold']} would be held; "
                'dry-run resumable',
                stream=sys.stdout,
            )
        return exit_codes.OK

    try:
        with term.lifecycle(f'Reclassifying stored memory with classifier {transition.target_version}',
                            stream=stream) as flow:
            flow.stage(
                'resolved',
                'Resolving reclassification request',
                detail='journaled installation-wide transition',
            )
            code = execute_classifier_transition(
                config,
                transition,
                flow=flow,
                stream=stream,
            )
            if not flow.finished:
                flow.finish(
                    'complete'
                    if code == exit_codes.OK
                    else 'interrupted'
                    if code == exit_codes.INTERRUPTED
                    else 'failed',
                    detail='reclassification did not reach a verified receipt',
                )
    except KeyboardInterrupt:
        message = (
            'classifier transition was interrupted; inspect status before '
            'retrying the still-owed transition'
        )
        term.aborted(message, stream=sys.stderr)
        _emit_error(
            message,
            code='reclassify.interrupted',
            json_mode=json_mode,
            journal_id=transition.journal_id,
        )
        return exit_codes.INTERRUPTED
    except Exception as exc:  # noqa: BLE001 -- contracted command boundary
        if lock_fault(exc) is not None:
            raise  # A lock fault is the operator's to repair; the command boundary reports it.
        term.step(
            'fail',
            'Memory reclassification refused',
            detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore status', stream=sys.stderr)
        _emit_error(
            str(exc),
            code='reclassify.failed',
            json_mode=json_mode,
            journal_id=transition.journal_id,
        )
        return exit_codes.FAILED

    if json_mode:
        completed = code == exit_codes.OK
        payload = classifier_transition_payload(
            transition,
            disposition='completed' if completed else 'incomplete',
            transition_state='complete' if completed else 'owed',
            dry_run=False,
            resumable=not completed,
        )
        if code == exit_codes.OK:
            machine.emit_success(
                payload,
                schema_version=RECLASSIFY_RESULT_SCHEMA_VERSION,
            )
        else:
            machine.emit_error(
                'classifier transition did not complete',
                schema_version=RECLASSIFY_RESULT_SCHEMA_VERSION,
                code='reclassify.incomplete',
                **payload,
            )
    return code


__all__ = ["RECLASSIFY_RESULT_SCHEMA_VERSION", "cmd_reclassify"]
