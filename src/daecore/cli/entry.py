"""CLI entry: the global exception boundary around dispatch."""
from __future__ import annotations

import sys

from daecore import envconf, exception_text


def _render_operation_refusal(refusal, term, *, debug: bool) -> None:
    """Translate control-plane fields into useful operator language.

    The complete structured refusal is already recorded by operation tracing.
    Normal CLI output leads with what happened and what the operator can do;
    ``--debug`` additionally exposes the transport-neutral fields.
    """
    if refusal.code == 'operation.admission_busy':
        title = 'Daecore is temporarily busy'
        detail = 'Another Daecore task is active. Wait a moment, then try again.'
    elif refusal.code == 'operation.maintenance_active':
        title = 'Daecore maintenance is active'
        detail = (
            'Another maintenance task is changing the installation. '
            'This command did not run.'
        )
    elif refusal.code == 'operation.uninstall_pending':
        title = 'An unfinished uninstall needs attention'
        detail = (
            'Daecore will not start other work until the uninstall is '
            'completed or recovered.'
        )
    elif refusal.code == 'operation.unknown':
        title = 'This command is unavailable'
        detail = 'The current Daecore runtime does not recognize this operation.'
    elif refusal.code == 'operation.initiator_refused':
        title = 'This command is not available from here'
        detail = 'Use one of the Daecore entry points allowed for this operation.'
    else:
        title = 'Daecore could not start this command'
        detail = refusal.reason

    term.step(
        'warn' if refusal.retryable else 'fail',
        title,
        detail=detail,
        stream=sys.stderr,
    )
    if refusal.recovery_action:
        term.fix_hint(refusal.recovery_action, stream=sys.stderr)
    if debug:
        import json

        term.step(
            'info',
            'Refusal details',
            detail=json.dumps(refusal.as_dict(), sort_keys=True),
            stream=sys.stderr,
        )


def _render_designed_failure(exc: BaseException, term, *, debug: bool = False) -> bool:
    """Render a known operational failure after dispatch loaded its owner."""
    try:
        from daecore.config import (
            AuthorityConfigError,
            AuthorityMissingError,
        )
        from daecore.memory.store import EcsRequiredButUnavailableError
        from daecore.operations.errors import OperationRefusedError
        from daecore.private_files import ControlCustodyError, custody_refusal
        from daecore.security.key_material import KeyMaterialUnavailableError
        from daecore.security.lock_state import StoreLockedError
        from daecore.storage.database import StoreFsUnsafeError
        from daecore.storage.index.generations import (
            BuildPriorityFenceError,
            GenerationCandidateExistsError,
            GenerationLeaseHeldError,
        )
        from daecore.storage.index.key import IndexKeyUnavailable
        from daecore.storage.index.pointer import GenerationActivationError, GenerationSchemaError
    except Exception:  # noqa: BLE001 - never replace the original exception
        return False
    if isinstance(exc, ControlCustodyError):
        problem, remedy = custody_refusal(exc)
        term.step('fail', problem, path=exc.path, fix=f'{remedy}, then run the command again',
                  stream=sys.stderr)
    elif isinstance(exc, AuthorityMissingError):
        term.step(
            'fail',
            'Configuration authority missing',
            detail=str(exc),
            stream=sys.stderr,
        )
    elif isinstance(exc, AuthorityConfigError):
        term.step(
            'fail',
            'Configuration authority invalid',
            detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore doctor', stream=sys.stderr)
    elif isinstance(exc, StoreFsUnsafeError):
        term.step(
            'fail', 'Store filesystem unsafe', detail=str(exc), stream=sys.stderr,
        )
    elif isinstance(
        exc,
        EcsRequiredButUnavailableError
        | IndexKeyUnavailable
        | KeyMaterialUnavailableError
        | StoreLockedError,
    ):
        term.step(
            'fail',
            'Store locked: master key unavailable',
            detail=f'{exc}; check the OS keychain, then run `daecore doctor`',
            stream=sys.stderr,
        )
        term.fix_hint('daecore doctor', stream=sys.stderr)
    elif isinstance(exc, GenerationCandidateExistsError):
        term.step(
            'fail', 'Unfinished index build needs attention',
            detail=str(exc), stream=sys.stderr,
        )
    elif isinstance(exc, GenerationLeaseHeldError):
        term.step(
            'fail',
            'Index busy: another process owns the generation lifecycle',
            detail=(
                f'{exc}; Daecore or another daecore command is '
                'building the index — retry after it finishes, or run '
                '`daecore restart`'
            ),
            stream=sys.stderr,
        )
    elif isinstance(exc, GenerationActivationError):
        term.step(
            'fail',
            'Index pointer unusable after generation cutover',
            detail=f'{exc}; run `daecore doctor` to inspect, then '
                   '`daecore refresh --all` to rebuild and heal the pointer',
            stream=sys.stderr,
        )
        term.fix_hint('daecore doctor', stream=sys.stderr)
    elif isinstance(exc, GenerationSchemaError):
        term.step(
            'fail',
            'Index control file uses an unsupported format',
            detail=(
                f'{exc}; no index files were changed. Update Daecore if a '
                'newer runtime wrote this state, then run `daecore doctor`'
            ),
            stream=sys.stderr,
        )
        term.fix_hint('daecore doctor', stream=sys.stderr)
    elif isinstance(exc, BuildPriorityFenceError):
        term.step(
            'fail',
            'Index build priority could not be verified',
            detail=(
                f'{exc}; the build did not start because another runtime may '
                'own the index. Run `daecore doctor` before retrying'
            ),
            stream=sys.stderr,
        )
        term.fix_hint('daecore doctor', stream=sys.stderr)
    elif isinstance(exc, OperationRefusedError):
        if exc.refusal.requested_operation == "daecore.cli.doctor.deep":
            if '--json' in sys.argv[1:]:
                return True  # the parsed result boundary already emitted Doctor's document
            from argparse import Namespace

            from daecore.cli.commands.doctor import (
                render_admission_refusal,
            )

            render_admission_refusal(
                Namespace(json=False),
                exc.refusal,
            )
        else:
            _render_operation_refusal(exc.refusal, term, debug=debug)
    else:
        return False
    return True


def main():
    """CLI entry: the global exception boundary around dispatch.

    A raw traceback reaching an operator is a defect: unexpected exceptions
    render one crash frame (type + message + log pointer) with the full
    traceback available under ``--debug`` /
    ``DAECORE_DEBUG=1``; Ctrl-C
    renders ``‒ aborted`` and exits 130. ``SystemExit`` passes through —
    argparse usage errors (2) and verb return codes own their meaning.
    """
    from daecore import exit_codes
    from daecore.cli.dispatch import _dispatch
    argv = sys.argv[1:]
    boundary = argv.index('--') if '--' in argv else len(argv)
    options, literals = argv[:boundary], argv[boundary:]
    debug = envconf.get('DAECORE_DEBUG') or '--debug' in options
    # Delegated parsers also receive this global control. After --, it is data.
    sys.argv = [sys.argv[0], *(a for a in options if a != '--debug'), *literals]
    from daecore import term

    term._reset_interrupt_receipt()
    try:
        with term.command_timing():
            rc = _dispatch()
    except KeyboardInterrupt as exc:
        if not term._consume_interrupt_receipt():
            # A bare Ctrl-C carries no message; a BuildCancelled (cooperative
            # cancellation at a durable batch boundary) carries its state
            # guarantee — "candidate remains resumable" — which the operator
            # must see to know a rerun continues instead of restarting.
            term.aborted(str(exc), stream=sys.stderr)
        rc = exit_codes.INTERRUPTED
    except SystemExit:
        # BaseException, so `except Exception` below would miss it anyway;
        # stated because passing usage codes through is the design, not luck.
        raise
    except Exception as exc:  # noqa: BLE001 — the boundary this exists to be
        if not _render_designed_failure(exc, term, debug=debug):
            term.crash_frame(exc, log_pointer=_write_crash_log(exc), stream=sys.stderr)
            if debug:
                import traceback
                traceback.print_exc()
        rc = exit_codes.FAILED
    sys.exit(rc)


def _write_crash_log(exc: BaseException) -> str | None:
    """Persist the full traceback so the crash frame's log pointer is real.

    Best-effort: a failure to write must never mask the original error.
    """
    try:
        import io
        import re
        import traceback

        from daecore.observability.rotate import append_with_rotation
        from daecore.paths import home

        # Appending creates a missing home through its control path, private from the start.
        path = home() / 'cli-crash.log'
        argv = list(sys.argv[1:])
        raw_command = argv[0] if argv else ''
        command = (
            raw_command
            if re.fullmatch(r'[A-Za-z0-9_-]{1,64}', raw_command)
            else '<redacted>'
        )
        flags = [
            token.partition('=')[0]
            for token in argv
            if token.startswith('-')
        ]
        payload = io.StringIO()
        payload.write(
            f'\n--- {exception_text.diagnostic_text(exc)} | '
            f'command: {command} | argc: {len(argv)} | flags: {flags} ---\n'
        )
        traceback.print_exception(exc, file=payload)
        # One serialized write keeps concurrent traceback blocks intact; the
        # shared bounded-log policy prevents crash diagnostics growing forever.
        append_with_rotation(path, payload.getvalue())
        return str(path)
    except Exception:  # noqa: BLE001 - logging failure must preserve the original command error
        return None
