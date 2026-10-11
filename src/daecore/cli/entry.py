"""CLI entry: the global exception boundary around dispatch."""
from __future__ import annotations

import sys

from daecore import envconf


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
            'refusal details',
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
    if isinstance(exc, AuthorityMissingError):
        term.step(
            'fail',
            'configuration authority missing',
            detail=str(exc),
            stream=sys.stderr,
        )
    elif isinstance(exc, AuthorityConfigError):
        term.step(
            'fail',
            'configuration authority invalid',
            detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore doctor', stream=sys.stderr)
    elif isinstance(exc, StoreFsUnsafeError):
        term.step(
            'fail', 'store filesystem unsafe', detail=str(exc), stream=sys.stderr,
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
            'store locked: master key unavailable',
            detail=f'{exc}; check the OS keychain, then run `daecore doctor`',
            stream=sys.stderr,
        )
        term.fix_hint('daecore doctor', stream=sys.stderr)
    elif isinstance(exc, GenerationCandidateExistsError):
        term.step(
            'fail', 'unfinished index build needs attention',
            detail=str(exc), stream=sys.stderr,
        )
    elif isinstance(exc, GenerationLeaseHeldError):
        term.step(
            'fail',
            'index busy: another process owns the generation lifecycle',
            detail=(
                f'{exc}; a running daemon or another daecore command is '
                'building the index — retry after it finishes, or run '
                '`daecore restart`'
            ),
            stream=sys.stderr,
        )
    elif isinstance(exc, GenerationActivationError):
        term.step(
            'fail',
            'index pointer unusable after generation cutover',
            detail=f'{exc}; run `daecore doctor` to inspect, then '
                   '`daecore refresh --all` to rebuild and heal the pointer',
            stream=sys.stderr,
        )
        term.fix_hint('daecore doctor', stream=sys.stderr)
    elif isinstance(exc, GenerationSchemaError):
        term.step(
            'fail',
            'index control file uses an unsupported format',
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
            'index build priority could not be verified',
            detail=(
                f'{exc}; the build did not start because another runtime may '
                'own the index. Run `daecore doctor` before retrying'
            ),
            stream=sys.stderr,
        )
        term.fix_hint('daecore doctor', stream=sys.stderr)
    elif isinstance(exc, OperationRefusedError):
        if exc.refusal.requested_operation == "daecore.cli.doctor.deep":
            from argparse import Namespace

            from daecore.cli.commands.doctor import (
                render_deep_admission_refusal,
            )

            render_deep_admission_refusal(
                Namespace(json="--json" in sys.argv[1:]),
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
    traceback available under ``--traceback`` (alias ``--debug``) /
    ``DAECORE_DEBUG=1``; Ctrl-C
    renders ``‒ aborted`` and exits 130. ``SystemExit`` passes through —
    argparse usage errors (2) and verb return codes own their meaning.
    """
    from daecore import exit_codes
    from daecore.cli.dispatch import _dispatch
    debug = _debug_enabled()
    _traceback_flags = ('--traceback', '--debug')
    if any(flag in sys.argv[1:] for flag in _traceback_flags):
        # Consumed here, pre-parse, so the flag also works on the delegated
        # setup/install path whose own parsers do not know it.
        sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a not in _traceback_flags]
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


def _debug_enabled() -> bool:
    if envconf.get('DAECORE_DEBUG'):
        return True
    return any(flag in sys.argv[1:] for flag in ('--debug', '--traceback'))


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

        path = home() / 'cli-crash.log'
        path.parent.mkdir(parents=True, exist_ok=True)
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
            f'\n--- {type(exc).__name__}: {exc} | '
            f'command: {command} | argc: {len(argv)} | flags: {flags} ---\n'
        )
        traceback.print_exception(exc, file=payload)
        # One serialized write keeps concurrent traceback blocks intact; the
        # shared bounded-log policy prevents crash diagnostics growing forever.
        append_with_rotation(path, payload.getvalue())
        return str(path)
    except Exception:  # noqa: BLE001 - logging failure must preserve the original command error
        return None
