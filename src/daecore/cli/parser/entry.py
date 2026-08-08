"""CLI entry: the global exception boundary around dispatch.

``_dispatch`` and ``_write_crash_log`` are resolved through the package at
call time — tests patch them on the ``daecore.cli.parser`` namespace.
"""
from __future__ import annotations

import os
import sys

from daecore.cli.parser.visibility import _TRUTHY_ENV


def main():
    """CLI entry: the global exception boundary around dispatch.

    A raw traceback reaching an operator is a defect: unexpected exceptions
    render one crash frame (type + message + log pointer) with the full
    traceback available under ``--traceback`` (alias ``--debug``) /
    ``DAECORE_DEBUG=1``; Ctrl-C
    renders ``‒ aborted`` and exits 130. ``SystemExit`` passes through —
    argparse usage errors (2) and verb return codes own their meaning.
    """
    import daecore.cli.parser as _pkg
    from daecore.cli import exit_codes
    from daecore.memory.store import EcsRequiredButUnavailableError
    from daecore.operations.errors import OperationRefusedError
    from daecore.security.lock_state import StoreLockedError
    from daecore.security.sqlcipher_keystore import KeystoreUnavailableError
    from daecore.storage.fs_safety import StoreFsUnsafeError
    from daecore.storage.index_generations import (
        GenerationActivationError,
        GenerationLeaseHeldError,
    )
    from daecore.storage.index_key import IndexKeyUnavailable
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
            rc = _pkg._dispatch()
    except KeyboardInterrupt as exc:
        if not term._consume_interrupt_receipt():
            # A bare Ctrl-C carries no message; a BuildCancelled (cooperative
            # cancellation at a durable batch boundary) carries its state
            # guarantee — "candidate remains resumable" — which the operator
            # must see to know a rerun continues instead of restarting.
            term.aborted(str(exc), stream=sys.stderr)
        rc = exit_codes.INTERRUPTED
    except SystemExit:
        raise
    except StoreFsUnsafeError as exc:
        from daecore import term
        term.step(
            'fail',
            'store filesystem unsafe',
            detail=str(exc),
            stream=sys.stderr,
        )
        rc = exit_codes.FAILED
    except (
        EcsRequiredButUnavailableError,
        IndexKeyUnavailable,
        KeystoreUnavailableError,
        StoreLockedError,
    ) as exc:
        from daecore import term
        term.step(
            'fail',
            'store locked: master key unavailable',
            detail=f'{exc}; check the OS keychain, then run `daecore doctor`',
            stream=sys.stderr,
        )
        term.fix_hint('daecore doctor', stream=sys.stderr)
        rc = exit_codes.FAILED
    except GenerationLeaseHeldError as exc:
        from daecore import term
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
        rc = exit_codes.FAILED
    except GenerationActivationError as exc:
        from daecore import term
        term.step(
            'fail',
            'index pointer unusable after generation cutover',
            detail=f'{exc}; run `daecore doctor` to inspect, then '
                   '`daecore refresh --all` to rebuild and heal the pointer',
            stream=sys.stderr,
        )
        term.fix_hint('daecore doctor', stream=sys.stderr)
        rc = exit_codes.FAILED
    except OperationRefusedError as exc:
        from daecore import term

        refusal = exc.refusal
        blocked = refusal.blocked_by or 'operation control policy'
        term.step(
            'fail',
            'operation refused',
            detail=(
                f'code={refusal.code}; operation={refusal.requested_operation}; '
                f'blocked_by={blocked}; posture={refusal.posture}; '
                f'retryable={str(refusal.retryable).lower()}; {refusal.reason}'
            ),
            stream=sys.stderr,
        )
        if refusal.recovery_action:
            term.fix_hint(refusal.recovery_action, stream=sys.stderr)
        rc = exit_codes.FAILED
    except Exception as exc:  # noqa: BLE001 — the boundary this exists to be
        from daecore import term
        term.crash_frame(exc, log_pointer=_pkg._write_crash_log(exc), stream=sys.stderr)
        if debug:
            import traceback
            traceback.print_exc()
        rc = exit_codes.FAILED
    sys.exit(rc)


def _debug_enabled() -> bool:
    if os.environ.get('DAECORE_DEBUG', '').strip().lower() in _TRUTHY_ENV:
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
    except Exception:  # noqa: BLE001
        return None
