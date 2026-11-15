"""CLI entry: the global exception boundary around dispatch."""
from __future__ import annotations

import contextlib
import sys

from daecore import envconf


def _render_operation_refusal(refusal, term, *, debug: bool) -> None:
    """Translate control-plane fields into useful operator language.

    The complete structured refusal is already recorded by operation tracing.
    Normal CLI output leads with what happened and what the operator can do;
    ``--debug`` additionally exposes the transport-neutral fields.
    """
    path = None
    if refusal.code == 'operation.admission_busy':
        title = 'Daecore is temporarily busy'
        detail = 'Another Daecore task is active. Wait a moment, then try again.'
    elif refusal.code in {'operation.control_unsafe', 'operation.home_set_aside'}:
        # The problem, then the folder on its own line; the fix follows.
        title, detail, path = refusal.reason, None, refusal.blocked_by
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
        path=path,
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
    if isinstance(exc, envconf.EnvironmentValueError):
        term.step('fail', 'Environment variable invalid', detail=str(exc), stream=sys.stderr)
        return True
    try:
        from daecore._exclusive_lock import lock_fault
        from daecore.cli.common import shown_error
        from daecore.config import (
            AuthorityConfigError,
            AuthorityMissingError,
        )
        from daecore.memory.canonical.access_lock import StoreAccessBusyError
        from daecore.memory.canonical.errors import MemoryWriteTimeError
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
        from daecore.workspace.registry import RegistryRenameRequiredError
    except Exception:  # noqa: BLE001 - never replace the original exception
        return False
    if (fault := lock_fault(exc)) is not None:
        # First: whatever wrapped it, only the operator's repair can cure it.
        term.step('fail', f'{fault.noun.capitalize()} lock failed', detail=fault.problem, fix=fault.action,
                  stream=sys.stderr)
    elif isinstance(exc, ControlCustodyError):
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
    elif isinstance(exc, RegistryRenameRequiredError):
        term.step('fail', 'Workspace registry needs a rename', detail=str(exc), stream=sys.stderr)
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
        if exc.refusal.requested_operation == "daecore.cli.doctor":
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
    elif isinstance(exc, MemoryWriteTimeError):
        term.step('fail', 'Clock behind saved memory', detail=shown_error(exc), stream=sys.stderr)
    elif isinstance(exc, StoreAccessBusyError):
        term.step('fail', 'Memory store busy', detail=shown_error(exc),
                  fix='retry after the other operation finishes', stream=sys.stderr)
    else:
        return False
    return True


def main():
    """CLI entry: the global exception boundary around dispatch.

    A raw traceback reaching an operator is a defect: unexpected exceptions
    render one crash frame (type + message + log pointer) with the full
    traceback available under ``--debug``; Ctrl-C
    renders ``‒ Cancelled`` with the command's time and exits 130.
    ``SystemExit`` passes through — argparse usage errors (2) and verb return
    codes own their meaning.
    """
    from daecore.relay_support.environment import SCREEN_HANDOFF, capture_handoffs, handoff_value

    capture_handoffs()
    from daecore.relay_support.home_location import daecore_home
    from daecore.relay_support.home_rename import finish_interrupted_rename

    # A move that stopped between renaming the home and recording it is finished before anything
    # looks for the home; the launcher does the same, and a run from a source checkout has none.
    # A location record that cannot be read is left for the command to report.
    with contextlib.suppress(OSError, ValueError):
        finish_interrupted_rename(daecore_home())
    from daecore.daemon import operation_hooks

    operation_hooks.install()
    from daecore import exit_codes
    from daecore.cli.dispatch import _dispatch
    argv = sys.argv[1:]
    boundary = argv.index('--') if '--' in argv else len(argv)
    options, literals = argv[:boundary], argv[boundary:]
    debug = '--debug' in options
    # Delegated parsers also receive this global control. After --, it is data.
    sys.argv = [sys.argv[0], *(a for a in options if a != '--debug'), *literals]
    from daecore import term

    term.reset_interrupt_receipt()
    started = term.continue_screen(handoff_value(SCREEN_HANDOFF))
    # The handlers run inside the command's timing, so Cancelled reports its time.
    with term.command_timing(started):
        try:
            rc = _dispatch()
        except KeyboardInterrupt as exc:
            if not term.consume_interrupt_receipt():
                # A bare Ctrl-C carries no message; a BuildCancelled (cooperative
                # cancellation at a durable batch boundary) carries its state
                # guarantee — "candidate remains resumable" — which the operator
                # must see to know a rerun continues instead of restarting.
                term.cancelled(str(exc), stream=sys.stderr)
            rc = exit_codes.INTERRUPTED
        except SystemExit:
            # BaseException, so `except Exception` below would miss it anyway;
            # stated because passing usage codes through is the design, not luck.
            raise
        except Exception as exc:  # noqa: BLE001 — the boundary this exists to be
            if not _render_designed_failure(exc, term, debug=debug):
                from daecore.observability.crash_log import write_crash_log

                term.crash_frame(exc, log_pointer=write_crash_log(exc, sys.argv[1:]), stream=sys.stderr)
                if debug:
                    import traceback
                    traceback.print_exc()
            rc = exit_codes.FAILED
    sys.exit(rc)

