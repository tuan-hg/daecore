"""Shared store access, JSON projection, and failure-rendering helpers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from daecore import term
from daecore.cli import data, exit_codes


def _memory_store(args, config=None):
    import daecore.cli.memory_commands as _pkg
    from daecore.memory import MemoryStore

    return MemoryStore(config if config is not None else _pkg._load_config(args))


def _registered_workspace_for(root: Path):
    """Return the registered workspace containing ``root``, if any.

    Repo-anchored maintenance artifacts must never fall back to an arbitrary
    launch directory. Registry read failures propagate so mutating callers can
    name the broken authority instead of reporting it as an absent workspace.
    """
    from daecore.workspace.registry import load_registry_cached

    return load_registry_cached().workspace_for_path(root)


def _record_json(record) -> dict:
    return record.to_dict()


def _render_atomic_write_interrupt(
    exc: data.AtomicWriteInterrupted,
    path: Path,
    *,
    noun: str,
) -> int:
    cleanup = (
        'temporary output removed'
        if exc.cleanup_complete
        else 'temporary output may remain'
    )
    if exc.publication_state == 'not_published':
        term.aborted(
            f'prior output preserved at {path}; {cleanup}',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    if exc.publication_state == 'published':
        detail = f'{noun} published before interruption; {cleanup}'
    else:
        detail = f'publication state unknown for {path}; {cleanup}'
    term.aborted(detail, stream=sys.stderr)
    term.fix_hint(f'inspect {path} before retrying', stream=sys.stderr)
    return exit_codes.INTERRUPTED


def _write_explicit_output(path: Path, text: str, *, verb: str) -> int:
    """Write one caller-selected output without exposing a torn destination."""
    try:
        data.write_text_atomic(path, text)
    except data.AtomicWriteInterrupted as exc:
        return _render_atomic_write_interrupt(exc, path, noun='output')
    except KeyboardInterrupt:
        term.aborted(
            f'output write interrupted at {path}; publication state unknown',
            stream=sys.stderr,
        )
        term.fix_hint(f'inspect {path} before retrying', stream=sys.stderr)
        return exit_codes.INTERRUPTED
    except data.AtomicPublishBusyError as exc:
        term.step(
            'fail', 'output publication busy', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint(f'daecore memory {verb} --help', stream=sys.stderr)
        return exit_codes.FAILED
    except data.AtomicPublishCleanupError as exc:
        term.step(
            'fail', 'output published but temporary-file cleanup failed',
            detail=str(exc), stream=sys.stderr,
        )
        term.fix_hint(f'inspect {path} before retrying', stream=sys.stderr)
        return exit_codes.FAILED
    except data.DirectorySyncError as exc:
        term.step(
            'fail', 'output published but directory sync failed', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint(f'inspect {path} before retrying', stream=sys.stderr)
        return exit_codes.FAILED
    except OSError as exc:
        term.step(
            'fail', 'output could not be written', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint(f'daecore memory {verb} --help', stream=sys.stderr)
        return exit_codes.FAILED
    term.header(f'Memory {verb.replace("-", " ")}', stream=sys.stdout)
    term.summary(f'wrote {path}', stream=sys.stdout)
    return exit_codes.OK


def _load_golden_cases(path: Path, loader) -> tuple[list[dict] | None, int]:
    try:
        return loader(path), exit_codes.OK
    except (OSError, ValueError) as exc:
        term.step(
            'fail', 'memory golden set missing or invalid', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore memory bootstrap-golden', stream=sys.stderr)
        return None, exit_codes.FAILED


def _load_context_bundle(path: Path) -> tuple[object | None, int]:
    try:
        return json.loads(path.read_text(encoding='utf-8')), exit_codes.OK
    except (OSError, ValueError) as exc:
        term.step(
            'fail', 'context bundle missing or invalid', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore memory capture-context', stream=sys.stderr)
        return None, exit_codes.FAILED


def _render_store_busy(exc: BaseException, retry_command: str) -> int:
    term.step('fail', 'memory store busy', detail=str(exc), stream=sys.stderr)
    term.fix_hint(retry_command, stream=sys.stderr)
    return exit_codes.FAILED


def _render_store_io_failure(exc: OSError, retry_command: str) -> int:
    term.step(
        'fail',
        'memory store I/O failed',
        detail=f'{exc}; write outcome may be partial',
        stream=sys.stderr,
    )
    term.fix_hint(retry_command, stream=sys.stderr)
    return exit_codes.FAILED


def _render_write_refused(exc: ValueError, retry_command: str) -> int:
    """Render a declared write-policy refusal (e.g. the content ceiling).

    A refusal is an expected outcome, so it must not reach the dispatch
    boundary's crash frame, which is reserved for defects.
    """
    term.step(
        'fail',
        'memory write refused',
        detail=f'{exc}; nothing was written',
        stream=sys.stderr,
    )
    term.fix_hint(retry_command, stream=sys.stderr)
    return exit_codes.FAILED


def _render_store_preview_io_failure(exc: OSError, retry_command: str) -> int:
    term.step(
        'fail',
        'memory preview I/O failed',
        detail=f'{exc}; preview requested no state changes',
        stream=sys.stderr,
    )
    term.fix_hint(retry_command, stream=sys.stderr)
    return exit_codes.FAILED
