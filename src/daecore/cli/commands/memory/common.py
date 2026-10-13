"""Shared store access and failure-rendering helpers."""
from __future__ import annotations

import sys

from daecore import exit_codes, term


def _memory_store():
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore

    return MemoryStore(load_config())


def _render_store_busy(exc: BaseException, retry_command: str) -> int:
    term.step('fail', 'memory store busy', detail=str(exc), stream=sys.stderr)
    term.fix_hint(retry_command, stream=sys.stderr)
    return exit_codes.FAILED


def _render_store_io_failure(exc: BaseException, retry_command: str) -> int:
    term.step(
        'fail',
        'memory store I/O failed',
        detail=f'{exc}; write outcome may be partial',
        stream=sys.stderr,
    )
    term.fix_hint(retry_command, stream=sys.stderr)
    return exit_codes.FAILED
