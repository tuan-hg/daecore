"""Shared store access and failure-rendering helpers."""
from __future__ import annotations

import sys

from daecore import exit_codes, term


def _memory_store():
    from daecore.config import load_config
    from daecore.inference.memory_budget import pin_gpu_reserve_mb
    from daecore.memory.store import MemoryStore

    config = load_config()
    pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
    return MemoryStore(config)


def _render_store_busy(exc: BaseException, retry_command: str) -> int:
    term.step('fail', 'Memory store busy', detail=str(exc), stream=sys.stderr)
    term.fix_hint(retry_command, stream=sys.stderr)
    return exit_codes.FAILED


def _render_store_io_failure(exc: BaseException, retry_command: str) -> int:
    term.step(
        'fail',
        'Memory store I/O failed',
        detail=f'{exc}; write outcome may be partial',
        stream=sys.stderr,
    )
    term.fix_hint(retry_command, stream=sys.stderr)
    return exit_codes.FAILED
