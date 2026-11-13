"""Carry a real daemon's boot log into the report of a test that started it.

A hosted run deletes each test's temporary home, so a daemon that never became
ready leaves no evidence of how far its startup got unless the failure report
holds the log.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from daecore.relay_support.startup_files import boot_log_path

_TAIL_CHARS = 6000


@contextmanager
def boot_log_on_failure(home: Path) -> Iterator[None]:
    """Add the end of ``home``'s daemon boot log to any exception raised inside the block."""
    try:
        yield
    except Exception as exc:
        exc.add_note(_boot_log_tail(home))
        raise


def _boot_log_tail(home: Path) -> str:
    path = boot_log_path(home)
    try:
        text = path.read_text(encoding='utf-8', errors='replace')
    except OSError as exc:
        return f'daemon boot log unreadable at {path}: {exc}'
    return f'daemon boot log {path} (last {_TAIL_CHARS} characters):\n{text[-_TAIL_CHARS:]}'
