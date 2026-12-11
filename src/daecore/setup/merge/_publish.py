"""Shared review-diff rendering and durable publication for merge engines.

The five format engines parse and splice very differently, and that stays
theirs. What was genuinely identical — building the compact review diff, and
writing the resolved payload through an owned same-volume temporary — sat copied
five times, and the copies had begun to drift.

Publication contract, matching what the engines did before and what
:func:`daecore.setup.execute.apply_plans` already reports on:

- payload bytes are the plan's text encoded UTF-8, unchanged. The engines
  normalise newlines while planning, and the old ``write_text(...,
  newline='\\n')`` performed no translation on the way out, so this is
  byte-identical rather than a second normalisation pass;
- a new file is private to the user. Replacements preserve the predecessor's
  POSIX access mode, including executable hook bits, without temporarily
  exposing retained host configuration under a broader staging mode;
- failure raises ``OSError``. ``apply_plans`` turns that into a ``failed``
  outcome, so a boolean-returning helper would report a failed publication as
  success;
- the predecessor is left byte-identical on failure. An interrupted or locked
  temporary remains owned until cleanup can remove it. The replace itself is atomic and retried on the brief Windows
  sharing violations an indexer or antivirus can cause; and
- the target must still be the plan's preimage when the write happens: the
  bytes it was planned against, or absent for a new file. A save that lands
  while the payload is staged raises ``SetupError`` and is kept. Without a
  compare-and-swap rename this narrows that window to the rename itself.
"""
from __future__ import annotations

import difflib
import os
import stat
from collections.abc import Callable
from pathlib import Path

from daecore._atomic_file import publish_bytes
from daecore.exception_text import SINCE_REVIEW
from daecore.operation_files import PreimageChanged, require_preimage

from .types import SetupError


class StaleTarget(SetupError):
    """A write lost its file to another program: the file no longer holds the bytes it was planned over."""

    def __init__(self, subject: str) -> None:
        super().__init__(f'it was {SINCE_REVIEW[subject]}')
        self.subject = subject


def write_latest(settle: Callable[[], Callable[[], None] | None], *, attempts: int = 1) -> bool:
    """Write one planned change to a file; ``False`` when nothing needed writing.

    ``settle`` reads the file, checks that the change still applies to what it read, and returns a
    write that publishes only over exactly those bytes, or ``None`` when nothing needs writing. A
    write that loses the file to another program raises ``StaleTarget``. With ``attempts`` above one,
    the change is settled again on the newer bytes; when every attempt loses, the file never held
    still long enough, which ``StaleTarget('busy')`` says.
    """
    for remaining in reversed(range(attempts)):
        write = settle()
        if write is None:
            return False
        try:
            write()
        except StaleTarget:
            if not remaining:
                if attempts > 1:
                    raise StaleTarget('busy') from None
                raise
        else:
            return True
    raise ValueError('a write needs at least one attempt')


def render_diff(before: str, after: str) -> str:
    """Compact unified diff (3 lines of context) for setup review output."""
    return '\n'.join(difflib.unified_diff(
        before.splitlines(keepends=False),
        after.splitlines(keepends=False),
        fromfile='before',
        tofile='after',
        n=3,
        lineterm='',
    ))


def publish_text(path: Path, payload: str, *, preimage: str | None) -> None:
    """Durably publish ``payload`` to ``path``; raise ``OSError`` on failure.

    ``preimage`` is the SHA-256 of the bytes the plan was computed against, or
    ``None`` when the target did not exist. Work leases protect current
    temporaries through publication and cleanup. Old temporary-looking files
    have no such ownership proof and are preserved.
    """
    data = payload.encode('utf-8')
    if preimage is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not publish_bytes(path, data, overwrite=False, mode=0o600):
            raise _stale('existence')
        return
    try:
        mode = 0o600
        if os.name != 'nt':
            try:
                info = path.lstat()
            except FileNotFoundError as exc:
                raise _stale('existence') from exc
            if not stat.S_ISREG(info.st_mode):
                raise OSError('setup target is not a regular file')
            mode = stat.S_IMODE(info.st_mode) & 0o777
        publish_bytes(path, data, mode=mode, replaces=preimage)
    except PreimageChanged as exc:
        raise _stale(exc.subject) from exc


def remove_file(path: Path, *, preimage: str) -> None:
    """Remove ``path`` only while it still holds the bytes the plan approved."""
    try:
        require_preimage(path, preimage)
    except PreimageChanged as exc:
        raise _stale(exc.subject) from exc
    path.unlink()


def _stale(subject: str) -> StaleTarget:
    return StaleTarget(subject)


__all__ = ['StaleTarget', 'publish_text', 'remove_file', 'render_diff', 'write_latest']
