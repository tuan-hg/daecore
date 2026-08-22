"""Shared review-diff rendering and durable publication for merge engines.

The five format engines parse and splice very differently, and that stays
theirs. What was genuinely identical — building the compact review diff, and
writing the resolved payload through a same-directory temporary — sat copied
five times, and the copies had begun to drift.

Publication contract, matching what the engines did before and what
:func:`daecore.setup.execute.apply_plans` already reports on:

- payload bytes are the plan's text encoded UTF-8, unchanged. The engines
  normalise newlines while planning, and the old ``write_text(...,
  newline='\\n')`` performed no translation on the way out, so this is
  byte-identical rather than a second normalisation pass;
- a new file is created with the process default mode. This deliberately does
  not use :func:`tempfile.mkstemp`, whose 0600 would quietly make every managed
  hook owner-only on POSIX, and deliberately does not copy a predecessor's
  mode, which the previous implementation also did not do;
- failure raises ``OSError``. ``apply_plans`` turns that into a ``failed``
  outcome, so a boolean-returning helper would report a failed publication as
  success; and
- the predecessor is left byte-identical on failure, and the temporary is
  removed. The replace itself is atomic and retried on the brief Windows
  sharing violations an indexer or antivirus can cause.
"""
from __future__ import annotations

import difflib
import os
import stat
import time
import uuid
from pathlib import Path

from daecore._atomic_file import _fsync_parent, _replace_with_retry

_PUBLISH_TEMP_GRACE_SECONDS = 24 * 60 * 60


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


def _sweep_stale_temps(path: Path) -> None:
    """Best-effort cleanup of crashed publications for this exact target."""
    prefix = f'.{path.name}.'
    suffix = '.daecore-tmp'
    legacy_name = path.with_suffix(path.suffix + suffix).name
    cutoff = time.time() - _PUBLISH_TEMP_GRACE_SECONDS
    try:
        candidates = tuple(path.parent.iterdir())
    except OSError:
        return
    for candidate in candidates:
        if not (
            candidate.name == legacy_name
            or (
                candidate.name.startswith(prefix)
                and candidate.name.endswith(suffix)
            )
        ):
            continue
        try:
            metadata = candidate.lstat()
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_mtime > cutoff:
                continue
            candidate.unlink()
        except OSError:
            continue


def publish_text(path: Path, payload: str) -> None:
    """Durably publish ``payload`` to ``path``; raise ``OSError`` on failure.

    The temporary name carries the process id and a random identity rather
    than the old fixed ``<name>.daecore-tmp``: concurrent publications and a
    reused process id cannot share scratch bytes. A later publication removes
    only regular scratch files for this exact target that have been idle for a
    day; active work, symlinks, directories, and other targets are untouched.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    _sweep_stale_temps(path)
    tmp = path.with_name(
        f'.{path.name}.{os.getpid()}.{uuid.uuid4().hex}.daecore-tmp'
    )
    try:
        with open(tmp, 'wb') as handle:
            handle.write(payload.encode('utf-8'))
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(tmp, path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass  # the residue is reported through the raised failure
        raise
    _fsync_parent(path)


__all__ = ['publish_text', 'render_diff']
