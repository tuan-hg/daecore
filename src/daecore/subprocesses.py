"""Platform controls and bounded diagnostics for child processes."""
from __future__ import annotations

import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

FAILURE_LOGS_KEPT = 5


def failure_output(transcript) -> str:
    """Keep complete failed-command output on disk and return a bounded tail.

    Each failure gets its own path so a later setup error cannot overwrite a
    compiler log. Empty output produces no log. Diagnostic failures never hide
    the command's error; callers still own its exit/timeout handling.
    """
    import os
    import shutil

    from daecore import paths

    length = transcript.seek(0, os.SEEK_END)
    if not length:
        return ''
    transcript.seek(max(0, length - 4000))
    tail = transcript.read().decode('utf-8', errors='replace').replace('\r\n', '\n').strip()
    incomplete = None
    try:
        directory = paths.home() / 'update-errors'
        directory.mkdir(parents=True, exist_ok=True)
        transcript.seek(0)
        with NamedTemporaryFile(prefix=f'failure-{time.time_ns():020d}-', suffix='.log',
                                dir=directory, delete=False) as destination:
            incomplete = Path(destination.name)
            shutil.copyfileobj(transcript, destination)
            log = destination.name
        location = f'Full output: {log}'
    except Exception as exc:  # Diagnostic paths cannot replace the subprocess failure.
        if incomplete is not None:
            with suppress(OSError):
                incomplete.unlink(missing_ok=True)
        location = f'Full output could not be saved: {exc}'
    else:
        # Retention is best effort, independent of reporting the saved output.
        with suppress(OSError):
            logs = sorted(directory.glob('failure-*.log'), reverse=True)
            for obsolete in logs[FAILURE_LOGS_KEPT:]:
                obsolete.unlink(missing_ok=True)
    return '\n'.join(part for part in (tail, location) if part)


def no_window_kwargs() -> dict[str, int]:
    """Prevent a background child from allocating a Windows console window."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


__all__ = ["failure_output", "no_window_kwargs"]
