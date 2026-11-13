"""The daemon's diagnostic notes: best-effort lines on standard error, never command results."""
from __future__ import annotations

import sys

from daecore import term
from daecore.relay_support.diagnostics import stderr_note


def daemon_note(status: str, label: str, *, detail=None) -> None:
    """Daemon diagnostics are best-effort notes, never terminal command results.
    Each starts with the mark a command step shows for its status."""
    text = f'{label}: {detail}' if detail else label
    stderr_note(f'{term.status_mark(status, sys.stderr)} {text}', bounded=True)
