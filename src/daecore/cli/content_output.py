"""Flush a local content result only while its exclusion state still holds."""
from __future__ import annotations

import sys
from contextlib import ExitStack

from daecore.memory.publication import content_handoff, current_stamp


def emit_content(render, unavailable, *, stamp=None):
    """Preserve the caller's outcome while withholding an obsolete disclosure."""
    stamp = stamp or current_stamp()
    with ExitStack() as resources:
        try:
            allowed = stamp is not None and resources.enter_context(content_handoff(stamp))
        except Exception:  # noqa: BLE001 - unavailable proof never authorizes content
            allowed = False
        result = (render if allowed else unavailable)()
        sys.stdout.flush()
        sys.stderr.flush()
        return result
