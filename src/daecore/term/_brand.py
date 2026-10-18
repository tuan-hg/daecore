"""The quiet Daecore wordmark closing successful interactive install and update flows.

The wordmark has no separate emblem. Capable terminals render the tracked
``D A E C ◈ R E`` name in accent cyan; legacy code pages replace the core
glyph with ``O``. It sits inside the flow, directly above the closing result
rows and aligned with their labels. The tagline follows it once, on a device's
first setup. Captured, piped, and CI streams receive the rows alone so machine
output never acquires decoration.
"""
from __future__ import annotations

import sys

from .capabilities import glyph
from .rendering import panel

TAGLINE = 'one local-first memory shared across your AI agents'


def brand_panel(rows, *, tagline: bool = False, stream=None) -> bool:
    """Show a successful flow's closing ``rows``. Interactive output puts the
    wordmark above them, and the tagline beneath it when asked. Returns
    whether the wordmark was shown."""
    s = stream if stream is not None else sys.stdout
    try:
        interactive = bool(s.isatty())
    except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
        interactive = False
    if not interactive:
        panel('', rows, stream=s)
        return False
    # The two-space indent matches the rows' label column.
    panel(f'  D A E C {glyph("◈", s)} R E', rows, title_styles=('cyan', 'bold'),
          subtitle=f'  {TAGLINE}' if tagline else None, stream=s)
    return True


__all__ = ['TAGLINE', 'brand_panel']
