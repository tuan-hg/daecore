"""The quiet Daecore wordmark closing successful interactive install and update flows.

The banner has no separate emblem. Capable terminals render the tracked
``D A E C ◉ R E`` name in accent cyan; legacy code pages replace the core
glyph with ``O``. The tagline follows the wordmark once, on a device's first
setup. Captured, piped, and CI streams remain silent so machine output never
acquires decoration.
"""
from __future__ import annotations

import sys

from .capabilities import style, use_unicode
from .rendering import block, paragraph
from .safety import safe_text

TAGLINE = 'one local-first memory for your AI agents'


def _version() -> str:
    from daecore import __version__
    return __version__


def _wordmark(stream) -> str:
    core = '◉' if use_unicode(stream) else 'O'
    return style(f'D A E C {core} R E', 'cyan', 'bold', stream=stream)


def brand_banner(*, version: str | None = None, tagline: bool = False, stream=None) -> None:
    """Render the one-line Daecore wordmark, and the tagline beneath it when
    asked, only to interactive output."""
    s = stream if stream is not None else sys.stdout
    try:
        if not bool(s.isatty()):
            return
    except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
        return

    ver = safe_text(version if version is not None else _version())
    ver_part = ('   ' + style(f'v{ver}', 'dim', stream=s)) if ver else ''
    block('', stream=s)
    paragraph(_wordmark(s) + ver_part, indent=2, stream=s, styled=True)
    if tagline:
        paragraph(style(TAGLINE, 'dim', stream=s), indent=2, stream=s, styled=True)


__all__ = ['TAGLINE', 'brand_banner']
