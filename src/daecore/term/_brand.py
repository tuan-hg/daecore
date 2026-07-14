"""The quiet Daecore wordmark used for install and update receipts.

The banner has no separate emblem. Capable terminals render the tracked
``D A E C ◉ R E`` name in accent cyan; legacy code pages replace the core
glyph with ``O``. Captured, piped, and CI streams remain silent so machine
output never acquires decoration.
"""
from __future__ import annotations

import sys

from . import style, use_unicode


def _version() -> str:
    try:
        from daecore._version import __version__
        return __version__
    except Exception:  # noqa: BLE001 — the banner must never crash a flow
        return ''


def _wordmark(stream) -> str:
    core = '◉' if use_unicode(stream) else 'O'
    return style(f'D A E C {core} R E', 'cyan', 'bold', stream=stream)


def brand_banner(
    *,
    version: str | None = None,
    tagline: str = 'local-first agent context layer',
    monogram: bool = False,
    compact: bool = False,
    stream=None,
) -> None:
    """Render the Daecore wordmark. Silent off-TTY; never raises.

    ``monogram`` and ``compact`` remain accepted as compatibility inputs for
    older callers, but no longer select a separate logo.
    """
    del monogram, compact
    s = stream if stream is not None else sys.stdout
    try:
        if not bool(s.isatty()):
            return
    except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
        return

    ver = version if version is not None else _version()
    ver_part = ('   ' + style(f'v{ver}', 'dim', stream=s)) if ver else ''
    lines = [
        '',
        f'  {_wordmark(s)}{ver_part}',
        f'  {style(tagline, "dim", stream=s)}',
        '',
    ]
    s.write('\n'.join(lines) + '\n')
    s.flush()


__all__ = ['brand_banner']
