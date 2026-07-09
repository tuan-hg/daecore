"""The brand moment — a one-shot banner for first install and update receipts.

Terminal translation of the Daecore identity, two weights:

  - The DC monogram (``monogram=True``, day-0 install): the official mark
    rasterized to braille-dot pixels from the logo artwork — the D closing to
    a point and the C's notch interlocking at center. Pre-rendered constant;
    reproducible by thresholding the logo raster at luminance 128 and mapping
    2×4 pixel blocks onto U+2800-range cells.
  - The density ramp (default, recurring moments like update receipts):
    memory materializing, fading dim → bright cyan.

The wordmark ``D A E C ○ R E`` (wide-tracked, ring-O) stays monochrome bold
like the print logo; cyan remains the single system accent.

Interactive-TTY only: the banner is pure chrome, so a piped, captured, or CI
stream gets nothing (C1 — data surfaces never carry decoration). The ramp
degrades to ASCII on non-UTF-8 terminals; the monogram has no ASCII form and
falls back to the ramp banner there.
"""
from __future__ import annotations

import sys

from . import style, use_unicode

_RAMP = '⠁⠃⠇⡇⣇⣧⣷⣿'
_RAMP_ASCII = '.:+##'

# The official DC mark, 24px tall — rasterized from the logo artwork with
# slit-preserving sampling (a dot stays OFF when the thin dark diagonal
# crosses its source rect), so the mark's signature — the two diagonal
# slit-lines interlocking at center — survives the downscale.
_MONOGRAM = (
    '⣿⣿⣿⣿⣿⣿⣿⣿⣿⣶⣶⣤⡀⠀⠀⢀⣤⣶⣶⣿⣿⣿⣿⣿⣿⣿⠟⠁',
    '⣿⣿⡏⠉⠉⠉⠉⠉⠉⠉⠙⢿⣿⣄⢠⣿⡿⠋⠉⠉⠉⠉⠉⠉⠉⠁⠀⠀',
    '⣿⣿⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀⢻⣿⣆⠛⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀',
    '⣿⣿⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀⣤⠻⣿⣦⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀',
    '⣿⣿⣇⣀⣀⣀⣀⣀⣀⣀⣠⣾⣿⠃⠹⣿⣷⣄⣀⣀⣀⣀⣀⣀⣀⣀⣀⡀',
    '⣿⣿⣿⣿⣿⣿⣿⣿⣿⠿⠿⠋⠁⠀⠀⠈⠛⠿⠿⣿⣿⣿⣿⣿⣿⡿⠋⠀',
)


def _version() -> str:
    try:
        from daecore._version import __version__
        return __version__
    except Exception:  # noqa: BLE001 — the banner must never crash a flow
        return ''


def _gradient_ramp(stream) -> str:
    """The density ramp, shaded dim → plain → bold cyan (a luminosity fade)."""
    chars = _RAMP if use_unicode(stream) else _RAMP_ASCII
    n = len(chars)
    out = []
    for i, ch in enumerate(chars):
        if i < n // 3:
            out.append(style(ch, 'cyan', 'dim', stream=stream))
        elif i < (2 * n) // 3:
            out.append(style(ch, 'cyan', stream=stream))
        else:
            out.append(style(ch, 'cyan', 'bold', stream=stream))
    return ''.join(out)


def _wordmark(stream) -> str:
    """``D A E C ○ R E`` — tracked uppercase, ring-O, monochrome bold."""
    ring = '○' if use_unicode(stream) else 'O'
    return style(f'D A E C {ring} R E', 'bold', stream=stream)


def brand_banner(
    *,
    version: str | None = None,
    tagline: str = 'local-first agent context layer',
    monogram: bool = False,
    stream=None,
) -> None:
    """Render the Daecore banner. Silent off-TTY; never raises.

    ``monogram=True`` is the day-0 weight (first install): the exact DC mark.
    The default is the quiet ramp for recurring moments (update receipts).
    """
    s = stream if stream is not None else sys.stdout
    try:
        if not bool(s.isatty()):
            return
    except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
        return
    ver = version if version is not None else _version()
    ver_part = ('   ' + style(f'v{ver}', 'dim', stream=s)) if ver else ''

    if monogram and use_unicode(s):
        mark = [style(row, 'bold', stream=s) for row in _MONOGRAM]
        lines = ['', f'  {mark[0]}', f'  {mark[1]}']
        lines.append(f'  {mark[2]}   {_wordmark(s)}{ver_part}')
        lines.append(f'  {mark[3]}   {style(tagline, "dim", stream=s)}')
        lines.extend(f'  {row}' for row in mark[4:])
        lines.append('')
        s.write('\n'.join(lines) + '\n')
        s.flush()
        return

    ramp_plain_len = len(_RAMP if use_unicode(s) else _RAMP_ASCII)
    indent = ' ' * (2 + ramp_plain_len + 2)  # tagline aligns under the wordmark
    lines = [
        '',
        f'  {_gradient_ramp(s)}  {_wordmark(s)}{ver_part}',
        indent + style(tagline, 'dim', stream=s),
        '',
    ]
    s.write('\n'.join(lines) + '\n')
    s.flush()


__all__ = ['brand_banner']
