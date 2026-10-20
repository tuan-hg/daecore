"""Terminal capability verdicts: color, unicode, width, and glyph/style tiers.

Every rendering decision starts here. Verdicts are made per stream at call
time (`use_color`/`use_unicode`/`term_width`), never by Rich; the plain tier
renders through stdlib string composition. Legacy encodings use ASCII; UTF-8
streams keep Unicode independently of whether color is enabled.
"""
from __future__ import annotations

import os
import sys
import time

_TRUTHY = {'1', 'true', 'yes', 'on'}

def live_width(stream=None) -> int:
    """Use the terminal width with two spare cells against implicit wrapping."""
    return term_width(stream) - 2


class LiveDimensions:
    """Cache the viewport for wrapping and safe repainting, at most 4 Hz."""

    def __init__(self, stream) -> None:
        self._stream = stream
        self._width = live_width(stream)
        self.height = term_height(stream)
        self._next_probe = time.monotonic() + 0.25

    def read(self) -> int:
        now = time.monotonic()
        if now >= self._next_probe:
            self._width = live_width(self._stream)
            self.height = term_height(self._stream)
            self._next_probe = now + 0.25
        return self._width

# ASCII stand-ins for streams which cannot encode the Unicode vocabulary.
_ASCII = {
    '✓': '+', '✗': 'x', '‒': '-', '◆': '*', '·': '-', '→': '->',
    '…': '...', '▲': '!', '⟳': '~', '⌛': '~', '—': '--', '▍': '|', '○': 'O',
    '│': '|', '┌': '+', '└': '+', '◇': 'o', '●': '*', '─': '-', '■': '#',
    '↑': '^', '↓': 'v', '◈': 'O',
}

_CODES = {
    'reset': '0', 'bold': '1', 'dim': '2',
    'red': '31', 'green': '32', 'yellow': '33',
    'blue': '34', 'magenta': '35', 'cyan': '36',
}


def _resolve(stream):
    return stream if stream is not None else sys.stdout


def use_color(stream=None) -> bool:
    """True when ANSI color is safe on ``stream`` (a TTY, color not disabled)."""
    if os.environ.get('NO_COLOR'):
        return False
    if (os.environ.get('FORCE_COLOR', '').strip().lower() in _TRUTHY):
        return True
    s = _resolve(stream)
    try:
        return bool(s.isatty())
    except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
        return False


def use_unicode(stream=None) -> bool:
    """True when ``stream`` can encode the box/status glyphs (UTF-8)."""
    enc = (getattr(_resolve(stream), 'encoding', '') or '').lower()
    return 'utf' in enc


def term_width(stream=None, *, default: int = 80) -> int:
    """Visible column count for ``stream``'s terminal, or ``default`` when unknown.

    Prefers the stream's OWN fd (a redirected stdout must not borrow the tty's
    width), then ``$COLUMNS``, then the controlling terminal. Clamped to 24 columns
    so a tiny/garbage value never collapses a panel or bar to nothing."""
    s = _resolve(stream)
    for getter in (
        lambda: os.get_terminal_size(s.fileno()).columns,
        lambda: int(os.environ['COLUMNS']),
        lambda: os.get_terminal_size().columns,
    ):
        try:
            cols = getter()
            if cols and cols > 0:
                return max(24, int(cols))
        except Exception:  # noqa: BLE001 — no fd / not a tty / bad COLUMNS: try next source
            continue
    return default


def term_height(stream=None) -> int:
    """Viewport rows; a live region taller than this must become scrollback."""
    s = _resolve(stream)
    for getter in (
        lambda: os.get_terminal_size(s.fileno()).lines,
        lambda: int(os.environ['LINES']),
        lambda: os.get_terminal_size().lines,
    ):
        try:
            rows = getter()
            if rows > 0:
                return int(rows)
        except Exception:  # noqa: BLE001 - missing fd or dimension uses the next source
            continue
    return 25


_vt_enabled = False


def enable_windows_vt() -> None:
    """Best-effort enable of ANSI/VT processing on a legacy Windows console.

    Modern Windows Terminal (and conhost on Win10 1809+) usually has VT on, but a
    legacy conhost renders raw escape codes without ENABLE_VIRTUAL_TERMINAL_PROCESSING.
    Idempotent, Windows-only, fail-soft -- call once from the CLI entrypoint so every
    foreground command's color works. No-op off Windows or when ctypes is absent."""
    global _vt_enabled
    if _vt_enabled or os.name != 'nt':
        return
    _vt_enabled = True
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        for handle_id in (-11, -12):  # STD_OUTPUT_HANDLE, STD_ERROR_HANDLE
            handle = kernel32.GetStdHandle(handle_id)
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:  # noqa: BLE001 — VT enable is best-effort cosmetics
        pass


def glyph(ch: str, stream=None) -> str:
    """The glyph as-is on a UTF-8 stream, else its ASCII stand-in."""
    return ch if use_unicode(stream) else _ASCII.get(ch, ch)


def style(text: str, *names: str, stream=None) -> str:
    """Wrap ``text`` in the named ANSI styles, or return it plain off-color."""
    if not names or not use_color(stream):
        return text
    seq = ';'.join(_CODES[n] for n in names if n in _CODES)
    return f'\x1b[{seq}m{text}\x1b[0m' if seq else text


def arrow(stream=None) -> str:
    """The ``→`` transition glyph (ASCII ``->`` fallback)."""
    return glyph('→', stream)
