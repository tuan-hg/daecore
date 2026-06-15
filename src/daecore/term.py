"""Dependency-free terminal output for foreground CLI passes.

Two rendering tiers, chosen per stream at call time:

  - A capable interactive terminal (a TTY whose encoding is UTF-8, color not
    suppressed) gets glyphs (``✓``) and ANSI color.
  - Everything else (legacy code pages, pipes, captured stderr, CI, the
    parent process capturing a child's stdout) degrades to ASCII (``+``) with
    no escape codes — a refresh must never crash over a glyph and a captured
    line must never carry stray escape sequences.

`NO_COLOR` forces the ASCII/plain tier; `FORCE_COLOR` forces the styled tier.
Status helpers (`header`/`step`/`summary`) default to **stdout** (they are the
command's result); `Progress`/`confirm`/`render_panel` keep their **stderr**
default (progress and prompts).
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time

_TRUTHY = {'1', 'true', 'yes', 'on'}

# Single-width ASCII stand-ins so a downgrade never shifts column alignment.
_ASCII = {'✓': '+', '✗': 'x', '‒': '-', '◆': '*', '✔': '*', '·': '-', '→': '->', '…': '...'}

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


_STATUS = {
    'ok': ('✓', ('green',)),
    'fail': ('✗', ('red',)),
    'skip': ('‒', ('yellow',)),
    'info': ('·', ('cyan',)),
}


def header(title: str, subtitle: str | None = None, *, stream=None) -> None:
    """A blank line then ``◆ title  subtitle`` (subtitle dimmed)."""
    s = _resolve(stream)
    mark = style(glyph('◆', s), 'cyan', 'bold', stream=s)
    line = f'{mark} {style(title, "bold", stream=s)}'
    if subtitle:
        line += '  ' + style(subtitle, 'dim', stream=s)
    s.write('\n' + line + '\n')
    s.flush()


def step(
    status: str,
    label: str,
    *,
    detail: str | None = None,
    elapsed: str | None = None,
    label_width: int = 30,
    stream=None,
) -> None:
    """One status line: ``  ✓ label            elapsed  detail``.

    ``status`` is ok | fail | skip | info. ``label`` is padded to
    ``label_width`` so elapsed/detail line up into columns across steps.
    """
    s = _resolve(stream)
    mark_ch, codes = _STATUS.get(status, ('·', ()))
    mark = style(glyph(mark_ch, s), *codes, stream=s)
    padded = label.ljust(label_width) if (elapsed or detail) else label
    line = f'  {mark} {padded}'
    if elapsed:
        line += '  ' + style(elapsed.rjust(7), 'dim', stream=s)
    if detail:
        line += '  ' + style(detail, 'dim', stream=s)
    s.write(line.rstrip() + '\n')
    s.flush()


def summary(text: str, *, elapsed: str | None = None, ok: bool = True, stream=None) -> None:
    """A blank line then a bold ``✔ text  elapsed`` footer (✗ when not ok)."""
    s = _resolve(stream)
    mark = glyph('✔' if ok else '✗', s)
    codes = ('green', 'bold') if ok else ('red', 'bold')
    line = '\n' + style(f'{mark} {text}', *codes, stream=s)
    if elapsed:
        line += '  ' + style(elapsed, 'dim', stream=s)
    s.write(line + '\n')
    s.flush()


_SPIN_UNICODE = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'
_SPIN_ASCII = '|/-\\'


class _Task:
    """A live loading indicator for one blocking step, then a result line.

    On a capable terminal a background thread animates ``⠋ label  3.2s`` in place
    (carriage-return only) until the work finishes; on a captured/legacy stream
    it prints ``label …`` once and nothing more until the result. On exit (or an
    explicit ``stop``) the spinner line is cleared and replaced with a
    ``term.step`` result (``✓``/``✗``/``‒``).

    For BLOCKING work whose output is captured. Do not wrap a step that streams
    subprocess output to the same stream — the stream itself is the indicator,
    and the spinner's carriage returns would fight it.
    """

    def __init__(self, label: str, *, stream=None) -> None:
        self.label = label
        self._s = _resolve(stream)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self._done = False
        self._animate = use_color(self._s)  # a color-capable TTY drives animation
        self._frames = _SPIN_UNICODE if use_unicode(self._s) else _SPIN_ASCII

    def __enter__(self) -> '_Task':
        self._t0 = time.monotonic()
        if self._animate:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        else:
            self._s.write(f'  {self.label} {glyph("…", self._s)}\n')
            self._s.flush()
        return self

    def _loop(self) -> None:
        i = 0
        while not self._stop.is_set():
            frame = self._frames[i % len(self._frames)]
            el = _fmt_secs(time.monotonic() - self._t0)
            line = (f'  {style(frame, "cyan", stream=self._s)} {self.label}  '
                    f'{style(el, "dim", stream=self._s)}')
            self._s.write('\r' + line + '\x1b[K')
            self._s.flush()
            i += 1
            self._stop.wait(0.1)

    def stop(self, status: str = 'ok', *, detail: str | None = None) -> None:
        """End the spinner and render the result line. Idempotent."""
        if self._done:
            return
        self._done = True
        elapsed = _fmt_secs(time.monotonic() - self._t0)
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self._animate:
            self._s.write('\r\x1b[K')  # clear the spinner line in place
            self._s.flush()
        step(status, self.label, detail=detail,
             elapsed=(elapsed if status != 'skip' else None), stream=self._s)

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop('fail' if exc_type is not None else 'ok',
                  detail='failed' if exc_type is not None else None)


def task(label: str, *, stream=None) -> _Task:
    """Context manager: a live loading spinner while the body runs, then a
    ``✓/✗`` result line. ``with term.task('reinstall daecore') as t: ...;
    t.stop(detail='deps unchanged')``. An unhandled exception renders
    ``✗ … failed``. See :class:`_Task` for when to use it (blocking, captured work)."""
    return _Task(label, stream=stream)


_BOX = {'tl': '╭', 'tr': '╮', 'bl': '╰', 'br': '╯', 'h': '─', 'v': '│', 'ml': '├', 'mr': '┤'}
_BOX_ASCII = {'tl': '+', 'tr': '+', 'bl': '+', 'br': '+', 'h': '-', 'v': '|', 'ml': '+', 'mr': '+'}


def panel(
    title: str,
    rows,
    *,
    title_styles=('cyan', 'bold'),
    border_styles=('dim',),
    stream=None,
) -> None:
    """A rounded box with a styled title and aligned ``label  value`` rows.

    Values are rendered plain (no embedded ANSI) so the box width is measured
    correctly; the title and border carry the color. Downgrades to an ASCII box
    with no color on a legacy/captured stream — the same content, safely.
    """
    s = _resolve(stream)
    box = _BOX if use_unicode(s) else _BOX_ASCII
    rows = list(rows)
    label_w = max((len(str(k)) for k, _ in rows), default=0)
    body = [f'{str(k).rjust(label_w)}  {v}' for k, v in rows]
    inner = max([len(title), *(len(line) for line in body), 0]) + 2

    def edge(left, right):
        return style(left + box['h'] * inner + right, *border_styles, stream=s)

    def row(text, styles=()):
        v = style(box['v'], *border_styles, stream=s)
        return f'{v} {style(text.ljust(inner - 1), *styles, stream=s)}{v}'

    out = [edge(box['tl'], box['tr']), row(title, title_styles)]
    if body:
        out.append(edge(box['ml'], box['mr']))
        out.extend(row(line) for line in body)
    out.append(edge(box['bl'], box['br']))
    s.write('\n'.join(out) + '\n')
    s.flush()


def _fmt_secs(seconds: float) -> str:
    if seconds >= 60:
        m, s = divmod(int(round(seconds)), 60)
        return f'{m}m {s:02d}s'
    return f'{seconds:.1f}s'


def confirm(
    prompt: str,
    *,
    default: bool = False,
    assume_yes: bool = False,
    stream=None,
    input_fn=None,
) -> bool:
    """Ask a yes/no question on the terminal. ASCII-only, dependency-free.

    `assume_yes` (the `--yes` flag) returns True without prompting. On a
    non-interactive stream WITHOUT `assume_yes` and without an injected
    `input_fn`, this raises `RuntimeError` rather than hang on a dead stdin —
    the caller is expected to surface "pass --yes to proceed". `input_fn` is
    an injection seam for tests; when set, the TTY check is skipped.
    """
    out = stream if stream is not None else sys.stderr
    if assume_yes:
        return True
    if input_fn is None:
        try:
            is_tty = bool(sys.stdin.isatty())
        except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
            is_tty = False
        if not is_tty:
            raise RuntimeError(
                'refusing to prompt for confirmation on a non-interactive '
                'stream; pass --yes to proceed without confirmation'
            )
        input_fn = input
    suffix = '[Y/n]' if default else '[y/N]'
    out.write(f'{prompt} {suffix} ')
    out.flush()
    raw = (input_fn() or '').strip().lower()
    if not raw:
        return default
    return raw in ('y', 'yes')


def render_panel(title: str, rows, *, stream=None) -> None:
    """Print a boxed ASCII summary panel: a title bar + aligned label/value rows.

    `rows` is a sequence of `(label, value)` pairs. Labels are right-aligned to
    a common width; the box widens to the longest line. ASCII-only so it never
    crashes over a glyph on a legacy console code page.
    """
    out = stream if stream is not None else sys.stderr
    rows = list(rows)
    label_w = max((len(str(k)) for k, _ in rows), default=0)
    lines = [f'{str(k).rjust(label_w)} : {v}' for k, v in rows]
    inner = max([len(title), *(len(line) for line in lines), 0])
    bar = '+' + '-' * (inner + 2) + '+'
    out.write(bar + '\n')
    out.write('| ' + title.ljust(inner) + ' |\n')
    out.write(bar + '\n')
    for line in lines:
        out.write('| ' + line.ljust(inner) + ' |\n')
    out.write(bar + '\n')
    out.flush()


# Progress-bar glyphs. The leading partial cell gives eighth-of-a-cell
# resolution so the bar advances smoothly instead of in whole-block jumps.
_BAR_FULL = '█'
_BAR_EMPTY = '░'
_BAR_EIGHTHS = ' ▏▎▍▌▋▊▉'  # index 1..7 = 1/8..7/8 of a cell (0 = none)
_ANSI_RE = re.compile('\x1b\\[[0-9;]*m')  # strip SGR codes when measuring width


def _bar(done: int, total: int, width: int, *, stream=None) -> str:
    """A proportional bar of visible width ``width``.

    Capable UTF-8 terminals get block glyphs with eighth-cell resolution —
    green fill, dim remainder, inside thin ``▕ ▏`` caps. Everything else
    (legacy code page, pipe, captured stream) degrades to ``[####....]`` with
    no color, so the width is stable and nothing leaks escape codes."""
    frac = max(0.0, min(1.0, (done / total) if total > 0 else 0.0))
    if use_unicode(stream):
        cells = frac * width
        whole = int(cells)
        eighths = int(round((cells - whole) * 8))
        if eighths == 8:
            whole, eighths = whole + 1, 0
        whole = min(whole, width)
        lead = _BAR_EIGHTHS[eighths] if (eighths and whole < width) else ''
        empties = width - whole - (1 if lead else 0)
        filled = style(_BAR_FULL * whole + lead, 'green', stream=stream)
        rest = style(_BAR_EMPTY * max(0, empties), 'dim', stream=stream)
        return f'▕{filled}{rest}▏'
    filled = int(frac * width)
    return f"[{'#' * filled}{'.' * (width - filled)}]"


class Progress:
    """Render a live progress bar on ``stream``.

    Capable TTYs get an in-place bar — ``label ▕████░░░▏ 62% 3601/5815 240/s
    ETA 9s`` — refreshed in place (carriage return), throttled to
    ``min_interval`` seconds, with rate and ETA once enough samples exist.
    Non-TTY streams stay machine-friendly: one sparse line per ``milestone_pct``
    boundary (``label: 25% (250/1000)``), no carriage returns. ``close()``
    always prints a final ``label: done/total in elapsed`` record.

    A zero ``total`` renders nothing — callers may construct unconditionally
    and let empty work pass silently.
    """

    def __init__(
        self,
        label: str,
        total: int,
        *,
        stream=None,
        width: int = 24,
        milestone_pct: int = 10,
        min_interval: float = 0.1,
    ) -> None:
        self.label = label
        self.total = max(0, int(total))
        self.stream = stream if stream is not None else sys.stderr
        self.width = width
        self.milestone_pct = max(1, int(milestone_pct))
        self.min_interval = min_interval
        self._start = time.monotonic()
        self._last_render = 0.0
        self._next_milestone = self.milestone_pct
        self._last_line_len = 0
        self._done = 0
        self._closed = False
        try:
            self._tty = bool(self.stream.isatty())
        except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
            self._tty = False

    def _rate_eta(self, elapsed: float) -> tuple[str, str]:
        """``(rate, eta)`` display strings, or empties until a sample exists."""
        if elapsed <= 0 or self._done <= 0:
            return '', ''
        rate = self._done / elapsed
        rate_s = f'{rate:.0f}/s' if rate >= 10 else f'{rate:.1f}/s'
        remaining = self.total - self._done
        eta = _fmt_secs(remaining / rate) if (rate > 0 and remaining > 0) else ''
        return rate_s, eta

    def _render_line(self, elapsed: float, pct: int) -> str:
        bar = _bar(self._done, self.total, self.width, stream=self.stream)
        parts = [self.label, bar, f'{pct:3d}%', f'{self._done}/{self.total}']
        rate_s, eta = self._rate_eta(elapsed)
        if rate_s:
            parts.append(rate_s)
        if eta:
            parts.append(f'ETA {eta}')
        return '  '.join(parts)

    def update(self, done: int) -> None:
        if self._closed or self.total <= 0:
            return
        self._done = min(int(done), self.total)
        pct = self._done * 100 // self.total
        if self._tty:
            now = time.monotonic()
            if self._done < self.total and now - self._last_render < self.min_interval:
                return
            self._last_render = now
            line = self._render_line(now - self._start, pct)
            # Measure VISIBLE width (ANSI-stripped) so the pad that erases a
            # longer previous frame isn't thrown off by color escape codes.
            visible = len(_ANSI_RE.sub('', line))
            pad = ' ' * max(0, self._last_line_len - visible)
            self._last_line_len = visible
            self.stream.write(f'\r{line}{pad}')
            self.stream.flush()
        elif pct >= self._next_milestone or self._done == self.total:
            while self._next_milestone <= pct:
                self._next_milestone += self.milestone_pct
            self.stream.write(
                f'{self.label}: {pct}% ({self._done}/{self.total})\n'
            )
            self.stream.flush()

    def close(self) -> None:
        if self._closed or self.total <= 0:
            self._closed = True
            return
        self._closed = True
        elapsed = _fmt_secs(time.monotonic() - self._start)
        line = f'{self.label}: {self._done}/{self.total} in {elapsed}'
        if self._tty:
            pad = ' ' * max(0, self._last_line_len - len(line))
            self.stream.write(f'\r{line}{pad}\n')
        else:
            self.stream.write(f'{line}\n')
        self.stream.flush()

    def __enter__(self) -> 'Progress':
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
