"""The CLI design system: one rendering facade for every foreground pass.

Two rendering tiers, chosen per stream at call time:

  - A capable interactive terminal (a TTY whose encoding is UTF-8, color not
    suppressed) gets glyphs (``✓``), ANSI color, and Rich-driven live regions
    (spinners, progress bars).
  - Everything else (legacy code pages, pipes, captured stderr, CI, the
    parent process capturing a child's stdout) degrades to ASCII (``+``) with
    no escape codes — a refresh must never crash over a glyph and a captured
    line must never carry stray escape sequences.

Capability verdicts are made HERE (`use_color`/`use_unicode`/`term_width`),
never by Rich; the plain tier renders through stdlib string composition and
never imports Rich at all, so MCP tools and hooks pay no import tax and emit
no decoration. Live regions (``task``/``Progress``) ride Rich internally —
one region per stream; a second concurrent region degrades to static lines
instead of fighting the first.

`NO_COLOR` forces the ASCII/plain tier; `FORCE_COLOR` forces the styled tier.
Status helpers (`header`/`step`/`summary`) default to **stdout** (they are the
command's result); `Progress`/`confirm`/prompts keep their **stderr**
default (progress and prompts).
"""
from __future__ import annotations

import math
import os
import re
import sys
import time
from typing import Any

_TRUTHY = {'1', 'true', 'yes', 'on'}

# Single-width ASCII stand-ins so a downgrade never shifts column alignment.
_ASCII = {
    '✓': '+', '✗': 'x', '‒': '-', '◆': '*', '✔': '*', '·': '-', '→': '->',
    '…': '...', '▲': '!', '⟳': '~', '⌛': '~', '—': '--', '▍': '|', '○': 'O',
    '│': '|',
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


def term_width(stream=None, *, default: int = 80, floor: int = 24) -> int:
    """Visible column count for ``stream``'s terminal, or ``default`` when unknown.

    Prefers the stream's OWN fd (a redirected stdout must not borrow the tty's
    width), then ``$COLUMNS``, then the controlling terminal. Clamped to ``floor``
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
                return max(floor, int(cols))
        except Exception:  # noqa: BLE001 — no fd / not a tty / bad COLUMNS: try next source
            continue
    return default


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


_STATUS = {
    'ok': ('✓', ('green',)),
    'fail': ('✗', ('red',)),
    'warn': ('▲', ('yellow',)),   # caution: applicable-but-degraded, distinct from skip
    'skip': ('‒', ('dim',)),      # not-applicable: muted, not a caution color
    'info': ('·', ('cyan',)),
}


# The flat-minimal register aligns elapsed/context to a row edge: the real
# terminal width, capped so ultra-wide terminals don't strand the right column
# far from its line, floored so a garbage width never collapses the gap.
_DESIGN_WIDTH = 80


def _row_width(stream) -> int:
    return max(40, min(term_width(stream), _DESIGN_WIDTH))


def _visible_len(text: str) -> int:
    """Column count of ``text`` with SGR escape codes stripped."""
    return len(_ANSI_RE.sub('', text))


def _align_right(left: str, right_part: str, stream) -> str:
    """``left`` + spaces + ``right_part`` pinned at the row edge (≥2-space gap)."""
    gap = _row_width(stream) - _visible_len(left) - _visible_len(right_part)
    return f'{left}{" " * max(2, gap)}{right_part}'


def header(title: str, subtitle: str | None = None, *, stream=None) -> None:
    """A blank line then a bold ``title`` with ``subtitle`` right-aligned dim.

    Flat-minimal register: hierarchy comes from weight and dimming alone — no
    accent mark, no border. The brand mark belongs to ``brand_banner`` (rare
    moments); everyday verbs stay typographic.
    """
    s = _resolve(stream)
    left = style(title, 'bold', stream=s)
    if subtitle:
        line = _align_right(left, style(subtitle, 'dim', stream=s), s)
    else:
        line = left
    s.write('\n' + line + '\n')
    s.flush()


def step(
    status: str,
    label: str,
    *,
    detail: str | None = None,
    elapsed: str | None = None,
    stream=None,
) -> None:
    """One step line: success is quiet, anomalies carry a glyph.

    ``status`` is ok | fail | warn | skip | info. An ``ok`` line renders as
    plain text with no glyph — the verb's terminal verdict (``summary``)
    carries the one success mark. Every other status prefixes its mark.
    ``detail`` renders as a dim ``— reason`` after the label; ``elapsed``
    right-aligns dim at the row edge.
    """
    s = _resolve(stream)
    if status == 'ok':
        body = f'  {label}'
    else:
        mark_ch, codes = _STATUS.get(status, ('·', ()))
        mark = style(glyph(mark_ch, s), *codes, stream=s)
        body = f'  {mark} {label}'
    if detail:
        body += ' ' + style(f'{glyph("—", s)} {detail}', 'dim', stream=s)
    line = _align_right(body, style(elapsed, 'dim', stream=s), s) if elapsed else body
    s.write(line.rstrip() + '\n')
    s.flush()


def fix_hint(command: str, *, stream=None) -> None:
    """The next-action line: ``    fix: <command>`` — accent label, dim command.

    The one convention every ``✗``/``▲`` with a remedy follows: the error
    itself names the exact command, so dependency ordering and repair are
    taught by the output rather than by documentation.
    """
    s = _resolve(stream)
    s.write('    ' + style('fix:', 'cyan', stream=s) + ' '
            + style(command, 'dim', stream=s) + '\n')
    s.flush()


def _wrap_text(text: str, width: int) -> list[str]:
    """Greedy word-wrap ``text`` to ``width`` visible columns.

    Breaks on spaces; a single token longer than ``width`` (a long path/URL) is
    hard-split so it still fits the column. Always returns at least one line.
    """
    if width <= 0 or len(text) <= width:
        return [text]
    lines: list[str] = []
    cur = ''
    for word in text.split(' '):
        while len(word) > width:
            if cur:
                lines.append(cur)
                cur = ''
            lines.append(word[:width])
            word = word[width:]
        if not cur:
            cur = word
        elif len(cur) + 1 + len(word) <= width:
            cur = f'{cur} {word}'
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    return lines


def report(rows, *, stream=None) -> None:
    """Aligned status rows — ``  ✓ label   detail`` — the checklist shape.

    Unlike step lines, every row keeps its status glyph: in a checklist the
    per-row state IS the data. Labels pad to one column; details render dim
    beside them. A detail too long for the line wraps with a hanging indent
    on an interactive terminal; a captured/redirected stream gets one
    un-wrapped line per row, so piped and CI output stays stable and
    grep-able. On a terminal too narrow for the aligned column the detail
    stacks beneath its label instead.

    ``rows`` is a sequence of ``(status, label, detail)``; ``status`` keys
    into the shared glyph/color map (ok | fail | warn | skip | info).
    """
    s = _resolve(stream)
    norm = [
        (st, str(label), '' if detail is None else str(detail))
        for st, label, detail in rows
    ]
    if not norm:
        return
    label_w = max(len(label) for _, label, _ in norm)
    try:
        is_tty = bool(s.isatty())
    except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
        is_tty = False
    # Geometry: '  ' + mark + ' ' + padded label + '  ' before the detail.
    value_col = label_w + 6
    cont_indent = ' ' * value_col
    tw = term_width(s)
    # Below this much room for the detail, the aligned two-column layout would
    # crush it into a few-char ribbon (long labels eat the width on a narrow
    # terminal). Fall back to a stacked layout so it stays readable at ANY width.
    _MIN_VALUE_W = 24
    stacked = is_tty and (tw - value_col) < _MIN_VALUE_W
    out: list[str] = []
    for st, label, detail in norm:
        mark_ch, codes = _STATUS.get(st, ('·', ()))
        mark = style(glyph(mark_ch, s), *codes, stream=s)
        # A label that alone overflows a narrow terminal is clipped so the
        # status line never soft-wraps under the glyph.
        lbl = _truncate(label, tw - 4) if (is_tty and 4 + len(label) > tw) else label
        if not detail:
            out.append(f'  {mark} {lbl}')
            continue
        if stacked:
            # Status + label on one line; the detail wraps onto indented
            # continuation lines below — no crushed right column.
            out.append(f'  {mark} {lbl}')
            indent = '      '
            vw = max(8, tw - len(indent))
            out.extend(indent + style(c, 'dim', stream=s) for c in _wrap_text(detail, vw))
            continue
        head = f'  {mark} {label.ljust(label_w)}  '
        value_w = max(16, tw - value_col) if is_tty else 0
        chunks = _wrap_text(detail, value_w) if value_w else [detail]
        out.append(head + style(chunks[0], 'dim', stream=s))
        out.extend(cont_indent + style(c, 'dim', stream=s) for c in chunks[1:])
    s.write('\n'.join(out) + '\n')
    s.flush()


def summary(text: str, *, elapsed: str | None = None, ok: bool = True, stream=None) -> None:
    """A blank line then the terminal verdict: bold ``✔ text`` (``✗`` when not
    ok) with the elapsed right-aligned dim — the one success glyph of a verb
    run in the quiet-success register."""
    s = _resolve(stream)
    mark = glyph('✔' if ok else '✗', s)
    codes = ('green', 'bold') if ok else ('red', 'bold')
    body = style(f'{mark} {text}', *codes, stream=s)
    line = _align_right(body, style(elapsed, 'dim', stream=s), s) if elapsed else body
    s.write('\n' + line + '\n')
    s.flush()


_SPIN_UNICODE = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'
_SPIN_ASCII = '|/-\\'

# One live region (spinner or bar) per stream. Rich raises on nested Live
# displays; a second concurrent region on the same stream degrades to static
# lines instead — a downgraded indicator beats a crashed verb.
_LIVE_STREAMS: set[int] = set()


def _acquire_live(stream) -> bool:
    key = id(stream)
    if key in _LIVE_STREAMS:
        return False
    _LIVE_STREAMS.add(key)
    return True


def _release_live(stream) -> None:
    _LIVE_STREAMS.discard(id(stream))


def _start_rich_spinner(stream, label: str):
    """A transient Rich spinner row: ``⠋ label  3.2s``. Returns (progress, task_id)."""
    from rich.progress import Progress as _RichProgress
    from rich.progress import ProgressColumn, SpinnerColumn
    from rich.text import Text

    from ._console import console_for

    class _Desc(ProgressColumn):
        def render(self, task):  # plain Text: labels may contain '[' (paths)
            return Text(str(task.description))

    class _Elapsed(ProgressColumn):
        def render(self, task):
            return Text(_fmt_secs(task.elapsed or 0.0), style='dim')

    rp = _RichProgress(
        SpinnerColumn('dots' if use_unicode(stream) else 'line', style='cyan'),
        _Desc(),
        _Elapsed(),
        console=console_for(stream),
        transient=True,
        refresh_per_second=10,
    )
    rp.start()
    task_id = rp.add_task(label, total=None)
    return rp, task_id


class _Task:
    """A live loading indicator for one blocking step, then a result line.

    On a capable terminal a transient Rich spinner animates ``⠋ label  3.2s``
    in place until the work finishes; on a captured/legacy stream it prints
    ``label …`` once and nothing more until the result. On exit (or an
    explicit ``stop``) the spinner line is cleared and replaced with a
    ``term.step`` result (``✓``/``✗``/``‒``).

    For BLOCKING work whose output is captured. Do not wrap a step that streams
    subprocess output to the same stream — the stream itself is the indicator,
    and the spinner's repaints would fight it.
    """

    def __init__(self, label: str, *, stream=None) -> None:
        self.label = label
        self._s = _resolve(stream)
        self._t0 = 0.0
        self._done = False
        self._animate = use_color(self._s)  # a color-capable TTY drives animation
        self._rich = None

    def __enter__(self) -> _Task:
        self._t0 = time.monotonic()
        if self._animate and _acquire_live(self._s):
            try:
                self._rich = _start_rich_spinner(self._s, self.label)
            except Exception:  # noqa: BLE001 — a broken spinner must never break the work
                _release_live(self._s)
                self._rich = None
        if self._rich is None:
            self._s.write(f'  {self.label} {glyph("…", self._s)}\n')
            self._s.flush()
        return self

    def stop(self, status: str = 'ok', *, detail: str | None = None) -> None:
        """End the spinner and render the result line. Idempotent."""
        if self._done:
            return
        self._done = True
        elapsed = _fmt_secs(time.monotonic() - self._t0)
        if self._rich is not None:
            rp, _ = self._rich
            try:
                rp.stop()  # transient=True clears the spinner line in place
            except Exception:  # noqa: BLE001 — teardown hiccups must not eat the result line
                pass
            finally:
                _release_live(self._s)
                self._rich = None
        step(status, self.label, detail=detail,
             elapsed=(elapsed if status != 'skip' else None), stream=self._s)

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop('fail' if exc_type is not None else 'ok',
                  detail='failed' if exc_type is not None else None)


def task(label: str, *, stream=None) -> _Task:
    """Context manager: a live loading spinner while the body runs, then a
    quiet result line. ``with term.task('reinstall daecore') as t: ...;
    t.stop(detail='deps unchanged')``. An unhandled exception renders
    ``✗ … failed``. See :class:`_Task` for when to use it (blocking, captured work)."""
    return _Task(label, stream=stream)


def _start_state_line(stream):
    """The shared morphing state row: ``⠋ <state>…  3.2s``.

    One live row for a whole phase group — the description and the per-state
    clock (``t0`` task field) are updated as states change, so operations
    flow through a single terminal line instead of stacking settled lines.
    """
    from rich.progress import Progress as _RichProgress
    from rich.progress import ProgressColumn, SpinnerColumn
    from rich.text import Text

    from ._console import console_for

    class _Desc(ProgressColumn):
        def render(self, task):  # plain Text: labels may contain '[' (paths)
            return Text(str(task.description))

    class _StateElapsed(ProgressColumn):
        def render(self, task):
            t0 = task.fields.get('t0')
            return Text(_fmt_secs(time.monotonic() - t0) if t0 else '', style='dim')

    rp = _RichProgress(
        SpinnerColumn('dots' if use_unicode(stream) else 'line', style='cyan'),
        _Desc(),
        _StateElapsed(),
        console=console_for(stream),
        transient=True,
        refresh_per_second=10,
    )
    rp.start()
    task_id = rp.add_task('', total=None, t0=time.monotonic())
    return rp, task_id


class _Phase:
    """One phase inside a :func:`phases` stream.

    Default on a capable TTY: the group's ONE live line morphs to this
    phase's label (spinner + per-state elapsed) and, on success, leaves no
    settled line — the verb's terminal verdict closes the group. With
    ``verbose`` each phase gets its own spinner and settles to a quiet line
    (plus queued ``detail`` lines). Captured/legacy streams always render
    the announce + settle record. On failure every tier expands: ``✗`` line
    with the reason, dim ``│``-prefixed captured tail, and a ``fix:`` next
    action.
    """

    def __init__(self, owner: _PhaseStream, label: str, settled: str | None) -> None:
        self._o = owner
        self.label = label
        self._settled = settled or label
        self._t0 = 0.0
        self._rich = None
        self._mode = 'plain'
        self._failed: tuple[str, list[str], str | None] | None = None
        self._details: list[str] = []

    def detail(self, text: str) -> None:
        """Queue a sub-step detail line — rendered dim under the settled line,
        and only with the stream's ``verbose`` flag on."""
        self._details.append(str(text))

    def fail(self, reason: str = '', *, tail=(), fix: str | None = None) -> None:
        """Mark this phase failed: ``reason`` on the ✗ line, ``tail`` as the
        dim captured output excerpt, ``fix`` as the next-action command."""
        self._failed = (reason, [str(t) for t in tail], fix)

    def __enter__(self) -> _Phase:
        self._t0 = time.monotonic()
        o, s = self._o, self._o._s
        self._mode = 'plain'
        if o._animate and not o._verbose:
            o._set_state(self.label)
            if o._live is not None:
                self._mode = 'shared'
        elif o._animate and _acquire_live(s):
            try:
                self._rich = _start_rich_spinner(s, f'{self.label}{glyph("…", s)}')
                self._mode = 'spinner'
            except Exception:  # noqa: BLE001 — a broken spinner must never break the work
                _release_live(s)
                self._rich = None
        if self._mode == 'plain':
            s.write(f'  {self.label} {glyph("…", s)}\n')
            s.flush()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        o, s = self._o, self._o._s
        elapsed = _fmt_secs(time.monotonic() - self._t0)
        if self._rich is not None:
            rp, _ = self._rich
            try:
                rp.stop()  # transient=True clears the spinner line in place
            except Exception:  # noqa: BLE001 — teardown hiccups must not eat the result
                pass
            finally:
                _release_live(s)
                self._rich = None
        if exc_type is not None and self._failed is None:
            msg = str(exc) if exc is not None else ''
            reason = f'{exc_type.__name__}: {msg}' if msg else exc_type.__name__
            self._failed = (reason, [], None)
        if self._failed is not None:
            o._clear_live()  # nothing may render beneath an active live row
            reason, tail, fix = self._failed
            step('fail', self.label, detail=(reason or None), elapsed=elapsed, stream=s)
            bar = glyph('│', s)
            for t in tail:
                s.write('    ' + style(f'{bar} {t}', 'dim', stream=s) + '\n')
            if fix:
                fix_hint(fix, stream=s)
            s.flush()
            return False
        if self._mode == 'shared':
            # Quiet single-line mode: the shared row simply morphs to the
            # next state; the terminal verdict carries the total.
            return False
        step('ok', self._settled, elapsed=elapsed, stream=s)
        if o._verbose:
            for d in self._details:
                s.write('    ' + style(d, 'dim', stream=s) + '\n')
        s.flush()
        return False


class _PhaseStream:
    """Grouped live phase lines for a mutating verb.

    Default on a capable TTY: ONE live line that morphs through the group's
    states and leaves no per-state record. ``verbose`` settles each state to
    its own line. Captured/legacy streams keep the full announce + settle
    record — logs need what the eye only glimpsed.
    """

    def __init__(self, *, stream=None, verbose: bool = False) -> None:
        self._s = _resolve(stream)
        self._verbose = verbose
        self._animate = use_color(self._s)
        self._live = None  # the shared morphing row: (progress, task_id)

    def _set_state(self, label: str) -> None:
        """Morph the shared row to ``label`` (starting it on first use);
        degrade to the plain announce tier when the stream is contended or
        the row breaks — never let rendering break the work."""
        if self._live is None:
            if not _acquire_live(self._s):
                self._animate = False
                return
            try:
                self._live = _start_state_line(self._s)
            except Exception:  # noqa: BLE001
                _release_live(self._s)
                self._live = None
                self._animate = False
                return
        rp, tid = self._live
        try:
            rp.update(tid, description=f'{label}{glyph("…", self._s)}',
                      t0=time.monotonic())
        except Exception:  # noqa: BLE001 — a broken update must never break the work
            pass

    def _clear_live(self) -> None:
        if self._live is None:
            return
        rp, _ = self._live
        try:
            rp.stop()  # transient=True clears the row in place
        except Exception:  # noqa: BLE001 — teardown must not eat what follows
            pass
        finally:
            _release_live(self._s)
            self._live = None

    def phase(self, label: str, settled: str | None = None) -> _Phase:
        """Open one phase: ``with ph.phase('fetching latest version',
        settled='fetched latest version'): ...``. Conditional phases simply
        aren't opened — nothing renders for work that doesn't run."""
        return _Phase(self, label, settled)

    def __enter__(self) -> _PhaseStream:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._clear_live()
        return None


def phases(*, stream=None, verbose: bool = False) -> _PhaseStream:
    """The grouped live phase stream for a mutating verb.

    On a capable TTY the group owns ONE live line: each state morphs through
    it in place (spinner + per-state elapsed) and settles nothing — the
    verb's terminal verdict closes the group with the total. ``verbose``
    settles each state to its own quiet line with ``detail`` sub-lines.
    A failure expands on every tier: the failing state's ``✗`` line, its dim
    captured tail, and a ``fix:`` next action. Captured streams always get
    the announce + settle record — no escapes, no repaints.

    While the group's row is live, do not write directly to the stream
    between phases (same caveat as :class:`_Task`): route interstitial lines
    through ``detail`` or render them after the group settles.
    """
    return _PhaseStream(stream=stream, verbose=verbose)


def _truncate(text: str, width: int, ell: str = '…') -> str:
    """Clip ``text`` to ``width`` visible columns, ellipsizing if it overflows."""
    if width <= 0:
        return ''
    if len(text) <= width:
        return text
    if width <= len(ell):
        return text[:width]
    return text[:width - len(ell)] + ell


def panel(
    title: str,
    rows,
    *,
    title_styles=('bold',),
    label_styles=('dim',),
    stream=None,
) -> None:
    """A flat titled block: a bold title, then aligned ``label  value`` rows.

    The box border is retired (flat-minimal register) — hierarchy comes from
    weight and dimming. Each row is ``(label, value)`` or ``(label, value,
    value_styles)``; the third element colors just that value (e.g. green
    ``ready`` / red ``down``). Labels render dim and right-align to one
    column; values clamp to the terminal width with ``…``.
    """
    s = _resolve(stream)
    ell = '…' if use_unicode(s) else '...'
    norm = [
        (str(r[0]), str(r[1]), tuple(r[2]) if len(r) >= 3 and r[2] else ())
        for r in rows
    ]
    label_w = max((len(k) for k, _, _ in norm), default=0)
    tw = term_width(s)
    t = _truncate(str(title), max(8, tw - 1), ell)
    out = ['', style(t, *title_styles, stream=s)]
    for k, v, vstyles in norm:
        prefix = f'  {k.rjust(label_w)}  '
        v_clipped = _truncate(v, max(0, tw - len(prefix)), ell)
        out.append(
            style(prefix, *label_styles, stream=s)
            + (style(v_clipped, *vstyles, stream=s) if vstyles else v_clipped)
        )
    s.write('\n'.join(out) + '\n')
    s.flush()


def _fmt_secs(seconds: float) -> str:
    if seconds >= 60:
        m, s = divmod(int(round(seconds)), 60)
        return f'{m}m {s:02d}s'
    return f'{seconds:.1f}s'


def _fmt_eta_coarse(seconds: float) -> str:
    if seconds < 5:
        return ''
    if seconds < 60:
        return f'~{int(round(seconds / 5) * 5)}s'
    if seconds < 3600:
        return f'~{max(1, int(round(seconds / 60)))} min'
    total_minutes = int(round(seconds / 60))
    hours, minutes = divmod(total_minutes, 60)
    return f'~{hours}h {minutes}m'


def format_duration_ms_with_seconds(raw: Any, *, placeholder: str = '?') -> str:
    """Render milliseconds with a seconds equivalent for non-technical readers."""
    if raw is None:
        return placeholder
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return placeholder
    if not math.isfinite(value) or value < 0:
        return placeholder
    return f'{value:.0f} ms ({value / 1000.0:.2f}s)'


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
    """Legacy alias for :func:`panel` with the historical **stderr** default.

    Same flat titled block (one shape for the whole CLI): dim labels, width
    clamp, degradation. Kept as a name because the stderr default differs
    from ``panel``'s stdout default.
    """
    panel(title, rows, stream=(stream if stream is not None else sys.stderr))


# Progress-bar cells — statusline-matched: binary ▮/▯ cells, no partials,
# no caps. Fill carries the cyan accent (green is outcomes-only); the
# remainder is dim.
_BAR_FILLED = '▮'
_BAR_EMPTY = '▯'
_ANSI_RE = re.compile('\x1b\\[[0-9;]*m')  # strip SGR codes when measuring width


def _bar(done: int, total: int, width: int, *, stream=None) -> str:
    """A proportional bar of visible width ``width``.

    Capable UTF-8 terminals get statusline-style cells — accent-tinted ``▮``
    fill, dim ``▯`` remainder. Everything else (legacy code page, pipe,
    captured stream) degrades to ``[####....]`` with no color, so the width
    is stable and nothing leaks escape codes."""
    frac = max(0.0, min(1.0, (done / total) if total > 0 else 0.0))
    if use_unicode(stream):
        whole = min(width, int(round(frac * width)))
        filled = style(_BAR_FILLED * whole, 'cyan', stream=stream)
        rest = style(_BAR_EMPTY * (width - whole), 'dim', stream=stream)
        return f'{filled}{rest}'
    filled = int(frac * width)
    return f"[{'#' * filled}{'.' * (width - filled)}]"


def _start_rich_bar(stream, label: str, total: int, width: int):
    """A transient Rich bar row: ``⠹ label ▮▮▮▯▯▯ 62% ~2 min note``.

    The spinner column keeps the line visibly alive at ~10 fps even when the
    work rate stalls a phase — a frozen line reads as "done". Returns
    ``(progress, task_id)``; the caller feeds real progress via ``update``.
    """
    from rich.progress import Progress as _RichProgress
    from rich.progress import ProgressColumn, SpinnerColumn
    from rich.text import Text

    from ._console import console_for

    class _Desc(ProgressColumn):
        def render(self, task):  # plain Text: labels may contain '[' (paths)
            return Text(str(task.description), no_wrap=True, overflow='ellipsis')

    class _Pct(ProgressColumn):
        def render(self, task):
            pct = int(task.completed * 100 // task.total) if task.total else 0
            return Text(f'{pct:3d}%')

    class _CoarseEta(ProgressColumn):
        def render(self, task):
            elapsed = task.elapsed or 0.0
            if elapsed <= 0 or not task.completed or not task.total:
                return Text('')
            rate = task.completed / elapsed
            remaining = task.total - task.completed
            if rate <= 0 or remaining <= 0:
                return Text('')
            return Text(_fmt_eta_coarse(remaining / rate), style='dim')

    class _Note(ProgressColumn):
        def render(self, task):
            # Truncate, never wrap: a long note must not break the bar row
            # onto a second line (the bug the note channel exists to fix).
            return Text(str(task.fields.get('note') or ''), style='yellow',
                        no_wrap=True, overflow='ellipsis')

    class _Cells(ProgressColumn):
        # Statusline-matched ▮/▯ cells (this tier is UTF-8 by construction);
        # accent fill, dim remainder — green stays reserved for outcomes.
        def render(self, task):
            frac = (task.completed / task.total) if task.total else 0.0
            whole = min(width, int(round(max(0.0, min(1.0, frac)) * width)))
            cells = Text(_BAR_FILLED * whole, style='cyan')
            cells.append(_BAR_EMPTY * (width - whole), style='dim')
            return cells

    rp = _RichProgress(
        SpinnerColumn('dots' if use_unicode(stream) else 'line', style='cyan'),
        _Desc(),
        _Cells(),
        _Pct(),
        _CoarseEta(),
        _Note(),
        console=console_for(stream),
        transient=True,
        refresh_per_second=10,
    )
    rp.start()
    task_id = rp.add_task(label, total=total, note='')
    return rp, task_id


class Progress:
    """Render a live progress bar on ``stream``.

    A color-capable UTF-8 TTY gets a continuously-animated single line —
    ``⠹ label ▮▮▮▯▯▯ 62%  ~2 min`` — a transient Rich region whose spinner
    keeps the bar visibly alive even when a phase stalls (a frozen line reads
    as "done"). Bar and ETA reflect real progress fed through ``update``.
    A plain TTY gets an in-place bar refreshed on change (throttled by
    ``min_interval``, no spinner). Non-TTY streams stay machine-friendly: one
    sparse line per ``milestone_pct`` boundary (``label: 25% (250/1000)``),
    no carriage returns. ``close()`` stops the animation, prints a step-style
    ``✓`` result line on TTYs, and preserves the old ``label: done/total in
    elapsed`` record for non-TTY streams.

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
        min_interval: float = 0.2,
    ) -> None:
        self.label = label
        self.total = max(0, int(total))
        self.stream = stream if stream is not None else sys.stderr
        # Fit the bar to the terminal so the whole line (spinner+label+bar+pct+eta)
        # never wraps on a narrow terminal — a wrapped bar reads as broken. Floor
        # at 6 cells so it stays a recognizable bar; never widen past the request.
        self.width = max(6, min(width, term_width(self.stream) - (len(label) + 20)))
        self.milestone_pct = max(1, int(milestone_pct))
        self.min_interval = min_interval
        self._start = time.monotonic()
        self._last_render = 0.0
        self._next_milestone = self.milestone_pct
        self._last_line_len = 0
        self._last_frame_key: tuple[int, str] | None = None
        self._done = 0
        self._note = ''
        self._closed = False
        try:
            self._tty = bool(self.stream.isatty())
        except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
            self._tty = False
        self._color_tty = self._tty and use_color(self.stream) and use_unicode(self.stream)
        self._rich = None

    def _eta(self, elapsed: float) -> str:
        """A coarse ETA string, or empty until a useful sample exists."""
        if elapsed <= 0 or self._done <= 0:
            return ''
        rate = self._done / elapsed
        remaining = self.total - self._done
        return _fmt_eta_coarse(remaining / rate) if (rate > 0 and remaining > 0) else ''

    def _render_line(self, pct: int, eta: str) -> str:
        """Static (plain-TTY) frame: ``label  ▕bar▏  62%  ~2 min`` (no spinner)."""
        bar = _bar(self._done, self.total, self.width, stream=self.stream)
        parts = [self.label, bar, f'{pct:3d}%']
        if eta:
            parts.append(eta)
        return self._with_note('  '.join(parts))

    def _with_note(self, line: str) -> str:
        """Ride the transient note on the SAME line as the bar, truncated to fit
        the terminal, so a throttle/status message updates in place instead of
        breaking the bar onto a new line. Dropped (not wrapped) when there is no
        room — a missing note beats a broken-looking bar."""
        if not self._note:
            return line
        avail = term_width(self.stream) - len(_ANSI_RE.sub('', line)) - 2
        if avail < 4:
            return line
        return line + '  ' + style(_truncate(self._note, avail), 'yellow', stream=self.stream)

    def _ensure_rich(self) -> None:
        """Start the transient Rich bar once; degrade on a contended stream.

        When another live region already owns this stream (Rich is one region
        per console), this instance drops to sparse milestone lines — static
        output that cannot fight the active region's repaints.
        """
        if self._rich is not None or self._closed:
            return
        if not _acquire_live(self.stream):
            self._color_tty = False
            self._tty = False
            return
        try:
            self._rich = _start_rich_bar(
                self.stream, self.label.strip(), self.total, self.width)
        except Exception:  # noqa: BLE001 — a broken bar must never break the work
            _release_live(self.stream)
            self._rich = None
            self._color_tty = False
            self._tty = False

    def set_note(self, text: str) -> None:
        """Set a short transient status (e.g. a RAM-throttle notice) shown on the
        SAME bar line, updating in place — never a new line that freezes the bar.
        A color TTY repaints via its animation thread; a plain TTY on the next
        ``update``. A non-TTY stream has no live bar to break, so a changed note
        prints once as a sparse line. ``''`` clears the note."""
        text = (text or '').strip()
        if text == self._note:
            return
        self._note = text
        if self._rich is not None:
            rp, task_id = self._rich
            try:
                rp.update(task_id, note=text)
            except Exception:  # noqa: BLE001 — a note must never break ingest
                pass
            return
        if not self._tty and text:
            try:
                self.stream.write(f'{self.label.strip()}: {text}\n')
                self.stream.flush()
            except Exception:  # noqa: BLE001 — a note must never break ingest
                pass

    def update(self, done: int) -> None:
        if self._closed or self.total <= 0:
            return
        self._done = min(int(done), self.total)
        if self._color_tty:
            self._ensure_rich()
            if self._rich is not None:
                rp, task_id = self._rich
                try:
                    rp.update(task_id, completed=self._done, note=self._note)
                except Exception:  # noqa: BLE001 — rendering must never break the work
                    pass
                return
            # _ensure_rich degraded this instance; fall through to the
            # static tiers below on this and every later update.
        pct = self._done * 100 // self.total
        if self._tty:
            now = time.monotonic()
            eta = self._eta(now - self._start)
            frame_key = (pct, eta)
            is_final = self._done == self.total
            if (
                not is_final
                and (
                    frame_key == self._last_frame_key
                    or now - self._last_render < self.min_interval
                )
            ):
                return
            self._last_render = now
            self._last_frame_key = frame_key
            line = self._render_line(pct, eta)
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

    def close(self, status: str = 'ok') -> None:
        if self._closed or self.total <= 0:
            self._closed = True
            return
        self._closed = True
        if self._rich is not None:
            rp, _ = self._rich
            try:
                rp.stop()  # transient=True clears the bar line in place
            except Exception:  # noqa: BLE001 — teardown must not eat the result line
                pass
            finally:
                _release_live(self.stream)
                self._rich = None
        elapsed = _fmt_secs(time.monotonic() - self._start)
        if self._tty:
            if not self._color_tty and self._last_line_len:
                self.stream.write('\r' + (' ' * self._last_line_len) + '\r')
                self.stream.flush()
            step(status, self.label.strip(),
                 detail=('failed' if status == 'fail' else None),
                 elapsed=elapsed, stream=self.stream)
        else:
            state = 'failed' if status == 'fail' else f'{self._done}/{self.total}'
            self.stream.write(f'{self.label}: {state} in {elapsed}\n')
            self.stream.flush()

    def __enter__(self) -> Progress:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # A non-null exc_type means the wrapped work raised — render failure, not
        # a green success line, so a failed embed/classify can't read as done.
        self.close('fail' if exc_type is not None else 'ok')


# Submodule surfaces re-exported at the bottom: they import primitives from
# this package, so they must load after every primitive above is defined.
from ._brand import brand_banner as brand_banner  # noqa: E402
from ._errors import aborted as aborted  # noqa: E402
from ._errors import crash_frame as crash_frame  # noqa: E402
from ._errors import degraded as degraded  # noqa: E402
from ._errors import precondition as precondition  # noqa: E402
from ._prompt import ask as ask  # noqa: E402
from ._prompt import choose as choose  # noqa: E402
from ._prompt import typed_confirm as typed_confirm  # noqa: E402
