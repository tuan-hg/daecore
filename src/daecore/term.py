"""Dependency-free terminal progress for long-running foreground passes.

Interactive streams get a single in-place updating bar (carriage return
only — no cursor repositioning, so a resized window degrades gracefully).
Non-interactive streams (daemon logs, CI, captured stderr) get sparse
milestone lines instead, keeping logs readable without thousands of
rewrites. Output is ASCII-only: a refresh must never crash over a glyph
on a legacy console code page.
"""
from __future__ import annotations

import sys
import time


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


class Progress:
    """Render ``label [#####....] 62% (3601/5815)`` on ``stream``.

    ``update(done)`` is throttled to ``min_interval`` seconds on TTYs; on
    non-TTY streams a line is emitted only when progress crosses the next
    ``milestone_pct`` boundary. ``close()`` always prints a final line with
    the elapsed time so both modes leave a durable completion record.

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
            filled = self.width * self._done // self.total
            bar = '#' * filled + '.' * (self.width - filled)
            line = f'{self.label} [{bar}] {pct:3d}% ({self._done}/{self.total})'
            pad = ' ' * max(0, self._last_line_len - len(line))
            self._last_line_len = len(line)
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
