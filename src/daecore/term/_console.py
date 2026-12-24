"""The Rich seam — the only place a Console is constructed.

Capability verdicts stay OURS: `use_color`/`use_unicode`/`term_width` decide
the tier, and the Console is forced to match. Rich must never re-detect
(its heuristics differ — e.g. a missing ``file.encoding`` reads as UTF-8-
capable, which would break the ASCII tier), so every knob that lets Rich
consult the environment or the real handles is pinned off.

Rich imports lazily and ONLY here: the plain/piped tier of every primitive
renders through the stdlib path without touching this module, keeping MCP
and hook stdout free of the import tax (pinned by test).
"""
from __future__ import annotations

import threading

from .capabilities import LiveDimensions, term_width, use_color, use_unicode


def console_for(stream, *, width: int | None = None, height: int | None = None, interactive: bool | None = None):
    """A Rich Console bound to ``stream``, obeying the detected capability verdicts."""
    from rich.console import Console

    color = use_color(stream)
    console_width = term_width(stream) if width is None else max(1, int(width))
    return Console(
        file=stream,
        force_terminal=color if interactive is None else interactive,
        no_color=not color,
        width=console_width,
        height=height,
        highlight=False,   # data safety: never auto-colorize numbers/paths
        markup=False,      # '[...]' in labels/paths must never be eaten
        emoji=False,
        safe_box=not use_unicode(stream),
        legacy_windows=False,  # VT is owned by enable_windows_vt()
        _environ={},           # NO_COLOR/FORCE_COLOR were already honored by use_color
    )


def live_row(stream, drawn, signature):
    """A Rich region that redraws ``drawn(width)`` in place, twenty times a second, at the terminal's width now.

    A row taller than the terminal cannot be erased, because its top has scrolled away. Its text is then
    written once for each ``signature()``, above an empty region, until it fits again.
    """
    from rich.live import Live
    from rich.text import Text

    viewport = LiveDimensions(stream)
    # Rich probes the OS if either dimension is absent, even for .width reads.
    console = console_for(stream, width=viewport.read(), height=viewport.height)

    class Row(Live):
        _written = None

        def refresh(self):
            try:
                self._redraw()
            except Exception:
                if threading.current_thread() is not self._refresh_thread:
                    raise
                # Nobody waits for this thread. The work's next change meets the same fault and handles it.
                self._refresh_thread.stop()

        def _redraw(self):
            with self._lock:
                console.width, console.height = viewport.read(), viewport.height
                frame = Text.from_ansi(drawn(console.width), no_wrap=True)
                if len(console.render_lines(frame, pad=False)) < console.height:
                    self._written = None
                    self.update(frame, refresh=False)
                    super().refresh()
                    return
                self.update('', refresh=False)
                super().refresh()
                if (key := (console.width, signature())) != self._written:
                    self._written = key
                    console.print(frame)

    return Row(console=console, refresh_per_second=20, transient=True, redirect_stdout=False, redirect_stderr=False,
               vertical_overflow='visible')


__all__ = ['console_for', 'live_row']
