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

from .capabilities import LiveWidth, term_width, use_color, use_unicode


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


def progress_for(stream, *columns, **options):
    """Resize live rows with at most four width probes per second.

    The final column stays unused to avoid Windows terminal auto-wrap.
    Capability detection stays here; static and piped rendering are unchanged.
    """
    from rich.progress import Progress

    width = LiveWidth(stream)
    # Rich probes the OS if either dimension is absent, even for .width reads.
    console = console_for(stream, width=width.read() - 1, height=1)

    class ResponsiveProgress(Progress):
        def get_renderable(self):
            console.width = max(1, width.read() - 1)
            return super().get_renderable()

    return ResponsiveProgress(
        *columns, console=console, transient=True,
        redirect_stdout=False, redirect_stderr=False, **options,
    )


__all__ = ['console_for', 'progress_for']
