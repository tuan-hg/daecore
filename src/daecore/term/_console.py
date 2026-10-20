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


def progress_for(stream, *columns, **options):
    """Resize live rows to the live-row width, with at most four width probes
    per second. Capability detection stays here; static and piped rendering
    are unchanged.
    """
    from rich.live import Live
    from rich.progress import Progress

    viewport = LiveDimensions(stream)
    # Rich probes the OS if either dimension is absent, even for .width reads.
    console = console_for(stream, width=viewport.read(), height=viewport.height)

    class ResponsiveProgress(Progress):
        def get_renderable(self):
            console.width = viewport.read()
            console.height = viewport.height
            return super().get_renderable()

    class ResponsiveLive(Live):
        _last_snapshot = None

        def refresh(self):
            with self._lock:
                frame = progress.get_renderable()
                if len(console.render_lines(frame, pad=False)) >= console.height:
                    # A terminal cannot erase scrollback. Retain the complete
                    # frame once per real change, with an empty owned region
                    # beneath it, until the next state fits the viewport.
                    # Bars count in 10% steps, as plain terminals do.
                    key = (console.width, tuple(
                        (task.description, int(task.percentage) // 10 if task.total else task.completed,
                         task.total, task.fields.get('detail'), task.fields.get('note'))
                        for task in progress.tasks
                    ))
                    self.update('', refresh=False)
                    super().refresh()
                    if key != self._last_snapshot:
                        console.print(frame)
                        self._last_snapshot = key
                    return
                self._last_snapshot = None
                self.update(frame, refresh=False)
                super().refresh()

    progress = ResponsiveProgress(
        *columns, console=console, transient=True,
        redirect_stdout=False, redirect_stderr=False, **options,
    )
    progress.live = ResponsiveLive(
        console=console, auto_refresh=options.get('auto_refresh', True),
        refresh_per_second=options.get('refresh_per_second', 10),
        transient=True, redirect_stdout=False, redirect_stderr=False,
        vertical_overflow='visible',
    )
    return progress


__all__ = ['console_for', 'progress_for']
