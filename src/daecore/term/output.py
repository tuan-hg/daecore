"""Write settled text to a stream, above whichever live row owns the terminal."""
from __future__ import annotations

import errno
import os
import sys

from daecore.term.capabilities import _resolve
from daecore.term.live_region import _resume_lifecycle_flow, _suspend_lifecycle_flow
from daecore.term.safety import safe_text


def is_terminal(stream) -> bool:
    try:
        return bool(stream.isatty())
    except Exception:  # noqa: BLE001 - unknown streams keep complete captured rows
        return False


def flush_terminal(stream) -> None:
    """Flush display output without replacing the command's real result.

    Windows can invalidate an inherited console handle while a long-running
    update is completing.  The text may already have been accepted by the
    stream when its final flush raises ``EINVAL``.  A dead terminal cannot be
    repaired by the command, but it also must not turn completed product work
    into a false command failure.  Real storage errors such as a full output
    file still propagate here; ``emit_text`` drops them only for stderr.
    """
    try:
        stream.flush()
    except OSError as exc:
        vanished_windows_console = (
            os.name == "nt"
            and exc.errno == errno.EINVAL
            and (stream is sys.stdout or stream is sys.stderr)
        )
        if not vanished_windows_console:
            raise


def emit_text(stream, text: str, *, pause_flow: bool = True) -> None:
    """Write ordinary terminal output above whichever renderer owns the row.

    Stderr carries only diagnostics, so a closed, broken or full stderr loses
    the text rather than failing the work that reported it. Other streams carry
    results, and their errors propagate. ``pause_flow=False`` leaves the
    stream's flow alone, for a timer's line: a flow without a live renderer
    has no row to pause, and only the flow's own thread may change it.
    """
    from daecore.term.live_region import _active_live_renderer

    try:
        renderer = _active_live_renderer(stream)
        if renderer is not None:
            from rich.text import Text

            renderer.console.print(Text.from_ansi(text), end='', soft_wrap=True)
            return
        token = _suspend_lifecycle_flow(stream) if pause_flow else (None, False)
        try:
            stream.write(text)
            flush_terminal(stream)
        finally:
            _resume_lifecycle_flow(token)
    except (OSError, ValueError):
        if stream is not sys.stderr:
            raise


def emit_line(text: str, *, stream=None, required: bool = False) -> None:
    """Write one plain diagnostic line without corrupting a live flow row.

    The raw-print escape hatch for modules below the term renderers: a bare
    ``print`` to a stream hosting an animating flow lands ON the spinner row,
    and every repaint then drags a stale copy of the row behind it. This
    suspends the flow, writes exactly one newline-terminated line, and
    resumes. Behaves like a plain print when no flow is live.
    """
    out = _resolve(stream)
    line = safe_text(text).rstrip('\n') + '\n'
    if required:
        # A one-time result must reach the terminal even if diagnostics use stderr.
        token = _suspend_lifecycle_flow(out)
        try:
            out.write(line)
            out.flush()
        finally:
            _resume_lifecycle_flow(token)
    else:
        emit_text(out, line)
