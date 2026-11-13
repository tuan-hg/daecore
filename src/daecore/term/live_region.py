"""Live-region ownership: one animated row per stream, plus the log bridge.

This module owns the registries and log bridge. A renderer may borrow a
flow's slot, but only the flow's final cleanup releases that ownership.
"""
from __future__ import annotations

import logging
import sys
from contextlib import contextmanager, suppress

from daecore.term.safety import safe_text

# One live region (spinner, bar, phase row, or lifecycle flow) per stream.
# Lifecycle flows also register here so ordinary term output can suspend and
# redraw the active row instead of writing through it.
_LIVE_STREAMS: set[int] = set()
_ACTIVE_LIFECYCLE_FLOWS: dict[int, object] = {}

# The renderer hosting each stream's live region. Diagnostics use its console;
# inherited output pauses the renderer itself. Both follow the same ownership.
_LIVE_RENDERERS: dict[int, object] = {}


def _start_renderer(stream, renderer, label: str, **fields):
    """Publish only a fully started renderer; roll back even interrupted entry."""
    try:
        renderer.start()
        task_id = renderer.add_task(label, **fields)
    except BaseException:
        # Preserve the startup exception even if clearing its partial row fails.
        with suppress(BaseException):
            _stop_renderer(stream, renderer)
        raise
    _LIVE_RENDERERS[id(stream)] = renderer
    return renderer, task_id


def _stop_renderer(stream, renderer) -> None:
    """Retire a row without releasing its owner's slot or logging guard."""
    try:
        renderer.stop()
    except BaseException as exc:
        # Rich can fail before installing its render hook, or while clearing
        # the row, and then skip cursor restoration in its own stop().
        with suppress(BaseException):
            renderer.console.show_cursor(True)
        if not isinstance(exc, Exception):
            raise
    finally:
        if _LIVE_RENDERERS.get(id(stream)) is renderer:
            _LIVE_RENDERERS.pop(id(stream))


def _shared_terminal_stream(stream):
    if stream is not sys.stdout and stream is not sys.stderr:
        return None
    other = sys.stderr if stream is sys.stdout else sys.stdout
    try:
        return other if stream.isatty() and other.isatty() else None
    except Exception:  # noqa: BLE001 - unknown streams cannot share a live cursor
        return None


def _active_live_renderer(stream):
    """Find the renderer on this stream or the shared stdout/stderr terminal."""
    return _LIVE_RENDERERS.get(id(stream)) or _LIVE_RENDERERS.get(id(_shared_terminal_stream(stream)))


def _active_lifecycle_flow(stream):
    """Independent streams never borrow a flow just because they are terminals."""
    return (_ACTIVE_LIFECYCLE_FLOWS.get(id(stream))
            or _ACTIVE_LIFECYCLE_FLOWS.get(id(_shared_terminal_stream(stream))))


def _suspend_lifecycle_flow(stream):
    flow = _active_lifecycle_flow(stream)
    was_suspended = bool(flow is not None and flow._suspended)
    if flow is not None:
        try:
            flow._suspend_for_output()
        except BaseException:
            if not was_suspended:
                with suppress(BaseException):
                    flow._reclaim_live_region()
            raise
    return flow, bool(flow is not None and flow._suspended and not was_suspended)


def _resume_lifecycle_flow(token) -> None:
    flow, suspended_here = token
    if flow is not None and suspended_here:
        flow._resume_after_output()


class _LiveLogBridge(logging.Handler):
    """Carry stray log records over the active live region, never through it.

    The CLI configures no logging, so a library warning emitted mid-build
    (e.g. the shape-detection band mirror) falls to ``logging.lastResort`` —
    a raw write to ``sys.stderr``. While a Rich live region is animating on
    that stream, a raw write lands on the bar row itself and every repaint
    then leaves a stale copy of the bar behind: duplicated rows, flickering
    spinner and ETA. While any live region is active this handler owns such
    records instead and prints them through the console hosting the region,
    which scrolls them cleanly above the row. Semantics mirror lastResort:
    WARNING threshold, bare message, plain-stderr fallback when the region's
    console is not available (e.g. a suspended flow).

    Per-file build mirrors (one warning per admitted file) opt into
    aggregation with ``extra={'live_aggregate': <label>}`` (plus an optional
    ``live_aggregate_hint`` naming the durable surface). Tagged records are
    counted instead of printed and collapse to one ``<label>: <n> -- <hint>``
    line per label when the last live region releases, so a large corpus
    cannot flood the interactive transcript. Untagged records still print
    immediately — an unexpected warning is never folded into a count. Without
    a live region (non-TTY, CI) the bridge never attaches and the per-file
    lines land verbatim, keeping machine logs complete.
    """

    def __init__(self, level: int = logging.NOTSET) -> None:
        super().__init__(level)
        self._aggregate_counts: dict[str, int] = {}
        self._aggregate_hints: dict[str, str] = {}

    def emit(self, record: logging.LogRecord) -> None:
        try:
            renderer = _active_live_renderer(sys.stderr)
            label = getattr(record, 'live_aggregate', None)
            if label and (renderer is not None or id(sys.stderr) in _LIVE_STREAMS):
                label = safe_text(label)
                self._aggregate_counts[label] = self._aggregate_counts.get(label, 0) + 1
                hint = getattr(record, 'live_aggregate_hint', None)
                if hint:
                    self._aggregate_hints[label] = safe_text(hint)
                return
            message = safe_text(self.format(record))
            if renderer is not None:
                renderer.console.print(message, markup=False, highlight=False)
            else:
                sys.stderr.write(message + '\n')
                sys.stderr.flush()
        except Exception:  # noqa: BLE001 — logging must never break the work
            pass

    def flush_summaries(self) -> None:
        """Write one count line per aggregated label, then reset.

        Runs after every live region has released, so a plain stderr write
        (the lastResort stream) can no longer land on an animated row.
        """
        try:
            for label, count in self._aggregate_counts.items():
                hint = self._aggregate_hints.get(label)
                line = f'{label}: {count}' + (f' -- {hint}' if hint else '')
                sys.stderr.write(line + '\n')
            if self._aggregate_counts:
                sys.stderr.flush()
        except Exception:  # noqa: BLE001 — logging must never break the work
            pass
        self._aggregate_counts.clear()
        self._aggregate_hints.clear()


_LOG_BRIDGE: _LiveLogBridge | None = None


def _attach_log_bridge() -> None:
    """Own lastResort's records while a live region animates.

    Attached only when the root logger has no handlers — exactly the case
    where lastResort would fire. An application-configured logging stack
    keeps full ownership of its records and is never double-printed.
    """
    global _LOG_BRIDGE
    root = logging.getLogger()
    if _LOG_BRIDGE is not None or root.handlers:
        return
    bridge = _LiveLogBridge(level=logging.WARNING)
    root.addHandler(bridge)
    _LOG_BRIDGE = bridge


def _detach_log_bridge() -> None:
    global _LOG_BRIDGE
    if _LOG_BRIDGE is not None:
        bridge, _LOG_BRIDGE = _LOG_BRIDGE, None
        try:
            bridge.flush_summaries()
        finally:
            logging.getLogger().removeHandler(bridge)


def _acquire_live(stream) -> bool:
    key = id(stream)
    if key in _LIVE_STREAMS or _active_live_renderer(stream) is not None:
        return False
    if not _LIVE_STREAMS:
        _attach_log_bridge()
    _LIVE_STREAMS.add(key)
    return True


def _release_live(stream) -> None:
    _LIVE_STREAMS.discard(id(stream))
    _LIVE_RENDERERS.pop(id(stream), None)
    if not _LIVE_STREAMS:
        _detach_log_bridge()


@contextmanager
def screen(stream):
    """Redraw a read-only screen; retain its final view and restore the cursor."""
    from rich.live import Live
    from rich.text import Text

    from daecore.term._console import console_for
    from daecore.term.capabilities import term_width

    if not _acquire_live(stream):
        raise RuntimeError('this terminal already has a live view')
    renderer = None
    try:
        console = console_for(stream, interactive=True)

        def start():
            nonlocal renderer
            renderer = Live('', console=console, auto_refresh=False, vertical_overflow='visible',
                            redirect_stdout=False, redirect_stderr=False)
            renderer.start()
            _LIVE_RENDERERS[id(stream)] = renderer

        start()

        def redraw(text, *, changed=True):
            nonlocal renderer
            console.width = term_width(stream)
            frame = Text.from_ansi(text)
            if len(console.render_lines(frame, pad=False)) >= console.height:
                # Rich cannot clear a live region taller than its viewport.
                # Preserve the complete view and print only changed states
                # until it fits again; never crop an off-screen warning.
                if renderer is not None:
                    _stop_renderer(stream, renderer)
                    renderer = None
                    changed = True
                if changed:
                    console.print(frame, end='')
                return
            if renderer is None:
                start()
            renderer.update(frame, refresh=True)

        yield redraw
    finally:
        try:
            if renderer is not None:
                _stop_renderer(stream, renderer)
        finally:
            _release_live(stream)
