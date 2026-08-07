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

The facade is the complete import surface: submodules hold the
implementation and every public and test-visible name is re-exported here.
Cross-module calls on patchable seams (``term_width``, ``step``) resolve
through this package at call time, and the live-log bridge binding
(``_LOG_BRIDGE``) is homed in THIS module's dict — live_region rebinds it
through the package attribute so readers always observe the current
instance.
"""
from __future__ import annotations

# Kept as package attributes: tests reach the stdlib modules through the
# package (`term.time`, `term.os`) to patch clock and terminal-size sources.
import os  # noqa: F401
import time  # noqa: F401

from daecore.term.capabilities import (  # noqa: F401
    _ASCII,
    _CODES,
    _TRUTHY,
    _resolve,
    arrow,
    enable_windows_vt,
    glyph,
    style,
    term_width,
    use_color,
    use_unicode,
)
from daecore.term.lifecycle import (  # noqa: F401
    _LIFECYCLE_MARKS,
    _LIFECYCLE_VERDICTS,
    _LIVE_ROW_CHROME,
    ChildFlow,
    LifecycleRail,
    _consume_interrupt_receipt,
    _mark_interrupt_receipt,
    _reset_interrupt_receipt,
    _start_state_line,
    _SuspendedLiveOutput,
    child_flow,
    lifecycle,
    suspend_live_output,
)
from daecore.term.live_region import (  # noqa: F401
    _ACTIVE_LIFECYCLE_RAILS,
    _LIVE_CONSOLES,
    _LIVE_STREAMS,
    _acquire_live,
    _active_lifecycle_rail,
    _attach_log_bridge,
    _detach_log_bridge,
    _LiveLogBridge,
    _release_live,
    _resume_lifecycle_rail,
    _suspend_lifecycle_rail,
)
from daecore.term.progress import (  # noqa: F401
    _BAR_EMPTY,
    _BAR_FILLED,
    _SPIN_ASCII,
    _SPIN_UNICODE,
    Progress,
    _bar,
    _Phase,
    _PhaseStream,
    _start_rich_bar,
    _start_rich_spinner,
    _Task,
    phases,
    task,
)
from daecore.term.prompts import confirm  # noqa: F401
from daecore.term.rendering import (  # noqa: F401
    _ANSI_RE,
    _COMMAND_T0,
    _DESIGN_WIDTH,
    _STATUS,
    _align_right,
    _emit_text,
    _fmt_eta_coarse,
    _fmt_secs,
    _row_width,
    _truncate,
    _visible_len,
    _wrap_text,
    block,
    command_timing,
    emit_line,
    fix_hint,
    format_duration_ms_with_seconds,
    header,
    panel,
    report,
    section,
    state_notice,
    step,
    summary,
)

# The live-region log bridge. Homed in THIS package dict: live_region's
# attach/detach rebind it through `term._LOG_BRIDGE`, so this binding is
# always the current instance (tests assert it across transitions).
_LOG_BRIDGE: _LiveLogBridge | None = None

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
from ._rich_surface import escape_markup as escape_markup  # noqa: E402
from ._rich_surface import live_loop as live_loop  # noqa: E402
from ._rich_surface import rich_table as rich_table  # noqa: E402
