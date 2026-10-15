"""The CLI rendering facade; implementation and mutable state live in their owners.

Color and animation require a capable terminal. Unicode depends on the stream's
encoding, independently of color: UTF-8 pipes and NO_COLOR retain readable glyphs.
Legacy encodings use ASCII substitutes. Plain rendering never imports Rich.

Status/result helpers default to stdout; progress and prompts default to stderr.
Live regions share one owner per stream, including a shared stdout/stderr terminal.
"""
from __future__ import annotations

from daecore.term.capabilities import (  # noqa: F401
    arrow,
    enable_windows_vt,
    glyph,
    style,
    term_width,
    use_color,
    use_unicode,
)
from daecore.term.lifecycle import (  # noqa: F401
    ChildFlow,
    LifecycleRail,
    _consume_interrupt_receipt,
    _reset_interrupt_receipt,
    child_flow,
    lifecycle,
    suspend_live_output,
)
from daecore.term.live_region import screen as screen
from daecore.term.progress import (  # noqa: F401
    Progress,
    _bar,
    task,
)
from daecore.term.prompts import confirm  # noqa: F401
from daecore.term.rendering import (  # noqa: F401
    _ANSI_RE,
    _STATUS,
    _fmt_eta_coarse,
    _fmt_secs,
    _truncate,
    _visible_len,
    _wrap_text,
    block,
    command_timing,
    count,
    emit_line,
    excerpt,
    fix_hint,
    format_ago,
    format_bytes,
    format_duration_ms_with_seconds,
    format_when,
    header,
    next_steps,
    panel,
    paragraph,
    report,
    section,
    state_notice,
    status_mark,
    step,
    summary,
)

from ._brand import TAGLINE as TAGLINE
from ._brand import brand_panel as brand_panel
from ._errors import aborted as aborted
from ._errors import crash_frame as crash_frame
from ._errors import degraded as degraded
from ._errors import diagnostic_text as diagnostic_text
from ._errors import error_kind as error_kind
from ._errors import precondition as precondition
from ._errors import reason as reason
from ._prompt import ask as ask
from ._prompt import choose as choose
from ._prompt import typed_confirm as typed_confirm
from ._rich_surface import escape_markup as escape_markup
from ._rich_surface import rich_table as rich_table
