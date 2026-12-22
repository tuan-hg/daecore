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
from daecore.term.formatting import (  # noqa: F401
    count,
    fmt_eta_coarse,
    fmt_secs,
    format_ago,
    format_bytes,
    format_duration_ms_with_seconds,
    format_when,
    share,
    version,
)
from daecore.term.lifecycle import (  # noqa: F401
    ChildFlow,
    LifecycleFlow,
    cancelled,
    child_flow,
    consume_interrupt_receipt,
    continue_screen,
    lifecycle,
    loading,
    reset_interrupt_receipt,
    suspend_live_output,
    waiting,
)
from daecore.term.live_region import screen as screen
from daecore.term.output import emit_line  # noqa: F401
from daecore.term.progress import (  # noqa: F401
    Progress,
    observe_progress,
    progress_output,
    task,
)
from daecore.term.prompts import confirm  # noqa: F401
from daecore.term.rendering import (  # noqa: F401
    STATUS_MARKS,
    block,
    command_timing,
    excerpt,
    fix_hint,
    header,
    next_steps,
    paragraph,
    section,
    state_notice,
    status_mark,
    step,
    summary,
)
from daecore.term.styled_text import (  # noqa: F401
    command,
    fix_lines,
    for_details,
)
from daecore.term.tables import (  # noqa: F401
    bar_cells,
    distribution,
    panel,
    report,
    review,
)
from daecore.term.wrapping import (  # noqa: F401
    ANSI_RE,
    wrap_text,
)

from ._brand import TAGLINE as TAGLINE
from ._brand import brand_panel as brand_panel
from ._brand import logo_lines as logo_lines
from ._errors import crash_frame as crash_frame
from ._errors import degraded as degraded
from ._errors import diagnostic_text as diagnostic_text
from ._errors import error_kind as error_kind
from ._errors import precondition as precondition
from ._errors import reason as reason
from ._prompt import ask as ask
from ._prompt import choose as choose
from ._prompt import typed_confirm as typed_confirm
from ._references import reference_reason as reference_reason
