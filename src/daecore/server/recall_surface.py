"""Shared policy for the public recall MCP surface.

The recall surface is FIXED: the facet tools (recall_learnings / recall_decisions
/ recall_rules / recall_design / recall_timeline) own the meaning-routed intents,
plus one source-routed `recall_<name>` per non-facet source the operator opts in.

A source drops out of the source-routed surface when it is already served by a
fixed facet tool -- a fixed facet-tool name (decisions / rules / design) or a
canonical trap-log name (lessons / errors), both reached through
recall_learnings -- or when the operator sets `recall_tool = false`. The
trap-source policy is shared with the ingest trap-stamp (daecore.recall_policy),
so suppression and stamping cannot drift: a source whose recall tool is
suppressed here is always reachable through its facet tool. Archived / renamed
trap logs are trap-stamped at ingest by their parsed base_shape; an operator
suppresses the redundant source tool with `recall_tool = false`.
"""
from __future__ import annotations

from daecore.recall_policy import (  # noqa: F401 -- re-exported for callers
    FACET_SOURCE_NAMES,
    TRAP_SOURCE_NAMES,
)


def source_has_facet_recall(source) -> bool:
    """True when a source intent is already served by a fixed facet tool."""
    name = getattr(source, "name", "")
    return (
        name in FACET_SOURCE_NAMES
        or name in TRAP_SOURCE_NAMES
    )


def source_recall_tool_enabled(source) -> bool:
    """Whether this source should mint/advertise a source-routed tool."""
    return (
        bool(getattr(source, "recall_tool", True))
        and not source_has_facet_recall(source)
    )
