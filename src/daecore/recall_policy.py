"""Shared trap-source policy — one source of truth for the recall surface and
the ingest trap-stamp, so the two cannot drift.

A source's content reaches agents through `recall_learnings` (the trap facet
tool) when it is a canonical trap log (`lessons`/`errors`) or carries a trap
shape (the `auto` parser's detected `base_shape`). Such a source mints no
source-routed `recall_<name>` tool and is deterministically trap-stamped at
ingest -- the invariant that keeps a tool-suppressed source reachable.

Since `auto` is the sole parser, the source-config layer carries no shape
signal: a source is recognised as trap by its canonical NAME at config time
(recall-surface suppression, before any chunk is parsed) and by its parsed
`base_shape` at ingest time (the trap-stamp). Only the TWO canonical log names
are enumerated; archived or renamed logs (`lessons_archive`, a quarterly
`q1-2026`, ...) are stamped from the parsed `base_shape`, never an archive name
list.

One safe asymmetry: a renamed/archived log is trap-stamped at ingest via
`base_shape`, yet -- because suppression keys on the source NAME at registration
time, before any chunk is parsed -- still mints its `recall_<name>` tool. That
is double-exposure (reachable via `recall_learnings` AND a source tool), never
silent loss; an operator suppresses the redundant tool with `recall_tool =
false`. Tighten it globally only if a source-name suppression heuristic is added.
"""
from __future__ import annotations

# The two canonical trap-log source names. The recall surface suppresses their
# source-routed tool (served by recall_learnings instead). Trap content_type is
# NOT stamped from these names -- it is detected from the parsed base_shape
# (TRAP_BASE_SHAPES), the general structural signal that recognises any trap log
# regardless of its source name. So this list is purely a suppression concern and
# carries no corpus-specific stamping rule.
TRAP_SOURCE_NAMES = frozenset({"lessons", "errors"})

# `detect_shape()` / `parser_trace.base_shape` values for the trap shapes. The
# auto parser records one of these on every chunk it emits; this is the sole
# trap content_type signal at ingest (general + portable), so a renamed or
# archived trap log is recognised as trap without enumerating its name.
TRAP_BASE_SHAPES = frozenset({"dated_entries", "dated_incidents"})

# Routing-facet content_type by source NAME, for the SHAPELESS facets only.
# Unlike trap (recognised by base_shape), decision/rule/design carry no
# distinctive parsed shape, so the source name is their last-resort deterministic
# ingest tier (after override > frontmatter `type:`) -- what keeps a zero-config
# operator's facet sources reachable through the facet-routed recall tools with
# no classifier model. FACET_SOURCE_NAMES (recall-surface suppression) derives
# from it so suppression and ingest-stamping cannot drift.
FACET_SOURCE_CONTENT_TYPE: dict[str, str] = {
    "decisions": "decision",
    "rules": "rule",
    "design": "design",
}
FACET_SOURCE_NAMES = frozenset(FACET_SOURCE_CONTENT_TYPE)
