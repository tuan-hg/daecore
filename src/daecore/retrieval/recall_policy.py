"""Shared trap-source policy — one source of truth for the ingest trap-stamp.

A source's content reaches agents through `recall_risks` (the trap facet
tool) when it is a canonical trap log (`lessons`/`errors`) or carries a trap
shape (the `auto` parser's detected `base_shape`). The recall surface is now
entirely fixed (no per-source `recall_<name>` tools are minted); all sources
are indexed and reachable through the fixed facet tools.

Since `auto` is the sole parser, the source-config layer carries no shape
signal: a source is recognised as trap by its canonical NAME at config time and
by its parsed `base_shape` at ingest time (the trap-stamp). Only the TWO
canonical log names are enumerated; archived or renamed logs
(`lessons_archive`, a quarterly `q1-2026`, ...) are stamped from the parsed
`base_shape`, never an archive name list.

`source_has_facet_recall` is a facet-COVERAGE diagnostic helper: it answers
whether a source's intent is already served by one of the fixed facet tools,
which is useful for operator-facing checks (e.g. the doctor) but has no effect
on tool registration (which is fixed regardless).
"""
from __future__ import annotations

# Increment when deterministic corpus-facet stamping semantics change.
FACET_CONTRACT_VERSION = 1

# The two canonical trap-log source names. Their content reaches agents through
# recall_risks (the trap facet tool). Trap content_type is NOT stamped from
# these names -- it is detected from the parsed base_shape (TRAP_BASE_SHAPES),
# the general structural signal that recognises any trap log regardless of its
# source name. This list is a coverage-diagnostic concern only.
TRAP_SOURCE_NAMES = frozenset({"lessons", "errors"})

# `detect_shape()` / `parser_trace.base_shape` values for the trap shapes. The
# auto parser records one of these on every chunk it emits; this is the sole
# trap content_type signal at ingest (general + portable), so a renamed or
# archived trap log is recognised as trap without enumerating its name.
TRAP_BASE_SHAPES = frozenset({"dated_entries", "dated_incidents"})

# Routing-facet content_type by source NAME, for the SHAPELESS facets only.
# Unlike trap (recognised by base_shape), decision/constraint/mechanism carry no
# distinctive parsed shape, so the source name is their last-resort deterministic
# ingest tier (after override > frontmatter `type:`) -- what keeps a zero-config
# operator's facet sources reachable through the facet-routed recall tools with
# no classifier model. Source names stay the conventional directory/log names
# (`rules`, `design`); their VALUES are the current routing facets those
# sources stamp. FACET_SOURCE_NAMES (recall-surface suppression) derives
# from it so suppression and ingest-stamping cannot drift.
FACET_SOURCE_CONTENT_TYPE: dict[str, str] = {
    "decisions": "decision",
    "rules": "constraint",
    "design": "mechanism",
}
FACET_SOURCE_NAMES = frozenset(FACET_SOURCE_CONTENT_TYPE)


def source_has_facet_recall(source) -> bool:
    """True when a source's intent is already served by a fixed facet tool.

    A diagnostic helper for operator-facing tools (e.g. the doctor): a source
    whose name is in FACET_SOURCE_NAMES or TRAP_SOURCE_NAMES has its content
    reachable through recall_decisions / recall_constraints / recall_mechanism /
    recall_procedure / recall_risks. This has no effect on tool registration
    (the recall surface is fixed regardless of source config).
    """
    name = getattr(source, "name", "")
    return name in FACET_SOURCE_NAMES or name in TRAP_SOURCE_NAMES
