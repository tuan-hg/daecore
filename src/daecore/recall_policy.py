"""Shared trap-source policy — one source of truth for the recall surface and
the ingest trap-stamp, so the two cannot drift.

A source's content reaches agents through `recall_learnings` (the trap facet
tool) when it is a canonical trap log (`lessons`/`errors`) or carries a bullet
shape (a pinned `bullet_*` parser, or the auto parser's detected `base_shape`).
Such a source mints no source-routed `recall_<name>` tool and is
deterministically trap-stamped at ingest -- the invariant that keeps a
tool-suppressed source reachable.

Only the TWO canonical log names are enumerated. Archived or renamed bullet logs
(`lessons_archive`, a quarterly `q1-2026`, ...) route by SHAPE, never by an
archive name list -- the recall surface suppresses them when their parser is
bullet-pinned, and ingest stamps them from the parsed `base_shape` whatever the
source is named.

One safe asymmetry: a renamed/archived log left on `parser='auto'` (not
bullet-pinned) is trap-stamped at ingest via `base_shape`, yet still mints its
`recall_<name>` tool -- surface suppression keys on the source name / pinned
parser at registration time, before any chunk is parsed, so a per-chunk
`base_shape` is not available to suppress on. That is double-exposure (the
content is reachable via `recall_learnings` AND a source tool), never silent
loss; tighten it only if a source-name suppression heuristic is added.
"""
from __future__ import annotations

# The two canonical trap-log source names. The default config ships them with
# parser='auto' (the bullet shape isn't known at config level), so they are
# matched by name at both the recall surface (suppress the tool) and ingest
# (stamp trap) -- keeping them reachable through recall_learnings regardless of
# how their files happen to parse.
TRAP_SOURCE_NAMES = frozenset({"lessons", "errors"})

# Pinned source parsers whose content is trap-shaped.
TRAP_SOURCE_PARSERS = frozenset({"bullet_lessons", "bullet_errors"})

# `detect_shape()` / `parser_trace.base_shape` values for the bullet trap shapes.
# The auto parser records one of these on every chunk it emits, so a renamed or
# archived bullet log is recognised as trap without enumerating its name.
TRAP_BASE_SHAPES = frozenset({"dated_entries", "dated_incidents"})

# Source names that collide with a fixed facet tool: a same-named source tool is
# clobbered by the facet registration anyway, so it never reaches the surface.
FACET_SOURCE_NAMES = frozenset({"decisions", "rules", "design"})
