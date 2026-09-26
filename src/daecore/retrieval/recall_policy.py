"""Shared facet-source policy: which source names declare a facet.

A source's content reaches agents through `recall`; the recall surface is fixed
(no per-source `recall_<name>` tools are minted) and every source is indexed
and reachable through it.

Labels are the classifier's. A source named for a facet (`decisions`, `rules`,
`design`) declares that facet for its files, and the indexer keeps the
declaration beside the classifier's labels as provenance; it never replaces
classification. The two canonical trap-log names are a coverage-diagnostic
concern only.

`source_has_facet_recall` is a facet-COVERAGE diagnostic helper: it answers
whether a source's intent is already served by one of the fixed facet tools,
which is useful for operator-facing checks (e.g. the doctor) but has no effect
on tool registration (which is fixed regardless).
"""
from __future__ import annotations

# Increment when corpus-facet stamping semantics change. 2: a declared type
# (frontmatter `type`, a facet source name) is provenance, and the classifier
# labels declared sections too; a detected trap log shape no longer stamps.
FACET_CONTRACT_VERSION = 2

# The two canonical trap-log source names. Their content reaches agents through
# recall with a trap focus. This list is a coverage-diagnostic concern only.
TRAP_SOURCE_NAMES = frozenset({"lessons", "errors"})

# The facet a source NAME declares, for the shapeless facets. Source names stay
# the conventional directory/log names (`rules`, `design`); their VALUES are
# the facets those sources declare. FACET_SOURCE_NAMES (recall-surface
# suppression) derives from it so suppression and declarations cannot drift.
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
    reachable through `recall`, whose one relevance pass spans every routing
    facet. This has no effect on tool registration
    (the recall surface is fixed regardless of source config).
    """
    name = getattr(source, "name", "")
    return name in FACET_SOURCE_NAMES or name in TRAP_SOURCE_NAMES
