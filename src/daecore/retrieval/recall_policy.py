"""Shared facet-source policy: which source names declare a facet.

A source's content reaches agents through `recall`; the recall surface is fixed
(no per-source `recall_<name>` tools are minted) and every source is indexed
and reachable through it.

Labels are the classifier's. A source named for a facet (`decisions`, `rules`,
`design`) declares that facet for its files, and the indexer keeps the
declaration beside the classifier's labels as provenance; it never replaces
classification.
"""
from __future__ import annotations

# Increment when corpus-facet stamping semantics change. 2: a declared type
# (frontmatter `type`, a facet source name) is provenance, and the classifier
# labels declared sections too; a detected trap log shape no longer stamps.
FACET_CONTRACT_VERSION = 2

# The facet a source NAME declares, for the shapeless facets. Source names stay
# the conventional directory/log names (`rules`, `design`); their VALUES are
# the facets those sources declare.
FACET_SOURCE_CONTENT_TYPE: dict[str, str] = {
    "decisions": "decision",
    "rules": "constraint",
    "design": "mechanism",
}
