"""The classifier's descriptive facets, in model score order.

Observation is the residual when no facet clears its threshold. These labels
describe evidence; they never determine ranking, trust, lifecycle or selection.
"""
from __future__ import annotations

CLASSIFIER_FACETS: tuple[str, ...] = (
    "trap",
    "decision",
    "constraint",
    "mechanism",
    "procedure",
)

CLASSIFIER_LABELS: tuple[str, ...] = (*CLASSIFIER_FACETS, "observation")

__all__ = ["CLASSIFIER_FACETS", "CLASSIFIER_LABELS"]
