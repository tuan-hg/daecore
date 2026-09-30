"""The classifier's asserted facets, the only content types with routing authority.

``observation`` is the residual stamp when no facet clears its threshold; it
is general-pool and never routed. Memory derives its routing column from these
names, and the classifier scores them in this order.
"""
from __future__ import annotations

CLASSIFIER_FACETS: tuple[str, ...] = (
    "trap",
    "decision",
    "constraint",
    "mechanism",
    "procedure",
)

__all__ = ["CLASSIFIER_FACETS"]
