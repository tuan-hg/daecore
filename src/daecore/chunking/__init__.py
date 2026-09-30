"""Deterministic canonical-chunk and model-passage geometry."""

from daecore.chunking.contract import (
    BOUNDED_CANONICAL_SUFFIXES,
    CHUNKING_CONTRACT_VERSION,
    GEOMETRY_VERSION,
)
from daecore.chunking.counter import CompositeTotalTokenCounter
from daecore.chunking.geometry import (
    HybridChunkGeometry,
    PassageProjection,
    TotalTokenCounter,
)

__all__ = [
    "CompositeTotalTokenCounter",
    "BOUNDED_CANONICAL_SUFFIXES",
    "CHUNKING_CONTRACT_VERSION",
    "GEOMETRY_VERSION",
    "HybridChunkGeometry",
    "PassageProjection",
    "TotalTokenCounter",
]
