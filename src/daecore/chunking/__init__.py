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
from daecore.chunking.identity import canonical_parent_id, chunk_id, passage_id

__all__ = [
    "CompositeTotalTokenCounter",
    "BOUNDED_CANONICAL_SUFFIXES",
    "CHUNKING_CONTRACT_VERSION",
    "GEOMETRY_VERSION",
    "HybridChunkGeometry",
    "PassageProjection",
    "TotalTokenCounter",
    "canonical_parent_id",
    "chunk_id",
    "passage_id",
]
