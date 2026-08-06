"""Stable identities and scope for the production chunking contract."""

BOUNDED_CANONICAL_SUFFIXES = frozenset({".csv", ".json", ".jsonl", ".log", ".ndjson", ".txt"})
CHUNKING_CONTRACT_VERSION = 1
GEOMETRY_VERSION = f"hybrid-token-true-parent-child.v{CHUNKING_CONTRACT_VERSION}"


__all__ = [
    "BOUNDED_CANONICAL_SUFFIXES",
    "CHUNKING_CONTRACT_VERSION",
    "GEOMETRY_VERSION",
]
