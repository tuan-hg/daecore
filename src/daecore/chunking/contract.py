"""Stable identities and scope for the production chunking contract."""

BOUNDED_CANONICAL_SUFFIXES = frozenset({".csv", ".json", ".jsonl", ".log", ".ndjson", ".txt"})
CHUNKING_CONTRACT_VERSION = 2
GEOMETRY_VERSION = f"hybrid-token-true-parent-child.v{CHUNKING_CONTRACT_VERSION}"


def passage_contract_meta() -> dict[str, str]:
    """The index metadata naming how this runtime cuts passages; an index stamped otherwise was cut differently."""
    return {
        "chunking_contract_version": str(CHUNKING_CONTRACT_VERSION),
        "geometry_version": GEOMETRY_VERSION,
    }


__all__ = [
    "BOUNDED_CANONICAL_SUFFIXES",
    "CHUNKING_CONTRACT_VERSION",
    "GEOMETRY_VERSION",
    "passage_contract_meta",
]
