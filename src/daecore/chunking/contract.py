"""Stable identities and scope for the production chunking contract."""

# Version 4 packs the formats a document reader reads; the others keep this geometry.
CHUNKING_CONTRACT_VERSION = 4
GEOMETRY_VERSION = f"hybrid-token-true-parent-child.v{CHUNKING_CONTRACT_VERSION}"


def passage_contract_meta() -> dict[str, str]:
    """The index metadata naming how this runtime cuts passages; an index stamped otherwise was cut differently."""
    return {
        "chunking_contract_version": str(CHUNKING_CONTRACT_VERSION),
        "geometry_version": GEOMETRY_VERSION,
    }


__all__ = [
    "CHUNKING_CONTRACT_VERSION",
    "GEOMETRY_VERSION",
    "passage_contract_meta",
]
