"""Stable identities and scope for the production chunking contract."""

# Version 4 packs every file's reader units into passages that fit the token limit; no passage has a parent.
CHUNKING_CONTRACT_VERSION = 4
GEOMETRY_VERSION = f"packed-passages.v{CHUNKING_CONTRACT_VERSION}"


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
