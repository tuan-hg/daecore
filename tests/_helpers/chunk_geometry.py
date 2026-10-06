from __future__ import annotations

from dataclasses import dataclass

from daecore.chunking.contract import CHUNKING_CONTRACT_VERSION, GEOMETRY_VERSION
from daecore.chunking.geometry import HybridChunkGeometry
from daecore.documents.text import RESOLVER_CONTRACT_VERSION
from daecore.storage.index import metadata

CHARACTER_COUNTER_SHA256 = '9' * 64


@dataclass(frozen=True)
class CharacterCounter:
    identity: str = CHARACTER_COUNTER_SHA256

    @staticmethod
    def count_total(text: str) -> int:
        return len(text)


class FakeEmbedder:
    def embed(self, texts, batch_size=32, parallel=1):  # noqa: ARG002
        for _ in texts:
            yield [0.0] * 768

    def close(self):
        """This stateless geometry double owns no native allocation."""


def character_geometry(limit: int = 1024) -> HybridChunkGeometry:
    return HybridChunkGeometry(
        counter=CharacterCounter(),
        max_total_tokens=limit,
    )


def stamp_build_contract_meta(conn, geometry: HybridChunkGeometry) -> None:
    """Record the contract metadata a real build stamps on the index it publishes."""
    values = {
        "chunking_contract_version": CHUNKING_CONTRACT_VERSION,
        "geometry_version": GEOMETRY_VERSION,
        "passage_counter_sha256": geometry.counter.identity,
        "passage_total_tokens": geometry.max_total_tokens,
        "resolver_contract_version": RESOLVER_CONTRACT_VERSION,
    }
    for key, value in values.items():
        metadata.set_meta(conn, key, str(value))
    conn.commit()
