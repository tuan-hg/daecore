from __future__ import annotations

from dataclasses import dataclass

from daecore.chunking.geometry import HybridChunkGeometry
from daecore.retrieval.freshness import build_contract_meta_values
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
    for key, value in build_contract_meta_values(geometry).items():
        metadata.set_meta(conn, key, value)
    conn.commit()
