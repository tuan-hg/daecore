from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from daecore.chunking.counter import CompositeTotalTokenCounter, TokenBatch, TokenOffsets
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

    @property
    def offset_tokenizer(self) -> str:
        return "characters"

    def spans(self, text):
        return tuple((i, i + 1) for i in range(len(text)))

    def measure_batch(self, texts, *, offset_tokenizer=None):
        offsets = None if offset_tokenizer is None else tuple(
            TokenOffsets(offset_tokenizer, self.spans(text), len(text), 0) for text in texts
        )
        return TokenBatch(tuple(self.count_total(text) for text in texts), offsets)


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


@lru_cache(maxsize=4)
def subword_geometry(limit: int = 1024) -> HybridChunkGeometry:
    """Offline subword-scale counter for import tests that do not stage model files."""
    from tokenizers import Regex, Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Sequence, Split, Whitespace

    encoder = Tokenizer(WordLevel(vocab={'?': 0}, unk_token='?'))
    encoder.pre_tokenizer = Sequence([Whitespace(), Split(Regex('.{1,6}'), behavior='isolated')])
    counter = CompositeTotalTokenCounter(
        encoders={'subwords': encoder},
        artifact_sha256={'subwords': '0' * 64},
    )
    return HybridChunkGeometry(counter=counter, max_total_tokens=limit)


def stamp_build_contract_meta(conn, geometry: HybridChunkGeometry) -> None:
    """Record the contract metadata a real build stamps on the index it publishes."""
    for key, value in build_contract_meta_values(geometry).items():
        metadata.set_meta(conn, key, value)
    conn.commit()
