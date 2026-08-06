"""Exact token accounting for model-facing passages."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

TOKEN_COUNT_CACHE_SIZE = 32_768


class CompositeTotalTokenCounter:
    """Use the largest exact single-passage length across named tokenizers."""

    def __init__(
        self,
        *,
        encoders: Mapping[str, object],
        artifact_sha256: Mapping[str, str],
    ) -> None:
        if not encoders or set(encoders) != set(artifact_sha256):
            raise ValueError("encoders and tokenizer identities must be nonempty and aligned")
        self._encoders = dict(encoders)
        self._artifact_sha256 = dict(artifact_sha256)
        material = json.dumps(
            {
                # Consumer labels do not affect token counts. Deduplicating
                # identical tokenizer bytes keeps a model-only reranker swap
                # from invalidating unchanged stored-passage geometry.
                "tokenizer_artifacts": sorted(set(self._artifact_sha256.values())),
            },
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
        self.identity = hashlib.sha256(material).hexdigest()
        self._cached_counts = lru_cache(maxsize=TOKEN_COUNT_CACHE_SIZE)(self._count_uncached)

    @classmethod
    def from_files(
        cls,
        tokenizer_files: Mapping[str, str | Path],
    ) -> CompositeTotalTokenCounter:
        from tokenizers import Tokenizer

        encoders: dict[str, object] = {}
        identities: dict[str, str] = {}
        loaded: dict[Path, object] = {}
        for name, raw_path in sorted(tokenizer_files.items()):
            path = Path(raw_path)
            raw = path.read_bytes()
            resolved = path.resolve()
            tokenizer = loaded.get(resolved)
            if tokenizer is None:
                tokenizer = Tokenizer.from_file(str(path))
                tokenizer.no_padding()
                tokenizer.no_truncation()
                loaded[resolved] = tokenizer
            encoders[str(name)] = tokenizer
            identities[str(name)] = hashlib.sha256(raw).hexdigest()
        return cls(
            encoders=encoders,
            artifact_sha256=identities,
        )

    @property
    def artifact_sha256(self) -> dict[str, str]:
        return dict(self._artifact_sha256)

    def _count_uncached(self, text: str) -> tuple[tuple[str, int], ...]:
        return tuple(
            (
                name,
                len(encoder.encode(text, add_special_tokens=True).ids),
            )
            for name, encoder in self._encoders.items()
        )

    def count_each(self, text: str) -> dict[str, int]:
        return dict(self._cached_counts(text))

    def count_total(self, text: str) -> int:
        return max(value for _name, value in self._cached_counts(text))


__all__ = ["CompositeTotalTokenCounter", "TOKEN_COUNT_CACHE_SIZE"]
