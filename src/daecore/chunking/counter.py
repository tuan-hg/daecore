"""Exact token accounting for model-facing passages."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import accumulate
from pathlib import Path

TOKEN_COUNT_CACHE_SIZE = 32_768


@dataclass(frozen=True)
class TokenOffsets:
    """One named tokenizer's half-open character spans in the original text, in token order."""

    tokenizer: str
    spans: tuple[tuple[int, int], ...]
    text_length: int
    special_tokens: int  # Inserted by the single-text template. Padding has no source span either.

    @cached_property
    def _prefix_ends(self) -> tuple[int, ...]:
        # Repeated bytes of one character or reordered normalized tokens can
        # cover the same source twice. Index the furthest end seen at each token.
        return tuple(accumulate((end for _, end in self.spans), max))

    def propose_prefix(self, max_total_tokens: int, *, start: int = 0) -> int | None:
        """Suggest an absolute character end beyond start, reserving the template tokens.

        None means there is no advancing proposal. Verify the exact rendered candidate
        under every encoder: even shortening a prefix can increase its token count.
        """
        if not 0 <= start <= self.text_length or max_total_tokens < 0:
            raise ValueError("start must lie in the text and the token budget must be nonnegative")
        capacity = max_total_tokens - self.special_tokens
        if capacity < 0 or start == self.text_length:
            return None
        ends = self._prefix_ends
        first = bisect_right(ends, start) if start else 0
        if first + capacity >= len(ends):
            return self.text_length  # Include any trailing characters skipped by the tokenizer.
        if not capacity:
            return None
        end = ends[first + capacity - 1]
        return end if end > start else None


@dataclass(frozen=True, slots=True)
class TokenBatch:
    """Exact standalone totals and, when requested, one offset map per input in the same order."""

    totals: tuple[int, ...]
    offsets: tuple[TokenOffsets, ...] | None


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
        # Counter identity depends on the artifacts, regardless of their consumer labels.
        self._offset_tokenizer = min(
            self._artifact_sha256,
            key=lambda name: (self._artifact_sha256[name], name),
        )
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

    @property
    def offset_tokenizer(self) -> str:
        return self._offset_tokenizer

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

    def measure_batch(self, texts: Sequence[str], *, offset_tokenizer: str | None = None) -> TokenBatch:
        """Measure complete texts with one batch per distinct encoder, including special tokens.

        Pass the name of an active tokenizer to keep its offsets from that same encode.
        Omitting the name only computes totals, as when verifying final rendered pieces.
        """
        if isinstance(texts, str):
            raise TypeError("measure_batch requires a sequence of texts")
        if offset_tokenizer is not None and offset_tokenizer not in self._encoders:
            raise ValueError(f"unknown offset tokenizer: {offset_tokenizer}")
        offset_encoder = self._encoders.get(offset_tokenizer)
        offsets = [] if offset_tokenizer is not None else None
        texts = list(texts)
        totals = [0] * len(texts)
        seen = set()
        for encoder in self._encoders.values():
            if not texts or id(encoder) in seen:
                continue
            seen.add(id(encoder))
            padding = getattr(encoder, "padding", None)
            encodings = zip(texts, encoder.encode_batch(texts, add_special_tokens=True), strict=True)
            for i, (text, encoding) in enumerate(encodings):
                size = len(encoding)
                unpadded = sum(encoding.attention_mask) if padding else size
                if padding and padding["length"] is None:
                    # Batch-longest padding depends on the neighbours. Match a batch of one.
                    multiple = padding["pad_to_multiple_of"] or 1
                    size = ((unpadded + multiple - 1) // multiple) * multiple
                totals[i] = max(totals[i], size)
                if encoder is offset_encoder:
                    mask = encoding.special_tokens_mask
                    spans = tuple(span for span, special in zip(encoding.offsets, mask, strict=True) if not special)
                    padding_tokens = len(encoding) - unpadded
                    offsets.append(TokenOffsets(offset_tokenizer, spans, len(text), sum(mask) - padding_tokens))
        return TokenBatch(tuple(totals), None if offsets is None else tuple(offsets))


__all__ = ["CompositeTotalTokenCounter", "TOKEN_COUNT_CACHE_SIZE", "TokenBatch", "TokenOffsets"]
