"""Exact token accounting for model-facing passages."""

from __future__ import annotations

import hashlib
import json
import sys
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import accumulate
from pathlib import Path

from daecore.tokenizer_assets import load_untruncated_tokenizer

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


def _encode_one_at_a_time(encoder, texts: Sequence[str]):
    # The batch API releases Python's interpreter lock during tokenization.
    # A direct encode() can stall foreground searches while large files sync.
    for text in texts:
        encoding, = encoder.encode_batch([text], add_special_tokens=True)
        yield text, encoding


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
        self._from_files = False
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
        encoders: dict[str, object] = {}
        identities: dict[str, str] = {}
        loaded = {}
        for name, raw_path in sorted(tokenizer_files.items()):
            path = Path(raw_path).resolve()
            if path not in loaded:
                loaded[path] = load_untruncated_tokenizer(path)
            encoders[str(name)], identities[str(name)] = loaded[path]
        counter = cls(
            encoders=encoders,
            artifact_sha256=identities,
        )
        counter._from_files = True
        return counter

    def document_encoders(self, verified: frozenset[str]) -> tuple:
        """Only the known deterministic, unpadded artifact readers support counting without offsets."""
        if not self._from_files or not verified.issuperset(self._artifact_sha256.values()):
            return ()
        from tokenizers import Tokenizer

        encoders = tuple({id(e): e for e in self._encoders.values()}.values())
        if any(type(e) is not Tokenizer or e.padding is not None or e.truncation is not None
               or getattr(e, 'encode_special_tokens', None) is not False or getattr(e.model, 'dropout', None)
               or not callable(getattr(e, 'encode_batch_fast', None)) for e in encoders):
            return ()
        return encoders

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

    def measure_batch(
        self, texts: Sequence[str], *, offset_tokenizer: str | None = None, parallel: bool = True,
    ) -> TokenBatch:
        """Measure complete texts with every distinct encoder, including special tokens.

        Pass the name of an active tokenizer to keep its offsets from that same encode.
        Omitting the name only computes totals, as when verifying final rendered pieces.
        Serial calls give the tokenizer one text per batch and use the same accounting.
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
            if parallel:
                encodings = zip(texts, encoder.encode_batch(texts, add_special_tokens=True), strict=True)
            else:
                encodings = _encode_one_at_a_time(encoder, texts)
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


_CountGroup = Callable[[list[str]], list[int]]


class DocumentCounter:
    """Reuse exact totals only while packing one file. The packer can request a map separately for a cut."""

    _LIMIT = 8 << 20
    _ENTRY_BYTES = 160  # Allow for the entry, links and integer as well as the string.

    def __init__(self, counter: CompositeTotalTokenCounter,
                 turn: Callable[[], AbstractContextManager[_CountGroup]]):
        self.offset_tokenizer = counter.offset_tokenizer
        self._counter = counter
        self._turn = turn
        self._totals: OrderedDict[str, int] = OrderedDict()
        self._size = 0

    def clear(self) -> None:
        # Packing callbacks can form a reference cycle. Never wait for GC to release the text.
        self._totals.clear()
        self._size = 0

    def measure_batch(self, texts: Sequence[str], *, offset_tokenizer=None, parallel=True) -> TokenBatch:
        if offset_tokenizer is not None or not parallel or isinstance(texts, str):
            with self._turn():
                return self._counter.measure_batch(texts, offset_tokenizer=offset_tokenizer, parallel=False)
        missing = list(dict.fromkeys(t for t in texts if t not in self._totals))
        counted = {}
        for start in range(0, len(missing), 64):
            group = missing[start:start + 64]
            with self._turn() as count:
                counted.update(zip(group, count(group), strict=True))
        # Resolve the entire batch before evicting an earlier hit that also appears in this request.
        totals = tuple(counted[t] if t in counted else self._totals[t] for t in texts)
        for text, total in counted.items():
            size = sys.getsizeof(text) + self._ENTRY_BYTES
            if size > self._LIMIT // 4:
                continue
            while self._size + size > self._LIMIT:
                old, _ = self._totals.popitem(last=False)
                self._size -= sys.getsizeof(old) + self._ENTRY_BYTES
            self._totals[text] = total
            self._size += size
        return TokenBatch(totals, None)


__all__ = ["CompositeTotalTokenCounter", "DocumentCounter", "TOKEN_COUNT_CACHE_SIZE", "TokenBatch", "TokenOffsets"]
