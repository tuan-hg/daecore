"""Selected token-true canonical and targeted parent/child geometry."""

from __future__ import annotations

from collections.abc import Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Protocol

from daecore.chunk_identity import (
    canonical_parent_id,
    passage_content_hash,
    passage_id,
    stable_qrel_target_id,
)
from daecore.chunking.contract import (
    BOUNDED_CANONICAL_SUFFIXES,
)
from daecore.chunking.counter import TokenBatch, TokenOffsets
from daecore.chunking.structural import (
    TextPart,
    split_body_parts,
    validate_header_length,
    word_end,
)
from daecore.input_budget import DocumentLimitExceeded

_FRAMED_RECORD_SUFFIXES = frozenset({".csv", ".json", ".jsonl", ".ndjson"})


class TotalTokenCounter(Protocol):
    """Count one complete single-passage input, including its template."""

    identity: str

    @property
    def artifact_sha256(self) -> dict[str, str]: ...

    def count_total(self, text: str) -> int: ...

    def measure_batch(self, texts: Sequence[str], *, offset_tokenizer: str | None = None) -> TokenBatch: ...


@dataclass(frozen=True)
class PassageProjection:
    """Searchable passages plus canonical rows retained only for overflow."""

    passages: list[dict[str, object]]
    overflow_parents: list[dict[str, object]]


@dataclass(frozen=True)
class FileFit:
    """Verified renderings, including their frame lengths, for one file's two geometry phases."""

    pieces: dict[TextPart, tuple[TextPart, ...]]


def _source_part(row: Mapping[str, object]) -> TextPart:
    content = str(row.get("content") or "")
    return TextPart(content, validate_header_length(content, row.get("header_length", 0)))


def _suffix(row: Mapping[str, object]) -> str:
    return PurePosixPath(str(row.get("source_path") or "")).suffix.lower()


def _short_layout(
    part: TextPart, offsets: TokenOffsets, limit: int, *, words: bool,
) -> tuple[TextPart, ...]:
    start = 0
    pieces = []
    while start < len(part.text):
        end = offsets.propose_prefix(limit, start=start)
        if end is None:
            end = start + 1
        if words:
            end = word_end(part.text, start, end, floor=part.header_length)
        pieces.append(part.slice(start, end))
        start = end
    return tuple(pieces)


def _structural_fit(
    part: TextPart, width: int, limit: int, counts: dict[str, int],
) -> Generator[Sequence[str], None, tuple[TextPart, ...] | None]:
    for _ in range(24):
        if width < 64:
            break
        try:
            layout = tuple(split_body_parts(part, max_chars=width))
        except ValueError:
            layout = ()
        if layout:
            yield [piece.text for piece in layout]
            maximum = max(counts[piece.text] for piece in layout)
            if maximum <= limit:
                return layout
            width = min(width - 16, int(width * limit / maximum * 0.9))
        else:
            width -= 16
    return None


def _prefix_length(text: str, limit: int, counts: dict[str, int]) -> Generator[Sequence[str], None, int]:
    """Repeat the predecessor's probes only when offset proposals could not be verified."""
    low, high, best = 1, len(text), 0
    while low <= high:
        midpoint = (low + high) // 2
        prefix = text[:midpoint]
        yield (prefix,)
        if counts[prefix] <= limit:
            best = midpoint
            low = midpoint + 1
        else:
            high = midpoint - 1
    return best


def _recover(part: TextPart, limit: int, counts: dict[str, int]) -> Generator[Sequence[str], None, tuple[TextPart, ...]]:
    # Start at the same width as the old cutter. A narrower failed rendering is
    # no proof that a wider one fails: tokenization can merge across the cut.
    width = yield from _prefix_length(part.text, limit, counts)
    if width >= 64:
        layout = yield from _structural_fit(part, min(len(part.text) - 1, width), limit, counts)
        if layout:
            return layout
        raise ValueError("structured content cannot be framed inside the passage token envelope")

    pieces = []
    start = 0
    while start < len(part.text):
        remaining = part.text[start:]
        yield (remaining,)
        if counts[remaining] <= limit:
            pieces.append(part.slice(start))
            break
        end = yield from _prefix_length(remaining, limit, counts)
        if end < 1:
            raise ValueError("one character exceeds the passage token envelope")
        word = word_end(remaining, 0, end, floor=max(part.header_length - start, 0))
        if word < end:
            yield (remaining[:word],)
            if counts[remaining[:word]] <= limit:
                end = word
        pieces.append(part.slice(start, start + end))
        start += end
    return tuple(pieces)


def _fit_overflow(
    part: TextPart, offsets: TokenOffsets, limit: int, counts: dict[str, int],
) -> Generator[Sequence[str], None, tuple[TextPart, ...]]:
    # The other tokenizer can be denser. Scale the offset proposal by the
    # observed ratio for this chunk alone. Only exact rendered totals decide.
    proposal = round(limit * (len(offsets.spans) + offsets.special_tokens) / counts[part.text])
    width = min(len(part.text) - 1, offsets.propose_prefix(min(limit, proposal)) or 1)
    if width >= 64:
        try:
            layout = yield from _structural_fit(part, width, limit, counts)
        except DocumentLimitExceeded:
            # A speculative width can create too many fragments. The historical
            # width gets its ordinary guarded render before the file is refused.
            layout = None
        if layout:
            return layout
    else:
        words = _short_layout(part, offsets, limit, words=True)
        hard = _short_layout(part, offsets, limit, words=False)
        yield [p.text for layout in (words, hard) for p in layout]
        for layout in (words, hard):
            if all(counts[p.text] <= limit for p in layout):
                return layout
    return (yield from _recover(part, limit, counts))


def _fit(parts: Iterable[TextPart], counter: TotalTokenCounter, limit: int) -> FileFit:
    sources = list(dict.fromkeys(parts))
    texts = list(dict.fromkeys(p.text for p in sources if p.text))
    if not texts:
        return FileFit({p: () for p in sources})
    artifacts = counter.artifact_sha256
    # Counter identity depends on the artifacts, regardless of their consumer labels.
    proposer = min(artifacts, key=artifacts.__getitem__)
    first = counter.measure_batch(texts, offset_tokenizer=proposer)
    assert first.offsets is not None
    counts = dict(zip(texts, first.totals, strict=True))
    offsets = dict(zip(texts, first.offsets, strict=True))
    pieces = {}
    pending = {}
    for source in sources:
        if not source.text or counts[source.text] <= limit:
            pieces[source] = (source,) if source.text else ()
        else:
            pending[source] = _fit_overflow(source, offsets[source.text], limit, counts)

    # Advance independent chunks together. A count belongs to its exact string,
    # even when another chunk supplied it or has a different header length.
    while pending:
        missing = {}
        for source, search in list(pending.items()):
            try:
                while True:
                    requests = next(search)
                    unknown = [text for text in requests if text not in counts]
                    if unknown:
                        missing.update(dict.fromkeys(unknown))
                        break
            except StopIteration as done:
                pieces[source] = done.value
                del pending[source]
        if missing:
            batch = list(missing)
            counts.update(zip(batch, counter.measure_batch(batch).totals, strict=True))
    # Bounded canonical pieces can return as individual parents after identity
    # assignment. Identical text with a different frame remains a different key.
    for layout in tuple(pieces.values()):
        for piece in layout:
            pieces.setdefault(piece, (piece,))
    return FileFit(pieces)


def split_structured_text_to_token_limit(
    text: str, *, counter: TotalTokenCounter, max_total_tokens: int,
) -> list[str]:
    part = TextPart(text)
    return [p.text for p in _fit([part], counter, max_total_tokens).pieces[part]]


def _is_fraction(value: str) -> bool:
    numerator, separator, denominator = value.partition("/")
    return bool(
        separator
        and numerator.isascii() and numerator.isdecimal()
        and denominator.isascii() and denominator.isdecimal()
        and any(char != '0' for char in numerator)
        and any(char != '0' for char in denominator)
    )


def _is_detached_parser_frame(text: str) -> bool:
    """Identify generated record labels that carry no source payload."""

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    for line in lines:
        label, separator, value = line.partition(":")
        if separator and label in {"record", "row"} and value.strip().isdigit():
            continue
        if separator and label == "segment" and _is_fraction(value.strip()):
            continue
        if separator and label == "columns" and value.strip():
            continue
        field, marker, fraction = line.rpartition(" segment ")
        if marker and field.startswith("field ") and _is_fraction(fraction):
            continue
        return False
    return True


def _drop_detached_parser_frames(parts: Sequence[TextPart]) -> Sequence[TextPart]:
    """Remove parser-generated labels detached from their bounded payload."""

    payload_parts = [part for part in parts if not _is_detached_parser_frame(part.text)]
    return payload_parts or parts


class HybridChunkGeometry:
    """Bound structured canonical chunks and project only residual overflows."""

    def __init__(
        self,
        *,
        counter: TotalTokenCounter,
        max_total_tokens: int,
    ) -> None:
        if max_total_tokens < 1:
            raise ValueError("max_total_tokens must be positive")
        self.counter = counter
        self.max_total_tokens = int(max_total_tokens)

    def fit_file(self, chunks: Sequence[Mapping[str, object]]) -> FileFit:
        """Fit before assigning identities. Projection consumes this same file-local result."""
        return _fit((_source_part(row) for row in chunks), self.counter, self.max_total_tokens)

    def canonicalize(
        self,
        chunks: Sequence[Mapping[str, object]],
        *,
        fitted: FileFit | None = None,
    ) -> list[dict[str, object]]:
        """Apply token-true canonical sizing only to registered data shapes."""

        projected: list[dict[str, object]] = []
        if fitted is None:
            fitted = self.fit_file([row for row in chunks if _suffix(row) in BOUNDED_CANONICAL_SUFFIXES])
        for source in chunks:
            chunk = dict(source)
            original = _source_part(chunk)
            suffix = _suffix(chunk)
            parts = (
                fitted.pieces[original]
                if suffix in BOUNDED_CANONICAL_SUFFIXES
                else [original]
            )
            if suffix in _FRAMED_RECORD_SUFFIXES:
                parts = _drop_detached_parser_frames(parts)
            for ordinal, part in enumerate(parts, start=1):
                row = dict(chunk)
                row["content"] = part.text
                row["header_length"] = part.header_length
                if len(parts) > 1:
                    base = str(chunk.get("section_path") or "chunk")
                    row["section_path"] = f"{base} (token geometry {ordinal}/{len(parts)})"
                projected.append(row)
        return projected

    def project(
        self,
        canonical_chunks: Sequence[Mapping[str, object]],
        *,
        fitted: FileFit | None = None,
    ) -> PassageProjection:
        """Create searchable passages and retain only oversized parents."""

        passages: list[dict[str, object]] = []
        overflow_parents: list[dict[str, object]] = []
        if fitted is None:
            fitted = self.fit_file(canonical_chunks)
        for source in canonical_chunks:
            parent = dict(source)
            content = str(parent.get("content") or "")
            parent_section = str(parent.get("section_path") or "") or None
            parent_hash = passage_content_hash(content)
            parent_qrel = str(parent.get("qrel_target_id") or "")
            parts = fitted.pieces[_source_part(parent)]
            if not parts:
                continue
            parent_id = canonical_parent_id(
                source_uid=str(parent["source_uid"]),
                atom_identity=str(parent["atom_identity"]),
                parent_content_hash=parent_hash,
            )
            if len(parts) > 1:
                parent.update(
                    id=parent_id,
                    parent_id=parent_id,
                    parent_content_hash=parent_hash,
                    parent_qrel_target_id=parent_qrel,
                    passage_count=len(parts),
                    passage_ordinal=0,
                )
                overflow_parents.append(parent)
            for ordinal, part in enumerate(parts):
                row = dict(parent)
                section_path = parent_section
                if len(parts) > 1:
                    base = parent_section or "chunk"
                    section_path = f"{base} (passage {ordinal + 1}/{len(parts)})"
                content_hash = passage_content_hash(part.text)
                row["header_length"] = part.header_length
                row.update(
                    id=(
                        passage_id(
                            parent_id=parent_id,
                            passage_ordinal=ordinal,
                            passage_content_hash=content_hash,
                        )
                        if len(parts) > 1
                        else parent_id
                    ),
                    content=part.text,
                    section_path=section_path,
                    parent_id=parent_id,
                    parent_content_hash=parent_hash,
                    parent_qrel_target_id=parent_qrel,
                    passage_content_hash=content_hash,
                    passage_count=len(parts),
                    passage_ordinal=ordinal,
                )
                if len(parts) > 1:
                    row["qrel_target_id"] = stable_qrel_target_id(
                        source_uid=str(row["source_uid"]),
                        revision_occurrence_id=str(row["revision_occurrence_id"]),
                        atom_identity=str(row["atom_identity"]),
                        passage_hash=content_hash,
                        passage_ordinal=ordinal,
                    )
                passages.append(row)
        return PassageProjection(
            passages=passages,
            overflow_parents=overflow_parents,
        )


__all__ = [
    "BOUNDED_CANONICAL_SUFFIXES",
    "FileFit",
    "HybridChunkGeometry",
    "PassageProjection",
    "TotalTokenCounter",
    "split_structured_text_to_token_limit",
]
