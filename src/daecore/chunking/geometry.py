"""Selected token-true canonical and targeted parent/child geometry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
from daecore.chunking.structural import (
    TextPart,
    split_body_parts,
    validate_header_length,
    word_end,
)

_FRAMED_RECORD_SUFFIXES = frozenset({".csv", ".json", ".jsonl", ".ndjson"})


class TotalTokenCounter(Protocol):
    """Count one complete single-passage input, including its template."""

    identity: str

    def count_total(self, text: str) -> int: ...


@dataclass(frozen=True)
class PassageProjection:
    """Searchable passages plus canonical rows retained only for overflow."""

    passages: list[dict[str, object]]
    overflow_parents: list[dict[str, object]]


def _largest_fitting_prefix(
    text: str,
    *,
    counter: TotalTokenCounter,
    max_total_tokens: int,
) -> int:
    low = 1
    high = len(text)
    best = 0
    while low <= high:
        midpoint = (low + high) // 2
        if counter.count_total(text[:midpoint]) <= max_total_tokens:
            best = midpoint
            low = midpoint + 1
        else:
            high = midpoint - 1
    return best


def _split_to_token_limit(
    part: TextPart,
    *,
    counter: TotalTokenCounter,
    max_total_tokens: int,
) -> list[TextPart]:
    text = part.text
    if not text:
        return []
    parts: list[TextPart] = []
    remaining = text
    start = 0
    while remaining:
        if counter.count_total(remaining) <= max_total_tokens:
            parts.append(part.slice(start))
            break
        end = _largest_fitting_prefix(
            remaining,
            counter=counter,
            max_total_tokens=max_total_tokens,
        )
        if end < 1:
            raise ValueError("one character exceeds the passage token envelope")
        # The last resort still ends after a space when the piece holds one, past the header it repeats. A
        # tokenizer can count a shorter prefix as more tokens, so the moved cut must still fit.
        cut = word_end(remaining, 0, end, floor=max(part.header_length - start, 0))
        if cut < end and counter.count_total(remaining[:cut]) <= max_total_tokens:
            end = cut
        parts.append(part.slice(start, start + end))
        start += end
        remaining = remaining[end:]
    return parts


def split_structured_text_to_token_limit(
    text: str,
    *,
    counter: TotalTokenCounter,
    max_total_tokens: int,
) -> list[str]:
    """Fit structural passages to the exact single-passage token envelope."""
    return [part.text for part in _split_to_token_parts(
        TextPart(text), counter=counter, max_total_tokens=max_total_tokens,
    )]


def _split_to_token_parts(
    part: TextPart,
    *,
    counter: TotalTokenCounter,
    max_total_tokens: int,
) -> list[TextPart]:
    text = part.text

    if not text or counter.count_total(text) <= max_total_tokens:
        return [part] if text else []
    initial_budget = _largest_fitting_prefix(
        text,
        counter=counter,
        max_total_tokens=max_total_tokens,
    )
    if initial_budget < 64:
        return _split_to_token_limit(
            part,
            counter=counter,
            max_total_tokens=max_total_tokens,
        )
    budget = min(len(text) - 1, initial_budget)
    for _attempt in range(24):
        if budget < 64:
            break
        try:
            parts = split_body_parts(part, max_chars=budget)
        except ValueError:
            parts = []
        if parts:
            observed = [counter.count_total(item.text) for item in parts]
            maximum = max(observed)
            if maximum <= max_total_tokens:
                return parts
            budget = min(
                budget - 16,
                int(budget * max_total_tokens / maximum * 0.9),
            )
        else:
            budget -= 16
    raise ValueError(
        "structured content cannot be framed inside the passage token envelope"
    )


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


def _drop_detached_parser_frames(parts: list[TextPart]) -> list[TextPart]:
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

    def canonicalize(
        self,
        chunks: Sequence[Mapping[str, object]],
    ) -> list[dict[str, object]]:
        """Apply token-true canonical sizing only to registered data shapes."""

        projected: list[dict[str, object]] = []
        for source in chunks:
            chunk = dict(source)
            content = str(chunk.get("content") or "")
            header_length = validate_header_length(content, chunk.get("header_length", 0))
            suffix = PurePosixPath(str(chunk.get("source_path") or "")).suffix.lower()
            parts = (
                _split_to_token_parts(
                    TextPart(content, header_length),
                    counter=self.counter,
                    max_total_tokens=self.max_total_tokens,
                )
                if suffix in BOUNDED_CANONICAL_SUFFIXES
                else [TextPart(content, header_length)]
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
    ) -> PassageProjection:
        """Create searchable passages and retain only oversized parents."""

        passages: list[dict[str, object]] = []
        overflow_parents: list[dict[str, object]] = []
        for source in canonical_chunks:
            parent = dict(source)
            content = str(parent.get("content") or "")
            header_length = validate_header_length(content, parent.get("header_length", 0))
            parent_section = str(parent.get("section_path") or "") or None
            parent_hash = passage_content_hash(content)
            parent_qrel = str(parent.get("qrel_target_id") or "")
            parts = _split_to_token_parts(
                TextPart(content, header_length),
                counter=self.counter,
                max_total_tokens=self.max_total_tokens,
            )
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
    "HybridChunkGeometry",
    "PassageProjection",
    "TotalTokenCounter",
    "split_structured_text_to_token_limit",
]
