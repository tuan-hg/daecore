"""Shared chunk emission, resource charging and split-record identities."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from daecore.chunking.structural import (
    MAX_SECTION_CHARS,
    TextPart,
    split_body_parts,
)
from daecore.input_budget import charge
from daecore.time_utils import leading_instant

from ._source import (
    ChunkDict,
)


def pack_lines(lines, max_chars: int) -> list[str]:
    """Pack whole rendered fields in order, accounting for their newline joins."""
    groups: list[str] = []
    current: list[str] = []
    current_length = 0
    for line in lines:
        separator = 1 if current else 0
        if current and current_length + separator + len(line) > max_chars:
            groups.append('\n'.join(current))
            current, current_length, separator = [], 0, 0
        current.append(line)
        current_length += separator + len(line)
    if current:
        groups.append('\n'.join(current))
    return groups


@dataclass(frozen=True)
class RecordFrame:
    """The repeated record identity and segment allowance of a structured row."""

    prefix: str
    max_chars: int
    format_name: str

    @property
    def payload_budget(self) -> int:
        return self.max_chars - len(self.prefix) - 96

    def render(self, units: list[str]) -> list[str]:
        groups = pack_lines(units, self.payload_budget)
        rendered = []
        for index, group in enumerate(groups, start=1):
            content = self.prefix + f'segment: {index}/{len(groups)}\n' + group
            if len(content) > self.max_chars:
                raise AssertionError(f'{self.format_name} continuation exceeds final envelope')
            rendered.append(content)
        return rendered


def to_chunk(*, source: str, source_path: str, content: str, **extra) -> ChunkDict:
    # Metadata strings (notably the file title) are shared references here.
    # Their repeated serialization counts toward output, not retained copies.
    charge(allocation=1024 + len(content) * 4, objects=1)
    output_bytes = len(content.encode('utf-8'))
    for value in extra.values():
        if isinstance(value, str):
            output_bytes += len(value.encode('utf-8'))
    charge(output=output_bytes)
    out: ChunkDict = {
        "source": source,
        "source_path": source_path,
        "content": content,
    }
    out.update({k: v for k, v in extra.items() if v is not None})
    return out


def mark_split_group(chunks: list[ChunkDict], start: int) -> None:
    """Bind generated fragments to their record and complete classifier input.

    The identity covers each fragment's section path and text, never its
    position, so an edit elsewhere in the file keeps this record's stamp.
    Identical repeated records share one identity and one classification.
    """
    if len(chunks) - start < 2:
        return
    digest = hashlib.sha256()
    for index in range(start, len(chunks)):
        for field in (chunks[index].get('section_path') or '', chunks[index]['content']):
            text = field.encode('utf-8')
            digest.update(len(text).to_bytes(8, 'big'))
            digest.update(text)
    group = digest.hexdigest()
    for index in range(start, len(chunks)):
        charge(allocation=256, output=len(group), objects=1)
        chunks[index]['metadata'] = {**(chunks[index].get('metadata') or {}), 'classification_group': group}


def append_sized_chunks(
    chunks: list[ChunkDict], *, source: str, source_path: str, content: str,
    section_path: str | None = None,
    header_length: int = 0,
    **extra,
) -> None:
    """Append `content` as one chunk, or several cap-sized parts (with a
    `(part N/M)` suffix on section_path) when it exceeds MAX_SECTION_CHARS.

    Bullet- and record-shaped extractors emit one chunk per entry; without this,
    an oversized bullet or record becomes a single chunk that silently truncates
    at the embedder's window. Mirrors the section chunker's `(part N/M)` scheme.
    ``header_length`` follows the splitter's exact cuts, including partial frames.
    """
    if len(content) <= MAX_SECTION_CHARS:
        chunks.append(to_chunk(
            source=source, source_path=source_path, content=content,
            section_path=section_path, header_length=header_length, **extra))
        return
    parts = split_body_parts(TextPart(content, header_length))
    start = len(chunks)
    for idx, part in enumerate(parts):
        if len(parts) > 1:
            sp = (
                f'{section_path} (part {idx + 1}/{len(parts)})'
                if section_path
                else f'part {idx + 1}/{len(parts)}'
            )
        else:
            sp = section_path
        if len(part.text) > MAX_SECTION_CHARS:
            raise AssertionError('sized chunk exceeds final envelope')
        chunks.append(to_chunk(
            source=source, source_path=source_path, content=part.text,
            section_path=sp,
            header_length=part.header_length,
            **extra))
    mark_split_group(chunks, start)


def written_date(raw: str | None) -> str | None:
    """A passage's written time: the UTC instant of a timestamp that names its
    offset, else the value's leading YYYY-MM-DD.

    Returns None on unparseable input; the field is optional.
    """
    if not raw or not isinstance(raw, str):
        return None
    instant = leading_instant(raw)
    if instant is not None:
        return instant
    if len(raw) >= 10 and raw[4] == '-' and raw[7] == '-':
        return raw[:10]
    return None
