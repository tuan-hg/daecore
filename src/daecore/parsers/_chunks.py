"""Shared chunk emission, resource charging and split-record identities."""
from __future__ import annotations

import hashlib

from daecore.input_budget import charge

from ._source import (
    ChunkDict,
)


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
