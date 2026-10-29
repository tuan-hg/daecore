"""Deterministic plaintext blocks through the shared structural splitter."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from daecore.chunking.structural import (
    split_long_body as _split_long_body,
)
from daecore.input_budget import bounded_parse

from ._chunks import to_chunk
from ._source import (
    ChunkDict,
    read_source_text,
    relpath,
)


@bounded_parse
def parse_plaintext_blocks(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> list[ChunkDict]:
    """Plain-text file → fixed-size blocks with overlap.

    No markdown parsing, no semantic chunking. Reuses `_split_long_body`
    so the block envelope matches the rest of the pipeline:
    ~MAX_SECTION_CHARS chars with the shared structural overlap,
    sentence-boundary-preferring at cuts.

    Boundaries are deterministic. Model-based semantic splitting would add
    inference solely to choose cuts; structural splitting and exact token
    sizing are sufficient for this contract. This is a cost and complexity
    choice, not a claim of measured superiority over semantic splitting.

    Optional metadata from filename: YYYY-MM-DD prefix sets `date`; file
    stem becomes `title` (override with `title_from_filename = false`).
    """
    try:
        content = read_source_text(filepath)
    except OSError:
        return []
    if not content.strip():
        return []

    rel = relpath(filepath, repo_root)
    stem = Path(filepath).stem

    date_match = re.match(r'(\d{4}-\d{2}-\d{2})', stem)
    date = date_match.group(1) if date_match else None

    use_stem_title = bool(options.get('title_from_filename', True))
    title = stem if use_stem_title else None

    blocks = _split_long_body(content)
    chunks: list[ChunkDict] = []
    for i, block in enumerate(blocks):
        body = (
            block
            if re.match(r'^line \d+ segment \d+/\d+\n', block)
            else block.strip()
        )
        if not body:
            continue
        section_path = (
            f'block {i + 1}/{len(blocks)}' if len(blocks) > 1 else None
        )
        chunks.append(to_chunk(
            source=source_name,
            source_path=rel,
            content=body,
            date=date,
            title=title,
            section_path=section_path,
        ))
    return chunks
