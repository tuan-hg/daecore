"""Document identities: the normalized path of a source file, and the ``doc_`` ids
of an indexed file and of each heading in it.
"""
from __future__ import annotations

import json
import re

from daecore.evidence_identity import EvidenceKind, derive


def normalize_path(value: str) -> str:
    # Whitespace is part of a filename, not formatting around an input field.
    path = str(value or "").replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return re.sub(r"/+", "/", path)


def document_id(workspace_id: str, source_path: str) -> str:
    """The ``doc_`` id of one indexed file: its workspace and normalized path."""
    return derive(
        EvidenceKind.DOCUMENT,
        f'document\nfile\nworkspace:{workspace_id}\n{normalize_path(source_path)}',
    )


def heading_id(
    workspace_id: str,
    source_path: str,
    path: tuple[str, ...],
    duplicate: int,
) -> str:
    """The ``doc_`` id of one heading: its file, heading path and duplicate number."""
    if not path:
        return document_id(workspace_id, source_path)
    heading_path = json.dumps(list(path), ensure_ascii=False, separators=(',', ':'))
    return derive(
        EvidenceKind.DOCUMENT,
        f'document\nheading\nworkspace:{workspace_id}\n{normalize_path(source_path)}\n'
        f'{heading_path}\n{duplicate}',
    )


__all__ = [
    'document_id',
    'heading_id',
    'normalize_path',
]
