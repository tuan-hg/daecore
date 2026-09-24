"""Shared text and written-link rules for source documents.

Extraction retains normalized UTF-8 positions and unresolved targets.
These definitions depend on no store, server or filesystem reader.
"""

from daecore.documents.links import (
    PROSE_PATHS_QUALIFIED,
    LinkForm,
    LinkKind,
    TargetKind,
    WrittenLink,
    code_path,
    heading_key,
    link_target,
    written_links,
)
from daecore.documents.text import (
    RESOLVER_CONTRACT_VERSION,
    TextPositions,
    document_words,
    fingerprint,
    normalize_document_text,
)

__all__ = [
    'LinkForm',
    'LinkKind',
    'PROSE_PATHS_QUALIFIED',
    'RESOLVER_CONTRACT_VERSION',
    'TargetKind',
    'TextPositions',
    'WrittenLink',
    'code_path',
    'document_words',
    'fingerprint',
    'heading_key',
    'link_target',
    'normalize_document_text',
    'written_links',
]
