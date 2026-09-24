"""Shared text, outlines and written links for source documents.

Format-specific structure is independent of search-passage chunking. Plain
text has one whole-file entry. These definitions read no store or filesystem.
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
from daecore.documents.outline import (
    AnchorKind,
    DocumentFormat,
    DocumentOutline,
    HeadingLocator,
    HeadingMatch,
    OutlineAnchor,
    OutlineEntry,
    match_heading,
    outline_document,
)
from daecore.documents.slugs import SlugCounter, github_slug
from daecore.documents.text import (
    RESOLVER_CONTRACT_VERSION,
    TextPositions,
    document_words,
    fingerprint,
    normalize_document_text,
)

__all__ = [
    'PROSE_PATHS_QUALIFIED',
    'RESOLVER_CONTRACT_VERSION',
    'AnchorKind',
    'DocumentFormat',
    'DocumentOutline',
    'HeadingLocator',
    'HeadingMatch',
    'LinkForm',
    'LinkKind',
    'OutlineAnchor',
    'OutlineEntry',
    'SlugCounter',
    'TargetKind',
    'TextPositions',
    'WrittenLink',
    'code_path',
    'document_words',
    'fingerprint',
    'github_slug',
    'heading_key',
    'link_target',
    'match_heading',
    'normalize_document_text',
    'outline_document',
    'written_links',
]
