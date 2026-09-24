"""Shared outlines, written links and citation locators for source documents.

Locators preserve what was cited and compare indexed text when read. These
rules are independent of search-passage chunking and read no store or filesystem.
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
from daecore.documents.locators import (
    CitationStatus,
    DocumentLocator,
    LocatorError,
    LocatorReading,
    locate_citation,
    locate_records_file,
    locator_from_binding,
    passage_span,
    read_locator,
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
    'CitationStatus',
    'DocumentFormat',
    'DocumentLocator',
    'DocumentOutline',
    'HeadingLocator',
    'HeadingMatch',
    'LinkForm',
    'LinkKind',
    'LocatorError',
    'LocatorReading',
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
    'locate_citation',
    'locate_records_file',
    'locator_from_binding',
    'match_heading',
    'normalize_document_text',
    'outline_document',
    'passage_span',
    'read_locator',
    'written_links',
]
