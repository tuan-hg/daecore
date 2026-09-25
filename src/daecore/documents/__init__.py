"""Shared evidence rules for indexed corpus and mirrored source files.

Format-specific extraction supplies normalized text, an outline where the
format has reliable structure, anchors and written links. Index writers,
citation resolution and navigation share these definitions. Plain text has
a file outline without headings; record files retain only file identity.
The model and resolver depend on no memory store, server or filesystem reader.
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
from daecore.documents.resolution import (
    LinkSource,
    LinkView,
    Resolution,
    VisibleDocument,
    fold_path,
    incoming_keys,
    link_keys,
    resolve_fragment,
    resolve_link,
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
    'LinkSource',
    'LinkView',
    'LocatorError',
    'LocatorReading',
    'OutlineAnchor',
    'OutlineEntry',
    'Resolution',
    'SlugCounter',
    'TargetKind',
    'TextPositions',
    'VisibleDocument',
    'WrittenLink',
    'code_path',
    'document_words',
    'fingerprint',
    'fold_path',
    'github_slug',
    'heading_key',
    'incoming_keys',
    'link_keys',
    'link_target',
    'locate_citation',
    'locate_records_file',
    'locator_from_binding',
    'match_heading',
    'normalize_document_text',
    'outline_document',
    'passage_span',
    'read_locator',
    'resolve_fragment',
    'resolve_link',
    'written_links',
]
