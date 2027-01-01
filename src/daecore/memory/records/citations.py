"""Citations: the evidence an owned memory's body names, each bound to what it cited when it was made.

A cited memory binds its revision. A cited document, passage, imported memory or source file binds a locator of the
quoted words. A binding is written once, when the agent cites, and never rewritten; reads judge whether it still holds.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from daecore.document_formats import is_text_document
from daecore.documents.identity import heading_id
from daecore.documents.locators import (
    DocumentLocator,
    LocatorError,
    locate_citation,
    locate_records_file,
    locator_from_binding,
    quote_spans,
)
from daecore.documents.outline import DocumentOutline
from daecore.documents.source_quotes import locate_source_quote
from daecore.evidence_identity import EvidenceKind, derive
from daecore.source_identity import is_native_source_id
from daecore.time_utils import format_time

CITATION_RELATION = 'cites'
CITATION_QUOTES = ('source_quote', 'target_quote')
EDGE_IDENTITY_SCHEMA = 'edge.v1'
CITATIONS_PER_RECORD_MAX = 32
CITATION_QUOTE_MAX_CHARS = 512
CITED_KINDS = (
    EvidenceKind.MEMORY, EvidenceKind.IMPORTED, EvidenceKind.CORPUS, EvidenceKind.DOCUMENT,
)
_RECORD_BINDING_FIELDS = frozenset({'incarnation_id', 'content_revision'})
_QUOTE_REQUIRED = (
    'a citation of a file, a passage or an imported memory needs target_quote: the words this claim rests on, copied '
    'as the file writes them; a citation saved without one cannot be renewed: edit it, adding a target_quote'
)
_NOTHING_TO_QUOTE = (
    "this passage holds only lines the file's reader wrote, such as a page heading, so it has no words to quote "
    'and cannot be cited; cite its file or one of its headings with a target_quote'
)


class CitationError(ValueError):
    """A citation request cannot be recorded as asked; ``code`` is stable.

    ``retryable`` marks a failure of the lookup rather than of the request. ``memory_id`` names a memory the refusal is
    about, such as a retired one, and ``entry`` the citation at fault where the request wrote it, such as ``add[0]``.
    """

    def __init__(self, code: str, message: str, *, retryable: bool = False, memory_id: str | None = None,
                 field: str | None = None, entry: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.memory_id = memory_id
        self.field = field
        self.entry = entry

    def at(self, entry: str | None) -> CitationError:
        """This refusal, naming the citation where the request wrote it, and a malformed argument as the field at fault."""
        prefix = '' if entry is None else f'{entry}: '
        return CitationError(self.code, f'{prefix}{self}', retryable=self.retryable, memory_id=self.memory_id,
                             field=None if self.field is None else '.'.join(filter(None, (entry, self.field))), entry=entry)


@dataclass(frozen=True)
class CitationInput:
    """One normalized citation request: a target and optional exact quotes."""

    target_id: str | None
    source_quote: str | None = None
    target_quote: str | None = None
    # Where the request wrote it, such as `citations[0]`.
    entry: str | None = field(default=None, compare=False)
    # A workspace file path naming the target instead of ``target_id``, read as a link root is.
    target_path: str | None = None
    # The workspace and path of the source file a saved citation quotes, for a renewal of it.
    source: tuple[str, str] | None = None
    # For kept words: the locator the citation was bound under; they are sought again only where it names.
    renewing: DocumentLocator | None = None
    # The quotes an edit leaves out, which stay as the saved citation has them.
    keeps: frozenset[str] = frozenset()

    @property
    def lookup(self) -> str | tuple[str, ...]:
        """What finds the target: an id, ``('path', spec)`` for an indexed file, ``('file', spec)`` for a source file, or
        ``('source', workspace, path)`` for the one a saved citation quotes."""
        if self.source is not None:
            return ('source', *self.source)
        if self.target_path is None:
            return self.target_id
        in_file = self.target_quote is not None and not names_text_document(self.target_path)
        return 'file' if in_file else 'path', self.target_path


def names_text_document(spec: str) -> bool:
    """Whether a path as a request writes it, perhaps with ``#heading``, names a document the index keeps as text."""
    return any(is_text_document(name) for name in (spec, spec.partition('#')[0], spec.rpartition('#')[0]))


@dataclass(frozen=True)
class DocumentTarget:
    """Where a document citation's words are placed.

    ``outline`` is None for a records file, which keeps no text. ``entry`` names a cited heading (0 is the whole file).
    ``passage`` is where an indexed passage or imported memory lies, as UTF-8 byte offsets, and ``runs`` the ranges of
    its own text, which is empty when a decoder wrote every line of it.
    """

    scope: str
    path: str
    outline: DocumentOutline | None
    input_digest: str
    entry: int | None = None
    passage: tuple[int, int] | None = None
    runs: tuple[tuple[int, int], ...] | None = None
    renewing: DocumentLocator | None = None
    # A source file's text as it is now. It has no outline, and its quote is found by rules of its own.
    source_text: str | None = None


@dataclass(frozen=True)
class CitationTarget:
    """One resolved, currently available citation target: an owned memory's ``binding``, or the ``document`` in which
    one citation's words produce it."""

    id: str
    content: str
    binding: dict[str, Any] | None = None
    document: DocumentTarget | None = None


def quote_span(text: str, quote: str, *, role: str, within: str) -> list[int]:
    """Resolve one quote to the half-open UTF-8 byte span of its only match in ``text``, which ``within`` names in a
    refusal. The whitespace between its words may differ from the text's."""
    found = list(quote_spans(text, quote))
    if not found:
        raise CitationError('quote_not_found', (
            f'{role} does not occur in {within}; quote its words as written there '
            '(spacing and line breaks may differ)'
        ))
    if len(found) > 1:
        # The text may be the agent's own, so the refusal names offsets, not words.
        starts = [str(start) for start, _ in found[:3]]
        listed = starts[0] if len(starts) == 1 else ', '.join(starts[:-1]) + ' and ' + starts[-1]
        raise CitationError('ambiguous_quote', (
            f'{role} occurs {len(found)} times in {within}, at character offsets {listed}'
            f'{" among others" if len(found) > 3 else ""}; quote more of the surrounding words so it occurs once'
        ))
    start, end = found[0]
    prefix = len(text[:start].encode('utf-8'))
    return [prefix, prefix + len(text[start:end].encode('utf-8'))]


def binds_memory(binding: dict[str, Any]) -> bool:
    """Whether a binding is an owned memory's revision rather than a locator into a document."""
    return set(binding) == _RECORD_BINDING_FIELDS


def quoted_source(entry: dict[str, Any]) -> tuple[str, str] | None:
    """The workspace and path of the source file a citation quotes, which the file itself judges; None for any other.

    The saved entry alone decides, so indexing that file later, or leaving it out, never changes who judges it.
    """
    binding = entry['target_binding']
    if binds_memory(binding) or entry['target_quote'] is None:
        return None
    indexed = is_text_document(binding['path']) or is_native_source_id(binding['scope'])
    return None if indexed else (binding['scope'], binding['path'])


def cited_file(entry: dict[str, Any]) -> tuple[str, str] | None:
    """The workspace and path of the project file a citation rests on, whoever judges it; None for a memory or a file
    an agent keeps outside every project."""
    binding = entry['target_binding']
    if binds_memory(binding) or is_native_source_id(binding['scope']):
        return None
    return binding['scope'], binding['path']


def cites_document(entry: dict[str, Any]) -> bool:
    """Whether a citation entry points into an indexed document, which the index judges."""
    return not binds_memory(entry['target_binding']) and quoted_source(entry) is None


def record_citations(record: Any) -> tuple[tuple[str, dict[str, Any]], ...]:
    """Every citation a record's body makes, each with its owner, ``body``: the one place a citation is made."""

    return tuple(('body', entry) for entry in record.citations)


def record_binding(record: Any) -> dict[str, str]:
    """The binding of one cited owned memory: that exact revision, so a correction forces a new judgment. An imported
    memory reflects a file somebody else owns, so it is cited through a locator into that file."""
    if not record.is_owned:
        raise ValueError(f'{record.id} is mirrored memory, cited through a locator into its file')
    return {
        'incarnation_id': str(record.incarnation_id),
        'content_revision': str(record.correction_revision_identity),
    }


def _located(document: DocumentTarget, content: str, quote: str | None) -> DocumentLocator:
    """The locator of a citation's words in its document. It must quote them, because without them any edit to its whole
    section or file would flag it; an indexed records file keeps no text to quote and is cited whole."""
    if quote is None and (document.outline is not None or document.source_text is not None):
        nothing_to_quote = document.runs is not None and not document.runs
        raise CitationError('quote_required', _NOTHING_TO_QUOTE if nothing_to_quote else _QUOTE_REQUIRED,
                            field='target_quote')
    try:
        if document.source_text is not None:
            return locate_source_quote(document.source_text, quote or '', scope=document.scope, path=document.path,
                                       renewing=document.renewing)
        if document.outline is None:
            return locate_records_file(
                scope=document.scope, path=document.path,
                input_digest=bytes.fromhex(document.input_digest), quote=quote,
            )
        return locate_citation(
            document.outline, scope=document.scope, path=document.path,
            quote=quote, entry=document.entry, passage=document.passage, runs=document.runs,
            renewing=document.renewing,
        )
    except LocatorError as exc:
        if exc.code == 'quote_not_found' and next(quote_spans(content, quote), None) is not None:
            where = "the passage's own words" if document.passage is not None else 'the document'
            raise CitationError(exc.code, (
                f'target_quote is in the passage as recall shows it but not in {where}: the title '
                'and heading lines shown before a passage are display text, a table header or code fence it '
                "repeats is a copy, quoted where the document writes it, and a line the file's reader wrote, "
                "such as a page heading or a page's links, is not the file's words at all; quote the "
                'words as the document writes them'
            )) from exc
        raise CitationError(exc.code, str(exc), field=exc.field) from exc


def bind_target(
    target: CitationTarget, target_quote: str | None,
) -> tuple[CitationTarget, list[int] | None, str | None]:
    """The target as one citation binds it, the span of its quoted words and the quote it keeps."""
    document = target.document
    if document is None:
        span = (quote_span(target.content, target_quote, role='target_quote', within='the cited memory')
                if target_quote is not None else None)
        return target, span, target_quote
    locator = _located(document, target.content, target_quote)
    if locator.quote is not None and len(locator.quote) > CITATION_QUOTE_MAX_CHARS:
        # The citation keeps the words as the file spaces them, which can be wider than the request wrote them.
        raise CitationError('invalid_request', (
            f'the words of target_quote take {len(locator.quote)} characters as the file spaces them, over the limit of '
            f'{CITATION_QUOTE_MAX_CHARS}; quote fewer words'), field='target_quote')
    bound_id = target.id
    if document.renewing is not None:
        # A renewal names the heading now holding the words, so a passage it renews never reads as the whole file.
        heading = locator.heading
        bound_id = heading_id(document.scope, document.path, heading.path if heading else (),
                              heading.duplicate if heading else 0)
    bound = CitationTarget(id=bound_id, content=target.content, binding=locator.to_binding())
    return bound, list(locator.span) if locator.span is not None else None, locator.quote


def _binding_identity(target: CitationTarget, *, target_quote: str | None) -> str:
    """What names a bound target across re-chunking, re-syncs and rebuilds: a memory's incarnation, or a locator's file
    and cited words, never an occurrence id or fingerprint. An imported memory is named too, so two memories of one
    section cited by the same words are two citations."""
    binding = target.binding or {}
    if binds_memory(binding):
        return f'{target.id}\nincarnation={binding["incarnation_id"]}'
    words = locator_from_binding(binding, quote=target_quote, span=None).durable_identity
    return f'{target.id}\n{words}' if target.id.startswith('imp_') else words


def edge_identity(
    *,
    source_id: str,
    source_incarnation_id: str,
    target: CitationTarget,
    source_quote: str | None,
    target_quote: str | None,
) -> str:
    """One deterministic identity for one citation a memory body asserts."""
    return derive(EvidenceKind.EDGE, json.dumps({
        'format': EDGE_IDENTITY_SCHEMA,
        'relation': CITATION_RELATION,
        'source': f'record:{source_id}\nincarnation={source_incarnation_id}',
        'target': _binding_identity(target, target_quote=target_quote),
        'source_quote': source_quote,
        'target_quote': target_quote,
    }, sort_keys=True, separators=(',', ':'), ensure_ascii=False))


def build_citation_entry(
    *,
    source_record: Any,
    target: CitationTarget,
    source_quote: str | None,
    target_quote: str | None,
    now: Any,
) -> dict[str, Any]:
    """Bind the target, then mint one materialized citation entry for a body and its edge. A refusal names the target,
    so the agent knows which citation to fix."""
    if target.id == source_record.id:
        raise CitationError('self_citation', 'a memory cannot cite itself')
    try:
        bound, target_span, target_quote = bind_target(target, target_quote)
        source_span = (
            quote_span(source_record.content, source_quote, role='source_quote', within="the memory's body")
            if source_quote is not None else None
        )
    except CitationError as exc:
        named = target.document.path if target.id.startswith('doc_') else target.id
        raise CitationError(exc.code, f'the citation of {named}: {exc}', retryable=exc.retryable,
                            memory_id=exc.memory_id, field=exc.field) from exc
    return {
        'edge_id': edge_identity(source_id=source_record.id, source_incarnation_id=str(source_record.incarnation_id),
                                 target=bound, source_quote=source_quote, target_quote=target_quote),
        'target_id': bound.id,
        'target_binding': dict(bound.binding),
        'source_quote': source_quote,
        'source_span': source_span,
        'target_quote': target_quote,
        'target_span': target_span,
        'at': format_time(now),
    }


def rebind_citation_entry(entry: dict[str, Any], *, source_record: Any) -> dict[str, Any] | None:
    """Carry one body citation onto another memory, its target binding unchanged and not judged again. None when it is
    bound to quoted words the new body does not hold exactly once: it has nothing to stay bound to."""
    source_quote = entry.get('source_quote')
    source_span = None
    if source_quote is not None:
        try:
            source_span = quote_span(source_record.content, source_quote, role='source_quote',
                                     within="the replacement's body")
        except CitationError:
            return None
    target = CitationTarget(id=entry['target_id'], content='', binding=dict(entry['target_binding']))
    return {
        **entry,
        'edge_id': edge_identity(
            source_id=source_record.id, source_incarnation_id=str(source_record.incarnation_id),
            target=target, source_quote=source_quote, target_quote=entry.get('target_quote'),
        ),
        'source_quote': source_quote,
        'source_span': source_span,
    }


def refuse_retired_targets(entries: Sequence[dict[str, Any]], retired: frozenset[str]) -> None:
    """Refuse citing a record the same correction retires, which committed rows still show as current."""
    for entry in entries:
        if entry['target_id'] in retired:
            raise CitationError(
                'replacement_cites_target',
                f"{entry['target_id']} is retired by this correction and cannot be cited",
            )


def refuse_held_retired_targets(record: Any, retired: frozenset[str]) -> None:
    """Refuse a correction whose reused replacement already cites a record it retires, which would read gone from the
    commit on; the owner removes it first."""
    for entry in record.citations:
        if entry['target_id'] in retired:
            raise CitationError(
                'replacement_cites_target',
                f"{record.id} already cites {entry['target_id']}, which this correction retires; "
                f"remove citation {entry['edge_id']} with update_citations, then correct again",
            )


__all__ = [
    'CITATIONS_PER_RECORD_MAX',
    'CITATION_QUOTE_MAX_CHARS',
    'CITATION_QUOTES',
    'CITATION_RELATION',
    'CITED_KINDS',
    'CitationError',
    'CitationInput',
    'CitationTarget',
    'DocumentTarget',
    'bind_target',
    'binds_memory',
    'build_citation_entry',
    'cited_file',
    'cites_document',
    'edge_identity',
    'names_text_document',
    'quote_span',
    'quoted_source',
    'rebind_citation_entry',
    'record_binding',
    'record_citations',
    'refuse_held_retired_targets',
    'refuse_retired_targets',
]
