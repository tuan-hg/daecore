"""Canonical citations: the typed relationships an owned memory asserts.

A citation is one assertion by an owned memory body that a specific record
supports it. The record keeps its current citation set materialized beside an
opaque revision token, and every change lands as one replayable
``citations_changed`` event, so checkpoint replay reproduces exactly the set
the store serves. The graph projection reads those events; it is never a
second authority for membership.

Endpoint binding follows the cited words. An owned target binds its stored
incarnation and content revision. A document target -- a corpus passage, an
indexed file or heading, or a mirrored memory record, whose file is its note
file -- stores a locator instead: the file, the heading holding the cited
words, the quoted words with a little context, and fingerprints of the file
and of the cited scope. A locator is written once, when the agent cites, and
is never rewritten; reads judge whether its words still hold.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from daecore.documents import (
    DocumentOutline,
    LocatorError,
    locate_citation,
    locate_records_file,
    locator_from_binding,
)
from daecore.evidence_identity import (
    EvidenceIdentityError,
    EvidenceKind,
    derive,
    parse_lookup,
    require_canonical_kind,
)
from daecore.memory.schema import REVISION_TOKEN_WIDTH, is_revision_token
from daecore.time_utils import format_time, parse_time

CITATION_RELATION = 'cites'
EDGE_IDENTITY_SCHEMA = 'edge.v1'
CITATIONS_PER_RECORD_MAX = 32
CITATION_DELTA_MAX = 32
CITATION_QUOTE_MAX_CHARS = 512
CITATION_ENTRY_FIELDS = frozenset({
    'edge_id', 'target_id', 'target_binding', 'source_quote', 'source_span',
    'target_quote', 'target_span', 'at',
})
_RECORD_BINDING_FIELDS = frozenset({'incarnation_id', 'content_revision'})
_CITATION_INPUT_FIELDS = frozenset({'target_id', 'source_quote', 'target_quote'})
CITATIONS_EVENT_FIELDS = frozenset({
    'operation', 'added', 'removed', 'reasserted', 'client', 'model',
    'session', 'correction_id', 'previous_revision', 'revision',
})
# Every way a citation set changes: a write that supplies them, a
# reaffirmation, an explicit edit, a correction citing its winner, and the
# inverse a revert applies.
CITATION_OPERATIONS = frozenset({'create', 'reaffirm', 'update', 'correction', 'revert'})
_CITED_KINDS = (
    EvidenceKind.MEMORY, EvidenceKind.IMPORTED, EvidenceKind.CORPUS, EvidenceKind.DOCUMENT,
)


class CitationError(ValueError):
    """A citation request cannot be recorded as asked; ``code`` is stable.

    ``retryable`` marks a failure of the lookup rather than of the request:
    the same request may succeed once the index can be read again.
    """

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable


class NearDuplicateCitationRefusal(CitationError):
    """Citations were supplied for text that would only reinforce another memory."""

    def __init__(self, existing_id: str) -> None:
        super().__init__(
            'near_duplicate_citations',
            f'this wording would reinforce the existing memory {existing_id} rather than '
            'save a new one, so its citations cannot be attached to that different body; '
            'inspect the existing memory and cite it with update_citations instead',
        )
        self.existing_id = existing_id


class CitationRevisionConflict(CitationError):
    """The caller's revision token no longer names the current citation set."""

    def __init__(self, message: str) -> None:
        super().__init__('citations_revision_stale', message)


class CitationRevertConflict(CitationError):
    """A correction's citation delta has no safe inverse in the retained history."""

    def __init__(self, message: str) -> None:
        super().__init__('citation_revert_conflict', message)


@dataclass(frozen=True)
class CitationInput:
    """One normalized citation request: a target and optional exact quotes."""

    target_id: str
    source_quote: str | None = None
    target_quote: str | None = None


@dataclass(frozen=True)
class DocumentTarget:
    """Where a document citation's words are placed.

    ``outline`` is the file's outline, or None for a records file, which keeps
    no text. A citation without a quote cites the heading ``entry`` names (0 is
    the whole file) or the section holding the passage words ``near``.
    """

    scope: str
    path: str
    outline: DocumentOutline | None
    input_digest: str
    near: str | None = None
    entry: int | None = None


@dataclass(frozen=True)
class CitationTarget:
    """One resolved, currently available citation target.

    An owned memory carries its ``binding``. A document target carries its
    ``document``; its binding is the locator one citation's words produce.
    """

    id: str
    content: str
    binding: dict[str, Any] | None = None
    document: DocumentTarget | None = None


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


# --------------------------------------------------------------------------
# Public input normalization
# --------------------------------------------------------------------------


def _normalize_quote(raw: object, *, name: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise CitationError('invalid_citation', f'{name} must be a string or null')
    if not raw.strip():
        raise CitationError('invalid_citation', f'{name} must not be empty')
    if len(raw) > CITATION_QUOTE_MAX_CHARS:
        raise CitationError(
            'invalid_citation',
            f'{name} must be at most {CITATION_QUOTE_MAX_CHARS} characters',
        )
    return raw


def normalize_citation_inputs(raw: object) -> tuple[CitationInput, ...]:
    """Validate the public ``citations`` argument shape before any lookup."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise CitationError('invalid_citation', 'citations must be a list of citation objects')
    if len(raw) > CITATION_DELTA_MAX:
        raise CitationError(
            'citation_limit',
            f'at most {CITATION_DELTA_MAX} citations may be supplied in one request',
        )
    inputs: list[CitationInput] = []
    for item in raw:
        if not isinstance(item, dict):
            raise CitationError('invalid_citation', 'each citation must be an object')
        unknown = set(item) - _CITATION_INPUT_FIELDS
        if unknown:
            raise CitationError(
                'invalid_citation',
                'citation carries unknown field(s): ' + ', '.join(sorted(map(str, unknown))),
            )
        target = item.get('target_id')
        if not isinstance(target, str) or not target.strip():
            raise CitationError('invalid_citation', 'citation target_id must be a non-empty string')
        try:
            parsed = parse_lookup(target.strip())
        except EvidenceIdentityError as exc:
            raise CitationError('invalid_citation', str(exc)) from exc
        if parsed.kind not in _CITED_KINDS:
            raise CitationError(
                'invalid_citation',
                f'{parsed.text} is {parsed.kind.label} and cannot be cited; '
                'cite a memory, a corpus passage or a document',
            )
        inputs.append(CitationInput(
            target_id=parsed.text,
            source_quote=_normalize_quote(item.get('source_quote'), name='source_quote'),
            target_quote=_normalize_quote(item.get('target_quote'), name='target_quote'),
        ))
    return tuple(inputs)


# --------------------------------------------------------------------------
# Quote resolution and target binding
# --------------------------------------------------------------------------


def _overlapping_occurrences(text: str, quote: str) -> int:
    """Every position ``quote`` starts at, overlapping ones included."""
    count, start = 0, text.find(quote)
    while start >= 0:
        count += 1
        start = text.find(quote, start + 1)
    return count


def quote_span(text: str, quote: str, *, role: str) -> list[int]:
    """Resolve one quote to its half-open UTF-8 byte span; exactly one match."""
    occurrences = _overlapping_occurrences(text, quote)
    if occurrences == 0:
        raise CitationError('quote_not_found', f'{role} does not occur in the cited text')
    if occurrences > 1:
        raise CitationError(
            'ambiguous_quote',
            f'{role} occurs {occurrences} times in the cited text; quote a unique passage',
        )
    start = text.index(quote)
    prefix = len(text[:start].encode('utf-8'))
    return [prefix, prefix + len(quote.encode('utf-8'))]


def cites_document(entry: dict[str, Any]) -> bool:
    """Whether a citation entry points into a document through a locator,
    rather than binding an owned memory's revision."""
    return set(entry['target_binding']) != _RECORD_BINDING_FIELDS


def record_citations(record: Any) -> tuple[tuple[str, dict[str, Any]], ...]:
    """Every citation a record's body and active notes make, each with its
    owner: ``body`` or the note's event id. A correction's reason citations
    live on its event, not here."""
    from daecore.memory.schema import ANNOTATIONS_KEY

    notes = (record.metadata or {}).get(ANNOTATIONS_KEY) or ()
    return (
        *(('body', entry) for entry in record.citations),
        *((str(note['event_id']), entry) for note in notes for entry in note['citations']),
    )


def record_binding(record: Any) -> dict[str, str]:
    """The lifetime binding of one cited owned memory.

    An owned body is a statement this installation made: citing it binds that
    exact revision, so a correction forces the citation to be re-judged. A
    mirrored record is not a statement but a reflection of a file somebody
    else owns, so it is cited through a locator into that file instead.
    """
    if not record.is_owned:
        raise ValueError(f'{record.id} is mirrored memory, cited through a locator into its file')
    return {
        'incarnation_id': str(record.incarnation_id),
        'content_revision': str(record.correction_revision_identity),
    }


def _mirrored_target(record: Any, files: Any) -> CitationTarget:
    """A mirrored record as a citation target: its passage within its note file."""
    from daecore.memory.coordinate_runtime import mirrored_header_length
    mirrored = files.of(record)
    if mirrored is None:
        raise CitationError(
            'citation_lookup_failed',
            f'{record.id} comes from a note file that is unreadable or changed since its last sync; '
            'retry after the next sync',
            retryable=True,
        )
    return CitationTarget(
        id=record.id,
        content=record.content,
        document=DocumentTarget(
            scope=mirrored.scope,
            path=mirrored.path,
            outline=mirrored.outline,
            input_digest=mirrored.digest,
            near=record.content[mirrored_header_length(record):],
        ),
    )


def _consent_snapshot():
    """One lazily-read consent ledger shared by a whole citation list.

    Resolution runs under the canonical writer lock, so re-reading the ledger
    per target would both hold that lock through repeated disk reads and let
    a consent change mid-list admit some targets under the old policy and
    refuse the rest under the new one.
    """
    cached: list[dict] = []

    def read() -> dict:
        if not cached:
            from daecore.memory.native_import import consent_state

            cached.append(consent_state())
        return cached[0]

    return read


def resolve_citation_target(
    reference: str,
    *,
    store: Any,
    corpus_resolver: Any | None,
    consent: Any = None,
    mirrored_files: Any = None,
) -> CitationTarget:
    """Resolve a cited id to its current target.

    Memory targets come from the canonical store and must be current and
    eligible; a mirrored record is placed in its note file, read now. Corpus
    passages and indexed documents come from the caller's read-only index
    resolver, which returns ``None`` when nothing current carries the id and
    otherwise the document to place the citation in: ``id``, ``content``,
    ``scope``, ``path``, ``outline``, ``input_digest``, ``near`` and ``entry``.
    """
    parsed = parse_lookup(reference)
    if parsed.kind in (EvidenceKind.MEMORY, EvidenceKind.IMPORTED):
        from daecore.memory.policy import memory_context_filter_reason
        from daecore.memory.reference import resolve_record_reference

        try:
            canonical = resolve_record_reference(
                store, parsed.text, expected=parsed.kind, operation='citation',
            )
        except EvidenceIdentityError as exc:
            raise CitationError('citation_target_unavailable', str(exc)) from exc
        record = store.get(canonical)
        if record is None or not record.is_current:
            raise CitationError(
                'citation_target_unavailable',
                f'{canonical} is not a current memory and cannot be cited',
            )
        if not record.is_owned and memory_context_filter_reason(record, consent=(consent or _consent_snapshot())()):
            raise CitationError(
                'citation_target_unavailable',
                f'{canonical} belongs to a disconnected source and cannot be cited',
            )
        if not record.is_owned:
            from daecore.memory.mirrored_documents import MirroredFiles

            return _mirrored_target(record, mirrored_files if mirrored_files is not None else MirroredFiles())
        return CitationTarget(id=record.id, content=record.content, binding=record_binding(record))
    if corpus_resolver is None:
        raise CitationError(
            'citation_target_unavailable',
            f'{parsed.text} cannot be cited: no serving source index is available',
        )
    resolved = corpus_resolver(parsed.text)
    if resolved is None:
        raise CitationError(
            'citation_target_unavailable',
            f'{parsed.text} is not a current source occurrence and cannot be cited',
        )
    return CitationTarget(
        id=str(resolved['id']),
        content=str(resolved['content']),
        document=DocumentTarget(
            scope=str(resolved['scope']),
            path=str(resolved['path']),
            outline=resolved['outline'],
            input_digest=str(resolved['input_digest']),
            near=resolved.get('near'),
            entry=resolved.get('entry'),
        ),
    )


def _bind(target: CitationTarget, target_quote: str | None) -> tuple[CitationTarget, list[int] | None]:
    """The target as one citation binds it, and the span of its quoted words.

    An owned memory's words are placed in its body. A document citation's
    words are placed in its file, whose locator becomes the binding.
    """
    if target.document is None:
        span = quote_span(target.content, target_quote, role='target_quote') if target_quote is not None else None
        return target, span
    document = target.document
    try:
        if document.outline is None:
            locator = locate_records_file(
                scope=document.scope, path=document.path,
                input_digest=bytes.fromhex(document.input_digest), quote=target_quote,
            )
        else:
            locator = locate_citation(
                document.outline, scope=document.scope, path=document.path,
                quote=target_quote, entry=document.entry, near=document.near,
            )
    except LocatorError as exc:
        if exc.code == 'quote_not_found' and target_quote in target.content:
            raise CitationError(exc.code, (
                'target_quote is in the passage as recall shows it but not in the document: the title '
                'and heading lines shown before a passage are not part of the text; quote the words '
                'as the document writes them'
            )) from exc
        raise CitationError(exc.code, str(exc)) from exc
    bound = CitationTarget(id=target.id, content=target.content, binding=locator.to_binding())
    return bound, list(locator.span) if locator.span is not None else None


def _binding_identity(target: CitationTarget, *, target_quote: str | None) -> str:
    """What names a bound target across re-chunking, re-syncs and rebuilds.

    An owned memory is named by its incarnation. A document citation is named
    by its locator's file and cited heading or words, never by an occurrence
    id or a fingerprint, so re-citing unchanged words is the same citation.
    """
    binding = target.binding or {}
    if set(binding) == _RECORD_BINDING_FIELDS:
        return f'{target.id}\nincarnation={binding["incarnation_id"]}'
    return locator_from_binding(binding, quote=target_quote, span=None).durable_identity


def _edge_identity(
    source: str,
    *,
    target: CitationTarget,
    source_quote: str | None,
    target_quote: str | None,
) -> str:
    preimage = _canonical({
        'format': EDGE_IDENTITY_SCHEMA,
        'relation': CITATION_RELATION,
        'source': source,
        'target': _binding_identity(target, target_quote=target_quote),
        'source_quote': source_quote,
        'target_quote': target_quote,
    })
    return derive(EvidenceKind.EDGE, preimage)


def edge_identity(
    *,
    source_id: str,
    source_incarnation_id: str,
    target: CitationTarget,
    source_quote: str | None,
    target_quote: str | None,
) -> str:
    """One deterministic identity for one citation a memory body asserts."""
    return _edge_identity(
        f'record:{source_id}\nincarnation={source_incarnation_id}',
        target=target, source_quote=source_quote, target_quote=target_quote,
    )


def reason_edge_identity(
    *,
    correction_id: str,
    target: CitationTarget,
    source_quote: str | None,
    target_quote: str | None,
) -> str:
    """One deterministic identity for one citation a correction reason asserts."""
    return _edge_identity(
        f'correction:{correction_id}',
        target=target, source_quote=source_quote, target_quote=target_quote,
    )


def note_edge_identity(
    *,
    annotation_event_id: str,
    revision: str,
    target: CitationTarget,
    source_quote: str | None,
    target_quote: str | None,
) -> str:
    """One deterministic identity for one citation a note version asserts.

    The revision names the exact note version, so an edit re-mints its
    citations and an old version can never supply a current edge.
    """
    return _edge_identity(
        f'annotation:{annotation_event_id}\nrevision={revision}',
        target=target, source_quote=source_quote, target_quote=target_quote,
    )


def _citation_entry(
    *,
    edge_for: Any,
    source_text: str,
    target: CitationTarget,
    source_quote: str | None,
    target_quote: str | None,
    now: Any,
) -> dict[str, Any]:
    """Bind the target, then mint the entry and its edge from the bound target."""
    bound, target_span = _bind(target, target_quote)
    source_span = (
        quote_span(source_text, source_quote, role='source_quote')
        if source_quote is not None else None
    )
    return {
        'edge_id': edge_for(target=bound, source_quote=source_quote, target_quote=target_quote),
        'target_id': bound.id,
        'target_binding': dict(bound.binding),
        'source_quote': source_quote,
        'source_span': source_span,
        'target_quote': target_quote,
        'target_span': target_span,
        'at': format_time(now),
    }


def build_citation_entry(
    *,
    source_record: Any,
    target: CitationTarget,
    source_quote: str | None,
    target_quote: str | None,
    now: Any,
) -> dict[str, Any]:
    """Resolve quotes and mint one materialized citation entry for a body."""
    if target.id == source_record.id:
        raise CitationError('self_citation', 'a memory cannot cite itself')
    return _citation_entry(
        edge_for=lambda **bound: edge_identity(
            source_id=source_record.id,
            source_incarnation_id=str(source_record.incarnation_id),
            **bound,
        ),
        source_text=source_record.content,
        target=target,
        source_quote=source_quote,
        target_quote=target_quote,
        now=now,
    )


def build_reason_citation_entry(
    *,
    correction_id: str,
    reason: str,
    target: CitationTarget,
    source_quote: str | None,
    target_quote: str | None,
    now: Any,
) -> dict[str, Any]:
    """Mint one citation the correction reason asserts; it lives on the event."""
    return _citation_entry(
        edge_for=lambda **bound: reason_edge_identity(correction_id=correction_id, **bound),
        source_text=reason,
        target=target,
        source_quote=source_quote,
        target_quote=target_quote,
        now=now,
    )


def build_note_citation_entry(
    *,
    annotation_event_id: str,
    revision: str,
    content: str,
    target: CitationTarget,
    source_quote: str | None,
    target_quote: str | None,
    now: Any,
) -> dict[str, Any]:
    """Mint one citation a note version asserts; the note text is its source."""
    return _citation_entry(
        edge_for=lambda **bound: note_edge_identity(
            annotation_event_id=annotation_event_id, revision=revision, **bound,
        ),
        source_text=content,
        target=target,
        source_quote=source_quote,
        target_quote=target_quote,
        now=now,
    )


def rebind_note_citation_entries(
    entries: list[dict[str, Any]],
    *,
    annotation_event_id: str,
    revision: str,
    content: str,
) -> list[dict[str, Any]]:
    """Carry a note's citations onto an edited version, exactly or not at all.

    A source quote must still occur exactly once in the edited text; its
    span is recomputed and every edge is re-minted for the new version.
    Targets and target quotes are untouched by a note edit. Any quote that
    no longer locates refuses the whole rebind.
    """
    rebound: list[dict[str, Any]] = []
    for entry in entries:
        source_quote = entry.get('source_quote')
        try:
            source_span = (
                quote_span(content, source_quote, role='source_quote')
                if source_quote is not None else None
            )
        except CitationError as exc:
            raise CitationError(
                'citation_quote_stale',
                f'the edited note no longer contains its cited words exactly once: {exc}; '
                'supply the citations explicitly',
            ) from exc
        target = CitationTarget(id=entry['target_id'], content='', binding=dict(entry['target_binding']))
        rebound.append({
            **entry,
            'edge_id': note_edge_identity(
                annotation_event_id=annotation_event_id, revision=revision, target=target,
                source_quote=source_quote, target_quote=entry.get('target_quote'),
            ),
            'source_span': source_span,
        })
    return rebound


def _resolve_entries(
    inputs: tuple[CitationInput, ...],
    build: Any,
    *,
    store: Any,
    corpus_resolver: Any | None,
) -> list[dict[str, Any]]:
    from daecore.memory.mirrored_documents import MirroredFiles

    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    consent = _consent_snapshot()
    mirrored_files = MirroredFiles()
    for item in inputs:
        target = resolve_citation_target(
            item.target_id, store=store, corpus_resolver=corpus_resolver, consent=consent, mirrored_files=mirrored_files,
        )
        entry = build(target=target, source_quote=item.source_quote, target_quote=item.target_quote)
        if entry['edge_id'] in seen:
            continue
        seen.add(entry['edge_id'])
        entries.append(entry)
    return entries


def resolve_citation_entries(
    inputs: tuple[CitationInput, ...],
    *,
    source_record: Any,
    store: Any,
    corpus_resolver: Any | None,
    now: Any,
) -> list[dict[str, Any]]:
    """Resolve every requested body citation against current evidence, or refuse all."""
    return _resolve_entries(
        inputs,
        lambda **quotes: build_citation_entry(source_record=source_record, now=now, **quotes),
        store=store, corpus_resolver=corpus_resolver,
    )


def resolve_reason_citation_entries(
    inputs: tuple[CitationInput, ...],
    *,
    correction_id: str,
    reason: str,
    store: Any,
    corpus_resolver: Any | None,
    now: Any,
) -> list[dict[str, Any]]:
    """Resolve every citation a correction reason makes, or refuse all."""
    return _resolve_entries(
        inputs,
        lambda **quotes: build_reason_citation_entry(
            correction_id=correction_id, reason=reason, now=now, **quotes,
        ),
        store=store, corpus_resolver=corpus_resolver,
    )


def resolve_note_citation_entries(
    inputs: tuple[CitationInput, ...],
    *,
    annotation_event_id: str,
    revision: str,
    content: str,
    store: Any,
    corpus_resolver: Any | None,
    now: Any,
) -> list[dict[str, Any]]:
    """Resolve every citation a note version makes, or refuse all."""
    return _resolve_entries(
        inputs,
        lambda **quotes: build_note_citation_entry(
            annotation_event_id=annotation_event_id, revision=revision, content=content,
            now=now, **quotes,
        ),
        store=store, corpus_resolver=corpus_resolver,
    )


# --------------------------------------------------------------------------
# Durable shape
# --------------------------------------------------------------------------


def validate_citation_entries(raw: object, *, record_id: str | None) -> list[dict[str, Any]]:
    """Enforce the closed citation entry shape wherever it is durably embedded.

    ``record_id`` names the citing body; ``None`` validates entries a
    correction reason asserts, which have no body to protect from itself.
    """
    if not isinstance(raw, list):
        raise ValueError('citations must be a list')
    if len(raw) > CITATIONS_PER_RECORD_MAX:
        raise ValueError(f'citations must contain at most {CITATIONS_PER_RECORD_MAX} entries')
    edge_ids: set[str] = set()
    for entry in raw:
        if not isinstance(entry, dict) or set(entry) != CITATION_ENTRY_FIELDS:
            raise ValueError(
                'citation entry must contain exactly edge_id, target_id, target_binding, '
                'source_quote, source_span, target_quote, target_span, and at'
            )
        require_canonical_kind(entry['edge_id'], EvidenceKind.EDGE, operation='durable citation storage')
        target = require_canonical_kind(
            entry['target_id'], _CITED_KINDS, operation='durable citation storage',
        )
        if record_id is not None and target.text == record_id:
            raise ValueError('a citation cannot target its own record')
        for quote_key, span_key in (('source_quote', 'source_span'), ('target_quote', 'target_span')):
            quote, span = entry[quote_key], entry[span_key]
            if quote is None:
                if span is not None:
                    raise ValueError(f'{span_key} requires {quote_key}')
                continue
            if type(quote) is not str or not quote.strip() or len(quote) > CITATION_QUOTE_MAX_CHARS:
                raise ValueError(f'{quote_key} must be non-empty text of at most {CITATION_QUOTE_MAX_CHARS} characters')
            if (
                not isinstance(span, list) or len(span) != 2
                or any(type(value) is not int or value < 0 for value in span)
                or span[0] >= span[1]
            ):
                raise ValueError(f'{span_key} must be a half-open byte span [start, end]')
        binding = entry['target_binding']
        if target.kind is EvidenceKind.MEMORY:
            if not isinstance(binding, dict) or set(binding) != _RECORD_BINDING_FIELDS or any(
                not isinstance(value, str) or not value for value in binding.values()
            ):
                raise ValueError('citation target_binding does not match the target kind')
        else:
            # Every other target is a document, bound by its locator.
            try:
                locator_from_binding(binding, quote=entry['target_quote'], span=entry['target_span'])
            except ValueError as exc:
                raise ValueError(f'citation target_binding is not a document locator: {exc}') from exc
        at = entry['at']
        parsed_at = parse_time(at) if isinstance(at, str) and at else None
        if parsed_at is None or format_time(parsed_at) != at:
            raise ValueError('citation timestamp must use the canonical UTC format')
        if entry['edge_id'] in edge_ids:
            raise ValueError('one citation edge cannot appear more than once on a record')
        edge_ids.add(entry['edge_id'])
    return [dict(entry) for entry in raw]


def validate_citations_revision(raw: object) -> str | None:
    if raw is None:
        return None
    if not is_revision_token(raw):
        raise ValueError('citations_revision must be a 32-character hexadecimal token')
    return raw


def refuse_retired_targets(entries: Sequence[dict[str, Any]], retired: frozenset[str]) -> None:
    """Refuse citing a record the same correction retires.

    Targets resolve against committed rows, which still show a correction's
    own targets as current, so this rule is what makes them uncitable. The
    pre-check and the commit both apply it, so a caller is refused before a
    replacement is minted rather than after.
    """
    for entry in entries:
        if entry['target_id'] in retired:
            raise CitationError(
                'citation_target_unavailable',
                f"{entry['target_id']} is retired by this correction and cannot be cited",
            )


def validate_citations_event_metadata(raw: object, *, record_id: str) -> dict[str, Any]:
    """Enforce the closed delta shape of one ``citations_changed`` event.

    Replay rebuilds the served set from these events, so the delta an event
    carries is held to exactly the shape the set itself must satisfy. An
    event that cannot replay is refused at the boundary rather than
    surfacing later as an integrity fault.
    """
    if not isinstance(raw, dict) or set(raw) != CITATIONS_EVENT_FIELDS:
        raise ValueError(
            'citations_changed event metadata must contain exactly '
            + ', '.join(sorted(CITATIONS_EVENT_FIELDS))
        )
    if raw['operation'] not in CITATION_OPERATIONS:
        raise ValueError(
            'citations_changed operation must be one of ' + ', '.join(sorted(CITATION_OPERATIONS))
        )
    validate_citation_entries(raw['added'], record_id=record_id)
    for name in ('removed', 'reasserted'):
        if not isinstance(raw[name], list) or len(raw[name]) > CITATIONS_PER_RECORD_MAX:
            raise ValueError(
                f'citations_changed {name} must be a list of at most '
                f'{CITATIONS_PER_RECORD_MAX} citation identities'
            )
        for edge_id in raw[name]:
            require_canonical_kind(edge_id, EvidenceKind.EDGE, operation='durable citation storage')
    for name in ('previous_revision', 'revision'):
        if not is_revision_token(raw[name]):
            raise ValueError(f'citations_changed {name} must be a 32-character hexadecimal token')
    if raw['correction_id'] is not None:
        require_canonical_kind(
            raw['correction_id'], EvidenceKind.CORRECTION, operation='durable citation storage',
        )
    for name in ('client', 'model', 'session'):
        value = raw[name]
        if value is not None and (type(value) is not str or not value.strip()):
            raise ValueError(f'citations_changed {name} must be null or non-empty text')
    return dict(raw)


# --------------------------------------------------------------------------
# Revision chain and replay
# --------------------------------------------------------------------------


def initial_citations_revision(incarnation_id: str) -> str:
    """The token of an empty, never-edited citation set for one incarnation."""
    return _sha256(f'citations.v1\n{incarnation_id}')[:REVISION_TOKEN_WIDTH]


def citations_revision_for(record: Any) -> str:
    return record.citations_revision or initial_citations_revision(str(record.incarnation_id))


def _delta_payload(
    *,
    operation: str,
    added: list[dict[str, Any]],
    removed: list[str],
    reasserted: list[str],
    client: str | None,
    model: str | None,
    session: str | None,
    correction_id: str | None,
) -> dict[str, Any]:
    return {
        'operation': operation,
        'added': [dict(entry) for entry in added],
        'removed': list(removed),
        'reasserted': list(reasserted),
        'client': client,
        'model': model,
        'session': session,
        'correction_id': correction_id,
    }


def next_citations_revision(previous: str, delta: dict[str, Any]) -> str:
    """Advance the chain: every change, including a reassertion, moves it."""
    return _sha256(f'citations.v1\n{previous}\n{_canonical(delta)}')[:REVISION_TOKEN_WIDTH]


def _same_assertion(first: dict[str, Any], second: dict[str, Any]) -> bool:
    """Reassertion time can differ; endpoint bindings and locators must agree."""
    return {key: value for key, value in first.items() if key != 'at'} == {
        key: value for key, value in second.items() if key != 'at'
    }


def apply_citation_delta(
    record: Any,
    *,
    operation: str,
    added: list[dict[str, Any]],
    removed: Sequence[str] = (),
    reasserted: Sequence[str] = (),
    client: str | None,
    model: str | None,
    session: str | None,
    now: Any,
    correction_id: str | None = None,
) -> Any:
    """Apply one change to a record's citation set and mint its event.

    The record must already be the fresh authoritative copy read under the
    writer lock. Returns the ``citations_changed`` event the caller commits in
    the same transaction as the record.
    """
    from daecore.memory.schema import MemoryEvent, MemoryEventType

    current = {entry['edge_id']: entry for entry in record.citations}
    removed = list(dict.fromkeys(removed))
    for edge_id in removed:
        if edge_id not in current:
            raise CitationError(
                'citation_edge_unknown',
                f'{edge_id} is not an active citation of {record.id}',
            )
    added = [dict(entry) for entry in added]
    if any(entry['edge_id'] in removed for entry in added):
        raise CitationError('citation_conflict', 'a citation cannot be added and removed in one request')
    remaining = {edge: entry for edge, entry in current.items() if edge not in removed}
    changed_entries: list[dict[str, Any]] = []
    for entry in added:
        prior = remaining.get(entry['edge_id'])
        if prior is not None and _same_assertion(prior, entry):
            continue
        # The event carries new or refreshed entries. Existing edge identities
        # also appear in reasserted, preserving their ownership and public counts.
        remaining[entry['edge_id']] = entry
        changed_entries.append(entry)
    reasserted = list(dict.fromkeys(
        [*reasserted, *(entry['edge_id'] for entry in added if entry['edge_id'] in current and entry['edge_id'] not in removed)]
    ))
    if len(remaining) > CITATIONS_PER_RECORD_MAX:
        raise CitationError(
            'citation_limit',
            f'{record.id} would exceed {CITATIONS_PER_RECORD_MAX} active citations',
        )
    previous = citations_revision_for(record)
    delta = _delta_payload(
        operation=operation, added=changed_entries, removed=removed, reasserted=reasserted,
        client=client, model=model, session=session, correction_id=correction_id,
    )
    revision = next_citations_revision(previous, delta)
    record.citations = list(remaining.values())
    record.citations_revision = revision
    return MemoryEvent(
        record_id=record.id,
        event_type=MemoryEventType.CITATIONS_CHANGED,
        created_at=now,
        reason=f'citations {operation}',
        metadata={**delta, 'previous_revision': previous, 'revision': revision},
    )


def _chained_citation_events(events: list[Any], *, incarnation_id: str) -> tuple[list[Any], str, bool]:
    """Order ``citations_changed`` events by following their token chain.

    Each event names the token it advanced from, so the chain, not the
    clock, orders the history. Returns ``(ordered, revision, consistent)``;
    ``consistent`` is false when an event does not chain from the token
    before it, when two events claim the same predecessor, or when an
    event carries no usable token.
    """
    from daecore.memory.schema import MemoryEventType

    by_previous: dict[Any, list[Any]] = {}
    total = 0
    for event in events:
        if event.event_type is not MemoryEventType.CITATIONS_CHANGED:
            continue
        total += 1
        by_previous.setdefault((event.metadata or {}).get('previous_revision'), []).append(event)
    ordered: list[Any] = []
    revision = initial_citations_revision(incarnation_id)
    consistent = True
    while True:
        candidates = by_previous.pop(revision, [])
        if not candidates:
            break
        if len(candidates) > 1:
            consistent = False
            candidates.sort(key=lambda event: (event.created_at, event.event_id))
        event = candidates[0]
        ordered.append(event)
        next_token = (event.metadata or {}).get('revision')
        if not is_revision_token(next_token):
            consistent = False
            break
        revision = next_token
    if len(ordered) != total:
        consistent = False
    return ordered, revision, consistent


def reduce_citations(events: list[Any], *, incarnation_id: str) -> tuple[list[dict[str, Any]], str, bool]:
    """Replay ``citations_changed`` events into the set and token they define.

    Returns ``(entries, revision, consistent)``; ``consistent`` is false when a
    retained event does not chain from the previous token, which a checkpoint
    validator reports as an integrity fault rather than repairing silently.
    """
    ordered, revision, consistent = _chained_citation_events(events, incarnation_id=incarnation_id)
    return _replay_ordered(ordered), revision, consistent


def citations_match(first: list[dict[str, Any]], second: list[dict[str, Any]]) -> bool:
    """Equal assertion sets include bindings and locators, not just edge names."""
    return sorted(first, key=lambda entry: entry['edge_id']) == sorted(
        second, key=lambda entry: entry['edge_id'],
    )


def _replay_ordered(ordered: list[Any]) -> list[dict[str, Any]]:
    """The citation set a chain-ordered event list defines."""
    entries: dict[str, dict[str, Any]] = {}
    for event in ordered:
        metadata = event.metadata or {}
        for edge_id in metadata.get('removed') or []:
            entries.pop(str(edge_id), None)
        for entry in metadata.get('added') or []:
            if isinstance(entry, dict) and isinstance(entry.get('edge_id'), str):
                entries[entry['edge_id']] = dict(entry)
    return list(entries.values())


def correction_exclusive_citations(record: Any, events: list[Any], *, correction_id: str) -> list[str]:
    """The active citations of ``record`` that only ``correction_id`` ever asserted.

    Ownership follows the retained history in chain order: an addition
    makes its event's correction, or an independent write, the owner; a
    later independent reassertion takes an edge away from the correction,
    while the correction re-supplying an edge that already existed never
    takes it; a removal clears ownership. The materialized set must be
    exactly what the history replays to before removing any citation. A
    correction that introduced no still-active edge has nothing to undo here.
    """
    from daecore.memory.schema import MemoryEventType

    current = [entry['edge_id'] for entry in record.citations]
    introduced: set[str] = set()
    for event in events:
        metadata = event.metadata or {}
        if event.event_type is MemoryEventType.CITATIONS_CHANGED and metadata.get('correction_id') == correction_id:
            reasserted = set(metadata.get('reasserted') or [])
            introduced.update(entry['edge_id'] for entry in metadata.get('added') or []
                              if entry['edge_id'] not in reasserted)
    if not introduced.intersection(current):
        return []
    ordered, revision, consistent = _chained_citation_events(
        events, incarnation_id=str(record.incarnation_id),
    )
    replayed = _replay_ordered(ordered)
    if (
        not consistent
        or not citations_match(replayed, record.citations)
        or revision != citations_revision_for(record)
    ):
        raise CitationRevertConflict(
            f'the citation history of {record.id} does not replay to its current set, '
            f'so the changes correction {correction_id} made cannot be undone safely',
        )
    owner: dict[str, str | None] = {}
    for event in ordered:
        metadata = event.metadata or {}
        asserting = metadata.get('correction_id')
        for edge_id in metadata.get('removed') or []:
            owner.pop(str(edge_id), None)
        for entry in metadata.get('added') or []:
            if isinstance(entry, dict) and isinstance(entry.get('edge_id'), str):
                # A locator refresh does not make a pre-existing edge the
                # correction's property; reassertions govern later ownership.
                owner.setdefault(entry['edge_id'], asserting)
        for edge_id in metadata.get('reasserted') or []:
            if owner.get(str(edge_id)) == correction_id and asserting != correction_id:
                owner[str(edge_id)] = asserting
    return [edge_id for edge_id in current if owner.get(edge_id) == correction_id]


def citation_deltas_from(events: list[Any], *, previous_revision: str) -> list[Any]:
    """The retained citation changes that advanced from one token.

    A token that advanced nothing can never prove a lost response applied,
    so a caller holding one can be refused before its targets are resolved.
    """
    from daecore.memory.schema import MemoryEventType

    return [
        event for event in events
        if event.event_type is MemoryEventType.CITATIONS_CHANGED
        and (event.metadata or {}).get('previous_revision') == previous_revision
    ]


def already_applied(
    deltas: list[Any],
    *,
    added_entries: list[dict[str, Any]],
    current_entries: list[dict[str, Any]],
    removed: list[str],
) -> str | None:
    """Prove an identical head delta, including its current endpoint bindings.

    The caller also requires the returned token to be the current revision.
    A stable edge identity alone cannot prove a newly resolved corpus locator
    was the one stored by an earlier request.
    """
    current = {entry['edge_id']: entry for entry in current_entries}
    if any(entry['edge_id'] not in current or not _same_assertion(entry, current[entry['edge_id']])
           for entry in added_entries):
        return None
    added_edge_ids = {entry['edge_id'] for entry in added_entries}
    for event in deltas:
        metadata = event.metadata or {}
        applied_added = [
            entry.get('edge_id') for entry in metadata.get('added') or []
            if isinstance(entry, dict)
        ] + list(metadata.get('reasserted') or [])
        if set(applied_added) == added_edge_ids and sorted(
            metadata.get('removed') or []
        ) == sorted(removed):
            token = metadata.get('revision')
            return token if is_revision_token(token) else None
    return None


__all__ = [
    'CITATIONS_PER_RECORD_MAX',
    'CITATION_DELTA_MAX',
    'CITATIONS_EVENT_FIELDS',
    'CITATION_ENTRY_FIELDS',
    'CITATION_OPERATIONS',
    'CITATION_QUOTE_MAX_CHARS',
    'CITATION_RELATION',
    'CitationError',
    'CitationInput',
    'CitationRevertConflict',
    'CitationRevisionConflict',
    'CitationTarget',
    'DocumentTarget',
    'NearDuplicateCitationRefusal',
    'already_applied',
    'apply_citation_delta',
    'build_citation_entry',
    'build_note_citation_entry',
    'build_reason_citation_entry',
    'citation_deltas_from',
    'citations_match',
    'citations_revision_for',
    'cites_document',
    'correction_exclusive_citations',
    'edge_identity',
    'initial_citations_revision',
    'next_citations_revision',
    'normalize_citation_inputs',
    'note_edge_identity',
    'quote_span',
    'refuse_retired_targets',
    'reason_edge_identity',
    'rebind_note_citation_entries',
    'record_binding',
    'record_citations',
    'reduce_citations',
    'resolve_citation_entries',
    'resolve_citation_target',
    'resolve_note_citation_entries',
    'resolve_reason_citation_entries',
    'validate_citation_entries',
    'validate_citations_event_metadata',
    'validate_citations_revision',
]
