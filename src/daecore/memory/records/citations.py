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

from daecore.documents.locators import (
    LocatorError,
    locate_citation,
    locate_records_file,
    locator_from_binding,
    quote_spans,
)
from daecore.documents.outline import DocumentOutline
from daecore.evidence_identity import (
    EvidenceIdentityError,
    EvidenceKind,
    derive,
    parse_lookup,
    require_canonical_kind,
)
from daecore.memory.records.contracts import (
    REVISION_TOKEN_WIDTH,
    MemoryEventType,
    is_revision_token,
)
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
CITATION_OPERATIONS = frozenset({'create', 'reaffirm', 'readopt', 'update', 'correction', 'revert'})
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


def normalize_citation_inputs(raw: object, *, field: str = 'citations') -> tuple[CitationInput, ...]:
    """Validate one public citation list, named ``field``, before any lookup.

    A refusal names the list and the entry's position, never the text sent.
    """
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise CitationError('invalid_citation', f'{field} must be a list of citation objects')
    if len(raw) > CITATION_DELTA_MAX:
        raise CitationError(
            'citation_limit',
            f'{field} takes at most {CITATION_DELTA_MAX} citations in one request',
        )
    inputs: list[CitationInput] = []
    for index, item in enumerate(raw):
        entry = f'{field}[{index}]'
        if not isinstance(item, dict):
            raise CitationError('invalid_citation', f'{entry} must be a citation object')
        unknown = set(item) - _CITATION_INPUT_FIELDS
        if unknown:
            raise CitationError(
                'invalid_citation',
                f'{entry} carries unknown field(s): ' + ', '.join(sorted(map(str, unknown))),
            )
        target = item.get('target_id')
        if not isinstance(target, str) or not target.strip():
            raise CitationError('invalid_citation', f'{entry}.target_id must be a non-empty string')
        try:
            parsed = parse_lookup(target.strip())
        except EvidenceIdentityError as exc:
            raise CitationError('invalid_citation', f'{entry}.target_id: {exc}') from exc
        if parsed.kind not in _CITED_KINDS:
            raise CitationError(
                'invalid_citation',
                f'{entry}.target_id {parsed.text} is {parsed.kind.label} and cannot be cited; '
                'cite a memory, a corpus passage or a document',
            )
        inputs.append(CitationInput(
            target_id=parsed.text,
            source_quote=_normalize_quote(item.get('source_quote'), name=f'{entry}.source_quote'),
            target_quote=_normalize_quote(item.get('target_quote'), name=f'{entry}.target_quote'),
        ))
    return tuple(inputs)


# --------------------------------------------------------------------------
# Quote resolution and target binding
# --------------------------------------------------------------------------


def quote_span(text: str, quote: str, *, role: str, within: str) -> list[int]:
    """Resolve one quote to the half-open UTF-8 byte span of its only match in
    ``text``, which ``within`` names in a refusal. The whitespace between its
    words may differ from the text's."""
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


def cites_document(entry: dict[str, Any]) -> bool:
    """Whether a citation entry points into a document through a locator,
    rather than binding an owned memory's revision."""
    return set(entry['target_binding']) != _RECORD_BINDING_FIELDS


def record_citations(record: Any) -> tuple[tuple[str, dict[str, Any]], ...]:
    """Every citation a record's body makes, each with its owner, ``body``. A
    correction's reason citations live on its event, not here."""

    return tuple(('body', entry) for entry in record.citations)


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


def _bind(
    target: CitationTarget, target_quote: str | None,
) -> tuple[CitationTarget, list[int] | None, str | None]:
    """The target as one citation binds it, the span of its quoted words and
    the quote it keeps.

    An owned memory's words are placed in its body. A document citation's
    words are placed in its file, whose locator becomes the binding, and are
    kept as the file writes them.
    """
    if target.document is None:
        span = (quote_span(target.content, target_quote, role='target_quote', within='the cited memory')
                if target_quote is not None else None)
        return target, span, target_quote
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
        if exc.code == 'quote_not_found' and next(quote_spans(target.content, target_quote), None) is not None:
            raise CitationError(exc.code, (
                'target_quote is in the passage as recall shows it but not in the document: the title '
                'and heading lines shown before a passage are not part of the text; quote the words '
                'as the document writes them'
            )) from exc
        raise CitationError(exc.code, str(exc)) from exc
    bound = CitationTarget(id=target.id, content=target.content, binding=locator.to_binding())
    return bound, list(locator.span) if locator.span is not None else None, locator.quote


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


def _citation_entry(
    *,
    edge_for: Any,
    source_text: str,
    source_name: str,
    target: CitationTarget,
    source_quote: str | None,
    target_quote: str | None,
    now: Any,
) -> dict[str, Any]:
    """Bind the target, then mint the entry and its edge from the bound target.

    A refusal names the citation by its target, so the agent knows which one
    to fix, and the text a quote was sought in by ``source_name``.
    """
    try:
        bound, target_span, target_quote = _bind(target, target_quote)
        source_span = (
            quote_span(source_text, source_quote, role='source_quote', within=source_name)
            if source_quote is not None else None
        )
    except CitationError as exc:
        raise CitationError(exc.code, f'the citation of {target.id}: {exc}', retryable=exc.retryable) from exc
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
        source_name="the memory's body",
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
        source_name='the correction reason',
        target=target,
        source_quote=source_quote,
        target_quote=target_quote,
        now=now,
    )


def rebind_citation_entry(entry: dict[str, Any], *, source_record: Any) -> dict[str, Any]:
    """Carry one body citation onto another memory, its target binding unchanged.

    The target is not judged again, so a citation whose target has changed
    since still reads ``modified``. The source span is recomputed and the edge
    re-minted for the new owner; a source quote the new body does not hold
    exactly once is let go, so the citation covers the whole body.
    """
    source_quote = entry.get('source_quote')
    source_span = None
    if source_quote is not None:
        try:
            source_span = quote_span(source_record.content, source_quote, role='source_quote',
                                     within="the replacement's body")
        except CitationError:
            source_quote = None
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


# --------------------------------------------------------------------------
# Durable shape
# --------------------------------------------------------------------------


def _valid_citation_quote(quote):
    return type(quote) is str and bool(quote.strip()) and len(quote) <= CITATION_QUOTE_MAX_CHARS


def _valid_byte_span(span):
    if not isinstance(span, list) or len(span) != 2:
        return False
    if any(type(value) is not int or value < 0 for value in span):
        return False
    return span[0] < span[1]


def _valid_record_binding(binding):
    if not isinstance(binding, dict) or set(binding) != _RECORD_BINDING_FIELDS:
        return False
    return all(isinstance(value, str) and bool(value) for value in binding.values())


def _validate_quoted_span(quote, span, *, quote_key, span_key):
    if quote is None:
        if span is not None:
            raise ValueError(f'{span_key} requires {quote_key}')
        return
    if not _valid_citation_quote(quote):
        raise ValueError(f'{quote_key} must be non-empty text of at most {CITATION_QUOTE_MAX_CHARS} characters')
    if not _valid_byte_span(span):
        raise ValueError(f'{span_key} must be a half-open byte span [start, end]')


def _validate_target_binding(entry, target):
    binding = entry['target_binding']
    if target.kind is EvidenceKind.MEMORY:
        if not _valid_record_binding(binding):
            raise ValueError('citation target_binding does not match the target kind')
        return
    # Every other target is a document, bound by its locator.
    try:
        locator_from_binding(binding, quote=entry['target_quote'], span=entry['target_span'])
    except ValueError as exc:
        raise ValueError(f'citation target_binding is not a document locator: {exc}') from exc


def _require_citation_time(at):
    parsed_at = parse_time(at) if isinstance(at, str) and at else None
    if parsed_at is None or format_time(parsed_at) != at:
        raise ValueError('citation timestamp must use the canonical UTC format')


def _validate_citation_entry(entry, record_id):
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
        _validate_quoted_span(entry[quote_key], entry[span_key], quote_key=quote_key, span_key=span_key)
    _validate_target_binding(entry, target)
    _require_citation_time(entry['at'])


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
        _validate_citation_entry(entry, record_id)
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


def refuse_held_retired_targets(record: Any, retired: frozenset[str]) -> None:
    """Refuse a correction whose reused replacement already cites a record it retires.

    A reused replacement keeps its citations, so one naming a retired target
    would read gone from the commit on while only restating the lineage the
    correction records. The owner removes it first.
    """
    for entry in record.citations:
        if entry['target_id'] in retired:
            raise CitationError(
                'citation_target_unavailable',
                f"{record.id} already cites {entry['target_id']}, which this correction retires; "
                f"remove citation {entry['edge_id']} with update_citations, then correct again",
            )


def validate_citations_event_metadata(raw: object, *, record_id: str) -> dict[str, Any]:
    """Enforce the closed delta shape of one ``citations_changed`` event.

    Replay rebuilds the served set from these events, so the delta an event
    carries is held to exactly the shape the set itself must satisfy. An
    event that cannot replay is refused at the boundary rather than
    surfacing later as an integrity fault.
    """
    from daecore.memory.records.authoring import MODEL_ATTRIBUTION_KEY, validate_event_attribution

    if not isinstance(raw, dict) or set(raw) - {MODEL_ATTRIBUTION_KEY} != CITATIONS_EVENT_FIELDS:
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
    validate_event_attribution(raw)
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


class _CitationHistory:
    """Own a record's ordered citation history and the proofs built from it.

    Ordinary reduction tolerates incomplete additions and reports a broken
    chain. Inversion consumes checked deltas, and proves the current state only
    when canceling the selected effects can change materialized assertions.
    Those two policies share ordering and delta application, not validation.
    """

    def __init__(self, events, incarnation_id):
        self._events = events
        self._incarnation_id = incarnation_id
        self._order()

    def _order(self):
        self._by_previous = {}
        total = 0
        for event in self._events:
            if event.event_type is not MemoryEventType.CITATIONS_CHANGED:
                continue
            total += 1
            self._by_previous.setdefault((event.metadata or {}).get('previous_revision'), []).append(event)
        self._ordered = []
        self._revision = initial_citations_revision(self._incarnation_id)
        self._consistent = True
        while (event := self._next_event()) is not None:
            self._ordered.append(event)
            next_token = (event.metadata or {}).get('revision')
            if not is_revision_token(next_token):
                self._consistent = False
                break
            self._revision = next_token
        if len(self._ordered) != total:
            self._consistent = False

    def _next_event(self):
        candidates = self._by_previous.pop(self._revision, [])
        if not candidates:
            return None
        if len(candidates) > 1:
            self._consistent = False
            candidates.sort(key=lambda event: (event.created_at, event.event_id))
        return candidates[0]

    @staticmethod
    def _apply(entries, added, removed):
        for edge in removed:
            entries.pop(edge, None)
        entries.update(added)

    def _replay(self):
        entries = {}
        for event in self._ordered:
            metadata = event.metadata or {}
            added = {entry['edge_id']: dict(entry) for entry in metadata.get('added') or []
                     if isinstance(entry, dict) and isinstance(entry.get('edge_id'), str)}
            self._apply(entries, added, (str(edge) for edge in metadata.get('removed') or []))
        return list(entries.values())

    def reduced(self):
        return self._replay(), self._revision, self._consistent

    def _require_effects(self, record, effect_ids):
        if not self._consistent or not effect_ids <= {event.event_id for event in self._ordered}:
            self._refuse_inverse(record)

    @staticmethod
    def _refuse_inverse(record):
        raise CitationRevertConflict(
            f'the citation history of {record.id} does not replay to its current set; '
            'the correction cannot be undone safely',
        )

    def _scope(self, effect_ids):
        touched, material = set(), False
        for event in self._ordered:
            if event.event_id in effect_ids:
                touched.update(entry['edge_id'] for entry in event.metadata['added'])
                touched.update(event.metadata['removed'])
                touched.update(event.metadata['reasserted'])
                material |= bool(event.metadata['added'] or event.metadata['removed'])
        return touched, material

    def _needs_replay(self, touched, material, canceled):
        if material:
            return True
        for event in self._ordered:
            if event.event_id not in canceled:
                continue
            changed = {entry['edge_id'] for entry in event.metadata['added']} | set(event.metadata['removed'])
            if touched & changed:
                return True
        return False

    def _require_current(self, record):
        if self._revision != citations_revision_for(record):
            self._refuse_inverse(record)
        if not citations_match(self._replay(), record.citations):
            self._refuse_inverse(record)

    def _canceled_operations(self):
        return {event.metadata['correction_id'] for event in self._events
                if event.event_type is MemoryEventType.CORRECTION_REVERTED and 'canceled_citations' in event.metadata}

    def _surviving_assertions(self, canceled):
        self._canceled = canceled
        self._canceled_owners = self._canceled_operations()
        self._actual, self._desired = {}, {}
        for event in self._ordered:
            self._apply_inverse_event(event)
        return self._actual, self._desired

    def _apply_inverse_event(self, event):
        metadata = event.metadata
        added = {entry['edge_id']: entry for entry in metadata['added']}
        self._apply(self._actual, added, metadata['removed'])
        if event.event_id in self._canceled:
            return
        if metadata['operation'] == 'revert' and metadata.get('correction_id') in self._canceled_owners:
            return
        self._apply(self._desired, added, metadata['removed'])
        for edge in metadata['reasserted']:
            if edge not in self._actual:
                raise CitationRevertConflict('an independent citation assertion has no retained binding')
            self._desired[edge] = self._actual[edge]

    def inverse(self, record, effect_ids):
        from daecore.memory.records.correction_effects import canceled_citation_ids

        self._require_effects(record, effect_ids)
        canceled = canceled_citation_ids(self._events)
        touched, material = self._scope(effect_ids)
        if not self._needs_replay(touched, material, canceled):
            return [], []
        self._require_current(record)
        actual, desired = self._surviving_assertions(canceled | effect_ids)
        restore = [desired[edge] for edge in sorted(touched) if edge in desired and desired[edge] != actual.get(edge)]
        remove = sorted(edge for edge in touched if edge in actual and edge not in desired)
        return restore, remove


def reduce_citations(events: list[Any], *, incarnation_id: str) -> tuple[list[dict[str, Any]], str, bool]:
    """Reduce the retained chain, reporting inconsistency without repairing it."""
    return _CitationHistory(events, incarnation_id).reduced()


def citations_match(first: list[dict[str, Any]], second: list[dict[str, Any]]) -> bool:
    """Equal assertion sets include bindings and locators, not just edge names."""
    return sorted(first, key=lambda entry: entry['edge_id']) == sorted(
        second, key=lambda entry: entry['edge_id'],
    )


def correction_citation_inverse(record: Any, events: list[Any], *, effect_ids: frozenset[str]) -> tuple[list, list[str]]:
    """Undo correction-owned effects while retaining independent assertions."""
    if not effect_ids:
        return [], []
    return _CitationHistory(events, str(record.incarnation_id)).inverse(record, effect_ids)


def citation_deltas_from(events: list[Any], *, previous_revision: str) -> list[Any]:
    """The retained citation changes that advanced from one token.

    A token that advanced nothing can never prove a lost response applied,
    so a caller holding one can be refused before its targets are resolved.
    """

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
    'already_applied',
    'build_citation_entry',
    'build_reason_citation_entry',
    'citation_deltas_from',
    'citations_match',
    'citations_revision_for',
    'cites_document',
    'correction_citation_inverse',
    'edge_identity',
    'initial_citations_revision',
    'next_citations_revision',
    'normalize_citation_inputs',
    'quote_span',
    'refuse_held_retired_targets',
    'refuse_retired_targets',
    'reason_edge_identity',
    'record_binding',
    'record_citations',
    'reduce_citations',
    'validate_citation_entries',
    'validate_citations_event_metadata',
    'validate_citations_revision',
]
