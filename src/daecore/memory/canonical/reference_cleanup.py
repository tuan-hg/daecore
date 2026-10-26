"""One authority for finding and removing durable owned-memory references.

A record's BODIES are exact user evidence: the canonical ``content``, every
preserved alternate phrasing, and the exact text of an additive annotation. A
``mem_`` token that appears inside one is text the user wrote, not a durable
link, so it is neither collected as a reference nor rewritten when its referent
is erased. A note's citations are structural and are scrubbed the same way.
A citation entry is structural as a whole: when its target is erased the
entire entry goes, on the record and inside the change event that added it,
while the exact quotes it carries are never rewritten. Everything else on
the record -- links, supersession, evidence, event reasons, and
non-body event metadata -- is structural. The reverse index collects the
owned references and exact imported identities in structural fields, so erasure and
native-source disconnect both find exactly the survivors that name a
memory leaving the store.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Collection
from hashlib import sha256
from typing import Any

from daecore.memory.records.contracts import (
    ALTERNATE_PHRASINGS_KEY,
    ANNOTATIONS_KEY,
    ANNOTATIONS_STALE_KEY,
    ASSERTION_EVENT_TYPES,
    CORRECTION_FORGOTTEN_KEY,
    SAC_CORRECTION_PROVENANCE_KEY,
    forgotten_count,
)
from daecore.memory.records.succession import (
    SUCCESSION_KEY,
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
    scrub_historical_succession,
    succession_instances,
)

OWNED_REFERENCE_TOKEN = re.compile(
    r'(?<![A-Za-z0-9_])mem_[0-9a-f]{64}(?![0-9a-f])'
)
IMPORTED_REFERENCE_TOKEN = re.compile(r'imp_[0-9a-f]{64}')
DROP_REFERENCE_VALUE = object()
ERASED_REFERENCE_TEXT = '[erased-memory-reference]'
RECORD_BODY_FIELDS = ('id', 'incarnation_id', 'content')
CITATION_QUOTE_FIELDS = ('source_quote', 'target_quote')
"""Top-level payload fields excluded from reference collection and scrubbing."""


class _ExactBody:
    """Opaque placeholder ignored by generic reference walkers."""

    __slots__ = ('value',)

    def __init__(self, value: Any) -> None:
        self.value = value


class _WrittenBody(_ExactBody):
    """A protected authored body that the link parser must also inspect.

    Attribution, citation excerpts and saved target bindings are protected data,
    but are not independent bodies. This distinction keeps erasure protection
    and complete written-body enumeration on the same field map.
    """

    __slots__ = ('kind', 'identity')

    def __init__(self, value: Any, *, kind: str = 'body', identity: str = '') -> None:
        super().__init__(value)
        self.kind, self.identity = kind, identity


def _restore_exact_bodies(value: Any) -> Any:
    if isinstance(value, _ExactBody):
        return value.value
    if isinstance(value, list):
        return [_restore_exact_bodies(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_restore_exact_bodies(item) for item in value)
    if isinstance(value, dict):
        return {
            key: _restore_exact_bodies(item)
            for key, item in value.items()
        }
    return value


def _protected_record_metadata(metadata: Any, *, carried: bool = False) -> Any:
    """Replace exact record-side bodies with opaque placeholders."""

    if not isinstance(metadata, dict):
        return metadata
    protected = dict(metadata)
    for key in ('producer_history', 'corroboration_origins'):
        if key in protected:
            protected[key] = _ExactBody(protected[key])
    authors = protected.get('authors')
    if isinstance(authors, list):
        protected['authors'] = [_protected_author_fields(author) for author in authors]
    if ALTERNATE_PHRASINGS_KEY in protected:
        protected[ALTERNATE_PHRASINGS_KEY] = _WrittenBody(
            protected[ALTERNATE_PHRASINGS_KEY]
        )
    for key in (ANNOTATIONS_KEY, ANNOTATIONS_STALE_KEY):
        entries = protected.get(key)
        if not isinstance(entries, list):
            continue
        copied: list[Any] = []
        for entry in entries:
            if isinstance(entry, dict) and 'content' in entry:
                item = _protected_author_fields(entry)
                item['content'] = _WrittenBody(item['content'], kind='note',
                                               identity=f"{entry.get('event_id', '')}:{entry.get('revision', '')}")
                if 'citations' in item:
                    item['citations'] = _protected_citation_entries(item['citations'], carried=carried)
                copied.append(item)
            else:
                copied.append(entry)
        protected[key] = copied
    return protected


def _protected_author_fields(value: Any) -> Any:
    """Model/client/session names describe a writer; they never link evidence."""
    if not isinstance(value, dict):
        return value
    return {key: _ExactBody(item) if key in {'client', 'model', 'session', 'model_attribution'} else item
            for key, item in value.items()}


def _protected_citation_entries(entries: Any, *, carried: bool = False) -> Any:
    """Protect the exact quotes a citation entry carries and its whole binding.

    A binding records the cited target as it was: a document locator keeps
    headings and context copied from the document, which are text, never links.
    ``carried`` holds a document citation whole, target included: a transfer
    carries it exactly as written, so its locator keeps saying what it said.
    """

    if not isinstance(entries, list):
        return entries
    copied: list[Any] = []
    for entry in entries:
        if isinstance(entry, dict):
            if carried and not str(entry.get('target_id') or '').startswith('mem_'):
                copied.append(_ExactBody(entry))
                continue
            item = dict(entry)
            for key in CITATION_QUOTE_FIELDS:
                if isinstance(item.get(key), str):
                    item[key] = _ExactBody(item[key])
            if 'target_binding' in item:
                item['target_binding'] = _ExactBody(item['target_binding'])
            copied.append(item)
        else:
            copied.append(entry)
    return copied


def _protected_event_metadata(event_type: object, metadata: Any, *, carried: bool = False) -> Any:
    """Protect the exact note body on an ANNOTATED event and citation quotes."""

    kind = getattr(event_type, 'value', event_type)
    if not isinstance(metadata, dict):
        return metadata
    metadata = _protected_author_fields(metadata)
    if kind in ASSERTION_EVENT_TYPES and 'assertion' in metadata:
        # Assertion origin is attribution, even if a workspace's opaque name
        # happens to have the spelling of a memory reference.
        metadata['assertion'] = _ExactBody(metadata['assertion'])
    if str(kind) == 'citations_changed':
        protected = dict(metadata)
        protected['added'] = _protected_citation_entries(protected.get('added'), carried=carried)
        return protected
    if str(kind) in {'superseded', 'canceled_correction'}:
        protected = dict(metadata)
        if 'reason_citations' in protected:
            protected['reason_citations'] = _protected_citation_entries(protected['reason_citations'], carried=carried)

        def snapshot(value):
            if not isinstance(value, dict):
                return value
            result = dict(value)
            if isinstance(result.get('authors'), list):
                result['authors'] = [_protected_author_fields(author) for author in result['authors']]
            if 'provenance' in result:
                result['provenance'] = _ExactBody(result['provenance'])
            return result

        if 'snapshot' in protected:
            protected['snapshot'] = snapshot(protected['snapshot'])
        if isinstance(protected.get('operation'), dict):
            operation = dict(protected['operation'])
            operation['winner_before'] = snapshot(operation.get('winner_before'))
            protected['operation'] = operation
        return protected
    if str(kind) not in {'annotated', 'annotation_edited'} or 'content' not in metadata:
        return metadata
    protected = dict(metadata)
    protected['content'] = _WrittenBody(protected['content'], kind='event')
    if 'citations' in protected:
        protected['citations'] = _protected_citation_entries(protected['citations'], carried=carried)
    return protected


def map_record_metadata_references(
    metadata: Any,
    transform: Callable[[Any], Any],
    *,
    carried: bool = False,
) -> Any:
    """Apply a reference transform while preserving every record-side body."""

    return _restore_exact_bodies(transform(_protected_record_metadata(metadata, carried=carried)))


def map_citation_references(
    entries: Any, transform: Callable[[Any], Any], *, carried: bool = False,
) -> Any:
    """Transform structural citation fields while preserving exact quotes."""
    return _restore_exact_bodies(transform(_protected_citation_entries(entries, carried=carried)))


def map_event_metadata_references(
    event_type: object,
    metadata: Any,
    transform: Callable[[Any], Any],
    *,
    carried: bool = False,
) -> Any:
    """Apply a reference transform while preserving an annotation event's note."""

    return _restore_exact_bodies(
        transform(_protected_event_metadata(event_type, metadata, carried=carried))
    )


def owned_references(value: Any) -> set[str]:
    """Collect owned-memory references from structured payload data."""

    found: set[str] = set()
    if isinstance(value, str):
        found.update(OWNED_REFERENCE_TOKEN.findall(value))
    elif isinstance(value, dict):
        for child in value.values():
            found.update(owned_references(child))
    elif isinstance(value, list | tuple | set):
        for child in value:
            found.update(owned_references(child))
    return found


def scrub_owned_references(value: Any, erased: set[str]) -> tuple[Any, bool]:
    """Remove exact structured refs and redact refs embedded in reason text."""

    if isinstance(value, str):
        if value in erased:
            return DROP_REFERENCE_VALUE, True
        changed = False

        def _replace(match: re.Match[str]) -> str:
            nonlocal changed
            if match.group(0) in erased:
                changed = True
                return ERASED_REFERENCE_TEXT
            return match.group(0)

        return OWNED_REFERENCE_TOKEN.sub(_replace, value), changed
    if isinstance(value, list):
        out: list[Any] = []
        changed = False
        for child in value:
            rewritten, child_changed = scrub_owned_references(child, erased)
            changed = changed or child_changed
            if rewritten is not DROP_REFERENCE_VALUE:
                out.append(rewritten)
        return out, changed
    if isinstance(value, tuple):
        rewritten, changed = scrub_owned_references(list(value), erased)
        return tuple(rewritten), changed
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        changed = False
        for key, child in value.items():
            rewritten, child_changed = scrub_owned_references(child, erased)
            changed = changed or child_changed
            if rewritten is not DROP_REFERENCE_VALUE:
                out[key] = rewritten
        return out, changed
    return value, False


def _memory_targets(value: Any) -> set[str]:
    """Find owned references and exact imported identities in structured data.

    Quarantined citation targets can be lists or objects. Cleanup still has
    to find their dependencies without interpreting quoted text as a target.
    """
    found: set[str] = set()
    pending = [value]
    while pending:
        target = pending.pop()
        if isinstance(target, str):
            found.update(OWNED_REFERENCE_TOKEN.findall(target))
            if IMPORTED_REFERENCE_TOKEN.fullmatch(target):
                found.add(target)
        elif isinstance(target, dict):
            pending.extend(target.values())
        elif isinstance(target, list | tuple):
            pending.extend(target)
    return found


def scrub_citation_entries(entries: Any, erased: set[str]) -> tuple[Any, bool]:
    """Drop every citation whose target is erased; keep the others verbatim."""

    if not isinstance(entries, list):
        return entries, False
    kept = [
        entry for entry in entries
        if not (isinstance(entry, dict) and _memory_targets(entry.get('target_id')) & erased)
    ]
    return kept, len(kept) != len(entries)


def _scrub_note_citations(metadata: Any, erased: set[str]) -> tuple[Any, bool]:
    """Drop every note citation whose target is erased; notes themselves stay."""

    if not isinstance(metadata, dict):
        return metadata, False
    changed = False
    rewritten = dict(metadata)
    for key in (ANNOTATIONS_KEY, ANNOTATIONS_STALE_KEY):
        entries = rewritten.get(key)
        if not isinstance(entries, list):
            continue
        copied: list[Any] = []
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get('citations'), list):
                kept, dropped = scrub_citation_entries(entry['citations'], erased)
                if dropped:
                    changed = True
                    entry = {**entry, 'citations': kept}
            copied.append(entry)
        rewritten[key] = copied
    return rewritten, changed


def _count_forgotten_corrections(metadata: Any, erased: set[str]) -> tuple[Any, bool]:
    """Replace a correction's erased targets with a count of them.

    The forgotten memory's correction history leaves with it, so the winner's
    provenance is what remains: it keeps the reason and says how many of the
    memories it replaced were forgotten, never which.
    """

    provenance = metadata.get(SAC_CORRECTION_PROVENANCE_KEY) if isinstance(metadata, dict) else None
    if not isinstance(provenance, dict):
        return metadata, False
    if CORRECTION_FORGOTTEN_KEY in provenance and not forgotten_count(provenance):
        # A damaged count stays as found: the generic scrub still removes the
        # erased ids, and the lifecycle check keeps reporting the damage.
        return metadata, False
    rewritten = dict(provenance)
    forgotten: set[str] = set()
    target = rewritten.get('target_id')
    if isinstance(target, str) and target in erased:
        del rewritten['target_id']
        forgotten.add(target)
    targets = rewritten.get('target_ids')
    if isinstance(targets, list):
        forgotten.update(entry for entry in targets if isinstance(entry, str) and entry in erased)
        rewritten['target_ids'] = [entry for entry in targets if not (isinstance(entry, str) and entry in erased)]
    if not forgotten:
        return metadata, False
    # A memory named twice is still one forgotten memory.
    rewritten[CORRECTION_FORGOTTEN_KEY] = forgotten_count(provenance) + len(forgotten)
    return {**metadata, SAC_CORRECTION_PROVENANCE_KEY: rewritten}, True


def scrub_record_metadata(metadata: Any, erased: set[str]) -> tuple[Any, bool]:
    """Scrub structural metadata while exact record-side bodies stay verbatim."""

    metadata, notes_changed = _scrub_note_citations(metadata, erased)
    metadata, counted = _count_forgotten_corrections(metadata, erased)
    rewritten, changed = scrub_owned_references(
        _protected_record_metadata(metadata),
        erased,
    )
    return _restore_exact_bodies(rewritten), changed or notes_changed or counted


def _scrub_supersession(
    superseded_by: Any, erased: set[str], successions: dict[tuple[str, str], SuccessionEndpoint] | None,
    *, owner_id: str, prior: SuccessionEndpoint | None, excluded_instances: Collection[tuple[str, str]],
) -> tuple[Any, SuccessionEndpoint | None]:
    """Keep the proved surviving route when an intermediate winner is erased.

    The interval the edge closed stays closed: `invalid_at` records when this
    revision stopped being current, which remains true whether or not the
    record that replaced it still exists.
    """

    instance = (prior.target_id, prior.target_incarnation_id) if prior is not None else None
    if instance in excluded_instances or isinstance(superseded_by, str) and superseded_by in erased:
        endpoint = (successions or {}).get(instance, UNAVAILABLE_SUCCESSION)
        if endpoint.target_id == owner_id or endpoint.target_id in erased:
            endpoint = UNAVAILABLE_SUCCESSION
        return endpoint.target_id, endpoint
    return superseded_by, None


def scrub_record_fields(
    record: Any, erased: set[str], *, successions: dict[tuple[str, str], SuccessionEndpoint] | None = None,
) -> bool:
    """Scrub one decoded record in place; its bodies are never touched.

    This is the one rule for a live ``MemoryRecord``: erasure convergence in
    the store and admission on a transfer destination both apply it, so the
    body exemption cannot drift between callers.
    """

    changed = False
    if record.pending_winner_for in erased:
        # Cancelling an uncommitted correction must not publish its winner.
        # Preserve the body as a closed, zero-length revision after unlinking.
        record.pending_winner_for = None
        record.invalid_at = record.created_at
        record.succession = UNAVAILABLE_SUCCESSION
        changed = True
    superseded_by, endpoint = _scrub_supersession(
        record.superseded_by, erased, successions, owner_id=record.id,
        prior=record.succession, excluded_instances=successions or (),
    )
    if endpoint is not None:
        record.superseded_by = superseded_by
        record.succession = endpoint
        changed = True
    for field_name in ('linked_memory_ids', 'evidence'):
        value, field_changed = scrub_owned_references(getattr(record, field_name), erased)
        if field_changed:
            setattr(record, field_name, value)
            changed = True
    citations, field_changed = scrub_citation_entries(record.citations, erased)
    if field_changed:
        record.citations = citations
        changed = True
    metadata, field_changed = scrub_record_metadata(record.metadata, erased)
    if field_changed:
        record.metadata = metadata
        changed = True
    return changed


def scrub_event_fields(event: Any, erased: set[str], *, excluded_instances: Collection[tuple[str, str]] = ()) -> bool:
    """Scrub one decoded event in place: its reason text and its metadata.

    Erasure convergence in the store, admission on a transfer destination, and
    the source-side withholding of forgotten memory all apply this one rule.
    """

    changed = False
    reason, reason_changed = scrub_owned_references(event.reason, erased)
    if reason_changed:
        event.reason = None if reason is DROP_REFERENCE_VALUE else reason
        changed = True
    metadata_changed = False

    def _scrub_metadata(value: Any) -> Any:
        nonlocal metadata_changed
        for key in ('added', 'reason_citations', 'citations'):
            if isinstance(value, dict) and isinstance(value.get(key), list):
                kept, dropped = scrub_citation_entries(value[key], erased)
                if dropped:
                    metadata_changed = True
                    value = {**value, key: kept}
        rewritten, changed = scrub_owned_references(value, erased)
        metadata_changed = metadata_changed or changed
        return rewritten

    metadata = map_event_metadata_references(
        event.event_type,
        event.metadata,
        _scrub_metadata,
    )
    kind = str(getattr(event.event_type, 'value', event.event_type))
    if kind in {'superseded', 'canceled_correction', 'correction_reverted', 'reaffirmed'}:
        from daecore.memory.records.correction_occurrences import erased_occurrence_metadata

        metadata = erased_occurrence_metadata(event.metadata, metadata, erased, kind=kind,
                                              excluded_instances=excluded_instances)
        metadata_changed = metadata_changed or metadata != event.metadata
    elif kind == 'readopted':
        from daecore.memory.records.correction_occurrences import erased_adoption_metadata

        metadata = erased_adoption_metadata(event.metadata, metadata, erased, excluded_instances=excluded_instances)
        metadata_changed = metadata_changed or metadata != event.metadata
    if isinstance(metadata, dict):
        scrub_historical_succession(event.metadata, metadata, erased, excluded_instances=excluded_instances)
        metadata_changed = metadata_changed or metadata != event.metadata
    if metadata_changed:
        event.metadata = metadata
        changed = True
    return changed


def _structural_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the payload without any memory body, so bodies stay text."""

    structural = dict(payload)
    for field in RECORD_BODY_FIELDS:
        structural.pop(field, None)
    if 'content' in payload:
        structural['content'] = _WrittenBody(payload['content'])
    if 'metadata' in structural:
        structural['metadata'] = _protected_record_metadata(
            structural['metadata']
        )
    if 'citations' in structural:
        structural['citations'] = _protected_citation_entries(structural['citations'])
    return structural


def owned_record_references(payload: dict[str, Any]) -> set[str]:
    """Collect durable references without treating a memory body as a link."""

    return owned_references(_structural_payload(payload))


def _structural_event_payload(payload: dict[str, Any]) -> dict[str, Any]:
    structural = dict(payload)
    structural.pop('event_id', None)
    structural.pop('record_id', None)
    if 'metadata' in structural:
        structural['metadata'] = _protected_event_metadata(
            structural.get('event_type'),
            structural['metadata'],
        )
    return structural


def owned_event_references(payload: dict[str, Any]) -> set[str]:
    """Collect structural event references without treating a note as a link."""

    return owned_references(_structural_event_payload(payload))


def written_body_parts(payload: dict[str, Any], *, event: bool = False):
    """Every canonical, alternate and note body, with stable assertion identity.

    Uses the same protected-field map as privacy scrubbing. A body added by
    transfer cannot disappear from dependency checks just because it is not
    searchable. Hashes distinguish retained wordings without array-position
    identities; note versions and historical events keep their own handles.
    """
    protected = _structural_event_payload(payload) if event else _structural_payload(payload)

    def visit(value):
        if isinstance(value, _WrittenBody):
            texts = value.value if isinstance(value.value, list) else [value.value]
            for text in texts:
                if not isinstance(text, str):
                    raise ValueError('a retained written body is not text')
                identity = (payload['event_id'] if event else value.identity if value.kind == 'note'
                            else payload['incarnation_id'] + ':' + sha256(text.encode('utf-8')).hexdigest())
                yield value.kind, identity, text
        elif isinstance(value, dict):
            for child in value.values():
                yield from visit(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                yield from visit(child)

    yield from visit(protected)


_EVENT_CITATIONS = {
    'citations_changed': ('added', 'body'),
    'annotated': ('citations', 'note'),
    'annotation_edited': ('citations', 'note'),
    'superseded': ('reason_citations', 'correction'),
}
"""The metadata field holding each event kind's citations, and their owner."""


def _citation_rows(entries: Any, owner: str) -> set[tuple[str, str]]:
    """Memory references made by citations, including damaged held entries.

    Keep structural owned references even when a target field is malformed;
    quarantine must not make an erasure dependency disappear. Exact quotes
    and saved target bindings remain protected as evidence.
    """

    rows = {(owner, target) for target in owned_references(_protected_citation_entries(entries))}
    if not isinstance(entries, list):
        return rows
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        rows.update((owner, target) for target in _memory_targets(entry.get('target_id')))
    return rows


def record_reference_rows(payload: dict[str, Any]) -> set[tuple[str, str]]:
    """Every reference a record's structure makes, with the owner making it.

    Its body's and notes' citations are theirs; every other owned reference
    anywhere structural is the record's structure. A disconnect finds the
    owned memory citing a source exactly as erasure finds the memory
    referencing an erased one.
    """

    rows = _citation_rows(payload.get('citations'), 'body')
    structural = _structural_payload(payload)
    structural.pop('citations', None)
    metadata = payload.get('metadata')
    if isinstance(metadata, dict):
        protected = dict(structural.get('metadata') or {})
        for key in (ANNOTATIONS_KEY, ANNOTATIONS_STALE_KEY):
            notes = metadata.get(key)
            if not isinstance(notes, list):
                continue
            for note in notes:
                if isinstance(note, dict):
                    rows |= _citation_rows(note.get('citations'), 'note')
            protected[key] = [
                {field: value for field, value in note.items() if field != 'citations'}
                if isinstance(note, dict) else note
                for note in protected.get(key) or []
            ]
        structural['metadata'] = protected
    return rows | {('structure', target) for target in _memory_targets(structural)}


def event_reference_rows(payload: dict[str, Any]) -> set[tuple[str, str]]:
    """Every reference an event's structure makes, with the owner making it."""

    kind = str(getattr(payload.get('event_type'), 'value', payload.get('event_type')))
    structural = _structural_event_payload(payload)
    rows: set[tuple[str, str]] = set()
    carried = _EVENT_CITATIONS.get(kind)
    metadata = payload.get('metadata')
    if carried is not None and isinstance(metadata, dict):
        key, owner = carried
        rows |= _citation_rows(metadata.get(key), owner)
        protected = structural.get('metadata')
        if isinstance(protected, dict):
            structural['metadata'] = {field: value for field, value in protected.items() if field != key}
    return rows | {('structure', target) for target in _memory_targets(structural)}


def durable_record_references(payload: dict[str, Any]) -> set[str]:
    """Every memory a record's structure names."""

    return {target for _owner, target in record_reference_rows(payload)}


def indexed_reference_rows(payload: dict[str, Any], *, event: bool = False) -> set[tuple[str, str, str]]:
    """One reverse index owns both bare references and exact succession bindings."""
    references = event_reference_rows(payload) if event else record_reference_rows(payload)
    return {(owner, target, '') for owner, target in references} | {
        ('succession', identity, incarnation) for identity, incarnation in succession_instances(payload, event=event)
    }


def durable_event_references(payload: dict[str, Any]) -> set[str]:
    """Every memory an event's structure names."""

    return {target for _owner, target in event_reference_rows(payload)}


def structural_reference_signatures(payload: dict[str, Any], target_id: str, *, event: bool = False) -> set[str]:
    """Fingerprint only structural fields that reference one memory.

    Exact bodies and attribution remain protected by the same owner as erasure.
    Array positions are not identities: inserting an unrelated sibling does not
    make an untouched reference new. Written body/note links are checked separately.
    """
    structural = _structural_event_payload(payload) if event else _structural_payload(payload)
    found: set[str] = set()

    def visit(value, path):
        if isinstance(value, str):
            if target_id in _memory_targets(value):
                found.add(sha256(('\0'.join(path) + '\0' + value).encode('utf-8')).hexdigest())
        elif isinstance(value, dict):
            for key, child in value.items():
                visit(child, (*path, str(key)))
        elif isinstance(value, (tuple, list)):
            for child in value:
                visit(child, (*path, '[]'))

    visit(structural, ())
    return found


def scrub_record_references(
    payload: dict[str, Any],
    erased: set[str],
    *, excluded_instances: Collection[tuple[str, str]] = (),
) -> tuple[dict[str, Any], bool]:
    """Scrub structural and annotation refs while preserving every body."""

    structural = dict(payload)
    preserved = {
        field: structural.pop(field)
        for field in RECORD_BODY_FIELDS
        if field in structural
    }
    has_metadata = 'metadata' in structural
    metadata = structural.pop('metadata', None)
    has_citations = 'citations' in structural
    citations = structural.pop('citations', None)
    rewritten, changed = scrub_owned_references(structural, erased)
    if not isinstance(rewritten, dict):
        return dict(payload), False
    if has_citations:
        kept, dropped = scrub_citation_entries(citations, erased)
        rewritten['citations'] = kept
        changed = changed or dropped
    try:
        prior = SuccessionEndpoint.from_dict(payload[SUCCESSION_KEY]) if payload.get(SUCCESSION_KEY) is not None else None
    except (TypeError, ValueError):
        prior = None
    superseded_by, endpoint = _scrub_supersession(
        payload.get('superseded_by'), erased, None, owner_id=payload.get('id'),
        prior=prior, excluded_instances=excluded_instances,
    )
    if endpoint is not None:
        rewritten['superseded_by'] = superseded_by
        rewritten[SUCCESSION_KEY] = endpoint.to_dict()
        changed = True
    pending_target = payload.get('pending_winner_for')
    if isinstance(pending_target, str) and pending_target in erased:
        rewritten['pending_winner_for'] = None
        rewritten['invalid_at'] = payload['created_at']
        rewritten[SUCCESSION_KEY] = UNAVAILABLE_SUCCESSION.to_dict()
        changed = True
    if has_metadata:
        scrubbed, metadata_changed = scrub_record_metadata(metadata, erased)
        rewritten['metadata'] = scrubbed
        changed = changed or metadata_changed
    rewritten.update(preserved)
    return rewritten, changed


__all__ = [
    'map_citation_references',
    'DROP_REFERENCE_VALUE',
    'ERASED_REFERENCE_TEXT',
    'OWNED_REFERENCE_TOKEN',
    'RECORD_BODY_FIELDS',
    'durable_event_references',
    'durable_record_references',
    'structural_reference_signatures',
    'written_body_parts',
    'event_reference_rows',
    'indexed_reference_rows',
    'record_reference_rows',
    'owned_record_references',
    'owned_event_references',
    'owned_references',
    'scrub_citation_entries',
    'map_event_metadata_references',
    'map_record_metadata_references',
    'scrub_event_fields',
    'scrub_owned_references',
    'scrub_record_fields',
    'scrub_record_metadata',
    'scrub_record_references',
]
