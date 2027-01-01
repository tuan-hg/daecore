"""Resolving cited ids and paths to current evidence, and naming every citation of a write that cannot be made."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

from daecore.documents.locators import REFIND_PASSAGE
from daecore.evidence_identity import EvidenceIdentityError, EvidenceKind, parse_lookup
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.citation_changes import apply_citation_delta
from daecore.memory.records.citations import (
    CitationError,
    CitationInput,
    CitationTarget,
    DocumentTarget,
    build_citation_entry,
    record_binding,
    refuse_retired_targets,
)

# What can be wrong with one citation alone, for the agent to repair. Any other fault, such as an index that cannot be
# read, ends the write at the first citation that meets it: the next would repeat the failed lookup under the writer lock.
CITATION_FAULTS = frozenset({
    'ambiguous_id', 'ambiguous_name', 'ambiguous_quote', 'invalid_id', 'invalid_request', 'not_found', 'not_indexed',
    'quote_not_found', 'quote_required', 'self_citation', 'source_disconnected', 'stale_id', 'target_retired',
})


@dataclass(frozen=True)
class RefusedCitation:
    """One citation a write cannot make: what the request asked for, why not, the text of the memory it was for and the
    target when it was found. An edit's also names the ``edge_id`` it edits."""

    item: CitationInput
    error: CitationError
    text: str
    target: CitationTarget | None = None
    edge_id: str | None = None


class CitationsRefused(CitationError):
    """Every citation a write cannot make. It reads as the first of them."""

    def __init__(self, refused: Sequence[RefusedCitation]) -> None:
        first = refused[0].error.at(refused[0].item.entry)
        super().__init__(first.code, str(first), memory_id=first.memory_id, field=first.field, entry=first.entry)
        self.refused = tuple(refused)


def _mirrored_target(record: Any, files: Any, database: Any) -> CitationTarget:
    """A mirrored record as a citation target: its own passage within its note file, where its file's accepted
    version places it."""
    place = database.read_file_place(record.id)
    if place is None or place.words is None:
        raise CitationError(
            'citation_lookup_failed',
            f'{record.id} has no place in its note file now; retry after the next sync',
            retryable=True,
        )
    mirrored = files.of(record, place.digest)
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
            passage=place.words,
        ),
    )


class CitationTargets:
    """The current targets one citation list names.

    ``corpus_resolver`` reads passages, documents and paths from the published index, and source files from their
    project: it refuses what names nothing readable and returns None when an id matched but no current occurrence carries
    it. The consent ledger and each note file are read once: resolution runs under the writer lock, and a change mid-list
    must not split its verdict.
    """

    def __init__(self, store: Any, corpus_resolver: Any | None) -> None:
        self._store, self._corpus_resolver = store, corpus_resolver

    @cached_property
    def _consent(self) -> dict:
        from daecore.memory.consent import consent_state

        return consent_state()

    @cached_property
    def _mirrored_files(self) -> Any:
        from daecore.memory.mirrored_documents import MirroredFiles

        return MirroredFiles()

    def resolve(self, item: CitationInput) -> CitationTarget:
        target = self._target(item)
        if item.renewing is None or target.document is None:
            return target
        return replace(target, document=replace(target.document, renewing=item.renewing))

    def _target(self, item: CitationInput) -> CitationTarget:
        if isinstance(item.lookup, tuple):
            return self._found(item.lookup, 'the file at target_path')
        parsed = parse_lookup(item.lookup)
        if parsed.kind not in (EvidenceKind.MEMORY, EvidenceKind.IMPORTED):
            return self._found(parsed.text, parsed.text)
        record = self._memory(parsed)
        if record.is_owned:
            return CitationTarget(id=record.id, content=record.content, binding=record_binding(record))
        return _mirrored_target(record, self._mirrored_files, self._store.database)

    def _memory(self, parsed: Any) -> Any:
        """The current, eligible memory a reference names."""
        from daecore.memory.policy import memory_context_filter_reason
        from daecore.memory.reference import resolve_record_reference

        try:
            canonical = resolve_record_reference(
                self._store, parsed.text, expected=parsed.kind, operation='citation',
            )
        except EvidenceIdentityError as exc:
            raise CitationError(exc.code, str(exc)) from exc
        record = self._store.get(canonical)
        if record is None:
            raise CitationError(
                'not_found',
                f'{canonical} is not available and cannot be cited; cite other current evidence',
            )
        if not record.is_current:
            raise CitationError(
                'target_retired',
                f'{canonical} is not a current memory and cannot be cited; '
                'if inspect shows a replacement cite that, otherwise cite other current evidence',
                memory_id=canonical,
            )
        if not record.is_owned and memory_context_filter_reason(record, consent=self._consent):
            raise CitationError(
                'source_disconnected',
                f'{canonical} belongs to a disconnected source and cannot be cited',
            )
        return record

    def _found(self, key: Any, named: str) -> CitationTarget:
        """What the resolver reads under ``key``; ``named`` names it in a refusal."""
        if self._corpus_resolver is None:
            raise CitationError(
                'citation_lookup_failed',
                f'{named} cannot be cited: no serving source index is available; retry when the index is ready',
                retryable=True,
            )
        resolved = self._corpus_resolver(key)
        if resolved is None:
            raise CitationError(
                'stale_id',
                f'{named} is not a current source occurrence and cannot be cited; {REFIND_PASSAGE}',
            )
        return CitationTarget(
            id=str(resolved['id']),
            content=str(resolved['content']),
            document=DocumentTarget(
                scope=str(resolved['scope']),
                path=str(resolved['path']),
                outline=resolved['outline'],
                input_digest=str(resolved['input_digest']),
                entry=resolved.get('entry'),
                passage=resolved.get('passage'),
                runs=resolved.get('runs'),
                source_text=resolved.get('source_text'),
            ),
        )


def judge_citations(
    inputs: Sequence[CitationInput], *, source_record: Any, store: Any, corpus_resolver: Any | None, now: Any,
) -> tuple[list[dict[str, Any]], list[RefusedCitation]]:
    """The entries of the citations that current evidence supports, each once, and the citations it does not."""
    targets = CitationTargets(store, corpus_resolver)
    entries: dict[str, dict[str, Any]] = {}
    refused = []
    for item in inputs:
        target = None
        try:
            target = targets.resolve(item)
            entry = build_citation_entry(source_record=source_record, target=target, now=now,
                                         source_quote=item.source_quote, target_quote=item.target_quote)
        except CitationError as exc:
            if exc.code not in CITATION_FAULTS:
                raise exc.at(item.entry) from exc
            refused.append(RefusedCitation(item, exc, source_record.content, target))
        else:
            entries.setdefault(entry['edge_id'], entry)
    return list(entries.values()), refused


def resolve_citation_entries(
    inputs: Sequence[CitationInput], *, source_record: Any, store: Any, corpus_resolver: Any | None, now: Any,
) -> list[dict[str, Any]]:
    """Resolve every requested body citation against current evidence, or refuse all, naming each one at fault."""
    entries, refused = judge_citations(
        inputs, source_record=source_record, store=store, corpus_resolver=corpus_resolver, now=now)
    if refused:
        raise CitationsRefused(refused) from refused[0].error
    return entries


def cite_record(
    record: Any,
    citations: tuple[CitationInput, ...],
    *,
    operation: str,
    author: MemoryAuthor,
    store: Any,
    corpus_resolver: Any | None,
    now: Any,
    correction_id: str | None = None,
    retired: frozenset[str] = frozenset(),
) -> list[Any]:
    """Give a record the citations a write names, as the event that commits with it, so a refused citation leaves
    nothing behind. ``record`` is the fresh copy read under the writer lock. ``retired`` names the records this write
    retires, which committed rows still show as current."""
    if not citations:
        return []
    entries = resolve_citation_entries(
        citations, source_record=record, store=store, corpus_resolver=corpus_resolver, now=now,
    )
    refuse_retired_targets(entries, retired)
    return [apply_citation_delta(
        record, operation=operation, added=entries, author=author, now=now, correction_id=correction_id,
    )]


__all__ = [
    'CITATION_FAULTS',
    'CitationTargets',
    'CitationsRefused',
    'RefusedCitation',
    'cite_record',
    'judge_citations',
    'resolve_citation_entries',
]
