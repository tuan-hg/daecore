"""Resolving cited ids to current evidence.

A citation names an owned or imported memory, a mirrored note passage, or an
indexed source passage; resolution finds what each id names now and refuses a
whole list when any target is missing, stale or ineligible.
"""
from __future__ import annotations

from dataclasses import replace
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
    WatchedFile,
    build_citation_entry,
    record_binding,
    refuse_retired_targets,
)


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
            from daecore.memory.consent import consent_state

            cached.append(consent_state())
        return cached[0]

    return read


def resolve_citation_target(
    reference: str | None,
    *,
    store: Any,
    corpus_resolver: Any | None,
    consent: Any = None,
    mirrored_files: Any = None,
    path: str | None = None,
) -> CitationTarget | WatchedFile:
    """Resolve a cited id to its current target.

    Memory targets come from the canonical store and must be current and
    eligible; a mirrored record is placed in its note file, read now. Corpus
    passages and indexed documents come from the caller's read-only index
    resolver, which refuses an id nothing readable carries, returns ``None``
    when the id matched but no current occurrence carries it, and otherwise
    returns the document to place the citation in: ``id``, ``content``,
    ``scope``, ``path``, ``outline``, ``input_digest``, ``entry``, ``passage`` and ``runs``.
    A ``path`` names an indexed document or heading, or a workspace file no
    index holds, which is watched instead of cited.
    """
    if path is not None:
        # The index resolver reads a path with the ids it reads.
        return _indexed_target(corpus_resolver, ('path', path), 'the file at target_path')
    parsed = parse_lookup(reference)
    if parsed.kind in (EvidenceKind.MEMORY, EvidenceKind.IMPORTED):
        from daecore.memory.policy import memory_context_filter_reason
        from daecore.memory.reference import resolve_record_reference

        try:
            canonical = resolve_record_reference(
                store, parsed.text, expected=parsed.kind, operation='citation',
            )
        except EvidenceIdentityError as exc:
            raise CitationError(exc.code, str(exc)) from exc
        record = store.get(canonical)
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
        if not record.is_owned and memory_context_filter_reason(record, consent=(consent or _consent_snapshot())()):
            raise CitationError(
                'source_disconnected',
                f'{canonical} belongs to a disconnected source and cannot be cited',
            )
        if not record.is_owned:
            from daecore.memory.mirrored_documents import MirroredFiles

            return _mirrored_target(record, mirrored_files if mirrored_files is not None else MirroredFiles(),
                                    store.database)
        return CitationTarget(id=record.id, content=record.content, binding=record_binding(record))
    return _indexed_target(corpus_resolver, parsed.text, parsed.text)


def _indexed_target(corpus_resolver: Any | None, key: Any, named: str) -> CitationTarget | WatchedFile:
    """A passage, document or heading the index resolver reads under ``key``, or the unindexed file a path
    names; ``named`` names it in a refusal."""
    if corpus_resolver is None:
        raise CitationError(
            'citation_lookup_failed',
            f'{named} cannot be cited: no serving source index is available; retry when the index is ready',
            retryable=True,
        )
    resolved = corpus_resolver(key)
    if isinstance(resolved, WatchedFile):
        return resolved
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
        ),
    )


def _resolve_entries(
    inputs: tuple[CitationInput, ...],
    build: Any,
    *,
    store: Any,
    corpus_resolver: Any | None,
    watching: bool,
) -> list[dict[str, Any]]:
    from daecore.memory.mirrored_documents import MirroredFiles

    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    consent = _consent_snapshot()
    mirrored_files = MirroredFiles()
    for item in inputs:
        try:
            target = resolve_citation_target(
                item.target_id, store=store, corpus_resolver=corpus_resolver, consent=consent,
                mirrored_files=mirrored_files, path=item.target_path,
            )
            if isinstance(target, WatchedFile):
                _require_watchable(item, target, watching=watching)
                continue
            if item.renewing is not None and target.document is not None:
                target = replace(target, document=replace(target.document, renewing=item.renewing))
            entry = build(target=target, source_quote=item.source_quote, target_quote=item.target_quote)
        except CitationError as exc:
            if item.entry is None:
                raise
            # A refusal names the citation where the request wrote it; a malformed argument, such as its
            # target_quote, is named as the field at fault.
            raise CitationError(exc.code, f'{item.entry}: {exc}', retryable=exc.retryable, memory_id=exc.memory_id,
                                field=f'{item.entry}.{exc.field}' if exc.field is not None else None) from exc
        if entry['edge_id'] in seen:
            continue
        seen.add(entry['edge_id'])
        entries.append(entry)
    return entries


def _require_watchable(item: CitationInput, watched: WatchedFile, *, watching: bool) -> None:
    """A path no index holds is watched, not cited: never in place of a citation, without quotes, and only
    when the memory's text names it, since the watch reads its names from that text."""
    unindexed = f'{item.target_path} is not an indexed document, so Daecore can only watch it, not cite it'
    if not watching:
        raise CitationError('invalid_request', f'{unindexed}, and a watched file cannot take the place of a '
                            'citation: give an indexed target, or remove the citation', field='target_path')
    for quote in ('source_quote', 'target_quote'):
        if getattr(item, quote) is not None:
            raise CitationError('invalid_request', f'{unindexed}, and a watched file takes no quote: remove the '
                                'quote', field=quote)
    if not watched.named:
        raise CitationError('invalid_request', f"{unindexed}, and only when the memory's text names it. This text "
                            "does not: write the path into the text (correct_memory changes a saved memory's text)",
                            field='target_path')


def resolve_citation_entries(
    inputs: tuple[CitationInput, ...],
    *,
    source_record: Any,
    store: Any,
    corpus_resolver: Any | None,
    now: Any,
    watching: bool = True,
) -> list[dict[str, Any]]:
    """Resolve every requested body citation against current evidence, or refuse all.

    A path naming a file no index holds yields no entry: the memory's text
    must name it, and with ``watching`` false, where the entry would replace a
    citation, it refuses.
    """
    return _resolve_entries(
        inputs,
        lambda **quotes: build_citation_entry(source_record=source_record, now=now, **quotes),
        store=store, corpus_resolver=corpus_resolver, watching=watching,
    )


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
    """Give a record the citations a write names, in that write's commit.

    The citation step of every write: ``record`` is the fresh copy read under
    the writer lock, and the returned event commits with it, so a refused
    citation leaves nothing behind. ``retired`` names the records this write
    retires, which committed rows still show as current.
    """
    if not citations:
        return []
    entries = resolve_citation_entries(
        citations, source_record=record, store=store, corpus_resolver=corpus_resolver, now=now,
    )
    if not entries:
        # Every one named a watched file, which the write keeps nothing for.
        return []
    refuse_retired_targets(entries, retired)
    return [apply_citation_delta(
        record, operation=operation, added=entries, author=author, now=now, correction_id=correction_id,
    )]


__all__ = [
    'cite_record',
    'resolve_citation_entries',
    'resolve_citation_target',
]
