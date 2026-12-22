"""What a write's citations name in the published index, read without starting a build.

An index that cannot be read is a retryable lookup failure, never a missing target: a caller told a passage is gone
would drop a citation the index could resolve a moment later.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from functools import cache
from typing import Any

from daecore.evidence_identity import (
    AmbiguousEvidenceReference,
    EvidenceIdentityError,
    EvidenceKind,
    parse_lookup,
)
from daecore.memory import reference as _reference
from daecore.memory.records.citations import CitationError, CitationInput, WatchedFile
from daecore.server.lifecycle import get_context
from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError

# The currency every corpus read applies: not a memory projection and not
# withdrawn.
_CURRENT_OCCURRENCE = "memory_id IS NULL AND invalid_at IS NULL AND corpus_state = 'live'"
# An imported memory's file is cited through its memory, whose consent governs it, so only workspace files count.
_SERVED_DOCUMENT = "origin = 'corpus' AND corpus_state = 'live'"
_CITABLE_KINDS = (EvidenceKind.CORPUS, EvidenceKind.DOCUMENT)

Reference = str | tuple[str, str]
"""An id, or ``('path', spec)`` for a citation that names a file."""


def text_names(text: str | None, inputs: Sequence[CitationInput]):
    """The names the code-name watch reads from ``text``, when a citation names a path that may be a watched
    file. Read before the write, so the extraction never runs under its lock."""
    if text is None or not any(item.target_path is not None for item in inputs):
        return None
    from daecore.name_presence import NameMatcher
    from daecore.named_references import extract_names

    return NameMatcher(extract_names(text))


def _references(inputs: Sequence[CitationInput]) -> tuple[Reference, ...]:
    """The targets among ``inputs`` that the index holds, each once."""
    named: list[Reference] = []
    for item in inputs:
        if item.target_path is not None:
            named.append(('path', item.target_path))
        elif parse_lookup(item.target_id).kind in _CITABLE_KINDS:
            named.append(item.target_id)
    return tuple(dict.fromkeys(named))


def corpus_citation_resolver(
    inputs: Sequence[CitationInput], *, home: str | None = None, names=None, watched: dict[str, str] | None = None,
) -> Callable[[Reference], dict | WatchedFile | None]:
    """Read one write's corpus and document targets together at the first lookup, so a stale write token refuses first.

    ``home`` is the request's own workspace, where a relative path is read. ``names`` are the names the memory's text
    writes (``text_names``), which decide whether a file no index holds is watched. ``watched`` receives each such path
    with what the last scans saw of it; each lookup replaces what an earlier one put there, so a correction's commit,
    not its pre-check, decides. Never retain a resolver across writes.
    """
    references = _references(inputs)

    @cache
    def resolved() -> dict:
        found = _resolve_corpus_targets(references, home, names)
        if watched is not None:
            watched.clear()
            watched.update((ref[1], target.state) for ref, target in found.items()
                           if isinstance(target, WatchedFile) and target.named)
        return found

    def resolve(ref: Reference) -> dict | WatchedFile | None:
        if ref not in references:
            raise CitationError('citation_lookup_failed', 'citation target was not included in this write\'s lookup batch')
        # An id nothing citable carries refuses when its own citation is checked.
        if isinstance(found := resolved()[ref], CitationError):
            raise found
        return found

    return resolve


class _AccessChanged(Exception):
    """The workspaces a lookup may read changed while it ran."""


def _steady[T](read: Callable[[], T], *, failed: str, changed: str) -> T:
    """``read()``, tried once more when the index or the workspaces it reads change under it.

    An unusable index stays an index fault, refused like any other call, and an unreadable workspace registry is the
    operator's to repair.
    """
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.server.scoping import WorkspaceRegistryUnavailable

    for _attempt in range(2):
        try:
            return read()
        except (RetrievalStateChanged, _AccessChanged):
            continue
        except (CitationError, SchemaMismatchError, EmbedderMismatchError):
            raise
        except WorkspaceRegistryUnavailable as exc:
            raise CitationError(exc.code, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - an unreadable generation is not a missing or stale target
            raise CitationError('citation_lookup_failed', failed, retryable=True) from exc
    raise CitationError('citation_lookup_failed', changed, retryable=True)


def _published_searcher():
    searcher = get_context().searcher(allow_build=False)
    if searcher is None:
        raise CitationError('citation_lookup_failed',
                            'no serving source index is available; retry when the index is ready',
                            retryable=True)
    return searcher


def judge_document_citations(entries: Sequence[dict]) -> list[str | None]:
    """Each stored document citation's status, judged in one published index snapshot (``judge_document_entries``)."""
    from daecore.memory.citation_upkeep import judge_document_entries, workspace_roots
    from daecore.server.scoping import require_registry

    def judged():
        searcher = _published_searcher()
        roots = workspace_roots(require_registry(), store=get_context().memory_store(prepare=False))
        with searcher.read_snapshot(include_memory=False, include_vectors=False):
            return judge_document_entries(searcher.conn, entries, roots=roots)

    return _steady(judged, failed='citations could not be judged because the source index could not be read; retry',
                   changed='the source index changed while citations were judged; retry')


def _resolve_corpus_targets(references: tuple[Reference, ...], home: str | None, names) -> dict:
    """Each reference's target, the refusal for one nothing citable carries, or None when it matched but its occurrence
    was gone when read: one complete list from one snapshot."""
    from daecore.server.scoping import resolve_workspace_selection

    def looked_up():
        workspaces = resolve_workspace_selection('all').workspace_ids
        if not workspaces:
            return {ref: CitationError('not_found', 'no workspace serves sources, so nothing matches '
                                       + (ref[1] if isinstance(ref, tuple) else ref))
                    for ref in references}
        searcher = _published_searcher()
        with searcher.read_snapshot(include_memory=False, include_vectors=False):
            found = _Lookup(searcher.conn, workspaces, home, names).targets(references)
            if resolve_workspace_selection('all').workspace_ids != workspaces:
                raise _AccessChanged
        return found

    return _steady(
        looked_up, failed='citations could not be looked up because the source index could not be read; retry',
        changed='citations could not be looked up because the source index or workspace access changed during the '
                'lookup; retry')


def _document_target(stored, **placed) -> dict:
    return {
        'content': '', 'scope': stored.workspace_id, 'path': stored.source_path, 'outline': stored.outline(),
        'input_digest': stored.input_sha256, 'passage': None, 'entry': None, **placed,
    }


def _missing_document() -> CitationError:
    return CitationError(
        'citation_lookup_failed',
        'the source index lacks the document or the place of a current passage; rebuild the index',
        retryable=True,
    )


class _Lookup:
    """One write's targets among the documents and passages ``workspaces`` serve, inside one index snapshot."""

    def __init__(self, conn, workspaces: tuple[str, ...], home: str | None, names) -> None:
        from daecore.storage.index.document_reads import read_document_by_id

        self._conn, self._workspaces, self._names = conn, workspaces, names
        # A relative path means the request's own workspace, so a name every workspace holds, such as README.md, means
        # the caller's; a request outside every workspace reads it in all of them.
        self._relative_to = workspaces if home is None else (home,) if home in workspaces else ()
        self._membership = f"workspace_id IN ({','.join('?' for _ in workspaces)})"
        self._file = cache(lambda doc_id: read_document_by_id(
            conn, doc_id, include_text=True, include_navigation=False))

    def targets(self, references: tuple[Reference, ...]) -> dict[Reference, Any]:
        found: dict[Reference, Any] = self._paths(ref[1] for ref in references if isinstance(ref, tuple))
        canonical = {}
        for ref in references:
            named = found.get(ref, ref)
            if isinstance(named, str):
                found[ref] = canonical[ref] = self._canonical(named, ref)
        held = {identity for identity in canonical.values() if isinstance(identity, str)}
        read = self._passages(identity for identity in held if parse_lookup(identity).kind is EvidenceKind.CORPUS)
        read.update((identity, self._document(identity)) for identity in held - read.keys()
                    if parse_lookup(identity).kind is EvidenceKind.DOCUMENT)
        found.update((ref, read.get(identity)) for ref, identity in canonical.items() if isinstance(identity, str))
        return found

    def _canonical(self, reference: str, ref: Reference) -> str | CitationError:
        """The full id a reference names, or its refusal, kept until its own citation is checked so it names that one."""
        try:
            return _reference.resolve_evidence_reference(reference, index_conn=self._conn, selections={
                EvidenceKind.CORPUS: (
                    f'SELECT id FROM chunks WHERE {_CURRENT_OCCURRENCE} AND {self._membership}', self._workspaces),
                EvidenceKind.DOCUMENT: (
                    f'SELECT id FROM documents WHERE {_SERVED_DOCUMENT} AND {self._membership}', self._workspaces),
            })
        except AmbiguousEvidenceReference as exc:
            return CitationError(exc.code, f'{ref} names several sources ({", ".join(exc.matches)}); cite one exact id')
        except EvidenceIdentityError as exc:
            return CitationError(exc.code, str(exc))

    def _passages(self, identities: Iterable[str]) -> dict[str, dict]:
        """Current passages placed in their files: a text file's by the range its stored source map gives, quoted only
        on its own runs; a records file is cited whole."""
        from daecore.storage.index.payloads import hydrate_text_rows

        rows = [row for identity in identities if (row := self._conn.execute(
            f'SELECT rowid, * FROM chunks WHERE id = ? AND {_CURRENT_OCCURRENCE} AND {self._membership} LIMIT 1',
            (identity, *self._workspaces),
        ).fetchone()) is not None]
        # Missing or withdrawn occurrences require no payload access.
        return {row['id']: self._placed(row) for row in (hydrate_text_rows(self._conn, rows) if rows else ())}

    def _placed(self, row) -> dict:
        from daecore.documents.identity import document_id
        from daecore.documents.locators import mapped_place

        stored = self._file(document_id(row['workspace_id'], row['source_path']))
        if stored is None:
            raise _missing_document()
        target = _document_target(stored, id=row['id'], content=row['content'])
        if target['outline'] is not None:
            place = mapped_place(target['outline'], row['source_map'])
            if place is None:
                raise _missing_document()
            target.update(runs=place.own, passage=place.span)
        return target

    def _document(self, identity: str) -> dict | None:
        """A served workspace file or heading, by its ``doc_`` id."""
        row = self._conn.execute(
            'SELECT document_id, ordinal FROM document_outline WHERE id = ?', (identity,),
        ).fetchone()
        doc_id, entry = (str(row[0]), int(row[1])) if row is not None else (identity, 0)
        served = self._conn.execute(
            f'SELECT 1 FROM documents WHERE id = ? AND {_SERVED_DOCUMENT} AND {self._membership}',
            (doc_id, *self._workspaces),
        ).fetchone()
        stored = self._file(doc_id) if served is not None else None
        return None if stored is None else _document_target(stored, id=identity, entry=entry)

    def _paths(self, specs: Iterable[str]) -> dict[Reference, str | WatchedFile | CitationError]:
        """The indexed document or heading id each path names, else the workspace file it names when no index holds one,
        else its refusal."""
        from daecore.documents.resolution import DocumentPathError, document_at_path
        from daecore.server.scoping import require_registry
        from daecore.storage.index.link_view import IndexLinkView

        roots = {entry.workspace_id: entry.root_path for entry in require_registry().workspaces if entry.root_path}
        view = IndexLinkView(self._conn, self._workspaces, roots=roots)
        named: dict[Reference, str | WatchedFile | CitationError] = {}
        for spec in specs:
            try:
                named['path', spec] = document_at_path(view, spec, self._relative_to, citing=True)
            except DocumentPathError as exc:
                named['path', spec] = (self._watched_file(view, spec, roots) if exc.code == 'not_indexed'
                                       else CitationError(exc.code, str(exc)))
        return named

    def _watched_file(self, view, spec: str, roots) -> WatchedFile | CitationError:
        """The workspace file ``spec`` names when no index holds it, judged as the code-name watch judges it.

        Each workspace's copy is named by the text or not on its own, and only the named copies' scans decide the state,
        each asked for the path exactly as written: a misspelled path reads `not_seen`.
        """
        from daecore.documents.resolution import document_path
        from daecore.file_read import lexical_path
        from daecore.storage.index.name_inventory import ScannedFiles

        path, _, anchor = spec.partition('#')
        if anchor:
            return CitationError('not_indexed', f'{spec} names a heading, but no index holds the file')
        if self._names is None:
            return CitationError('not_indexed', f'{spec} is no indexed document')
        path, absolute = document_path(path)
        found = [view.locate(None, path)] if absolute else [
            view.locate(workspace, path) for workspace in self._relative_to]
        held = [(workspace, relative) for workspace, relative in filter(None, found)
                if relative != './' and workspace in roots]
        if not held:
            return CitationError('not_indexed', f'{spec} is in no enabled workspace')
        scanned = ScannedFiles(self._conn)
        seen = [scanned.seen(workspace, relative) for workspace, relative in held
                if self._names.in_file((lexical_path(roots[workspace]) / relative).as_posix())]
        state = 'present' if True in seen else 'unknown' if None in seen else 'not_seen'
        return WatchedFile(bool(seen), state)


def watched_files(inputs: Sequence[CitationInput], states: dict[str, str]) -> list[dict[str, str]]:
    """Each citation entry the write took as a watched file, where the request wrote it, with what the last
    scan saw of it: positions and states only, never the path text."""
    return [{'entry': item.entry, 'state': states[item.target_path]}
            for item in inputs if item.target_path is not None and item.target_path in states]


__all__ = ['corpus_citation_resolver', 'judge_document_citations', 'text_names', 'watched_files']
