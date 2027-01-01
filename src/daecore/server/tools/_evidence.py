"""What a write's citations name in the published index or among a project's files, read without starting a build.

An index that cannot be read is a retryable lookup failure, never a missing target: a caller told a passage is gone
would drop a citation the index could resolve a moment later.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from functools import cache, cached_property
from typing import Any

from daecore.evidence_identity import (
    AmbiguousEvidenceReference,
    EvidenceIdentityError,
    EvidenceKind,
    parse_lookup,
)
from daecore.memory import reference as _reference
from daecore.memory.records.citations import CitationError, CitationInput, names_text_document
from daecore.server.lifecycle import get_context
from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError

# The currency every corpus read applies: not a memory projection and not
# withdrawn.
_CURRENT_OCCURRENCE = "memory_id IS NULL AND invalid_at IS NULL AND corpus_state = 'live'"
# An imported memory's file is cited through its memory, whose consent governs it, so only workspace files count.
_SERVED_DOCUMENT = "origin = 'corpus' AND corpus_state = 'live'"
_CITABLE_KINDS = (EvidenceKind.CORPUS, EvidenceKind.DOCUMENT)

Reference = str | tuple[str, ...]
"""What finds one target, as ``CitationInput.lookup`` gives it."""


def _references(inputs: Sequence[CitationInput]) -> tuple[Reference, ...]:
    """The targets among ``inputs`` that are no memory, each once."""
    named = (item.lookup for item in inputs)
    return tuple(dict.fromkeys(ref for ref in named if isinstance(ref, tuple) or parse_lookup(ref).kind in _CITABLE_KINDS))


def corpus_citation_resolver(
    inputs: Sequence[CitationInput], *, home: str | None = None,
) -> Callable[[Reference], dict | None]:
    """Read one write's documents, passages and source files together at the first lookup, so a stale write token refuses
    first.

    ``home`` is the request's own workspace, where a relative path is read. Never retain a resolver across writes.
    """
    references = _references(inputs)

    @cache
    def resolved() -> dict:
        return _resolve_corpus_targets(references, home)

    def resolve(ref: Reference) -> dict | None:
        if ref not in references:
            raise CitationError('citation_lookup_failed', 'citation target was not included in this write\'s lookup batch')
        # A target nothing citable carries refuses when its own citation is checked.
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


def _resolve_corpus_targets(references: tuple[Reference, ...], home: str | None) -> dict:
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
            found = _Lookup(searcher.conn, workspaces, home).targets(references)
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
    """One write's targets among the documents, passages and files of ``workspaces``, inside one index snapshot."""

    def __init__(self, conn, workspaces: tuple[str, ...], home: str | None) -> None:
        from daecore.storage.index.document_reads import read_document_by_id

        self._conn, self._workspaces = conn, workspaces
        # A relative path means the request's own workspace, so a name every workspace holds, such as README.md, means
        # the caller's; a request outside every workspace reads it in all of them.
        self._relative_to = workspaces if home is None else (home,) if home in workspaces else ()
        self._membership = f"workspace_id IN ({','.join('?' for _ in workspaces)})"
        self._stored = cache(lambda doc_id: read_document_by_id(
            conn, doc_id, include_text=True, include_navigation=False))

    @cached_property
    def _roots(self):
        from daecore.memory.citation_upkeep import workspace_roots
        from daecore.server.scoping import require_registry

        return workspace_roots(require_registry(), store=get_context().memory_store(prepare=False))

    @cached_property
    def _links(self):
        from daecore.storage.index.link_view import IndexLinkView

        return IndexLinkView(self._conn, self._workspaces, roots=self._roots)

    @cached_property
    def _sources(self):
        from daecore.server.tools._source_files import SourceFiles

        return SourceFiles(self._conn, self._links, self._roots, self._relative_to)

    def targets(self, references: tuple[Reference, ...]) -> dict[Reference, Any]:
        found: dict[Reference, Any] = {ref: self._file(*ref) for ref in references if isinstance(ref, tuple)}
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

        stored = self._stored(document_id(row['workspace_id'], row['source_path']))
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
        stored = self._stored(doc_id) if served is not None else None
        return None if stored is None else _document_target(stored, id=identity, entry=entry)

    def _file(self, kind: str, *named: str) -> str | dict | CitationError:
        """What a path names: an indexed document or heading by its id, or a source file with its text; else its refusal,
        kept until its own citation is checked."""
        try:
            if kind == 'path':
                return self._indexed_path(*named)
            if kind == 'file':
                return self._sources.at(*named)
            workspace, path = named
            return self._sources.quoted(self._roots.projects.scope(workspace), path)
        except CitationError as exc:
            return exc

    def _indexed_path(self, spec: str) -> str:
        from daecore.documents.resolution import DocumentPathError, document_at_path

        try:
            return document_at_path(self._links, spec, self._relative_to, citing=True)
        except DocumentPathError as exc:
            if exc.code == 'not_found':
                raise CitationError('invalid_request', self._no_one_heading(spec), field='target_path') from exc
            if exc.code != 'not_indexed':
                raise CitationError(exc.code, str(exc)) from exc
        if names_text_document(spec):
            raise CitationError('not_indexed', f'no index holds {spec}, and a document such as Markdown, plain text, HTML '
                                'or PDF is quoted from its index: check the path, or cite it once it is indexed',
                                field='target_path')
        # The file must be there before its words can be asked for.
        self._sources.at(spec)
        raise CitationError('quote_required', f'no index holds {spec}, so it is cited by the words it holds: add '
                            'target_quote, copied from the file', field='target_quote')

    def _no_one_heading(self, spec: str) -> str:
        """Why a path that finds its file names no one heading in it."""
        from daecore.documents.links import heading_key
        from daecore.documents.resolution import document_at_path

        path, _, heading = spec.partition('#')
        outline = self._stored(document_at_path(self._links, path, self._relative_to, citing=True)).outline()
        key = heading_key(heading)
        named = [entry for entry in outline.headings if heading_key(entry.title or '') == key] if key and outline else []
        if not named:
            return (f'{path} has no heading {heading!r}; write a heading as the file does, or leave it out: a quote that '
                    'stands once in the file needs none')
        places = [f'{path}#{entry.slug}' + (f' (under {" > ".join(entry.path[:-1])})' if entry.path[:-1] else '')
                  for entry in named[:3]]
        return (f'{path} has {len(named)} headings {heading!r}; name the one you mean as {", ".join(places[:-1])} or '
                f'{places[-1]}{", among others" if len(named) > 3 else ""}')


__all__ = ['corpus_citation_resolver', 'judge_document_citations']
