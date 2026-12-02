"""Read-only document resolution shared by the mutating tools.

A mutation that cites a source passage or an indexed document must prove it is
currently served without starting an index build, and place the cited words in
the document they live in. The resolver reads the already-published generation
through the searcher's snapshot. An id that nothing served carries is not
found, as every tool reports it, and a reference matching several items is its
own refusal. A generation that cannot be read is a retryable lookup failure
rather than a missing passage, because a caller told the passage is gone would
drop a citation the index could have resolved a moment later. An unreadable
workspace registry is the operator's to repair.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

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
_CITABLE_KINDS = (EvidenceKind.CORPUS, EvidenceKind.DOCUMENT)


def text_names(text: str | None, inputs: Sequence[CitationInput]):
    """The names the code-name watch reads from ``text``, when a citation names a path that may be a watched
    file. Read before the write, so the extraction never runs under its lock."""
    if text is None or not any(item.target_path is not None for item in inputs):
        return None
    from daecore.name_presence import NameMatcher
    from daecore.named_references import extract_names

    return NameMatcher(extract_names(text))


def corpus_citation_resolver(
    inputs: Sequence[CitationInput], *, home: str | None = None, names=None, watched: dict[str, str] | None = None,
) -> Callable[[str | tuple[str, str]], dict | WatchedFile | None]:
    """Lazily read a write's corpus and document targets together, before its durable commit.

    Creating the resolver does no IO: a stale write token can refuse first.
    The first lookup completes and verifies one snapshot, then all citations
    in this write share its bounded results. Never retain it across writes.
    ``home`` is the request's own workspace, where a relative path is read.
    ``names`` are the names the memory's text writes (``text_names``), which
    decide whether a file no index holds is watched. ``watched`` receives each
    such path the text names, with what the last scans saw of it, for the
    write's reply: each lookup replaces what an earlier one in the same call
    put there, so a correction's commit, not its pre-check, decides.
    """
    references = tuple(dict.fromkeys(
        ('path', item.target_path) if item.target_path is not None else item.target_id for item in inputs
        if item.target_path is not None or parse_lookup(item.target_id).kind in _CITABLE_KINDS))
    resolved = None

    def resolve(ref: str | tuple[str, str]) -> dict | None:
        nonlocal resolved
        if ref not in references:
            raise CitationError('citation_lookup_failed', 'citation target was not included in this write\'s lookup batch')
        if resolved is None:
            resolved = _resolve_corpus_targets(references, home, names)
            if watched is not None:
                watched.clear()
                watched.update((ref[1], found.state) for ref, found in resolved.items()
                               if isinstance(found, WatchedFile) and found.named)
        # An id nothing citable carries refuses when its own citation is checked.
        if isinstance(found := resolved[ref], CitationError):
            raise found
        return found

    return resolve


def judge_document_citations(entries: Sequence[dict]) -> list[str | None]:
    """Each stored document citation's status, judged in one published index snapshot.

    A carried citation keeps its original binding, so it is judged rather than
    resolved again, as the index's writers judge it: across every workspace it
    holds, with the registered roots deciding which workspace owns a path. A
    generation that cannot be read is a retryable failure, as for a lookup:
    dropping the citations instead would lose evidence the index may still hold.
    An unusable generation is an index fault instead, refused like any other call,
    and an unreadable workspace registry is the operator's to repair.
    """
    from daecore.memory.citation_upkeep import judge_document_entries, workspace_roots
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.server.scoping import WorkspaceRegistryUnavailable, require_registry

    for _attempt in range(2):
        try:
            searcher = get_context().searcher(allow_build=False)
            if searcher is None:
                raise CitationError('citation_lookup_failed',
                                    'no serving source index is available; retry when the index is ready',
                                    retryable=True)
            roots = workspace_roots(require_registry(), store=get_context().memory_store(prepare=False))
            with searcher.read_snapshot(include_memory=False, include_vectors=False):
                return judge_document_entries(searcher.conn, entries, roots=roots)
        except RetrievalStateChanged:
            continue
        except (CitationError, SchemaMismatchError, EmbedderMismatchError):
            raise  # An unusable index refuses with the index-fault answer, not a retry.
        except WorkspaceRegistryUnavailable as exc:
            raise CitationError(exc.code, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - an unreadable generation is not a stale citation
            raise CitationError(
                'citation_lookup_failed',
                'citations could not be judged because the source index could not be read; retry',
                retryable=True,
            ) from exc
    raise CitationError(
        'citation_lookup_failed', 'the source index changed while citations were judged; retry', retryable=True,
    )


def _document_target(stored, *, target_id: str, content: str, passage=None, entry=None) -> dict:
    return {
        'id': target_id, 'content': content, 'scope': stored.workspace_id, 'path': stored.source_path,
        'outline': stored.outline(), 'input_digest': stored.input_sha256, 'passage': passage, 'entry': entry,
    }


def _missing_document() -> CitationError:
    return CitationError(
        'citation_lookup_failed',
        'the source index lacks the document or the place of a current passage; rebuild the index',
        retryable=True,
    )


def _passage_targets(conn, rows, read_file) -> dict[str, dict]:
    """Current passages placed in their files: a text file's passage by the document range its stored source map
    gives, quoted only on its own runs; a records file is cited whole."""
    from daecore.documents.identity import document_id
    from daecore.documents.locators import mapped_place
    from daecore.storage.index.payloads import hydrate_text_rows

    targets = {}
    for row in hydrate_text_rows(conn, rows) if rows else ():
        stored = read_file(document_id(row['workspace_id'], row['source_path']))
        if stored is None:
            raise _missing_document()
        target = _document_target(stored, target_id=row['id'], content=row['content'])
        if target['outline'] is not None:
            place = mapped_place(target['outline'], row['source_map'])
            if place is None:
                raise _missing_document()
            target['runs'] = place.own
            target['passage'] = place.span
        targets[row['id']] = target
    return targets


def _document_handle_target(conn, canonical: str, read_file, *, membership: str, workspaces: tuple) -> dict | None:
    """A served workspace file or heading, by its ``doc_`` handle."""
    row = conn.execute(
        'SELECT document_id, ordinal FROM document_outline WHERE id = ?', (canonical,),
    ).fetchone()
    doc_id, entry = (str(row[0]), int(row[1])) if row is not None else (canonical, 0)
    # Mirrored note files are cited through their memory records, whose
    # consent governs them; a live workspace file is cited directly.
    served = conn.execute(
        "SELECT 1 FROM documents WHERE id = ? AND origin = 'corpus' AND corpus_state = 'live' "
        f'AND {membership}', (doc_id, *workspaces),
    ).fetchone()
    if served is None:
        return None
    stored = read_file(doc_id)
    if stored is None:
        return None
    return _document_target(stored, target_id=canonical, content='', entry=entry)


def _paths_named(conn, paths, workspaces, home: str | None, names) -> dict[tuple, str | WatchedFile | CitationError]:
    """The indexed document or heading id each ``('path', spec)`` names, read as a link root is, or the
    workspace file it names when no index holds one.

    An absolute path may name a file in any of ``workspaces``. A relative one
    is read in ``home``, the request's own workspace, so a name every
    workspace holds, such as README.md, means the caller's, and a home that
    stopped serving finds nothing; a request outside every workspace reads it
    in all of them.
    """
    from daecore.documents.resolution import DocumentPathError, document_at_path
    from daecore.server.scoping import require_registry
    from daecore.storage.index.link_view import IndexLinkView
    from daecore.storage.index.name_inventory import ScannedFiles

    roots = {entry.workspace_id: entry.root_path for entry in require_registry().workspaces if entry.root_path}
    view = IndexLinkView(conn, workspaces, roots=roots)
    scanned = ScannedFiles(conn)
    relative_to = workspaces if home is None else (home,) if home in workspaces else ()
    named: dict[tuple, str | WatchedFile | CitationError] = {}
    for key in paths:
        try:
            named[key] = document_at_path(view, key[1], relative_to)
        except DocumentPathError as exc:
            named[key] = (_watched_file(view, scanned, key[1], relative_to, roots, names)
                          if exc.code == 'not_indexed' else CitationError(exc.code, str(exc)))
    return named


def _watched_file(view, scanned, spec: str, relative_to, roots, names) -> WatchedFile | CitationError:
    """The workspace file ``spec`` names when no index holds it, judged as the code-name watch judges it.

    The watch matches the names a memory's text writes against each scanned
    file's path under its workspace root, in its case. So each workspace's copy
    is named or not on its own, and only the named copies' scans decide the
    state, each asked for the path exactly as written: a misspelled path reads
    `not_seen`.
    """
    import posixpath

    from daecore.file_read import lexical_path

    path, _, anchor = spec.partition('#')
    if anchor:
        return CitationError('not_indexed', f'{spec} names a heading, but no index holds the file')
    if names is None:
        return CitationError('not_indexed', f'{spec} is no indexed document')
    path = posixpath.normpath(path.replace('\\', '/'))
    absolute = path.startswith('/') or len(path) >= 3 and path[1:3] == ':/'
    found = [view.locate(None, path)] if absolute else [view.locate(workspace, path) for workspace in relative_to]
    held = [(workspace, relative) for workspace, relative in filter(None, found)
            if relative != './' and workspace in roots]
    if not held:
        return CitationError('not_indexed', f'{spec} is in no enabled workspace')
    seen = [scanned.seen(workspace, relative) for workspace, relative in held
            if names.in_file((lexical_path(roots[workspace]) / relative).as_posix())]
    state = 'present' if True in seen else 'unknown' if None in seen else 'not_seen'
    return WatchedFile(bool(seen), state)


def watched_files(inputs: Sequence[CitationInput], states: dict[str, str]) -> list[dict[str, str]]:
    """Each citation entry the write took as a watched file, where the request wrote it, with what the last
    scan saw of it: positions and states only, never the path text."""
    return [{'entry': item.entry, 'state': states[item.target_path]}
            for item in inputs if item.target_path is not None and item.target_path in states]


def _resolve_corpus_targets(references: tuple, home: str | None, names) -> dict:
    """Resolve one complete list; a retired snapshot retries the whole list.

    Each reference, an id or a ``('path', spec)``, maps to its target, to the
    refusal for one nothing citable carries, or to None when it matched but
    its occurrence was gone when read. Paths read the same snapshot.
    """
    from functools import cache

    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.server.scoping import WorkspaceRegistryUnavailable, resolve_workspace_selection
    from daecore.storage.index.document_reads import read_document_by_id

    for _attempt in range(2):
        try:
            workspaces = resolve_workspace_selection('all').workspace_ids
            if not workspaces:
                return {ref: CitationError('not_found', 'no workspace serves sources, so nothing matches '
                                           + (ref[1] if isinstance(ref, tuple) else ref))
                        for ref in references}
            membership = f"workspace_id IN ({','.join('?' for _ in workspaces)})"
            searcher = get_context().searcher(allow_build=False)
            if searcher is None:
                raise CitationError('citation_lookup_failed',
                                    'no serving source index is available; retry when the index is ready',
                                    retryable=True)
            with searcher.read_snapshot(include_memory=False, include_vectors=False):
                conn = searcher.conn

                @cache
                def read_file(doc_id, connection=conn):
                    return read_document_by_id(connection, doc_id, include_text=True, include_navigation=False)

                canonical_by_ref, refused, rows, handles = {}, {}, {}, {}
                paths = _paths_named(conn, [ref for ref in references if isinstance(ref, tuple)], workspaces, home,
                                     names)
                for ref in references:
                    if isinstance(ref, tuple):
                        if not isinstance(paths[ref], str):
                            # A refusal, or a file no index holds, which is watched rather than read.
                            refused[ref] = paths[ref]
                            continue
                        ref_id = paths[ref]
                    else:
                        ref_id = ref
                    try:
                        canonical = _reference.resolve_evidence_reference(ref_id, index_conn=conn, selections={
                            EvidenceKind.CORPUS: (
                                f'SELECT id FROM chunks WHERE {_CURRENT_OCCURRENCE} AND {membership}', workspaces,
                            ),
                            EvidenceKind.DOCUMENT: (
                                "SELECT id FROM documents WHERE origin='corpus' AND corpus_state='live' "
                                f'AND {membership}', workspaces,
                            ),
                        })
                    except AmbiguousEvidenceReference as exc:
                        # Refused when its own citation is checked, so the refusal names that citation.
                        refused[ref] = CitationError(
                            exc.code, f'{ref} names several sources ({", ".join(exc.matches)}); cite one exact id',
                        )
                        continue
                    except EvidenceIdentityError as exc:
                        refused[ref] = CitationError(exc.code, str(exc))
                        continue
                    canonical_by_ref[ref] = canonical
                    if parse_lookup(canonical).kind is EvidenceKind.DOCUMENT:
                        if canonical not in handles:
                            handles[canonical] = _document_handle_target(
                                conn, canonical, read_file, membership=membership, workspaces=workspaces,
                            )
                    elif canonical not in rows:
                        rows[canonical] = conn.execute(
                            f'SELECT rowid, * FROM chunks WHERE id = ? AND {_CURRENT_OCCURRENCE} '
                            f'AND {membership} LIMIT 1', (canonical, *workspaces),
                        ).fetchone()
                # Missing or withdrawn occurrences require no payload access.
                targets = _passage_targets(conn, [row for row in rows.values() if row is not None], read_file)
                targets.update((key, value) for key, value in handles.items() if value is not None)
                result = {**refused, **{ref: targets.get(canonical) for ref, canonical in canonical_by_ref.items()}}
                if resolve_workspace_selection('all').workspace_ids != workspaces:
                    continue
            return result
        except RetrievalStateChanged:
            continue
        except (CitationError, SchemaMismatchError, EmbedderMismatchError):
            raise  # An unusable index refuses with the index-fault answer, not a retry.
        except WorkspaceRegistryUnavailable as exc:
            raise CitationError(exc.code, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - an unreadable generation is not a missing passage
            raise CitationError(
                'citation_lookup_failed',
                'citations could not be looked up because the source index could not be read; retry',
                retryable=True,
            ) from exc
    raise CitationError(
        'citation_lookup_failed',
        'citations could not be looked up because the source index or workspace access changed during the lookup; retry',
        retryable=True,
    )


__all__ = ['corpus_citation_resolver', 'judge_document_citations', 'text_names', 'watched_files']
