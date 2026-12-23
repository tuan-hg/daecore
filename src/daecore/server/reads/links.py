"""Link reads for agents: what a reader may see, walks, recall's support flags and the save notice.

Each read runs inside one index snapshot and one store snapshot. A change that retires either retires the read.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from typing import Any

from daecore.memory.citation_lookup import CitationSnapshot
from daecore.request_deadline import ReadBudgetExceeded, read_budget
from daecore.server.reads.continuations import ContinuationCache
from daecore.server.reads.link_graph import IndexGraph
from daecore.server.reads.link_walks import SnapshotRetired, WalkPage, WalkRequest, walk_page
from daecore.server.reads.pagination import digest


class LinkReadError(RuntimeError):
    """A link read cannot be served as asked; ``code`` is stable."""

    def __init__(self, code: str, message: str, *, retryable: bool = False, field: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.field = field


@dataclass(frozen=True, slots=True)
class LinkAccess:
    """What one reader may see. ``workspaces`` is empty when the request's own did not resolve, ``scopes`` add the import
    sources consent allows, and ``epoch`` binds this access and the roots, not sync or availability bookkeeping."""

    workspaces: tuple[str, ...]
    scopes: tuple[str, ...]
    roots: Mapping[str, str]
    consent: Mapping[str, Any]
    epoch: str

    def at_snapshot(self, snapshot):
        if isinstance(snapshot, _NoMemory):
            return self
        projects = snapshot.database.project_view(self.roots.projects.registry)
        return replace(self, roots=projects.roots(), epoch=digest([self.epoch, projects.version]))

    def admit(self, record) -> bool:
        """Whether the reader may see a memory the store returned, which never returns held or erased ones."""
        from daecore.memory.policy import record_is_consented

        return record_is_consented(record, dict(self.consent))


def link_access(workspace_ids: Sequence[str], registry, consent: Mapping[str, Any]) -> LinkAccess:
    """The access of a reader of ``workspace_ids`` under this registry and consent."""
    from daecore.memory.policy import consented_source_ids

    workspaces = tuple(workspace_ids)
    from daecore.memory.citation_upkeep import workspace_roots

    roots = workspace_roots(registry)
    sources = tuple(sorted(consented_source_ids(dict(consent))))
    return LinkAccess(
        workspaces=workspaces,
        scopes=(*workspaces, *sources),
        roots=roots,
        consent=consent,
        epoch=digest([roots, list(workspaces), list(sources)]),
    )


def project_roots(reader, policy):
    """Read link and root visibility from the same observations as the rest of the request."""
    from daecore.workspace.project_links import ProjectView
    from daecore.workspace.registry import load_registry_cached

    registry = policy['project_registry'] if 'project_registry' in policy else load_registry_cached()
    projects = reader.project_view(registry) if reader else ProjectView(registry)
    paths = {entry['workspace_id']: entry['root_path'] for entry in (policy.get('registry') or {}).get('workspaces', ())
             if entry.get('root_path')}
    return projects.roots(paths)


def support_view(conn, workspaces, policy, *, roots):
    """Cached citation judgments for an already admitted index and policy snapshot."""
    if conn is None:
        return None
    from daecore.memory.policy import consented_source_ids
    from daecore.storage.index.citation_reading import IndexCitationView

    scopes = (*workspaces, *consented_source_ids(policy['consent']))
    return IndexCitationView(conn, scopes, roots=roots)


@contextmanager
def optional_support_index():
    """Borrow the existing index for optional support without starting a build."""
    from daecore.server.lifecycle import get_context

    with ExitStack() as readers:
        try:
            index = readers.enter_context(get_context().inspection_index())
        except Exception:  # noqa: BLE001 - canonical evidence remains readable without optional index support
            index = None
        yield index


def reader_access(workspaces, *, cwd) -> tuple[LinkAccess, list[dict]]:
    """The access of the reader a request describes, and its notices. A request whose workspace does not resolve sees
    no documents, and is told so, while memory stays walkable."""
    from daecore.memory.consent import consent_state
    from daecore.server.notices import workspace_notices
    from daecore.server.scoping import (
        WorkspaceRegistryUnavailable,
        require_registry,
        resolve_workspace_selection,
    )

    try:
        selection = resolve_workspace_selection(workspaces, cwd=cwd)
        registry = require_registry()
    except WorkspaceRegistryUnavailable as exc:
        # An unreadable registry needs the operator, so retrying alone cannot help.
        raise LinkReadError(exc.code, str(exc)) from exc
    return link_access(selection.workspace_ids, registry, consent_state()), workspace_notices(selection)


def index_generation(searcher) -> str:
    """The index generation a searcher serves; a new one retires cursors."""
    return digest([searcher.resolved_db_path, searcher.generation])


class _NoMemory:
    """An installation with no memory store yet: nothing cites or is cited, while its documents still link."""

    def __init__(self) -> None:
        self.database = self

    def get(self, record_id: str):
        return None

    def observe(self, record_id: str):
        return None

    def incoming_citation_candidates(self, target_id: str, **_page):
        return []

    def links_revision(self, scopes):
        return 0


@contextmanager
def link_snapshot(searcher, store, access: LinkAccess) -> Iterator[tuple[Any, CitationSnapshot | _NoMemory]]:
    """The index connection and the store, each in one snapshot; ``store`` is None before any memory was written. A
    change that retires either raises :class:`SnapshotRetired` once both are closed."""
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.database import sql_read_budget

    try:
        with searcher.read_snapshot(workspace_ids=access.workspaces or None, include_vectors=False):
            if store is None:
                with sql_read_budget((searcher.conn,)):
                    yield searcher.conn, _NoMemory()
            else:
                with store.database.query_snapshot() as reader:
                    with sql_read_budget((searcher.conn, reader._connection())):
                        reader.attach_query_snapshot(searcher.conn, link_scopes=access.scopes)
                        yield searcher.conn, CitationSnapshot(reader)
    except (MemoryQueryChanged, RetrievalStateChanged) as exc:
        raise SnapshotRetired(str(exc)) from exc


def reader_graph(conn, snapshot: CitationSnapshot, request: WalkRequest, access: LinkAccess) -> IndexGraph:
    """The links ``access`` lets a reader see, inside one pair of snapshots."""
    from daecore.memory.policy import indexed_memory_selection

    return IndexGraph(
        conn=conn, store=snapshot, request=request, roots=access.roots, scopes=access.scopes, consent=access.consent,
        memory_selection=(('SELECT NULL AS id WHERE 0', ()) if isinstance(snapshot, _NoMemory) else
                          indexed_memory_selection(dict(access.consent), current=True)),
        memory_available=not isinstance(snapshot, _NoMemory),
    )


# -- explore_link ------------------------------------------------------------


def explore_page(
    request: WalkRequest, *, cursor: str | None, searcher, store, access: LinkAccess, cache: ContinuationCache,
    validate_page: Callable[[WalkPage], None] | None = None,
    measure_page: Callable[[WalkPage], int] | None = None,
) -> WalkPage:
    """One page of a walk, each page read in its own pair of snapshots."""

    observed = access

    @contextmanager
    def open_graph():
        nonlocal observed
        with link_snapshot(searcher, store, access) as (conn, snapshot):
            observed = access.at_snapshot(snapshot)
            yield reader_graph(conn, snapshot, request, observed)

    return walk_page(
        request, cursor=cursor, open_graph=open_graph, epoch=lambda: observed.epoch,
        generation=index_generation(searcher), cache=cache, validate_page=validate_page, measure_page=measure_page,
    )


# -- recall: support flags and the links hint ---------------------------------


@read_budget()
def recall_support(
    references: Sequence[str], *, searcher, get_store: Callable[[], Any], access: LinkAccess,
    expected_revisions: Mapping[str, str] | None = None, names=None,
) -> tuple[dict[str, dict], dict[str, dict[str, str]]]:
    """Support flags for returned memories and the connections each item has; neither changes the ranking. Document
    citations come from the status cache alone, so a memory whose projection is pending carries no flag for them."""
    from daecore.server.reads.recall_links import RecallHint

    # The store is opened only for a reply that holds a memory.
    holds_memory = any(reference.startswith(('mem_', 'imp_')) for reference in references)
    with link_snapshot(searcher, get_store() if holds_memory else None, access) as (conn, snapshot):
        access = access.at_snapshot(snapshot)
        if names is not None:
            names.update(access.roots.projects.labels)
        hint = RecallHint(conn, snapshot, access, reader=None if isinstance(snapshot, _NoMemory) else snapshot.database)
        hint.read(references, expected_revisions)
    return hint.flags, {reference: hint.connections[reference] for reference in references if reference in hint.connections}


def read_support(references: Sequence[str], revisions: Mapping[str, str], *, workspaces, cwd, names=None,
                 ) -> tuple[dict[str, dict], dict[str, dict[str, str]]] | None:
    """``recall_support`` under the request's own access, which is checked again once read. ``revisions`` are those the
    reply shows. None when nothing could be read, which the reply names with `link_support_unavailable`."""
    import logging

    from daecore import read_posture
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalDataChanged
    from daecore.server.lifecycle import get_context
    from daecore.server.reads.retries import retry_read

    try:
        access, _notices = reader_access(workspaces, cwd=cwd)
        searcher = get_context().searcher(allow_build=False)
        if searcher is None:
            return None

        def check_access():
            if reader_access(workspaces, cwd=cwd)[0].epoch != access.epoch:
                raise LinkReadError('links_unavailable', 'workspace access or consent changed during support lookup')

        def read():
            check_access()
            result = recall_support(references, searcher=searcher, access=access, expected_revisions=revisions, names=names,
                                    get_store=lambda: get_context().memory_store(prepare=False))
            check_access()
            return result

        return retry_read(read, retryable=lambda exc: isinstance(exc, SnapshotRetired)
                          and isinstance(exc.__cause__, (MemoryQueryChanged, RetrievalDataChanged)))
    except (ReadBudgetExceeded, Exception):  # noqa: BLE001 - the reply stands; its notice says what is missing
        if not read_posture.active():
            logging.getLogger(__name__).exception('support flags could not be read')
        return None


# -- remember: the uncited-files notice ----------------------------------------


def uncited_files(record, *, workspace_id: str, searcher: Callable[[], Any]) -> tuple[str, ...]:
    """The indexed files of its workspace that a memory citing nothing names, in the order first written. The index is
    read, through ``searcher``, only for a body that writes links."""
    from daecore.documents.resolution import LinkSource
    from daecore.memory.index_projection import memory_link_owners
    from daecore.server.scoping import load_registry_or_none
    from daecore.storage.index.link_view import IndexLinkView

    if record.citations:
        return ()
    links = next((links for owner, _revision, links in memory_link_owners(record) if owner == 'body'), ())
    if not links:
        return ()
    served, registry = searcher(), load_registry_or_none()
    if served is None or registry is None:
        return ()
    roots = {entry.workspace_id: entry.root_path for entry in registry.workspaces if entry.root_path}
    with served.read_snapshot(workspace_ids=[workspace_id], include_vectors=False):
        view = IndexLinkView(served.conn, [workspace_id], roots=roots)
        found = (view.resolve(link, LinkSource(), classify_unheld=False) for link in links)
        return tuple(dict.fromkeys(resolution.document.path for resolution in found
                                   if resolution.resolved and resolution.document is not None))


__all__ = [
    'LinkAccess',
    'LinkReadError',
    'explore_page',
    'index_generation',
    'link_access',
    'link_snapshot',
    'optional_support_index',
    'read_support',
    'reader_access',
    'reader_graph',
    'recall_support',
    'uncited_files',
]
