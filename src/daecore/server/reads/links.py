"""Link reads for agents: walks, the inspection link view, recall's support flags and the save notice.

Each read runs inside one index read snapshot and one canonical store read
snapshot and holds neither afterwards. What a reader may see is decided on
every read: its selected workspaces, the import sources its consent allows,
and the memories consent and holds leave visible. A change that retires either
snapshot while a read ran retires that read.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from typing import Any

from daecore.request_deadline import ReadBudgetExceeded, read_budget
from daecore.server.notices import tool_notice
from daecore.server.reads.continuations import ContinuationCache
from daecore.server.reads.link_graph import IndexGraph, restore_position
from daecore.server.reads.link_walks import (
    SnapshotRetired,
    Step,
    WalkPage,
    WalkRequest,
    read_instant,
    walk_page,
)
from daecore.server.reads.pagination import PageError, decode_cursor, digest, encode_cursor

INSPECTION_LINKS = 32
INSPECTION_CHARS = 8_000
INSPECTION_EXAMINED = 512
INSPECTION_CURSOR = 'inspect_links'
# What the inspection view lists around an item: its own links both ways. The
# co-citation shortcut, structure and correction history are walks' business.
_LISTED = ('cites_out', 'links_out', 'passage_links_out', 'cites_in', 'links_in')
_ROW_DETAIL = ('owner', 'note_id', 'status', 'moved_to', 'path', 'form', 'written', 'match', 'path_case_fallback', 'reason',
               'outside', 'names_pending')


class LinkReadError(RuntimeError):
    """A link read cannot be served as asked; ``code`` is stable."""

    def __init__(self, code: str, message: str, *, retryable: bool = False, field: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.field = field


@dataclass(frozen=True, slots=True)
class LinkAccess:
    """What one reader may see.

    ``workspaces`` are the selected workspaces, empty when the request's
    workspace did not resolve; ``scopes`` add the import sources consent
    allows, whose mirrored note files are documents too; ``roots`` holds every
    registered workspace's root, for resolving written links; ``consent`` is
    the snapshot imported memory's visibility follows. ``epoch`` binds the
    resulting access and resolver roots, not sync or availability bookkeeping.
    """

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
        """Whether the reader may see a memory the store returned. Held and
        erased memories never come back from the store at all."""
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
    """The access of the reader a request describes, and its notices: a
    request whose workspace does not resolve sees no workspace's documents, and
    is told so, while memory stays walkable. Raises ValueError for a workspace
    name that does not exist."""
    from daecore.memory.consent import consent_state
    from daecore.server.notices import tool_notice
    from daecore.server.scoping import (
        WorkspaceRegistryUnavailable,
        require_registry,
        resolve_workspace_selection,
    )
    from daecore.workspace.scope import CORPUS_UNRESOLVED_CODE

    try:
        selection = resolve_workspace_selection(workspaces, cwd=cwd)
        registry = require_registry()
    except WorkspaceRegistryUnavailable as exc:
        # An unreadable registry needs the operator, so retrying alone cannot help.
        raise LinkReadError(exc.code, str(exc)) from exc
    notices = []
    if selection.state == 'unresolved':
        notices.append(tool_notice(
            CORPUS_UNRESOLVED_CODE, reason=selection.reason, display_name=selection.display_name,
        ))
    return link_access(selection.workspace_ids, registry, consent_state()), notices


def index_generation(searcher) -> str:
    """The index generation a searcher serves; a new one retires cursors."""
    return digest([searcher.resolved_db_path, searcher.generation])


class _SnapshotStore:
    """A canonical store read snapshot, as the graph and citation lookups read it.

    Links are read from a memory's own text, notes and citations, so these reads leave out what it replaced and
    the dates it inherited: a link read costs the same however many corrections name the memory.
    """

    def __init__(self, reader) -> None:
        self.database = reader

    def get(self, record_id: str):
        return self.database.get_record(record_id, correction_facts=False)

    def observe(self, record_id: str):
        return self.database.observe_record(record_id, correction_facts=False)

class _NoMemory:
    """An installation that has provisioned no memory store yet: nothing cites
    and nothing is cited, while its documents still link."""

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
def link_snapshot(searcher, store, access: LinkAccess) -> Iterator[tuple[Any, _SnapshotStore | _NoMemory]]:
    """One index snapshot and one store snapshot, yielded as the index
    connection and the store; ``store`` is None where no memory store was
    provisioned yet. A change that retires either snapshot while the read ran
    raises :class:`SnapshotRetired` once both are closed."""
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
                        yield searcher.conn, _SnapshotStore(reader)
    except (MemoryQueryChanged, RetrievalStateChanged) as exc:
        raise SnapshotRetired(str(exc)) from exc


def _graph(conn, snapshot: _SnapshotStore, request: WalkRequest, access: LinkAccess) -> IndexGraph:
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
            yield _graph(conn, snapshot, request, observed)

    return walk_page(
        request, cursor=cursor, open_graph=open_graph, epoch=lambda: observed.epoch,
        generation=index_generation(searcher), cache=cache, validate_page=validate_page, measure_page=measure_page,
    )


# -- inspect: the links around one item ---------------------------------------


@read_budget()
def inspect_links(reference: str, *, cursor: str | None, searcher, store, access: LinkAccess) -> dict[str, Any]:
    """One page of every link around one item, followed by a walk or not.

    Outgoing links come in text order and incoming ones in source order, each
    with its type, direction, the item at its other end, and what it says: a
    citation's owner, status and where its file probably moved; a written
    link's form, written text and match; and, for a link that does not
    resolve, the reason. Pages hold at most 32 links and 8,000 JSON characters.
    An oversized written-text preview is shortened and carries
    ``written_truncated`` and its original ``written_length``.
    A cursor binds the item, the reader's access and the index generation. An
    id is resolved as inspection resolves it; one that names nothing raises the
    evidence identity error inspection raises.
    """
    try:
        page = decode_cursor(cursor, kind=INSPECTION_CURSOR, frozen_time=True)
    except PageError as exc:
        raise LinkReadError(exc.code, str(exc), field=exc.field) from exc
    start = (int(page['after'][0]), json.loads(page['after'][1])) if page is not None else (0, None)
    for attempt in range(2):
        try:
            with link_snapshot(searcher, store, access) as (conn, snapshot):
                request = WalkRequest(reference, workspaces=access.workspaces)
                observed = access.at_snapshot(snapshot)
                state = digest([observed.epoch, index_generation(searcher)])
                if page is not None and page['state'] != state:
                    raise LinkReadError('cursor_stale', 'workspace access, consent or the index changed; restart without a cursor')
                graph = _graph(conn, snapshot, request, observed)
                # Retired memory is a visible root as well.
                exact = graph.resolve_reference(reference, memory_available=store is not None, current=False)
                request_key = digest(['inspect_links', exact, list(access.workspaces)])
                if page is not None and page['request'] != request_key:
                    raise LinkReadError(
                        'invalid_cursor', 'the cursor belongs to another item or workspaces; restart without it',
                    )
                item, kind = graph.root(exact)
                rows, after = _link_rows(graph, item, kind, *start)
                shown = graph.describe(item, kind)
            break
        except SnapshotRetired:
            if attempt:
                raise LinkReadError(
                    'retrieval_changed', 'the index kept changing while the links were read; retry', retryable=True,
                ) from None
        except ReadBudgetExceeded:
            raise LinkReadError('read_incomplete', 'the read deadline was reached; retry this page', retryable=True) from None
    continuation = None
    if after is not None:
        continuation = encode_cursor(
            request_key, state, [str(after[0]), json.dumps(after[1])], kind=INSPECTION_CURSOR,
            now=page['now'] if page is not None else read_instant(),
        )
    return {'of': shown, 'items': rows, 'continuation': continuation,
            **({'notices': [tool_notice('files_unchecked')]} if any(row.get('names_pending') for row in rows) else {})}


def _link_rows(graph: IndexGraph, item: str, kind: str, index: int, resume: Any):
    """The next rows from ``index`` and ``resume``, and where the page after
    them starts (None when every link was listed)."""
    phases = [phase for phase in graph.phases(item, kind) if phase in _LISTED]
    rows: list[dict[str, Any]] = []
    chars, examined = 2, 0  # The items array's brackets count too.
    resume = restore_position(resume) if index < len(phases) else None
    while index < len(phases):
        room = min(INSPECTION_EXAMINED - examined, INSPECTION_LINKS - len(rows))
        if room <= 0:
            return rows, (index, resume)
        expanded = graph.expand(item, kind, phases[index], resume, examine=room)
        if not expanded.steps and not expanded.examined and expanded.resume == resume and resume is not None:
            raise RuntimeError(f'the link view made no progress listing {item}')
        examined += expanded.examined
        for step in expanded.steps:
            if step.link is not None:
                link = step.link
                row = _row(item, step)
                repair = graph.repair_for(link)
                if repair is not None:
                    row['repair'] = repair
                row = _bounded_row(row)
                size = len(json.dumps(row, ensure_ascii=False)) + (2 if rows else 0)
                if rows and (len(rows) >= INSPECTION_LINKS or chars + size > INSPECTION_CHARS):
                    return rows, (index, resume)
                rows.append(row)
                chars += size
            resume = step.position
        resume = expanded.resume
        if resume is None:
            index += 1
    return rows, None


def _bounded_row(row: dict[str, Any]) -> dict[str, Any]:
    """Keep a link's identity and verdict; only its written preview may shrink."""
    budget = INSPECTION_CHARS - 2
    if len(json.dumps(row, ensure_ascii=False)) <= budget:
        return row
    written = row.get('written')
    if written is not None:
        row.update(written='', written_truncated=True, written_length=len(written))
    remaining = budget - len(json.dumps(row, ensure_ascii=False))
    if written is None or remaining < 0:
        raise LinkReadError('link_too_large', 'link metadata exceeds the inspection page budget')
    # JSON escaping can cost more than one character per source character.
    low, high = 0, min(len(written), remaining)
    while low < high:
        middle = (low + high + 1) // 2
        if len(json.dumps(written[:middle], ensure_ascii=False)) - 2 <= remaining:
            low = middle
        else:
            high = middle - 1
    row['written'] = written[:low]
    return row


def _row(item: str, step: Step) -> dict[str, Any]:
    link = step.link
    outgoing = step.side_from(item) == 'out'
    row: dict[str, Any] = {'kind': link.kind, 'direction': step.side_from(item), 'item': step.followed_item(item) or None}
    for key in _ROW_DETAIL:
        value = link.detail.get(key)
        if value is not None:
            row[key] = value
    if link.kind == 'cites' and outgoing and link.detail.get('edge'):
        # The citation's own id, so one read prepares its repair.
        row['edge_id'] = link.detail['edge']
    if link.kind == 'cites' and 'status' not in row:
        # A citation of what the reader may not see reads as nothing more.
        row['status'] = 'unresolved'
        row['reason'] = 'not available here'
    if step.skipped == 'pending':
        row['pending'] = True
    return row


# -- recall: support flags and the links hint ---------------------------------


@read_budget()
def recall_support(
    references: Sequence[str], *, searcher, get_store: Callable[[], Any], access: LinkAccess,
    expected_revisions: Mapping[str, str] | None = None, names=None,
) -> tuple[dict[str, dict], dict[str, dict[str, str]]]:
    """Support flags for returned memories, and the connections each returned item has.

    A memory is flagged by the worst of its citations the reader may see:
    ``gone`` when cited text, its file or the cited memory is gone, ``changed``
    when other text in the cited scope changed, and ``moved`` when the cited
    file probably moved and no agent has confirmed it. Document citations are
    read from the status cache alone, never judged afresh, so a memory whose
    projection is still pending carries no document-citation flag. Names
    use current installation-wide scan evidence, independent of the selected
    document scopes and of projection status.

    Connections name citations and written links an agent can investigate, by type and
    direction (``out``, ``in`` or ``both``): a memory ``cites`` when one of its
    citations names evidence the reader still holds, even if retired, is cited by a current
    memory the reader may see through a citation a walk would follow (judged on the first
    page of citations into it), and ``points_to`` or ``mentions`` when its current text writes a
    link to a path, heading or name. A passage's connections are its file's:
    that file writes a resolvable link. Citation targets the reader may not
    see or that no longer resolve are left out. Written links use the same
    resolver as navigation.
    A few batched reads serve every item; nothing changes what recall ranks.
    """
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


# -- remember: the uncited-files notice ----------------------------------------


def read_support(references: Sequence[str], revisions: Mapping[str, str], *, workspaces, cwd, names=None,
                 ) -> tuple[dict[str, dict], dict[str, dict[str, str]]] | None:
    """Support flags and connections for returned items, as ``recall_support`` reads them, under the
    request's workspace access: checked again once read, and read again when the snapshot retired because
    memory or the index changed. ``revisions`` are the memory revisions the reply shows. None when they
    could not be read, which the reply names with `link_support_unavailable`."""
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


def uncited_files(record, *, workspace_id: str, searcher: Callable[[], Any]) -> tuple[str, ...]:
    """The files of its workspace that a memory citing nothing names: each
    link or path in its body that resolves to an indexed file or heading
    there, by the file's path, in the order first written. The index is read,
    through ``searcher`` (None while no index can be read), only for a body
    that writes links."""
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
    'INSPECTION_CHARS',
    'INSPECTION_LINKS',
    'LinkAccess',
    'LinkReadError',
    'explore_page',
    'index_generation',
    'inspect_links',
    'link_access',
    'link_snapshot',
    'optional_support_index',
    'read_support',
    'reader_access',
    'recall_support',
    'uncited_files',
]
