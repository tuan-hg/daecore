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
from dataclasses import dataclass
from typing import Any

from daecore.request_deadline import ReadBudgetExceeded, read_budget
from daecore.server.notices import tool_notice
from daecore.server.reads.link_graph import IndexGraph, restore_position
from daecore.server.reads.link_walks import (
    ContinuationCache,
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
_LISTED = ('cites_out', 'reasons_out', 'links_out', 'passage_links_out', 'cites_in', 'links_in')
_ROW_DETAIL = ('owner', 'status', 'moved_to', 'path', 'form', 'written', 'match', 'path_case_fallback', 'reason', 'outside', 'names_pending')


class LinkReadError(RuntimeError):
    """A link read cannot be served as asked; ``code`` is stable."""

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable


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

    def admit(self, record) -> bool:
        """Whether the reader may see a memory the store returned. Held and
        erased memories never come back from the store at all."""
        from daecore.memory.policy import record_is_consented

        return record_is_consented(record, dict(self.consent))


def link_access(workspace_ids: Sequence[str], registry, consent: Mapping[str, Any]) -> LinkAccess:
    """The access of a reader of ``workspace_ids`` under this registry and consent."""
    from daecore.memory.policy import consented_source_ids

    workspaces = tuple(workspace_ids)
    roots = {entry.workspace_id: entry.root_path for entry in registry.workspaces if entry.root_path}
    sources = tuple(sorted(consented_source_ids(dict(consent))))
    return LinkAccess(
        workspaces=workspaces,
        scopes=(*workspaces, *sources),
        roots=roots,
        consent=consent,
        epoch=digest([roots, list(workspaces), list(sources)]),
    )


def support_view(conn, workspaces, policy):
    """Cached citation judgments for an already admitted index and policy snapshot."""
    if conn is None:
        return None
    from daecore.memory.policy import consented_source_ids
    from daecore.storage.index.citation_reading import IndexCitationView

    roots = {entry['workspace_id']: entry['root_path'] for entry in
             (policy.get('registry') or {}).get('workspaces', ()) if entry.get('root_path')}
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
        load_registry_or_none,
        resolve_workspace_selection,
    )
    from daecore.workspace.scope import CORPUS_UNRESOLVED_CODE

    try:
        selection = resolve_workspace_selection(workspaces, cwd=cwd)
    except WorkspaceRegistryUnavailable as exc:
        raise LinkReadError('links_unavailable', str(exc), retryable=True) from exc
    registry = load_registry_or_none()
    if registry is None:
        raise LinkReadError('links_unavailable', 'the workspace registry could not be read', retryable=True)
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
    """A canonical store read snapshot, as the graph and citation lookups read it."""

    def __init__(self, reader) -> None:
        self.database = reader

    def get(self, record_id: str):
        return self.database.get_record(record_id)

    def observe(self, record_id: str):
        return self.database.observe_record(record_id)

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

    def reason_citation_candidates(self, holder_id: str, **_page):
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


def _graph(conn, snapshot: _SnapshotStore, request: WalkRequest, access: LinkAccess, *, reason_history=True) -> IndexGraph:
    from daecore.memory.policy import indexed_memory_selection

    return IndexGraph(
        conn=conn, store=snapshot, request=request, roots=access.roots, scopes=access.scopes, consent=access.consent,
        memory_selection=(('SELECT NULL AS id WHERE 0', ()) if isinstance(snapshot, _NoMemory) else
                          indexed_memory_selection(dict(access.consent), current=True)),
        memory_available=not isinstance(snapshot, _NoMemory),
        reason_history=reason_history,
    )


# -- explore_link ------------------------------------------------------------


def explore_page(
    request: WalkRequest, *, cursor: str | None, searcher, store, access: LinkAccess, cache: ContinuationCache,
    validate_page: Callable[[WalkPage], None] | None = None,
    measure_page: Callable[[WalkPage], int] | None = None,
) -> WalkPage:
    """One page of a walk, each page read in its own pair of snapshots."""

    @contextmanager
    def open_graph():
        with link_snapshot(searcher, store, access) as (conn, snapshot):
            yield _graph(conn, snapshot, request, access)

    return walk_page(
        request, cursor=cursor, open_graph=open_graph, epoch=access.epoch,
        generation=index_generation(searcher), cache=cache, validate_page=validate_page, measure_page=measure_page,
    )


# -- inspect: the links around one item ---------------------------------------


@read_budget()
def inspect_links(reference: str, *, cursor: str | None, searcher, store, access: LinkAccess,
                  history: bool = False) -> dict[str, Any]:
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
    state = digest([access.epoch, index_generation(searcher)])
    try:
        page = decode_cursor(cursor, kind=INSPECTION_CURSOR, frozen_time=True)
    except PageError as exc:
        raise LinkReadError(exc.code, str(exc)) from exc
    if page is not None and page['state'] != state:
        raise LinkReadError(
            'cursor_stale', 'workspace access, consent or the index changed; restart without a cursor',
        )
    start = (int(page['after'][0]), json.loads(page['after'][1])) if page is not None else (0, None)
    for attempt in range(2):
        try:
            with link_snapshot(searcher, store, access) as (conn, snapshot):
                request = WalkRequest(reference, workspaces=access.workspaces)
                graph = _graph(conn, snapshot, request, access, reason_history=history)
                # Retired memory is a visible root as well.
                exact = graph.resolve_reference(reference, memory_available=store is not None, current=False)
                request_key = digest(['inspect_links', exact, list(access.workspaces), history])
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
            **({'notices': [tool_notice('names_unchecked')]} if any(row.get('names_pending') for row in rows) else {})}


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
    expected_revisions: Mapping[str, str] | None = None,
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
    from functools import cache

    from daecore.memory.citation_lookup import reason_citation_page
    from daecore.memory.citation_upkeep import read_citation
    from daecore.memory.records.citations import record_citations
    from daecore.memory.support import memory_support
    from daecore.server.reads.browse_links import (
        LinkFilterRead,
        cited_memories,
        incoming_written_kinds,
    )
    from daecore.storage.index.citation_reading import IndexCitationView

    memories = [reference for reference in references if reference.startswith(('mem_', 'imp_'))]
    passages = [reference for reference in references if reference.startswith('corp_')]
    flags: dict[str, dict] = {}
    connections: dict[str, dict[str, str]] = {}

    def connect(reference: str, kind: str, direction: str) -> None:
        held = connections.setdefault(reference, {})
        held[kind] = direction if held.get(kind) in (None, direction) else 'both'

    with link_snapshot(searcher, get_store() if memories else None, access) as (conn, snapshot):
        # Several selected memories may cite the same memory. Decode each
        # canonical identity once, within the same read snapshot.
        observation_for = cache(snapshot.observe)

        def record_for(identity):
            observation = observation_for(identity)
            return observation.record if observation is not None else None
        view = IndexCitationView(conn, access.scopes, roots=access.roots)
        records = []
        for memory_id in memories:
            record = record_for(memory_id)
            if record is None or not access.admit(record):
                flags[memory_id] = {'status': 'unavailable'}
                continue
            if (expected_revisions is not None and observation_for(memory_id).memory_revision !=
                    expected_revisions.get(memory_id)):
                flags[memory_id] = {'status': 'unavailable'}
                continue
            records.append(record)
        view.prefetch(entry for record in records for _owner, entry in record_citations(record))

        def citations_for(record):
            yield from (entry for _owner, entry in record_citations(record))
            after = None
            while True:
                rows, after, _examined = reason_citation_page(
                    snapshot, record.id, consent=access.consent, history=True, after=after, examine=32,
                )
                yield from (row.entry for row in rows)
                if after is None:
                    break

        for record in records:
            memory_id = record.id
            # Recall carries no name-change signal; browse, inspect and health show it for upkeep.
            repair = memory_support(observation_for(memory_id), view, record_for, access.admit)
            if repair is not None:
                flags[memory_id] = repair
            if any(read_citation(entry, view, record_for, access.admit, need_target=True).followable
                   for entry in citations_for(record)):
                connect(memory_id, 'cites', 'out')
        written = LinkFilterRead(conn, None if isinstance(snapshot, _NoMemory) else snapshot.database,
                                 filters={'kind': 'any', 'direction': 'out'}, consent=access.consent,
                                 workspaces=access.workspaces, scopes=access.scopes, roots=access.roots)
        if records:
            # The index names memories a current citation targets; as for outgoing
            # citations, a walk must also be able to follow one of them.
            for memory_id in sorted(cited_memories(conn, [record.id for record in records], consent=access.consent)):
                if _followable_citation_into(memory_id, conn, snapshot, access, record_for, written.documents):
                    connect(memory_id, 'cites', 'in')
            written.prefetch([record.id for record in records])
            for record in records:
                if kind := written.written_kind(record, out=True, into=False):
                    connect(record.id, kind, 'out')
            for memory_id, kinds in incoming_written_kinds(conn, [record.id for record in records], consent=access.consent).items():
                for kind in sorted(kinds):
                    connect(memory_id, kind, 'in')
        for passage, kind in _passages_linking(conn, passages, written.documents).items():
            connect(passage, kind, 'out')
    return flags, {reference: connections[reference] for reference in references if reference in connections}


# Citations into one recalled memory are judged on one page, the size a walk examines.
_INCOMING_CHECKED = 32


def _followable_citation_into(target: str, conn, snapshot, access: LinkAccess, record_for, documents) -> bool:
    """Whether a walk would follow at least one current citation into ``target``."""
    from daecore.memory.citation_lookup import incoming_citations
    from daecore.memory.citation_upkeep import read_citation
    from daecore.storage.index.citation_reading import IndexCitationView

    found, _after, _examined = incoming_citations(
        snapshot, conn, target, visible_scopes=access.scopes, consent=access.consent, history=False,
        limit=_INCOMING_CHECKED, examine=_INCOMING_CHECKED, documents=documents,
    )
    view = IndexCitationView(conn, access.scopes, roots=access.roots, documents=documents)
    return any(read_citation(citation.entry, view, record_for, access.admit, reading=citation.reading,
                             need_target=True).followable for citation in found)


def _passages_linking(conn, passages: Sequence[str], view) -> dict[str, str]:
    """Resolve each returned file's links once, under the same visibility."""
    from daecore.documents.identity import document_id
    from daecore.documents.resolution import LinkSource
    from daecore.storage.index.document_reads import (
        read_document_link_prefixes,
        read_document_links,
    )

    if not passages:
        return {}
    placeholders = ','.join('?' for _ in passages)
    rows = conn.execute(
        f'SELECT id, workspace_id, source_path FROM chunks WHERE id IN ({placeholders})', tuple(passages),
    ).fetchall()
    documents = {str(row[0]): document_id(str(row[1]), str(row[2])) for row in rows}
    sources = {documents[str(row[0])]: LinkSource(str(row[1]), str(row[2])) for row in rows}
    linking = {}
    size = 16
    prefixes = read_document_link_prefixes(conn, sorted(sources), limit=size)
    for identity, source in sources.items():
        batch = prefixes.pop(identity)
        while batch:
            found = next((link.relationship for link in batch
                          if view.resolve(link, source, classify_unheld=False).resolved), None)
            if found is not None:
                linking[identity] = found
                break
            if len(batch) < size:
                break
            after = batch[-1].start, batch[-1].ordinal
            batch = read_document_links(conn, identity, first=0, last=None, after=after, limit=size)
    return {passage: linking[document] for passage, document in documents.items() if document in linking}


# -- remember: the uncited-files notice ----------------------------------------


def mentions_uncited_files(record, *, workspace_id: str, searcher: Callable[[], Any]) -> bool:
    """Whether a memory that cites nothing names a file of its workspace: a
    link or path in its body that resolves to an indexed file or heading
    there. The index is read, through ``searcher`` (None while no index can
    be read), only for a body that writes links."""
    from daecore.documents.resolution import LinkSource
    from daecore.memory.index_projection import memory_link_owners
    from daecore.server.scoping import load_registry_or_none
    from daecore.storage.index.link_view import IndexLinkView

    if record.citations:
        return False
    links = next((links for owner, _revision, links in memory_link_owners(record) if owner == 'body'), ())
    if not links:
        return False
    served, registry = searcher(), load_registry_or_none()
    if served is None or registry is None:
        return False
    roots = {entry.workspace_id: entry.root_path for entry in registry.workspaces if entry.root_path}
    with served.read_snapshot(workspace_ids=[workspace_id], include_vectors=False):
        view = IndexLinkView(served.conn, [workspace_id], roots=roots)
        return any(view.resolve(link, LinkSource(), classify_unheld=False).resolved for link in links)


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
    'mentions_uncited_files',
    'optional_support_index',
    'reader_access',
    'recall_support',
]
