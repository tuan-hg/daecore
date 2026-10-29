"""Read-only citation support and the owner-specific information needed to repair it.

These judgments describe indexed support, never the truth of a memory. The
reader supplies its snapshot and visibility; no repair or retargeting happens
as a side effect of reading.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Literal, NotRequired, TypedDict

from daecore.memory.records.citations import (
    citations_revision_for,
    cites_document,
    record_citations,
)
from daecore.memory.records.contracts import ANNOTATIONS_KEY

SUPPORT_PRIORITY = ('gone', 'changed', 'moved')
# Why nothing was read: the memories a forget erases are never shown first.
_ERASURE_OWED = 'a forget is due but not yet applied; Daecore applies it before its next search or save'


class CitationRepair(TypedDict):
    status: Literal['gone', 'changed', 'moved']
    memory_id: str
    memory_revision: str
    edge_id: str
    target_id: str
    owner: str
    tool: Literal['update_citations', 'annotate_memory']
    more: bool
    citations_revision: NotRequired[str]
    annotation_event_id: NotRequired[str]
    annotation_revision: NotRequired[str]
    unchecked: NotRequired[bool]


class CitationUnchecked(TypedDict):
    status: Literal['unavailable']


CitationSupport = CitationRepair | CitationUnchecked


class CitationBacklog(TypedDict):
    needs_rechecking: int
    gone: int
    changed: int
    moved: int
    pending: int
    current: int
    checked: int


class FlaggedMemory(TypedDict):
    """A memory with citations needing rechecking, under its worst state, with that citation's repair."""

    id: str
    status: Literal['gone', 'changed', 'moved']
    content: str
    repair: CitationRepair


def support_state(status: str | None, *, moved: bool = False) -> str:
    """Translate an admitted citation judgment into its upkeep state."""
    if status is None:
        return 'unavailable'
    if status == 'stale':
        return 'gone'
    if status == 'modified':
        return 'changed'
    return 'moved' if moved else 'current'


def citation_state(entry, view, record_for, admit) -> str:
    """The same cached support judgment for recall and passive backlog reads."""
    if cites_document(entry):
        if view is None:
            return 'unavailable'
        reading = view.cached(entry['target_binding'], quote=entry['target_quote'], edge_id=entry['edge_id'])
        if reading is None:
            return 'pending'
        return support_state(reading.status, moved=reading.moved)
    cited = record_for(str(entry['target_id']))
    if cited is None or not admit(cited):
        return 'unavailable'
    if not cited.is_current:
        return 'gone'
    return ('current' if entry['target_binding']['content_revision'] ==
            str(cited.correction_revision_identity) else 'changed')


def citation_repair(observation, owner: str, entry, status: str, *, more: bool = False) -> CitationRepair:
    """Bind the repair to the body or active note that actually owns the edge."""
    record = observation.record
    repair = {
        'status': status, 'memory_id': record.id, 'edge_id': entry['edge_id'],
        'memory_revision': observation.memory_revision,
        'target_id': entry['target_id'], 'owner': owner, 'more': more,
    }
    if owner == 'body':
        repair.update(tool='update_citations', citations_revision=citations_revision_for(record))
    else:
        note = next(note for note in (record.metadata or {}).get(ANNOTATIONS_KEY, ())
                    if note['event_id'] == owner)
        repair.update(tool='annotate_memory', annotation_event_id=owner, annotation_revision=note['revision'])
    return repair


def citation_states(entries, view, record_for, admit) -> list[str]:
    """Judge each retained citation without losing independent known results."""
    entries = tuple(entries)
    documents = [entry for entry in entries if cites_document(entry)]
    if documents and view is not None:
        try:
            view.prefetch(documents)
        except Exception:  # noqa: BLE001 -- preserve independent canonical judgments
            view = None
    states = []
    for entry in entries:
        try:
            state = citation_state(entry, view, record_for, admit)
        except Exception:  # noqa: BLE001 -- one unavailable target cannot hide other known problems
            state = 'unavailable'
        states.append(state)
    return states


def citation_support(observation, view, record_for, admit) -> CitationSupport | None:
    """Known trouble and unavailable judgments, without claiming live verification."""
    found = []
    unavailable = False
    record = observation.record
    entries = record_citations(record)
    states = citation_states([entry for _, entry in entries], view, record_for, admit)
    for (owner, entry), state in zip(entries, states, strict=True):
        unavailable |= state == 'unavailable'
        if state in SUPPORT_PRIORITY:
            found.append((SUPPORT_PRIORITY.index(state), owner, entry, state))
    if not found:
        return {'status': 'unavailable'} if unavailable else None
    _, owner, entry, state = min(found, key=lambda item: item[0])
    repair = citation_repair(observation, owner, entry, state, more=len(found) > 1)
    if unavailable:
        repair['unchecked'] = True
    return repair


def citation_backlog(store_conn, index_conn, *, scopes, roots, consent,
                     flagged: list[FlaggedMemory] | None = None, observe=None) -> CitationBacklog:
    """Current visible bodies and notes, in bounded pages under held snapshots.

    ``flagged``, when given, receives each memory holding a citation that
    needs rechecking, once, with the worst state among its citations and the
    repair that citation needs. ``observe`` reads a memory and its edit token
    in the same snapshot; a memory it withholds is counted but not flagged.
    """
    from daecore.memory.policy import canonical_selection_sql, record_is_consented
    from daecore.memory.records.schema import MemoryRecord
    from daecore.storage.index.citation_reading import IndexCitationView

    eligible, params = canonical_selection_sql(consent, current=True)
    visible, visible_params = canonical_selection_sql(consent)
    counts = dict.fromkeys(('needs_rechecking', *SUPPORT_PRIORITY, 'pending', 'current', 'checked'), 0)

    @lru_cache(maxsize=256)
    def record_for(reference):
        row = store_conn.execute(
            'SELECT p.payload FROM records p JOIN record_queries r ON r.id=p.id '
            f'WHERE r.id=? AND {visible}', (reference, *visible_params),
        ).fetchone()
        return MemoryRecord.from_dict(json.loads(row[0])) if row is not None else None

    after = ''
    while True:
        rows = store_conn.execute(
            'SELECT p.id, p.payload FROM records p JOIN record_queries r ON r.id=p.id '
            f'WHERE r.id>? AND {eligible} AND EXISTS ('
            "SELECT 1 FROM canonical_citations c WHERE c.holder_id=r.id AND c.owner_kind='record') "
            'ORDER BY r.id LIMIT 128', (after, *params),
        ).fetchall()
        if not rows:
            break
        # Status cache hydration stays bounded to this page of citing records.
        view = IndexCitationView(index_conn, scopes, roots=roots)
        for reference, payload in rows:
            record = MemoryRecord.from_dict(json.loads(payload))
            citations = record_citations(record)
            view.prefetch(entry for _, entry in citations if cites_document(entry))
            found = []
            for owner, entry in citations:
                state = citation_state(entry, view, record_for, lambda target: record_is_consented(target, consent))
                if state == 'unavailable':
                    continue
                counts[state] += 1
                counts['checked'] += int(state != 'pending')
                counts['needs_rechecking'] += int(state in SUPPORT_PRIORITY)
                if state in SUPPORT_PRIORITY:
                    found.append((state, owner, entry))
            if flagged is not None and found and (observation := observe(record.id)) is not None:
                worst, owner, entry = min(found, key=lambda item: SUPPORT_PRIORITY.index(item[0]))
                flagged.append({'id': record.id, 'status': worst, 'content': record.content,
                                'repair': citation_repair(observation, owner, entry, worst, more=len(found) > 1)})
            after = str(reference)
    return counts


def read_citation_upkeep(store, index_path, *, config, flagged: list[FlaggedMemory] | None = None) -> CitationBacklog:
    """The visible citation backlog in one canonical snapshot and one index read.

    The citing memory must be visible, and so must the scope it cites: a
    disconnected source's files are not this reader's. Nothing is read while a
    forget is due or not yet applied, since its memories must be erased before
    any read shows them, and a forget applied during the read discards it.
    ``store`` is an open canonical store, ``index_path`` the index holding the
    support judgments and ``config`` the settings naming the erasure ledger.
    ``flagged`` receives the memories to recheck, worst first and then by id.
    Errors propagate so each caller keeps its own read policy.
    """
    from daecore.memory.consent import consent_state
    from daecore.memory.policy import consented_source_ids
    from daecore.storage.index import connections
    from daecore.workspace.registry import load_registry_cached

    consent = consent_state()
    registry = load_registry_cached()
    scopes = frozenset((*consented_source_ids(consent),
                        *(entry.workspace_id for entry in registry.workspaces if not entry.disabled)))
    roots = {entry.workspace_id: entry.root_path for entry in registry.workspaces if entry.root_path}
    found: list[FlaggedMemory] = []
    applied = _applied_erasure(config, store)
    with store.backend.query_snapshot() as reader:
        conn = connections.open_db_readonly(index_path, allow_wal=True, require_current_schema=True, metadata_only=True)
        try:
            conn.execute('BEGIN')
            counts = citation_backlog(reader._connection(), conn, scopes=scopes, roots=roots,
                                      consent=consent, flagged=found, observe=reader.observe_record)
        finally:
            try:
                conn.rollback()
            finally:
                conn.close()
    # A forget applied while the snapshot was open may have erased a memory it read.
    if _applied_erasure(config, store) != applied:
        raise RuntimeError(_ERASURE_OWED)
    if flagged is not None:
        flagged.extend(sorted(found, key=lambda item: (SUPPORT_PRIORITY.index(item['status']), item['id'])))
    return counts


def _applied_erasure(config, store) -> int:
    """How many erasures the store has applied; a forget still owed refuses the read."""
    from daecore.memory.forget import erasure_convergence_required

    if erasure_convergence_required(config, store=store):
        raise RuntimeError(_ERASURE_OWED)
    return store.backend.erasure_generation_floor()


def workspace_roots() -> dict[str, str]:
    """Each registered workspace's root, which decides the workspace owning a path."""
    from daecore.workspace.registry import load_registry_cached

    return {entry.workspace_id: entry.root_path for entry in load_registry_cached().workspaces if entry.root_path}


def judge_document_entries(index_conn, entries, *, roots) -> list[str | None]:
    """Each stored document citation's status, judged in one open index snapshot.

    A carried citation keeps its original binding, so it is judged rather than
    resolved again, as the index's writers judge it: across every workspace it
    holds, with ``roots`` deciding which workspace owns a path.
    """
    from daecore.storage.index.citation_reading import IndexCitationView

    view = IndexCitationView(index_conn, None, roots=roots)
    return [view.read(entry['target_binding'], quote=entry.get('target_quote'), edge_id=entry['edge_id']).status
            for entry in entries]


def index_document_judge(index_path):
    """Judge document citations against the published index without a server.

    Each call reads one read-only snapshot, as the server's judge reads its
    searcher's. An index that is missing or cannot be read is a retryable
    lookup failure: dropping the citations instead would lose evidence the
    index may still hold.
    """
    def judge(entries):
        from daecore.memory.records.citations import CitationError
        from daecore.storage.index import connections, profiles

        try:
            profile = profiles.read_index_profile(index_path)
            if not profile.exists:
                raise CitationError('citation_lookup_failed',
                                    'no source index has been built yet; build it, then retry', retryable=True)
            roots = workspace_roots()
            conn = connections.open_db_readonly(profile.resolved_index_path, allow_wal=True, require_current_schema=True)
        except CitationError:
            raise
        except Exception as exc:  # noqa: BLE001 - an unreadable generation is not a stale citation
            raise CitationError('citation_lookup_failed', 'citations could not be judged because the source index '
                                'could not be read; retry', retryable=True) from exc
        try:
            conn.execute('BEGIN')
            return judge_document_entries(conn, entries, roots=roots)
        except CitationError:
            raise
        except Exception as exc:  # noqa: BLE001 - an unreadable generation is not a stale citation
            raise CitationError('citation_lookup_failed', 'citations could not be judged because the source index '
                                'could not be read; retry', retryable=True) from exc
        finally:
            try:
                conn.rollback()
            finally:
                conn.close()

    return judge
