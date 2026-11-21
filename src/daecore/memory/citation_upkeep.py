"""Read-only citation support and the owner-specific information needed to repair it.

These judgments describe indexed support, never the truth of a memory. The
reader supplies its snapshot and visibility; no repair or retargeting happens
as a side effect of reading.
"""
from __future__ import annotations

import json
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from itertools import batched
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

from daecore.link_contract import SUPPORT_PRIORITY, LinkProblem
from daecore.memory.records.annotations import (
    NoteDisclosure,
    annotation_previews,
    note_preview_block,
)
from daecore.memory.records.citations import cites_document
from daecore.request_deadline import check_read_budget, read_budget

if TYPE_CHECKING:
    from daecore.storage.index.citation_reading import CitationReading

@dataclass(frozen=True, slots=True)
class CitationJudgment:
    """One citation's condition and the document reading that established it."""

    status: str
    reading: CitationReading | None = None
    target_held: bool | None = None

    @property
    def followable(self) -> bool:
        """Whether a reader can follow the citation: its target is held and its
        condition is known. Walks, recall's hint and post-write summaries agree."""
        return bool(self.target_held) and self.status not in ('unresolved', 'unavailable', 'pending')

    @property
    def moved_to(self) -> str | None:
        """Where the cited file was found when it is no longer at the path the citation names."""
        return self.reading.path if self.reading is not None and self.reading.moved else None


class CitationFacts(TypedDict, total=False):
    """What a reader learns about one citation beyond its target and quotes."""

    # Absent while the citation is current.
    status: str
    # The file a citation into a document or an imported note names, as the citation stores it.
    target_path: str
    # Where that file probably moved; only re-citing confirms it.
    moved_to: str


# A repair block rides on every flagged item of a bounded reply, so each path it carries is cut to this many
# bytes; `inspect` shows the citation's paths whole.
REPAIR_PATH_BYTES = 160


class CitationRepair(TypedDict):
    status: LinkProblem
    target_path: NotRequired[str]
    target_path_truncated: NotRequired[Literal[True]]
    moved_to: NotRequired[str]
    moved_to_truncated: NotRequired[Literal[True]]
    memory_id: str
    memory_revision: str
    edge_id: str
    target_id: str
    tool: Literal['update_citations']
    # Present only when the memory has further flagged citations.
    more: NotRequired[Literal[True]]
    unchecked: NotRequired[bool]


class CitationUnchecked(TypedDict):
    status: Literal['unavailable']


CitationSupport = CitationRepair | CitationUnchecked


class CitationBacklog(TypedDict):
    needs_rechecking: int
    gone: int
    changed: int
    moved: int
    unresolved: int
    pending: int
    current: int
    checked: int


class FlaggedMemory(TypedDict):
    """A memory with citations needing rechecking, under its worst state, with that citation's repair."""

    id: str
    status: LinkProblem
    content: str
    repair: CitationRepair
    # Whether the memory is owned, and when it was saved: owned memories come first, the newest first.
    owned: bool
    saved_at: float
    annotations: NotRequired[NoteDisclosure]


def empty_backlog() -> CitationBacklog:
    """The backlog of a store holding no citations."""
    return dict.fromkeys(('needs_rechecking', *SUPPORT_PRIORITY, 'pending', 'current', 'checked'), 0)


def support_state(status: str | None, *, moved: bool = False) -> str:
    """Translate an admitted citation judgment into its upkeep state."""
    if moved:
        return 'moved'
    return {None: 'unresolved', 'stale': 'gone', 'modified': 'changed'}.get(status, status)


def read_citation(entry, view, record_for, admit, *, fresh: bool = False,
                  reading: CitationReading | None = None, need_target: bool = False) -> CitationJudgment:
    """Judge a citation within the caller's admitted snapshot.

    Aggregates use the cached document judgment; a single-item read may ask
    for a fresh one. An incoming reader may supply the document reading it
    already obtained under the same visibility and snapshots. A missing or
    hidden memory is unresolved, while an unavailable check stays unknown.
    Mirrored citations must retain a current passage as well as matching text.
    ``need_target`` resolves an uncached destination when the caller needs
    navigation, including moves and heading changes. Ordinary condition
    counts keep their cached judgment and need no extra lookup.
    """
    check_read_budget()
    target = str(entry['target_id'])
    cited = None
    if target.startswith(('mem_', 'imp_')):
        cited = record_for(target)
        if cited is None or not admit(cited):
            return CitationJudgment('unresolved', target_held=False)
        if not cited.is_current:
            return CitationJudgment('gone', target_held=cited.pending_winner_for is None)
    if cites_document(entry):
        if view is None:
            return CitationJudgment('unavailable', target_held=True if cited is not None else None)
        if reading is None:
            read = view.read if fresh else view.cached
            reading = read(entry['target_binding'], quote=entry['target_quote'], edge_id=entry['edge_id'],
                           target_id=target)
            if reading is None and need_target:
                reading = view.read(entry['target_binding'], quote=entry['target_quote'], edge_id=entry['edge_id'],
                                    target_id=target)
        if reading is None:
            return CitationJudgment('pending', target_held=True if cited is not None else None)
        return CitationJudgment(support_state(reading.status, moved=reading.moved), reading,
                                cited is not None or reading.document_id is not None)
    return CitationJudgment('current' if entry['target_binding']['content_revision'] ==
                           str(cited.correction_revision_identity) else 'changed', target_held=True)


def citation_record_reader(store_conn, consent, *, references=None):
    """Resolve each nearby memory once, without retaining a whole population.

    The returned reader belongs to one canonical snapshot. A bounded batch
    may preload its targets in one query; single-item reads retain a small
    cache. Eligibility precedes decoding, so hidden and absent targets agree.
    """
    from daecore.memory.policy import canonical_selection_sql
    from daecore.memory.records.schema import MemoryRecord

    visible, parameters = canonical_selection_sql(consent)

    def read_batch(wanted):
        if not wanted:
            return {}
        # Read from the named memories, so a read's cost follows how many are named.
        return {str(row[0]): MemoryRecord.from_dict(json.loads(row[1])) for row in store_conn.execute(
            'SELECT r.id, p.document FROM json_each(?) wanted CROSS JOIN record_queries r ON r.id=wanted.value '
            f'JOIN records p ON p.id=r.id WHERE {visible}',
            (json.dumps(sorted(set(wanted))), *parameters),
        )}

    if references is not None:
        return read_batch(references).get

    @lru_cache(maxsize=256)
    def record_for(reference):
        return read_batch((reference,)).get(reference)

    return record_for


def citation_facts(entry, status: str, moved_to: str | None = None) -> CitationFacts:
    """One citation's condition unless current, the file it names and where that file probably moved.

    Every view of a citation and every repair block states these the same way.
    """
    facts: CitationFacts = {}
    if status != 'current':
        facts['status'] = status
    if cites_document(entry):
        facts['target_path'] = entry['target_binding']['path']
    if moved_to:
        facts['moved_to'] = moved_to
    return facts


def citation_repair(observation, entry, status: str, *, moved_to: str | None = None,
                    more: bool = False) -> CitationRepair:
    """Bind the repair to the body citation it names, its paths cut to ``REPAIR_PATH_BYTES``."""
    from daecore.memory.name_support import shorten_field

    record = observation.record
    facts = citation_facts(entry, status, moved_to)
    for field in ('target_path', 'moved_to'):
        if field in facts:
            shorten_field(facts, field, REPAIR_PATH_BYTES)
    return {
        **facts, 'memory_id': record.id, 'edge_id': entry['edge_id'],
        'memory_revision': observation.memory_revision,
        'target_id': entry['target_id'], 'tool': 'update_citations', **({'more': True} if more else {}),
    }


def citation_judgments(entries, view, record_for, admit, *, fresh: bool = False) -> list[CitationJudgment]:
    """Judge each retained citation without losing independent known results.

    The index's last judgment serves unless ``fresh`` asks for one made now,
    as for a retired memory, whose citations the index keeps no judgment of.
    """
    entries = tuple(entries)
    documents = [entry for entry in entries if cites_document(entry)]
    if documents and view is not None and not fresh:
        try:
            view.prefetch(documents)
        except Exception:  # noqa: BLE001 -- preserve independent canonical judgments
            view = None
    judgments = []
    for entry in entries:
        try:
            judgment = read_citation(entry, view, record_for, admit, fresh=fresh)
        except Exception:  # noqa: BLE001 -- one unavailable target cannot hide other known problems
            judgment = CitationJudgment('unavailable')
        judgments.append(judgment)
    return judgments


def citation_support(observation, judgments) -> CitationSupport | None:
    """Known trouble and unavailable judgments, without claiming live verification.

    ``judgments`` are the memory's citations as ``citation_judgments`` read them.
    """
    found = []
    unavailable = False
    for entry, judgment in zip(observation.record.citations, judgments, strict=True):
        unavailable |= judgment.status == 'unavailable'
        if judgment.status in SUPPORT_PRIORITY:
            found.append((SUPPORT_PRIORITY.index(judgment.status), entry, judgment))
    if not found:
        return {'status': 'unavailable'} if unavailable else None
    _, entry, judgment = min(found, key=lambda item: item[0])
    repair = citation_repair(observation, entry, judgment.status, moved_to=judgment.moved_to, more=len(found) > 1)
    if unavailable:
        repair['unchecked'] = True
    return repair


def citation_backlog(store_conn, index_conn, *, scopes, roots, consent,
                     flagged: list[FlaggedMemory] | None = None, observe=None) -> CitationBacklog:
    """The citations current visible bodies make, under held snapshots.

    ``flagged`` receives actionable citations once per memory, with the
    worst condition and its repair. ``observe`` reads a memory and its edit
    token in the same snapshot; a withheld memory is counted but not flagged.
    """
    from daecore.memory.canonical.citation_index import read_assertions
    from daecore.memory.policy import canonical_selection_sql
    from daecore.memory.records.schema import MemoryRecord
    from daecore.storage.index.citation_reading import IndexCitationView

    eligible, params = canonical_selection_sql(consent, current=True)
    counts = empty_backlog()

    after = ''
    while True:
        rows = store_conn.execute(
            'SELECT p.id, p.document FROM records p JOIN record_queries r ON r.id=p.id '
            f'WHERE r.id>? AND {eligible} AND EXISTS ('
            "SELECT 1 FROM canonical_citations c WHERE c.holder_id=r.id) "
            'ORDER BY r.id LIMIT 128', (after, *params),
        ).fetchall()
        if not rows:
            break
        records = {str(reference): MemoryRecord.from_dict(json.loads(payload)) for reference, payload in rows}
        view = IndexCitationView(index_conn, scopes, roots=roots)
        body_problems = {}
        with closing(read_assertions(store_conn, records, selection=(eligible, params))) as assertions:
            for batch in batched(assertions, 256):
                view.prefetch(entry for _reference, _owner, entry in batch)
                record_for = citation_record_reader(store_conn, consent, references=[
                    str(entry['target_id']) for _reference, _owner, entry in batch
                    if str(entry['target_id']).startswith(('mem_', 'imp_'))
                ])
                for reference, _owner, entry in batch:
                    judgment = read_citation(entry, view, record_for, lambda _record: True)
                    state = judgment.status
                    if state == 'unavailable':
                        continue
                    counts[state] += 1
                    counts['checked'] += int(state != 'pending')
                    counts['needs_rechecking'] += int(state in SUPPORT_PRIORITY)
                    if state in SUPPORT_PRIORITY:
                        body_problems.setdefault(reference, []).append((state, entry, judgment.moved_to))
        if flagged is not None:
            for reference, found in body_problems.items():
                observation = observe(reference)
                if observation is None:
                    continue
                record = records[reference]
                worst, entry, moved_to = min(found, key=lambda item: SUPPORT_PRIORITY.index(item[0]))
                item = {'id': record.id, 'status': worst, 'content': record.content,
                        'repair': citation_repair(observation, entry, worst, moved_to=moved_to,
                                                  more=len(found) > 1),
                        'owned': record.is_owned, 'saved_at': record.created_at.timestamp()}
                if (notes := note_preview_block(annotation_previews(observation.record))) is not None:
                    item['annotations'] = notes
                flagged.append(item)
        after = str(rows[-1][0])
    return counts


@read_budget()
def read_citation_upkeep(store, index_path, *, config, flagged: list[FlaggedMemory] | None = None) -> CitationBacklog:
    """The visible citation backlog in one canonical snapshot and one index read.

    The citing memory must be visible, and so must the scope it cites, as
    every read with all workspaces sees it: a disabled or unavailable
    workspace's files, and a disconnected source's, are not this reader's, so
    a citation of them is unresolved here. Nothing is read while a
    forget is due or not yet applied, since its memories must be erased before
    any read shows them, and a forget applied during the read discards it.
    ``store`` is an open canonical store, ``index_path`` the index holding the
    support judgments and ``config`` the settings naming the erasure ledger.
    ``flagged`` receives the memories to recheck: owned first, worst first, then newest first.
    Errors propagate so each caller keeps its own read policy.
    """
    from daecore.memory.consent import consent_state
    from daecore.memory.policy import consented_source_ids
    from daecore.memory.support_reads import upkeep_snapshot
    from daecore.workspace.registry import load_registry_cached

    consent = consent_state()
    registry = load_registry_cached()
    scopes = frozenset((*consented_source_ids(consent),
                        *(entry.workspace_id for entry in registry.serving_workspaces())))
    found: list[FlaggedMemory] = []
    with upkeep_snapshot(store, index_path, config=config, withdrawals_only=True) as (reader, conn):
        roots = reader.project_view(registry).roots()
        counts = citation_backlog(reader._connection(), conn, scopes=scopes, roots=roots,
                                  consent=consent, flagged=found, observe=reader.observe_record)
    if flagged is not None:
        flagged.extend(sorted(found, key=lambda item: (not item['owned'], SUPPORT_PRIORITY.index(item['status']),
                                                       -item['saved_at'], item['id'])))
    return counts


def workspace_roots(registry=None, *, store=None) -> dict[str, str]:
    """Each registered workspace's root, which decides the workspace owning a path.

    ``registry`` is one a caller already read; without it the registry is read here.
    """
    if registry is None:
        from daecore.workspace.registry import load_registry_cached

        registry = load_registry_cached()
    from daecore.workspace.project_links import ProjectView

    return (store.database.project_view(registry) if store is not None else ProjectView(registry)).roots()


def judge_document_entries(index_conn, entries, *, roots) -> list[str | None]:
    """Each stored document citation's status, judged in one open index snapshot.

    A carried citation keeps its original binding, so it is judged rather than
    resolved again, as the index's writers judge it: across every workspace it
    holds, with ``roots`` deciding which workspace owns a path. None for a
    citation not judged yet, whose imported memory search has not placed.
    """
    from daecore.storage.index.citation_reading import IndexCitationView

    view = IndexCitationView(index_conn, None, roots=roots)
    readings = (view.read(entry['target_binding'], quote=entry.get('target_quote'), edge_id=entry['edge_id'],
                          target_id=entry['target_id']) for entry in entries)
    return [reading.status if reading is not None else None for reading in readings]


def index_document_judge(index_path, *, store=None):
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
            roots = workspace_roots(store=store)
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
