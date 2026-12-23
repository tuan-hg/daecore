"""The condition of a memory's citations and what repairing one needs. It says nothing of whether the memory is true."""
from __future__ import annotations

import json
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import batched
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

from daecore.document_formats import is_text_document
from daecore.documents.edited_quotes import compare_quote, read_edited_quote
from daecore.link_contract import SUPPORT_PRIORITY, LinkProblem
from daecore.memory.records.citations import binds_memory, cites_document, quoted_source
from daecore.request_deadline import check_read_budget

if TYPE_CHECKING:
    from daecore.storage.index.citation_reading import CitationReading


@dataclass(frozen=True, slots=True)
class CitationJudgment:
    """One citation's condition and the document reading that established it."""

    status: str
    reading: CitationReading | None = None
    target_held: bool | None = None
    # What a changed citation's words were and what stands there now, once a reply that shows it asks (``with_words``).
    words: tuple[str, str] | None = None
    # The quoted source file could not be read just now, so the citation waits for a later read.
    unread: bool = False

    @property
    def followable(self) -> bool:
        """Whether a reader can follow the citation: its target is held and its condition is known."""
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
    # The quoted words, or the text or headings beside them, as cited and as they stand now.
    was: str
    now: str


# A repair block rides on every flagged item of a bounded reply, so it cuts each path; `inspect` shows them whole.
REPAIR_PATH_BYTES = 160


class CitationRepair(TypedDict):
    status: LinkProblem
    target_path: NotRequired[str]
    target_path_truncated: NotRequired[Literal[True]]
    moved_to: NotRequired[str]
    moved_to_truncated: NotRequired[Literal[True]]
    was: NotRequired[str]
    now: NotRequired[str]
    memory_id: str
    memory_revision: str
    edge_id: str
    # Absent for a source file, which its path names.
    target_id: NotRequired[str]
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
    """A memory's worst citation, before its place on a review page is known."""

    id: str
    entry: dict
    judgment: CitationJudgment
    more: bool
    saved_at: str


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
    """Judge a citation within the caller's admitted snapshot; every view of a citation goes through here.

    The index's saved judgment serves unless ``fresh`` asks for one made now, ``reading`` hands over one the caller
    already obtained, or ``need_target`` must know where an unjudged citation leads.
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
    if binds_memory(entry['target_binding']):
        same = entry['target_binding']['content_revision'] == str(cited.correction_revision_identity)
        return CitationJudgment('current' if same else 'changed', target_held=True)
    if quoted_source(entry) is not None:
        return _source_judgment(entry, view)
    held = True if cited is not None else None
    if view is None:
        return CitationJudgment('unavailable', target_held=held)
    reading = reading or _document_reading(entry, view, fresh=fresh, need_target=need_target)
    if reading is None:
        return CitationJudgment('pending', target_held=held)
    reading = _reconsidered(entry, view, reading)
    return CitationJudgment(support_state(reading.status, moved=reading.moved), reading,
                            cited is not None or _opens(entry, view, reading))


def _opens(entry, view, reading: CitationReading) -> bool:
    """Whether a walk of this request may open the document a citation reads. One in a project the request did not
    select is judged all the same."""
    return reading.document_id is not None and view.selects(entry['target_binding']['scope'])


def _source_judgment(entry, view) -> CitationJudgment:
    """A quote of a source file, which no index judges: the file itself is read, once for every citation of one view."""
    from daecore.memory.source_citations import SourceCitations

    if view is None:
        return CitationJudgment('unavailable')
    if view.sources is None:
        view.sources = SourceCitations(view.conn, view.roots)
    if (found := view.sources.read(entry, view)) is None:
        return CitationJudgment('pending', unread=True)
    reading = found.reading
    return CitationJudgment(support_state(reading.status, moved=reading.moved), reading,
                            _opens(entry, view, reading), found.words)


def _document_reading(entry, view, *, fresh: bool, need_target: bool) -> CitationReading | None:
    """A document citation as the index saved it, or as judged now; None while it cannot be judged."""
    asked = {'quote': entry['target_quote'], 'edge_id': entry['edge_id'], 'target_id': str(entry['target_id'])}
    reading = None if fresh else view.cached(entry['target_binding'], **asked)
    if reading is None and (fresh or need_target):
        reading = view.read(entry['target_binding'], **asked)
    return reading


def _reconsidered(entry, view, reading: CitationReading) -> CitationReading:
    """What the index's strict judgment leaves out. A citation without a quote points at its source, so an edit there
    changes nothing about it; a records file, which cannot be quoted, stays judged whole. Quoted words that are gone
    may have been replaced where they stood, except in an imported memory, which is judged by its own words alone."""
    if entry['target_quote'] is None:
        points = is_text_document(entry['target_binding']['path'])
        return replace(reading, status='current') if points and reading.status == 'modified' else reading
    if reading.status != 'stale' or str(entry['target_id']).startswith('imp_'):
        return reading
    cited = view.cited_text(entry['target_binding'], quote=entry['target_quote'], reading=reading)
    found = read_edited_quote(*cited) if cited is not None else None
    if found is None:
        return reading
    return replace(reading, status=found.status, heading=found.heading, span=found.span, entry=found.entry)


def with_words(entry, judgment: CitationJudgment, view) -> CitationJudgment:
    """A changed document citation's judgment with its words then and now, for a reply that shows it."""
    if judgment.status != 'changed' or judgment.reading is None or judgment.reading.span is None:
        return judgment
    cited = view.cited_text(entry['target_binding'], quote=entry['target_quote'], reading=judgment.reading)
    return judgment if cited is None else replace(judgment, words=compare_quote(*cited, judgment.reading.span))


def citation_record_reader(store_conn, consent, *, references=None):
    """A reader of the memories citations name, within one store snapshot: a batch's ``references`` in one query, or
    each as it is asked for. A hidden memory reads as an absent one."""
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


def citation_facts(entry, judgment: CitationJudgment) -> CitationFacts:
    """One citation's condition unless current, the file it names, where that file probably moved and what its words
    became: every view and every repair block states them the same way."""
    facts: CitationFacts = {}
    if judgment.status != 'current':
        facts['status'] = judgment.status
    if not binds_memory(entry['target_binding']):
        facts['target_path'] = entry['target_binding']['path']
    if judgment.moved_to:
        facts['moved_to'] = judgment.moved_to
    if judgment.words is not None:
        facts['was'], facts['now'] = judgment.words
    return facts


def citation_repair(observation, entry, judgment: CitationJudgment, *, more: bool = False) -> CitationRepair:
    """Bind the repair to the body citation it names, its paths cut to ``REPAIR_PATH_BYTES``."""
    from daecore.memory.code_references.support import shorten_field

    record = observation.record
    facts = citation_facts(entry, judgment)
    for field in ('target_path', 'moved_to'):
        if field in facts:
            shorten_field(facts, field, REPAIR_PATH_BYTES)
    return {
        **facts, 'memory_id': record.id, 'edge_id': entry['edge_id'],
        'memory_revision': observation.memory_revision,
        # A source file is named by its path alone: its id opens nothing.
        **({'target_id': entry['target_id']} if quoted_source(entry) is None else {}),
        'tool': 'update_citations', **({'more': True} if more else {}),
    }


def citation_judgments(entries, view, record_for, admit, *, fresh: bool = False) -> list[CitationJudgment]:
    """Judge each citation of one memory, so that one that fails hides no other.

    ``fresh`` judges now, as for a retired memory, whose citations the index keeps no judgment of.
    """
    entries = tuple(entries)
    if view is not None and not fresh:
        view = _prefetched(view, entries)

    def judge(entry):
        try:
            return with_words(entry, read_citation(entry, view, record_for, admit, fresh=fresh), view)
        except Exception:  # noqa: BLE001 -- one unavailable target cannot hide other known problems
            return CitationJudgment('unavailable')

    return [judge(entry) for entry in entries]


def _prefetched(view, entries):
    """The view with its saved judgments of the document citations loaded together, or None when they cannot be."""
    documents = [entry for entry in entries if cites_document(entry)]
    try:
        if documents:
            view.prefetch(documents)
    except Exception:  # noqa: BLE001 -- citations of memories are still judged
        return None
    return view


def citation_support(observation, judgments) -> CitationSupport | None:
    """The repair for a memory's worst citation, and whether any could not be judged. ``judgments`` are the memory's
    citations as ``citation_judgments`` read them."""
    found = []
    unavailable = False
    for entry, judgment in zip(observation.record.citations, judgments, strict=True):
        unavailable |= judgment.status == 'unavailable' or judgment.unread
        if judgment.status in SUPPORT_PRIORITY:
            found.append((SUPPORT_PRIORITY.index(judgment.status), entry, judgment))
    if not found:
        return {'status': 'unavailable'} if unavailable else None
    _, entry, judgment = min(found, key=lambda item: item[0])
    repair = citation_repair(observation, entry, judgment, more=len(found) > 1)
    if unavailable:
        repair['unchecked'] = True
    return repair


class _Backlog:
    """The counts of a store's citations and each memory's flagged ones, gathered as they are judged."""

    def __init__(self) -> None:
        self.counts = empty_backlog()
        self._problems: dict[str, list[tuple[dict, CitationJudgment]]] = {}

    def add(self, memory_id: str, entry: dict, judgment: CitationJudgment) -> None:
        state = judgment.status
        if state == 'unavailable':
            return
        self.counts[state] += 1
        self.counts['checked'] += int(state != 'pending')
        if state in SUPPORT_PRIORITY:
            self.counts['needs_rechecking'] += 1
            self._problems.setdefault(memory_id, []).append((entry, judgment))

    def flagged(self, saved_at: dict[str, str]) -> list[FlaggedMemory]:
        """Each flagged memory with its worst citation."""
        from daecore.time_utils import sortable_time

        rows: list[FlaggedMemory] = []
        for reference, found in self._problems.items():
            entry, judgment = min(found, key=lambda item: SUPPORT_PRIORITY.index(item[1].status))
            rows.append({'id': reference, 'entry': entry, 'judgment': judgment, 'more': len(found) > 1,
                         'saved_at': sortable_time(saved_at[reference])})
        return rows


def _citing_memories(store_conn, eligible: str, params):
    """The save time of each eligible memory that cites something, by id, in batches."""
    after = ''
    while rows := store_conn.execute(
        'SELECT p.id, p.created_at FROM records p JOIN record_queries r ON r.id=p.id '
        f'WHERE r.id>? AND {eligible} AND EXISTS ('
        "SELECT 1 FROM canonical_citations c WHERE c.holder_id=r.id) "
        'ORDER BY r.id LIMIT 128', (after, *params),
    ).fetchall():
        yield dict(rows)
        after = str(rows[-1][0])


def citation_backlog(store_conn, index_conn, *, scopes, roots, consent) -> tuple[CitationBacklog, list[FlaggedMemory]]:
    """The counts and worst flagged citation of each eligible memory under the two held snapshots."""
    from daecore.memory.canonical.citation_index import read_assertions
    from daecore.memory.policy import canonical_selection_sql
    from daecore.memory.source_citations import SourceCitations
    from daecore.storage.index.citation_reading import IndexCitationView

    selection = canonical_selection_sql(consent, current=True)
    backlog, saved_at = _Backlog(), {}
    sources = SourceCitations(index_conn, roots)
    for memories in _citing_memories(store_conn, *selection):
        saved_at.update(memories)
        # A view keeps every document it reads, so each batch of memories takes its own; source files keep to a bound.
        view = IndexCitationView(index_conn, scopes, roots=roots)
        view.sources = sources
        with closing(read_assertions(store_conn, memories, selection=selection)) as assertions:
            for batch in batched(assertions, 256):
                view.prefetch(entry for _reference, _owner, entry in batch)
                targets = [str(entry['target_id']) for _reference, _owner, entry in batch]
                record_for = citation_record_reader(store_conn, consent, references=[
                    target for target in targets if target.startswith(('mem_', 'imp_'))])
                for reference, _owner, entry in batch:
                    backlog.add(reference, entry, read_citation(entry, view, record_for, lambda _record: True))
    return backlog.counts, backlog.flagged(saved_at)


def workspace_roots(registry=None, *, store=None) -> dict[str, str]:
    """Each registered workspace's root, which decides the workspace owning a path; reads the registry unless given."""
    if registry is None:
        from daecore.workspace.registry import load_registry_cached

        registry = load_registry_cached()
    from daecore.workspace.project_links import ProjectView

    return (store.database.project_view(registry) if store is not None else ProjectView(registry)).roots()


def judge_document_entries(index_conn, entries, *, roots) -> list[str | None]:
    """Each stored file citation's status, judged in one open index snapshot across every workspace it holds.

    For a carried citation, which keeps its original binding instead of being resolved again: words that are gone are
    ``stale`` whatever replaced them. None for one not judged, such as one whose imported memory search has not placed
    or whose source file cannot be read.
    """
    from daecore.storage.index.citation_reading import IndexCitationView

    view = IndexCitationView(index_conn, None, roots=roots)

    def status(entry) -> str | None:
        if quoted_source(entry) is not None:
            return {'current': 'current', 'moved': 'current', 'changed': 'stale', 'gone': 'stale'}.get(
                _source_judgment(entry, view).status)
        reading = view.read(entry['target_binding'], quote=entry.get('target_quote'), edge_id=entry['edge_id'],
                            target_id=entry['target_id'])
        return reading.status if reading is not None else None

    return [status(entry) for entry in entries]


@contextmanager
def _judging():
    """An index that is missing or cannot be read is a retryable failure: dropping the citations would lose evidence the
    index may still hold."""
    from daecore.memory.records.citations import CitationError

    try:
        yield
    except CitationError:
        raise
    except Exception as exc:  # noqa: BLE001 - an unreadable generation is not a stale citation
        raise CitationError('citation_lookup_failed', 'citations could not be judged because the source index '
                            'could not be read; retry', retryable=True) from exc


def _published_path(index_path):
    """The file of the published index, refused while none has been built."""
    from daecore.memory.records.citations import CitationError
    from daecore.storage.index import profiles

    profile = profiles.read_index_profile(index_path)
    if not profile.exists:
        raise CitationError('citation_lookup_failed',
                            'no source index has been built yet; build it, then retry', retryable=True)
    return profile.resolved_index_path


def index_document_judge(index_path, *, store=None):
    """Judge document citations against the published index without a server, each call in its own snapshot."""
    def judge(entries):
        from daecore.storage.index import connections

        with _judging():
            published, roots = _published_path(index_path), workspace_roots(store=store)
            with closing(connections.open_db_readonly(
                    published, allow_wal=True, require_current_schema=True)) as conn:
                conn.execute('BEGIN')
                try:
                    return judge_document_entries(conn, entries, roots=roots)
                finally:
                    conn.rollback()

    return judge
