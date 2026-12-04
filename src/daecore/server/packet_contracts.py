"""Internal packet types, common outcomes and the fixed reply limits."""
from typing import Any, Literal, NotRequired, TypedDict

from daecore.evidence_dates import ContentDate
from daecore.link_contract import (
    CitationStatus,
    LinkKind,
    LinkOwner,
    LinkProblem,
    LinkResolution,
    LinkSide,
)
from daecore.memory.canonical.recall_returns import RecallReturnFacts, RecallReturnSummary
from daecore.memory.citation_upkeep import CitationBacklog, CitationFacts, CitationRepair
from daecore.memory.name_state import FileNameMatch
from daecore.memory.name_support import NamesDetails
from daecore.memory.read_facts import MemoryReadFacts
from daecore.memory.records.annotations import NoteDisclosure, NotePreview
from daecore.memory.support import MemorySupport
from daecore.retrieval.presentation import (
    PresentedEvidence,
)
from daecore.server.next_calls import NextCall
from daecore.time_utils import UTC_CALENDAR, Calendar

CHRONOLOGY_EXCERPT_CHARS = 800


# --------------------------------------------------------------------------- #
# Envelope
# --------------------------------------------------------------------------- #


class ToolPacket(TypedDict):
    """The envelope every tool packet opens with."""

    tool: str
    duration_ms: float
    ok: bool
    outcome: str
    code: NotRequired[str]
    error: NotRequired[str]
    retryable: NotRequired[bool]
    # Who acts on a failure: the agent (change the request or retry) or the operator.
    by: NotRequired[Literal['agent', 'operator']]
    action: NotRequired[str]
    # The request argument an invalid_request refusal is about, such as `targets[1].id`.
    field: NotRequired[str]


FAILURE_OUTCOMES = ('refused', 'error')


# Codes of a read the agent must change, even where trying again can then
# succeed (a cursor to restart): the reply refuses the request rather than
# reporting a failure of Daecore.
REQUEST_CODES = frozenset({
    'invalid_request', 'invalid_cursor', 'cursor_stale', 'invalid_filter', 'invalid_group',
    'group_cardinality', 'cursor_expired', 'query_too_long', 'response_limit',
    # A walk that must restart without its cursor.
    'path_changed', 'scope_changed', 'generation_retired',
    # A walk's starting item that cannot be walked as asked.
    'invalid_id', 'not_found', 'stale_id', 'ambiguous_id', 'ambiguous_name', 'not_indexed',
})


def failure_outcome(code: str) -> str:
    """``refused`` for a request the agent must change, else ``error``."""
    return 'refused' if code in REQUEST_CODES else 'error'


def exception_outcome(exc: BaseException) -> str:
    """``error`` for a fault the agent did not cause and cannot fix by changing
    the request (a retryable fault, or one only the operator can repair), else ``refused``."""
    from daecore.server.refusals import next_step

    return 'error' if getattr(exc, 'retryable', False) or next_step(exc.code).by == 'operator' else 'refused'


def failure_text(exc: BaseException, calendar: Calendar | None = None) -> str:
    """A domain exception's message as a reply shows it, the times it carries shown by ``calendar``."""
    from daecore.memory.canonical.errors import MemoryWriteTimeError

    if isinstance(exc, MemoryWriteTimeError):
        shown = calendar or UTC_CALENDAR
        return exc.describe(shown.show)
    return str(exc)


def envelope(tool: str, *, outcome: str, duration_ms: float, ok: bool = True, code: str | None = None,
             error: str | None = None, retryable: bool = False, action: str | None = None,
             by: str | None = None, field: str | None = None) -> dict[str, Any]:
    packet = {'tool': tool, 'duration_ms': round(float(duration_ms), 1),
              'outcome': outcome, 'ok': bool(ok)}
    if not ok:
        from daecore.server.refusals import next_step

        if outcome not in FAILURE_OUTCOMES:
            raise ValueError(f'a failed {tool} reply is refused or error, not {outcome!r}')
        if not code:
            raise ValueError(f'a failed {tool} reply names its cause')
        if code == 'invalid_request' and not field:
            raise ValueError(f'a {tool} invalid_request names the argument at fault')
        # Every failure says what to do next and who does it; the table holds each code's default.
        step = next_step(code)
        packet.update(code=code, error=error or 'The operation failed.', retryable=bool(retryable),
                      by=by or step.by, action=action or step.action)
        if field:
            packet['field'] = field
    return packet


# --------------------------------------------------------------------------- #
# recall
# --------------------------------------------------------------------------- #


class Notice(TypedDict):
    code: str
    message: str
    memory_id: NotRequired[str]
    reason: NotRequired[str | None]
    count: NotRequired[int]
    action: NotRequired[str]
    # The indexed files a saved memory names without citing them.
    files: NotRequired[list[str]]


class EvidenceItem(PresentedEvidence):
    content: str


class PendingEvidence(MemoryReadFacts):
    id: str
    memory_revision: str
    content: str
    recorded_at: str
    time_basis: str
    first_recorded_at: NotRequired[str]
    shortened: NotRequired[bool]
    original_chars: NotRequired[int]
    workspace_id: NotRequired[str | None]
    origin_workspace_ids: NotRequired[list[str]]


class RecallPacket(ToolPacket):
    returned: int
    selection: NotRequired[str]
    items: list[EvidenceItem]
    notices: list[Notice]
    pending: NotRequired[list[PendingEvidence]]
    # Internal: optional metadata was left out to fit; the reply states it as a notice.
    metadata_omitted: NotRequired[bool]
    # Continues to the ranked results at or above the relevance bar that this reply leaves out.
    continuation: NotRequired[str]
    next: NotRequired[list[NextCall]]


# Optional context yields at this target. Required facts use the complete
# delivery bound; they are never removed to satisfy a smaller metadata quota.
RECALL_METADATA_TARGET_BYTES = 8_000


# Fitting uses zero for ``duration_ms``; reserve room for the final clock stamp.
DURATION_RESERVE_BYTES = 16


# --------------------------------------------------------------------------- #
# exact metadata reads
# --------------------------------------------------------------------------- #


class BrowseItem(MemoryReadFacts, RecallReturnFacts, total=False):
    id: str
    memory_revision: str
    roles: list[str] | None
    recorded_at: str | None
    time_basis: str
    time_precision: str
    invalid_at: str | None
    replaced_by: str | None
    content_types: list[str] | None
    content: str
    shortened: bool
    workspace_id: str | None
    origin_workspace_ids: list[str]
    source_path: str | None
    section_path: str | None
    source_provider: str | None
    created_by: dict[str, Any]
    classification: str | None
    citations: int
    named_file: str
    named_file_match: FileNameMatch
    # The note whose words matched contains, when the memory's own text did not.
    matched_note: str
    # Present when the list is ordered by that number.
    size: int
    lineage_members: int
    passages: int
    # Present with link_counts: each link condition's held items and links, in the conditions' order.
    link_counts: dict[str, list[int]]


class BrowseFullText(TypedDict):
    id: str
    content: str
    shortened: NotRequired[bool]
    original_chars: NotRequired[int]


# One link of a listing of links: the record writing it and the held item it lands on, with direction
# naming which end is the selected record.
LinkRowItem = TypedDict('LinkRowItem', {
    'from': str, 'kind': LinkKind, 'direction': LinkSide, 'to': NotRequired[str], 'owner': NotRequired[LinkOwner],
    'note_id': NotRequired[str], 'status': NotRequired[CitationStatus], 'resolution': NotRequired[LinkResolution],
    'written': NotRequired[str], 'shortened': NotRequired[bool],
})


class BrowsePacket(ToolPacket):
    items: list[BrowseItem | LinkRowItem]
    count: int
    cursor: str | None
    order: str | None
    full_text: NotRequired[list[BrowseFullText]]
    totals: NotRequired[dict[str, Any]]
    notices: NotRequired[list[Notice]]
    files_checked_at: NotRequired[str]
    checks_published_at: NotRequired[str]


class StatsPacket(ToolPacket):
    cursor: NotRequired[str]
    next: NotRequired[list[NextCall]]
    unit: NotRequired[str]
    snapshot: NotRequired[dict[str, Any]]
    complete: NotRequired[bool]
    reason: NotRequired[str]
    totals: NotRequired[dict[str, int]]
    measure: NotRequired[dict[str, Any]]
    attribution: NotRequired[dict[str, Any]]
    classification: NotRequired[dict[str, Any]]
    citations: NotRequired[dict[str, Any]]
    labels: NotRequired[dict[str, Any]]
    links: NotRequired[dict[str, Any]]
    groups: NotRequired[dict[str, Any]]
    notices: NotRequired[list[Notice]]
    files_checked_at: NotRequired[str]
    checks_published_at: NotRequired[str]


# Bytes of the rendered browse reply, full text included; full text can be
# multibyte, so characters would understate it.
BROWSE_BUDGET_BYTES = 24_000
# Bytes of the rendered recent_context reply, measured as browse's is.
ACTIVITY_BUDGET_BYTES = 24_000


# --------------------------------------------------------------------------- #
# explore_link
# --------------------------------------------------------------------------- #


class ExploreLinkFacts(TypedDict, total=False):
    status: CitationStatus
    moved_to: str
    route: bool
    quote: str
    # How many identical links one row stands for, when more than one.
    occurrences: int


ExploreLink = tuple[str, LinkKind, str] | tuple[str, LinkKind, str, ExploreLinkFacts]


class AnnotationCount(TypedDict):
    total: int


class ExploreItem(TypedDict):
    id: str
    recorded_at: str | None
    time_basis: str
    depth: int
    content: str
    shortened: NotRequired[bool]
    workspace_id: NotRequired[str | None]
    source_path: NotRequired[str]
    section_path: NotRequired[list[str]]
    state: NotRequired[Literal['retired']]
    current_id: NotRequired[str]
    lineage_members: NotRequired[int]
    annotations: NotRequired[AnnotationCount]


ExploreAttention = TypedDict('ExploreAttention', {
    'from': str, 'kind': LinkKind, 'to': NotRequired[str],
    'status': LinkProblem,
    'moved_to': NotRequired[str], 'repair': NotRequired[CitationRepair],
})


class ExplorePacket(ToolPacket):
    next: NotRequired[list[NextCall]]
    root: NotRequired[str]
    items: NotRequired[list[ExploreItem]]
    links: NotRequired[list[ExploreLink]]
    # The root's own headings that this page's links name, each with its section path.
    root_parts: NotRequired[dict[str, list[str]]]
    levels: NotRequired[list[int]]
    counts: NotRequired[dict[str, dict[LinkSide, int] | int]]
    attention: NotRequired[list[ExploreAttention]]
    attention_total: NotRequired[int]
    skipped: NotRequired[dict[str, int]]
    complete: NotRequired[bool]
    reason: NotRequired[str]
    cursor: NotRequired[str | None]
    links_changed: NotRequired[bool]
    notices: NotRequired[list[Notice]]
    note: NotRequired[str]


# Every rendered page field fits 24,000 bytes, with reserve for final framing.
EXPLORE_PACKET_BUDGET_BYTES = 28_000


# --------------------------------------------------------------------------- #
# health
# --------------------------------------------------------------------------- #


class Readiness(TypedDict):
    memory: str
    index: str


class WorkspaceFiles(TypedDict):
    workspace: str
    out_of_date: int | None
    not_indexed_yet: int | None
    left_out: int | None
    flagged_files: int | None
    offer_cleanup: NotRequired[Literal[True]]


class ContentCounts(TypedDict):
    workspace_files: NotRequired[list[WorkspaceFiles]]
    corpus_chunks: int | None
    current_memories: int | None


class MemorySearchHealth(TypedDict):
    pending_updates: int | None
    failed_updates: int | None
    oldest_pending_seconds: NotRequired[float | None]
    held_records: NotRequired[int]


class IndexHealth(TypedDict):
    generation: int | None
    schema_version: int | None
    # When the index last finished, as the request's calendar shows it.
    indexed_at: str | None
    last_index_duration_ms: float | None


class ModelFailure(TypedDict):
    route: str
    code: str
    provider: str


class ModelRecovery(TypedDict):
    # The worker process that runs the model: the GPU worker or the CPU worker.
    worker: Literal['gpu', 'cpu']
    # Whether that worker is recovering, or the model alone.
    scope: Literal['worker', 'model']
    phase: Literal['recovering', 'waiting', 'next_use']
    failure_code: str
    failed_recoveries: int
    retry_after_seconds: float


class ModelSession(TypedDict):
    # The worker session the inference ran in, and the worker process generation that held it.
    id: str
    worker_generation: int


class RouteSuccess(TypedDict):
    provider: str
    # The realization the session was built as; null when unknown.
    realization: str | None
    at: str | None
    # Null for a session no model worker holds.
    session: ModelSession | None


class RouteFailure(TypedDict):
    provider: str
    code: str
    at: str | None
    # Null when the failure named no worker session.
    session: ModelSession | None


class RouteOutcomes(TypedDict):
    # The latest real inference that completed; null before any in this process.
    success: RouteSuccess | None
    # The latest failure on any provider that no later inference there has cleared.
    failure: RouteFailure | None


class ModelHealth(TypedDict):
    model: str | None
    # Warming until the model's recall route serves its first inference.
    state: Literal['ready', 'warming', 'recovering', 'degraded', 'recent_degradation']
    configured_routes: dict[str, str | None]
    # The provider each route last served real inference on in this process; null before any.
    serving_routes: dict[str, str | None]
    configured_realizations: dict[str, str | None]
    # The realization each route last served real inference as; null before any, or when unknown.
    serving_realizations: dict[str, str | None]
    outcomes: dict[str, RouteOutcomes]
    # The embedder's: whether a recall can embed its query on an approved model now; null before any has served.
    semantic_retrieval: NotRequired[bool | None]
    # The reranker's: whether recall can rerank with the configured, calibrated model now; null before it has served.
    calibrated_reranking: NotRequired[bool | None]
    # The latest failure on a configured route that no later inference there has cleared.
    failure: NotRequired[ModelFailure]
    # The open recovery of the worker serving this model, or of the model alone.
    recovery: NotRequired[ModelRecovery]


class SelectorHealth(TypedDict):
    state: str
    reason: NotRequired[str]


class StorageHealth(TypedDict):
    free_bytes: int | None
    total_bytes: int | None


class Capacity(TypedDict):
    state: str
    strategy: str
    verified_max_chunks: int | None
    design_max_chunks: int | None
    working_set_bytes: int | None
    capacity_bytes: int
    peak_working_set_bytes: int | None
    budget_misses: int | None
    notice: str | None


class StagePercentiles(TypedDict):
    p50_ms: float | None
    p95_ms: float | None


class CallWindow(TypedDict):
    window: int
    count: int
    p50_ms: float | None
    p95_ms: float | None
    by_tool: dict[str, int]
    by_outcome: dict[str, int]
    stages_by_tool: dict[str, dict[str, StagePercentiles]]


class RecallWindow(TypedDict):
    window: int
    count: int
    p50_ms: float | None
    p95_ms: float | None
    by_state: dict[str, int]
    by_selection: dict[str, int]
    stages: dict[str, StagePercentiles]


class RerankObjective(TypedDict):
    max_degraded_per_window: int
    breached: bool


class RerankWindow(TypedDict):
    window: int
    count: int
    p50_ms: float | None
    p95_ms: float | None
    by_outcome: dict[str, int]
    degraded: int
    objective: RerankObjective


class AttributionWindow(TypedDict):
    window: int
    count: int
    # Host runtime -> where each recent write's model came from -> count.
    by_client: dict[str, dict[str, int]]


class ModelHoldGroup(TypedDict):
    window: int
    count: int
    p50_ms: float | None
    p95_ms: float | None
    by_outcome: dict[str, int]
    max_ms: float | None
    unmeasured: int


class ModelHoldWindow(TypedDict):
    window: int
    count: int
    p50_ms: float | None
    p95_ms: float | None
    by_provider: dict[str, int]
    by_operation: dict[str, int]
    by_outcome: dict[str, int]
    unmeasured: int
    by_execution: dict[str, dict[str, ModelHoldGroup]]


class LeaseHoldWindow(TypedDict):
    window: int
    count: int
    p50_ms: float | None
    p95_ms: float | None
    by_operation: dict[str, int]
    longest_ms: dict[str, float]


class HealthWindows(TypedDict):
    mcp_calls: CallWindow
    recalls: RecallWindow
    rerank_attempts: RerankWindow
    write_attribution: AttributionWindow
    background_model_holds: ModelHoldWindow
    store_lease_holds: LeaseHoldWindow


class FaultWindowSnapshot(TypedDict):
    window_seconds: int
    count: int
    by_kind: dict[str, int]
    # The latest fault in the window, as the request's calendar shows it.
    last_at: str | None
    capacity: int
    complete: bool


class CitationRecheck(CitationRepair, RecallReturnFacts, total=False):
    # A memory's worst citation repair, with the memory's note count.
    annotations: NoteDisclosure


class HealthCitations(CitationBacklog):
    # Each a memory holding a citation to recheck, as the repair of its worst one,
    # in the shape recall's `support` gives it, with the memory's note count.
    recheck: NotRequired[list[CitationRecheck]]
    # How many more memories to recheck than `recheck` names.
    recheck_more: NotRequired[int]


class NamesReview(RecallReturnFacts):
    # A flagged memory to review: its id, how many of its code references are missing, and since when
    # no check has found them, as a listing shows it.
    id: str
    missing: int
    since: str
    annotations: NotRequired[NoteDisclosure]


class HealthNames(TypedDict, total=False):
    # The review queue, when asked for: owned memories a code reference gone from every workspace for
    # 24 hours flags, references gone for less, and whether a check has published a result yet.
    flagged_memories: int
    recently_missing: int
    complete: bool
    # When the published check behind these figures was published; absent before any has.
    published_at: str
    # The requested page of flagged memories in review order.
    review: list[NamesReview]
    # With the queue or telemetry: references no published check has reached since the memory's text was
    # saved, and references the last check of some workspace was inconclusive for. With telemetry only:
    # references no workspace ever held, and references a lasting change in what a check sees may hide.
    awaiting_check: int | None
    inconclusive: int | None
    not_tracked: int | None
    out_of_view: int | None


class HealthPacket(ToolPacket):
    cursor: NotRequired[str]
    next: NotRequired[list[NextCall]]
    # A refused queue cursor carries only the failure envelope.
    readiness: NotRequired[Readiness]
    content: NotRequired[ContentCounts]
    memory_search: NotRequired[MemorySearchHealth]
    models: NotRequired[dict[str, ModelHealth]]
    # Present only while adaptive selection is unavailable and recall uses its fallback.
    selector: NotRequired[SelectorHealth]
    # The operator's figures, present only when the request asked for telemetry.
    recall_returns: NotRequired[RecallReturnSummary | None]
    storage: NotRequired[StorageHealth]
    performance: NotRequired[HealthWindows]
    faults: NotRequired[FaultWindowSnapshot]
    index: NotRequired[IndexHealth]
    capacity: NotRequired[Capacity]
    citations: NotRequired[HealthCitations]
    code_references: NotRequired[HealthNames]
    notices: NotRequired[list[Notice]]


class CurrentMemoryState(TypedDict):
    memory_revision: str
    id: str
    state: Literal['current', 'retired', 'pending']
    replaced_by: NotRequired[str]
    correction_id: NotRequired[str]
    reason: NotRequired[str | None]
    correction_action: NotRequired[Literal['applied', 'reverted']]


class MutationRetry(TypedDict):
    replayed: bool
    result_availability: Literal['unchanged', 'changed', 'unavailable']
    message: NotRequired[str]
    current: NotRequired[list[CurrentMemoryState]]


class MutationPacket(ToolPacket):
    retry: NotRequired[MutationRetry]
    notices: NotRequired[list[Notice]]
    memory_revision: NotRequired[str]
    memory_revisions: NotRequired[dict[str, str]]
    # A refusal over a retired memory: how it was retired and what replaced it.
    retirement: NotRequired[dict[str, Any]]


class MemoryNeighbor(TypedDict):
    # A current memory close to a new one: a candidate to compare, not a duplicate.
    id: str
    memory_revision: str
    closeness: float
    recorded_at: str
    # When its claim was first recorded, shown when earlier than its save.
    first_recorded_at: NotRequired[str]
    content: str
    shortened: NotRequired[bool]
    # The length of the whole text, in characters, when ``content`` is its opening.
    original_chars: NotRequired[int]
    annotations: NotRequired[NoteDisclosure]
    # Close enough, at the configured bar, to state the same claim.
    near_duplicate: NotRequired[bool]
    # How its citations read now, as recall flags them, when one needs a look.
    citation_status: NotRequired[LinkProblem | Literal['unavailable']]


class LinkSummaryItem(TypedDict):
    kind: Literal['cites', 'points_to', 'mentions']
    target_id: str
    # The text the link is written in, with the note's id when a note writes it.
    owner: LinkOwner
    note_id: NotRequired[str]
    memory_id: NotRequired[str]
    edge_id: NotRequired[str]
    form: NotRequired[str]


class LinkSummary(TypedDict):
    items: list[LinkSummaryItem]
    # Present only when true: more links than `items`, or some still unconfirmed.
    more: NotRequired[Literal[True]]
    pending: NotRequired[Literal[True]]
    hint: str


class WatchedFileEntry(TypedDict):
    """A citation entry that named a file no index holds, which the memory's text keeps watched."""

    # Where the request wrote it, such as `citations[1]` or `add[0]`.
    entry: str
    # What the last completed scan saw of the path as written.
    state: Literal['present', 'not_seen', 'unknown']


class RememberPacket(MutationPacket):
    id: NotRequired[str]
    # For a memory that already held the text: its notes and its support flags, as recall shows them.
    annotations: NotRequired[NoteDisclosure]
    support: NotRequired[MemorySupport]
    neighbors: NotRequired[list[MemoryNeighbor]]
    outgoing: NotRequired[LinkSummary]
    adoption_event_id: NotRequired[str]
    watched_files: NotRequired[list[WatchedFileEntry]]


# One edited citation's edge id before (``from``) and after (``to``); the same when renewed.
CitationChange = TypedDict('CitationChange', {'from': str, 'to': str})


class CitationsPacket(MutationPacket):
    id: NotRequired[str]
    added: NotRequired[list[str]]
    removed: NotRequired[list[str]]
    reasserted: NotRequired[list[str]]
    edited: NotRequired[list[CitationChange]]
    # The memory's citations after the change; it holds at most 32.
    active_citations: NotRequired[int]
    watched_files: NotRequired[list[WatchedFileEntry]]


class DroppedCitation(TypedDict):
    """A target's citation a correction did not carry, and the first reason that applied."""

    target_id: str
    reason: Literal['cites_retired_memory', 'cites_replacement', 'quote_not_in_new_text', 'stale', 'over_limit']


class UndoBlockerView(TypedDict):
    """One reason an undo is refused: its kind, the sentence, and the item it names."""

    kind: str
    message: str
    id: NotRequired[str]


class CorrectionPacket(MutationPacket):
    id: NotRequired[str]
    correction_id: NotRequired[str]
    # An undo refused because saved work relies on the replacement: the first of that work, how much there
    # is, and the forward correction to make instead.
    blockers: NotRequired[list[UndoBlockerView]]
    blockers_total: NotRequired[int]
    next: NotRequired[list[NextCall]]
    retired: NotRequired[list[str]]
    # The notes each retired memory keeps, read after the commit.
    notes_left: NotRequired[dict[str, NoteDisclosure]]
    watched_files: NotRequired[list[WatchedFileEntry]]
    restored: NotRequired[list[str]]
    removed_count: NotRequired[int]
    citations_removed: NotRequired[list[str]]
    citations_carried: NotRequired[list[str]]
    citations_dropped: NotRequired[list[DroppedCitation]]
    referrers: NotRequired[LinkSummary]


class AnnotationPacket(MutationPacket):
    id: NotRequired[str]
    note_id: NotRequired[str]
    active_notes: NotRequired[int]
    # On a full memory's refusal, its notes, latest first, so one can be chosen without a read.
    notes: NotRequired[list[NotePreview]]
    # On a refused acknowledgment, the references it could not apply to.
    references: NotRequired[list[str]]
    # After an acknowledgment or its withdrawal, how many of the memory's
    # code references remain flagged; inspect lists them.
    still_flagged: NotRequired[int]


# Enough of a neighbor's opening to judge whether it states the same claim,
# counted in the bytes the reply renders, escapes included; inspect reads one in full.
NEIGHBOR_EXCERPT_BYTES = 300


# --------------------------------------------------------------------------- #
# exact inspection
# --------------------------------------------------------------------------- #


class InspectionPayload(TypedDict, total=False):
    code_references: NamesDetails
    """Complete exact-read details, including primary and expanded evidence."""

    retirement: dict[str, Any]
    adoption: dict[str, Any]
    memory_revisions: dict[str, str]
    read_facts: dict[str, Any]
    recall_returns: RecallReturnFacts
    read_state: list[Any]
    # The published code name check a page of ``code_references`` binds. Replies leave it out; the raw payload
    # ``search --inspect --json`` prints carries it, as it carries ``read_state``.
    names_binding: dict[str, Any] | None
    kind: str
    lane: str
    record: dict[str, Any]
    # Who created an owned memory: client and model from its earliest creation event, unknown ones null.
    created_by: dict[str, Any]
    occurrence: dict[str, Any]
    document: dict[str, Any]
    events: dict[str, Any]
    annotations: dict[str, Any]
    delivered_queries: dict[str, Any] | None
    lineage: dict[str, Any] | None
    # A passage's note; an imported memory's absent history is OWNED_ONLY_NOTE.
    lineage_note: str
    source_note: str
    # An imported memory's file, heading path, place among its file's pieces and neighbours.
    piece: dict[str, Any]
    # One correction as its retained history states it, with what blocks its undo.
    correction: dict[str, Any]
    # By citation id: a citation's condition unless current, the file it names and where that file moved.
    citation_facts: dict[str, CitationFacts]
    # The file paths and names the code-name watch stored for the memory's current text.
    watched_files: list[str]
    expanded_bodies: dict[str, str]
    body_dates: dict[str, ContentDate]
    other_wording: bool
    continuation: str
    context: dict[str, Any]
    links: dict[str, Any]


class InspectionPacket(ToolPacket):
    inspection: NotRequired[InspectionPayload]
    notices: NotRequired[list[Notice]]


# --------------------------------------------------------------------------- #
# recent activity
# --------------------------------------------------------------------------- #


class ActivityItem(MemoryReadFacts):
    """One recent change. A memory change carries the opening of its words in
    ``content``, a note entry that note in ``note`` beside them, and a
    retirement its ``reason`` instead; a changed document is its ``doc_`` id,
    path and ``title``. A shortened ``content`` states its ``original_chars``."""

    id: str
    recorded_at: str | None
    time_basis: str
    memory_revision: NotRequired[str]
    activity_at: str
    activity_kind: str
    reason: NotRequired[str]
    content: NotRequired[str]
    shortened: NotRequired[bool]
    original_chars: NotRequired[int]
    note: NotRequired[NotePreview]
    title: NotRequired[str]
    origin: NotRequired[str | None]
    origin_subtype: NotRequired[str | None]
    source_path: NotRequired[str | None]
    workspace_id: NotRequired[str | None]
    origin_workspace_ids: NotRequired[list[str]]


class ActivityPacket(ToolPacket):
    next: NotRequired[list[NextCall]]
    items: list[ActivityItem]
    count: int
    # The times the listing has covered: `from` the oldest change reached, or the `since` it reached, `to` the
    # first page's newest change.
    span: NotRequired[dict[str, str]]
    # Changes made after the first page was read, which no later page lists; counted up to 100.
    newer_changes: NotRequired[int]
    # Asked for changes `since` a time, the lanes whose kept history begins later, with when it begins.
    history_starts: NotRequired[dict[str, str]]
    cursor: NotRequired[str]
    notices: NotRequired[list[Notice]]
