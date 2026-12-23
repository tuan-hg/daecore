"""The ``health`` tool: current serving facts, not a second Doctor report."""
from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Annotated, Literal

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore import read_posture
from daecore.health_readiness import HEALTH_READINESS_META_KEY, HealthReadiness
from daecore.memory.review_queues import ReviewQueue
from daecore.server.attribution import is_agent_host
from daecore.server.health_report.figures import read_figures, recall_returns
from daecore.server.health_report.queues import QueuePage, read_queues
from daecore.server.health_report.report import Report
from daecore.server.health_report.service import read_service
from daecore.server.packets import HealthPacket, PendingToolResult, envelope
from daecore.server.reads.pagination import PageError, decode_cursor
from daecore.server.tool_runtime import mcp_tool_guard

# The blocks a request adds to the service diagnosis: the two review queues and the operator's figures.
HealthBlock = Literal['citations', 'code_references', 'telemetry']
# The operator's figures, computed only when `telemetry` is asked for.
TELEMETRY = ('performance', 'faults', 'storage', 'capacity', 'index', 'recall_returns')


@mcp_tool_guard('health')
def health(
    include: Annotated[Sequence[HealthBlock], Field(description=(
        'Blocks to add: `citations` to recheck and `code_references` gone missing, each with its counts, first '
        "five memories and a `next` that lists them all; `telemetry`, the operator's figures, including saved "
        'memories returned by recall in the last 30 days and sharing between agent apps. Sharing covers memories with a '
        'known saving app and a recall return to an agent app in those 30 days. Command-line use is excluded from '
        'sharing. '
        'Omit for the service diagnosis alone.'
    ))] = (),
    queue: Annotated[ReviewQueue | None, Field(
        description='List this whole queue in order, five memories per page. Omit include.')] = None,
    cursor: Annotated[str | None, Field(
        description='Use the cursor from next with the same queue. Omit to start again.')] = None,
    ctx: Context | None = None,
) -> HealthPacket:
    """Report memory and document search readiness, content counts, pending
    search updates, model status and problems. Optionally include review
    queues and usage figures. Read-only. Runs no models.

    Use for unexpectedly empty, incomplete, slow or refused retrieval,
    unconfirmed writes, or to review citations and missing code references.
    Recall needs no routine health check. Use `fetch_stats` for filtered
    counts and `daecore doctor` for integrity checks.

    After an empty or failed recall, check `readiness`, `memory_search` and
    `notices`. Service health alone cannot establish whether relevant evidence
    exists. To recover a lost write result, repeat the identical call within
    the hour. Code reference acknowledgments and withdrawals run again against
    current state instead of replaying.

    For `recheck`, read each claim unless already reviewed, then check its
    cited source. Correct a claim that no longer holds. Otherwise use the
    named repair tool and supplied tokens. Flags reflect the index and this
    reader's access, and a historical report can still be accurate when the
    code it names moves.

    Reading the reply:
    - `outcome` describes the service, not the review queues: `unavailable`
      when neither memory nor the document index can serve. `notices` name
      each problem. Zero problem counts are omitted; an unreadable count is
      null.
    - `models` gives each model's last known state, not a fresh test.
      `warming` means it has not served yet, not a fault. `semantic_retrieval`
      and `calibrated_reranking` appear, as false, only while recall works
      without that step.
    - Offer the management skill's document cleanup only for a workspace that
      shows `offer_cleanup`.
    - `citations` counts current memory citations to recheck: `gone`,
      `changed`, probably `moved`, or `unresolved` (missing or hidden here, so
      check before removing); `pending` is not yet judged. `recheck` gives the
      first five memories holding them, worst first, each with its repair.
    - `code_references` counts memories naming, but not citing, a file no check
      has found for 24 hours; `review` gives the first five. Follow `next` to
      list a whole queue.
    """
    if queue is not None or cursor is not None:
        return _queue_listing(queue, cursor, include)
    blocks = frozenset(include)
    view = read_posture.current()
    if view is None:
        return _report(blocks, offer_cleanup=is_agent_host(ctx))
    # An update window builds each requested report once and serves it for the rest of the window.
    report = view.health_reports.get(blocks)
    if report is None:
        report = view.health_reports[blocks] = _report(blocks)
    return deepcopy(report)


def _queue_listing(queue: ReviewQueue | None, cursor: str | None, include) -> PendingToolResult:
    """One page of a whole queue, or why the request for it cannot be read."""
    try:
        if not queue or include:
            raise PageError('invalid_request', 'give a queue without include to read its pages',
                            field='include' if include else 'queue')
        token = decode_cursor(cursor, kind='health_queue', opaque_position=True)
        if token and (token['request'] != queue or type(token['after']) is not int or token['after'] < 0):
            raise PageError('invalid_cursor', 'use the cursor with the queue that issued it')
        return _report(frozenset((queue,)), page=QueuePage(listing=True, token=token))
    except PageError as exc:
        return PendingToolResult(envelope('health', outcome='refused', duration_ms=0, ok=False, code=exc.code,
                                          error=str(exc), field=exc.field, retryable=exc.code == 'cursor_stale'))


def _report(blocks: frozenset[str], *, offer_cleanup: bool = False, page: QueuePage | None = None) -> PendingToolResult:
    """The service diagnosis, with the requested blocks. A queue page never claims a cleanup offer."""
    from daecore.server.content_access import read_refusals

    telemetry = 'telemetry' in blocks
    report = Report({
        **envelope('health', outcome='healthy', duration_ms=0),
        'readiness': {'memory': 'unavailable', 'index': 'unavailable'},
        'content': {'corpus_chunks': None, 'current_memories': None},
        'memory_search': {'pending_updates': None, 'failed_updates': None},
        'models': {},
    })
    refusals = read_refusals()
    # A breach refuses every read of memory and documents, so nothing else is
    # read while it lasts.
    breach = next((refusal for refusal in refusals if refusal.refuses == 'reads'), None)
    if breach is not None:
        report.refused(breach)
    else:
        read_service(report, refusals, offer_cleanup=offer_cleanup)
        read_figures(report, telemetry=telemetry)
    # The outcome describes the service; a review queue that could not be read does not change it.
    service_problems = bool(report.notices)
    if telemetry and breach is None:
        report.packet['recall_returns'] = recall_returns(report) if report.readiness['memory'] == 'ready' else None
    read_queues(report, blocks, page or QueuePage(), unreadable=_unreadable(report, breached=breach is not None))
    if report.notices:
        report.packet['notices'] = report.notices
    _settle(report, breached=breach is not None, problems=service_problems)
    return PendingToolResult(report.packet, meta={HEALTH_READINESS_META_KEY: _readiness(report).as_metadata()})


def _unreadable(report: Report, *, breached: bool) -> str | None:
    """Why no review queue can be read, or None when each can be tried."""
    if breached:
        return 'an integrity check is refusing reads'
    if report.readiness['memory'] == 'locked':
        return 'the memory store is locked'
    return None if report.index_path is not None else 'no readable index holds the support judgments'


def _settle(report: Report, *, breached: bool, problems: bool) -> None:
    """The outcome: unavailable when neither memory nor the index can serve, degraded on any service problem."""
    from daecore.server.scoping import memory_only_home

    index, memory_ready = report.readiness['index'], report.readiness['memory'] == 'ready'
    # A memory-only setup's missing index degrades nothing, yet it serves nothing either.
    no_index_needed = not breached and memory_only_home() and index == 'missing'
    if no_index_needed:
        report.packet['content']['corpus_chunks'] = 0  # No workspace, so no passage recall can return.
    if breached or not memory_ready and index != 'ready':
        report.packet['outcome'] = 'unavailable'
    elif problems or not memory_ready or index != 'ready' and not no_index_needed:
        report.packet['outcome'] = 'degraded'


def _readiness(report: Report) -> HealthReadiness:
    index = report.readiness['index']
    counted = report.profile is not None and index in {'ready', 'building'}
    return HealthReadiness(memory=report.readiness['memory'], index=index,
                           chunk_count=report.profile.chunk_count if counted else 0)
