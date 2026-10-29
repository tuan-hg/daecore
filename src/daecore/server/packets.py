"""Self-contained MCP JSON packages, validated before serialization.

Each tool sends one text block containing its complete JSON response. Evidence
and its metadata travel together; there is no competing structuredContent copy.
Return annotations remain the internal schema authority. The execution guard
supplies the schema and admission clock, including on answered failures.

A failed packet is ``refused`` (the agent must change its request) or
``error`` (Daecore failed), with flat ``code``, ``error``, ``retryable``,
``by`` and optional ``action`` fields; the reply renders them as one ``error``
object. Runtime refusals before tool execution remain typed MCP protocol
errors.
"""
import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import get_type_hints

from daecore.server.rendering import ReplyView, capture_view
from daecore.server.reply_contracts import validate_result

from ._packet_render import _text_tool_result
from ._packet_render import (
    recall_delivery_size as recall_delivery_size,
)
from ._packet_render import (
    reply_body as reply_body,
)
from ._packet_render import (
    serialized_size as serialized_size,
)
from ._packet_render import (
    shortened_references as shortened_references,
)
from ._read_packets import (
    activity_packet as activity_packet,
)
from ._read_packets import (
    browse_packet as browse_packet,
)
from ._read_packets import (
    explore_packet as explore_packet,
)
from ._read_packets import (
    fitted_browse_packet as fitted_browse_packet,
)
from ._read_packets import (
    stats_packet as stats_packet,
)
from ._recall_packet import (
    recall_error_packet as recall_error_packet,
)
from ._recall_packet import (
    recall_packet as recall_packet,
)
from ._write_packets import (
    annotation_packet as annotation_packet,
)
from ._write_packets import (
    citations_packet as citations_packet,
)
from ._write_packets import (
    correction_packet as correction_packet,
)
from ._write_packets import (
    memory_neighbors as memory_neighbors,
)
from ._write_packets import (
    remember_packet as remember_packet,
)
from .packet_contracts import (
    BROWSE_BUDGET_BYTES as BROWSE_BUDGET_BYTES,
)
from .packet_contracts import (
    CHRONOLOGY_EXCERPT_CHARS as CHRONOLOGY_EXCERPT_CHARS,
)
from .packet_contracts import (
    EXPLORE_PACKET_BUDGET_BYTES as EXPLORE_PACKET_BUDGET_BYTES,
)
from .packet_contracts import (
    FAILURE_OUTCOMES as FAILURE_OUTCOMES,
)
from .packet_contracts import (
    NEIGHBOR_EXCERPT_BYTES as NEIGHBOR_EXCERPT_BYTES,
)
from .packet_contracts import (
    RECALL_METADATA_TARGET_BYTES as RECALL_METADATA_TARGET_BYTES,
)
from .packet_contracts import (
    REQUEST_CODES as REQUEST_CODES,
)
from .packet_contracts import (
    ActivityItem as ActivityItem,
)
from .packet_contracts import (
    ActivityPacket as ActivityPacket,
)
from .packet_contracts import (
    AnnotationPacket as AnnotationPacket,
)
from .packet_contracts import (
    ArchiveCounts as ArchiveCounts,
)
from .packet_contracts import (
    AttributionWindow as AttributionWindow,
)
from .packet_contracts import (
    BrowseFullText as BrowseFullText,
)
from .packet_contracts import (
    BrowseItem as BrowseItem,
)
from .packet_contracts import (
    BrowsePacket as BrowsePacket,
)
from .packet_contracts import (
    CallWindow as CallWindow,
)
from .packet_contracts import (
    Capacity as Capacity,
)
from .packet_contracts import (
    CitationsPacket as CitationsPacket,
)
from .packet_contracts import (
    ContentCounts as ContentCounts,
)
from .packet_contracts import (
    CorrectionPacket as CorrectionPacket,
)
from .packet_contracts import (
    CurrentMemoryState as CurrentMemoryState,
)
from .packet_contracts import (
    EvidenceItem as EvidenceItem,
)
from .packet_contracts import (
    ExploreItem as ExploreItem,
)
from .packet_contracts import (
    ExploreLink as ExploreLink,
)
from .packet_contracts import (
    ExploreOutline as ExploreOutline,
)
from .packet_contracts import (
    ExploreOutlineEntry as ExploreOutlineEntry,
)
from .packet_contracts import (
    ExplorePacket as ExplorePacket,
)
from .packet_contracts import (
    FaultWindowSnapshot as FaultWindowSnapshot,
)
from .packet_contracts import (
    HealthCitations as HealthCitations,
)
from .packet_contracts import (
    HealthPacket as HealthPacket,
)
from .packet_contracts import (
    HealthWindows as HealthWindows,
)
from .packet_contracts import (
    IndexHealth as IndexHealth,
)
from .packet_contracts import (
    InspectionPacket as InspectionPacket,
)
from .packet_contracts import (
    InspectionPayload as InspectionPayload,
)
from .packet_contracts import (
    LinkSummary as LinkSummary,
)
from .packet_contracts import (
    LinkSummaryItem as LinkSummaryItem,
)
from .packet_contracts import (
    MemoryNeighbor as MemoryNeighbor,
)
from .packet_contracts import (
    MemorySearchHealth as MemorySearchHealth,
)
from .packet_contracts import (
    ModelHealth as ModelHealth,
)
from .packet_contracts import (
    MutationPacket as MutationPacket,
)
from .packet_contracts import (
    MutationRetry as MutationRetry,
)
from .packet_contracts import (
    NoteHandle as NoteHandle,
)
from .packet_contracts import (
    Notice as Notice,
)
from .packet_contracts import (
    PendingEvidence as PendingEvidence,
)
from .packet_contracts import (
    Readiness as Readiness,
)
from .packet_contracts import (
    RecallPacket as RecallPacket,
)
from .packet_contracts import (
    RecallWindow as RecallWindow,
)
from .packet_contracts import (
    RememberPacket as RememberPacket,
)
from .packet_contracts import (
    RerankObjective as RerankObjective,
)
from .packet_contracts import (
    RerankWindow as RerankWindow,
)
from .packet_contracts import (
    SelectorHealth as SelectorHealth,
)
from .packet_contracts import (
    StagePercentiles as StagePercentiles,
)
from .packet_contracts import (
    StatsPacket as StatsPacket,
)
from .packet_contracts import (
    StorageHealth as StorageHealth,
)
from .packet_contracts import (
    ToolPacket as ToolPacket,
)
from .packet_contracts import (
    envelope as envelope,
)
from .packet_contracts import (
    exception_outcome as exception_outcome,
)
from .packet_contracts import (
    failure_outcome as failure_outcome,
)
from .packet_contracts import (
    failure_text as failure_text,
)


@dataclass
class PendingToolResult:
    """Worker result awaiting final timing and serialization by the tool guard.

    The optional callback binds recall credit to the exact serialized response;
    only successful transport delivery can subsequently grant that credit.
    ``audit`` holds the content-free facts only the tool body knows, such as
    how many records it read; the request middleware writes them into the
    call's one audit row. ``view`` is what the reply depends on beyond the
    packet: the sections asked for and the workspace a request resolved to.
    """

    packet: dict
    meta: dict | None = None
    on_serialized: Callable[[str], None] | None = None
    audit: dict | None = None
    view: ReplyView | None = None
    publication_stamp: object | None = None

    def __post_init__(self) -> None:
        self.view = capture_view(self.view)

    def validate(self, function) -> None:
        validate_result(self.packet, get_type_hints(function)['return'], label='Tool response')

    def serialize(self, started: float):
        """Stamp processing time immediately before producing the single JSON body."""
        from daecore.memory.publication import current_stamp

        publication = self.publication_stamp or current_stamp()
        self.view = replace(capture_view(self.view), publication_ticket=publication is not None)
        self.packet['duration_ms'] = round((time.perf_counter() - started) * 1000, 1)
        body = reply_body(self.packet, self.view)
        from daecore.server.publication import PUBLICATION_META_KEY, issue_ticket
        from daecore.server.tool_inventory import write_audit_tools

        if self.packet.get('code') == 'correction_recovery_pending':
            fallback = envelope(self.packet['tool'], outcome='error', ok=False, code='correction_recovery_pending',
                                retryable=True, error='The cancellation was accepted and requires forward recovery.',
                                action='Retry the identical cancellation; if recovery fails again, run `daecore doctor`.',
                                duration_ms=self.packet['duration_ms'])
        elif self.packet.get('outcome') == 'refused' and self.packet['tool'] in write_audit_tools():
            fallback = envelope(self.packet['tool'], outcome='refused', ok=False,
                                code=self.packet.get('code'), retryable=self.packet.get('retryable', False),
                                error='The request was refused. Its details are no longer available for publication.',
                                action='Inspect current state before changing the request.',
                                by=self.packet.get('by'), duration_ms=self.packet['duration_ms'])
            if 'retry' in self.packet:
                fallback['retry'] = {'replayed': self.packet['retry']['replayed'], 'result_availability': 'unavailable'}
        elif self.packet.get('ok') and 'retry' in self.packet:
            fallback = envelope(self.packet['tool'], outcome=self.packet['outcome'], duration_ms=self.packet['duration_ms'])
            fallback['retry'] = {'replayed': self.packet['retry']['replayed'], 'result_availability': 'unavailable'}
        elif self.packet['tool'] in write_audit_tools():
            fallback = envelope(self.packet['tool'], outcome='error', ok=False, code='mutation_outcome_unconfirmed',
                                retryable=True, error='The prepared response cannot be disclosed. A write may have committed.',
                                action='Retry the identical call within its one-hour retry window; afterward, inspect current state first.',
                                duration_ms=self.packet['duration_ms'])
        else:
            fallback = envelope(self.packet['tool'], outcome='error', ok=False, code='content_publication_changed',
                                retryable=True, error='The prepared evidence is no longer available for publication.',
                                action='Repeat the read to obtain current evidence.', duration_ms=self.packet['duration_ms'])
        ticket = issue_ticket(body, reply_body(fallback), stamp=publication,
                              replacement_is_error=not fallback['ok'])
        meta = {**(self.meta or {}), PUBLICATION_META_KEY: ticket} if ticket is not None else self.meta
        result = _text_tool_result(body, ok=self.packet['ok'], meta=meta)
        if self.on_serialized is not None:
            self.on_serialized(body)
        return result


def inspection_result(*, outcome: str, duration_ms: float, ok: bool = True,
                      code: str | None = None, error: str | None = None, action: str | None = None,
                      inspection: dict | None = None, notices=(), retryable: bool = False):
    """One inspection package.

    A served record object carries its own ``id``; the envelope does not
    repeat it, and a failure never echoes what was asked.
    """
    packet = envelope('inspect', outcome=outcome, ok=ok, code=code, error=error,
                      retryable=retryable, action=action, duration_ms=duration_ms)
    if notices:
        packet['notices'] = list(notices)
    if ok:
        details = deepcopy(inspection or {})
        details.pop('id', None)
        record = details.get('record')
        if record and record.get('metadata') == {}:
            record.pop('metadata')
        packet['inspection'] = details
    return PendingToolResult(packet)


__all__ = [
    'ActivityPacket', 'AnnotationPacket', 'BrowseItem', 'BrowsePacket', 'CitationsPacket', 'CorrectionPacket',
    'ExploreItem', 'ExploreLink', 'ExplorePacket', 'HealthPacket', 'InspectionPacket', 'RecallPacket',
    'RememberPacket', 'StatsPacket',
    'ToolPacket', 'activity_packet', 'annotation_packet', 'browse_packet', 'citations_packet',
    'correction_packet', 'envelope', 'exception_outcome', 'explore_packet', 'failure_text', 'inspection_result',
    'memory_neighbors', 'recall_error_packet',
    'recall_packet', 'remember_packet', 'reply_body', 'stats_packet', 'PendingToolResult',
]
