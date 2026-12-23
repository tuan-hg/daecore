"""The three views inspect gives of one item: its evidence, the links around it, or one correction."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from daecore import read_posture
from daecore.memory.records.revisions import MemoryRevisionError, require_observed_revision
from daecore.server.notices import tool_notices
from daecore.server.packets import PendingToolResult, failure_outcome, inspection_result
from daecore.server.refusals import DOCTOR, InvalidField
from daecore.server.rendering import ReplyView, reply_view
from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError

logger = logging.getLogger(__name__)
# Codes of a read Daecore failed, not one the agent must change.
_DAECORE_FAILURES = frozenset({
    'inspection_unavailable', 'inspection_invalid', 'memory_store_integrity', 'workspace_registry_unavailable',
})


@dataclass(frozen=True, slots=True)
class ItemRequest:
    """One item as inspect was asked for it, and when."""

    reference: str
    cursor: str | None
    memory_revision: str | None
    started: float

    def reply(self, *, records_read: int | None = None, **facts) -> PendingToolResult:
        """The reply these facts make, with the time the read took and how many records it read, where that is counted."""
        result = inspection_result(duration_ms=(time.perf_counter() - self.started) * 1000, **facts)
        if records_read is not None:
            result.audit = {'records_read': records_read}
        return result

    def require_expected(self, memory_revision: str | None) -> None:
        """Refuse a memory that is no longer as the caller read it."""
        require_observed_revision(memory_revision, self.memory_revision)


def _log_unreadable(what: str) -> None:
    if not read_posture.active():
        logger.exception(what)


def correction_view(asked: ItemRequest) -> PendingToolResult:
    """One correction as its retained history states it, or the refusal naming why not."""
    from daecore.evidence_identity import EvidenceIdentityError
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.evidence_inspection import inspect_correction
    from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
    from daecore.server.lifecycle import get_context
    from daecore.server.reply_views import InspectionExtras
    from daecore.time_utils import calendar as process_calendar

    try:
        payload = inspect_correction(get_context().memory_store(prepare=False), str(asked.reference).strip())
    except EvidenceIdentityError as exc:
        # Malformed, unknown or ambiguous: each cause carries its own code.
        return asked.reply(outcome='refused', ok=False, code=exc.code, error=str(exc), records_read=0)
    except (CorrectionHistoryError, MemoryStoreIntegrityError):
        _log_unreadable('inspect correction history is unreadable')
        return asked.reply(outcome='error', ok=False, code='memory_store_integrity',
                           error='Stored correction history could not be read.', records_read=0)
    result = asked.reply(outcome='served', inspection=payload, records_read=1)
    result.view = ReplyView(include=frozenset(), inspection=InspectionExtras(), calendar=process_calendar())
    return result


def evidence_view(asked: ItemRequest, sections: frozenset[str], *, body: bool) -> PendingToolResult:
    """The item's evidence with the sections asked for, or the refusal naming why not."""
    from daecore.retrieval.contracts import RetrievalContractError, RetrievalRequest
    from daecore.server.reads.inspection_pages import InspectionPager
    from daecore.server.reads.pagination import PageError

    def refused(code: str, error: str, *, records_read: int = 0, **details) -> PendingToolResult:
        # Only a store that cannot serve the read, or a read that breaks its own
        # contract, is Daecore's failure.
        return asked.reply(outcome='error' if code in _DAECORE_FAILURES else 'refused', ok=False, code=code,
                           error=error, records_read=records_read, **details)

    try:
        pager = InspectionPager(asked.reference, sections, asked.cursor, body=body)
        request = RetrievalRequest.inspect(asked.reference, include_bodies=pager.include_bodies,
                                           cursor=pager.events_cursor)
    except PageError as exc:
        return refused(exc.code, str(exc), field=exc.field)
    except RetrievalContractError as exc:
        return refused('invalid_id', str(exc))
    result = _read_evidence(asked, request, pager, refused)
    if result.packet['ok']:
        try:
            pager.pack(result)
        except PageError as exc:
            return refused(exc.code, str(exc), field=exc.field, records_read=1)
    return result


def _read_evidence(asked: ItemRequest, request, pager, refused) -> PendingToolResult:
    """What the item's stores hold for ``request``, before its page is cut to size."""
    from daecore.evidence_identity import EvidenceIdentityError
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.evidence_inspection import InvalidContinuation, StaleEvidenceReference
    from daecore.retrieval.contracts import RetrievalContractError
    from daecore.server.reads.execution import InspectionUnavailable, execute_inspection
    from daecore.server.reads.inspection import read_inspection_extras
    from daecore.server.scoping import WorkspaceRegistryUnavailable
    from daecore.time_utils import calendar as process_calendar

    calendar = process_calendar()
    try:
        execution = execute_inspection(
            request, show=calendar.show, lineage_after=pager.lineage_after, sections=pager.sections,
            delivery_cursor=pager.delivery_cursor, first_page=pager.page is None,
            bodies_after=pager.bodies_after, bodies_limit=pager.bodies_limit,
        )
        payload = execution.response.inspection or {}
        asked.require_expected((payload.get('record') or {}).get('memory_revision'))
        extras = read_inspection_extras(payload, names=execution.project_names)
    except MemoryRevisionError as exc:
        return refused(exc.code, str(exc), field=exc.field)
    except InspectionUnavailable as exc:
        return refused('inspection_unavailable', str(exc), retryable=True)
    except (WorkspaceRegistryUnavailable, InvalidContinuation, EvidenceIdentityError, StaleEvidenceReference) as exc:
        # Each cause carries its own code: malformed, unknown, ambiguous or no longer current.
        return refused(exc.code, str(exc))
    except RetrievalContractError as exc:
        return refused('inspection_invalid', str(exc))
    except MemoryStoreIntegrityError:
        _log_unreadable('inspect memory history is unreadable')
        return refused('memory_store_integrity', 'Stored memory history could not be read.')
    result = asked.reply(outcome='served', inspection=payload, records_read=1,
                         notices=tool_notices(_evidence_notices(payload, pager.sections)))
    result.view = ReplyView(include=pager.sections, body=pager.shows_body, inspection=extras, calendar=calendar)
    return result


def _evidence_notices(payload: dict, sections: frozenset[str]) -> list[str]:
    from daecore.memory.evidence_inspection import OWNED_ONLY_SECTIONS

    notices = []
    # The default view leaves delivery history out; a read that failed is
    # unknown, not empty, so it is reported wherever the history is.
    if (payload.get('delivered_queries') or {}).get('unavailable') is True:
        notices.append('delivered_queries_unavailable')
    if (payload.get('context') or {}).get('unavailable'):
        notices.append('source_context_unavailable')
    # Asked of an imported memory, a section only owned memory has returns nothing; say why.
    if payload.get('lane') == 'mirrored_memory' and sections & set(OWNED_ONLY_SECTIONS):
        notices.append('sections_not_applicable')
    return notices


def links_view(asked: ItemRequest, *, workspaces, ctx) -> PendingToolResult:
    """One page of the links around the item, or the refusal naming why not."""
    from daecore.evidence_identity import EvidenceIdentityError
    from daecore.server.attribution import request_cwd
    from daecore.server.reads.link_walks import WalkRootError
    from daecore.server.reads.links import LinkReadError, reader_access
    from daecore.storage.database import ReadPoolRetired

    notices = []

    def failed(outcome: str, code: str, error: str, **details) -> PendingToolResult:
        return asked.reply(outcome=outcome, ok=False, code=code, error=error, notices=notices, **details)

    try:
        access, notices = reader_access(workspaces, cwd=request_cwd(ctx))
    except (LinkReadError, InvalidField) as exc:
        return failed(failure_outcome(exc.code), exc.code, str(exc), field=exc.field)
    try:
        page = _link_page(asked, access)
    except MemoryRevisionError as exc:
        return failed('refused', exc.code, str(exc), field=exc.field)
    except LinkReadError as exc:
        return failed(failure_outcome(exc.code), exc.code, str(exc), field=exc.field, retryable=exc.retryable)
    except (WalkRootError, EvidenceIdentityError) as exc:
        return failed('refused', exc.code, str(exc))
    except ReadPoolRetired as exc:
        return failed('error', 'retrieval_changed', str(exc), retryable=True)
    except (SchemaMismatchError, EmbedderMismatchError):
        raise  # An unusable index refuses every tool with the same index-fault answer.
    except Exception:  # noqa: BLE001 - the refusal names the lane; the log keeps the diagnosis
        _log_unreadable('inspect link view failed')
        # Unlike an index that is briefly unavailable, an unexpected fault needs the operator.
        return failed('error', 'links_unavailable', 'links could not be read', action=DOCTOR.action, by=DOCTOR.by)
    # A page's own notices are the reply's, beside those its access gave.
    notices = [*notices, *page.pop('notices', ())]
    result = asked.reply(outcome='served', notices=notices, records_read=len(page['items']),
                         inspection={'kind': 'link_inspection', 'lane': 'links', 'links': page})
    result.view = reply_view(workspaces, access.workspaces)
    return result


def _link_page(asked: ItemRequest, access) -> dict:
    from daecore.evidence_identity import EvidenceKind, require_kind
    from daecore.server.lifecycle import get_context
    from daecore.server.reads.link_inspection import inspect_links
    from daecore.server.reads.links import LinkReadError

    reference = str(asked.reference)
    # The same kind gate as the evidence view, so a wrong-kind id is invalid in both.
    require_kind(reference, {EvidenceKind.MEMORY, EvidenceKind.IMPORTED, EvidenceKind.CORPUS, EvidenceKind.DOCUMENT},
                 operation='link inspection')
    searcher = get_context().searcher(allow_build=False)
    if searcher is None:
        raise LinkReadError('links_unavailable', 'the search index is not available; retry shortly', retryable=True)
    page = inspect_links(reference, cursor=asked.cursor, searcher=searcher,
                         store=get_context().memory_store(prepare=False), access=access)
    asked.require_expected(page['of'].get('memory_revision'))
    return page


__all__ = ['ItemRequest', 'correction_view', 'evidence_view', 'links_view']
