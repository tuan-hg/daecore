"""Fit recall metadata and evidence without changing selected identities or order."""

from copy import deepcopy

from daecore.memory.read_facts import show_note_times
from daecore.retrieval.presentation import (
    OPTIONAL_METADATA,
)
from daecore.server.rendering import ReplyView, capture_view
from daecore.stage_timings import stage
from daecore.time_utils import UTC_CALENDAR, Calendar

from . import packet_contracts as limits
from ._packet_render import (
    _delivery_content_size,
    _delivery_note_size,
    recall_delivery_size,
    recall_details,
    serialized_size,
)
from .packet_contracts import (
    RecallPacket,
    envelope,
    failure_outcome,
)

# What the agent reads about ranking: whether relevance was confirmed and, when
# the operator turned reranking off, that this is the chosen state. A
# confident or empty selection carries no label.
_SELECTION_LABELS = {
    'low_confidence_best_available': 'low_confidence',
    'reranker_not_configured': 'unconfirmed_no_reranker',
    'ranking_degraded': 'unconfirmed',
    'calibration_unavailable': 'unconfirmed',
    'calibration_rejected': 'unconfirmed',
    'ranking_invalid': 'unconfirmed',
}


def _recall_metadata_size(packet: dict, view: ReplyView | None) -> int:
    """Charge the items' details, excluding passage text, shown notes and automatic additions."""
    return serialized_size(recall_details(packet), view, automatic=False)


def recall_error_packet(code: str, error: str, *, retryable: bool = False, field: str | None = None,
                        duration_ms: float = 0.0) -> RecallPacket:
    return {
        **envelope('recall', outcome=failure_outcome(code), ok=False, code=code, error=error, retryable=retryable,
                   field=field, duration_ms=duration_ms),
        'returned': 0, 'items': [], 'notices': [],
    }


@stage('reply')
def recall_packet(*, response, bundle: dict, duration_ms: float, index_building: bool = False, notices=(),
                  next_calls=(), view: ReplyView | None = None,
                  calendar: Calendar | None = None, cursor: str | None = None, expansion_count: int = 0) -> RecallPacket:
    """Include the actual cursor offer when sizing the reply."""
    view = capture_view(view)
    notices = _reply_notices(response, notices, index_building and not bundle['items'])
    clock = calendar or view.calendar or UTC_CALENDAR
    items = [_recall_item(atom, clock) for atom in bundle['items']]
    selection = _SELECTION_LABELS.get(bundle['selection']['status'])
    # Ranking confidence lives in `selection` and reduced coverage in the
    # notices, so the outcome says whether any ranked matches came back.
    outcome = 'served' if items else 'empty'
    packet: RecallPacket = {
        **envelope('recall', outcome=outcome, duration_ms=duration_ms),
        'returned': len(items),
        **({'selection': selection} if selection else {}),
        'items': items, 'notices': notices,
    }
    _offer_page(packet, cursor, expansion_count)
    if next_calls:
        packet['next'] = list(next_calls)
    return _RecallFitter(packet, bundle, view).fit()


def _offer_page(packet, cursor, count):
    if cursor is None:
        return
    if count:
        packet['expansion'] = {'available': count, 'cursor': cursor}
    else:
        packet['continuation'] = cursor


def _reply_notices(response, notices, building):
    from daecore.server.notices import tool_notice

    result = [dict(notice) for notice in (*response.notices, *notices)]
    if building and not any(n['code'] == 'source_index_building' for n in result):
        result.append(tool_notice('source_index_building'))
    return result


def _recall_item(atom, clock):
    item = {**atom['presentation'], 'content': ''}
    if atom.get('also_in'):
        item['also_in'] = atom['also_in']
    if item.get('annotations'):
        # Detach this mutable preview from the composer's presentation.
        item['annotations'] = deepcopy(item['annotations'])
    return show_note_times(item, clock)


class _RecallFitter:
    """Fit one fixed selection, preserving disclosure as metadata and text trade space."""

    def __init__(self, packet, bundle, view):
        self.packet = packet
        self.bundle = bundle
        self.view = view
        self.all_items = packet['items']

    def fit_metadata(self):
        changed = False
        used = _recall_metadata_size(self.packet, self.view) + limits.DURATION_RESERVE_BYTES
        for field in OPTIONAL_METADATA:
            for item in reversed(self.all_items):
                if used <= limits.RECALL_METADATA_TARGET_BYTES:
                    break
                if field in item:
                    item.pop(field)
                    changed = self.packet['metadata_omitted'] = True
                    used = _recall_metadata_size(self.packet, self.view) + limits.DURATION_RESERVE_BYTES
        from daecore.retrieval.context_composer import (
            RESPONSE_BUDGET_BYTES,
            CompositionBudgetExceeded,
        )

        if used > RESPONSE_BUDGET_BYTES:
            raise CompositionBudgetExceeded('required recall metadata exceeds the response budget')
        return changed

    def fit(self):
        from daecore.server.rendering import seed_note_previews

        # Timing must not change excerpt boundaries or which metadata survives.
        # Size both budgets with a fixed clock value and the final-stamp reserve.
        duration = self.packet['duration_ms']
        self.packet['duration_ms'] = 0.0
        seed_note_previews(self.packet, self.view)
        # Each pass fits the notes again from these previews, as it fits the
        # passages again from the composed excerpts: room that removed details
        # free goes first to a note the pass before had to leave out.
        previews = [deepcopy(item.get('annotations')) for item in self.all_items]

        self.fit_metadata()
        delivered = list(zip(self.bundle['items'], self.all_items, strict=True))
        while True:
            # Every measure includes the suggested calls, so shortening an
            # excerpt pays for the call it adds in the same pass.
            _fit_evidence(self.packet, delivered, previews, self.view)
            # Shortening adds metadata. Bound those disclosures too, then reclaim
            # any room metadata removal freed for the original excerpts. Each
            # repeat removes optional metadata.
            if not self.fit_metadata():
                self.packet['duration_ms'] = duration
                return self.packet


def _fit_evidence(packet: dict, delivered: list[tuple[dict, dict]], previews: list[dict | None],
                  view: ReplyView | None) -> None:
    """Trim later notes, then excerpts, then leading notes, preserving every identity."""
    from daecore.retrieval.context_composer import (
        RESPONSE_BUDGET_BYTES,
        WHOLE_RANKS,
        CompositionBudgetExceeded,
    )
    from daecore.server.rendering import trim_note_preview

    items = _restore_previews(delivered, previews)
    whole = [item for item in items if item['rank'] <= WHOLE_RANKS]
    later = [item for item in items if item['rank'] > WHOLE_RANKS]
    passages = _composed_passages(delivered)
    while True:
        _place_passages(passages, items)
        used = recall_delivery_size(packet, view, automatic=False) + limits.DURATION_RESERVE_BYTES
        if used <= RESPONSE_BUDGET_BYTES:
            return
        over = used - RESPONSE_BUDGET_BYTES
        if _trim_later_notes(later, over):
            continue
        try:
            _shrink_excerpts(passages, over)
        except CompositionBudgetExceeded:
            if trim_note_preview(whole) is None:
                raise
            # A failed fit leaves some passages already shortened.
            passages = _composed_passages(delivered)


def _restore_previews(delivered, previews):
    items = [item for _atom, item in delivered]
    for item, preview in zip(items, previews, strict=True):
        if preview is not None:
            item['annotations'] = deepcopy(preview)
    return items


def _composed_passages(delivered):
    return [{'excerpt': atom['excerpt'], 'excerpt_exact': atom.get('excerpt_exact', True),
             'original_length': atom.get('original_length', len(atom['excerpt']))} for atom, _item in delivered]


def _place_passages(passages, items):
    for passage, item in zip(passages, items, strict=True):
        item.pop('content', None)
        item.pop('shortened', None)
        item.pop('original_chars', None)
        if not passage['excerpt_exact']:
            item['shortened'] = True
            item['original_chars'] = passage['original_length']
        item['content'] = passage['excerpt']


def _trim_later_notes(later, over):
    from daecore.server.rendering import trim_note_preview

    freed = 0
    while freed < over and (note := trim_note_preview(later)) is not None:
        freed += _delivery_note_size(note)
    return freed


def _shrink_excerpts(passages, over):
    from daecore.retrieval.context_composer import (
        CompositionBudgetExceeded,
        evidence_size,
        fit_excerpts,
    )

    evidence = evidence_size(passages, content_size=_delivery_content_size)
    if evidence <= 0:
        raise CompositionBudgetExceeded('required recall metadata exceeds the response budget')
    fit_excerpts(passages, evidence - over, content_size=_delivery_content_size)
