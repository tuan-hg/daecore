"""Fit recall metadata and evidence without changing selected identities or order."""

from copy import deepcopy

from daecore.memory.read_facts import MemoryReadFacts, show_note_times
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
                  calendar: Calendar | None = None, cursor: str | None = None) -> RecallPacket:
    """Only agent-useful facts; diagnostics remain with the execution/health owners.

    ``next_calls`` are recall's own suggestions, which lead the reply's
    ``next`` list. ``cursor`` continues to the ranked results this reply
    leaves out. Both bounds are fitted to the reply ``view`` renders, since
    that is what the agent receives, with note dates shown by ``calendar``.
    """
    from daecore.server.notices import tool_notice

    view = capture_view(view)
    notices = [dict(notice) for notice in (*response.notices, *notices)]
    if index_building and not bundle['items'] and not any(n['code'] == 'source_index_building' for n in notices):
        notices.append(tool_notice('source_index_building'))

    clock = calendar or view.calendar or UTC_CALENDAR
    items = [_recall_item(atom, clock) for atom in bundle['items']]
    selection = _SELECTION_LABELS.get(bundle['selection']['status'])
    # Ranking confidence lives in `selection` and reduced coverage in the
    # notices, so the outcome says only whether evidence came back.
    outcome = 'served' if items else 'empty'
    packet: RecallPacket = {
        **envelope('recall', outcome=outcome, duration_ms=duration_ms),
        'returned': len(items),
        **({'selection': selection} if selection else {}),
        'items': items, 'notices': notices,
    }
    if bundle.get('pending'):
        from daecore.evidence_dates import shown_date

        packet['pending'] = [show_note_times(
            {'id': item['memory_id'], 'content': item['excerpt'], 'memory_revision': item['memory_revision'],
             **shown_date(item, calendar),
             **{key: item[key] for key in (*MemoryReadFacts.__annotations__, 'workspace_id', 'origin_workspace_ids')
                if item.get(key) is not None},
             **({'shortened': True, 'original_chars': item['original_length']}
                if not item.get('excerpt_exact', True) else {})}, clock)
            for item in bundle['pending']
        ]
    if cursor is not None:
        packet['continuation'] = cursor
    if next_calls:
        packet['next'] = list(next_calls)
    return _RecallFitter(packet, bundle, view).fit()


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
    """Give the evidence what the metadata leaves of the whole response bound.

    Evidence is the passage text and the notes shown with it, which start
    from ``previews``. The composer packed the passages to the full bound, so
    whatever the metadata and the notes take is given back in this order:

    1. notes on the results ranked below the whole ones, lowest rank first;
    2. passage text, shortened from the lowest ranks as the composer packs;
    3. notes on the whole ranks, lowest rank first, once passage text has
       no more to give.

    So a note on a top result is shown before any lower result keeps excerpt
    text. A note is shown whole or left out, with its memory still counting
    it. Each shortened passage says so with its original length, and no
    identity is dropped. The composed bundle itself is left as it was.
    """
    from daecore.retrieval.context_composer import (
        RESPONSE_BUDGET_BYTES,
        WHOLE_RANKS,
        CompositionBudgetExceeded,
        evidence_size,
        fit_excerpts,
    )
    from daecore.server.rendering import trim_note_preview

    items = [item for _atom, item in delivered]
    # By rank, not position: a later page of one ranking holds no whole rank.
    whole = [item for item in items if item['rank'] <= WHOLE_RANKS]
    later = [item for item in items if item['rank'] > WHOLE_RANKS]
    for item, preview in zip(items, previews, strict=True):
        if preview is not None:
            item['annotations'] = deepcopy(preview)

    def composed():
        # An excerpt the composer did not shorten is the passage itself.
        return [{'excerpt': atom['excerpt'], 'excerpt_exact': atom.get('excerpt_exact', True),
                 'original_length': atom.get('original_length', len(atom['excerpt']))} for atom, _item in delivered]

    def excess(passages):
        for passage, item in zip(passages, items, strict=True):
            item.pop('content', None)
            item.pop('shortened', None)
            item.pop('original_chars', None)
            if not passage['excerpt_exact']:
                item['shortened'] = True
                item['original_chars'] = passage['original_length']
            item['content'] = passage['excerpt']
        return recall_delivery_size(packet, view, automatic=False) + limits.DURATION_RESERVE_BYTES - RESPONSE_BUDGET_BYTES

    passages = composed()
    # Each pass drops a note or strictly shrinks the passage text, so the loop ends.
    while (over := excess(passages)) > 0:
        # A dropped note frees at most its own size, so the reply is measured
        # again only once the notes dropped could have made room.
        freed = 0
        while freed < over and (note := trim_note_preview(later)) is not None:
            freed += _delivery_note_size(note)
        if freed:
            continue
        try:
            evidence = evidence_size(passages, content_size=_delivery_content_size)
            if evidence <= 0:
                raise CompositionBudgetExceeded('required recall metadata exceeds the response budget')
            fit_excerpts(passages, evidence - over, content_size=_delivery_content_size)
        except CompositionBudgetExceeded:
            if trim_note_preview(whole) is None:
                raise
            # A failed fit leaves some passages already shortened.
            passages = composed()
