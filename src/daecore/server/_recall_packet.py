"""Fit recall metadata and evidence without changing selected identities or order."""

from daecore.memory.read_facts import MemoryReadFacts
from daecore.observability.timings import stage
from daecore.retrieval.presentation import (
    OPTIONAL_METADATA,
)
from daecore.server.rendering import ReplyView, capture_view
from daecore.time_utils import UTC_CALENDAR, Calendar, parse_time

from . import packet_contracts as limits
from ._packet_render import (
    _delivery_content_size,
    recall_delivery_size,
    serialized_size,
)
from .packet_contracts import (
    RecallPacket,
    envelope,
    failure_outcome,
)

# What the agent reads about ranking: whether relevance was confirmed and, for
# an installation without a reranker, that this is its normal state. A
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
    """Charge baseline metadata, excluding passage text and automatic additions."""
    def metadata(item):
        return {**item, 'content': ''}

    measured = {**packet, 'items': [metadata(item) for item in packet['items']]}
    if packet.get('pending'):
        measured['pending'] = [metadata(item) for item in packet['pending']]
    return serialized_size(measured, view, automatic=False)


def recall_error_packet(code: str, error: str, *, retryable: bool = False, duration_ms: float = 0.0) -> RecallPacket:
    return {
        **envelope('recall', outcome=failure_outcome(code), ok=False, code=code, error=error, retryable=retryable,
                   duration_ms=duration_ms),
        'returned': 0, 'items': [], 'notices': [],
    }


@stage('reply')
def recall_packet(*, response, bundle: dict, duration_ms: float, index_building: bool = False, notices=(),
                  next_step: str | None = None, view: ReplyView | None = None,
                  calendar: Calendar | None = None) -> RecallPacket:
    """Only agent-useful facts; diagnostics remain with the execution/health owners.

    ``next_step`` is the reply's ``next`` line, required metadata like a
    notice. Both bounds are fitted to the reply ``view`` renders, since that
    is what the agent receives, with note dates shown by ``calendar``.
    """
    from daecore.server.notices import tool_notice

    view = capture_view(view)
    notices = [dict(notice) for notice in (*response.notices, *notices)]
    if index_building and not bundle['items']:
        notices.append(tool_notice('source_index_building'))

    items = [_recall_item(atom, view, calendar) for atom in bundle['items']]
    notes_omitted = any(item.get('annotations') for item in items)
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
        packet['pending'] = [
            {'id': item['memory_id'], 'content': item['excerpt'], 'memory_revision': item['memory_revision'],
             **{key: item[key] for key in (*MemoryReadFacts.__annotations__, 'workspace_id', 'origin_workspace_ids')
                if item.get(key) is not None},
             **({'shortened': True, 'original_chars': item['original_length']}
                if not item.get('excerpt_exact', True) else {})}
            for item in bundle['pending']
        ]
    if next_step is not None:
        packet['next'] = next_step
    fitter = _RecallFitter(packet, bundle, view)

    if fitter.corrected or notes_omitted or any(item.get('shortened') or item.get('metadata_omitted')
                                         for item in (*items, *packet.get('pending', ()))):
        fitter.point_to_inspection()

    return fitter.fit()


def _recall_item(atom, view, calendar):
    item = {**atom['presentation'], 'content': ''}
    if item.get('annotations'):
        from daecore.memory.records.annotations import MORE_NOTES_HINT, latest_change_order

        # Detach this mutable preview from the composer's presentation.
        # The count is reused, not independently derived by the packet.
        item['annotations'] = {'total': item['annotations']['total'], 'items': [], 'hint': MORE_NOTES_HINT}
        clock = calendar or (view.calendar if view is not None else None) or UTC_CALENDAR
        item['details'] = {**item.get('details', {}), 'notes': [
            {**note, 'at': clock.show(parse_time(note['at']))}
            for note in latest_change_order(atom.get('annotations_summary') or [])]}
    return item


class _RecallFitter:
    """Fit one fixed selection, preserving disclosure as metadata and text trade space."""

    def __init__(self, packet, bundle, view):
        self.packet = packet
        self.bundle = bundle
        self.view = view
        self.all_items = packet['items']
        self.corrected = bool((bundle.get('focus_map') or {}).get('corrected'))

    def point_to_inspection(self):
        from daecore.retrieval.context_composer import INSPECTION_HINT

        # Only where something was replaced or left out: when every passage
        # and its metadata arrive whole, a pointer to inspection would only
        # suggest a call the evidence does not need.
        self.packet.setdefault('inspection_hint', (
            'Some results replace earlier memories; inspect(id) shows their retained correction history.'
            if self.corrected else INSPECTION_HINT
        ))

    def fit_metadata(self):
        from daecore.server.rendering import trim_note_preview

        changed = False
        used = _recall_metadata_size(self.packet, self.view) + limits.DURATION_RESERVE_BYTES
        while used > limits.RECALL_METADATA_TARGET_BYTES and trim_note_preview(self.packet):
            changed = True
            self.point_to_inspection()
            used = _recall_metadata_size(self.packet, self.view) + limits.DURATION_RESERVE_BYTES
        for field in OPTIONAL_METADATA:
            for item in reversed(self.all_items):
                if used <= limits.RECALL_METADATA_TARGET_BYTES:
                    break
                if field in item:
                    item.pop(field)
                    if field == 'recorded_at':
                        item.pop('time_basis', None)
                    changed = self.packet['metadata_omitted'] = True
                    self.point_to_inspection()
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

        self.fit_metadata()
        delivered = list(zip(self.bundle['items'], self.all_items, strict=True))
        while True:
            _fit_evidence(self.packet, delivered, self.view)
            if 'inspection_hint' not in self.packet and any(item.get('shortened') for item in self.all_items):
                self.point_to_inspection()
                continue
            # Shortening adds metadata. Bound those disclosures too, then reclaim
            # any room metadata removal freed for the original excerpts. Each
            # repeat adds the one hint or removes optional metadata.
            if not self.fit_metadata():
                self.packet['duration_ms'] = duration
                return self.packet


def _fit_evidence(packet: dict, delivered: list[tuple[dict, dict]], view: ReplyView | None) -> None:
    """Give the evidence what the metadata leaves of the whole response bound.

    The composer packed the evidence to the full bound. Whatever the metadata
    takes is taken back from the lowest ranks first, as the composer packs;
    each shortened passage says so with its original length, and no identity
    is dropped. The composed bundle itself is left as it was.
    """
    from daecore.retrieval.context_composer import (
        RESPONSE_BUDGET_BYTES,
        CompositionBudgetExceeded,
        evidence_size,
        fit_excerpts,
    )

    def excerpt(atom):
        # An excerpt the composer did not shorten is the passage itself.
        return {'excerpt': atom['excerpt'], 'excerpt_exact': atom.get('excerpt_exact', True),
                'original_length': atom.get('original_length', len(atom['excerpt']))}

    def with_content(passage, item):
        item.pop('content', None)
        item.pop('shortened', None)
        item.pop('original_chars', None)
        if not passage['excerpt_exact']:
            item['shortened'] = True
            item['original_chars'] = passage['original_length']
        item['content'] = passage['excerpt']

    passages = [excerpt(atom) for atom, _item in delivered]
    while True:
        for passage, (_atom, item) in zip(passages, delivered, strict=True):
            with_content(passage, item)
        excess = recall_delivery_size(packet, view, automatic=False) + limits.DURATION_RESERVE_BYTES - RESPONSE_BUDGET_BYTES
        if excess <= 0:
            return
        evidence = evidence_size(passages, content_size=_delivery_content_size)
        if evidence <= 0:
            raise CompositionBudgetExceeded('required recall metadata exceeds the response budget')
        # Each pass strictly shrinks the evidence, so the loop ends.
        fit_excerpts(passages, evidence - excess, content_size=_delivery_content_size)
