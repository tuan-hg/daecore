"""Mutation outcome facts and related-memory previews for saved results."""

from daecore.memory.records.annotations import annotation_previews, note_preview_block
from daecore.time_utils import UTC_CALENDAR, Calendar

from . import packet_contracts as limits
from ._packet_render import (
    _rendered_prefix,
    _rendered_text_bytes,
)
from .packet_contracts import (
    AnnotationPacket,
    CitationsPacket,
    CorrectionPacket,
    MemoryNeighbor,
    RememberPacket,
    envelope,
)


def remember_packet(*, memory_id: str | None = None, memory_revision: str | None = None,
                    adoption_event_id: str | None = None, watched_files=(), notices=(), **status) -> RememberPacket:
    packet = envelope('remember', **status)
    if memory_id is not None:
        packet['id'] = memory_id
    if memory_revision is not None:
        packet['memory_revision'] = memory_revision
    if adoption_event_id is not None:
        packet['adoption_event_id'] = adoption_event_id
    if watched_files:
        packet['watched_files'] = list(watched_files)
    if notices:
        packet['notices'] = list(notices)
    return packet


def memory_neighbors(found, *, near_duplicate_at: float, calendar: Calendar | None = None) -> list[MemoryNeighbor]:
    """Candidates to compare with a new memory, closest first: each with its edit token, closeness, save
    time and, when earlier, when its claim was first recorded, its opening, its note count, and a mark when
    it is close enough at ``near_duplicate_at`` to state the same claim.

    ``found`` holds ``(observation, cosine)`` pairs; ``calendar`` shows the times.
    """
    from daecore.memory.correction import first_recorded_at

    calendar = calendar or UTC_CALENDAR
    shown = []
    for observation, value in found:
        record = observation.record
        text = ' '.join(record.content.split())
        opening = text
        if _rendered_text_bytes(text) > limits.NEIGHBOR_EXCERPT_BYTES:
            opening = _rendered_prefix(text, limits.NEIGHBOR_EXCERPT_BYTES)
        item: MemoryNeighbor = {'id': record.id, 'memory_revision': observation.memory_revision,
                                'closeness': round(float(value), 2), 'recorded_at': calendar.show(record.created_at)}
        if (first := first_recorded_at(record)) < record.created_at:
            item['first_recorded_at'] = calendar.show(first)
        item['content'] = opening
        if opening != text:
            item['shortened'] = True
            item['original_chars'] = len(record.content)
        # Only the count: a candidate to compare is read whole with inspect.
        if (notes := note_preview_block(annotation_previews(record))) is not None:
            item['annotations'] = notes
        if value >= near_duplicate_at:
            item['near_duplicate'] = True
        shown.append(item)
    return shown


def correction_packet(tool: str, *, correction_id: str | None = None, target_ids=(),
                      memory_id: str | None = None, restored=(),
                      retired=(), citations_removed=(), notices=(), carried=None, watched_files=(),
                      memory_revisions=None, removed_count=None, blockers=(), blockers_total=None, next_calls=(),
                      **status) -> CorrectionPacket:
    packet = envelope(tool, **status)
    if correction_id is not None:
        packet['correction_id'] = correction_id
    if memory_id is not None:
        packet['id'] = memory_id
    if memory_revisions:
        revisions = dict(memory_revisions)
        if memory_id in revisions:
            packet['memory_revision'] = revisions.pop(memory_id)
        if revisions:
            packet['memory_revisions'] = revisions
    if packet['ok'] and packet['outcome'] in {'retired', 'replaced', 'merged'}:
        packet['retired'] = list(target_ids)
    if restored:
        packet['restored'] = list(restored)
    if removed_count is not None:
        packet['removed_count'] = removed_count
    if retired:
        packet['retired'] = list(retired)
    if citations_removed:
        packet['citations_removed'] = list(citations_removed)
    if carried is not None and packet['ok']:
        # What a correction that named no citations carried, and what it let go and why.
        carried_ids, dropped = carried
        packet['citations_carried'] = list(carried_ids)
        packet['citations_dropped'] = [dict(entry) for entry in dropped]
    if watched_files:
        packet['watched_files'] = list(watched_files)
    if blockers:
        # An undo refused because saved work relies on the replacement.
        packet['blockers'] = [dict(blocker) for blocker in blockers]
        packet['blockers_total'] = blockers_total
    if next_calls:
        packet['next'] = [dict(call) for call in next_calls]
    if notices:
        packet['notices'] = list(notices)
    return packet


def citations_packet(*, memory_id: str | None = None, memory_revision: str | None = None,
                     added=(), removed=(), reasserted=(), edited=(), active_citations: int | None = None,
                     watched_files=(), notices=(), **status) -> CitationsPacket:
    packet = envelope('update_citations', **status)
    if memory_id is not None and packet['ok']:
        packet['id'] = memory_id
    if memory_revision is not None:
        packet['memory_revision'] = memory_revision
    if packet['ok']:
        packet['added'] = list(added)
        packet['removed'] = list(removed)
        packet['reasserted'] = list(reasserted)
        packet['edited'] = [{'from': change['from'], 'to': change['to']} for change in edited]
    if active_citations is not None:
        packet['active_citations'] = active_citations
    if watched_files:
        packet['watched_files'] = list(watched_files)
    if notices:
        packet['notices'] = list(notices)
    return packet


def annotation_packet(*, memory_id: str | None = None, note_id: str | None = None, active_notes: int | None = None,
                      memory_revision: str | None = None, notes=(), references=None, still_flagged=None,
                      **status) -> AnnotationPacket:
    packet = envelope('annotate_memory', **status)
    if references is not None:
        packet['references'] = list(references)
    if still_flagged is not None:
        packet['still_flagged'] = still_flagged
    if memory_id is not None and packet['ok']:
        packet['id'] = memory_id
    if memory_revision is not None:
        packet['memory_revision'] = memory_revision
    if note_id is not None:
        packet['note_id'] = note_id
    if active_notes is not None:
        packet['active_notes'] = active_notes
    if notes:
        packet['notes'] = [dict(note) for note in notes]
    return packet
