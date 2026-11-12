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
                    citations_revision: str | None = None,
                    adoption_event_id: str | None = None, retirement: dict | None = None,
                    notices=(), neighbors=(), **status) -> RememberPacket:
    packet = envelope('remember', **status)
    if memory_id is not None:
        packet['id'] = memory_id
    if memory_revision is not None:
        packet['memory_revision'] = memory_revision
    if citations_revision is not None:
        packet['citations_revision'] = citations_revision
    if adoption_event_id is not None:
        packet['adoption_event_id'] = adoption_event_id
    if retirement is not None:
        packet['retirement'] = retirement
    if neighbors:
        packet['neighbors'] = list(neighbors)
    if notices:
        packet['notices'] = list(notices)
    return packet


def memory_neighbors(records, closeness=(), *, calendar: Calendar | None = None) -> list[MemoryNeighbor]:
    """Candidates to compare with a new memory: id, closeness, save time, opening words and note count.

    ``closeness`` is each record's cosine similarity to the new memory, in
    order. A replayed save lists its neighbors as they read now, without it.
    ``calendar`` shows the save times.
    """
    calendar = calendar or UTC_CALENDAR
    records = list(records)
    shown = []
    for observation, value in zip(records, closeness or (None,) * len(records), strict=True):
        record = observation.record
        text = ' '.join(record.content.split())
        opening = text
        if _rendered_text_bytes(text) > limits.NEIGHBOR_EXCERPT_BYTES:
            opening = _rendered_prefix(text, limits.NEIGHBOR_EXCERPT_BYTES)
        item: MemoryNeighbor = {'id': record.id, 'memory_revision': observation.memory_revision}
        if value is not None:
            item['closeness'] = round(float(value), 2)
        item.update(recorded_at=calendar.show(record.created_at), content=opening)
        if opening != text:
            item['shortened'] = True
        # Only the count: a candidate to compare is read whole with inspect.
        if (notes := note_preview_block(annotation_previews(record))) is not None:
            item['annotations'] = notes
        shown.append(item)
    return shown


def correction_packet(tool: str, *, correction_id: str | None = None, target_ids=(),
                      memory_id: str | None = None, citations_revision: str | None = None, restored=(),
                      retired=(), citations_removed=(), notes_left=None, notices=(), carried=None,
                      memory_revisions=None, removed_count=None, **status) -> CorrectionPacket:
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
    if citations_revision is not None:
        packet['citations_revision'] = citations_revision
    if packet['ok'] and packet['outcome'] in {'retired', 'replaced', 'merged'}:
        packet['retired'] = list(target_ids)
        if notes_left:
            packet['notes_left'] = dict(notes_left)
    if restored:
        packet['restored'] = list(restored)
    if removed_count is not None:
        packet['removed_count'] = removed_count
    if retired:
        packet['retired'] = list(retired)
    if citations_removed:
        packet['citations_removed'] = list(citations_removed)
    if carried is not None and packet['ok']:
        # What a correction that named no citations carried, and what it let go.
        packet['citations_carried'], packet['citations_dropped'] = (list(ids) for ids in carried)
    if notices:
        packet['notices'] = list(notices)
    return packet


def citations_packet(*, memory_id: str | None = None, memory_revision: str | None = None,
                     citations_revision: str | None = None,
                     added=(), removed=(), reasserted=(), edited=(), notices=(), **status) -> CitationsPacket:
    packet = envelope('update_citations', **status)
    if memory_id is not None and packet['ok']:
        packet['id'] = memory_id
    if memory_revision is not None:
        packet['memory_revision'] = memory_revision
    if citations_revision is not None:
        packet['citations_revision'] = citations_revision
    if packet['ok']:
        packet['added'] = list(added)
        packet['removed'] = list(removed)
        packet['reasserted'] = list(reasserted)
        packet['edited'] = [{'from': change['from'], 'to': change['to']} for change in edited]
    if notices:
        packet['notices'] = list(notices)
    return packet


def annotation_packet(*, memory_id: str | None = None, note_id: str | None = None,
                      note_revision: str | None = None, active_notes: int | None = None,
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
    if note_revision is not None:
        packet['note_revision'] = note_revision
    if active_notes is not None:
        packet['active_notes'] = active_notes
    if notes:
        packet['notes'] = [dict(note) for note in notes]
    return packet
