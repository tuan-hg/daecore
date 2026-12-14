"""What a write's reply adds once its commit stands.

A new memory is shown the memories closest to it, each with how its
citations read, and the files it names without citing them; a memory that
already held the text shows its notes and support flags. A correction shows
the notes its retired memories keep, and a retirement whose reason names a
current memory shows how to link the two. Every write shows the links its
commit touched. None of it can fail the write: a step that cannot finish leaves the
reply without it and says so, and only the call's own expiry reaches the tool
boundary, whose reply says an identical retry is safe. A replayed call builds
it all again from the store as it reads now, so the replay ledger keeps none
of it.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager

from daecore import read_posture
from daecore.memory.records.annotations import notes_left
from daecore.request_deadline import ReadBudgetExceeded
from daecore.time_utils import parse_time

logger = logging.getLogger(__name__)

# A new memory's reply lists its closest current memories as candidates to
# compare. Calibrated 2026-10-15 on 54 known pairs (a replacement or a fix note
# beside the memory it updates): 49 ranked in the top three, and every one that
# did scored at least 0.44, while unrelated memories scored 0.27 at the median.
# The floor drops only clearly unrelated neighbors; a topically dense store
# leaves near-topic ones, which the agent judges. On 2026-11-15, over 50 saves,
# this list showed a related memory for 45 and recall's ranking for 26.
RELATED_SHOWN = 3
RELATED_MIN_COSINE = 0.40
# The probe returns more than it shows: the index can still hold memories that
# are held, retired or forgotten, and the saved memory itself once projected.
RELATED_CANDIDATES = 9
# The one step allowed a shorter clock than its call: optional, and after the save.
RELATED_SECONDS = 8.0


def complete_write_reply(packet: dict, *, store, context, cwd, calendar, on_ready=None) -> None:
    """Add to a successful write's reply what its commit needs beside it."""
    from daecore.server.reads.link_upkeep import add_mutation_link_summary

    if not packet['ok']:
        return
    if packet['tool'] == 'remember' and 'id' in packet:
        _remembered(packet, store=store, context=context, cwd=cwd, calendar=calendar, on_ready=on_ready)
    elif packet['tool'] == 'correct_memory' and packet.get('retired'):
        with _step(packet, 'notes_left_unavailable'):
            _notes_left(packet, store=store, calendar=calendar)
        if packet['outcome'] == 'retired':
            # Advice only: a check that cannot run leaves it out.
            with _step(packet, None):
                _named_successor(packet, store=store)
    with _step(packet, 'link_upkeep_unavailable'):
        add_mutation_link_summary(packet, store=store, context=context, cwd=cwd)


def _remembered(packet: dict, *, store, context, cwd, calendar, on_ready) -> None:
    """A new memory's closest memories and uncited files, or the notes and support of the memory that
    already held the text."""
    created = packet['outcome'] == 'created'
    record = None
    with _step(packet, 'related_memories_unavailable' if created else 'link_support_unavailable'):
        record = store.get(packet['id'])
    if record is None or not record.is_current:
        return
    if created:
        with _step(packet, 'related_memories_unavailable'):
            _related(packet, record, store=store, context=context, calendar=calendar, on_ready=on_ready)
        if packet.get('neighbors'):
            with _step(packet, 'link_support_unavailable'):
                _neighbor_citations(packet, cwd=cwd)
        # The nudge is advice; a check that cannot run leaves it out.
        with _step(packet, None):
            _uncited_files(packet, record, context=context)
    else:
        with _step(packet, 'link_support_unavailable'):
            _held(packet, record, cwd=cwd)


@contextmanager
def _step(packet: dict, unavailable: str | None):
    """One step after the commit: on failure, or when its read budget ends, the reply goes without it and
    says so with the ``unavailable`` notice."""
    try:
        yield
    except (ReadBudgetExceeded, Exception):
        if not read_posture.active():
            logger.warning('a step after the write could not run', exc_info=True)
        if unavailable is not None:
            from daecore.server.notices import tool_notice

            _notice(packet, tool_notice(unavailable))


def _notice(packet: dict, notice: dict) -> None:
    packet.setdefault('notices', []).append(notice)


def _related(packet: dict, record, *, store, context, calendar, on_ready) -> None:
    """The current memories closest to the new one, found within ``RELATED_SECONDS``."""
    from daecore.inference.execution import bounded_step
    from daecore.server._write_packets import memory_neighbors

    hints = context.config().memory
    if not hints.similar_memory_hints:
        return
    with bounded_step(RELATED_SECONDS) as end:
        _await_query_encoder(context, end)
        found = context.probe_similar_memory(record.content, limit=RELATED_CANDIDATES, on_ready=on_ready)
        shown = []
        for memory_id, cosine in found:
            if memory_id == record.id or cosine < RELATED_MIN_COSINE:
                continue
            # Read again now: a retired, held, erased or imported memory is never shown, and showing one is no
            # recall return.
            observation = store.observe(memory_id)
            if observation is not None and observation.record.is_current and observation.record.is_owned:
                shown.append((observation, cosine))
            if len(shown) == RELATED_SHOWN:
                break
    if listed := memory_neighbors(shown, near_duplicate_at=float(hints.similar_memory_threshold), calendar=calendar):
        packet['neighbors'] = listed


def _neighbor_citations(packet: dict, *, cwd) -> None:
    """Each listed memory's citation status as recall flags it, read for all of them at once, so a memory
    whose evidence changed is not compared as if it were settled."""
    from daecore.server.notices import tool_notice
    from daecore.server.reads.links import read_support

    listed = packet['neighbors']
    read = read_support([item['id'] for item in listed], {item['id']: item['memory_revision'] for item in listed},
                        workspaces='current', cwd=cwd)
    if read is None:
        _notice(packet, tool_notice('link_support_unavailable'))
        return
    for item in listed:
        if (status := read[0].get(item['id'], {}).get('status')) is not None:
            item['citation_status'] = status


def _await_query_encoder(context, end: float) -> None:
    """Wait for the query encoder while it warms up, until ``end``."""
    while context.similarity_warmup_pending():
        remaining = end - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError('the query encoder was still warming up')
        context.readiness.wait(min(0.1, remaining))


def _uncited_files(packet: dict, record, *, context) -> None:
    """The nudge for a memory whose text names files of its workspace but
    cites none, naming them. The index is read only for a body that writes
    links."""
    from daecore.server.notices import tool_notice
    from daecore.server.reads.links import uncited_files

    if record.workspace_id is None:
        return
    if files := uncited_files(record, workspace_id=record.workspace_id,
                              searcher=lambda: context.searcher(allow_build=False)):
        _notice(packet, {**tool_notice('files_mentioned_uncited'), 'files': list(files)})


def _notes_left(packet: dict, *, store, calendar) -> None:
    """The notes each memory the correction retired keeps, as they read now: none moves to its replacement."""
    left = notes_left(record for identity in packet['retired'] if (record := store.get(identity)) is not None)
    if left:
        packet['notes_left'] = {identity: {**block, **({'items': [
            {**item, 'at': calendar.show(parse_time(item['at']))} for item in block['items']]}
            if 'items' in block else {})} for identity, block in left.items()}


def _named_successor(packet: dict, *, store) -> None:
    """A retirement has no replacement, so nothing links the retired memory to one that took its place.
    When its reason names a current owned memory, that memory may be such a replacement: the reply says
    how to link the two. The reason stays prose: reading it here creates no link, and a memory it names
    only as evidence needs nothing."""
    from daecore.documents.links import written_links
    from daecore.evidence_identity import EvidenceIdentityError, EvidenceKind, abbreviate
    from daecore.memory.correction_state import review_retirement
    from daecore.memory.reference import resolve_record_reference

    target = packet['retired'][0]
    facts = review_retirement(store.database, target).facts
    if facts.get('correction_id') != packet['correction_id']:
        return  # A replayed call: the memory was restored, or retired again for another reason.
    for link in written_links(facts.get('reason') or '', markdown_text=False, id_mentions=True):
        if link.target_kind != 'id':
            continue
        try:
            named = resolve_record_reference(store, link.target, expected=EvidenceKind.MEMORY,
                                             operation='correction reason')
        except EvidenceIdentityError:
            continue
        record = store.get(named)
        if named == target or record is None or not (record.is_current and record.is_owned):
            continue
        shown = abbreviate(named)
        packet['next'] = [{
            'tool': 'revert_correction',
            'arguments': {'correction_id': packet['correction_id']},
            'reason': (f'The reason names the current memory {shown}. If it states what is now true in place of '
                       f'the retired memory, undo this retirement (add model), then replace that memory with '
                       f'{shown} as `replacement`, so the two are linked. If the reason names it only as '
                       'evidence, do nothing.'),
        }]
        return


def _held(packet: dict, record, *, cwd) -> None:
    """A memory that already held the text, as recall shows it: its notes and its support flags."""
    from daecore.memory.records.annotations import annotation_previews, note_preview_block
    from daecore.server.notices import tool_notice
    from daecore.server.reads.links import read_support

    if (notes := note_preview_block(annotation_previews(record))) is not None:
        packet['annotations'] = notes
    read = read_support([record.id], {record.id: packet['memory_revision']}, workspaces='current', cwd=cwd)
    if read is None:
        _notice(packet, tool_notice('link_support_unavailable'))
    elif (flag := read[0].get(record.id)) is not None:
        packet['support'] = flag


__all__ = ['RELATED_SECONDS', 'RELATED_SHOWN', 'complete_write_reply']
