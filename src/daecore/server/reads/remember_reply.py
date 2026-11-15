"""What a remember reply adds once its save has committed.

A new memory is shown the memories closest to it and the files it names
without citing them; a memory that already held the text shows its notes and
support flags. None of it can fail the save: a step that cannot finish leaves
the reply without it, and only the call's own expiry reaches the tool
boundary, whose reply says an identical retry is safe. A replayed call builds
it all again from the store as it reads now.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager

from daecore import read_posture
from daecore.request_deadline import ReadBudgetExceeded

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


def complete_remember_reply(packet: dict, *, store, context, cwd, calendar) -> None:
    """Add to a successful remember reply what its committed save needs beside it."""
    if packet['tool'] != 'remember' or not packet['ok'] or 'id' not in packet:
        return
    created = packet['outcome'] == 'created'
    record = None
    with _step(packet, 'related_memories_unavailable' if created else 'link_support_unavailable'):
        record = store.get(packet['id'])
    if record is None or not record.is_current:
        return
    if created:
        with _step(packet, 'related_memories_unavailable'):
            _related(packet, record, store=store, context=context, calendar=calendar)
        # The nudge is advice; a check that cannot run leaves it out.
        with _step(packet, None):
            _uncited_files(packet, record, context=context)
    else:
        with _step(packet, 'link_support_unavailable'):
            _held(packet, record, cwd=cwd)


@contextmanager
def _step(packet: dict, unavailable: str | None):
    """One step after the save: on failure, or when its read budget ends, the reply goes without it and
    says so with the ``unavailable`` notice."""
    try:
        yield
    except (ReadBudgetExceeded, Exception):
        if not read_posture.active():
            logger.warning('a remember reply step could not run', exc_info=True)
        if unavailable is not None:
            from daecore.server.notices import tool_notice

            _notice(packet, tool_notice(unavailable))


def _notice(packet: dict, notice: dict) -> None:
    packet.setdefault('notices', []).append(notice)


def _related(packet: dict, record, *, store, context, calendar) -> None:
    """The current memories closest to the new one, found within ``RELATED_SECONDS``."""
    from daecore.inference.execution import bounded_step
    from daecore.memory.policy import may_earn_lifecycle_events
    from daecore.server._write_packets import memory_neighbors

    hints = context.config().memory
    if not hints.similar_memory_hints:
        return
    with bounded_step(RELATED_SECONDS) as end:
        _await_query_encoder(context, end)
        found = context.probe_similar_memory(record.content, limit=RELATED_CANDIDATES)
        shown = []
        for memory_id, cosine in found:
            if memory_id == record.id or cosine < RELATED_MIN_COSINE:
                continue
            # Read again now: a retired, held or erased memory is never shown, and showing one earns it no credit.
            observation = store.observe(memory_id)
            if observation is not None and may_earn_lifecycle_events(observation.record):
                shown.append((observation, cosine))
            if len(shown) == RELATED_SHOWN:
                break
    if listed := memory_neighbors(shown, near_duplicate_at=float(hints.similar_memory_threshold), calendar=calendar):
        packet['neighbors'] = listed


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


__all__ = ['RELATED_SECONDS', 'RELATED_SHOWN', 'complete_remember_reply']
