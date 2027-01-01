"""Complete memory replies after commit without putting the save at risk."""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager

from daecore import read_posture
from daecore.memory.records.annotations import notes_left
from daecore.memory.records.contracts import ANNOTATIONS_CAP
from daecore.request_deadline import ReadBudgetExceeded, current_deadline, read_budget
from daecore.server.reads.refused_citations import offer_repairs
from daecore.time_utils import parse_time

logger = logging.getLogger(__name__)

# Keep calibrated near-topic candidates for the agent to judge.
RELATED_SHOWN = 3
RELATED_MIN_COSINE = 0.40
# The probe returns more than it shows: the index can still hold memories that
# are held, retired or forgotten, and the saved memory itself once projected.
RELATED_CANDIDATES = 9
# The one step allowed a shorter clock than its call: optional, and after the save.
RELATED_SECONDS = 8.0


def complete_write_reply(packet: dict, *, store, context, cwd, calendar, on_ready=None, refused=None) -> None:
    """Add to a write's reply what it needs beside its outcome, once the write is over. ``refused`` are the citations it
    could not make."""
    from daecore.server.reads.link_upkeep import add_mutation_link_summary

    if 'citations_refused' in packet:
        with _step(packet, None):
            offer_repairs(packet, refused)
    if not packet['ok']:
        return
    if packet['tool'] == 'remember' and 'id' in packet:
        _remembered(packet, store=store, context=context, cwd=cwd, calendar=calendar, on_ready=on_ready)
    elif packet['tool'] == 'correct_memory' and packet.get('retired'):
        _corrected(packet, store=store, calendar=calendar)
    elif packet['tool'] == 'annotate_memory':
        _one_text_instead(packet)
    with _step(packet, 'link_upkeep_unavailable'):
        add_mutation_link_summary(packet, store=store, context=context, cwd=cwd)


def _corrected(packet: dict, *, store, calendar) -> None:
    """Show what a correction left behind, and what may take over from a memory it only retired."""
    with _step(packet, None):
        _name_source_files(packet, store=store)
    with _step(packet, 'notes_left_unavailable'):
        _notes_left(packet, store=store, calendar=calendar)
    if packet['outcome'] == 'retired':
        # Advice only: a check that cannot run leaves it out.
        with _step(packet, None):
            _named_successor(packet, store=store)


def _remembered(packet: dict, *, store, context, cwd, calendar, on_ready) -> None:
    """Show neighbors for a new save and support for an existing one."""
    created = packet['outcome'] == 'created'
    observed = None
    with _step(packet, 'related_memories_unavailable' if created else 'link_support_unavailable'):
        # A cursor on the shared connection may still be reading a pre-save snapshot.
        observed = store.observe(packet['id'])
    if observed is None or not observed.record.is_current:
        return
    record = observed.record
    if created:
        with _step(packet, 'related_memories_unavailable'):
            _related(packet, record, store=store, context=context, calendar=calendar, on_ready=on_ready)
        if packet.get('neighbors'):
            with _step(packet, 'link_support_unavailable'):
                _neighbor_citations(packet, cwd=cwd)
        # The nudge is advice; a check that cannot run leaves it out. A save that left citations out already asks for them.
        if 'citations_refused' not in packet:
            with _step(packet, None):
                _uncited_files(packet, record, context=context)
    else:
        with _step(packet, 'link_support_unavailable'):
            _held(packet, record, cwd=cwd)


@contextmanager
def _step(packet: dict, unavailable: str | None):
    """A failed optional read, or one the call has no time for, leaves the write intact."""
    try:
        with read_budget():
            yield
    except (ReadBudgetExceeded, Exception):
        if (call := current_deadline()) is not None:
            call.check()  # A call past its own deadline ends there, not in a late reply.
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
        shown = _closest(found, store, record.id)
    if listed := memory_neighbors(shown, near_duplicate_at=float(hints.similar_memory_threshold), calendar=calendar):
        packet['neighbors'] = listed


def _current_owned(record):
    return record is not None and record.is_current and record.is_owned


def _closest(found, store, saved_id):
    shown = []
    for memory_id, cosine in found:
        if memory_id == saved_id or cosine < RELATED_MIN_COSINE:
            continue
        # Recheck current ownership after looking up indexed candidates.
        observation = store.observe(memory_id)
        if observation is not None and _current_owned(observation.record):
            shown.append((observation, cosine))
        if len(shown) == RELATED_SHOWN:
            break
    return shown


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


def _name_source_files(packet: dict, *, store) -> None:
    """Name each quoted source file a correction carried or dropped by its path, since its id opens nothing. The replay
    ledger keeps the ids alone."""
    from daecore.memory.records.citations import quoted_source

    if 'citations_dropped' not in packet:
        return
    retired = [record for identity in packet['retired'] if (record := store.get(identity)) is not None]
    paths = {entry['target_id']: source[1] for record in retired for entry in record.citations
             if (source := quoted_source(entry)) is not None}
    packet['citations_carried'] = [paths.get(target, target) for target in packet['citations_carried']]
    packet['citations_dropped'] = [
        {'target_path': paths[row['target_id']], 'reason': row['reason']} if row['target_id'] in paths else row
        for row in packet['citations_dropped']]


def _notes_left(packet: dict, *, store, calendar) -> None:
    """The notes each memory the correction retired keeps, as they read now: none moves to its replacement."""
    left = notes_left(record for identity in packet['retired'] if (record := store.get(identity)) is not None)
    if left:
        packet['notes_left'] = {identity: {**block, **({'items': [
            {**item, 'at': calendar.show(parse_time(item['at']))} for item in block['items']]}
            if 'items' in block else {})} for identity, block in left.items()}


def _successor_id(packet, store):
    from daecore.documents.links import written_links
    from daecore.evidence_identity import EvidenceIdentityError, EvidenceKind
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
        if named != target and _current_owned(store.get(named)):
            return named


def _named_successor(packet: dict, *, store) -> None:
    """Offer a correction when the retirement reason names a possible replacement."""
    from daecore.evidence_identity import abbreviate

    if named := _successor_id(packet, store):
        shown = abbreviate(named)
        packet['next'] = [{
            'tool': 'revert_correction',
            'arguments': {'correction_id': packet['correction_id']},
            'reason': (f'The reason names the current memory {shown}. If it states what is now true in place of '
                       f'the retired memory, undo this retirement (add model), then replace that memory with '
                       f'{shown} as `replacement`, so the two are linked. If the reason names it only as '
                       'evidence, do nothing.'),
        }]


def _one_text_instead(packet: dict) -> None:
    """Once an owned memory has no free note, offer the correction that states it and its notes in one text."""
    if (packet['outcome'] != 'annotated' or packet.get('active_notes', 0) < ANNOTATIONS_CAP
            or not packet['id'].startswith('mem_')):
        return
    packet['next'] = [{
        'tool': 'correct_memory',
        'arguments': {'operation': 'replace', 'targets': [
            {'id': packet['id'], 'memory_revision': packet['memory_revision']}]},
        'reason': ('This memory now holds as many notes as it can. If they change or extend its claim, inspect it, then '
                   'state what is true now in one text: add new_content, correction_reason and model. If they are '
                   'separate remarks, leave them.'),
    }]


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
