"""Ordered work lists for citation repairs and missing code references, under the snapshots that judged them."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import batched
from typing import Literal

from daecore import time_utils
from daecore.link_contract import SUPPORT_PRIORITY
from daecore.memory import citation_upkeep
from daecore.memory.canonical.recall_returns import facts_sql
from daecore.memory.records.annotations import annotation_previews, note_preview_block
from daecore.memory.support_reads import upkeep_snapshot
from daecore.request_deadline import check_read_budget, read_budget

ReviewQueue = Literal['citations', 'code_references']


@dataclass
class ReviewPage:
    counts: dict
    rows: list[dict]
    total: int
    state: str


def _state(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _page(reader, flags, *, offset, limit):
    """Each flag supplies (ID, severity, tie-breaking time). SQL orders all flags before it hydrates a page."""
    if not flags:
        return
    facts = facts_sql(memory_ids_sql='SELECT id FROM flags WHERE saved')
    query = (
        "WITH flags AS MATERIALIZED (SELECT value ->> 0 AS id, (value ->> 0) GLOB 'mem_*' AS saved, "
        "value ->> 1 AS severity, value ->> 2 AS at FROM json_each(?)) "
        'SELECT id, saved, last_returned_by_recall, times_returned_by_recall, distinct_returns '
        f'FROM flags LEFT JOIN ({facts}) ON memory_id = id '
        'ORDER BY saved DESC, severity, last_returned_by_recall DESC, at DESC, id LIMIT ? OFFSET ?'
    )
    zone = time_utils.calendar()
    ranked = reader._connection().execute(query, (json.dumps(flags), -1 if limit is None else limit, offset))
    for batch in batched(ranked, 128):
        check_read_budget()
        observed = {item.record.id: item for item in reader.observe_records(
            (row[0] for row in batch), correction_facts=False)}
        for identity, saved, latest, times, distinct in batch:
            observation = observed[identity]
            row = {'id': identity}
            if saved:
                row.update(last_returned_by_recall=zone.show(time_utils.parse_time(latest)) if latest else None,
                           times_returned_by_recall=times or 0, distinct_returns=distinct or 0)
            if notes := note_preview_block(annotation_previews(observation.record)):
                # A review row shows no note text, so its block only counts them.
                notes.pop('items')
                row['annotations'] = notes
            yield observation, row


@read_budget()
def citation_queue(store, index_path, *, config, offset=0, limit=None) -> ReviewPage:
    from daecore.memory.consent import consent_state
    from daecore.memory.policy import consented_source_ids
    from daecore.storage.index.citation_reading import IndexCitationView
    from daecore.workspace.registry import load_registry_cached

    if store is None:
        return ReviewPage(citation_upkeep.empty_backlog(), [], 0, 'unprovisioned')
    consent, registry = consent_state(), load_registry_cached()
    scopes = frozenset((*consented_source_ids(consent), *(entry.workspace_id for entry in registry.serving_workspaces())))
    # Quoted words that are gone are sought where they stood, which needs their document's text.
    with upkeep_snapshot(store, index_path, config=config, withdrawals_only=True, include_text=True) as (reader, conn):
        roots = reader.project_view(registry).roots()
        counts, flagged = citation_upkeep.citation_backlog(
            reader._connection(), conn, scopes=scopes, roots=roots, consent=consent)
        by_id = {item['id']: item for item in flagged}
        flags = [(item['id'], SUPPORT_PRIORITY.index(item['judgment'].status), item['saved_at']) for item in flagged]
        state = _state(reader.delivery_revision(), reader.record_revision(), sorted(scopes), roots, counts, [
            (f['id'], f['judgment'].status, f['entry']['edge_id'], f['more'], f['judgment'].moved_to) for f in flagged])
        view = IndexCitationView(conn, scopes, roots=roots)
        rows = []
        for observation, row in _page(reader, flags, limit=limit, offset=offset):
            flag = by_id[row['id']]
            judgment = citation_upkeep.with_words(flag['entry'], flag['judgment'], view)
            row.update(content=observation.record.content, repair=citation_upkeep.citation_repair(
                observation, flag['entry'], judgment, more=flag['more']))
            rows.append(row)
        return ReviewPage(dict(counts), rows, len(flags), state)


@read_budget()
def code_reference_queue(store, *, config, offset=0, limit=None, recent=None) -> ReviewPage:
    from daecore.memory.code_references.support import (
        count_names,
        current_name_support,
        flagged_queue,
    )

    if store is None:
        counts = dict.fromkeys(('flagged_memories', 'recently_missing', 'awaiting_check', 'inconclusive',
                                'not_tracked', 'out_of_view'), 0)
        return ReviewPage({**counts, 'complete': True}, [], 0, 'unprovisioned')
    with upkeep_snapshot(store, None, config=config, withdrawals_only=True) as (reader, _):
        view = current_name_support(reader)
        counts = count_names(reader, view, recent=recent)
        if view is None:
            counts.pop('published_at')
            return ReviewPage({**counts, 'complete': False}, [], 0, 'registry_unavailable')
        queue = flagged_queue(view)
        counts['complete'] = queue.complete
        published = counts.pop('published_at')
        if published is not None:
            counts['published_at'] = time_utils.shown_epoch(published, time_utils.calendar())
        flags = [(memory.id, 0, memory.missing_at) for memory in queue.flagged]
        by_id = {memory.id: memory for memory in queue.flagged}
        state = _state(queue.state or view.queue_state(), reader.record_revision(), reader.delivery_revision())
        rows = []
        for _, row in _page(reader, flags, limit=limit, offset=offset):
            memory = by_id[row['id']]
            row.update(missing=len(memory.names), since=time_utils.shown_epoch(memory.missing_at, time_utils.calendar()))
            rows.append(row)
        return ReviewPage(dict(counts), rows, len(flags), state)
