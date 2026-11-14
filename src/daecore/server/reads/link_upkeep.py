"""Bounded, fresh link summaries added only after a memory mutation commits."""
from __future__ import annotations

import logging

from daecore.documents.resolution import LinkSource
from daecore.link_contract import owner_fields
from daecore.memory.citation_lookup import incoming_citations
from daecore.memory.citation_upkeep import read_citation
from daecore.memory.index_projection import link_revisions, memory_link_owners
from daecore.memory.policy import canonical_selection_sql, indexed_memory_selection
from daecore.memory.records.citations import record_citations
from daecore.request_deadline import ReadBudgetExceeded, read_budget
from daecore.storage.index.citation_reading import IndexCitationView
from daecore.storage.index.link_view import IndexLinkView

SUMMARY_ITEMS = 5
SUMMARY_EXAMINED = 128


def outgoing_links(record, conn, snapshot, access):
    """The committed canonical wording, without waiting for its projection."""
    view = IndexLinkView(conn, access.workspaces, roots=access.roots,
                         imports=tuple(scope for scope in access.scopes if scope not in access.workspaces),
                         memory_selection=indexed_memory_selection(dict(access.consent), current=True),
                         memory_targets=indexed_memory_selection(dict(access.consent), current=False))
    citations = IndexCitationView(conn, access.scopes, roots=access.roots, documents=view)

    def rows():
        for owner, entry in record_citations(record):
            judgment = read_citation(entry, citations, snapshot.get, access.admit, fresh=True)
            if not judgment.followable:
                continue
            yield {'kind': 'cites', 'target_id': entry['target_id'], **owner_fields(owner), 'edge_id': entry['edge_id']}
        for owner, _, links in memory_link_owners(record):
            for link in links:
                resolved = view.resolve(link, LinkSource(), classify_unheld=False)
                if resolved.resolved:
                    yield {'kind': link.relationship, 'target_id': resolved.target, **owner_fields(owner),
                           'form': link.form}

    from itertools import islice

    found = list(islice(rows(), SUMMARY_ITEMS + 1))
    return {'items': found[:SUMMARY_ITEMS], **({'more': True} if len(found) > SUMMARY_ITEMS else {}),
            'hint': 'inspect(id, links=true) lists both directions.'}


def current_referrers(targets, conn, snapshot, access):
    """Current sources may refer to a now-retired target; the two policies differ."""
    current = indexed_memory_selection(dict(access.consent), current=True)
    view = IndexLinkView(conn, access.workspaces, roots=access.roots,
                         imports=tuple(scope for scope in access.scopes if scope not in access.workspaces),
                         memory_selection=current,
                         memory_targets=indexed_memory_selection(dict(access.consent), current=False))
    eligible, parameters = canonical_selection_sql(dict(access.consent), current=True)
    pending = bool(snapshot.database._connection().execute(
        'SELECT EXISTS (SELECT 1 FROM projection_outbox p JOIN record_queries r ON r.id=p.record_id '
        f"WHERE p.op IN ('upsert', 'links', 'classify') AND {eligible})", parameters,
    ).fetchone()[0])
    found, seen, more = [], set(), False
    for target in dict.fromkeys(targets):
        for relation in ('cites', 'written'):
            after, budget = None, SUMMARY_EXAMINED
            while budget > 0:
                if relation == 'cites':
                    rows, resume, examined = incoming_citations(
                        snapshot, conn, target, visible_scopes=access.scopes, consent=access.consent,
                        after=after, limit=SUMMARY_ITEMS + 1, examine=budget,
                    )
                    candidates = ({'memory_id': row.memory_id, 'target_id': target, 'kind': relation,
                                   **owner_fields(row.owner), 'edge_id': row.entry['edge_id']}
                                  for row in rows)
                else:
                    rows, resume, examined = view.incoming(target, after=after, examine=budget)
                    candidates = []
                    for row in rows:
                        record = snapshot.get(row.source_id)
                        if record is None or not record.is_current or not access.admit(record):
                            continue
                        if link_revisions(record).get(row.owner) != row.revision:
                            pending = True
                            continue
                        candidates.append({'memory_id': row.source_id, 'target_id': target, 'kind': row.link.relationship,
                                           **owner_fields(row.owner)})
                for candidate in candidates:
                    if candidate['memory_id'] in seen:
                        continue
                    seen.add(candidate['memory_id'])
                    found.append(candidate)
                    if len(found) > SUMMARY_ITEMS:
                        more = True
                        break
                if more or resume is None:
                    break
                after, budget = resume, budget - max(1, examined)
            if budget <= 0 and resume is not None:
                more = True
            if more:
                break
        if more:
            break
    return {'items': found[:SUMMARY_ITEMS], **({'more': True} if more else {}),
            **({'pending': True} if pending else {}),
            'hint': 'inspect each retired id with links=true; mentions are not citations.'}


@read_budget()
def add_mutation_link_summary(packet, *, store, context, cwd) -> None:
    """An unavailable advisory read must never recast a committed write as failed.

    Replays recompute these summaries from current visibility; summaries are not
    copied into the durable retry outcome.
    """
    tool = packet['tool']
    targets = packet.get('retired', ())
    if not packet['ok'] or not (tool == 'remember' and packet.get('id') or
                               tool in ('correct_memory', 'revert_correction') and targets):
        return
    from daecore.server.reads.links import link_snapshot, reader_access

    try:
        if tool == 'remember':
            record = store.get(packet['id'])
            if record is None or not record.is_current:
                return
            if not record_citations(record) and not any(links for _, _, links in memory_link_owners(record)):
                # Canonical text proves there is nothing to summarize. A
                # memory-only save needs neither an index nor repair advice.
                return
        access, _ = reader_access('current', cwd=cwd)
        searcher = context.searcher(allow_build=False)
        if searcher is None:
            raise RuntimeError('no index is available for link summaries')
        with link_snapshot(searcher, store, access) as (conn, snapshot):
            if tool == 'remember':
                record = snapshot.get(packet['id'])
                if record is not None and record.is_current and access.admit(record):
                    packet['outgoing'] = outgoing_links(record, conn, snapshot, access)
            else:
                packet['referrers'] = current_referrers(targets, conn, snapshot, access)
    except (ReadBudgetExceeded, Exception):  # noqa: BLE001 - the authoritative mutation is already committed
        logging.getLogger(__name__).warning('post-write link summary could not be read', exc_info=True)
        packet.setdefault('notices', []).append({
            'code': 'link_upkeep_unavailable',
            'message': 'The write succeeded; its current link summary could not be read. Inspect links when available.',
        })
