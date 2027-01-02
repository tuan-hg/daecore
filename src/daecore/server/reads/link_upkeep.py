"""Bounded, fresh link summaries added only after a memory mutation commits."""
from __future__ import annotations

from daecore.documents.resolution import LinkSource
from daecore.link_contract import owner_fields
from daecore.memory.canonical.errors import MAX_PROJECTION_ATTEMPTS
from daecore.memory.citation_lookup import incoming_citations
from daecore.memory.citation_upkeep import read_citation
from daecore.memory.index_projection import link_revisions, memory_link_owners
from daecore.memory.policy import canonical_selection_sql, indexed_memory_selection
from daecore.memory.records.citations import quoted_source, record_citations
from daecore.request_deadline import read_budget
from daecore.storage.index.citation_reading import IndexCitationView
from daecore.storage.index.link_view import IndexLinkView

SUMMARY_ITEMS = 5
SUMMARY_EXAMINED = 128


def _link_view(conn, access):
    return IndexLinkView(conn, access.workspaces, roots=access.roots,
                         imports=tuple(scope for scope in access.scopes if scope not in access.workspaces),
                         memory_selection=indexed_memory_selection(dict(access.consent), current=True),
                         memory_targets=indexed_memory_selection(dict(access.consent), current=False))


def _visible(record, access):
    return record is not None and record.is_current and access.admit(record)


def outgoing_links(record, conn, snapshot, access):
    """The committed canonical wording, without waiting for its projection."""
    view = _link_view(conn, access)
    citations = IndexCitationView(conn, access.scopes, roots=access.roots, documents=view)

    def rows():
        for owner, entry in record_citations(record):
            source = quoted_source(entry)
            if source is None and not read_citation(entry, citations, snapshot.get, access.admit, fresh=True).followable:
                continue
            named = {'target_id': entry['target_id']} if source is None else {'target_path': source[1]}
            yield {'kind': 'cites', **named, **owner_fields(owner), 'edge_id': entry['edge_id']}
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


def _pending_links(snapshot, access):
    eligible, parameters = canonical_selection_sql(dict(access.consent), current=True)
    # An imported file's queued publication also changes the links its document carries.
    # CROSS JOIN starts at the short queue. SQLite has no planner statistics and would read every memory first.
    return bool(snapshot.database._connection().execute(
        'SELECT EXISTS (SELECT 1 FROM projection_outbox p CROSS JOIN record_queries r ON r.id=p.record_id '
        f"WHERE p.op IN ('upsert', 'links') AND {eligible}) "
        'OR EXISTS (SELECT 1 FROM imported_file_publications WHERE attempts < ?)',
        (*parameters, MAX_PROJECTION_ATTEMPTS),
    ).fetchone()[0])


class _Referrers:
    """Page each relation separately. A memory appears once across all retired targets."""

    def __init__(self, conn, snapshot, access):
        self.conn, self.snapshot, self.access = conn, snapshot, access
        self.view = _link_view(conn, access)
        self.pending = _pending_links(snapshot, access)
        self.more = False
        self.items = {}

    def citations(self, target, after, budget):
        rows, resume, examined = incoming_citations(
            self.snapshot, self.conn, target, visible_scopes=self.access.scopes, consent=self.access.consent,
            after=after, limit=SUMMARY_ITEMS + 1, examine=budget,
        )
        candidates = ({'memory_id': row.memory_id, 'target_id': target, 'kind': 'cites',
                       **owner_fields(row.owner), 'edge_id': row.entry['edge_id']} for row in rows)
        return candidates, resume, examined

    def written(self, target, after, budget):
        rows, resume, examined = self.view.incoming(target, after=after, examine=budget)
        candidates = []
        for row in rows:
            record = self.snapshot.get(row.source_id)
            if not _visible(record, self.access):
                continue
            if link_revisions(record).get(row.owner) != row.revision:
                self.pending = True
                continue
            candidates.append({'memory_id': row.source_id, 'target_id': target, 'kind': row.link.relationship,
                               **owner_fields(row.owner)})
        return candidates, resume, examined

    def collect(self, target, page):
        after, budget = None, SUMMARY_EXAMINED
        while budget > 0:
            candidates, after, examined = page(target, after, budget)
            for candidate in candidates:
                self.items.setdefault(candidate['memory_id'], candidate)
                if len(self.items) > SUMMARY_ITEMS:
                    self.more = True
                    return
            if after is None:
                return
            budget -= max(1, examined)
        self.more = True


def current_referrers(targets, conn, snapshot, access):
    """Current sources may refer to a now-retired target."""
    refs = _Referrers(conn, snapshot, access)
    for target in dict.fromkeys(targets):
        refs.collect(target, refs.citations)
        if not refs.more:
            refs.collect(target, refs.written)
        if refs.more:
            break
    found = list(refs.items.values())
    return {'items': found[:SUMMARY_ITEMS], **({'more': True} if refs.more else {}),
            **({'pending': True} if refs.pending else {}),
            'hint': 'inspect each retired id with links=true; mentions are not citations.'}


def _needs_summary(packet, store):
    if not packet['ok']:
        return False
    if packet['tool'] != 'remember':
        return packet['tool'] in ('correct_memory', 'revert_correction') and bool(packet.get('retired'))
    return _has_links(packet.get('id'), store)


def _has_links(identity, store):
    if not identity:
        return False
    observed = store.observe(identity)
    if observed is None or not observed.record.is_current:
        return False
    record = observed.record
    # A save without links needs no index.
    return bool(record_citations(record)) or any(links for _, _, links in memory_link_owners(record))


@read_budget()
def add_mutation_link_summary(packet, *, store, context, cwd) -> None:
    """Recompute links on replay using current visibility."""
    if not _needs_summary(packet, store):
        return
    from daecore.server.reads.links import link_snapshot, reader_access

    access, _ = reader_access('current', cwd=cwd)
    searcher = context.searcher(allow_build=False)
    if searcher is None:
        raise RuntimeError('no index is available for link summaries')
    with link_snapshot(searcher, store, access) as (conn, snapshot):
        access = access.at_snapshot(snapshot)
        if packet['tool'] == 'remember':
            record = snapshot.get(packet['id'])
            if _visible(record, access):
                packet['outgoing'] = outgoing_links(record, conn, snapshot, access)
        else:
            packet['referrers'] = current_referrers(packet['retired'], conn, snapshot, access)
