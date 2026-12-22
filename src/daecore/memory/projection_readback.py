"""Read back what the search index holds for memory and compare it with the saved records."""
from __future__ import annotations

import json

from daecore.memory.index_projection import (
    _projection_matches,
    citing_scope,
    document_citations,
    memory_link_owners,
)
from daecore.storage.index import metadata, profiles


def read_projection_rows(conn, identities=None):
    from daecore.storage.index.citation_reading import read_citation_status_keys
    from daecore.storage.index.memory_links import read_memory_link_revisions
    from daecore.storage.index.payloads import hydrate_text_rows, payloads

    condition = 'IS NOT NULL' if identities is None else 'IN (SELECT value FROM json_each(?))'
    args = () if identities is None else (json.dumps(identities),)
    rows = hydrate_text_rows(conn, conn.execute(
        'SELECT chunks.*, v.embedding_ref AS _embedding_ref FROM chunks '
        'LEFT JOIN chunk_search_atoms a ON a.chunk_id=chunks.id '
        'LEFT JOIN vec_chunks v ON v.rowid=a.atom_id WHERE chunks.memory_id ' + condition, args,
    ).fetchall())
    present = [row for row in rows if row['_embedding_ref'] is not None]
    vectors = payloads(conn).read(row['_embedding_ref'] for row in present)
    for row in rows:
        row['_embedding'] = None
    for row, vector in zip(present, vectors, strict=True):
        row['_embedding'] = vector
    indexed = {row['memory_id']: row for row in rows}
    if len(indexed) != len(rows):
        raise RuntimeError('memory projection contains duplicate canonical identities')
    return indexed, read_memory_link_revisions(conn, identities), read_citation_status_keys(conn, identities)


def require_projection_profile(conn, config, dimensions):
    from daecore.inference.model.registry import embed_model_fingerprint
    from daecore.inference.profile import embed_compat_mismatch

    profiles.verify_schema(conn, embed_dim=dimensions, embedder_model=config.embedder_model)
    if (metadata.get_meta(conn, 'embedder_fingerprint') != embed_model_fingerprint(config.embedder_model)
            or embed_compat_mismatch(conn) is not None):
        raise RuntimeError('memory projection requires a compatible rebuilt index')


def project_linked_citations(conn, records, scopes, roots, digest, *, verify=False):
    from daecore.sqlite_identity import row_digest
    from daecore.storage.index.citation_reading import linked_citation_statuses

    holders = [(r.id, citing_scope(r), document_citations(r)) for r in records if r.is_current]
    rows = linked_citation_statuses(conn, holders, scopes=scopes, roots=roots, verify=verify)
    for row in sorted(rows, key=lambda r: (r[2], r[0])):
        digest.update(row_digest(row))


def verify_projection_absent(conn, identities):
    """Prove an erased, held or no longer eligible memory has no searchable projection."""
    indexed, links, statuses = read_projection_rows(conn, list(identities))
    if indexed or links or statuses:
        raise RuntimeError('a withdrawn memory remains in the candidate')


def verify_selected_projection(conn, records, *, dimensions, citation_roots):
    """Verify served payloads and links for precisely this batch, including retired absences."""
    from daecore.documents.resolution import LinkSource, link_keys
    from daecore.storage.index.citation_reading import judged_statuses, read_judged_statuses
    from daecore.storage.index.memory_links import read_selected_links

    ids = [record.id for record in records]
    indexed, links, statuses = read_projection_rows(conn, ids)
    searchable = {row[0] for row in conn.execute(
        'SELECT c.memory_id FROM chunks c JOIN chunk_search_atoms a ON a.chunk_id=c.id '
        'JOIN lexical_documents l ON l.atom_id=a.atom_id JOIN vec_codes v ON v.rowid=a.atom_id '
        'WHERE c.memory_id IN (SELECT value FROM json_each(?))', (json.dumps(ids),))}
    if searchable != {record.id for record in records if record.is_current}:
        raise RuntimeError('the served projection is missing a search entry or serves a retired memory')
    written, indexed_keys = read_selected_links(conn, ids)
    expected_keys = set()
    projected_citations = read_judged_statuses(conn, ids)
    expected_citations = set()
    for record in records:
        identity = record.id
        if not record.is_current:
            if identity in indexed or identity in links or identity in statuses:
                raise RuntimeError(f'a retired memory is still projected: {identity}')
            continue
        if not _projection_matches(record, indexed.get(identity), links.get(identity, {}), statuses.get(identity, {}),
                                   dimensions=dimensions, citation_roots=citation_roots, require_direction=True):
            raise RuntimeError(f'the served projection differs for {identity}')
        for owner, _, expected in memory_link_owners(record):
            expected_keys.update((key, identity, owner, link.ordinal) for link in expected
                                 for key in link_keys(link, LinkSource()))
            if tuple(written.pop((identity, owner), ())) != expected:
                raise RuntimeError(f'the served written links differ for {identity}')
        expected_citations.update(judged_statuses(conn, identity, document_citations(record),
                                                   citing_scope=citing_scope(record), roots=citation_roots))
    if written or indexed_keys != expected_keys or projected_citations != expected_citations:
        raise RuntimeError('the served links or citation judgements differ from the added memories')
