"""The links written in memories, stored beside the index's document links.

An owned memory's body and each of its notes have their written links too,
recorded with the revision they were found in, in the transaction that projects
the memory.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from contextlib import closing

from daecore.documents.links import WrittenLink
from daecore.documents.resolution import LinkSource, link_keys
from daecore.evidence_identity import MINIMUM_LOOKUP_LENGTH
from daecore.storage.index.document_reads import link_from_row
from daecore.storage.index.link_revisions import links_changed, links_key


def write_memory_links(
    conn, memory_id: str, owners: Sequence[tuple[str, str, Sequence[WrittenLink]]],
    *, citing_scope: str | None = None, fresh: bool = False,
) -> None:
    """Make one memory's local link owners exactly ``owners``: each its owner
    (``body`` or a note's event id), the revision its links were found in, and
    those links. Links follow their revision, so owners already stored at the
    same revisions are left as they are. Inside the caller's transaction.
    ``fresh`` is for a full projection that already cleared the link tables
    and advanced their revisions in this transaction; insert without rereading
    those empty rows or advancing the revision for each record again."""
    stored = set() if fresh else {(owner, revision, scope) for owner, revision, scope in conn.execute(
        'SELECT owner, revision, citing_scope FROM memory_link_owners WHERE memory_id = ?', (memory_id,),
    )}
    if stored == {(owner, revision, citing_scope) for owner, revision, _links in owners}:
        return
    if not fresh:
        delete_memory_links(conn, memory_id)
        links_changed(conn, links_key(citing_scope))
    conn.executemany(
        'INSERT INTO memory_link_owners(memory_id, owner, revision, citing_scope) VALUES (?, ?, ?, ?)',
        [(memory_id, owner, revision, citing_scope) for owner, revision, _links in owners],
    )
    conn.executemany(
        'INSERT INTO memory_links(memory_id, owner, ordinal, start_byte, end_byte, form, kind, '
        'written, target_kind, target, fragment, section) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        [
            (
                memory_id, owner, link.ordinal, link.start, link.end, link.form, link.kind,
                link.written, link.target_kind, link.target, link.fragment, link.section,
            )
            for owner, _revision, links in owners
            for link in links
        ],
    )
    conn.executemany(
        'INSERT INTO link_keys(key, source_id, owner, ordinal) VALUES (?, ?, ?, ?)',
        [
            (key, memory_id, owner, link.ordinal)
            for owner, _revision, links in owners
            for link in links
            for key in link_keys(link, LinkSource())
        ],
    )


def delete_memory_links(conn, memory_id: str) -> None:
    scopes = conn.execute(
        'SELECT DISTINCT citing_scope FROM memory_link_owners WHERE memory_id = ?', (memory_id,),
    ).fetchall()
    conn.execute('DELETE FROM link_keys WHERE source_id = ?', (memory_id,))
    conn.execute('DELETE FROM memory_links WHERE memory_id = ?', (memory_id,))
    conn.execute('DELETE FROM memory_link_owners WHERE memory_id = ?', (memory_id,))
    for (scope,) in scopes:
        links_changed(conn, links_key(scope))


def clear_memory_links(conn) -> None:
    """Remove every memory's links, as a whole memory projection does first."""
    scopes = conn.execute('SELECT DISTINCT citing_scope FROM memory_link_owners').fetchall()
    conn.execute("DELETE FROM link_keys WHERE source_id GLOB 'mem_*' OR source_id GLOB 'imp_*'")
    conn.execute('DELETE FROM memory_links')
    conn.execute('DELETE FROM memory_link_owners')
    for (scope,) in scopes:
        links_changed(conn, links_key(scope))


def matching_memory_link_owners(conn, memory_id: str, revisions: Mapping[str, str]) -> set[str]:
    """Which requested owners have been projected at their current revision."""
    if not revisions:
        return set()
    return {str(row[0]) for row in conn.execute(
        'SELECT o.owner FROM json_each(?) wanted JOIN memory_link_owners o '
        'ON o.memory_id = ? AND o.owner = wanted.key AND o.revision = wanted.value',
        (json.dumps(revisions), memory_id),
    )}


def read_selected_links(conn, identities):
    """The stored link rows of exactly these memories, including any unexpected owners."""
    rows = conn.execute(
        'SELECT memory_id, owner, ordinal, 0, start_byte, end_byte, form, kind, written, target_kind, '
        'target, fragment, section FROM memory_links WHERE memory_id IN (SELECT value FROM json_each(?)) '
        'ORDER BY memory_id,owner,ordinal', (json.dumps(identities),))
    links = {}
    for row in rows:
        links.setdefault((row[0], row[1]), []).append(link_from_row(row[2:]))
    keys = {tuple(row) for row in conn.execute('SELECT key,source_id,owner,ordinal FROM link_keys '
                                               'WHERE source_id IN (SELECT value FROM json_each(?))',
                                               (json.dumps(identities),))}
    return links, keys


def read_memory_links(conn, memory_id: str, owner: str, *, after: int, limit: int) -> tuple[WrittenLink, ...]:
    """One indexed owner's link page, after its revision was checked."""
    if limit < 1:
        raise ValueError('a memory link page needs a positive limit')
    rows = conn.execute(
        'SELECT ordinal, 0, start_byte, end_byte, form, kind, written, target_kind, target, fragment, section '
        'FROM memory_links WHERE memory_id = ? AND owner = ? AND ordinal > ? ORDER BY ordinal LIMIT ?',
        (memory_id, owner, after, limit),
    ).fetchall()
    return tuple(link_from_row(row) for row in rows)


# Each selected memory's link owners at the revision its canonical payload has now: an owned body, then
# notes in their stored order, as ``memory_link_owners`` lists them. The canonical record is attached as
# ``canonical_memory`` and ``:ids`` names the memories.
_PAYLOAD_OWNERS = (
    # The stored record with its retirement fields, which the bare payload column leaves to their own columns.
    'WITH selected AS MATERIALIZED ('
    'SELECT id,origin,document AS payload FROM canonical_memory.records '
    'WHERE id IN (SELECT value FROM json_each(:ids))), '
    'owners AS MATERIALIZED ('
    "SELECT id,0 AS position,'body' AS owner,json_extract(payload,'$.correction_revision_identity') AS revision "
    "FROM selected WHERE origin<>'imported' UNION ALL "
    "SELECT rec.id,CAST(note.key AS INTEGER)+(CASE WHEN rec.origin='imported' THEN 0 ELSE 1 END),"
    "json_extract(note.value,'$.note_id'),json_extract(note.value,'$.revision') "
    "FROM selected rec,json_each(rec.payload,'$.metadata.annotations') note) "
)


def read_memory_link_prefixes(conn, memory_ids: Sequence[str], *, limit: int):
    """Read a bounded prefix per memory in one paired-snapshot query.

    The canonical record is attached as ``canonical_memory``. Owner order
    matches ``memory_link_owners``: an owned body, then notes in their stored
    order. Returned positions continue through ``current_memory_link_page``.
    """
    if limit < 1:
        raise ValueError('a memory link prefix needs a positive limit')
    if not memory_ids:
        return {}
    rows = conn.execute(
        _PAYLOAD_OWNERS +
        'SELECT wanted.value, (SELECT json_group_array(json_array('
        'owner_position, owner, ordinal, 0, start_byte, end_byte, form, kind, written, '
        'target_kind, target, fragment, section)) FROM ('
        'SELECT owner.position AS owner_position,l.* FROM owners owner '
        'JOIN memory_link_owners o ON o.memory_id=owner.id AND o.owner=owner.owner AND o.revision=owner.revision '
        'JOIN memory_links l ON l.memory_id=o.memory_id AND l.owner=o.owner AND l.ordinal IN ('
        'SELECT ordinal FROM memory_links WHERE memory_id=o.memory_id AND owner=o.owner ORDER BY ordinal LIMIT :lim) '
        'WHERE owner.id=wanted.value ORDER BY owner_position,l.ordinal LIMIT :lim)) FROM json_each(:ids) wanted',
        {'lim': limit, 'ids': json.dumps(list(dict.fromkeys(memory_ids)))},
    )
    return {str(memory_id): tuple(((int(row[0]), int(row[2])), str(row[1]), link_from_row(row[2:]))
                                 for row in json.loads(encoded or '[]')) for memory_id, encoded in rows}


def read_unindexed_link_owners(conn, memory_ids: Sequence[str]):
    """Yield ``(memory_id, payload, owners)`` for each of ``memory_ids`` with a
    link owner the index holds no links for at the revision its payload has
    now: every owner of a retired memory, whose links leave the index, and a
    current memory's owners saved since the index last caught up. The
    canonical record is attached as ``canonical_memory``; ``payload`` is its
    stored JSON, for the caller to parse those owners' text."""
    if not memory_ids:
        return
    with closing(conn.execute(
        _PAYLOAD_OWNERS +
        'SELECT rec.id, rec.payload, json_group_array(w.owner) FROM owners w JOIN selected rec ON rec.id=w.id '
        'WHERE NOT EXISTS (SELECT 1 FROM memory_link_owners o '
        'WHERE o.memory_id=w.id AND o.owner=w.owner AND o.revision=w.revision) '
        'GROUP BY rec.id ORDER BY rec.id',
        {'ids': json.dumps(list(dict.fromkeys(memory_ids)))},
    )) as rows:
        for memory_id, payload, owners in rows:
            yield str(memory_id), str(payload), frozenset(json.loads(owners))


def read_memory_link_revisions(conn, identities=None) -> dict[str, dict[str, str]]:
    """Every projected memory's link owners and their revisions."""
    revisions: dict[str, dict[str, str]] = {}
    for memory_id, owner, revision in conn.execute(
        'SELECT memory_id, owner, revision FROM memory_link_owners'
        + (' WHERE memory_id IN (SELECT value FROM json_each(?))' if identities is not None else ''),
        (json.dumps(identities),) if identities is not None else (),
    ):
        revisions.setdefault(str(memory_id), {})[str(owner)] = str(revision)
    return revisions


def current_link_owner_sql(record_alias: str = 'rec') -> str:
    """The projected owner ``o`` still describes this canonical record payload."""
    if not record_alias.isidentifier():
        raise ValueError('invalid record alias')
    payload = f'{record_alias}.payload'
    return (
        f"((o.owner = 'body' AND {record_alias}.origin <> 'imported' "
        f"AND o.revision = json_extract({payload}, '$.correction_revision_identity')) OR "
        f"EXISTS (SELECT 1 FROM json_each({payload}, '$.metadata.annotations') n "
        "WHERE json_extract(n.value, '$.note_id') = o.owner "
        "AND json_extract(n.value, '$.revision') = o.revision))"
    )


def unindexed_owner_sql(record_alias: str = 'rec') -> str:
    """The canonical record has a link owner the index holds no links for at
    its present revision: every owner of a retired memory, or one saved since
    the index last caught up. ``record_alias`` names the record payload."""
    if not record_alias.isidentifier():
        raise ValueError('invalid record alias')
    payload = f'{record_alias}.payload'
    projected = f'SELECT 1 FROM memory_link_owners o WHERE o.memory_id = {record_alias}.id AND '
    return (
        f"(({record_alias}.origin <> 'imported' AND NOT EXISTS ({projected}o.owner = 'body' "
        f"AND o.revision = json_extract({payload}, '$.correction_revision_identity'))) OR "
        f"EXISTS (SELECT 1 FROM json_each({payload}, '$.metadata.annotations') n WHERE NOT EXISTS ("
        f"{projected}o.owner = json_extract(n.value, '$.note_id') "
        "AND o.revision = json_extract(n.value, '$.revision'))))"
    )


def incoming_memory_mentions_sql(selection: tuple[str, tuple], *, targets: tuple[str, tuple],
                                 form: str | None = None) -> tuple[str, tuple]:
    """A visible, uniquely named memory ``rec.id`` with a current referring owner.

    The same predicate serves population filters and batched recall hints.
    Candidate buckets narrow the lookup; full spelling, ambiguity, canonical
    eligibility and owner revision are checked before it can match.
    """
    selected, parameters = selection
    visible, target_parameters = targets
    query = (
        'EXISTS (SELECT 1 FROM link_keys k JOIN memory_links l '
        'ON l.memory_id=k.source_id AND l.owner=k.owner AND l.ordinal=k.ordinal '
        'JOIN memory_link_owners o ON o.memory_id=l.memory_id AND o.owner=l.owner '
        'JOIN canonical_memory.records written ON written.id=l.memory_id '
        f"WHERE k.key='id' || char(9) || substr(rec.id,1,instr(rec.id,'_')+{MINIMUM_LOOKUP_LENGTH}) "
        "AND l.target_kind='id' AND substr(rec.id,1,length(l.target))=l.target "
        + ('AND l.form=? ' if form is not None else '') +
        f'AND {current_link_owner_sql("written")} '
        f'AND EXISTS (SELECT 1 FROM ({selected}) source WHERE source.id=l.memory_id) '
        f'AND EXISTS (SELECT 1 FROM ({visible}) target WHERE target.id=rec.id) '
        f'AND NOT EXISTS (SELECT 1 FROM ({visible}) candidate WHERE candidate.id<>rec.id '
        "AND candidate.id>=l.target AND candidate.id<l.target || 'g'))"
    )
    return query, (*((form,) if form is not None else ()), *parameters, *target_parameters, *target_parameters)


__all__ = [
    'clear_memory_links',
    'current_link_owner_sql',
    'delete_memory_links',
    'incoming_memory_mentions_sql',
    'matching_memory_link_owners',
    'read_memory_link_revisions',
    'read_memory_link_prefixes',
    'read_memory_links',
    'read_selected_links',
    'read_unindexed_link_owners',
    'unindexed_owner_sql',
    'write_memory_links',
]
