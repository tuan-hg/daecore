"""Recall's support flags and connection hints for the items of one reply.

A few batched reads serve every item, inside the one index snapshot and one
store snapshot the caller holds; nothing here changes what recall ranks.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from functools import cache

from daecore.storage.index.memory_links import incoming_memory_mentions_sql

# How many citations into a memory are judged before it is said to be cited by none a walk would follow.
_INCOMING_CHECKED = 32


class RecallHint:
    """The flags and connections of one reply's items, gathered inside one snapshot.

    ``reader`` is the store's read snapshot, or None where no memory store was
    provisioned yet. ``flags`` holds each memory's support flag, and
    ``connections`` each item's connections by kind and direction.
    """

    def __init__(self, conn, snapshot, access, *, reader):
        from daecore.memory.code_references.support import current_name_support
        from daecore.storage.index.citation_reading import IndexCitationView

        self.conn, self.snapshot, self.access, self.reader = conn, snapshot, access, reader
        # Several selected memories may cite the same memory. Decode each
        # canonical identity once, within the same read snapshot.
        self.observe = cache(snapshot.observe)
        self.view = IndexCitationView(conn, access.scopes, roots=access.roots)
        # Code references are judged by the published check of every project, whatever documents the reply selected.
        self.names = current_name_support(reader) if reader is not None else None
        self.flags: dict[str, dict] = {}
        self.connections: dict[str, dict[str, str]] = {}

    def read(self, references: Sequence[str], expected_revisions: Mapping[str, str] | None) -> None:
        """Flag and connect ``references``; a memory not at its expected revision reads unavailable."""
        from daecore.server.reads.link_rows import HolderLinks

        memories = [reference for reference in references if reference.startswith(('mem_', 'imp_'))]
        passages = [reference for reference in references if reference.startswith('corp_')]
        records = self._readable(memories, expected_revisions)
        self._citations_out(records)
        access = self.access
        written = HolderLinks(self.conn, self.reader, consent=access.consent, workspaces=access.workspaces,
                              scopes=access.scopes, roots=access.roots)
        if records:
            self._citations_in(records, written.documents)
            self._written(records, written)
        for passage, kind in _passages_linking(self.conn, passages, written.documents).items():
            self._connect(passage, kind, 'out')

    def _record(self, identity: str):
        observation = self.observe(identity)
        return observation.record if observation is not None else None

    def _connect(self, reference: str, kind: str, direction: str) -> None:
        held = self.connections.setdefault(reference, {})
        held[kind] = direction if held.get(kind) in (None, direction) else 'both'

    def _readable(self, memories: Sequence[str], expected_revisions: Mapping[str, str] | None) -> list:
        """The memories the reader may see at the revision the reply showed; the others are flagged unavailable."""
        records = []
        for memory_id in memories:
            record = self._record(memory_id)
            if record is None or not self.access.admit(record):
                self.flags[memory_id] = {'status': 'unavailable'}
            elif (expected_revisions is not None and self.observe(memory_id).memory_revision !=
                    expected_revisions.get(memory_id)):
                self.flags[memory_id] = {'status': 'unavailable'}
            else:
                records.append(record)
        return records

    def _citations_out(self, records) -> None:
        """Each memory's support flag, and whether it cites evidence a walk could follow."""
        from daecore.memory.citation_upkeep import citation_judgments, read_citation
        from daecore.memory.records.citations import record_citations
        from daecore.memory.support import memory_support

        view, admit = self.view, self.access.admit
        view.prefetch(entry for record in records for _owner, entry in record_citations(record))
        if self.names is not None:
            self.names.prefetch(records)
        for record in records:
            judgments = citation_judgments(record.citations, view, self._record, admit)
            # Like every listing, recall counts a memory's missing code references; inspect lists them.
            repair = memory_support(self.observe(record.id), judgments,
                                    missing_names=self.names.missing(record) if self.names is not None else ())
            if repair is not None:
                self.flags[record.id] = repair
            # A citation the index has not judged yet needs its target looked up; one whose judgment
            # failed is read again, so the failure reaches the caller as it did before this pass was shared.
            if any(judgment.followable or judgment.status in ('pending', 'unavailable') and read_citation(
                    entry, view, self._record, admit, need_target=True).followable
                   for entry, judgment in zip(record.citations, judgments, strict=True)):
                self._connect(record.id, 'cites', 'out')

    def _citations_in(self, records, documents) -> None:
        # The index names memories a current citation targets; as for outgoing
        # citations, a walk must also be able to follow one of them.
        for memory_id in sorted(cited_memories(self.conn, [record.id for record in records], consent=self.access.consent)):
            if self._followable_citation_into(memory_id, documents):
                self._connect(memory_id, 'cites', 'in')

    def _written(self, records, written) -> None:
        """The links each memory's present text writes to something held, and the links written to it."""
        ids = [record.id for record in records]
        written.prefetch(ids)
        for record in records:
            if kind := written.held_written_kind(record):
                self._connect(record.id, kind, 'out')
        for memory_id, kinds in incoming_written_kinds(self.conn, ids, consent=self.access.consent).items():
            for kind in sorted(kinds):
                self._connect(memory_id, kind, 'in')

    def _followable_citation_into(self, target: str, documents) -> bool:
        """Whether a walk would follow at least one current citation into ``target``."""
        from daecore.memory.citation_lookup import incoming_citations
        from daecore.memory.citation_upkeep import read_citation
        from daecore.storage.index.citation_reading import IndexCitationView

        access = self.access
        found, _after, _examined = incoming_citations(
            self.snapshot, self.conn, target, visible_scopes=access.scopes, consent=access.consent,
            limit=_INCOMING_CHECKED, examine=_INCOMING_CHECKED, documents=documents,
        )
        view = IndexCitationView(self.conn, access.scopes, roots=access.roots, documents=documents)
        return any(read_citation(citation.entry, view, self._record, access.admit, reading=citation.reading,
                                 need_target=True).followable for citation in found)


def _passages_linking(conn, passages: Sequence[str], view) -> dict[str, str]:
    """Resolve each returned file's links once, under the same visibility."""
    from daecore.documents.identity import document_id
    from daecore.documents.resolution import LinkSource
    from daecore.storage.index.document_reads import (
        read_document_link_prefixes,
        read_document_links,
    )

    if not passages:
        return {}
    placeholders = ','.join('?' for _ in passages)
    rows = conn.execute(
        f'SELECT id, workspace_id, source_path FROM chunks WHERE id IN ({placeholders})', tuple(passages),
    ).fetchall()
    documents = {str(row[0]): document_id(str(row[1]), str(row[2])) for row in rows}
    sources = {documents[str(row[0])]: LinkSource(str(row[1]), str(row[2])) for row in rows}
    linking = {}
    size = 16
    prefixes = read_document_link_prefixes(conn, sorted(sources), limit=size)
    for identity, source in sources.items():
        batch = prefixes.pop(identity)
        while batch:
            found = next((link.relationship for link in batch
                          if view.resolve(link, source, classify_unheld=False).resolved), None)
            if found is not None:
                linking[identity] = found
                break
            if len(batch) < size:
                break
            after = batch[-1].start, batch[-1].ordinal
            batch = read_document_links(conn, identity, first=0, last=None, after=after, limit=size)
    return {passage: linking[document] for passage, document in documents.items() if document in linking}


def cited_memories(conn, memory_ids: Collection[str], *, consent: dict) -> set[str]:
    """Targets a current visible memory's body cites."""
    from daecore.memory.citation_lookup import cited_targets
    from daecore.memory.policy import canonical_selection_sql

    return cited_targets(conn, memory_ids, database='canonical_memory', selection=canonical_selection_sql(
        consent, current=True, database='canonical_memory',
    ))


def incoming_written_kinds(conn, memory_ids: Collection[str], *, consent: dict) -> dict[str, set[str]]:
    """Current visible writers by written form, using the indexed ID predicate."""
    if not memory_ids:
        return {}
    from daecore.memory.policy import indexed_memory_selection

    found = {}
    for form, kind in (('explicit', 'points_to'), ('mention', 'mentions')):
        predicate, params = incoming_memory_mentions_sql(indexed_memory_selection(consent, current=True),
                                                         targets=indexed_memory_selection(consent, current=False), form=form)
        for row in conn.execute(
            f'SELECT rec.id FROM (SELECT value AS id FROM json_each(?)) rec WHERE {predicate}',
            (json.dumps(sorted(memory_ids)), *params),
        ):
            found.setdefault(str(row[0]), set()).add(kind)
    return found
