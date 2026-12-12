"""Verify ranked text identities and assemble bounded, eligible provenance pages."""
from __future__ import annotations

from itertools import batched

from daecore.evidence_dates import source_date
from daecore.memory.records.coordinates import governance
from daecore.retrieval._contract_primitives import OTHER_FILES_SHOWN
from daecore.retrieval.selection import ChunkSelection
from daecore.storage.index.schema import drop_digest_storage


class SearchResultRows:
    """Read result records from the caller's active query connection."""

    def __init__(self, connection):
        self.conn = connection

    def read_texts(self, atom_ids):
        """Read and verify each candidate text once within the query snapshot."""
        if not atom_ids:
            return {}
        placeholders = ','.join('?' for _ in atom_ids)
        rows = self.conn.execute(
            'SELECT atom_id, text_sha256_bytes FROM search_atoms INDEXED BY search_atom_hash_lookup '
            f'WHERE atom_id IN ({placeholders})',
            tuple(atom_ids),
        ).fetchall()
        from daecore.storage.index.payloads import read_text_payloads

        texts = read_text_payloads(self.conn, (row[1] for row in rows))
        by_id = {int(row[0]): (row[1], text) for row, text in zip(rows, texts, strict=True)}
        if len(by_id) != len(set(atom_ids)):
            raise RuntimeError('ranked search text is missing from its query snapshot')
        return by_id


    def _provenance_page(self, atom_id, selected):
        """Choose at most eight eligible references, retaining a shared corpus copy."""
        limit = 8
        references = self.conn.execute(
            'SELECT c.id, c.memory_id FROM search_occurrences c '
            f'WHERE c.atom_id=? AND ({selected.sql}) '
            "ORDER BY CASE WHEN c.memory_id GLOB 'mem_*' THEN 0 "
            f'WHEN c.memory_id IS NOT NULL THEN 1 ELSE 2 END, c.id LIMIT {limit}',
            (int(atom_id), *selected.parameters),
        ).fetchall()
        if not references:
            raise RuntimeError('ranked search text has no eligible canonical occurrence')
        # A short page contains every eligible copy, including any file citation.
        if len(references) < limit:
            return atom_id, [row['id'] for row in references], len(references)
        if references[0]['memory_id'] is not None and not any(row['memory_id'] is None for row in references):
            corpus_reference = self.conn.execute(
                'SELECT c.id, c.memory_id FROM search_occurrences c '
                f'WHERE c.atom_id=? AND c.memory_id IS NULL AND ({selected.sql}) '
                'ORDER BY c.id LIMIT 1', (int(atom_id), *selected.parameters),
            ).fetchone()
            if corpus_reference is not None:
                # Presentation of one shared text retains both authorities.
                # This changes references only, never candidates or rank.
                references[-1] = corpus_reference
        count = int(self.conn.execute(
            'SELECT count(*) FROM search_occurrences c '
            f'WHERE c.atom_id=? AND ({selected.sql})', (int(atom_id), *selected.parameters),
        ).fetchone()[0])
        return atom_id, [row['id'] for row in references], count


    def _read_occurrences(self, pages, selected):
        """Read only the already bounded reference ids and recheck their eligibility."""
        ids = [chunk_id for _atom, page, _count in pages for chunk_id in page]
        # Drive the join from the requested IDs. Otherwise SQLite can choose the
        # corpus-state index and visit every live passage for a file-only query.
        requested = ','.join('(?)' for _ in ids)
        by_id = {row['id']: row for row in self.conn.execute(
            f'SELECT c.rowid AS chunk_rowid, c.* FROM (VALUES {requested}) AS wanted '
            f'CROSS JOIN chunks c ON c.id=wanted.column1 WHERE ({selected.sql})',
            (*ids, *selected.parameters),
        )}
        if len(by_id) != len(set(ids)):
            raise RuntimeError('ranked search text has no eligible canonical occurrence')
        return by_id

    def _materialize_page(self, page, by_id, texts, selected):
        """Bind every displayed reference to the exact text that was ranked."""
        atom_id, references, count = page
        rows = [by_id[chunk_id] for chunk_id in references]
        digest, text = texts[int(atom_id)]
        if any(row['content_ref_bytes'] != digest for row in rows):
            raise RuntimeError('ranked search text differs from its canonical occurrence')
        representative = drop_digest_storage(dict(rows[0]))
        representative.pop('content_ref')
        representative['text_sha256'] = digest.hex()
        representative['content'] = text
        representative['rowid'] = int(atom_id)
        representative['provenance_count'] = count
        if count > 1:
            # Rank and representative are fixed. Count file locations over the complete eligible
            # set, including locations beyond the bounded page of occurrence references.
            other = self.other_locations(atom_id, selected, representative['workspace_id']
                                         if representative['memory_id'] is None else None,
                                         representative['source_path'])
            if other:
                representative['also_in'] = other
        representative['provenance'] = [
            {key: row[key] for key in (
                'id', 'memory_id', 'workspace_id', 'source', 'source_path', 'section_path',
                'qrel_target_id', 'atom_identity', 'content_revision_id',
                'revision_occurrence_id', 'correction_revision_identity',
            )}
            for row in rows
        ]
        return representative

    def other_locations(self, atom_id, selected, workspace, source_path):
        """Other visible corpus files holding this exact ranked text, inside the caller's snapshot."""
        rows = self.conn.execute(
            'SELECT workspace_id, source_path, count(*) OVER () FROM ('
            'SELECT DISTINCT c.workspace_id, p.source_path FROM search_occurrences c '
            'JOIN chunks p ON p.id=c.id WHERE c.atom_id=? AND c.memory_id IS NULL '
            f'AND ({selected.sql}) AND (c.workspace_id, p.source_path) IS NOT (?, ?)) '
            'ORDER BY workspace_id, source_path LIMIT ?',
            (atom_id, *selected.parameters, workspace, source_path, OTHER_FILES_SHOWN),
        ).fetchall()
        if rows:
            return {'count': rows[0][2], 'files': [{'workspace_id': ws, 'source_path': path} for ws, path, _ in rows]}
        return None

    def fetch(self, atom_ids, *, selection=None, texts=None):
        """Hydrate a bounded provenance page per selected text, in ranked order.

        All occurrences remain in the encrypted catalog. The packet names the
        complete count and exact text identity when its provenance page is short.
        Eligibility applies to every exposed reference, not just a representative.
        """
        if not atom_ids or self.conn is None:
            return []
        selected = selection if selection is not None else ChunkSelection()
        texts = self.read_texts(atom_ids) if texts is None else texts
        result = []
        # Each round trip decodes at most 64 eight-reference pages. This also
        # bounds wide-row buffering for dense searches with larger result caps.
        for atom_batch in batched(atom_ids, 64):
            pages = [self._provenance_page(atom_id, selected) for atom_id in atom_batch]
            # Keep the indexed per-text selection bounded before reading wide
            # canonical rows, even when a passage has millions of occurrences.
            by_id = self._read_occurrences(pages, selected)
            result.extend(self._materialize_page(page, by_id, texts, selected) for page in pages)
        return result


    def to_result(self, row, score=None):
        origin = row['origin']
        origin_subtype = row['origin_subtype']
        # Chunk rows are never revalidated on read, so a malformed origin
        # degrades governance to None: one malformed row must not take down
        # every recall.
        try:
            row_governance = governance(origin).value if origin is not None else None
        except ValueError:
            row_governance = None
        return {
            **source_date(row),
            'chunk_id': row['id'],
            'search_text_id': row['text_sha256'],
            'provenance': row['provenance'],
            'provenance_count': row['provenance_count'],
            'also_in': row.get('also_in'),
            'text': row['content'],
            'content': row['content'],
            # The leading title and heading frame the parser prepended, which
            # recall shows as metadata rather than inside the excerpt.
            'header_length': row['header_length'] or 0,
            "source": row["source"],
            "source_path": row["source_path"],
            "section_path": row["section_path"],
            "type": row["type"],
            "title": row["title"],
            # Finds this passage's labels once selection is final.
            "classifier_input_digest": row["classifier_input_digest"],
            "memory_id": row["memory_id"],
            "qrel_target_id": row["qrel_target_id"],
            "source_uid": row["source_uid"],
            "revision_occurrence_id": row["revision_occurrence_id"],
            "content_revision_id": row["content_revision_id"],
            "content_blob_id": row["content_blob_id"],
            "atom_identity": row["atom_identity"],
            "passage_content_hash": row["passage_content_hash"],
            "correction_revision_identity": row["correction_revision_identity"],
            "workspace_id": row["workspace_id"],
            "origin": origin,
            "origin_subtype": origin_subtype,
            "governance": row_governance,
            "corpus_state": row["corpus_state"],
            "invalid_at": row["invalid_at"],
            "corpus_date": row["corpus_date"],
            "score": float(score) if score is not None else None,
        }
