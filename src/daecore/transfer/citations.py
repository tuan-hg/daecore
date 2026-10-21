"""Citation conversion over the sender's encrypted temporary database.

Captured files, retained assertions and conversion decisions stay on disk.
Only one assertion and a small cache of files and owned copies are read at a
time. Publication rewrites a member and its history from the same decisions.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Any

from daecore.document_formats import MARKDOWN_DOCUMENT_SUFFIXES
from daecore.documents.locators import locator_from_binding, read_locator
from daecore.documents.outline import outline_document
from daecore.documents.text import normalize_document_text
from daecore.memory.mirrored_documents import MAX_CACHED_FILES, MirroredFile
from daecore.memory.records.citations import CitationError, CitationTarget, quote_span
from daecore.transfer.contracts import TransferRefusal

_TABLES = ('citation_files', 'citation_native_files', 'citation_copies', 'citation_targets',
           'citation_assertions', 'citation_candidates', 'citation_taken', 'citation_decisions')
_DDL = (
    'CREATE TABLE citation_files (id TEXT PRIMARY KEY, scope TEXT, path TEXT, digest TEXT, content TEXT)',
    'CREATE TABLE citation_native_files (native_id TEXT PRIMARY KEY, file_id TEXT)',
    'CREATE TABLE citation_copies (id TEXT PRIMARY KEY, binding TEXT, content TEXT)',
    'CREATE TABLE citation_targets (native_id TEXT PRIMARY KEY, copy_id TEXT)',
    'CREATE TABLE citation_assertions (owner TEXT, edge TEXT, version TEXT, entry TEXT, '
    'PRIMARY KEY(owner, edge, version)) WITHOUT ROWID',
    'CREATE TABLE citation_candidates (owner TEXT, edge TEXT, converted TEXT, target TEXT, binding TEXT, span TEXT, '
    'PRIMARY KEY(owner, edge)) WITHOUT ROWID',
    'CREATE TABLE citation_taken (owner TEXT, edge TEXT, PRIMARY KEY(owner, edge)) WITHOUT ROWID',
    'CREATE TABLE citation_decisions (edge TEXT PRIMARY KEY, converted TEXT, target TEXT, binding TEXT, span TEXT)',
)


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


@dataclass(frozen=True)
class OwnedCopy:
    target_id: str
    binding: dict[str, str]
    content: str


def _mint(owner, target, entry):
    from daecore.evidence_identity import (
        EvidenceIdentityError,
        EvidenceKind,
        require_canonical_kind,
    )
    from daecore.memory.records.citations import (
        edge_identity,
        note_edge_identity,
        reason_edge_identity,
    )
    from daecore.memory.records.contracts import is_revision_token

    quotes = {'target': target, 'source_quote': entry.get('source_quote'), 'target_quote': entry.get('target_quote')}
    if owner[0] == 'body':
        return edge_identity(source_id=owner[1], source_incarnation_id=owner[2], **quotes)
    if owner[0] == 'correction':
        return reason_edge_identity(correction_id=owner[1], **quotes)
    try:
        require_canonical_kind(owner[1], EvidenceKind.EVENT, operation='transfer note citation')
    except EvidenceIdentityError as exc:
        raise TransferRefusal('source_state_inconsistent',
                              'a note citation cannot be converted without its canonical annotation event id',
                              repair='daecore doctor --verbose') from exc
    if not is_revision_token(owner[2]):
        raise TransferRefusal('source_state_inconsistent',
                              'a note citation cannot be converted without its valid note revision',
                              repair='daecore doctor --verbose')
    return note_edge_identity(annotation_event_id=owner[1], revision=owner[2], **quotes)


class CitationConversion:
    """Convert only current support, preserving unconverted locators exactly.

    Every retained version of an edge must agree on an eligible owned copy.
    For one owner's colliding edges the lowest original edge converts; other
    citations retain their locators. A body's self-citation never converts.
    The connection and its transaction belong to SenderStaging.
    """

    def __init__(self, connection) -> None:
        self._conn = connection
        self._changed = False
        for statement in _DDL:
            connection.execute(statement)

    def capture(self, native_id: str, mirrored: MirroredFile | None) -> None:
        if mirrored is None:
            return
        key = _json((mirrored.scope, mirrored.path, mirrored.digest))
        if self._conn.execute('SELECT 1 FROM citation_files WHERE id=?', (key,)).fetchone() is None:
            self._conn.execute('INSERT INTO citation_files VALUES (?, ?, ?, ?, ?)',
                               (key, mirrored.scope, mirrored.path, mirrored.digest, mirrored.outline.text))
        self._conn.execute('INSERT INTO citation_native_files VALUES (?, ?)', (native_id, key))

    def offer(self, native_id: str, copy: OwnedCopy) -> None:
        self._conn.execute('INSERT OR IGNORE INTO citation_copies VALUES (?, ?, ?)',
                           (copy.target_id, _json(copy.binding), copy.content))
        self._conn.execute('INSERT INTO citation_targets VALUES (?, ?)', (native_id, copy.target_id))

    def _observe(self, owner, entries) -> None:
        if not isinstance(entries, list):
            return
        owner = _json(owner)
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get('edge_id'), str):
                continue
            support = _json([entry.get(key) for key in ('target_id', 'target_binding', 'target_quote')])
            version = hashlib.sha256(support.encode('utf-8')).hexdigest()
            self._conn.execute('INSERT OR IGNORE INTO citation_assertions VALUES (?, ?, ?, ?)',
                               (owner, entry['edge_id'], version, _json(entry)))

    def observe_record(self, payload: dict[str, Any]) -> None:
        from daecore.memory.records.contracts import ANNOTATIONS_KEY, ANNOTATIONS_STALE_KEY

        self._observe(('body', str(payload.get('id')), str(payload.get('incarnation_id'))), payload.get('citations'))
        metadata = payload.get('metadata')
        for key in (ANNOTATIONS_KEY, ANNOTATIONS_STALE_KEY):
            for note in (metadata.get(key) if isinstance(metadata, dict) else None) or ():
                if isinstance(note, dict):
                    self._observe(('note', note.get('event_id'), note.get('revision')), note.get('citations'))

    def observe_event(self, payload: dict[str, Any], *, incarnations: Mapping[str, str]) -> None:
        kind, metadata = payload.get('event_type'), payload.get('metadata')
        if not isinstance(metadata, dict):
            return
        if kind == 'citations_changed':
            record_id = str(payload.get('record_id'))
            if record_id in incarnations:
                self._observe(('body', record_id, incarnations[record_id]), metadata.get('added'))
        elif kind in {'annotated', 'annotation_edited'}:
            pointer = payload.get('event_id') if kind == 'annotated' else metadata.get('annotation_event_id')
            self._observe(('note', pointer, metadata.get('revision')), metadata.get('citations'))
        elif kind == 'superseded':
            self._observe(('correction', str(metadata.get('correction_id'))), metadata.get('reason_citations'))

    @staticmethod
    def _candidate(entry, target) -> tuple[OwnedCopy, list[int] | None] | None:
        copy, mirrored = target
        if copy is None or mirrored is None:
            return None
        try:
            locator = locator_from_binding(entry.get('target_binding'), quote=entry.get('target_quote'), span=None)
        except (TypeError, ValueError):
            return None
        if (locator.scope, locator.path) != (mirrored.scope, mirrored.path):
            return None
        reading = read_locator(locator, mirrored.outline, bytes.fromhex(mirrored.digest))
        if reading.status != 'current':
            return None
        if locator.quote is None:
            # A passage can name a larger section or subtree. The copied
            # record must contain that complete scope, not just its first part.
            outline = mirrored.outline
            region = outline.entries[reading.entry or 0]
            start = 0 if locator.cited == 'file' else region.heading_end
            end = region.own_end if locator.cited == 'section' else region.subtree_end
            # Native copies trim framing newlines and add display headers.
            # Keep interior spacing and indentation exact, as in status reads.
            scope = outline.text.encode('utf-8')[start:end].decode('utf-8').strip('\n')
            if not scope or scope not in normalize_document_text(copy.content):
                return None
            return copy, None
        try:
            return copy, quote_span(copy.content, locator.quote, role='target_quote', within='the copied memory')
        except CitationError:
            return None

    def decide(self) -> None:
        """Stream edges and their versions, then resolve collisions in edge order."""
        @lru_cache(maxsize=MAX_CACHED_FILES)
        def file(file_id):
            scope, path, digest, text = self._conn.execute(
                'SELECT scope, path, digest, content FROM citation_files WHERE id=?', (file_id,),
            ).fetchone()
            return MirroredFile(scope, path, digest, outline_document(
                text, markdown=PurePosixPath(path).suffix.lower() in MARKDOWN_DOCUMENT_SUFFIXES,
            ))

        # Adjacent retained versions share a target. Keep that one owned body
        # while the file cache separately avoids repeating expensive parses.
        @lru_cache(maxsize=1)
        def target(native_id):
            row = self._conn.execute(
                'SELECT c.id, c.binding, c.content, f.file_id FROM citation_targets t '
                'JOIN citation_copies c ON c.id=t.copy_id '
                'JOIN citation_native_files f ON f.native_id=t.native_id WHERE t.native_id=?', (native_id,),
            ).fetchone()
            if row is None:
                return None, None
            return OwnedCopy(row[0], json.loads(row[1]), row[2]), row[3]

        try:
            edges = self._conn.execute('SELECT owner, edge FROM citation_assertions GROUP BY owner, edge ORDER BY owner, edge')
            for owner_key, edge in edges:
                owner, candidate, first = json.loads(owner_key), None, None
                valid = True
                for (raw,) in self._conn.execute(
                    'SELECT entry FROM citation_assertions WHERE owner=? AND edge=? ORDER BY version', (owner_key, edge),
                ):
                    entry = json.loads(raw)
                    copy, file_id = target(entry.get('target_id'))
                    found = self._candidate(entry, (copy, file(file_id) if file_id is not None else None))
                    if found is None or (owner[0] == 'body' and found[0].target_id == owner[1]):
                        valid = False
                        break
                    if first is None:
                        first, candidate = entry, found
                    elif found != candidate:
                        valid = False
                        break
                if not valid or candidate is None:
                    self._conn.execute('INSERT OR IGNORE INTO citation_taken VALUES (?, ?)', (owner_key, edge))
                    continue
                copy, span = candidate
                converted = _mint(owner, CitationTarget(copy.target_id, copy.content, copy.binding), first)
                self._conn.execute('INSERT INTO citation_candidates VALUES (?, ?, ?, ?, ?, ?)',
                                   (owner_key, edge, converted, copy.target_id, _json(copy.binding), _json(span)))
            for owner, edge, converted, target_id, binding, span in self._conn.execute(
                'SELECT owner, edge, converted, target, binding, span FROM citation_candidates ORDER BY owner, edge',
            ):
                inserted = self._conn.execute('INSERT OR IGNORE INTO citation_taken VALUES (?, ?)', (owner, converted))
                if not inserted.rowcount:
                    self._conn.execute('INSERT OR IGNORE INTO citation_taken VALUES (?, ?)', (owner, edge))
                    continue
                self._conn.execute('INSERT INTO citation_decisions VALUES (?, ?, ?, ?, ?)',
                                   (edge, converted, target_id, binding, span))
                self._changed = True
        finally:
            target.cache_clear()
            file.cache_clear()

    def _decisions(self, edges) -> dict[str, dict]:
        if not self._changed or not edges:
            return {}
        return {row[0]: {'edge_id': row[1], 'target_id': row[2], 'target_binding': json.loads(row[3]),
                         'target_span': json.loads(row[4])}
                for row in self._conn.execute(
                    'SELECT edge, converted, target, binding, span FROM citation_decisions '
                    'WHERE edge IN (SELECT value FROM json_each(?))', (_json(edges),),
                )}

    def record(self, payload: dict[str, Any]) -> dict[str, Any]:
        from daecore.memory.records.contracts import ANNOTATIONS_KEY, ANNOTATIONS_STALE_KEY

        keys = (ANNOTATIONS_KEY, ANNOTATIONS_STALE_KEY)
        metadata = payload.get('metadata')
        notes = [note for key in keys for note in (metadata.get(key) or ()) if isinstance(note, dict)] \
            if isinstance(metadata, dict) else []
        collections = [payload.get('citations'), *(note.get('citations') for note in notes)]
        decisions = self._decisions([entry['edge_id'] for entries in collections if isinstance(entries, list)
                                     for entry in entries if isinstance(entry, dict) and 'edge_id' in entry])
        if not decisions:
            return payload
        rewritten = dict(payload)
        if 'citations' in payload:
            rewritten['citations'] = self._entries(payload['citations'], decisions)
        if isinstance(metadata, dict):
            metadata = dict(metadata)
            for key in keys:
                if isinstance(metadata.get(key), list):
                    metadata[key] = [{**note, 'citations': self._entries(note['citations'], decisions)}
                                     if isinstance(note, dict) and 'citations' in note else note for note in metadata[key]]
            rewritten['metadata'] = metadata
        return rewritten

    @staticmethod
    def _entries(entries, decisions):
        return [{**entry, **decisions.get(entry.get('edge_id'), {})} if isinstance(entry, dict) else entry
                for entry in entries] if isinstance(entries, list) else entries

    def event(self, payload: dict[str, Any]) -> dict[str, Any]:
        kind, metadata = payload.get('event_type'), payload.get('metadata')
        fields = {'citations_changed': 'added', 'annotated': 'citations',
                  'annotation_edited': 'citations', 'superseded': 'reason_citations'}
        field = fields.get(kind)
        if field is None or not isinstance(metadata, dict):
            return payload
        entries = metadata.get(field)
        edges = [entry['edge_id'] for entry in entries if isinstance(entry, dict) and 'edge_id' in entry] \
            if isinstance(entries, list) else []
        if kind == 'citations_changed':
            edges += [*(metadata.get('removed') or ()), *(metadata.get('reasserted') or ())]
        decisions = self._decisions(edges)
        if not decisions:
            return payload
        metadata = {**metadata, field: self._entries(entries, decisions)}
        if kind == 'citations_changed':
            for key in ('removed', 'reasserted'):
                metadata[key] = [decisions.get(edge, {}).get('edge_id', edge) for edge in metadata.get(key) or ()]
        return {**payload, 'metadata': metadata}

    def discard(self) -> None:
        for table in _TABLES:
            self._conn.execute(f'DROP TABLE {table}')
        self._changed = False
