"""Every read of stored records, their revisions and what is derived from them."""
from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from typing import Any

from daecore.memory.canonical import (
    _facet_labels,
    _imported_files,
    _mirrors,
    _name_history,
    _projection,
    _returns,
    _rows,
    correction_winners,
)
from daecore.memory.canonical._facet_labels import StoredLabel
from daecore.memory.canonical._revisions import require_write_time
from daecore.memory.canonical.erasure_ledger import ERASURE_GENERATION_FLOOR_META_KEY
from daecore.memory.canonical.errors import MAX_PROJECTION_ATTEMPTS, MemoryStoreIntegrityError
from daecore.memory.canonical.record_holds import decode_or_hold, decode_record
from daecore.memory.records.revisions import ObservedMemory
from daecore.memory.records.schema import MemoryRecord, ProjectionObligation

_UNHELD_RECORDS = 'records WHERE id NOT IN (SELECT record_id FROM record_holds)'
_OBSERVED_COLUMNS = ('id, incarnation_id, document AS payload, state_revision, '
                     '(SELECT value FROM daecore_meta WHERE key=?) AS publication_epoch')


# A check that only reads, and decides again under the writer lock, must not write: there a damaged
# record raises instead of being held, and the writer's own read holds it.
_READS_WITHOUT_HOLDS: ContextVar[bool] = ContextVar('canonical_reads_without_holds', default=False)


@contextmanager
def reads_without_holds() -> Iterator[None]:
    """Within this scope, reading a damaged record raises ``MemoryStoreIntegrityError`` and writes nothing."""
    token = _READS_WITHOUT_HOLDS.set(True)
    try:
        yield
    finally:
        _READS_WITHOUT_HOLDS.reset(token)


class RecordReads:
    """The canonical database's record queries.

    The inheriting database supplies ``_connection``, which every query reads
    through, and ``_mode``.
    """

    def _connection(self) -> Any:
        raise NotImplementedError

    def _decode_or_hold(self, row: Any) -> MemoryRecord | None:
        """Decode one row or atomically isolate its exact malformed payload."""
        return decode_or_hold(row, isolate=self._isolate_record,
                              read_only=self._mode == 'recovery-ro' or _READS_WITHOUT_HOLDS.get())

    def _documents(self, columns, source, parameters=(), *, memory='records.id', correction_facts=True):
        """Read bodies, edit tokens and correction facts in one statement, so they come from one snapshot.

        The read opens no transaction: this connection is shared between threads, and ending a transaction on it
        would cut short a statement another thread is reading. ``memory`` is how ``source`` names a row's id.
        A reader that uses neither what a memory replaced nor the dates it inherited leaves the correction facts
        out, so its read costs the same however many corrections name the memory.
        """
        if not correction_facts:
            rows = self._connection().execute(f'SELECT {columns} FROM {source}', parameters).fetchall()
            return [(row, ({}, [])) for row in rows]
        rows = self._connection().execute(
            f'SELECT {columns}, {correction_winners.fact_columns(memory)} FROM {source}', parameters).fetchall()
        return [(row, correction_winners.read_facts(row['inherited_dates'], row['replaced_ids'])) for row in rows]

    def _document(self, row, facts, *, observed=False):
        from daecore.memory.canonical._revisions import observe

        record = self._decode_or_hold(row)
        if record is None:
            return None
        record.correction_dates, record.linked_memory_ids = facts
        return observe(record, row) if observed else record

    def require_write_time(self, record_ids: Iterable[str], at: datetime) -> None:
        """Refuse a local change earlier than its records, current notes or retained events."""
        require_write_time(self._connection(), record_ids, at)

    def read_records(self) -> dict[str, MemoryRecord]:
        """Return ``{id: MemoryRecord}`` for every stored record."""
        documents = self._documents('id, document AS payload', _UNHELD_RECORDS)
        return {record.id: record for row, facts in documents if (record := self._document(row, facts)) is not None}

    def has_records(self) -> bool:
        """Whether the canonical store contains any memory identity."""
        conn = self._connection()
        return conn.execute('SELECT 1 FROM records LIMIT 1').fetchone() is not None

    def read_native_mirror_record_ids(
        self,
        consent_key: str,
    ) -> tuple[str, ...]:
        """Return one consent unit's exact identities, including held rows."""

        return _mirrors.record_ids(
            self._connection(),
            consent_key,
        )

    def read_native_source_records(self, consent_key: str) -> dict[str, MemoryRecord]:
        """Return ``{id: MemoryRecord}`` for one consent unit's readable mirrors, found through its index."""
        documents = self._documents(
            'r.id, r.document AS payload',
            "record_queries q JOIN records r ON r.id = q.id WHERE q.origin = 'imported' "
            'AND q.source_consent_key = ? AND r.id NOT IN (SELECT record_id FROM record_holds)',
            (consent_key,), memory='r.id', correction_facts=False)
        return {record.id: record for row, facts in documents if (record := self._document(row, facts)) is not None}

    def read_records_by_id(self, record_ids: list[str]) -> list[MemoryRecord]:
        """The readable records among ``record_ids``, in the order given, without correction facts; a missing,
        held or unreadable one is left out."""
        found = {}
        for offset in range(0, len(record_ids), 400):
            batch = record_ids[offset:offset + 400]
            documents = self._documents(
                'r.id, r.document AS payload',
                'records r LEFT JOIN record_holds h ON h.record_id = r.id '
                f'WHERE h.record_id IS NULL AND r.id IN ({",".join("?" * len(batch))})',
                batch, memory='r.id', correction_facts=False)
            found.update((record.id, record) for row, facts in documents
                         if (record := self._document(row, facts)) is not None)
        return [found[record_id] for record_id in record_ids if record_id in found]

    def read_native_records(self, record_ids: list[str]) -> list[MemoryRecord]:
        """Read one imported file's members by id, in the order given.

        A missing, held or unreadable member refuses the file's refresh
        instead of being mistaken for a new passage.
        """
        records = self.read_records_by_id(record_ids)
        if len(records) != len(record_ids):
            found = {record.id for record in records}
            missing = next(record_id for record_id in record_ids if record_id not in found)
            raise MemoryStoreIntegrityError(
                f'native file reconciliation cannot read {missing}; run `daecore doctor -v`')
        return records

    def read_imported_file(self, source_id: str, path: str) -> _imported_files.ImportedFile | None:
        """One imported file's members, or None while it has none."""
        return _imported_files.read_file(self._connection(), source_id, path)

    def read_file_place(self, record_id: str) -> _imported_files.FilePlace | None:
        """Where one imported memory is in its file, or None for a memory of no file."""
        return _imported_files.read_place(self._connection(), record_id)

    def pending_file_publications(self, *, limit: int | None = None, max_attempts: int | None = None,
                                  due_at: float | None = None) -> list[_imported_files.FilePublication]:
        """Imported files the search index owes a publication, oldest first; ``due_at`` leaves out those waiting to
        read their file again until a later time."""
        return _imported_files.pending_publications(self._connection(), limit=limit, max_attempts=max_attempts,
                                                    due_at=due_at)

    def file_publication_current(self, seq: int) -> bool:
        """Whether a queued file publication is still the newest for its file."""
        return _imported_files.publication_current(self._connection(), seq)

    def imported_file_keys(self) -> list[tuple[str, str]]:
        """Every imported file the store keeps a record of, by source and path."""
        return [tuple(row) for row in self._connection().execute(
            'SELECT source_id, path FROM imported_files ORDER BY source_id, path')]

    def projection_pending_for(self, record_ids: list[str]) -> bool:
        """Whether a search update is still queued, within its retry budget, for any of these memories."""
        from daecore.memory.canonical.errors import MAX_PROJECTION_ATTEMPTS

        connection = self._connection()
        for offset in range(0, len(record_ids), 400):
            batch = record_ids[offset:offset + 400]
            if connection.execute(
                f'SELECT 1 FROM projection_outbox WHERE attempts < ? AND record_id IN ({",".join("?" * len(batch))}) '
                'LIMIT 1', (MAX_PROJECTION_ATTEMPTS, *batch)).fetchone() is not None:
                return True
        return False

    def peek_records(self, record_ids: list[str]) -> list[MemoryRecord]:
        """The records among ``record_ids`` this version can read, without isolating any.

        A held row is left out; so is a row this version cannot read, which
        stays as it is: a look at the memories beside another never holds one.
        """
        if not record_ids:
            return []
        rows = self._connection().execute(
            'SELECT r.id, r.document AS payload FROM records r LEFT JOIN record_holds h ON h.record_id = r.id '
            f'WHERE h.record_id IS NULL AND r.id IN ({",".join("?" * len(record_ids))})', record_ids,
        ).fetchall()
        decoded = (decode_record(str(row['id']), row['payload']) for row in rows)
        return [record for record, failure in decoded if failure is None]

    def iter_record_batches(self, *, batch_size: int = 256, consent=None, current_only=False):
        """Read bounded keyset pages, applying supplied access before decoding bodies."""
        if batch_size < 1:
            raise ValueError("record batch size must be positive")
        relation, stored = 'records r', 'r'
        predicate, parameters = 'r.id NOT IN (SELECT record_id FROM record_holds)', []
        if consent is not None:
            from daecore.memory.policy import canonical_selection_sql

            relation, stored = 'record_queries r JOIN records rec ON rec.id=r.id', 'rec'
            predicate, parameters = canonical_selection_sql(consent, current=current_only)
        last_id: str | None = None
        while True:
            seek = '' if last_id is None else ' AND r.id>?'
            values = [*parameters, *(() if last_id is None else (last_id,)), batch_size]
            documents = self._documents(
                f'r.id,{stored}.document AS payload',
                f'{relation} WHERE {predicate}{seek} ORDER BY r.id LIMIT ?', values, memory='r.id',
            )
            if not documents:
                break
            last_id = str(documents[-1][0]["id"])
            decoded = [self._document(row, facts) for row, facts in documents]
            yield [record for record in decoded if record is not None]

    def record_erasure_target_rows(self) -> list[tuple[str, str]]:
        """Every record's public id and authoritative incarnation id.

        Held rows are included and no payload is decoded. Ordering remains
        stable for approval output without making wall time part of erasure
        identity.
        """

        return [
            (str(row['id']), str(row['incarnation_id']))
            for row in self._connection().execute(
                'SELECT id, incarnation_id FROM records '
                'ORDER BY created_at, id'
            ).fetchall()
        ]

    def record_incarnations(self, record_ids: Iterable[str]) -> dict[str, str]:
        """Indexed incarnation lookup for an exact planning set."""

        ordered = tuple(dict.fromkeys(str(value) for value in record_ids))
        out: dict[str, str] = {}
        for offset in range(0, len(ordered), 400):
            batch = ordered[offset:offset + 400]
            if not batch:
                continue
            placeholders = ','.join('?' for _ in batch)
            out.update({
                str(row['id']): str(row['incarnation_id'])
                for row in self._connection().execute(
                    'SELECT id, incarnation_id FROM records '
                    f'WHERE id IN ({placeholders})',
                    batch,
                ).fetchall()
            })
        return out

    def _one_document(self, record_id, *, observed, correction_facts=True):
        from daecore.memory.canonical._revisions import PUBLICATION_EPOCH_KEY

        documents = self._documents(_OBSERVED_COLUMNS, _UNHELD_RECORDS + ' AND id=?',
                                    (PUBLICATION_EPOCH_KEY, record_id), correction_facts=correction_facts)
        return self._document(*documents[0], observed=observed) if documents else None

    def get_record(self, record_id: str, *, correction_facts: bool = True) -> MemoryRecord | None:
        """Read a current or retired body by primary key, with what it replaced and the dates it inherited unless
        ``correction_facts`` is off; those come from the decisions that name it as their replacement."""
        return self._one_document(record_id, observed=False, correction_facts=correction_facts)

    def observe_record(self, record_id: str, *, correction_facts: bool = True) -> ObservedMemory | None:
        """Read the body, correction facts and edit token from one snapshot, or withhold them together."""
        return self._one_document(record_id, observed=True, correction_facts=correction_facts)

    def require_revisions(self, expected: dict[str, str]) -> None:
        """Refuse with ``memory_changed`` unless each memory reads with its reviewed token in this snapshot,
        by the rule the commit applies again."""
        from daecore.memory.canonical._revisions import require_revisions

        require_revisions(self._connection(), expected)

    def observe_records(self, record_ids: Iterable[str] | None = None, *, correction_facts=True) -> list[ObservedMemory]:
        """Read bodies and edit tokens together, optionally restricted to the named IDs."""
        from daecore.memory.canonical._revisions import PUBLICATION_EPOCH_KEY

        source, parameters = _UNHELD_RECORDS, [PUBLICATION_EPOCH_KEY]
        if record_ids is not None:
            source += ' AND id IN (SELECT value FROM json_each(?))'
            parameters.append(json.dumps(list(record_ids)))
        documents = self._documents(_OBSERVED_COLUMNS, source, parameters, correction_facts=correction_facts)
        return [value for row, facts in documents if (value := self._document(row, facts, observed=True)) is not None]

    def record_exists(self, record_id: str) -> bool:
        """Identity-level presence check — held rows included.

        Erasure planning must be able to seal a quarantined record: its
        payload is unreadable, but its identity row is exactly what the
        erasure transaction deletes, so existence here is decided without
        decoding anything and without the hold exclusion serving reads apply.
        """
        row = self._connection().execute(
            'SELECT 1 FROM records WHERE id = ?', (record_id,),
        ).fetchone()
        return row is not None

    def query_revision(self) -> int:
        """Read only the changes that can invalidate a relevance snapshot."""
        row = self._connection().execute(
            'SELECT value FROM runtime_state WHERE key=?', (_rows._QUERY_REVISION_KEY,),
        ).fetchone()
        value = row[0] if row is not None else '0'
        if not str(value).isdecimal():
            raise MemoryStoreIntegrityError('the canonical query revision is invalid')
        return int(value)

    def links_revision(self, scopes) -> int:
        """Canonical graph changes visible to these scopes, independent of indexing."""
        return _rows.links_revision(self._connection(), scopes)

    def incoming_citation_candidates(self, target_id: str, *, document, moved, after, limit, consent, other_ids=()):
        """The citations current memories make of one target, a page at a time."""
        from daecore.memory.canonical.citation_index import incoming_candidates
        from daecore.memory.policy import canonical_selection_sql

        return incoming_candidates(
            self._connection(), target_id, document=document, moved=moved, after=after, limit=limit, other_ids=other_ids,
            selection=canonical_selection_sql(consent, current=True),
        )

    def withdrawal_revision(self) -> int:
        """Changes that remove current/visible evidence or rewrite current text."""
        row = self._connection().execute(
            'SELECT value FROM runtime_state WHERE key=?', (_rows._WITHDRAWAL_REVISION_KEY,),
        ).fetchone()
        value = str(row[0]) if row is not None else '0'
        if not value.isascii() or not value.isdecimal() or int(value) > 9223372036854775807:
            raise MemoryStoreIntegrityError('the canonical withdrawal revision is invalid')
        return int(value)

    def activity_revision(self) -> tuple[int, int]:
        """Eligibility and committed activity changes, without scanning event history.

        An existing store starts at zero until its next activity write. Bodies
        and cursors are process-owned, so no persisted cache needs that store's
        historical event count. Record/erasure changes also advance query_revision.
        """
        row = self._connection().execute(
            'SELECT value FROM runtime_state WHERE key=?', (_rows._ACTIVITY_REVISION_KEY,),
        ).fetchone()
        value = str(row[0]) if row is not None else '0'
        if not value.isascii() or not value.isdecimal():
            raise MemoryStoreIntegrityError('the canonical activity revision is invalid')
        return self.query_revision(), int(value)

    def record_revision(self) -> int:
        """Return the record-table revision without observing other tables."""
        row = self._connection().execute(
            'SELECT value FROM runtime_state WHERE key = ?',
            (_rows._RECORD_REVISION_KEY,),
        ).fetchone()
        if row is None:
            return 0
        try:
            return int(row[0])
        except (TypeError, ValueError) as exc:
            raise MemoryStoreIntegrityError(
                'memory record revision is malformed'
            ) from exc

    def read_mirror_presence_states(self) -> dict[str, Any]:
        """Read durable native-mirror absence evidence."""

        return _mirrors.presence_states(self._connection())

    def erasure_generation_floor(self, *, connection=None) -> int:
        """The monotone completed-erasure floor this store proves existed."""
        row = (connection if connection is not None else self._connection()).execute(
            'SELECT value FROM daecore_meta WHERE key = ?',
            (ERASURE_GENERATION_FLOOR_META_KEY,),
        ).fetchone()
        if row is None:
            return 0
        try:
            return max(0, int(str(row['value']).strip()))
        except (TypeError, ValueError) as exc:
            raise MemoryStoreIntegrityError(
                'the stored erasure-generation floor is malformed'
            ) from exc

    def publication_generation_floor(self) -> int:
        """Read fresh publication state using this owner's file/schema admission.

        No generation value or connection is retained. Reusing the existing
        integrity proof avoids a whole-store scan at preparation and handoff;
        a replacement or schema change still requires full validation.
        """
        with self.metadata_snapshot() as connection:
            return self.erasure_generation_floor(connection=connection)

    def recall_return_facts(self, memory_ids: Iterable[str]):
        from daecore.memory.canonical import recall_returns
        from daecore.memory.canonical.errors import MemoryStoreReadError
        from daecore.storage.database import DB_ERRORS

        try:
            return recall_returns.read(self._connection(), memory_ids)
        except DB_ERRORS as exc:
            raise MemoryStoreReadError('Recall returns could not be read.') from exc

    def delivery_revision(self, memory_id: str | None = None):
        from daecore.memory.canonical import recall_returns

        return recall_returns.revision(self._connection(), memory_id)

    def delivery_page(self, record_id: str, *, limit: int, after: tuple[str, int] | None = None):
        """One page of delivered links and the position from which to continue."""
        return _returns.delivery_page(self._connection(), record_id, limit=limit, after=after)

    def query_occurrence_count_for_record(self, record_id: str) -> int:
        """Exact retained delivered-query count naming ``record_id``."""
        return _returns.query_occurrence_count_for_record(self._connection(), record_id)

    def query_occurrence(self, occurrence_id: str) -> dict[str, Any] | None:
        """One occurrence with its retained result links, or None."""
        return _returns.query_occurrence(self._connection(), occurrence_id)

    def pending_projection(
        self,
        *,
        limit: int | None = None,
        max_attempts: int | None = None,
        newest_first: bool = False,
    ) -> list[ProjectionObligation]:
        return _projection.pending(
            self._connection(), limit=limit, max_attempts=max_attempts, newest_first=newest_first,
        )

    def is_record_held(self, record_id: str) -> bool:
        """Whether maintenance currently holds this record against mutation."""
        row = self._connection().execute(
            'SELECT 1 FROM record_holds WHERE record_id = ?', (record_id,),
        ).fetchone()
        return row is not None

    def name_published_round(self) -> int | None:
        return _name_history.published_round(self._connection())

    def name_predecessor_round(self) -> int | None:
        """The round a new one builds from: the published round, or the converted baseline before the first."""
        return _name_history.predecessor(self._connection())

    def name_review_revision(self) -> int:
        return _name_history.review_revision(self._connection())

    def name_removal_revision(self) -> int:
        return _name_history.removal_revision(self._connection())

    def name_assertion_revision(self) -> int:
        return _name_history.assertion_revision(self._connection())

    def name_round_published_at(self, round_id):
        return _name_history.published_at(self._connection(), round_id)

    def name_round_projects(self, round_id):
        return _name_history.round_projects(self._connection(), round_id)

    def name_round_assertions(self, round_id, record_ids):
        return _name_history.round_assertions(self._connection(), round_id, record_ids)

    def name_round_names(self, round_id, record_ids):
        return _name_history.round_names(self._connection(), round_id, record_ids)

    def name_round_rows(self, round_id, record_ids, *, files: bool = False):
        return _name_history.round_rows(self._connection(), round_id, record_ids, files=files)

    def name_round_evidence(self, round_id, targets, descriptions):
        return _name_history.round_evidence(self._connection(), round_id, targets, descriptions)

    def check_staged_names(self, before, round_id, live, checked, set_aside, headers):
        return _name_history.check_staged_names(self._connection(), before, round_id, live, checked, set_aside, headers)

    def name_git_witnesses(self, round_id, record_ids):
        return _name_history.git_witnesses(self._connection(), round_id, record_ids)

    def name_alias_pairs(self, alias_map):
        return _name_history.alias_pairs(self._connection(), alias_map)

    def name_flag_candidates(self, round_id):
        return _name_history.flag_candidates(self._connection(), round_id)

    def name_floors(self, round_id):
        return _name_history.floors(self._connection(), round_id)

    def name_alias_map_whole(self, alias_map) -> bool:
        return _name_history.alias_map_whole(self._connection(), alias_map)

    def name_round_staging(self, round_id, before, removals) -> bool:
        return _name_history.staging(self._connection(), round_id, before, removals)

    def name_staged_round(self, round_id):
        return _name_history.staged_round(self._connection(), round_id)

    def name_stuck_counts(self, round_id):
        return _name_history.stuck_counts(self._connection(), round_id)

    def name_outcome_counts(self, round_id):
        return _name_history.outcome_counts(self._connection(), round_id)

    def publication_epoch(self) -> str:
        """The store's identity across a restore or transfer, which rotates it."""
        from daecore.memory.canonical._revisions import publication_epoch

        return publication_epoch(self._connection())

    def name_reviews(self, record_ids):
        return _name_history.reviews(self._connection(), record_ids)

    def facet_labels(self, digests: Iterable[bytes], *, contract: str) -> dict[bytes, StoredLabel]:
        """The labels stored for these inputs under ``contract``; an unlabeled input is absent."""
        return _facet_labels.read(self._connection(), digests, contract=contract)

    def facet_label_count(self) -> int:
        """All retained derived labels, including superseded inference contracts."""
        return int(self._connection().execute('SELECT COUNT(*) FROM facet_labels').fetchone()[0])

    def owed_memory_inputs(self, *, contract: str, now: datetime, limit: int) -> list[tuple[str, bytes]]:
        """Records whose input still lacks a label under ``contract`` and is due for an attempt."""
        return _facet_labels.owed_records(self._connection(), contract=contract, now=now, limit=limit)

    def owed_memory_digests(self, *, contract: str) -> dict[bytes, int]:
        """Each memory input still lacking a label under ``contract``, with its record count."""
        return _facet_labels.owed_record_inputs(self._connection(), contract=contract)

    def facet_label_retries(self, *, contract: str) -> dict[bytes, datetime]:
        """When each input that failed under ``contract`` may be attempted again."""
        return _facet_labels.retries(self._connection(), contract=contract)

    def label_revision(self) -> int:
        return _facet_labels.revision(self._connection())

    def pending_projection_observations(self, *, limit: int | None = None) -> list[ObservedMemory]:
        """Records behind pending upsert obligations, oldest-first.

        Capped at the drainer's retry budget on purpose. A dead-lettered row
        (attempts at or past the cap) will never be projected by the drainer,
        so it is NOT an acknowledged-but-imminently-indexed write; serving it
        here made a permanently failing record occupy a reserved recall slot
        for the life of the store, invisible to the very drainer expected to
        clear it.

        ``limit`` selects the NEWEST obligations and the result is returned in
        oldest-first order, so a bounded read cannot starve the most recent
        write.
        """
        items = self.pending_projection(
            limit=limit,
            max_attempts=MAX_PROJECTION_ATTEMPTS,
            newest_first=limit is not None,
        )
        if limit is not None:
            items = list(reversed(items))
        out: list[ObservedMemory] = []
        for item in items:
            if item.op != 'upsert':
                continue
            observation = self.observe_record(item.record_id)
            if observation is not None:
                out.append(observation)
        return out

    def dates_changed_by_undo(self, canceled):
        return correction_winners.dates_changed_by_undo(self._connection(), canceled)

    def has_held_records(self) -> bool:
        """Whether unreadable retained rows prevent a complete reference proof."""
        return self._connection().execute('SELECT 1 FROM record_holds LIMIT 1').fetchone() is not None


__all__ = ['RecordReads']
