"""Write code reference checks and the reviews of what they found."""
from __future__ import annotations

from daecore.memory.canonical import _name_history
from daecore.memory.canonical._store_writes import StoreWrites, requires_store_effect
from daecore.memory.canonical.retry_outcomes import mutation_transaction
from daecore.operations.contract import Effect


class NameWrites(StoreWrites):
    """Store what a code reference check found, a batch at a time, then publish it whole."""

    @requires_store_effect(Effect.MUTATE)
    def change_name_reviews(self, record_id: str, *, memory_revision: str, assertion_id: str, seen,
                            entries=None, withdraw=()) -> int:
        """Record or withdraw acknowledgments of the memory state the reader reviewed.

        ``seen`` maps every name the request covers, by name key, to the disappearance the reader saw; the whole
        request is refused (``NameReviewChanged``) and changes nothing when the published check no longer shows
        any of them. They are machine-local name history: no record, event or query revision changes.
        """
        from daecore.memory.canonical.errors import NameReviewChanged

        if not {*(entries or {}), *withdraw} <= seen.keys():
            raise ValueError('every reviewed name needs the disappearance its reader saw')
        with mutation_transaction(self, [], [], expected_revisions={record_id: memory_revision}) as conn:
            if changed := _name_history.changed_disappearances(conn, record_id, assertion_id, seen):
                raise NameReviewChanged(changed)
            changed = _name_history.withdraw_reviews(conn, record_id, assertion_id, withdraw)
            return changed + _name_history.record_reviews(conn, record_id, assertion_id, entries or {})

    @staticmethod
    def _name_round_writes(conn, round_id: int, before: int | None, removals: int) -> bool:
        return _name_history.staging(conn, round_id, before, removals)

    @requires_store_effect(Effect.MUTATE)
    def begin_name_round(self, *, started_at: float, authorities: dict) -> tuple[int, int | None]:
        """Start a round under a new id, retiring one left unfinished; its id and the round it builds from."""
        with self._worker_transaction() as conn:
            return _name_history.begin_round(conn, started_at=started_at, authorities=authorities)

    @requires_store_effect(Effect.MUTATE)
    def write_name_alias_pairs(self, round_id: int, before: int | None, removals: int, alias_map: str,
                               pairs) -> bool:
        """Stage part of a project's alias map; False when the round can no longer write."""
        with self._worker_transaction() as conn:
            if not self._name_round_writes(conn, round_id, before, removals):
                return False
            _name_history.write_alias_pairs(conn, alias_map, pairs)
            return True

    @requires_store_effect(Effect.MUTATE)
    def write_name_projects(self, round_id: int, before: int | None, removals: int, projects) -> bool:
        with self._worker_transaction() as conn:
            if not self._name_round_writes(conn, round_id, before, removals):
                return False
            _name_history.write_projects(conn, round_id, projects)
            return True

    @requires_store_effect(Effect.MUTATE)
    def write_name_batch(self, round_id: int, before: int | None, removals: int, assertions) -> bool:
        """Stage one batch of a round while each memory still says what the round captured.

        ``assertions`` holds ``(record_id, assertion_id, first, decided)`` for each captured assertion, with
        ``decided`` its ``(target, rows, result)`` names in this batch and ``first`` true in the first batch that
        holds it. One whose memory's instance, text or assertion changed is dropped, and stays dropped for the rest
        of the round even if an undo restores it: its next round decides it afresh. False when the round can no
        longer write; an erasure since the capture is one such case, so every memory the round captured still
        exists here.
        """
        from daecore.memory.code_references.targets import assertion_basis

        with self._worker_transaction() as conn:
            if not self._name_round_writes(conn, round_id, before, removals):
                return False
            ids = [record_id for record_id, *_rest in assertions]
            undone = self.undone_effects(ids)
            kept, decided, dropped = [], [], []
            for record_id, assertion_id, first, names in assertions:
                if _name_history.dropped_in(conn, round_id, record_id, assertion_id):
                    continue
                record = self.get_record(record_id)
                basis = assertion_basis(record, self.subject_events_for_record(record_id), undone[record_id])
                if basis.identity != assertion_id or any(
                        target.incarnation_id != record.incarnation_id or target.content_digest != basis.content_digest
                        for target, _rows, _result in names):
                    dropped.append((record_id, assertion_id))
                    continue
                if first:
                    kept.append((record_id, assertion_id))
                decided.extend(names)
            _name_history.write_names(conn, round_id, decided, kept)
            _name_history.write_dropped(conn, round_id, dropped)
            return True

    @requires_store_effect(Effect.MUTATE)
    def copy_name_retained(self, round_id: int, before: int | None, removals: int, after: int,
                           limit: int) -> int | None | bool:
        """Carry a batch of the names the round did not decide; the last carried, None when done, False when
        the round can no longer write."""
        with self._worker_transaction() as conn:
            if not self._name_round_writes(conn, round_id, before, removals):
                return False
            return _name_history.copy_retained(conn, round_id, before, after, limit)

    @requires_store_effect(Effect.MUTATE)
    def seal_name_round(self, round_id: int, before: int | None, removals: int) -> bool:
        with self._worker_transaction() as conn:
            if not self._name_round_writes(conn, round_id, before, removals):
                return False
            _name_history.seal(conn, round_id)
            return True

    @requires_store_effect(Effect.MUTATE)
    def publish_name_round(self, round_id: int, before: int | None, removals: int, *,
                           published_at: float, listing_changes=()) -> bool:
        """Make a sealed round the one readers see, with the changes to its projects' stored listings, in one
        short transaction; False when its predecessor no longer stands or a memory's names left the store since
        it captured them."""
        with self._worker_transaction() as conn:
            return _name_history.publish(conn, round_id, before, removals, published_at=published_at,
                                         listing_changes=listing_changes)

    @requires_store_effect(Effect.MUTATE)
    def retire_name_rounds(self, limit: int, *, take_turn=None) -> int:
        """Find unused evidence on a reader, then recheck and remove one batch under the writer."""
        if limit < 1:
            raise ValueError('name cleanup needs a positive batch size')
        turn = self._writer_lock if take_turn is None else take_turn
        while True:
            with self.query_snapshot(frozen=True) as reader:
                batch = _name_history.retirement_batch(reader._connection(), limit)
            if batch is None:
                return 0
            with turn(), self._worker_transaction() as conn:
                removed = _name_history.retire_step(conn, batch, limit)
            # Another writer may have reused this entire page. Check again for other candidates.
            if removed:
                return removed
