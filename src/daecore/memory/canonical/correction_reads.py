"""Every stored read of correction history, from the correction tables of one canonical snapshot.

The tables state each decision once; a memory's timeline entries only mark where each of its steps happened, so a
read takes the decision's facts from its rows and an entry's place from the timeline. Callers get history objects,
typed steps, ids or relationship rows. A relationship row is one retained predecessor's participation in a
correction. The caller may group rows, but never borrow a reason or time from another operation. Canceled operations
and unavailable instances do not enter the relation.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from daecore.memory.canonical.correction_row_data import OperationRows, read_rows
from daecore.memory.canonical.correction_rows import (
    prove,
    prove_timeline,
    stored_time,
)
from daecore.memory.policy import canonical_selection_sql
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
from daecore.memory.records.correction_history.operations import (
    STEP_KINDS,
    AppliedEntry,
    CorrectionAssessment,
    Operation,
    Transition,
)
from daecore.memory.records.correction_history.undone_effects import UndoneCorrection, UndoneEffects
from daecore.memory.records.schema import MemoryEvent


@dataclass(frozen=True)
class CorrectionRows:
    rows: tuple[dict[str, Any], ...]
    total: int
    corrections: int
    # A component read's digest of every relationship it holds: a page
    # position stays valid while this is unchanged.
    membership: str | None = None


# How a retired record ended, by the decision that closed it.
_RETIREMENTS = {'replace': 'replaced', 'merge': 'merged', 'retire': 'retired_outright'}
RETIREMENT_KINDS = (*_RETIREMENTS.values(), 'unknown')

# The kinds of entry a correction owns on its replacement.
_EFFECT_KINDS = (MemoryEventType.REAFFIRMED, MemoryEventType.CITATIONS_CHANGED)

# That an entry reached by its id still retires its target. The plus keeps SQLite from starting a read at the
# event-type index, which holds every retirement in the store: each read starts from what it was asked about.
_RETIRED = "+entry.event_type='superseded'"


def _tables(database: str) -> str:
    """How SQL names the correction tables of ``database``: the main store's resolve without a qualifier."""
    if database not in ('main', 'canonical_memory'):
        raise ValueError('unknown canonical memory database')
    return '' if database == 'main' else f'{database}.'


def contribution_metadata_sql(*, database: str = 'main', ordinary: str = "json_extract(e.payload,'$.metadata')") -> str:
    """Attribution for contribution entry e, from the decision that authored it or the ordinary event itself."""
    tables = _tables(database)
    return f"""CASE
        WHEN e.event_type IN ('superseded','readopted') THEN (
            SELECT op.attribution FROM {tables}correction_participants p
            JOIN {tables}correction_operations op USING(operation_key) WHERE p.entry_id=e.event_id)
        WHEN e.event_type='correction_reverted' THEN (
            SELECT undo.attribution FROM {tables}correction_participants p
            JOIN {tables}correction_cancellations undo USING(operation_key) WHERE p.undo_entry_id=e.event_id)
        ELSE {ordinary} END"""


def entry_decision_reason(conn, entry_rowid: int) -> str | None:
    """The reason the decision recorded for the retiring timeline entry at ``entry_rowid``, or None.

    The entry marks where the step happened; its decision states the reason once.
    """
    row = conn.execute("""SELECT op.reason FROM events entry
            JOIN correction_participants target ON target.entry_id=entry.event_id AND target.role='target'
            JOIN correction_operations op ON op.operation_key=target.operation_key
            WHERE entry.rowid=?""", (entry_rowid,)).fetchone()
    return row[0] if row is not None and isinstance(row[0], str) else None


def retirement_sql(*, database: str = 'main') -> str:
    """How the retired record of projection row ``r`` ended, as one SQL value.

    The retained closing decision names it, never a surviving successor: the operation that closed this instance of
    the memory, keeps the entry that retired it, and was not undone. A retirement no retained decision explains is
    ``unknown``. Only owned memory is retired: an import its source withdrew is deleted.
    """
    tables = _tables(database)
    named = ' '.join(f"WHEN '{operation}' THEN '{kind}'" for operation, kind in _RETIREMENTS.items())
    return f"""COALESCE((SELECT CASE op.kind {named} END
            FROM {tables}correction_participants target INDEXED BY idx_correction_participant_memory
            JOIN {tables}correction_operations op ON op.operation_key=target.operation_key
            JOIN {database}.events entry ON entry.event_id=target.entry_id
            WHERE target.memory_id=r.id AND target.role='target' AND {_RETIRED}
              AND (op.public_id=r.closed_by OR r.closed_by IS NULL AND op.decision_at=r.invalid_at)
              AND (target.incarnation_id IS NULL OR target.incarnation_id=r.incarnation_id)
              AND NOT EXISTS (SELECT 1 FROM {tables}correction_cancellations undone
                              WHERE undone.operation_key=op.operation_key)
            ORDER BY entry.rowid DESC LIMIT 1), 'unknown')"""


# The operations and stored links a read loads. A read of one memory's own
# history starts from the operations it took part in, so ordinary evidence
# cards never touch unrelated correction history.
_OWN_SCOPE = """scoped_operations(operation_key) AS (
        SELECT slot.operation_key FROM correction_participants slot INDEXED BY idx_correction_participant_memory
            WHERE slot.memory_id=:root
        UNION SELECT op.operation_key FROM record_queries p JOIN correction_operations op ON op.public_id=p.closed_by
            WHERE p.superseded_by=:root
    ),
    scoped_memories(id) AS (
        SELECT :root UNION SELECT p.id FROM record_queries p WHERE p.superseded_by=:root
    ),"""

# A component read widens that scope one link at a time, so its cost follows the
# chain and not the store. ``reached`` only decides what to load, and may hold
# more than the component: it ignores undone operations, saved copies and
# visibility, which ``relations`` and ``connected`` alone judge. It must never
# hold less, so every way those two join memories has an arm here, each over an
# index: a missing arm would hide history.
_COMPONENT_SCOPE = """reached(memory, operation) AS MATERIALIZED (
        SELECT :root, NULL
        UNION SELECT NULL, slot.operation_key
            FROM reached r CROSS JOIN correction_participants slot INDEXED BY idx_correction_participant_memory
                ON slot.memory_id=r.memory AND slot.role IN ('target', 'winner')
        UNION SELECT slot.memory_id, NULL
            FROM reached r CROSS JOIN correction_participants slot
                ON slot.operation_key=r.operation AND slot.role IN ('target', 'winner') AND slot.memory_id IS NOT NULL
        UNION SELECT p.id, NULL FROM reached r CROSS JOIN record_queries p ON p.superseded_by=r.memory
        UNION SELECT p.superseded_by, NULL FROM reached r CROSS JOIN record_queries p ON p.id=r.memory
    ),
    scoped_operations(operation_key) AS (SELECT operation FROM reached WHERE operation IS NOT NULL),
    scoped_memories(id) AS (SELECT memory FROM reached WHERE memory IS NOT NULL),"""


def _relations_sql(*, component: bool) -> str:
    """The retained relationships around ``:root``, ending in ``selected``.

    Ordinary cues query only operations touching the named record. Explicit
    lineage follows the connected component, including merge branches and
    successive decisions that reuse a content ID. UNION terminates revisits;
    neither timestamps nor a linear predecessor list establish that graph.
    """
    visible, _ = canonical_selection_sql({})
    common = f"""WITH RECURSIVE
        {_COMPONENT_SCOPE if component else _OWN_SCOPE}
        visible AS NOT MATERIALIZED (
            SELECT r.rowid,r.id,r.incarnation_id,r.superseded_by,r.successor_incarnation_id,r.closed_by,r.invalid_at
            FROM record_queries r WHERE {visible}
        ),
        -- Held once: every stored link checks these, so rereading them would cost the square.
        event_relations AS MATERIALIZED (
            SELECT entry.rowid AS position,target.memory_id AS predecessor,op.public_id AS correction_id,
                op.kind AS operation,COALESCE(op.decision_at,entry.created_at) AS at,op.reason AS reason,w.id AS replacement,
                route.id AS current_replacement,
                CASE WHEN winner_slot.identity_state='known' AND w.id IS NULL
                          OR winner_slot.identity_state='erased' THEN 1 ELSE 0 END AS unavailable
            FROM scoped_operations scoped CROSS JOIN correction_operations op ON op.operation_key=scoped.operation_key
            JOIN correction_participants target ON target.operation_key=op.operation_key AND target.role='target'
            JOIN events entry ON entry.event_id=target.entry_id
            JOIN visible p ON p.id=target.memory_id
            LEFT JOIN correction_participants winner_slot
                ON winner_slot.operation_key=op.operation_key AND winner_slot.role='winner'
            LEFT JOIN visible w ON w.id=winner_slot.memory_id
                AND w.incarnation_id=COALESCE(winner_slot.incarnation_id,
                    CASE WHEN (p.closed_by=op.public_id OR p.closed_by IS NULL AND p.invalid_at=op.decision_at)
                              AND p.superseded_by=w.id THEN p.successor_incarnation_id END,
                    w.incarnation_id)
            LEFT JOIN visible route ON p.superseded_by=route.id AND p.successor_incarnation_id=route.incarnation_id
                AND p.closed_by=op.public_id AND p.invalid_at=op.decision_at
            WHERE op.kind IN ('replace', 'merge', 'retire') AND {_RETIRED}
                AND (target.incarnation_id IS NULL OR p.incarnation_id=target.incarnation_id)
                AND NOT EXISTS (SELECT 1 FROM correction_cancellations undone
                                WHERE undone.operation_key=op.operation_key)
        ), raw_relations AS MATERIALIZED (
            SELECT * FROM event_relations
            UNION ALL
            SELECT -p.rowid,p.id,NULL,NULL,NULL,NULL,NULL,w.id,1
            FROM scoped_memories scoped CROSS JOIN visible p ON p.id=scoped.id
            JOIN visible w ON p.superseded_by=w.id AND p.successor_incarnation_id=w.incarnation_id
            WHERE NOT EXISTS (SELECT 1 FROM event_relations recorded
                              WHERE recorded.predecessor=p.id AND recorded.current_replacement=w.id)
        ), relations AS MATERIALIZED (
            SELECT *,COALESCE(replacement,current_replacement) AS link_winner FROM raw_relations
        )
    """
    if component:
        common += """, connected(id) AS (
            SELECT :root UNION SELECT r.replacement FROM relations r JOIN connected c ON r.predecessor=c.id
                WHERE r.replacement IS NOT NULL
            UNION SELECT r.predecessor FROM relations r JOIN connected c ON r.replacement=c.id
            UNION SELECT r.current_replacement FROM relations r JOIN connected c ON r.predecessor=c.id
                WHERE r.current_replacement IS NOT NULL
            UNION SELECT r.predecessor FROM relations r JOIN connected c ON r.current_replacement=c.id
            UNION SELECT peer.predecessor FROM relations r JOIN connected c ON r.predecessor=c.id
                JOIN relations peer ON peer.correction_id=r.correction_id
        ), selected AS (SELECT * FROM relations WHERE predecessor IN connected OR replacement IN connected
                        OR current_replacement IN connected)
        """
    else:
        # Candidate discovery can find an old reference to this content ID.
        # Only the instance-checked endpoints above establish membership.
        common += """, selected AS (SELECT * FROM relations WHERE correction_id IN (
            SELECT correction_id FROM relations WHERE predecessor=:root OR replacement=:root OR current_replacement=:root)
            OR (correction_id IS NULL AND (predecessor=:root OR current_replacement=:root)))"""
    return common


def correction_rows(conn, reference: str, *, after: int = 0, limit: int = 32,
                    component: bool = False, newest: bool = False) -> CorrectionRows:
    """Page retained relationships, with counts from this same read transaction."""
    if type(after) is not int or after.bit_length() > 63 or type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError('invalid correction relationship page')
    common = _relations_sql(component=component)
    parameters = {'root': reference, 'after': after, 'limit': limit}
    membership = (",group_concat(json_array(position,predecessor,correction_id,operation,at,reason,"
                  "replacement,current_replacement,unavailable),char(10) ORDER BY position)" if component else '')
    counts = conn.execute(common + f' SELECT COUNT(*),COUNT(DISTINCT correction_id){membership} FROM selected',
                          parameters).fetchone()
    order, comparison = ('DESC', '<') if newest else ('ASC', '>')
    resume = f' WHERE position{comparison}:after' if after else ''
    rows = conn.execute(common + f' SELECT * FROM selected{resume} ORDER BY position {order} LIMIT :limit',
                        parameters).fetchall()
    digest = hashlib.sha256((counts[2] or '').encode('utf-8')).hexdigest() if component else None
    return CorrectionRows(tuple(dict(row) for row in rows), int(counts[0]), int(counts[1]), digest)


def forgotten_predecessors(conn, reference: str, *, component: bool = False):
    """Corrections a visible replacement can still describe after one or more targets were forgotten.

    An erased slot supplies a count. A hidden or missing instance supplies no identity and does not count as
    forgotten. Only a visible retirement entry can put a predecessor on the relationship page.
    """
    eligible, _ = canonical_selection_sql({})
    target_visible, _ = canonical_selection_sql({}, alias='visible_target')
    scope = _relations_sql(component=True) if component else ''
    # Start from the memories asked about, so the read costs their decisions and not the store's records.
    members = 'connected' if component else '(SELECT :root AS id)'
    rows = conn.execute(scope + f"""
        SELECT op.public_id AS correction_id, op.kind AS operation, op.decision_at AS at, op.reason,
               winner.memory_id AS replacement, SUM(target.identity_state='erased') AS replaced_forgotten,
               COUNT(visible_target.id) AS visible_predecessors
        FROM {members} member
        CROSS JOIN correction_participants winner INDEXED BY idx_correction_participant_memory
             ON winner.memory_id=member.id AND winner.role='winner'
        JOIN record_queries r ON r.id=winner.memory_id
        JOIN correction_operations op ON op.operation_key=winner.operation_key
        JOIN correction_participants target ON target.operation_key=op.operation_key AND target.role='target'
        LEFT JOIN events entry ON entry.event_id=target.entry_id AND entry.event_type='superseded'
        LEFT JOIN record_queries visible_target ON visible_target.id=target.memory_id AND {target_visible}
            AND entry.event_id IS NOT NULL
            AND (target.incarnation_id IS NULL OR target.incarnation_id=visible_target.incarnation_id)
        WHERE {eligible}
          AND (winner.incarnation_id IS NULL OR winner.incarnation_id=r.incarnation_id)
          AND op.kind IN ('replace','merge') AND op.decision_at IS NOT NULL
          AND NOT EXISTS (SELECT 1 FROM correction_cancellations c WHERE c.operation_key=op.operation_key)
        GROUP BY op.operation_key HAVING SUM(target.identity_state='erased')>0
        ORDER BY op.decision_at DESC, op.public_id
    """, {'root': reference})
    return tuple(dict(row) for row in rows)


def replaced_memories(conn, reference: str) -> tuple[str, ...]:
    """The memories retained history shows this one replacing, by id."""
    rows = conn.execute(_relations_sql(component=False) + ' SELECT DISTINCT predecessor FROM selected '
                        'WHERE replacement=:root OR current_replacement=:root ORDER BY predecessor',
                        {'root': reference}).fetchall()
    return tuple(str(row[0]) for row in rows)


def replacement_relationship(conn, reference: str):
    """The root's closing relationship, independent of a summary page limit."""
    row = conn.execute(_relations_sql(component=False) + """
        SELECT selected.* FROM selected JOIN record_queries root ON root.id=:root
        WHERE predecessor=:root AND link_winner IS NOT NULL
              AND (correction_id=root.closed_by OR correction_id IS NULL
              OR root.closed_by IS NULL AND at=root.invalid_at)
        ORDER BY position DESC LIMIT 1
    """, {'root': reference}).fetchone()
    return dict(row) if row is not None else None


def replacement_component(conn, reference: str) -> tuple[str, ...]:
    """Only members joined by visible replacement links, not hidden merge peers."""
    rows = conn.execute(_relations_sql(component=True) + """,
        visible_component(id) AS (
            SELECT :root
            UNION SELECT r.link_winner FROM relations r JOIN visible_component c ON r.predecessor=c.id
                WHERE r.link_winner IS NOT NULL
            UNION SELECT r.predecessor FROM relations r JOIN visible_component c ON r.link_winner=c.id
        ) SELECT id FROM visible_component ORDER BY id
    """, {'root': reference}).fetchall()
    return tuple(str(row[0]) for row in rows)


def correction_chain(conn, reference: str) -> tuple[str, ...]:
    """Every other retained memory lineage connects to ``reference``, by id."""
    rows = conn.execute(_relations_sql(component=True) + ' SELECT id FROM connected WHERE id<>:root ORDER BY id',
                        {'root': reference}).fetchall()
    return tuple(str(row[0]) for row in rows)


def matching_correction_ids(conn, prefix: str, *, limit: int) -> list[str]:
    """Correction ids matching a prefix among visible owned history.

    A single visible participant suffices, including a surviving replacement whose timeline has no entry
    for the correction. Apply visibility before the limit so a held memory cannot hide a later match.
    """
    eligible, parameters = canonical_selection_sql({})
    upper = prefix[:-1] + chr(ord(prefix[-1]) + 1)
    return [str(row[0]) for row in conn.execute(
        "SELECT op.public_id FROM correction_operations op WHERE op.public_id >= ? AND op.public_id < ? "
        "AND op.kind != 'readopt' AND EXISTS (SELECT 1 FROM correction_participants slot "
        'JOIN record_queries r ON r.id = slot.memory_id WHERE slot.operation_key = op.operation_key '
          f'AND (slot.incarnation_id IS NULL OR slot.incarnation_id=r.incarnation_id) AND {eligible}) '
        'ORDER BY op.public_id LIMIT ?',
        (prefix, upper, *parameters, limit),
    )]


# The position of the last entry an operation or its undo holds, and of the last entry that retired one of its
# targets: where the work that came after it begins.
_HELD_ENTRIES = """(SELECT MAX(entry.rowid) FROM events entry WHERE entry.event_id IN (
        SELECT slot.entry_id FROM correction_participants slot WHERE slot.operation_key=({key}) AND slot.role='target'
        UNION ALL SELECT slot.undo_entry_id FROM correction_participants slot WHERE slot.operation_key=({key})
        UNION ALL SELECT effect.effect_id FROM correction_effects effect WHERE effect.operation_key=({key})
        UNION ALL SELECT effect.effect_id FROM correction_effects effect JOIN correction_cancellations undone
            ON undone.cancellation_key=effect.cancellation_key WHERE undone.operation_key=({key})))"""
_RETIRING_ENTRIES = f"""(SELECT MAX(entry.rowid) FROM events entry WHERE {_RETIRED} AND entry.event_id IN (
        SELECT target.entry_id FROM correction_participants target
        WHERE target.operation_key=({{key}}) AND target.role='target'))"""
_KEY = 'SELECT operation_key FROM correction_operations WHERE public_id=?'


def correction_dependents(conn, correction_id: str, winner_id: str) -> list[str]:
    """Active later corrections that retire or reuse this correction's winner, by id, once per entry.

    The winner is a participant of each, so its rows name it. Append order distinguishes corrections even at
    equal timestamps. Unrelated history and already reverted operations stay out.
    """
    rows = conn.execute(
        'SELECT op.public_id FROM correction_participants slot INDEXED BY idx_correction_participant_memory '
        'JOIN correction_operations op ON op.operation_key=slot.operation_key '
        "JOIN correction_participants target ON target.operation_key=op.operation_key AND target.role='target' "
        f'JOIN events entry ON entry.event_id=target.entry_id AND {_RETIRED} '
        "WHERE slot.memory_id=? AND (slot.role='winner' OR slot.role='target' AND target.slot_key=slot.slot_key) "
        f'AND entry.rowid > {_HELD_ENTRIES.format(key=_KEY)} '
        'AND NOT EXISTS (SELECT 1 FROM correction_cancellations undone WHERE undone.operation_key=op.operation_key) '
        'ORDER BY entry.rowid',
        (winner_id, *(correction_id,) * 4),
    )
    return [str(row[0]) for row in rows]


def subject_events_after_correction(conn, record_id: str, correction_id: str, *,
                                    applied_only: bool = False) -> list[MemoryEvent]:
    """A memory's later history after a correction's last entry, in append order, including equal-clock writes.

    With ``applied_only`` the boundary is the correction's last retired-target entry instead. Participation
    markers describe the same decision and cannot establish independent work on this memory.
    """
    boundary = (_RETIRING_ENTRIES.format(key=_KEY) if applied_only else _HELD_ENTRIES.format(key=_KEY))
    rows = conn.execute(f"SELECT payload FROM events WHERE record_id=? AND rowid > {boundary} "
                        "AND event_type!='correction_participant' ORDER BY rowid",
                        (record_id, *(correction_id,) * (1 if applied_only else 4)))
    return [MemoryEvent.from_dict(json.loads(row[0])) for row in rows]


def canceled_correction_ids(conn) -> list[str]:
    """Every correction that was undone, the only ones whose effects an undo proof passes over."""
    return [str(row[0]) for row in conn.execute(
        # Start from the undos, of which there are few, not from every decision.
        'SELECT op.public_id FROM correction_cancellations undone '
        'CROSS JOIN correction_operations op ON op.operation_key=undone.operation_key ORDER BY 1')]


class CorrectionRecord:
    """One correction as the rows hold it, read once, for typed questions about it.

    The entries it keeps on the timeline answer tolerantly: whether any is kept, which, in what order, and what each
    records, without proving the whole decision. ``assessment`` proves the decision from the same read, and the
    ownership and undo questions answer from its rows after that proof.
    """

    def __init__(self, correction_id: str, rows: OperationRows | None) -> None:
        self.correction_id = correction_id
        self._rows = rows
        self._assessment: CorrectionAssessment | None = None

    def _kept(self) -> list[tuple[int, Any, str, Any]]:
        """Each entry retiring a target or undoing the correction that the timeline keeps, in append order, with
        its slot and which of the two it is."""
        rows = self._rows
        if rows is None:
            return []
        kept = [(entry['rowid'], slot, column, entry) for slot in rows.slots for column in ('entry_id', 'undo_entry_id')
                if (column == 'undo_entry_id' or slot['role'] == 'target')
                and slot[column] is not None and (entry := rows.entries.get(slot[column])) is not None]
        return sorted(kept, key=lambda item: item[0])

    def __bool__(self) -> bool:
        return self._rows is not None

    @property
    def participants(self):
        return () if self._rows is None else tuple((s['memory_id'], s['incarnation_id']) for s in self._rows.slots
                                                   if s['memory_id'] is not None)

    @property
    def undone_at(self):
        return (stored_time(self._rows.cancellation['decided_at'], required=True)
                if self._rows is not None and self._rows.cancellation is not None else None)

    @property
    def event_ids(self) -> frozenset[str]:
        return frozenset(entry['event_id'] for _rowid, _slot, _column, entry in self._kept())

    @property
    def undone(self) -> bool:
        return self._rows is not None and self._rows.cancellation is not None

    def transitions(self) -> tuple[Transition, ...]:
        """Every kept step, in append order, at its decision's time and with the replacement its rows name."""
        rows = self._rows
        if rows is None:
            return ()
        operation = rows.operation
        winner = next((slot['memory_id'] for slot in rows.slots if slot['role'] == 'winner'), None)
        undo = rows.cancellation
        steps = []
        for _rowid, _slot, column, entry in self._kept():
            kind = STEP_KINDS[MemoryEventType(entry['event_type'])]
            decided = operation['decision_at']
            reason = operation['reason'] if kind == 'applied' else None
            if column == 'undo_entry_id' and undo is not None:
                decided, reason = undo['decided_at'], undo['reason']
            at = stored_time(decided) if decided is not None else stored_time(entry['created_at'], required=True)
            steps.append(Transition(kind, entry['record_id'], entry['event_id'], at,
                                    reason, self.correction_id, winner))
        return tuple(steps)

    def applied(self) -> tuple[AppliedEntry, ...]:
        """Each retired target's entry, including one an undo since rewrote, in append order."""
        applied = []
        for _rowid, slot, column, entry in self._kept():
            if column == 'entry_id':
                try:
                    captured = json.loads(slot['preimage']) if slot['preimage'] is not None else None
                except ValueError:
                    captured = None
                target = slot['memory_id']
                applied.append(AppliedEntry(entry['record_id'], target,
                                            isinstance(target, str) and isinstance(captured, dict)))
        return tuple(applied)

    def assessment(self) -> CorrectionAssessment:
        """Validate the decision rows and the timeline entries they name in the same snapshot.

        A surviving participant can establish a decision after its original entry is gone."""
        if self._assessment is None:
            if not self:
                raise CorrectionHistoryError('the correction has no retained target events')
            stored = prove(self._rows)
            prove_timeline(stored, self._rows.timeline())
            self._assessment = stored.assessment
        return self._assessment

    def operation(self) -> Operation:
        return self.assessment().operation

    def require_sealed_inverse(self, decision, participants, exclusions) -> None:
        """Match a completed canonical undo to the receiver's sealed restoration, including every kept slot."""
        from daecore.memory.records.exclusion_identity import instance_commitment
        from daecore.time_utils import format_time

        operation = self.operation()
        rows = self._rows
        message = 'the retained undo disagrees with its sealed restoration'
        if (rows.cancellation is None or rows.cancellation['commitment'] != decision.commitment
                or operation.kind != decision.mode or operation.at is None or format_time(operation.at) != decision.original_at
                or rows.operation['anchor_event_id'] not in (None, decision.header_id)):
            raise CorrectionHistoryError(message)
        sealed = {part.commitment: part for part in decision.participants}
        kept = set()
        target_ids = {part.known_id for part in operation.targets}
        undo_entries = {slot['ordinal']: slot['undo_entry_id'] for slot in rows.slots}
        for place, slot in enumerate(operation.participants):
            if slot.known_id is None:
                continue
            key = instance_commitment(slot.known_id, slot.known_incarnation)
            part = sealed.get(key)
            captured = slot.preimage
            if part is None or part.role != slot.role or (slot.role == 'target' and part.event_id != slot.event_id):
                raise CorrectionHistoryError(message)
            expected = decision.snapshot(part, exclusions=exclusions)
            if captured is not None and 'linked_memory_ids' in captured:
                if expected is None or 'linked_memory_ids' not in expected:
                    raise CorrectionHistoryError(message)
                captured = {**captured, 'linked_memory_ids': sorted(set(captured['linked_memory_ids']) & target_ids)}
                expected = {**expected, 'linked_memory_ids': sorted(expected['linked_memory_ids'])}
            if captured != expected or undo_entries[place] != decision.inverse_event_id(part):
                raise CorrectionHistoryError(message)
            kept.add(key)
        if kept != {key for key in sealed if participants.get(key) is not None}:
            raise CorrectionHistoryError(message)
        if operation.winner_id is not None and (set(rows.effects) != set(decision.owned_event_ids)
                                                or operation.disposition != decision.winner_disposition):
            raise CorrectionHistoryError(message)

    def owned_effects(self, winner_history: list[MemoryEvent]) -> list[MemoryEvent]:
        """The replacement's entries this correction's description lists as its own, each found on the
        replacement; a correction whose description is not kept lists none."""
        operation = self.operation()
        owned = operation.ownership.owned_event_ids if operation.ownership is not None else ()
        return self._effects_on(owned, winner_history, operation.winner_id)

    def sealed_winner_effects(self, decision, winner_history, winner_id, incarnation):
        """Recover ownership after a lost header only from the receiver's matching sealed undo."""
        operation = self.operation()
        undo = self._rows.cancellation
        bound = undo is not None and undo['commitment'] == decision.commitment
        if (bound and operation.winner_id is None and not winner_history and not decision.owned_event_ids
                and not self._rows.effects and any(slot['role'] == 'winner' and slot['identity_state'] == 'erased'
                                                   for slot in self._rows.slots)):
            return []
        if (operation.public_id != decision.correction_id or operation.winner_id != winner_id
                or operation.winner_incarnation != incarnation and not (bound and operation.winner_incarnation is None)
                or set(self._rows.effects) != set(decision.owned_event_ids)):
            raise CorrectionHistoryError('the retained replacement effects disagree with the sealed undo')
        return self._effects_on(decision.owned_event_ids, winner_history, winner_id)

    @staticmethod
    def _effects_on(owned, winner_history, winner_id):
        by_id = {event.event_id: event for event in winner_history}
        if any(identity not in by_id or by_id[identity].record_id != winner_id
               or by_id[identity].event_type not in _EFFECT_KINDS for identity in owned):
            raise CorrectionHistoryError('the correction cannot account for all of its winner effects')
        return [by_id[identity] for identity in owned]

    def retained_winner_matches(self, record) -> bool:
        """Whether the undo left this exact replacement retired and its reviewed state still matches."""
        from daecore.memory.records.revisions import semantic_state

        operation = self.operation()
        undo = self._rows.cancellation
        if (undo is None or undo['retained_winner_digest'] is None or record.is_current or
                (record.id, record.incarnation_id) != (operation.winner_id, operation.winner_incarnation)):
            return False
        return hashlib.sha256(semantic_state(record.to_dict()).encode('utf-8')).hexdigest() == undo['retained_winner_digest']

    def canceled_effects(self, winner_history: list[MemoryEvent]) -> set[str]:
        """Every entry a fully undone correction and its undo wrote, so later proofs can pass over them."""
        assessment = self.assessment()
        if not assessment.canceled or assessment.description != 'kept':
            raise CorrectionHistoryError('the canceled operation has no retained ownership descriptor')
        effects = self.owned_effects(winner_history)
        compensating = self._compensating(winner_history, assessment.operation.winner_id, ())
        return set(self.event_ids) | {event.event_id for event in effects} | compensating

    def inverse_applied(self, inverse_ids: set[str], *, correction_id: str, anchor_event_id: str,
                        commitment: str) -> bool:
        """Whether this read holds the undo a sealed cancellation decision describes.

        An entry the read keeps with one of the decision's undo identities that is not that exact undo, by the
        stored decision's correction, commitment and anchor, raises; no such entry is no proof that the undo applied.
        Rows whose correction lost its description hold no anchor; the stored commitment, which seals the correction
        and its anchor together, then binds both.
        """
        inverse = self.event_ids & set(inverse_ids)
        rows = self._rows
        if not inverse:
            return False
        undo_entries = {slot['undo_entry_id'] for slot in rows.slots}
        bound = (rows.cancellation is not None and correction_id == rows.operation['public_id']
                 and rows.cancellation['commitment'] == commitment
                 and rows.operation['anchor_event_id'] in (None, anchor_event_id))
        if (not bound or not inverse <= undo_entries
                or any(rows.entries[identity]['event_type'] != MemoryEventType.CORRECTION_REVERTED.value
                       for identity in inverse)):
            raise CorrectionHistoryError('the cancellation lacks its bound canonical inverse')
        return True

    def compensating_effects(self, inverse_ids: set[str], effects: list[MemoryEvent], winner_history: list[MemoryEvent],
                             *, correction_id: str, winner_id: str | None, anchor_event_id: str,
                             compensating_ids: set[str]) -> set[str]:
        """The replacement's entries the undo wrote to compensate: those its undo holds while one of its undo entries
        is kept, and ``compensating_ids``, each a citation change on the replacement.

        The caller's correction and anchor must be the stored decision's, every compensating entry must be on
        ``winner_id``, and ``effects``, what the caller proved the correction owned, must be what the rows hold while
        the undo's entry on the replacement is kept. ``compensating_ids`` are entries the sealed decision itself
        identifies, which hold even when the undo entry that listed them is gone.
        """
        held = self.event_ids & set(inverse_ids)
        rows = self._rows
        if held:
            winner = next((slot for slot in rows.slots if slot['role'] == 'winner'), None)
            if (correction_id != rows.operation['public_id']
                    or rows.operation['anchor_event_id'] not in (None, anchor_event_id)):
                raise CorrectionHistoryError('a cancellation names an unrelated inverse effect')
            if (winner is not None and winner['undo_entry_id'] in held
                    and {event.event_id for event in effects} != set(rows.effects)):
                raise CorrectionHistoryError('a cancellation does not account for its exact owned effects')
        return self._compensating(winner_history, winner_id, compensating_ids, held=bool(held))

    def _compensating(self, winner_history, winner_id, extra, *, held: bool = True) -> set[str]:
        found = (set(self._rows.compensating) if held and self._rows is not None else set()) | set(extra)
        by_id = {event.event_id: event for event in winner_history}
        for identity in found:
            effect = by_id.get(identity)
            if (effect is None or effect.record_id != winner_id
                    or effect.event_type is not MemoryEventType.CITATIONS_CHANGED):
                raise CorrectionHistoryError('a cancellation names an unrelated inverse effect')
        return found


def correction_history(conn, correction_id: str) -> CorrectionRecord:
    """One correction's stored record and the timeline places of its entries, read in one statement."""
    rows = read_rows(conn, correction_id, entries=True)
    if rows is not None and rows.operation['kind'] == 'readopt':
        rows = None
    return CorrectionRecord(correction_id, rows)


def correction_events(conn, correction_id: str) -> list[MemoryEvent]:
    """The retained retirement and undo entries of one decision, including held participants."""
    rows = conn.execute('WITH slots AS (SELECT slot.role,slot.entry_id,slot.undo_entry_id FROM correction_operations op'
                        ' JOIN correction_participants slot USING(operation_key) WHERE op.public_id=?)'
                        " SELECT payload FROM events WHERE event_id IN (SELECT entry_id FROM slots WHERE role='target'"
                        ' UNION SELECT undo_entry_id FROM slots) ORDER BY rowid', (correction_id,))
    return [MemoryEvent.from_dict(json.loads(row[0])) for row in rows]


@dataclass(frozen=True)
class HeldEntry:
    """The decision that holds one timeline entry, and what the entry is to it."""

    # The correction's public id; None for a retirement no recorded decision explains.
    correction_id: str | None
    role: str  # 'retirement', 'undo', 'effect' or 'compensation'
    kind: str
    replacement: str | None


def timeline_participants(conn, events) -> dict[str, dict]:
    """Resolve the participant references on one timeline page, including unidentified older retirements."""
    kinds = {MemoryEventType.SUPERSEDED, MemoryEventType.CANCELED_CORRECTION, MemoryEventType.CORRECTION_REVERTED,
             MemoryEventType.CORRECTION_PARTICIPANT, MemoryEventType.READOPTED}
    subjects = {event.event_id: event.record_id for event in events if event.event_type in kinds}
    if not subjects:
        return {}
    rows = conn.execute(
        'WITH wanted(id) AS (SELECT value FROM json_each(?)),'
        ' slots AS (SELECT wanted.id, p.operation_key, p.role, p.memory_id, p.incarnation_id FROM wanted'
        ' CROSS JOIN correction_participants p ON p.entry_id=wanted.id'
        ' UNION ALL SELECT wanted.id, p.operation_key, p.role, p.memory_id, p.incarnation_id FROM wanted'
        ' CROSS JOIN correction_participants p ON p.undo_entry_id=wanted.id)'
        ' SELECT s.id, o.public_id, s.role, s.memory_id, s.incarnation_id FROM slots s'
        ' JOIN correction_operations o ON o.operation_key=s.operation_key', (json.dumps(list(subjects)),))
    result = {}
    for identity, decision, role, memory_id, instance in rows:
        if subjects[identity] != memory_id or identity in result:
            raise CorrectionHistoryError(f'timeline entry {identity} has a conflicting participant')
        result[identity] = {'operation_id': decision, 'role': role, 'incarnation_id': instance}
    if len(result) != len(subjects):
        raise CorrectionHistoryError('a correction timeline entry has no retained participant')
    return result


def held_entries(conn, event_ids) -> dict[str, HeldEntry]:
    """The correction holding each of these entries, by entry id; an entry no correction holds is left out.

    This is what an entry once said about its correction in its own metadata: which correction wrote it, whether
    it retired a target, and the replacement and kind of that correction. A readoption's entry is no correction's.
    """
    # Each step looks up what the step before it found, in the order written, so the read never walks a table.
    rows = conn.execute(
        "WITH wanted(id) AS (SELECT DISTINCT value FROM json_each(?)), held(id, operation_key, role) AS ("
        "SELECT wanted.id, slot.operation_key, 'retirement' FROM wanted CROSS JOIN correction_participants slot "
        "INDEXED BY idx_correction_retirement_entries ON slot.entry_id=wanted.id AND slot.role='target' "
        "UNION ALL SELECT wanted.id, slot.operation_key, 'undo' FROM wanted CROSS JOIN correction_participants slot "
        'INDEXED BY idx_correction_undo_entries ON slot.undo_entry_id=wanted.id '
        "UNION ALL SELECT wanted.id, effect.operation_key, 'effect' FROM wanted "
        'CROSS JOIN correction_effects effect ON effect.effect_id=wanted.id AND effect.operation_key IS NOT NULL '
        "UNION ALL SELECT wanted.id, undone.operation_key, 'compensation' FROM wanted "
        'CROSS JOIN correction_effects effect ON effect.effect_id=wanted.id '
        'CROSS JOIN correction_cancellations undone ON undone.cancellation_key=effect.cancellation_key) '
        'SELECT held.id, op.public_id, held.role, op.kind, winner_slot.memory_id FROM held '
        "CROSS JOIN correction_operations op ON op.operation_key=held.operation_key AND op.kind != 'readopt' "
        'LEFT JOIN correction_participants winner_slot '
        "ON winner_slot.operation_key=op.operation_key AND winner_slot.role='winner'",
        (json.dumps(sorted(set(event_ids))),))
    return {row[0]: HeldEntry(row[1], row[2], row[3], row[4]) for row in rows}


def undone_effects(conn, memory_ids) -> dict[str, UndoneEffects]:
    """What undos took back on each of these memories, by memory id; every id asked for is a key.

    For each undone correction whose replacement is the memory and whose undo wrote an entry on it: the entries the
    correction owned there, each as the kind the timeline holds it as, the entries its undo wrote to compensate, and
    when the undo was decided. An undo that holds no such entry is still named, and one whose time cannot be read
    is named without it, so that only asking what that undo took back refuses.
    """
    ids = list(dict.fromkeys(memory_ids))
    # From each memory's own slots to their undos, then to the entries each holds: the read never walks a table.
    rows = conn.execute(
        'WITH wanted(id) AS (SELECT DISTINCT value FROM json_each(?)), '
        'undone(memory, operation_key, correction, cancellation_key, undo_entry_id, decided_at) AS ('
        'SELECT wanted.id, slot.operation_key, op.public_id, gone.cancellation_key, slot.undo_entry_id, '
        'gone.decided_at FROM wanted '
        'CROSS JOIN correction_participants slot INDEXED BY idx_correction_participant_memory '
        "ON slot.memory_id=wanted.id AND slot.role='winner' AND slot.undo_entry_id IS NOT NULL "
        'CROSS JOIN correction_cancellations gone ON gone.operation_key=slot.operation_key '
        'CROSS JOIN correction_operations op ON op.operation_key=slot.operation_key) '
        'SELECT undone.memory, undone.operation_key, undone.correction, undone.undo_entry_id, undone.decided_at, '
        'effect.effect_id, entry.event_type, 0 AS compensating, effect.ordinal FROM undone '
        'LEFT JOIN correction_effects effect ON effect.operation_key=undone.operation_key '
        'LEFT JOIN events entry ON entry.event_id=effect.effect_id '
        'UNION ALL SELECT undone.memory, undone.operation_key, undone.correction, undone.undo_entry_id, '
        'undone.decided_at, effect.effect_id, NULL, 1, effect.ordinal FROM undone '
        'CROSS JOIN correction_effects effect ON effect.cancellation_key=undone.cancellation_key '
        'ORDER BY 1, 2, 8, 9',
        (json.dumps(sorted(ids)),))
    kinds = {MemoryEventType.REAFFIRMED.value: 'assertions', MemoryEventType.CITATIONS_CHANGED.value: 'citations'}
    found: dict[str, dict[int, tuple[tuple, dict[str, list[str]]]]] = {}
    for memory, key, correction, undo_entry, decided, effect, kind, compensating, _ordinal in rows:
        undos = found.setdefault(memory, {})
        if key not in undos:
            undos[key] = ((correction, undo_entry, _readable_time(decided)),
                          {'assertions': [], 'citations': [], 'compensating': [], 'unplaced': []})
        if effect is not None:
            undos[key][1]['compensating' if compensating else kinds.get(kind, 'unplaced')].append(effect)
    return {memory: UndoneEffects(tuple(
        UndoneCorrection(*undo, **{name: tuple(held) for name, held in entries.items()})
        for undo, entries in found.get(memory, {}).values())) for memory in ids}


def _readable_time(value):
    """A stored time, or None when it cannot be read, for a value that refuses when it is asked about."""
    try:
        return stored_time(value, required=True)
    except CorrectionHistoryError:
        return None


# A step that retired one target, as a typed transition: the decision's time and reason, its id and replacement.
_RETIRING = ("SELECT entry.rowid AS position, 'applied' AS kind, target.memory_id, target.entry_id AS event_id, "
             'COALESCE(op.decision_at, entry.created_at) AS at, op.reason, op.public_id AS correction_id, '
             'winner_slot.memory_id AS named_winner FROM correction_operations op '
             "JOIN correction_participants target ON target.operation_key=op.operation_key AND target.role='target' "
             f'JOIN events entry ON entry.event_id=target.entry_id AND {_RETIRED} '
             'LEFT JOIN correction_participants winner_slot '
             "ON winner_slot.operation_key=op.operation_key AND winner_slot.role='winner'")


def _transition(row) -> Transition:
    return Transition(row['kind'], row['memory_id'], row['event_id'], stored_time(row['at'], required=True),
                      row['reason'], row['correction_id'], row['named_winner'], row['position'])


def closing_transition(conn, record_id: str, correction_id: str) -> Transition | None:
    """The unique retained step that retired this memory; missing or ambiguous history proves none."""
    rows = conn.execute(f'{_RETIRING} WHERE op.public_id=? AND target.memory_id=? LIMIT 2',
                        (correction_id, record_id)).fetchall()
    return _transition({**dict(rows[0]), 'position': None}) if len(rows) == 1 else None


def closing_event_id(conn, record_id: str, correction_id: str, at: str) -> str | None:
    """The newest retained entry that retired this memory in this correction decided at ``at``."""
    row = conn.execute(f'{_RETIRING} WHERE op.public_id=? AND target.memory_id=?'
                       ' AND COALESCE(op.decision_at, entry.created_at)=? ORDER BY entry.rowid DESC LIMIT 1',
                       (correction_id, record_id, at)).fetchone()
    return str(row['event_id']) if row is not None else None


def latest_transition(conn, record_id: str, *, after: int = 0) -> Transition | None:
    """Last correction, inverse or adoption touching a record, by append order, with its position.

    The record's own slots name every operation it took part in: as a retired target, as the replacement its
    targets were retired for, or as the first or last memory of a readoption's path.
    """
    row = conn.execute(
        'WITH mine AS (SELECT slot.operation_key, slot.slot_key, slot.role, slot.ordinal FROM correction_participants slot '
        'INDEXED BY idx_correction_participant_memory WHERE slot.memory_id=:record), '
        'steps AS ('
        f"{_RETIRING} JOIN mine m ON m.operation_key=op.operation_key AND m.role='target' "
        'AND m.slot_key=target.slot_key WHERE op.public_id IS NOT NULL '
        f"UNION ALL {_RETIRING} JOIN mine m ON m.operation_key=op.operation_key AND m.role='winner' "
        "UNION ALL SELECT entry.rowid, 'reverted', undone_slot.memory_id, undone_slot.undo_entry_id, "
        'undone.decided_at, undone.reason, op.public_id, winner_slot.memory_id '
        'FROM mine m JOIN correction_operations op ON op.operation_key=m.operation_key '
        'JOIN correction_cancellations undone ON undone.operation_key=op.operation_key '
        'JOIN correction_participants undone_slot ON undone_slot.operation_key=op.operation_key '
        "AND undone_slot.undo_entry_id IS NOT NULL AND (undone_slot.slot_key=m.slot_key "
        "OR m.role='winner' AND undone_slot.role='target') "
        'JOIN events entry ON entry.event_id=undone_slot.undo_entry_id '
        'LEFT JOIN correction_participants winner_slot '
        "ON winner_slot.operation_key=op.operation_key AND winner_slot.role='winner' "
        "UNION ALL SELECT entry.rowid, 'readopted', first_slot.memory_id, op.public_id, "
        'COALESCE(op.decision_at, entry.created_at), op.reason, '
        "NULL, NULL FROM mine m JOIN correction_operations op ON op.operation_key=m.operation_key AND op.kind='readopt' "
        'JOIN correction_participants first_slot ON first_slot.operation_key=op.operation_key AND first_slot.ordinal=0 '
        'JOIN events entry ON entry.event_id=op.public_id '
        "WHERE m.role='path' AND (m.ordinal=0 OR m.ordinal=(SELECT MAX(last_slot.ordinal) "
        'FROM correction_participants last_slot WHERE last_slot.operation_key=op.operation_key))) '
        'SELECT * FROM steps WHERE position>:after ORDER BY position DESC LIMIT 1',
        {'record': record_id, 'after': after},
    ).fetchone()
    return _transition(row) if row is not None else None


def named_as_winner_sql(*, database: str, record: str) -> str:
    """SQL that holds when some retained correction entry names ``record``'s memory as its replacement: it is the
    replacement of an operation that keeps an entry retiring one of its targets."""
    prefix = f'{database}.' if database else ''
    tables = '' if database in ('', 'main') else prefix
    return (f'EXISTS (SELECT 1 FROM {tables}correction_participants winner_slot '
            'INDEXED BY idx_correction_participant_memory '
            f'JOIN {tables}correction_participants target '
            "ON target.operation_key=winner_slot.operation_key AND target.role='target' "
            f'JOIN {prefix}events entry ON entry.event_id=target.entry_id AND {_RETIRED} '
            f"WHERE winner_slot.memory_id={record}.id AND winner_slot.role='winner')")


def closing_entry_rowid_sql(record: str) -> str:
    """SQL for the position of the newest entry in which the correction now closing ``record`` retired it."""
    return ('(SELECT entry.rowid FROM correction_operations op '
            "JOIN correction_participants target ON target.operation_key=op.operation_key AND target.role='target' "
            f'JOIN events entry ON entry.event_id=target.entry_id AND {_RETIRED} '
            f'WHERE op.public_id={record}.closed_by AND target.memory_id={record}.id '
            'ORDER BY entry.rowid DESC LIMIT 1)')


__all__ = ['RETIREMENT_KINDS', 'CorrectionRecord', 'CorrectionRows', 'HeldEntry', 'canceled_correction_ids',
           'closing_entry_rowid_sql', 'closing_event_id', 'closing_transition', 'correction_chain',
           'correction_dependents', 'correction_events', 'correction_history', 'correction_rows',
           'entry_decision_reason', 'forgotten_predecessors', 'held_entries', 'latest_transition',
           'matching_correction_ids', 'named_as_winner_sql', 'replaced_memories', 'replacement_component',
           'replacement_relationship', 'retirement_sql', 'subject_events_after_correction', 'undone_effects']
