"""Compare stored correction reads with an independent reader of the timeline entries.

Real writes populate the store. Both readers use the same connection and visit each memory as the root.
"""
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from types import SimpleNamespace

import pytest

from daecore.memory.canonical import correction_reads as by_rows
from daecore.memory.canonical.correction_references import reference_rows
from daecore.memory.canonical.correction_row_data import read_rows, read_rows_by_key
from daecore.memory.canonical.correction_schema import CORRECTION_INDEXES, CORRECTION_TABLES
from daecore.memory.correction import merge_records, revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.correction_state import review_retirement
from daecore.memory.name_state import ASSERTION_BASIS_EVENT_TYPES
from daecore.memory.records import lifecycle
from daecore.memory.records.citations import CitationInput
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import (
    CorrectionHistoryError,
    WinnerDisposition,
)
from daecore.memory.records.correction_history.undone_effects import UndoneCorrection, UndoneEffects
from daecore.memory.records.remember import ReadoptionIntent
from daecore.memory.records.schema import MemoryEvent
from daecore.time_utils import format_time
from tests._helpers import event_correction_reads as by_entries
from tests._helpers.correction_conversion import (
    UNDONE_SHAPES,
    copied_history,
    forgotten_history,
    undone_then_described_memory_forgotten,
)
from tests._helpers.correction_names import names_agree
from tests._helpers.earlier_correction_writes import EarlierWrites
from tests._helpers.event_correction_operation import named_corrections
from tests._helpers.evidence_ids import corr_ref, evt_ref
from tests._helpers.memory_revisions import reviewed_revisions

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 16, tzinfo=UTC)


class _Tables:
    """A read connection to the store under test and the sealed decisions captured at its undo boundary."""

    def __init__(self, store, conn, monkeypatch) -> None:
        self.store, self.conn = store, conn
        self.decisions: list = []
        self.earlier = EarlierWrites()
        self.earlier.observe(store.database, monkeypatch)
        database = store.database
        commit_cancellation = database.commit_cancellation

        def cancellation(prepare, admit, complete):
            captured = []

            def capture():
                captured.append(prepare())
                return captured[-1]

            result = commit_cancellation(capture, admit, complete)
            self.decisions.append(captured[-1][0])
            return result

        monkeypatch.setattr(database, 'commit_cancellation', cancellation)

    def _keys(self) -> set[int]:
        return {row[0] for row in self.conn.execute('SELECT operation_key FROM correction_operations')}

    def _indexed(self) -> set[tuple]:
        """Every row the index holds, as stored."""
        return {tuple(row) for row in self.conn.execute(
            'SELECT owner_kind, owner_id, owner, target_id, target_incarnation_id FROM durable_reference_index'
            " WHERE owner_kind='operation'")}

    def answers(self, reads, *, entries: bool = True) -> dict:
        """Every read's answer for this store, by ``reads``: each memory as the root of every relationship read,
        walked a page of two at a time in both orders, and every correction with every memory and its history
        object; with ``entries``, also what that object answers from the replacement's own timeline entries."""
        conn = self.conn
        memories = [row[0] for row in conn.execute('SELECT id FROM record_queries ORDER BY id')]
        positions = [0, *(row[0] for row in conn.execute('SELECT rowid FROM events ORDER BY rowid'))]
        corrections = [row[0] for row in conn.execute(
            "SELECT public_id FROM correction_operations WHERE kind != 'readopt' AND public_id IS NOT NULL ORDER BY 1")]
        found = {}
        for root in memories:
            for component in (False, True):
                for newest in (False, True):
                    after, pages = 0, []
                    while True:
                        page = reads.correction_rows(conn, root, after=after, limit=2, component=component,
                                                     newest=newest)
                        pages.append((page.rows, page.total, page.corrections, page.membership))
                        if len(page.rows) < 2:
                            break
                        after = page.rows[-1]['position']
                    found[('pages', root, component, newest)] = pages
            for name in ('replaced_memories', 'replacement_relationship', 'replacement_component', 'correction_chain'):
                found[(name, root)] = getattr(reads, name)(conn, root)
            for after in positions:
                found[('latest_transition', root, after)] = reads.latest_transition(conn, root, after=after)
        for name, fragment in (('retirement', reads.retirement_sql()),
                               ('named as winner', reads.named_as_winner_sql(database='', record='r')),
                               ('closing entry', reads.closing_entry_rowid_sql('r'))):
            found[name] = [tuple(row) for row in conn.execute(
                f'SELECT r.id, {fragment} FROM record_queries r ORDER BY r.id')]
        found['canceled'] = reads.canceled_correction_ids(conn)
        for row in conn.execute('SELECT id, closed_by, invalid_at FROM record_queries WHERE closed_by IS NOT NULL'):
            found[('closing event', row[0])] = reads.closing_event_id(conn, row[0], row[1], row[2])
        for correction in corrections:
            for length in (6, 12, len(correction)):
                found[('matching', correction[:length])] = reads.matching_correction_ids(
                    conn, correction[:length], limit=4)
            for memory in memories:
                found[('closing', memory, correction)] = reads.closing_transition(conn, memory, correction)
                found[('dependents', correction, memory)] = reads.correction_dependents(conn, correction, memory)
                for applied_only in (False, True):
                    found[('after', memory, correction, applied_only)] = [
                        event.event_id for event in reads.subject_events_after_correction(
                            conn, memory, correction, applied_only=applied_only)
                        if reads is not by_entries or event.event_type is not MemoryEventType.CORRECTION_PARTICIPANT]
            found.update(self._history_answers(reads, correction, entries=entries))
        return found

    def _history_answers(self, reads, correction, *, entries: bool) -> dict:
        """What one correction's history object answers, each question as its caller asks it; with ``entries``,
        also the questions a caller asks with the replacement's own timeline entries in hand."""
        history = reads.correction_history(self.conn, correction)
        def shared_assessment():
            assessment = history.assessment()
            operation = assessment.operation
            # Legacy events never identified a distinct entry on the replacement. Compare every other fact.
            participants = tuple(replace(part, event_id=None) if part.role == 'winner' else part
                                 for part in operation.participants)
            return replace(assessment, operation=replace(operation, participants=participants))

        found = {('history', correction): (bool(history), history.event_ids, history.undone, history.transitions(),
                                           history.applied()),
                 ('assessment', correction): _outcome(shared_assessment)}
        if not entries:
            return found
        winner = self.conn.execute(
            "SELECT slot.memory_id FROM correction_participants slot JOIN correction_operations op"
            " ON op.operation_key = slot.operation_key WHERE op.public_id = ? AND slot.role = 'winner'",
            (correction,)).fetchone()
        winner_history = self.store.subject_events_for_record(winner[0]) if winner and winner[0] else []
        if reads is by_entries:
            winner_history = self.earlier.timeline(winner_history)
        found[('owned effects', correction)] = _outcome(
            lambda: [event.event_id for event in history.owned_effects(winner_history)])
        found[('canceled effects', correction)] = _outcome(lambda: history.canceled_effects(winner_history))
        # A sealed undo asks whether the history holds its exact inverse, and which entries the inverse wrote.
        for decision in (decision for decision in self.decisions if decision.correction_id == correction):
            found[('undo effects', correction, decision.commitment)] = _outcome(
                partial((by_entries.EventCancellation.from_dict(decision.to_dict()) if reads is by_entries else decision
                         ).canceled_effects, history, winner_history))
        return found

    def agree(self) -> None:
        """Every read answers the same from the tables as from the history entries, and every entry the tables
        hold names the correction its own metadata names and, by its decision's rows, the memories it names,
        which are what the index holds for that decision."""
        events = self.earlier.timeline(self.store.list_events())
        with self.earlier.documents(self.conn, events):
            expected = self.answers(by_entries)
        actual = self.answers(by_rows)
        differing = {key: (expected[key], actual[key]) for key in expected if expected[key] != actual[key]}
        assert not differing, dict(list(differing.items())[:3])
        names_agree(self.conn, events)
        assert self._indexed() == {
            ('operation', str(key), *named) for key in self._keys()
            for named in reference_rows(read_rows_by_key(self.conn, key, entries=True))}
        held = by_rows.held_entries(self.conn, [event.event_id for event in events])
        assert [held[event.event_id].correction_id if event.event_id in held else None
                for event in events] == named_corrections(events)
        assert {held[event.event_id].correction_id for event in events if event.event_id in held
                and held[event.event_id].role == 'retirement'
                and event.event_type is MemoryEventType.SUPERSEDED} - {None} == {
            event.metadata['correction_id'] for event in events if event.event_type is MemoryEventType.SUPERSEDED
            and isinstance(event.metadata.get('correction_id'), str)}
        expected_activity = {
            event.event_id: (held[event.event_id].replacement, 'merged' if held[event.event_id].kind == 'merge' else 'corrected')
            for event in events if event.event_type is MemoryEventType.SUPERSEDED}
        assert expected_activity == {
            event.event_id: by_entries.retirement_activity(event.metadata) for event in events
            if event.event_type is MemoryEventType.SUPERSEDED}
        assert {identity: (subject, kind) for identity, subject, kind in self.conn.execute(
            'SELECT e.event_id,a.activity_record_id,a.activity_kind FROM event_activity a '
            "JOIN events e ON e.rowid=a.rowid WHERE e.event_type='superseded'")} == expected_activity

    def read(self, name, *args, **options):
        """One read's answer from the tables."""
        return getattr(by_rows, name)(self.conn, *args, **options)

    def retirement(self, memory_id) -> str:
        return self.conn.execute(f'SELECT {by_rows.retirement_sql()} FROM record_queries r WHERE r.id = ?',
                                 (memory_id,)).fetchone()[0]


def _outcome(question):
    """What asking ``question`` gives: its answer, or the refusal it raises."""
    try:
        return 'answer', question()
    except CorrectionHistoryError as exc:
        return 'refused', str(exc)


@pytest.fixture
def attach(store, monkeypatch, request):
    """Open the store for comparison and capture subsequent undo decisions."""
    def attach_tables() -> _Tables:
        owner = store.database.projection_worker_database()
        request.addfinalizer(owner.close)
        return _Tables(store, owner._connection(), monkeypatch)
    return attach_tables


def _correct(store, target, winner=None, *, created=False, citations=(), at=NOW):
    replacement = (None if winner is None else Replacement(winner, created=True, activate=True) if created
                   else Replacement(store.get(winner.id)))
    return supersede_record(store, target.id, CorrectionRequest(
        reason='The policy changed.', now=at, citations=citations,
        expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=created),
    ), replacement=replacement)


@pytest.mark.parametrize('disposition', list(WinnerDisposition))
def test_every_read_of_a_correction_and_its_undo_answers_from_the_tables(store, attach, disposition):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = None
    if disposition is WinnerDisposition.CREATED:
        winner = store.remember('The new policy.', _pending_winner_for=target.id, now=NOW).record
    elif disposition is WinnerDisposition.REUSED_CURRENT:
        winner = store.remember('The current policy.', now=NOW).record
    elif disposition is WinnerDisposition.REOPENED_RETIRED:
        # The earlier policy was replaced; correcting its replacement now reopens it.
        winner, target = target, store.remember('The policy that replaced it.', now=NOW).record
    tables = attach()
    if disposition is WinnerDisposition.REOPENED_RETIRED:
        _correct(store, winner, target)
    correction = _correct(store, target, winner, created=disposition is WinnerDisposition.CREATED,
                          at=NOW + timedelta(seconds=1))['correction_id']
    tables.agree()
    assert tables.retirement(target.id) == ('retired_outright' if winner is None else 'replaced')
    assert tables.read('latest_transition', target.id).kind == 'applied'
    if winner is not None:
        assert tables.read('replaced_memories', winner.id) == (target.id,)
    revert_correction(store, correction, now=NOW + timedelta(seconds=2))
    tables.agree()
    assert tables.read('latest_transition', target.id).kind == 'reverted'
    assert tables.read('canceled_correction_ids') == [correction]


def test_every_read_of_a_merge_owning_a_citation_and_its_undo_answers_from_the_tables(store, attach):
    evidence = store.remember('Ports are assigned by the network team.', now=NOW).record
    targets = [store.remember(f'Use port 300{number}.', now=NOW).record for number in (1, 2, 3)]
    winner = store.remember('Use port 3004.', now=NOW).record
    tables = attach()
    ids = [target.id for target in targets]
    correction = merge_records(store, ids, CorrectionRequest(
        reason='One port for all.', now=NOW, citations=(CitationInput(evidence.id),),
        expected_revisions=reviewed_revisions(store, ids, winner=winner),
    ), replacement=Replacement(winner))['correction_id']
    tables.agree()
    page = tables.read('correction_rows', winner.id)
    assert (page.total, page.corrections, tables.retirement(targets[0].id)) == (3, 1, 'merged')
    revert_correction(store, correction, now=NOW + timedelta(seconds=1))
    tables.agree()
    assert tables.read('correction_rows', winner.id).total == 0


def test_every_read_of_a_chain_and_its_readoption_answers_from_the_tables(store, attach):
    earlier, middle, last = (store.remember(body, now=NOW).record
                             for body in ('The earlier policy.', 'The middle policy.', 'The last policy.'))
    tables = attach()
    _correct(store, earlier, middle)
    _correct(store, middle, last, at=NOW + timedelta(seconds=1))
    tables.agree()
    assert tables.read('correction_chain', earlier.id) == tuple(sorted((middle.id, last.id)))
    _correct(store, last, at=NOW + timedelta(seconds=2))
    review = review_retirement(store.database, earlier.id)
    store.remember(earlier.content, readopt=ReadoptionIntent(review.token, 'The earlier policy applies.'),
                   now=NOW + timedelta(days=1))
    tables.agree()
    assert tables.read('latest_transition', earlier.id).kind == 'readopted'


def test_every_read_after_undoing_a_reused_replacement_later_retired_answers_from_the_tables(store, attach):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    later = store.remember('The policy after that.', now=NOW).record
    tables = attach()
    correction = _correct(store, target, winner)['correction_id']
    _correct(store, winner, later, at=NOW + timedelta(seconds=1))
    tables.agree()
    assert tables.read('correction_dependents', correction, winner.id) != []
    revert_correction(store, correction, now=NOW + timedelta(seconds=2))
    tables.agree()
    assert tables.retirement(winner.id) == 'replaced' and store.get(target.id).is_current


def test_every_read_after_both_created_replacements_are_undone_answers_from_the_tables(store, attach):
    first = store.remember('The first policy.', now=NOW).record
    tables = attach()
    second = store.remember('The second policy.', _pending_winner_for=first.id, now=NOW).record
    earlier = _correct(store, first, second, created=True)['correction_id']
    third = store.remember('The third policy.', _pending_winner_for=second.id, now=NOW).record
    later = _correct(store, second, third, created=True, at=NOW + timedelta(seconds=1))['correction_id']
    tables.agree()
    revert_correction(store, later, now=NOW + timedelta(seconds=2))
    tables.agree()
    revert_correction(store, earlier, now=NOW + timedelta(seconds=3))
    tables.agree()
    # Undoing both removed the replacements each created, so the later decision is gone with its last memory.
    assert tables.read('canceled_correction_ids') == [earlier]


def test_an_undo_that_left_its_retirement_entries_as_they_were_still_leaves_its_correction_out(store, attach):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    tables = attach()
    correction = _correct(store, target, winner)['correction_id']
    revert_correction(store, correction, now=NOW + timedelta(seconds=1))
    # Older undos left the entry that retired the target as it was; only the undo's own entries record the undo.
    conn = store.database._connection()
    retyped = conn.execute("UPDATE events SET event_type = 'superseded', payload = json_set(payload, '$.event_type',"
                           " 'superseded') WHERE event_type = 'canceled_correction'").rowcount
    # Conversion keeps the activity row that the older timeline still contained.
    from daecore.memory.canonical.query_projection import refresh_retirement_activity

    refresh_retirement_activity(conn, [conn.execute(
        'SELECT operation_key FROM correction_operations WHERE public_id=?', (correction,)).fetchone()[0]])
    conn.commit()
    assert retyped == 1
    tables.agree()
    assert tables.read('correction_rows', winner.id).total == 0
    # Without the undo itself, its entries would read as no undo at all; that is refused, not read as in force.
    tables.conn.execute('DELETE FROM correction_cancellations')
    with pytest.raises(CorrectionHistoryError, match='without their undo'):
        tables.read('correction_history', correction).assessment()


@pytest.mark.parametrize('shape', UNDONE_SHAPES)
def test_an_undone_correction_whose_description_was_forgotten_answers_its_undo_as_its_history_does(
        shape):
    decision, events, conn = forgotten_history(shape)
    correction = decision.correction_id
    winner_id = decision.reference_map[decision.winner.commitment].record_id
    winner_history = [event for event in events if event.record_id == winner_id]
    answers = {}
    for reads in (by_entries, by_rows):
        history = reads.correction_history(conn, correction)
        sealed = by_entries.EventCancellation.from_dict(decision.to_dict()) if reads is by_entries else decision
        answers[reads] = (history.event_ids, history.undone, history.transitions(), history.applied(),
                          _outcome(history.assessment)[0],
                          _outcome(partial(sealed.canceled_effects, history, winner_history)))
    assert answers[by_rows] == answers[by_entries]
    # The undo and the citation change it wrote on the replacement are taken back together.
    assert answers[by_rows][-1][0] == 'answer' and len(answers[by_rows][-1][1]) > 2


def test_an_undo_entry_held_for_another_correction_does_not_prove_this_decision_applied(store, attach):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    tables = attach()
    other = _correct(store, target, winner)['correction_id']
    revert_correction(store, other, now=NOW + timedelta(seconds=1))
    decision = tables.decisions[-1]
    history = tables.read('correction_history', other)
    undo, retirement = ({row[0] for row in tables.conn.execute(
        f'SELECT {column} FROM correction_participants WHERE {column} IS NOT NULL')}
        for column in ('undo_entry_id', 'entry_id'))
    binding = {'anchor_event_id': decision.header_id, 'commitment': decision.commitment}
    assert history.inverse_applied(undo, correction_id=other, **binding)
    # Only the decision's own correction binds its undo, and only undo entries are an undo.
    with pytest.raises(CorrectionHistoryError, match='bound canonical inverse'):
        history.inverse_applied(undo, correction_id=corr_ref('decided'), **binding)
    with pytest.raises(CorrectionHistoryError, match='bound canonical inverse'):
        history.inverse_applied(retirement, correction_id=other, **binding)
    assert history.inverse_applied({evt_ref('absent')}, correction_id=other, **binding) is False
    # Whichever id labels the read, only its stored decision's own correction binds its undo.
    mislabeled = by_rows.CorrectionRecord(corr_ref('decided'), read_rows(tables.conn, other, entries=True))
    assert mislabeled.inverse_applied(undo, correction_id=other, **binding)
    with pytest.raises(CorrectionHistoryError, match='bound canonical inverse'):
        mislabeled.inverse_applied(undo, correction_id=corr_ref('decided'), **binding)
    # An undo entry the timeline now records as another kind of entry is no undo.
    store_conn = store.database._connection()
    store_conn.execute("UPDATE events SET event_type = 'created' WHERE event_id = ?", (sorted(undo)[0],))
    store_conn.commit()
    with pytest.raises(CorrectionHistoryError, match='bound canonical inverse'):
        tables.read('correction_history', other).inverse_applied(undo, correction_id=other, **binding)


def test_an_undo_answers_only_for_its_own_correction_replacement_and_effects(store, attach):
    evidence = store.remember('Ports are assigned by the network team.', now=NOW).record
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    tables = attach()
    correction = _correct(store, target, winner, citations=(CitationInput(evidence.id),))['correction_id']
    history = tables.read('correction_history', correction)
    winner_history = store.subject_events_for_record(winner.id)
    owned = history.owned_effects(winner_history)
    # An entry the correction lists as its own on the replacement must be an effect, not another kind of entry.
    other_kind = MemoryEvent(record_id=winner.id, event_type=MemoryEventType.CORRECTION_REVERTED, created_at=NOW,
                             event_id=owned[0].event_id)
    with pytest.raises(CorrectionHistoryError, match='winner effects'):
        history.owned_effects([other_kind if event.event_id == other_kind.event_id else event
                               for event in winner_history])
    revert_correction(store, correction, now=NOW + timedelta(seconds=1))
    decision = tables.decisions[-1]
    history = tables.read('correction_history', correction)
    winner_history = store.subject_events_for_record(winner.id)
    inverse = {decision.inverse_event_id(part) for part in decision.participants}
    effects = decision.winner_effects(history, winner_history)
    bound = {'correction_id': correction, 'winner_id': winner.id, 'anchor_event_id': decision.header_id,
             'compensating_ids': set()}
    assert history.compensating_effects(inverse, effects, winner_history, **bound)
    for wrong in ({'correction_id': corr_ref('other')}, {'winner_id': target.id}, {'anchor_event_id': evt_ref('other')}):
        with pytest.raises(CorrectionHistoryError, match='unrelated inverse effect'):
            history.compensating_effects(inverse, effects, winner_history, **{**bound, **wrong})
    with pytest.raises(CorrectionHistoryError, match='exact owned effects'):
        history.compensating_effects(inverse, effects[:-1], winner_history, **bound)


def _entries(store, memory, kind) -> list[MemoryEvent]:
    """A memory's timeline entries of one kind, in append order."""
    return [event for event in store.subject_events_for_record(memory.id) if event.event_type is kind]


def _undone_citing_correction(store, attach):
    """A correction that reused a current replacement and cited evidence for it, undone a second later: the
    tables, the correction's id, its target and its replacement."""
    evidence = store.remember('Ports are assigned by the network team.', now=NOW).record
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    tables = attach()
    correction = _correct(store, target, winner, citations=(CitationInput(evidence.id),))['correction_id']
    assert tables.read('undone_effects', [winner.id, target.id]) == {winner.id: UndoneEffects(),
                                                                     target.id: UndoneEffects()}
    revert_correction(store, correction, now=NOW + timedelta(seconds=1))
    return tables, correction, target, winner


def test_what_an_undo_took_back_on_its_replacement_answers_from_the_tables(store, attach):
    tables, correction, target, winner = _undone_citing_correction(store, attach)
    history = store.subject_events_for_record(winner.id)
    (assertion,) = _entries(store, winner, MemoryEventType.REAFFIRMED)
    cited, cleanup = _entries(store, winner, MemoryEventType.CITATIONS_CHANGED)
    undone = tables.read('undone_effects', iter([winner.id, target.id]))
    # The undo took back the assertion that adopted the replacement and the citation the correction brought, and
    # wrote one citation change of its own; nothing was taken back on the restored target.
    assert undone[target.id] == UndoneEffects()
    assert undone[winner.id].assertions(history) == {assertion.event_id}
    assert undone[winner.id].citations(history) == {cited.event_id}
    assert undone[winner.id].compensating(history) == {cleanup.event_id}
    assert undone[winner.id].owner(assertion.event_id) == undone[winner.id].owner(cited.event_id) == correction
    with pytest.raises(CorrectionHistoryError, match='no undone correction'):
        undone[winner.id].owner(cleanup.event_id)
    # Until the undo was recorded, the assertion still stood.
    assert undone[winner.id].assertions(history, at=NOW) == frozenset()
    assert undone[winner.id].assertions(history, at=NOW + timedelta(seconds=1)) == {assertion.event_id}
    # Name tracking reads only some kinds of entry; the citation changes it leaves out are not asked about.
    selected = [event for event in history if event.event_type in ASSERTION_BASIS_EVENT_TYPES]
    assert cited not in selected and undone[winner.id].assertions(selected) == {assertion.event_id}
    # A history that holds no entry of the undo holds nothing it took back.
    without = [event for event in history if event.event_type is not MemoryEventType.CORRECTION_REVERTED]
    assert undone[winner.id].assertions(without) == undone[winner.id].compensating(without) == frozenset()


def test_an_undo_takes_back_only_entries_its_replacement_holds_before_it(store, attach):
    tables, correction, target, winner = _undone_citing_correction(store, attach)
    history = store.subject_events_for_record(winner.id)
    (assertion,) = _entries(store, winner, MemoryEventType.REAFFIRMED)
    cited, cleanup = _entries(store, winner, MemoryEventType.CITATIONS_CHANGED)
    (undo,) = _entries(store, winner, MemoryEventType.CORRECTION_REVERTED)
    undone = tables.read('undone_effects', [winner.id])[winner.id]

    def with_entry(changed):
        return [changed if event.event_id == changed.event_id else event for event in history]

    def without(entry):
        return [event for event in history if event.event_id != entry.event_id]

    assert undone.assertions(history) == {assertion.event_id}
    for misplaced in (
        without(assertion),  # not on the history that holds the undo
        [*without(assertion), assertion],  # after the undo's entry
        with_entry(replace(assertion, record_id=target.id)),  # on another memory
        with_entry(replace(assertion, event_type=MemoryEventType.REINFORCED)),  # another kind of entry
    ):
        with pytest.raises(CorrectionHistoryError, match='unbound assertion'):
            undone.assertions(misplaced)
    with pytest.raises(CorrectionHistoryError, match='unbound assertion'):
        undone.citations(without(cited))
    retyped = with_entry(replace(undo, event_type=MemoryEventType.REAFFIRMED))
    with pytest.raises(CorrectionHistoryError, match='typed inverse'):
        undone.assertions(retyped)
    # Only an undo entry makes the undo's own citation change one to pass over.
    assert undone.compensating(history) == {cleanup.event_id} and undone.compensating(retyped) == frozenset()
    # An undo that holds no entry on its replacement is still named, so its own entry must still be an undo's.
    tables.conn.execute('DELETE FROM correction_effects')
    empty = tables.read('undone_effects', [winner.id])[winner.id]
    assert empty == UndoneEffects((UndoneCorrection(correction, undo.event_id, NOW + timedelta(seconds=1)),))
    assert empty.assertions(history) == empty.citations(history) == frozenset()
    with pytest.raises(CorrectionHistoryError, match='typed inverse'):
        empty.assertions(retyped)
    tables.conn.rollback()
    # An owned entry the timeline holds as neither an assertion nor a citation change leaves the undo unable to
    # say what it took back.
    store_conn = store.database._connection()
    store_conn.execute("UPDATE events SET event_type = 'created' WHERE event_id = ?", (cited.event_id,))
    store_conn.commit()
    unplaced = tables.read('undone_effects', [winner.id])[winner.id]
    for question in (unplaced.assertions, unplaced.citations):
        with pytest.raises(CorrectionHistoryError, match='unbound assertion'):
            question(history)


def test_an_undo_takes_entries_back_from_the_time_its_own_record_holds(store, attach):
    tables, _correction, target, winner = _undone_citing_correction(store, attach)
    history = store.subject_events_for_record(winner.id)
    (assertion,) = _entries(store, winner, MemoryEventType.REAFFIRMED)
    # The undo's stored time, not the time of its entry a second after the correction, decides from when.
    tables.conn.execute('UPDATE correction_cancellations SET decided_at = ?', (format_time(NOW + timedelta(hours=1)),))
    later = tables.read('undone_effects', [winner.id])[winner.id]
    assert later.assertions(history, at=NOW + timedelta(minutes=1)) == frozenset()
    assert later.assertions(history, at=NOW + timedelta(hours=1)) == {assertion.event_id}
    # A stored time that cannot be read refuses for that undo alone: a memory read with it still answers.
    tables.conn.execute("UPDATE correction_cancellations SET decided_at = 'not a time'")
    unreadable = tables.read('undone_effects', [winner.id, target.id])
    assert unreadable[target.id] == UndoneEffects()
    for question in (unreadable[winner.id].assertions, unreadable[winner.id].citations):
        with pytest.raises(CorrectionHistoryError, match='cannot be read'):
            question(history)


def test_an_undo_being_prepared_takes_back_its_correction_s_entries_before_it_is_stored(store, attach, monkeypatch):
    evidence = store.remember('Ports are assigned by the network team.', now=NOW).record
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    tables = attach()
    correction = _correct(store, target, winner, citations=(CitationInput(evidence.id),))['correction_id']
    owned = tables.read('correction_history', correction).owned_effects(store.subject_events_for_record(winner.id))
    prepared = []
    derive = lifecycle.derive_lifecycle

    def capture(*, created_at, events, now, undone):
        # The undo derives its replacement's lifecycle from a history ending with the entry it is about to write.
        if events and events[-1].event_type is MemoryEventType.CORRECTION_REVERTED and not prepared:
            prepared.append((events, now, tables.read('undone_effects', [winner.id])[winner.id], undone))
        return derive(created_at=created_at, events=events, now=now, undone=undone)

    monkeypatch.setattr(lifecycle, 'derive_lifecycle', capture)
    revert_correction(store, correction, now=NOW + timedelta(seconds=1))
    (events, horizon, stored, prepared_effects), = prepared
    by_kind = {kind: tuple(event.event_id for event in owned if event.event_type is kind)
               for kind in (MemoryEventType.REAFFIRMED, MemoryEventType.CITATIONS_CHANGED)}
    pending = UndoneCorrection(correction, events[-1].event_id, NOW + timedelta(seconds=1),
                               assertions=by_kind[MemoryEventType.REAFFIRMED],
                               citations=by_kind[MemoryEventType.CITATIONS_CHANGED])
    assert stored == UndoneEffects() and stored.assertions(events, at=horizon) == frozenset()
    assert stored.with_undo(pending).assertions(events, at=horizon) == set(by_kind[MemoryEventType.REAFFIRMED]) != set()
    assert prepared_effects.assertions(events, at=horizon) == stored.with_undo(pending).assertions(events, at=horizon)
    # Once the undo is stored, the tables answer what the prepared undo did.
    after = tables.read('undone_effects', [winner.id])[winner.id]
    history = store.subject_events_for_record(winner.id)
    assert after.assertions(history) == stored.with_undo(pending).assertions(events, at=horizon)
    assert after.citations(history) == set(by_kind[MemoryEventType.CITATIONS_CHANGED]) != set()


@pytest.mark.parametrize('shape', UNDONE_SHAPES)
def test_an_undo_keeps_the_citation_change_it_wrote_after_the_memory_that_listed_it_is_forgotten(store, shape):
    correction, winner = undone_then_described_memory_forgotten(store, shape, now=NOW)
    # A second correction onto the same replacement, citing other evidence, undone as well.
    evidence = store.remember('Ports above 3000 are free.', now=NOW + timedelta(seconds=10)).record
    target = store.remember('Use port 3009.', now=NOW + timedelta(seconds=10)).record
    later = _correct(store, target, store.get(winner.id), citations=(CitationInput(evidence.id),),
                     at=NOW + timedelta(seconds=11))['correction_id']
    revert_correction(store, later, now=NOW + timedelta(seconds=12))
    _events, conn = copied_history(store)
    history = store.subject_events_for_record(winner.id)
    assertions = [event.event_id for event in _entries(store, winner, MemoryEventType.REAFFIRMED)]
    first_cited, first_cleanup, second_cited, second_cleanup = (
        event.event_id for event in _entries(store, winner, MemoryEventType.CITATIONS_CHANGED))
    undone = by_rows.undone_effects(conn, [winner.id])[winner.id]
    assert undone.assertions(history) == set(assertions) and len(assertions) == 2
    assert undone.citations(history) == {first_cited, second_cited}
    assert undone.compensating(history) == {first_cleanup, second_cleanup}
    assert (undone.owner(first_cited), undone.owner(second_cited)) == (correction, later)


def test_a_decision_time_that_cannot_be_read_is_not_taken_from_the_entry(store, attach):
    target = store.remember('The earlier policy.', now=NOW).record
    tables = attach()
    correction = _correct(store, target)['correction_id']
    assert tables.read('correction_history', correction).transitions()[0].at == NOW
    tables.conn.execute("UPDATE correction_operations SET decision_at = 'not a time'")
    with pytest.raises(CorrectionHistoryError, match='cannot be read'):
        tables.read('correction_history', correction).transitions()
    with pytest.raises(CorrectionHistoryError, match='cannot be read'):
        tables.read('latest_transition', target.id)


@pytest.mark.parametrize(('misplaced', 'rule'), [
    # The entry said to describe the correction is one that retired nothing of it.
    ("UPDATE correction_operations SET anchor_event_id = (SELECT event_id FROM events WHERE event_type = 'created'"
     ' ORDER BY rowid LIMIT 1)', 'not one of its own'),
    # The undo was decided before the retirement it rewrote as canceled.
    (f"UPDATE correction_cancellations SET decided_at = '{format_time(NOW - timedelta(days=1))}'",
     'actual cancellation time'),
])
def test_a_correction_whose_rows_misplace_its_entries_does_not_prove(store, attach, misplaced, rule):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    tables = attach()
    correction = _correct(store, target, winner)['correction_id']
    revert_correction(store, correction, now=NOW + timedelta(seconds=1))
    tables.read('correction_history', correction).assessment()
    tables.conn.execute(misplaced)
    with pytest.raises(CorrectionHistoryError, match=rule):
        tables.read('correction_history', correction).assessment()


def test_every_read_from_the_tables_answers_without_what_the_entries_record_about_their_decisions(store, attach):
    evidence = store.remember('Ports are assigned by the network team.', now=NOW).record
    targets = [store.remember(f'Use port 300{number}.', now=NOW).record for number in (1, 2)]
    winner = store.remember('Use port 3003.', now=NOW).record
    earlier, later = (store.remember(body, now=NOW).record for body in ('The earlier policy.', 'The later policy.'))
    tables = attach()
    ids = [target.id for target in targets]
    merged = merge_records(store, ids, CorrectionRequest(
        reason='One port for both.', now=NOW, citations=(CitationInput(evidence.id),),
        expected_revisions=reviewed_revisions(store, ids, winner=winner),
    ), replacement=Replacement(winner))['correction_id']
    revert_correction(store, merged, now=NOW + timedelta(seconds=1))
    _correct(store, earlier, later, at=NOW + timedelta(seconds=2))
    # Correcting the replacement reopens the earlier policy.
    _correct(store, later, earlier, at=NOW + timedelta(seconds=3))
    tables.agree()
    expected = tables.answers(by_rows, entries=False)

    memories = [row[0] for row in tables.conn.execute('SELECT id FROM record_queries ORDER BY id')]
    histories = {memory: store.subject_events_for_record(memory) for memory in memories}

    def taken_back(histories) -> dict:
        """What undos took back on every memory, asked over each memory's own entries."""
        undone = tables.read('undone_effects', memories)
        return {memory: (undone[memory].assertions(history, at=NOW + timedelta(days=1)),
                         undone[memory].citations(history), undone[memory].compensating(history))
                for memory, history in histories.items()}

    undone_before = taken_back(histories)
    assert all(undone_before[winner.id])
    # Every entry a decision holds keeps only where it sits, on which memory, and of which kind.
    store_conn = store.database._connection()
    held = [row[0] for row in tables.conn.execute(
        'SELECT entry_id FROM correction_participants WHERE entry_id IS NOT NULL UNION SELECT undo_entry_id'
        ' FROM correction_participants WHERE undo_entry_id IS NOT NULL UNION SELECT effect_id FROM correction_effects')]
    stripped = store_conn.execute(
        f"UPDATE events SET reason = NULL, payload = json_set(payload, '$.metadata', json('{{}}'), '$.reason', NULL)"
        f" WHERE event_id IN ({','.join('?' * len(held))})", held).rowcount
    store_conn.commit()
    assert stripped == len(held) > 8
    assert tables.answers(by_rows, entries=False) == expected
    # What undos took back needs nothing more of an entry than its id, memory and kind, in order: not even its
    # time, since an undo's time is its own.
    assert taken_back({memory: [SimpleNamespace(event_id=event.event_id, record_id=event.record_id,
                                                event_type=event.event_type)
                                for event in history] for memory, history in histories.items()}) == undone_before


def _attached_copy(conn) -> sqlite3.Connection:
    """A database beside a copy of ``conn``'s records, timeline and correction tables, attached under the name
    searches give the canonical store, so the fragments name its tables."""
    copy = sqlite3.connect(':memory:')
    copy.execute("ATTACH ':memory:' AS canonical_memory")
    copy.execute('CREATE TABLE record_queries (id TEXT PRIMARY KEY, closed_by TEXT, invalid_at TEXT, incarnation_id TEXT)')
    copy.executemany('INSERT INTO record_queries VALUES (?,?,?,?)', [tuple(row) for row in conn.execute(
        'SELECT id, closed_by, invalid_at, incarnation_id FROM record_queries')])
    copy.execute('CREATE TABLE canonical_memory.events (rowid INTEGER PRIMARY KEY, event_id TEXT UNIQUE, record_id TEXT,'
                 ' event_type TEXT, created_at TEXT, payload TEXT)')
    copy.execute('CREATE INDEX canonical_memory.idx_events_record_id ON events(record_id)')
    copy.execute('CREATE INDEX canonical_memory.idx_events_kind ON events(event_type)')
    copy.executemany('INSERT INTO canonical_memory.events VALUES (?,?,?,?,?,?)', [tuple(row) for row in conn.execute(
        'SELECT rowid, event_id, record_id, event_type, created_at, payload FROM events')])
    for name, ddl in CORRECTION_TABLES.items():
        copy.execute(ddl.replace('CREATE TABLE IF NOT EXISTS ', 'CREATE TABLE IF NOT EXISTS canonical_memory.', 1))
        rows = [tuple(row) for row in conn.execute(f'SELECT * FROM main.{name}')]
        if rows:
            copy.executemany(f"INSERT INTO canonical_memory.{name} VALUES ({','.join('?' * len(rows[0]))})", rows)
    for ddl in CORRECTION_INDEXES:
        copy.execute(ddl.replace('IF NOT EXISTS ', 'IF NOT EXISTS canonical_memory.', 1))
    return copy


def test_the_fragments_read_the_tables_of_a_canonical_store_attached_beside_another(store, attach):
    target = store.remember('The earlier policy.', now=NOW).record
    winner = store.remember('The current policy.', now=NOW).record
    retired = store.remember('A policy no longer needed.', now=NOW).record
    tables = attach()
    _correct(store, target, winner)
    _correct(store, retired, at=NOW + timedelta(seconds=1))
    native = _attached_copy(tables.conn)
    with tables.earlier.documents(tables.conn, tables.earlier.timeline(store.list_events())):
        historical = _attached_copy(tables.conn)
    answers = {}
    for reads, copy in ((by_entries, historical), (by_rows, native)):
        fragments = (reads.retirement_sql(database='canonical_memory'),
                     reads.named_as_winner_sql(database='canonical_memory', record='r'))
        answers[reads] = {row[0]: row[1:] for row in copy.execute(
            f'SELECT r.id, {", ".join(fragments)} FROM record_queries r')}
    assert answers[by_rows] == answers[by_entries]
    assert {identity: answers[by_rows][identity] for identity in (target.id, winner.id, retired.id)} == {
        target.id: ('replaced', 0), winner.id: ('unknown', 1), retired.id: ('retired_outright', 0)}


def _unrelated_history(store, numbers: range) -> None:
    """A correction for each of ``numbers``, touching none of the memories a test reads: merges and replacements
    citing evidence, retirements, and an undo of every other one."""
    evidence = store.remember('Unrelated evidence.', now=NOW).record
    for number in numbers:
        claims = [store.remember(f'Unrelated claim {number}.{part}.', now=NOW).record for part in range(2)]
        replacement = store.remember(f'Unrelated replacement {number}.', now=NOW).record
        if number % 3 == 0:
            ids = [claim.id for claim in claims]
            done = merge_records(store, ids, CorrectionRequest(
                reason='An unrelated merge.', now=NOW, citations=(CitationInput(evidence.id),),
                expected_revisions=reviewed_revisions(store, ids, winner=replacement),
            ), replacement=Replacement(replacement))
        elif number % 3 == 1:
            done = _correct(store, claims[0], replacement, citations=(CitationInput(evidence.id),))
        else:
            done = _correct(store, claims[0])
        if number % 2 == 0:
            revert_correction(store, done['correction_id'], now=NOW + timedelta(seconds=1))


def _steps(conn, read) -> int:
    """The steps SQLite takes answering ``read`` on ``conn``: a scan or a wide index range counts every row it
    passes."""
    steps = 0

    def progressed() -> int:
        nonlocal steps
        steps += 1
        return 0

    conn.set_progress_handler(progressed, 1)
    try:
        read(conn)
    finally:
        conn.set_progress_handler(None, 0)
    return steps


def _beside(store, tables, request) -> object:
    """A new read connection of ``store`` holding a copy of the correction tables ``tables`` holds."""
    owner = store.database.projection_worker_database()
    request.addfinalizer(owner.close)
    conn = owner._connection()
    for ddl in CORRECTION_TABLES.values():
        conn.execute(ddl.replace('CREATE TABLE', 'CREATE TEMP TABLE', 1))
    for ddl in CORRECTION_INDEXES:
        conn.execute(ddl)
    for name in CORRECTION_TABLES:
        rows = [tuple(row) for row in tables.conn.execute(f'SELECT * FROM main.{name}')]
        if rows:
            conn.executemany(f"INSERT INTO temp.{name} VALUES ({','.join('?' * len(rows[0]))})", rows)
    conn.commit()
    return conn


def test_a_read_of_one_memory_s_history_costs_the_same_however_much_other_history_the_store_holds(
        store, attach, monkeypatch, request):
    evidence = store.remember('Ports are assigned by the network team.', now=NOW).record
    targets = [store.remember(f'Use port 300{number}.', now=NOW).record for number in (1, 2)]
    winner, later, beside_it, earlier, middle = (store.remember(body, now=NOW).record for body in (
        'Use port 3003.', 'Use port 3004.', 'Use port 3005.', 'The earlier policy.', 'The middle policy.'))
    tables = attach()
    ids = [target.id for target in targets]
    # A merge into the memory citing evidence, then a correction of it; an undone correction citing evidence that
    # chose the same replacement; and a chain ended by a retirement, then readopted from its start.
    merged = merge_records(store, ids, CorrectionRequest(
        reason='One port for both.', now=NOW, citations=(CitationInput(evidence.id),),
        expected_revisions=reviewed_revisions(store, ids, winner=winner),
    ), replacement=Replacement(winner))['correction_id']
    _correct(store, winner, later, at=NOW + timedelta(seconds=1))
    undone = _correct(store, beside_it, later, citations=(CitationInput(evidence.id),),
                      at=NOW + timedelta(seconds=2))['correction_id']
    revert_correction(store, undone, now=NOW + timedelta(seconds=3))
    _correct(store, earlier, middle, at=NOW + timedelta(seconds=4))
    _correct(store, middle, at=NOW + timedelta(seconds=5))
    review = review_retirement(store.database, earlier.id)
    store.remember(earlier.content, readopt=ReadoptionIntent(review.token, 'The earlier policy applies.'),
                   now=NOW + timedelta(days=1))
    closed_at = tables.conn.execute('SELECT invalid_at FROM record_queries WHERE id = ?', (ids[0],)).fetchone()[0]
    after = tables.read('correction_rows', later.id, limit=1, component=True).rows[0]['position']
    # One entry of each kind a decision holds: a retirement, an undo entry, an effect and a compensating effect.
    held = [tables.conn.execute(sql).fetchone()[0] for sql in (
        'SELECT entry_id FROM correction_participants WHERE entry_id IS NOT NULL',
        'SELECT undo_entry_id FROM correction_participants WHERE undo_entry_id IS NOT NULL',
        'SELECT effect_id FROM correction_effects WHERE operation_key IS NOT NULL',
        'SELECT effect_id FROM correction_effects WHERE cancellation_key IS NOT NULL')]
    memories = [winner.id, later.id, ids[0], beside_it.id, earlier.id, middle.id]
    fragments = (by_rows.retirement_sql(), by_rows.named_as_winner_sql(database='', record='r'),
                 by_rows.closing_entry_rowid_sql('r'))
    reads = [
        *(lambda conn, memory=memory, name=name: getattr(by_rows, name)(conn, memory)
          for memory in memories for name in ('correction_chain', 'replaced_memories', 'replacement_relationship',
                                              'replacement_component', 'latest_transition')),
        *(lambda conn, memory=memory, component=component: by_rows.correction_rows(conn, memory, component=component)
          for memory in memories for component in (False, True)),
        lambda conn: by_rows.correction_rows(conn, later.id, after=after, limit=1, component=True),
        lambda conn: by_rows.closing_transition(conn, ids[0], merged),
        lambda conn: by_rows.closing_event_id(conn, ids[0], merged, closed_at),
        lambda conn: by_rows.correction_dependents(conn, merged, winner.id),
        lambda conn: by_rows.subject_events_after_correction(conn, winner.id, merged),
        lambda conn: by_rows.subject_events_after_correction(conn, later.id, undone, applied_only=True),
        lambda conn: by_rows.matching_correction_ids(conn, merged[:21], limit=4),
        *(lambda conn, correction=correction: by_rows.correction_history(conn, correction).assessment()
          for correction in (merged, undone)),
        lambda conn: by_rows.held_entries(conn, held),
        lambda conn: by_rows.undone_effects(conn, memories),
        *(lambda conn, fragment=fragment, memory=memory: conn.execute(
            f'SELECT {fragment} FROM record_queries r WHERE r.id = ?', (memory,)).fetchall()
          for fragment in fragments for memory in memories),
    ]
    attached = (by_rows.retirement_sql(database='canonical_memory'),
                by_rows.named_as_winner_sql(database='canonical_memory', record='r'))

    def measured():
        """Each read's steps on its second run on the attached connection and on its first run on a new one, and
        each fragment's on an attached copy of the store."""
        fresh, copy = _beside(store, tables, request), _attached_copy(tables.conn)
        repeated = []
        for read in reads:
            read(tables.conn)
            repeated.append(_steps(tables.conn, read))
        return (repeated, [_steps(fresh, read) for read in reads],
                [_steps(copy, lambda conn, fragment=fragment, memory=memory: conn.execute(
                    f'SELECT {fragment} FROM record_queries r WHERE r.id = ?', (memory,)).fetchall())
                 for fragment in attached for memory in memories])

    # Measured beside some unrelated history and then beside four times as much. A lookup checks one key past its
    # range when another key follows it, so a read can move by a step per lookup as keys arrive; one that passes over
    # other history costs hundreds of steps more.
    _unrelated_history(store, range(8))
    alone = measured()
    _unrelated_history(store, range(8, 32))
    decoded = []
    decode = MemoryEvent.from_dict

    def tracked(payload):
        decoded.append(payload['record_id'])
        return decode(payload)

    monkeypatch.setattr(MemoryEvent, 'from_dict', tracked)
    beside = measured()
    for kind, earlier_steps, later_steps in zip(('repeated', 'first', 'attached'), alone, beside, strict=True):
        grown = [(place, one, two) for place, (one, two) in enumerate(zip(earlier_steps, later_steps, strict=True))
                 if abs(two - one) > 8]
        assert not grown, f'{kind} reads that cost more beside more history (read, steps, then steps): {grown}'
    assert set(decoded) <= {*memories, *ids}


def test_transfer_proves_an_outright_retirement_without_a_public_correction_id():
    from daecore.memory.canonical.correction_row_data import RouteEvidence
    from daecore.memory.canonical.correction_rows import Position, read_history, write_operation
    from daecore.memory.canonical.correction_transfer import (
        admit_correction,
        correction_members,
        verify_corrections,
    )
    from daecore.memory.records.correction_history.derivation import derive
    from daecore.memory.records.correction_history.operations import Absent, Operation, Participant
    from tests._helpers.correction_conversion import tables, timeline
    from tests._helpers.records import make_record

    at = datetime(2026, 11, 9, tzinfo=UTC)
    record = make_record('An old retired limit.', invalid_at=at)
    entry = MemoryEvent(record_id=record.id, event_type=MemoryEventType.SUPERSEDED, created_at=at)
    notice = Operation(public_id=None, kind='retire', at=at, reason='The limit expired.', attribution={},
                       recorded_on=record.id, assertion=None,
                       participants=(Participant('target', record.id, Absent.UNKNOWN, None, entry.event_id),),
                       disposition=WinnerDisposition.NONE, ownership=None, forgotten_targets=0, incoming_before=None)
    source = timeline(tables(), [entry])
    receiver = timeline(tables(), [entry])
    write_operation(source, notice, description='unknown', position=Position(1),
                    route_evidence={0: RouteEvidence('recorded', record.succession)})
    member, = correction_members(source, [(1, entry.event_id)])
    local_key = admit_correction(receiver, member)
    verify_corrections(receiver, {}, {record.id: record})
    history = derive(read_history(receiver, [record.id]))
    assert not history.faults
    assert history.expected[record.id].state.period == (local_key, format_time(at))
    assert history.expected[record.id].state.succession == record.succession
