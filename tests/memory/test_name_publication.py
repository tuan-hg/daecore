"""Publication verifies staged evidence and preserves the preceding round on failure."""
from datetime import timedelta

import pytest

from daecore.memory.canonical.errors import MemoryStoreLockTimeout
from daecore.memory.code_references import limits
from daecore.memory.code_references.decisions import ABSENCE_SECONDS
from daecore.memory.code_references.targets import target_key
from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.named_references import NamedReference
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.name_rounds import flags, name_view, publish_round
from tests.memory._name_checks import (
    NOW,
    START,
    one_name_per_batch,
    published,
    rows,
    seed_flag,
)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.mark.parametrize('plant, expected', [('missing', (1, 0)), ('unexpected', (0, 1)),
                                             ('swapped', (1, 1)), ('wrong name', (2, 2))])
def test_a_round_whose_staged_results_do_not_match_its_names_publishes_nothing(store, monkeypatch, plant, expected):
    """The seal reads back what the round staged and compares it with the names it set out to check, in both
    directions: a planted gap or extra identity refuses the publication, and readers keep the previous result."""
    from dataclasses import replace

    record = store.remember('Use `old.py` and `other.py`.', now=NOW).record
    seed_flag(store, record.id)
    before = published(store)
    monkeypatch.setattr(limits, 'ROUND_READ_NAMES', 1)
    write = store.database.write_name_batch

    def planted(round_id, predecessor, removals, entries):
        for _record, _assertion, _first, names in entries:
            alter(names)
        return write(round_id, predecessor, removals, entries)

    def alter(names):
        for index, (target, evidence, result) in enumerate(names):
            if target.reference.value != 'old.py':
                continue
            row = evidence['workspace']
            if plant == 'wrong name':
                other = NamedReference('unlisted.py', target.reference.kinds)
                names[index] = (replace(target, reference=other), evidence, result)
            if plant in ('missing', 'swapped'):
                del evidence['workspace']
            if plant in ('unexpected', 'swapped'):
                evidence['extra'] = replace(row, history=replace(row.history, workspace_id='extra'))

    monkeypatch.setattr(store.database, 'write_name_batch', planted)
    report = publish_round(store, START + 200 + ABSENCE_SECONDS, True)
    assert not report.published
    assert (report.missing, report.unexpected) == expected
    assert published(store) == before and set(flags(store, record.id)) == {'old.py', 'other.py'}


def test_rewriting_a_body_that_held_no_names_lets_the_round_publish(store, monkeypatch):
    """An imported memory holds no names, so an import refresh that rewrites its text while a round runs removes
    nothing the round may have staged, and the round publishes."""
    from dataclasses import replace

    from daecore.memory.records.contracts import correction_revision_identity
    from daecore.memory.records.coordinates import Origin
    from tests._helpers.memory_state import set_exact_record_state
    from tests._helpers.records import make_record

    one_name_per_batch(monkeypatch)
    for name in ('first', 'second'):
        store.remember(f'Use `{name}.py`.', now=NOW)
    imported = make_record('Use `imported.py`.', origin=Origin.IMPORTED, origin_subtype='codex',
                           metadata={'_daecore_source_id': 'src_' + '1' * 32})
    set_exact_record_state(store, [imported])
    publish_round(store, START + 1, True)
    capture = store.capture_name_targets()
    write = store.database.write_name_batch
    rewritten = []

    def refresh_the_import_after_the_first(*args, **kwargs):
        result = write(*args, **kwargs)
        if not rewritten:
            rewritten.append(True)
            refreshed = 'Use `refreshed.py`.'
            set_exact_record_state(store, [replace(imported, content=refreshed, correction_revision_identity=(
                correction_revision_identity(imported.id, refreshed)))])
        return result

    monkeypatch.setattr(store.database, 'write_name_batch', refresh_the_import_after_the_first)
    assert publish_round(store, START + 2, True, capture=capture).published
    assert rewritten and store.get(imported.id).content == 'Use `refreshed.py`.'


def test_an_erasure_after_the_last_batch_is_a_retry_not_a_miscount(store, monkeypatch):
    records = [store.remember(f'Use `{name}.py`.', now=NOW).record for name in ('first', 'second')]
    copy = store.database.copy_name_retained

    def erase_once_copied(*args, **kwargs):
        after = copy(*args, **kwargs)
        if after is None:
            store.database.commit_erasure({records[0].id: records[0].incarnation_id})
        return after

    monkeypatch.setattr(store.database, 'copy_name_retained', erase_once_copied)
    report = publish_round(store, START + 1, True)
    assert (report.published, report.missing, report.unexpected) == (False, 0, 0)


def test_cleanup_that_cannot_get_the_store_after_publishing_still_reports_the_round_published(store, monkeypatch):
    store.remember('Use `first.py`.', now=NOW)
    retire = store._retire_name_rounds
    calls = []

    def busy_after_publishing(cancelled):
        calls.append(cancelled)
        if len(calls) == 2:
            raise MemoryStoreLockTimeout('the store is busy')
        return retire(cancelled)

    monkeypatch.setattr(store, '_retire_name_rounds', busy_after_publishing)
    report = publish_round(store, START + 1, True)
    assert len(calls) == 2 and report.published and published(store) is not None


def test_cleanup_between_alias_pieces_cannot_take_a_map_still_being_written(store, monkeypatch):
    monkeypatch.setattr(limits, 'ROUND_BATCH_ROWS', 2)
    monkeypatch.setattr(limits, 'ROUND_BATCH_PAUSE_SECONDS', 0)
    store.remember('Read `src/a.py`.', now=NOW)
    listed = tuple((f'link/{index}.py', f'/workspace/src/{index}.py') for index in range(5))
    write = store.database.write_name_alias_pairs

    def clean_up_between_pieces(*args, **kwargs):
        result = write(*args, **kwargs)
        while store.database.retire_name_rounds(1000):
            pass
        return result

    monkeypatch.setattr(store.database, 'write_name_alias_pairs', clean_up_between_pieces)
    assert publish_round(store, START + 1, True, aliases={'workspace': listed}).published
    project = store.database.name_round_projects(published(store))['workspace']
    assert [tuple(pair) for pair in store.database.name_alias_pairs(project.alias_map)] == sorted(listed)


def _damage_listing(store, monkeypatch, defect):
    pieces, projects = store.database.write_name_alias_pairs, store.database.write_name_projects
    written = []

    def last_piece_left_out(round_id, before, removals, alias_map, pairs):
        written.append(pairs)
        if (len(written), defect) == (3, 'piece left out'):
            return True
        if (len(written), defect) == (2, 'piece altered'):
            # As many files, one of them pointing at another file.
            (logical, _physical), *rest = pairs
            pairs = ((logical, '/workspace/src/elsewhere.py'), *rest)
        return pieces(round_id, before, removals, alias_map, pairs)

    def projects_changed(round_id, before, removals, stored):
        if defect == 'project left out':
            stored = stored[:-1]
        else:
            stored = [(*row[:-2], '0' * 64, row[-1]) for row in stored]  # a listing no check made
        return projects(round_id, before, removals, stored)

    if defect.startswith('piece'):
        monkeypatch.setattr(store.database, 'write_name_alias_pairs', last_piece_left_out)
    else:
        monkeypatch.setattr(store.database, 'write_name_projects', projects_changed)


@pytest.mark.parametrize('defect', ['piece left out', 'piece altered', 'project left out',
                                    'project given another map'])
def test_a_round_whose_file_listing_was_not_written_as_built_publishes_nothing(store, monkeypatch, defect):
    """The seal reads back each project's row and checks every listing it names is whole: a listing piece or a
    project row the round left out, or a project tied to the wrong listing, refuses the publication."""
    monkeypatch.setattr(limits, 'ROUND_BATCH_ROWS', 2)
    monkeypatch.setattr(limits, 'ROUND_BATCH_PAUSE_SECONDS', 0)
    store.remember('Read `src/a.py`.', now=NOW)
    listed = tuple((f'link/{index}.py', f'/workspace/src/{index}.py') for index in range(5))
    _damage_listing(store, monkeypatch, defect)
    report = publish_round(store, START + 1, True, workspaces=('workspace', 'other'),
                           aliases={'workspace': listed})
    assert not report.published and published(store) is None
    # Each project row counts once each way; both rows were given another listing.
    assert (report.missing, report.unexpected) == {
        'piece left out': (1, 0), 'piece altered': (1, 0), 'project left out': (1, 0),
        'project given another map': (2, 2)}[defect]


def test_a_name_no_project_could_hold_keeps_its_result_for_an_undo(store):
    """A name set aside as outside every project has a result and no project rows; a later round keeps that
    result for the earlier text an undo can restore, as it keeps any other name's."""
    record = store.remember('Edit `~/.config/tool.toml`.', now=NOW).record

    def round_at(at):
        capture = store.capture_name_targets()
        aside = frozenset(target_key(target) for target in capture.targets)
        assert aside
        return publish_round(store, at, False, capture=capture, set_aside=aside)

    assert round_at(START + 1).published
    earlier = store.database.name_round_names(published(store), [record.id])
    assert not rows(store, (record.id,))
    store.remember(record.content, now=NOW + timedelta(hours=1))
    assert round_at(START + 7200).published
    assert set(earlier) < set(store.database.name_round_names(published(store), [record.id]))


@pytest.mark.parametrize('plant', ['result left out', 'row added'])
def test_a_round_keeps_exactly_the_predecessors_evidence_for_text_it_did_not_capture(store, monkeypatch, plant):
    """The seal compares, both ways, the rows and results a round keeps for earlier text with the predecessor's: a
    lost result or an extra row refuses the publication."""
    record = store.remember('Use `old.py`.', now=NOW).record
    publish_round(store, START + 1, True)
    store.remember(record.content, now=NOW + timedelta(hours=1))
    copy = store.database.copy_name_retained

    def tampered(round_id, before, removals, after, limit):
        found = copy(round_id, before, removals, after, limit)
        if found is None:  # the copy is finished
            with store.database._connection() as conn:
                if plant == 'result left out':
                    conn.execute('DELETE FROM name_results WHERE round_id=? AND target_id IN '
                                 '(SELECT target_id FROM name_results WHERE round_id=?)', (round_id, before))
                else:
                    cursor = conn.execute("SELECT * FROM name_rows WHERE round_id=? AND outcome='retained' LIMIT 1",
                                          (round_id,))
                    columns = [column[0] for column in cursor.description]
                    values = dict(zip(columns, cursor.fetchone(), strict=True), workspace_id='ghost')
                    conn.execute(f"INSERT INTO name_rows({','.join(columns)}) VALUES({','.join('?' for _ in columns)})",
                                 tuple(values[column] for column in columns))
        return found

    monkeypatch.setattr(store.database, 'copy_name_retained', tampered)
    report = publish_round(store, START + 7200, True)
    assert not report.published
    assert (report.missing, report.unexpected) == ((1, 0) if plant == 'result left out' else (0, 1))


@pytest.mark.parametrize('defect', ['missing', 'altered'])
def test_a_round_keeps_the_rows_of_a_project_it_could_not_check(store, monkeypatch, defect):
    """A project the round could not check keeps its rows exactly as the capture read them: a round that loses one
    publishes nothing."""
    from dataclasses import replace

    store.remember('Use `old.py`.', now=NOW)
    both = ('workspace', 'other')
    publish_round(store, START + 1, True, workspaces=both)
    write = store.database.write_name_batch

    def tampered(round_id, before, removals, assertions):
        for _record, _assertion, _first, names in assertions:
            for _target, evidence, _result in names:
                row = evidence.pop('other')
                if defect == 'altered':
                    evidence['other'] = replace(row, history=replace(row.history, scan_id='different'))
        return write(round_id, before, removals, assertions)

    monkeypatch.setattr(store.database, 'write_name_batch', tampered)
    report = publish_round(store, START + 100, True, workspaces=both, unchecked={'other': 'scan_incomplete'})
    assert not report.published and (report.missing, report.unexpected) == (1, 0)


def test_a_round_retires_in_steps_no_larger_than_its_limit(store, monkeypatch):
    """Retiring a replaced round deletes at most the step's limit of rows from each of its tables at a time,
    its record of the texts it captured whole included."""
    for index in range(3):
        store.remember(f'Use `name{index}.py`.', now=NOW)
    publish_round(store, START + 1, True)
    replaced = published(store)
    monkeypatch.setattr(store, '_retire_name_rounds', lambda cancelled: None)
    publish_round(store, START + 2, True)
    connection = store.database._connection()
    tables = ('name_rows', 'name_results', 'name_round_assertions', 'name_round_dropped', 'name_round_projects')

    def left():
        return sum(connection.execute(f'SELECT COUNT(*) FROM {table} WHERE round_id=?', (replaced,)).fetchone()[0]
                   for table in tables)

    assert connection.execute('SELECT COUNT(*) FROM name_round_assertions WHERE round_id=?',
                              (replaced,)).fetchone()[0] == 3
    steps = []
    while left():
        count = left()
        assert store.database.retire_name_rounds(2)
        steps.append(count - left())
    assert steps and max(steps) <= 2
    assert connection.execute('SELECT COUNT(*) FROM name_rounds WHERE round_id=?', (replaced,)).fetchone()[0] == 1


def _correct_between_batches(store, winner, loser, at):
    write = store.database.write_name_batch
    batches, correction = [], []

    def counted(round_id, before_round, removals, assertions):
        batches.extend(1 for entry in assertions if entry[0] == winner.id)
        return write(round_id, before_round, removals, assertions)

    def between_steps():
        # Runs before each step takes the store: correct after the winner's first batch, undo after its second.
        if len(batches) == 1 and not correction:
            correction.append(supersede_record(store, loser.id, CorrectionRequest(
                reason='Use the existing advice.', now=at,
                expected_revisions=reviewed_revisions(store, loser.id, winner=winner),
            ), replacement=Replacement(winner)))
        elif len(batches) == 2 and len(correction) == 1:
            correction.append(revert_correction(store, correction[0]['correction_id'],
                                                now=at + timedelta(seconds=10)))
        return False

    return counted, batches, correction, between_steps


def test_a_text_corrected_and_restored_between_its_batches_stays_dropped_and_keeps_its_history(store, monkeypatch):
    """A correction between a long text's batches drops it from the round, and an undo before its last batch
    restores the same text without letting that batch write: the round publishes nothing new for it, keeps the
    evidence from before, and the next check restores its flags with their dates."""
    winner = store.remember('Use `first.py`, `second.py` and `third.py`.', now=NOW).record
    loser = store.remember('The previous advice.', now=NOW).record
    publish_round(store, START + 1, True)
    publish_round(store, START + 100, False)
    publish_round(store, START + 101 + ABSENCE_SECONDS, False)
    before = name_view(store).missing(store.get(winner.id))
    assert len(before) == 3
    one_name_per_batch(monkeypatch)
    at = NOW + timedelta(days=1, seconds=200)
    capture = store.capture_name_targets()
    write = store.database.write_name_batch
    counted, batches, correction, between_steps = _correct_between_batches(store, winner, loser, at)
    monkeypatch.setattr(store.database, 'write_name_batch', counted)
    report = publish_round(store, at.timestamp() + 5, False, capture=capture, cancelled=between_steps)
    assert len(batches) == 3 and len(correction) == 2 and report.published, report
    assert report.counts == {'workspace': {'eligible': 3, 'changed': 3}}
    assert not flags(store, winner.id)
    assert {row.outcome for named in rows(store, (winner.id,)).values() for row in named.values()} == {'retained'}
    monkeypatch.setattr(store.database, 'write_name_batch', write)
    publish_round(store, at.timestamp() + 20, False)
    after = name_view(store).missing(store.get(winner.id))
    assert [(name.name, name.since, name.disappearance) for name in after] == [
        (name.name, name.since, name.disappearance) for name in before]


def test_a_result_staged_for_a_dropped_text_refuses_the_round(store, monkeypatch):
    """The seal accounts for a dropped text's results itself: one the predecessor did not hold refuses the
    publication, whatever the writer did."""
    one_name_per_batch(monkeypatch)
    record = store.remember('Use `first.py` and `second.py`.', now=NOW).record
    capture = store.capture_name_targets()
    write = store.database.write_name_batch
    calls = []

    def drop_then_stray(round_id, before, removals, assertions):
        calls.append(1)
        result = write(round_id, before, removals, assertions)
        if len(calls) == 1:
            store.remember(record.content, now=NOW + timedelta(hours=1))
        elif len(calls) == 2:
            with store.database._connection() as conn:
                conn.execute("INSERT INTO name_results(round_id,target_id,state) SELECT ?,target_id,'awaiting' "
                             'FROM name_targets WHERE record_id=?', (round_id, record.id))
        return result

    monkeypatch.setattr(store.database, 'write_name_batch', drop_then_stray)
    report = publish_round(store, START + 7200, True, capture=capture)
    assert len(calls) == 2 and not report.published and report.unexpected, report
    assert published(store) is None


def test_a_round_published_between_batches_stops_the_one_running(store, monkeypatch):
    one_name_per_batch(monkeypatch)
    records = [store.remember(f'Use `{name}.py`.', now=NOW).record for name in ('first', 'second')]
    publish_round(store, START + 1, True)
    capture = store.capture_name_targets()
    write = store.database.write_name_batch
    newer = []

    def then_a_newer_round(*args, **kwargs):
        result = write(*args, **kwargs)
        if not newer:
            newer.append(True)
            monkeypatch.setattr(store.database, 'write_name_batch', write)
            assert publish_round(store, START + 3, True).published
        return result

    monkeypatch.setattr(store.database, 'write_name_batch', then_a_newer_round)
    assert not publish_round(store, START + 2, False, capture=capture).published
    found = rows(store, [record.id for record in records])
    assert {(row.history.state, row.history.checked_start) for named in found.values() for row in named.values()} == {
        ('present', START + 3)}


def test_a_round_published_after_the_last_batch_keeps_the_one_running_from_publishing(store, monkeypatch):
    store.remember('Use `first.py`.', now=NOW)
    publish_round(store, START + 1, True)
    capture = store.capture_name_targets()
    seal = store.database.seal_name_round

    def then_a_newer_round(*args, **kwargs):
        monkeypatch.setattr(store.database, 'seal_name_round', seal)
        assert publish_round(store, START + 3, True).published
        return seal(*args, **kwargs)

    monkeypatch.setattr(store.database, 'seal_name_round', then_a_newer_round)
    assert not publish_round(store, START + 2, True, capture=capture).published
