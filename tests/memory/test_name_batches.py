"""Name checks share the writer and recover from interrupted batches."""
import os
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import pytest

from daecore.memory.canonical import access_lock
from daecore.memory.canonical.errors import MemoryStoreLockTimeout
from daecore.memory.code_references import limits, rounds, targets
from daecore.memory.code_references.results import ABSENCE_SECONDS
from daecore.memory.code_references.targets import NameTarget, assertion_basis, target_key
from daecore.name_coverage import NameCoverage
from daecore.named_references import NamedReference
from tests._helpers.name_rounds import flags, name_view, publish_round
from tests._helpers.processes import kill_process_tree
from tests.memory._name_checks import (
    NOW,
    START,
    assert_erased_everywhere,
    one_name_per_batch,
    published,
    rows,
    seed_flag,
    stored_names,
)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _targets(*values, record='a'):
    return tuple(NameTarget(record, 'instance', 'assertion', 0.0, 'digest',
                            NamedReference(value, frozenset({'path'}))) for value in values)


def _batches(targets, cost=1):
    return list(rounds.round_batches((target.record_id, cost, target) for target in targets))


def test_batches_split_a_long_record_by_the_rows_it_writes(monkeypatch):
    monkeypatch.setattr(limits, 'ROUND_BATCH_ROWS', 4)
    targets = _targets(*'pqrst')
    batches = _batches(targets, cost=2)
    assert [len(batch) for batch in batches] == [2, 2, 1]
    assert [target for batch in batches for target in batch] == list(targets)


def test_a_record_that_fits_a_batch_stays_whole(monkeypatch):
    monkeypatch.setattr(limits, 'ROUND_BATCH_ROWS', 4)
    monkeypatch.setattr(limits, 'ROUND_RECORD_ROWS', 0)
    targets = (*_targets(*'pqr', record='a'), *_targets(*'stu', record='b'))
    assert [len(batch) for batch in _batches(targets)] == [3, 3]


def test_each_record_costs_its_batch_the_reread_that_confirms_it():
    targets = [target for number in range(1000) for target in _targets('name.py', record=f'r{number}')]
    per_record = 1 + limits.ROUND_RECORD_ROWS
    batches = _batches(targets)
    assert {len(batch) for batch in batches[:-1]} == {limits.ROUND_BATCH_ROWS // per_record}


def test_every_name_counts_toward_its_batch(monkeypatch):
    monkeypatch.setattr(limits, 'ROUND_BATCH_ROWS', 2)
    assert [len(batch) for batch in _batches(_targets(*'pqrst'))] == [2, 2, 1]


def test_the_real_limits_split_a_large_round_and_let_a_waiting_writer_in():
    targets = _targets(*(f'name{number}.py' for number in range(2500)))
    assert [len(batch) for batch in _batches(targets)] == [1024, 1024, 452]
    # A pause shorter than the writer's poll hands the store straight back to the job.
    assert limits.ROUND_BATCH_PAUSE_SECONDS > access_lock._RETRY_INTERVAL_SECONDS


def test_a_long_assertion_can_start_writing_before_all_its_names_are_decided(monkeypatch):
    monkeypatch.setattr(limits, 'ROUND_BATCH_ROWS', 4)
    requested = []

    def decisions():
        for i in range(50):
            requested.append(i)
            yield 'record', 1, i

    batches = rounds.round_batches(decisions())
    assert next(batches) == [0, 1, 2, 3]
    assert len(requested) < 50
    assert [i for batch in batches for i in batch] == list(range(4, 50))


def test_a_record_split_across_batches_publishes_whole(store, monkeypatch):
    one_name_per_batch(monkeypatch)
    record = store.remember('Use `first.py`, `second.py` and `third.py`.', now=NOW).record
    publish_round(store, START + 1, True)
    assert publish_round(store, START + 2, True).published
    found = rows(store, (record.id,))
    assert len(found) == 3
    assert {row.history.scan_id for named in found.values() for row in named.values()} == {f'scan-workspace-{START + 2}'}


def test_predecessor_reads_and_staged_checks_page_even_one_assertion(store, monkeypatch):
    from daecore.memory.canonical.database import CanonicalDatabase

    record = store.remember('Check ' + ', '.join(f'`part_{i}.py`' for i in range(9)) + '.', now=NOW).record
    coverage = NameCoverage('root', 'recipe', True, (), (), (), ())
    assert publish_round(store, START + 1, True, coverage=coverage, coverage_hash=coverage.digest).published
    expected = {target_key(t) for t in store.capture_name_targets().targets}
    assert len(expected) == 9
    monkeypatch.setattr(limits, 'ROUND_READ_NAMES', 2)
    reads, checks, scopes = [], [], []
    read, check = CanonicalDatabase.name_round_evidence, CanonicalDatabase.check_staged_names

    def read_page(reader, before, page, descriptions):
        assert len(page) <= 2
        reads.extend(map(target_key, page))
        prior, results = read(reader, before, page, descriptions)
        scopes.extend(row.history.coverage for named in prior.values() for row in named.values())
        return prior, results

    def check_page(reader, before, current, page, *args):
        assert len(page) <= 2
        checks.extend(map(target_key, page))
        return check(reader, before, current, page, *args)

    monkeypatch.setattr(CanonicalDatabase, 'name_round_evidence', read_page)
    monkeypatch.setattr(CanonicalDatabase, 'check_staged_names', check_page)
    assert publish_round(store, START + 2, False).published
    assert len(reads) == len(checks) == len(expected)
    assert set(reads) == set(checks) == set(rows(store, [record.id])) == expected
    assert len(scopes) == 9 and scopes[0] == coverage and all(s is scopes[0] for s in scopes)


def test_a_later_assertion_keeps_the_rows_of_the_earlier_one(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    publish_round(store, START + 1, True)
    earlier = set(rows(store, (record.id,)))
    store.remember(record.content, now=NOW + timedelta(seconds=300))
    publish_round(store, START + 400, True)
    later = rows(store, (record.id,))
    assert earlier < set(later)
    assert {row.outcome for key in earlier for row in later[key].values()} == {'retained'}


def test_a_round_writes_without_extracting_names_again(store, monkeypatch):
    record = store.remember('Use `old.py`.', now=NOW).record
    capture = store.capture_name_targets()

    def refuse(_text):
        raise AssertionError('extraction ran while the round was writing')

    monkeypatch.setattr(targets, 'extract_names', refuse)
    assert publish_round(store, START + 1, True, capture=capture).published
    assert rows(store, (record.id,))


def test_a_round_accounts_for_names_whose_memory_moved_on_while_it_ran(store, monkeypatch):
    """A round counts each name it set out to check by what it did with it, a memory saved again while it ran
    included; a name the rules no longer find is no longer among them."""
    from daecore.named_references import extract_names

    store.remember('Use `kept.py`.', now=NOW)
    store.remember('Use `dropped.py`.', now=NOW)
    publish_round(store, START + 1, True)
    monkeypatch.setattr(targets, 'extract_names',
                        lambda text: tuple(item for item in extract_names(text) if item.value != 'dropped.py'))
    saved = store.remember('Use `saved.py`.', now=NOW + timedelta(seconds=10)).record
    capture = store.capture_name_targets()
    store.remember(saved.content, now=NOW + timedelta(seconds=300))
    report = publish_round(store, START + 400, True, capture=capture)
    assert report.published and (report.missing, report.unexpected) == (0, 0)
    assert report.counts == {'workspace': {'eligible': 2, 'concluded': 1, 'changed': 1}}


def test_a_name_the_rules_no_longer_find_leaves_with_its_history(store, monkeypatch):
    record = store.remember('Use `old.py`.', now=NOW).record
    publish_round(store, START + 1, True)
    monkeypatch.setattr(targets, 'extract_names', lambda _text: ())
    assert publish_round(store, START + 2, True).published
    assert rows(store, (record.id,)) == {}
    assert stored_names(store) == []


def test_a_write_passes_between_the_batches_of_a_round(store, monkeypatch):
    one_name_per_batch(monkeypatch)
    for number in range(3):
        store.remember(f'Use `old{number}.py`.', now=NOW)
    capture = store.capture_name_targets()
    saved = []

    def between():
        saved.append(store.remember(f'Saved during the round, {len(saved)}.', now=NOW).record)
        return False

    assert publish_round(store, START + 1, True, capture=capture, cancelled=between).published
    assert len(saved) >= 3


def test_erasure_between_batches_stops_the_round_and_leaves_nothing_of_that_memory(store, monkeypatch):
    one_name_per_batch(monkeypatch)
    records = [store.remember(f'Use `{name}.py`.', now=NOW).record for name in ('first', 'second')]
    publish_round(store, START + 1, True)
    capture = store.capture_name_targets()
    before = published(store)
    writes = []
    write = store.database.write_name_batch

    def erase_after_the_first(*args, **kwargs):
        result = write(*args, **kwargs)
        if not writes:
            store.database.commit_erasure({records[1].id: records[1].incarnation_id})
        writes.append(result)
        return result

    monkeypatch.setattr(store.database, 'write_name_batch', erase_after_the_first)
    assert not publish_round(store, START + 2, False, capture=capture).published
    assert published(store) == before
    assert_erased_everywhere(store, records[1].id)


@pytest.mark.parametrize('broken', ['round_id', 'predecessor', 'removals'])
def test_every_write_of_a_round_needs_its_whole_fence(store, broken):
    """Another round, a newer published check or a forgotten memory each stops the round on its own."""
    store.remember('Use `old.py`.', now=NOW)
    publish_round(store, START + 1, True)
    database, removals = store.database, store.capture_name_targets().removals
    round_id, predecessor = database.begin_name_round(started_at=START + 2, authorities={})
    fence = rounds.RoundFence(round_id, predecessor, removals)
    stale = fence._replace(**{broken: getattr(fence, broken) + 1})

    def writes(using):
        return [database.write_name_projects(using, []), database.write_name_alias_pairs(using, 'listing', []),
                database.write_name_batch(using, []), database.copy_name_retained(using, 0, 1)]

    assert writes(stale) == [False] * 4 and False not in writes(fence)
    assert not database.seal_name_round(stale)
    assert not database.publish_name_round(fence, published_at=START + 3)  # not sealed yet
    assert database.seal_name_round(fence) and writes(fence) == [False] * 4  # a sealed round takes no more
    assert not database.publish_name_round(stale, published_at=START + 3)
    assert published(store) == predecessor
    assert database.publish_name_round(fence, published_at=START + 3) and published(store) == round_id


def test_an_acknowledgment_between_batches_lets_the_round_publish(store, monkeypatch):
    """An acknowledgment changes the review queue, never a round's names: a round staging across it publishes,
    and the acknowledged disappearance, which the round did not change, stays acknowledged."""
    from daecore.memory.code_references.results import NameReview
    from daecore.memory.code_references.targets import current_targets

    one_name_per_batch(monkeypatch)
    record = store.remember('Use `old.py` and `other.py`.', now=NOW).record
    seed_flag(store, record.id)
    capture = store.capture_name_targets()
    write = store.database.write_name_batch
    reviewed = []

    def acknowledge_after_the_first(*args, **kwargs):
        result = write(*args, **kwargs)
        if not reviewed:
            reviewed.append(True)
            current = store.get(record.id)
            basis = assertion_basis(current, store.database.subject_events_for_record(record.id),
                                    store.database.undone_effects_for_record(record.id))
            [target] = [target for target in current_targets(current, basis) if target.reference.value == 'old.py']
            [name] = [name for name in name_view(store).missing(current) if name.name == 'old.py']
            store.database.change_name_reviews(
                record.id, memory_revision=store.observe(record.id).memory_revision, assertion_id=basis.identity,
                seen={target.key: name.disappearance},
                entries={target.key: NameReview(name.disappearance, 'A dated report.', START, None, None)})
        return result

    monkeypatch.setattr(store.database, 'write_name_batch', acknowledge_after_the_first)
    assert publish_round(store, START + 200 + ABSENCE_SECONDS, False, capture=capture).published
    assert reviewed and flags(store, record.id) == ('other.py',)


def test_a_memory_saved_again_between_its_batches_is_dropped_whole(store, monkeypatch):
    """An assertion split across batches whose memory is saved again in between leaves nothing staged: the round
    counts its names once, as changed, and the next round decides the new text."""
    one_name_per_batch(monkeypatch)
    record = store.remember('Use `first.py` and `second.py`.', now=NOW).record
    capture = store.capture_name_targets()
    write = store.database.write_name_batch
    saved = []

    def save_again_after_the_first(*args, **kwargs):
        result = write(*args, **kwargs)
        if not saved:
            saved.append(store.remember(record.content, now=NOW + timedelta(hours=1)).disposition.value)
        return result

    monkeypatch.setattr(store.database, 'write_name_batch', save_again_after_the_first)
    report = publish_round(store, START + 7200, True, capture=capture)
    assert saved == ['reaffirmed'] and report.published, report
    assert report.counts == {'workspace': {'eligible': 2, 'changed': 2}}
    assert rows(store, (record.id,)) == {}


@pytest.mark.parametrize('defect', ['built', 'name', 'header'])
def test_the_seal_counts_from_the_capture_not_from_what_the_round_built(store, monkeypatch, defect):
    """A defect that leaves a captured name, or the record of its captured text, out of what the round built or
    wrote is caught at the seal, which counts from the capture; without that record readers would show the
    round's results for text it never held."""
    from dataclasses import replace

    class Hiding(tuple):
        """The capture's names, hiding the first while the round builds from them."""
        hidden = True

        def __iter__(self):
            return iter(tuple(super().__iter__())[self.hidden:])

    store.remember('Use `first.py` and `second.py`.', now=NOW)
    capture = store.capture_name_targets()
    assert len(capture.targets) == 2
    if defect == 'built':
        capture = replace(capture, targets=Hiding(capture.targets))
    write = store.database.write_name_batch
    calls = []

    def left_out(fence, assertions):
        calls.append(1)
        if defect == 'built':
            Hiding.hidden = False  # built: the seal sees every captured name
        elif len(calls) == 1:
            record_id, assertion_id, first, names = assertions[0]
            assertions = [(record_id, assertion_id, first, names[1:]) if defect == 'name'
                          else (record_id, assertion_id, False, names), *assertions[1:]]
        return write(fence, assertions)

    monkeypatch.setattr(store.database, 'write_name_batch', left_out)
    report = publish_round(store, START + 1, True, capture=capture)
    assert calls and not report.published and report.missing and published(store) is None


def test_another_process_gets_the_store_long_before_a_round_ends(store, tmp_path, monkeypatch):
    step = 'write_name_batch'
    monkeypatch.setattr(limits, 'ROUND_BATCH_ROWS', 1)
    names = ', '.join(f'`name{number}.py`' for number in range(24))
    store.remember(f'Use {names}.', now=NOW)
    publish_round(store, START + 1, True)
    capture = store.capture_name_targets()
    run_step = getattr(store.database, step)
    waiting, got_in = tmp_path / 'waiting', tmp_path / 'got-in'
    script = (
        'from pathlib import Path\n'
        'from daecore.memory.canonical.access_lock import store_access\n'
        f'Path({str(waiting)!r}).touch()\n'
        f'with store_access({str(store._access_home)!r}, operation="writer", timeout_seconds=60):\n'
        f'    Path({str(got_in)!r}).touch()\n'
    )
    writer, passed_steps = None, []

    def in_turn(*args, **kwargs):
        nonlocal writer
        if writer is None:  # This first step holds the store, so the writer starts out waiting.
            writer = subprocess.Popen([sys.executable, '-c', script], env={
                **os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[2] / 'src'),
            })
            started = time.monotonic()
            while not waiting.exists() and time.monotonic() - started < 60:
                time.sleep(0.01)
        result = run_step(*args, **kwargs)
        passed_steps.append(got_in.exists())
        return result

    monkeypatch.setattr(store.database, step, in_turn)
    try:
        assert publish_round(store, START + 2, True, capture=capture).published
    finally:
        kill_process_tree(writer)
    assert True in passed_steps[:-1]


def test_a_round_stopped_partway_leaves_the_published_result_as_it_was(store, monkeypatch):
    one_name_per_batch(monkeypatch)
    records = [store.remember(f'Use `{name}.py`.', now=NOW).record for name in ('first', 'second')]
    publish_round(store, START + 1, True)
    before = published(store)
    capture = store.capture_name_targets()
    write = store.database.write_name_batch
    calls = []

    def stop_after_the_first(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise InterruptedError('name history publication cancelled')
        return write(*args, **kwargs)

    monkeypatch.setattr(store.database, 'write_name_batch', stop_after_the_first)
    with pytest.raises(InterruptedError):
        publish_round(store, START + 2, False, capture=capture)
    assert published(store) == before
    found = rows(store, [record.id for record in records])
    assert sorted((row.history.state, row.history.checked_start) for named in found.values()
                  for row in named.values()) == [('present', START + 1), ('present', START + 1)]


def test_a_round_left_unfinished_is_deleted_before_the_next_one_stages(store, monkeypatch):
    one_name_per_batch(monkeypatch)
    for name in ('first', 'second'):
        store.remember(f'Use `{name}.py`.', now=NOW)
    publish_round(store, START + 1, True)
    connection = store.database._connection()
    write = store.database.write_name_batch
    calls = []

    def stop_after_the_first(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise InterruptedError('name history publication cancelled')
        return write(*args, **kwargs)

    monkeypatch.setattr(store.database, 'write_name_batch', stop_after_the_first)
    with pytest.raises(InterruptedError):
        publish_round(store, START + 2, False)
    abandoned = connection.execute('SELECT max(round_id) FROM name_rounds').fetchone()[0]

    def left_behind():
        return connection.execute('SELECT COUNT(*) FROM name_rows WHERE round_id=?', (abandoned,)).fetchone()[0]

    assert abandoned != published(store) and left_behind()
    seen = []

    def staging(*args, **kwargs):
        seen.append(left_behind())
        return write(*args, **kwargs)

    monkeypatch.setattr(store.database, 'write_name_batch', staging)
    assert publish_round(store, START + 3, False).published
    assert seen and seen[0] == 0
    assert connection.execute('SELECT COUNT(*) FROM name_rounds WHERE round_id=?', (abandoned,)).fetchone()[0] == 0


def test_a_round_that_cannot_reach_the_lock_publishes_nothing(store, monkeypatch):
    one_name_per_batch(monkeypatch)
    records = [store.remember(f'Use `{name}.py`.', now=NOW).record for name in ('first', 'second')]
    write = store.database.write_name_batch
    calls = []

    def busy_on_the_second_batch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise MemoryStoreLockTimeout('another writer holds the store')
        return write(*args, **kwargs)

    monkeypatch.setattr(store.database, 'write_name_batch', busy_on_the_second_batch)
    assert not publish_round(store, START + 1, True).published
    assert published(store) is None and rows(store, [record.id for record in records]) == {}


def test_the_store_lease_names_the_job_holding_it(store, monkeypatch):
    from daecore.observability import rolling
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    store.remember('Use `old.py`.', now=NOW)
    monkeypatch.setattr(rolling, 'STORE_LEASE_HOLDS', rolling.RollingWindow())
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
        publish_round(store, START + 1, True)
    assert 'background name observation' in {entry['operation'] for entry in rolling.STORE_LEASE_HOLDS.entries()}


def test_a_failed_batch_rolls_back_its_names_and_rows(store):
    from daecore.storage.database import DB_ERRORS

    store.remember('Use `old.py`.', now=NOW)
    connection = store.database._connection()
    connection.execute("CREATE TEMP TRIGGER reject_row BEFORE INSERT ON name_rows "
                       "BEGIN SELECT RAISE(ABORT, 'row refused'); END")
    try:
        with pytest.raises(DB_ERRORS, match='row refused'):
            publish_round(store, START + 1, True)
        assert stored_names(store) == [] and published(store) is None
    finally:
        connection.execute('DROP TRIGGER reject_row')
    assert publish_round(store, START + 2, True).published


def test_cancellation_stops_capture_and_the_batches_still_to_come(store, monkeypatch):
    one_name_per_batch(monkeypatch)
    store.remember('Use `old.py`.', now=NOW)
    store.remember('Use `another.py`.', now=NOW)
    with pytest.raises(InterruptedError, match='capture cancelled'):
        store.capture_name_targets(cancelled=lambda: True)
    connection = store.database._connection()

    # Cancel only after a real row has been committed by the first batch.
    def cancelled():
        return connection.execute('SELECT COUNT(*) FROM name_rows').fetchone()[0] > 0

    with pytest.raises(InterruptedError, match='publication cancelled'):
        publish_round(store, START + 1, True, cancelled=cancelled)
    # The second batch never ran, and nothing published.
    assert len(stored_names(store)) == 1 and published(store) is None
