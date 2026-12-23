"""Public reads show the published check's result for each memory's current text, once live rules apply."""
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.annotation_writes import annotate_record
from daecore.memory.code_references.decisions import ABSENCE_SECONDS, NameReview
from daecore.memory.code_references.support import (
    MissingName,
    MissingWorkspace,
    NameSupportRead,
    names_count,
    names_details,
)
from daecore.memory.code_references.targets import outside_every_root, root_parts, target_key
from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest
from daecore.named_references import NamedReference
from daecore.workspace.filesystem import root_identity
from daecore.workspace.registry import Registry, WorkspaceEntry
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.name_rounds import histories, publish_round
from tests.memory.test_name_history import NOW

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture
def observed(store, tmp_path):
    entries = []
    for label in ('Left', 'Right'):
        root = tmp_path / label
        root.mkdir()
        entries.append(WorkspaceEntry(workspace_id=f'ws-{label.lower()}', display_name=label,
                       root_path=str(root), root_identity=root_identity(root)))
    record = store.remember('Use `old.py` and `OldAPI.py`.', now=NOW).record
    return SimpleNamespace(store=store, registry=Registry(tuple(entries)), record=record)


def round_(state, at, present, *, unchecked=None, extra=(), **options):
    """One round as the daemon runs it over the enabled projects: each check that ran found the names
    ``present`` says (a bool, a workspace map or a set of names), and a name no enabled root could hold is set
    aside. ``extra`` targets are checked beside the captured ones."""
    enabled = [entry for entry in state.registry.workspaces if not entry.disabled]
    roots = root_parts(entry.root_path for entry in enabled)
    capture = state.store.capture_name_targets()
    capture = replace(capture, targets=(*capture.targets, *extra))
    aside = frozenset(target_key(target) for target in capture.targets if outside_every_root(target.reference, roots))

    def found(target, workspace):
        if isinstance(present, dict):
            return present[workspace]
        if isinstance(present, set):
            return target.reference.value in present
        return present

    report = publish_round(state.store, at, found, workspaces=tuple(entry.workspace_id for entry in enabled),
                           capture=capture, set_aside=aside, unchecked=unchecked, **options)
    assert report.published, report
    return report


def among(state, *workspaces):
    """``state`` with only ``workspaces`` registered."""
    entries = tuple(entry for entry in state.registry.workspaces if entry.workspace_id in workspaces)
    return SimpleNamespace(**{**vars(state), 'registry': Registry(entries)})


def seed(state, *, present=True, extra=()):
    round_(state, NOW.timestamp() + 1, present, extra=extra)
    round_(state, NOW.timestamp() + 100, False, extra=extra)
    round_(state, NOW.timestamp() + 101 + ABSENCE_SECONDS, False, extra=extra)


@contextmanager
def _reading(state):
    with state.store.database.query_snapshot() as reader:
        yield reader, NameSupportRead(reader, registry=state.registry)


def names(state, record_id=None):
    with _reading(state) as (reader, view):
        return view.missing(reader.get_record(record_id or state.record.id))


def details(state, record_id=None):
    with _reading(state) as (reader, view):
        return view.details(reader.get_record(record_id or state.record.id))


def counts(state, record_id=None, *, recent=None):
    with _reading(state) as (reader, view):
        return view.counts((reader.get_record(record_id or state.record.id),), recent=recent)


def states(flagged=0, recently_missing=0, awaiting=0, inconclusive=0, not_tracked=0, out_of_view=0):
    return {'flagged_memories': flagged, 'recently_missing': recently_missing, 'awaiting_check': awaiting,
            'inconclusive': inconclusive, 'not_tracked': not_tracked, 'out_of_view': out_of_view}


def acknowledge(state, missing):
    """Acknowledge each of ``missing``'s disappearances as the reader saw them."""
    from daecore.memory.code_references.targets import assertion_basis, current_targets

    record = state.store.get(state.record.id)
    events = state.store.database.subject_events_for_record(record.id)
    basis = assertion_basis(record, events, state.store.database.undone_effects_for_record(record.id))
    keys = {target.reference.value: target.key for target in current_targets(record, basis)}
    state.store.database.change_name_reviews(
        record.id, memory_revision=state.store.observe(record.id).memory_revision, assertion_id=basis.identity,
        seen={keys[name.name]: name.disappearance for name in missing},
        entries={keys[name.name]: NameReview(name.disappearance, 'A dated report.', 3.0, None, None)
                 for name in missing})


def test_distinct_names_group_the_workspaces_that_actually_held_them(observed):
    seed(observed, present={'ws-left': True, 'ws-right': False})
    assert [(item.name, item.since) for item in names(observed)] == [
        ('OldAPI.py', NOW.timestamp() + 101), ('old.py', NOW.timestamp() + 101)]
    # Only the project that held a name lists it; the other only confirmed the absence.
    shown = details(observed)
    assert [item['reference'] for item in shown['items']] == ['OldAPI.py', 'old.py']
    assert [[workspace['workspace'] for workspace in item['workspaces']] for item in shown['items']] == [['Left']] * 2


@pytest.mark.parametrize('change', ['disabled', 'removed'])
def test_a_published_flag_stands_until_the_next_round_decides_again(observed, change):
    """Readers show the published result whatever changed since, a restart included: no boot, scan, policy
    or registry state is read. The next round decides from the projects enabled then."""
    seed(observed)
    flagged = names(observed)
    left, right = observed.registry.workspaces
    later = SimpleNamespace(**{**vars(observed), 'registry': Registry(
        (replace(left, disabled=True), right) if change == 'disabled' else (right,))})
    assert names(later) == flagged
    # The right project held the names too and still misses them: the same disappearance stands.
    round_(later, NOW.timestamp() + 200 + ABSENCE_SECONDS, False)
    assert names(later) == flagged
    round_(among(observed), NOW.timestamp() + 300 + ABSENCE_SECONDS, False)
    assert names(among(observed)) == () and counts(among(observed)) == states(not_tracked=2)


@pytest.mark.parametrize('kinds', [{'identifier'}, {'flag'}, {'filename', 'identifier'}], ids=lambda kinds: '+'.join(sorted(kinds)))
def test_code_an_earlier_version_checked_flags_nothing_and_leaves_with_the_next_check(observed, kinds):
    a_file = observed.store.capture_name_targets().targets[0]
    old = replace(a_file, reference=NamedReference('old_api', frozenset(kinds)))

    def held():
        return {key[2] for key in histories(observed.store, [observed.record.id])}

    seed(observed, extra=(old,))
    assert old.key in held()
    assert [name.name for name in names(observed)] == ['OldAPI.py', 'old.py']
    assert [item['reference'] for item in details(observed)['items']] == ['OldAPI.py', 'old.py']
    acknowledge(observed, names(observed))
    with _reading(observed) as (_reader, view):
        assert view.queue().ids == []
    round_(observed, NOW.timestamp() + 200 + ABSENCE_SECONDS, False)
    assert len(held()) == 2 and old.key not in held()
    assert names(observed) == () and counts(observed) == states()


def test_presence_anywhere_clears_flags_without_changing_query_revision(observed):
    seed(observed)
    assert names(observed)
    revision = observed.store.database.query_revision()
    round_(observed, NOW.timestamp() + 200 + ABSENCE_SECONDS, {'ws-left': False, 'ws-right': True})
    assert observed.store.database.query_revision() == revision
    assert names(observed) == ()


def test_only_an_enabled_project_that_held_a_name_can_lose_it(observed):
    seed(observed, present={'ws-left': True, 'ws-right': False})
    right = among(observed, 'ws-right')
    round_(right, NOW.timestamp() + 200 + ABSENCE_SECONDS, False)
    # Only the removed project ever held them: the remaining one does not track them.
    assert names(right) == () and counts(right) == states(not_tracked=2)


def test_disabling_the_project_that_holds_a_path_sets_it_aside_with_its_history(observed, tmp_path):
    """While no enabled project's root holds a path, no check can find it: it is in no count, and rounds
    leave its history alone, so a fresh check after the project returns brings back its flag or its
    acknowledgment."""
    left, right = observed.registry.workspaces
    tool = (tmp_path / 'Left' / 'tool.py').as_posix()
    record = observed.store.remember(f'Run `{tool}`.', now=NOW).record
    state = SimpleNamespace(**{**vars(observed), 'record': record})
    seed(state)
    assert counts(state) == states(flagged=1)

    def histories():
        rows = state.store.database.name_round_rows(state.store.database.name_published_round(), (record.id,))
        return {workspace: row.history for found in rows.values() for workspace, row in found.items()}

    held = histories()
    without = SimpleNamespace(**{**vars(state), 'registry': Registry((replace(left, disabled=True), right))})
    round_(without, NOW.timestamp() + 200 + ABSENCE_SECONDS, False)
    # The right project also held it, so only setting the path aside keeps it out of every count.
    assert counts(without) == states() and names(without) == ()
    assert histories() == held
    round_(state, NOW.timestamp() + 300 + ABSENCE_SECONDS, False)
    assert counts(state) == states(flagged=1)
    acknowledge(state, names(state))
    kept = state.store.database.name_reviews((record.id,))
    round_(without, NOW.timestamp() + 400 + ABSENCE_SECONDS, False)
    assert counts(without) == states()
    round_(state, NOW.timestamp() + 500 + ABSENCE_SECONDS, False)
    assert counts(state) == states() and names(state) == () and state.store.database.name_reviews((record.id,)) == kept


def test_each_flag_carries_the_date_of_its_latest_missing_name(observed):
    from daecore.memory.review_queues import code_reference_queue
    from tests._helpers.workspace_registry import save_registry

    save_registry(observed.registry)
    earlier = observed.store.remember('Use `old_a.py`.', now=NOW).record
    later = observed.store.remember('Use `old_b.py`.', now=NOW).record
    round_(observed, NOW.timestamp() + 1, {'old.py', 'OldAPI.py', 'old_a.py', 'old_b.py'})
    round_(observed, NOW.timestamp() + 100, {'old_b.py'})
    round_(observed, NOW.timestamp() + 200, set())
    round_(observed, NOW.timestamp() + 201 + ABSENCE_SECONDS, set())
    with _reading(observed) as (reader, view):
        queue = view.queue()
        shown = names_count(view.missing(reader.get_record(later.id)))
    assert {memory.id: memory.missing_at for memory in queue.flagged} == {
        later.id: NOW.timestamp() + 201, earlier.id: NOW.timestamp() + 101, observed.record.id: NOW.timestamp() + 101}
    assert shown == {'missing': 1, 'since': '2026-10-20T00:03:21Z'}
    page = code_reference_queue(observed.store, config=observed.store.authority_config)
    assert [row['id'] for row in page.rows] == [later.id, *sorted((earlier.id, observed.record.id))]


def test_a_name_a_file_being_written_could_hold_is_inconclusive(observed):
    """A check that misses a name while a file being written could hold it concludes nothing about it; another
    name, which no such file could hold, is concluded missing."""
    from tests.memory.test_name_coverage import coverage

    plain = coverage()
    round_(observed, NOW.timestamp() + 1, True, coverage=plain, coverage_hash=plain.digest)
    writing = replace(plain, excluded=(('src/old.py', 'unstable'),))
    round_(observed, NOW.timestamp() + 100, False, coverage=writing, coverage_hash=writing.digest)
    assert counts(observed) == states(recently_missing=1, inconclusive=1)


def test_a_name_whose_first_check_a_file_being_written_blocked_is_inconclusive(observed):
    """Once its round publishes, a name its first check could not conclude about is inconclusive, not awaiting
    a check; the other name, never seen, is not tracked."""
    from tests.memory.test_name_coverage import coverage

    writing = replace(coverage(), excluded=(('src/old.py', 'unstable'),))
    round_(observed, NOW.timestamp() + 1, False, coverage=writing, coverage_hash=writing.digest)
    assert counts(observed) == states(inconclusive=1, not_tracked=1)


def test_a_count_is_dated_by_its_latest_disappearance_and_inspect_dates_each_name(observed):
    record = observed.store.remember('Use `old_a.py` and `old_b.py`.', now=NOW).record
    round_(observed, NOW.timestamp() + 1, {'old_a.py', 'old_b.py'})
    round_(observed, NOW.timestamp() + 100, {'old_b.py'})
    round_(observed, NOW.timestamp() + 200, set())
    round_(observed, NOW.timestamp() + 201 + ABSENCE_SECONDS, set())
    assert names_count(names(observed, record.id)) == {'missing': 2, 'since': '2026-10-20T00:03:21Z'}
    assert [(item['reference'], item['since']) for item in details(observed, record.id)['items']] == [
        ('old_a.py', '2026-10-20T00:01:41Z'), ('old_b.py', '2026-10-20T00:03:21Z')]


def test_an_acknowledged_disappearance_survives_removing_the_project_that_saw_it_last(observed):
    round_(observed, NOW.timestamp() + 1, True)
    round_(observed, NOW.timestamp() + 50, {'ws-left': False, 'ws-right': True})
    round_(observed, NOW.timestamp() + 100, False)
    round_(observed, NOW.timestamp() + 101 + ABSENCE_SECONDS, False)
    acknowledge(observed, names(observed))
    assert names(observed) == () and counts(observed) == states()
    # Only another sighting starts a new disappearance; a project leaving is not one.
    alone = among(observed, 'ws-left')
    round_(alone, NOW.timestamp() + 200 + ABSENCE_SECONDS, False)
    assert names(alone) == () and counts(alone) == states()


def test_an_acknowledged_disappearance_stays_acknowledged_when_a_project_is_added(observed):
    alone = among(observed, 'ws-left')
    round_(alone, NOW.timestamp() + 1, True)
    round_(alone, NOW.timestamp() + 100, False)
    round_(alone, NOW.timestamp() + 101 + ABSENCE_SECONDS, False)
    acknowledge(alone, names(alone))
    # The new project confirms the absence, but the disappearance is the same one.
    round_(observed, NOW.timestamp() + 200 + ABSENCE_SECONDS, False)
    assert counts(observed) == states()


def test_an_acknowledged_disappearance_stays_out_of_every_count_while_a_project_awaits_a_check(observed):
    alone = among(observed, 'ws-left')
    round_(alone, NOW.timestamp() + 1, True)
    round_(alone, NOW.timestamp() + 100, False)
    round_(alone, NOW.timestamp() + 101 + ABSENCE_SECONDS, False)
    acknowledge(alone, names(alone))
    # The other project is enabled but has no scan yet; nothing has seen the names since.
    round_(observed, NOW.timestamp() + 200 + ABSENCE_SECONDS, False, unchecked={'ws-right': 'not_scanned'})
    assert counts(observed) == states()


@pytest.mark.parametrize('lost_first', (False, True), ids=('left-holding', 'lost-then-left'))
def test_a_project_removed_while_it_held_a_name_stops_tracking_it(observed, lost_first):
    """Removing the project where a name was last present creates no disappearance; one seen to go still counts."""
    round_(observed, NOW.timestamp() + 1, True)
    round_(observed, NOW.timestamp() + 100, False)
    # This hour the left project cannot be checked while the right one sees the names.
    seen = NOW.timestamp() + 150 + ABSENCE_SECONDS
    round_(observed, seen, True, unchecked={'ws-left': 'workspace_unavailable'})
    if lost_first:
        round_(observed, seen + 50, False, unchecked={'ws-left': 'workspace_unavailable'})
    # Then the right project leaves, and the left one finds the names still missing.
    alone = among(observed, 'ws-left')
    round_(alone, seen + 100, False)
    assert names(alone) == ()
    assert counts(alone) == (states(recently_missing=2) if lost_first else states(not_tracked=2))


def test_a_round_stopped_partway_leaves_the_published_result_whole(observed, monkeypatch):
    from daecore.memory.code_references import limits

    round_(observed, NOW.timestamp() + 1, True)
    published = observed.store.database.name_published_round()
    monkeypatch.setattr(limits, 'ROUND_BATCH_ROWS', 1)
    monkeypatch.setattr(limits, 'ROUND_BATCH_PAUSE_SECONDS', 0)
    checks = iter([False] * 4 + [True])
    with pytest.raises(InterruptedError):
        publish_round(observed.store, NOW.timestamp() + 100, False, workspaces=('ws-left', 'ws-right'),
                      cancelled=lambda: next(checks))
    # Readers keep the result the stopped round never replaced.
    assert observed.store.database.name_published_round() == published
    assert counts(observed) == states()


def test_each_recently_missing_name_says_when_its_day_began(observed):
    """The operator can see each countdown: the name, its memory, and when the day started."""
    round_(observed, NOW.timestamp() + 1, True)
    round_(observed, NOW.timestamp() + 100, False)
    recent = []
    assert counts(observed, recent=recent) == states(recently_missing=2)
    # The absence began when the check at +100 finished, after the last sighting.
    assert sorted(recent) == sorted((observed.record.id, name, NOW.timestamp() + 101) for name in ('OldAPI.py', 'old.py'))


def test_each_name_is_counted_in_exactly_one_state(observed):
    """Health counts a memory's names as they stand now, and only a day-old disappearance flags it."""
    round_(observed, NOW.timestamp() + 1, True)
    assert counts(observed) == states()
    round_(observed, NOW.timestamp() + 100, False)
    assert counts(observed) == states(recently_missing=2)
    round_(observed, NOW.timestamp() + 101 + ABSENCE_SECONDS, False)
    assert counts(observed) == states(flagged=1)
    # A project a round could not check concludes nothing new, so the result it would have changed stands.
    round_(observed, NOW.timestamp() + 200 + ABSENCE_SECONDS, False, unchecked={'ws-left': 'scan_incomplete'})
    assert counts(observed) == states(flagged=1)


def test_one_project_without_a_current_scan_hides_nothing_another_one_holds(observed):
    round_(observed, NOW.timestamp() + 1, {'ws-left': True, 'ws-right': False})
    round_(observed, NOW.timestamp() + 200, True, unchecked={'ws-right': 'not_scanned'})
    assert counts(observed) == states()
    # A project the round could not check might hold the names now, so no new disappearance starts.
    round_(observed, NOW.timestamp() + 300, False, unchecked={'ws-right': 'not_scanned'})
    assert counts(observed) == states()
    # With no project enabled, no name can ever be checked.
    round_(among(observed), NOW.timestamp() + 400, False)
    assert counts(among(observed)) == states(not_tracked=2)


def test_a_memory_without_post_assertion_presence_remains_unflagged(observed):
    round_(observed, NOW.timestamp() + 1, True)
    new = observed.store.remember('Use `never.py`.', now=NOW + timedelta(seconds=50)).record
    round_(observed, NOW.timestamp() + 100, False)
    round_(observed, NOW.timestamp() + 101 + ABSENCE_SECONDS, False)
    assert names(observed) and names(observed, new.id) == ()


def test_notes_keep_history_correction_clears_it_and_undo_requires_a_fresh_check(observed):
    seed(observed)
    store, record = observed.store, observed.record
    at = NOW + timedelta(days=1, seconds=200)
    annotate_record(store, record.id, content='Additional context.', now=at,
                    expected_revisions=reviewed_revisions(store, record.id))
    assert names(observed)
    correction = supersede_record(store, record.id, CorrectionRequest(
        reason='Retire the advice.', now=at + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, record.id),
    ))
    assert names(observed) == ()
    revert_correction(store, correction['correction_id'], now=at + timedelta(seconds=2))
    # The published check captured the text before the undo, so its names await the next one.
    assert names(observed) == () and counts(observed) == states(awaiting=2)
    round_(observed, at.timestamp() + 3, False)
    assert names(observed)


def test_an_undo_dated_before_the_published_check_still_waits_for_a_fresh_one(observed):
    """A clock set back can date an undo before the scans of the check already published. That check captured
    the text before the undo all the same, so the names wait for the next one."""
    store, record = observed.store, observed.record
    later = NOW.timestamp() + 30 * ABSENCE_SECONDS
    round_(observed, later, True)
    round_(observed, later + 100, False)
    round_(observed, later + 101 + ABSENCE_SECONDS, False)
    assert names(observed)
    at = NOW + timedelta(hours=1)
    correction = supersede_record(store, record.id, CorrectionRequest(
        reason='Retire the advice.', now=at, expected_revisions=reviewed_revisions(store, record.id)))
    revert_correction(store, correction['correction_id'], now=at + timedelta(hours=1))
    assert names(observed) == () and counts(observed) == states(awaiting=2)
    round_(observed, later + 200 + ABSENCE_SECONDS, False)
    assert names(observed)


@pytest.mark.parametrize('text', ['short_name', '界' * 2000, 'a' + '\u0301' * 2000, '\\"\n\t' * 2000])
def test_a_listing_counts_names_and_the_details_keep_each_one_exactly(observed, text):
    from daecore.memory.code_references.support import NamesCount
    from daecore.server.reply_contracts import validate_result

    seed(observed)
    sample = names(observed)[0]
    rows = observed.store.database.name_round_rows(observed.store.database.name_published_round(),
                                                   (observed.record.id,))
    history = next(iter(next(iter(rows.values())).values())).history
    missing = tuple(MissingName(text + str(number), sample.kinds, tuple(
        MissingWorkspace(text + str(workspace), replace(history, moved_to=text + '/moved.py'))
        for workspace in range(10)), sample.disappearance, sample.since) for number in range(12))
    complete = names_details(missing)
    count = names_count(missing)
    # A listing carries only the count, however long or many the names are.
    # The count's date is the latest disappearance among the names: seed()'s first absent round, 101 seconds in.
    assert count == {'missing': 12, 'since': '2026-10-20T00:01:41Z'}
    assert validate_result(count, NamesCount, label='code_references') == count
    assert names_count(()) is None
    assert all(workspace['missing_since'] == '2026-10-20T00:01:41Z'
               for item in complete['items'] for workspace in item['workspaces'])
    assert complete['total'] == 12 and len(complete['items']) == 12
    assert complete['items'][-1]['reference'] == text + '11'
    assert complete['items'][-1]['workspaces'][-1]['workspace'] == text + '9'


def test_name_only_and_combined_support_keep_citation_repair_requirements(observed):
    from daecore.memory.citation_upkeep import citation_judgments
    from daecore.memory.records.citations import CitationInput
    from daecore.memory.support import MemorySupport, memory_support
    from daecore.server.reply_contracts import result_schema, validate_result

    store = observed.store
    target = store.remember('An independent recommendation.', now=NOW).record
    source = store.remember('Use `old.py` for this recommendation.', citations=[CitationInput(target.id)], now=NOW).record
    seed(observed)
    supersede_record(store, target.id, CorrectionRequest(
        reason='Retire this recommendation.', now=NOW + timedelta(days=1, seconds=300),
        expected_revisions=reviewed_revisions(store, target.id),
    ))

    def admitted(record):
        return record.is_owned

    def support(record_id, admit=admitted, **options):
        observation = store.observe(record_id)
        judgments = citation_judgments(observation.record.citations, None, store.get, admit)
        return memory_support(observation, judgments, **options)

    plain = support(observed.record.id, missing_names=names(observed))
    assert plain == {'code_references': {'missing': len(names(observed)), 'since': '2026-10-20T00:01:41Z'}}
    assert validate_result(plain, MemorySupport, label='support') == plain
    combined = support(source.id, missing_names=names(observed, source.id))
    assert (combined['status'], combined['target_id']) == ('gone', target.id)
    assert combined['code_references'] == {'missing': 1, 'since': '2026-10-20T00:01:41Z'}
    assert validate_result(combined, MemorySupport, label='support') == combined
    legacy = support(source.id)
    assert 'code_references' not in legacy and validate_result(legacy, MemorySupport, label='support') == legacy
    unresolved = support(source.id, admit=lambda record: False, missing_names=names(observed, source.id))
    assert unresolved['status'] == 'unresolved' and unresolved['code_references'] == {
        'missing': 1, 'since': '2026-10-20T00:01:41Z'}
    assert validate_result(unresolved, MemorySupport, label='support') == unresolved
    # A quoted source file has no id to name, so only its producer's tests can ask for `target_id`.
    for field in ('edge_id', 'memory_revision', 'tool'):
        malformed = {key: value for key, value in combined.items() if key != field}
        with pytest.raises(ValueError):
            validate_result(malformed, MemorySupport, label='support')
    schema = result_schema(MemorySupport)
    assert schema['$defs']['NamesOnlySupport']['additionalProperties'] is False
