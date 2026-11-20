"""Public-read predicates join current scan proofs to real canonical history."""
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.annotation_writes import annotate_record
from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.name_state import (
    ABSENCE_SECONDS,
    NameObservation,
    outside_every_root,
    root_parts,
)
from daecore.memory.name_support import (
    NameSupportRead,
    names_count,
    names_details,
)
from daecore.storage.index import chunk_projection, connections
from daecore.storage.index.name_inventory import InventoryWriter
from daecore.workspace.filesystem import root_identity
from daecore.workspace.registry import Registry, WorkspaceEntry
from tests._helpers.memory_revisions import reviewed_revisions
from tests.memory.test_name_history import NOW

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority')
KEY = b'n' * 32


@pytest.fixture
def observed(store, tmp_path):
    path = tmp_path / 'names.db'
    entries = []
    for label in ('Left', 'Right'):
        root = tmp_path / label
        root.mkdir()
        entries.append(WorkspaceEntry(workspace_id=f'ws-{label.lower()}', display_name=label,
                       root_path=str(root), root_identity=root_identity(root)))
    record = store.remember('Use `old.py` and `OldAPI`.', now=NOW).record
    with closing(connections.open_db(path, encryption_key=KEY)) as index:
        chunk_projection.init_schema(index, embed_dim=4)
        yield SimpleNamespace(store=store, index=index, path=path, registry=Registry(tuple(entries)), record=record,
                              policies={entry.workspace_id: 'policy' for entry in entries})


def round_(state, at, present, *, publish=True, provenance='scan'):
    """One round as the daemon runs it: each enabled workspace's scan checks every name a check could find."""
    enabled = [entry for entry in state.registry.workspaces if not entry.disabled]
    roots = root_parts(entry.root_path for entry in enabled)
    scans = {}
    for entry in enabled:
        writer = InventoryWriter(state.index, entry.workspace_id, started_at=at, boot_id='boot',
                                 policy_hash='policy', root_identity=entry.root_identity)
        scans[entry.workspace_id] = writer.finish(finished_at=at + 1, coverage_hash='a' * 64,
                                                   error=None, files_read=0)
    if publish:
        capture = state.store.capture_name_targets()
        observations = {target: tuple(NameObservation(key, scan.scan_id, scan.boot_id, scan.started_at,
            scan.finished_at, scan.coverage_hash, present[key] if isinstance(present, dict) else present,
            provenance=provenance) for key, scan in scans.items())
            for target in capture.targets if not outside_every_root(target.reference, roots)}
        state.store.commit_name_observations(capture, observations)
    return scans


def check_names(state, at, present):
    """One round in which every scan found exactly the names in ``present``."""
    scans = round_(state, at, True, publish=False)
    capture = state.store.capture_name_targets()
    state.store.commit_name_observations(capture, {target: tuple(NameObservation(
        key, scan.scan_id, scan.boot_id, scan.started_at, scan.finished_at, scan.coverage_hash,
        target.reference.value in present) for key, scan in scans.items()) for target in capture.targets})


def seed(state, *, present=True):
    round_(state, NOW.timestamp() + 1, present)
    round_(state, NOW.timestamp() + 100, False)
    return round_(state, NOW.timestamp() + 101 + ABSENCE_SECONDS, False)


def _view(state, read, *, registry=None, policies=None, boot='boot', index=True):
    with closing(connections.open_db_readonly(state.path, encryption_key=KEY, allow_wal=True,
                 metadata_only=True)) as connection, state.store.database.query_snapshot() as reader:
        connection.execute('BEGIN')
        try:
            return read(reader, NameSupportRead(reader, connection if index else None,
                        registry=state.registry if registry is None else registry,
                        policy_hashes=state.policies if policies is None else policies, boot_id=boot))
        finally:
            connection.rollback()


def names(state, record_id=None, **options):
    return _view(state, lambda reader, view: view.missing(reader.get_record(record_id or state.record.id)), **options)


def counts(state, **options):
    return _view(state, lambda reader, view: view.counts((reader.get_record(state.record.id),)), **options)


def states(flagged=0, recently_missing=0, awaiting=0, inconclusive=0, not_tracked=0):
    return {'flagged_memories': flagged, 'recently_missing': recently_missing, 'awaiting_check': awaiting,
            'inconclusive': inconclusive,
            'not_tracked': not_tracked}


def test_distinct_names_group_the_workspaces_that_actually_held_them(observed):
    seed(observed)
    result = names(observed)
    assert [item.name for item in result] == ['OldAPI', 'old.py']
    assert [[item.workspace for item in name.workspaces] for name in result] == [['Left', 'Right']] * 2
    assert all(item.history.missing_since == NOW.timestamp() + 101
               for name in result for item in name.workspaces)


@pytest.mark.parametrize('change', ['boot', 'no_boot', 'policy', 'root', 'unproved_root', 'missing',
                                    'disabled', 'removed', 'no_index', 'partial', 'newer_scan'])
def test_unknown_or_obsolete_coverage_cannot_reuse_a_flag(observed, change):
    seed(observed)
    assert names(observed)
    options = {}
    if change in {'boot', 'no_boot'}:
        options['boot'] = 'another-boot' if change == 'boot' else None
    elif change == 'policy':
        options['policies'] = {'ws-left': 'changed', 'ws-right': 'policy'}
    elif change in {'root', 'unproved_root', 'missing', 'disabled'}:
        updates = {'root_identity': observed.registry.workspaces[1].root_identity if change == 'root' else ''} if 'root' in change else (
            {'availability': 'missing'} if change == 'missing' else {'disabled': True})
        options['registry'] = Registry(tuple(replace(entry, **updates) for entry in observed.registry.workspaces))
    elif change == 'removed':
        options['registry'] = Registry()
    elif change == 'no_index':
        options['index'] = False
    elif change == 'partial':
        entry = observed.registry.workspaces[0]
        InventoryWriter(observed.index, entry.workspace_id, started_at=NOW.timestamp() + 200 + ABSENCE_SECONDS,
                        boot_id='boot', policy_hash='policy', root_identity=entry.root_identity)
    else:
        round_(observed, NOW.timestamp() + 200 + ABSENCE_SECONDS, False, publish=False)
    assert names(observed, **options) == ()


def test_presence_anywhere_clears_flags_without_changing_query_revision(observed):
    seed(observed)
    assert names(observed)
    revision = observed.store.database.query_revision()
    round_(observed, NOW.timestamp() + 200 + ABSENCE_SECONDS, {'ws-left': False, 'ws-right': True})
    assert observed.store.database.query_revision() == revision
    assert names(observed) == ()


def test_unseen_and_removed_workspaces_do_not_supply_missing_names(observed):
    seed(observed, present={'ws-left': True, 'ws-right': False})
    assert all([item.workspace for item in name.workspaces] == ['Left'] for name in names(observed))
    assert names(observed, registry=Registry((observed.registry.workspaces[1],))) == ()
    # Only the removed workspace ever held them: the remaining one does not track them.
    assert counts(observed, registry=Registry((observed.registry.workspaces[1],))) == states(not_tracked=2)


def acknowledge(state, missing):
    from daecore.memory.name_state import NameReview, assertion_basis, current_targets
    from daecore.memory.name_support import latest_sighting

    record = state.store.get(state.record.id)
    events = state.store.database.subject_events_for_record(record.id)
    basis = assertion_basis(record, events, state.store.database.undone_effects_for_record(record.id))
    keys = {target.reference.value: target.key for target in current_targets(record, basis)}
    state.store.database.change_name_reviews(
        record.id, memory_revision=state.store.observe(record.id).memory_revision,
        assertion_id=basis.identity,
        entries={keys[name.name]: NameReview(latest_sighting(name), 'A dated report.', 3.0, None, None)
                 for name in missing})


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
    held = state.store.name_histories((record.id,))
    without = SimpleNamespace(**{**vars(state), 'registry': Registry((replace(left, disabled=True), right))})
    round_(without, NOW.timestamp() + 200 + ABSENCE_SECONDS, False)
    # The right project also held it, so only setting the path aside keeps it out of every count.
    assert counts(without) == states() and names(without) == ()
    assert state.store.name_histories((record.id,)) == held
    round_(state, NOW.timestamp() + 300 + ABSENCE_SECONDS, False)
    assert counts(state) == states(flagged=1)
    acknowledge(state, names(state))
    kept = state.store.database.name_reviews((record.id,))
    round_(without, NOW.timestamp() + 400 + ABSENCE_SECONDS, False)
    assert counts(without) == states()
    round_(state, NOW.timestamp() + 500 + ABSENCE_SECONDS, False)
    assert counts(state) == states() and names(state) == () and state.store.database.name_reviews((record.id,)) == kept


def test_the_queue_lists_the_most_recent_disappearance_first_by_the_date_listings_show(observed):
    """A memory's place in the review queue is the date its count shows: when the last of its names went."""
    earlier = observed.store.remember('Use `old_a.py`.', now=NOW).record
    later = observed.store.remember('Use `old_b.py`.', now=NOW).record
    check_names(observed, NOW.timestamp() + 1, {'old.py', 'OldAPI', 'old_a.py', 'old_b.py'})
    check_names(observed, NOW.timestamp() + 100, {'old_b.py'})
    check_names(observed, NOW.timestamp() + 200, set())
    check_names(observed, NOW.timestamp() + 201 + ABSENCE_SECONDS, set())
    queue = _view(observed, lambda reader, view: view.queue())
    assert [(memory.id, memory.missing_at) for memory in queue.flagged] == [
        (later.id, NOW.timestamp() + 201),
        *sorted((record.id, NOW.timestamp() + 101) for record in (earlier, observed.record))]
    shown = _view(observed, lambda reader, view: names_count(view.missing(reader.get_record(later.id))))
    assert shown == {'missing': 1, 'since': '2026-10-20T00:03:21Z'}


def test_names_await_a_check_until_its_round_finishes_and_then_are_inconclusive(observed):
    """Between a scan's end and its round's last write, that scan has concluded nothing, so each name awaits it.
    Once the round finishes, a name it left as it was is one the last check was inconclusive for."""
    from daecore.memory.name_state import FinishedNameScan

    def commit(scans, present):
        capture = observed.store.capture_name_targets()
        observed.store.commit_name_observations(capture, {target: tuple(NameObservation(
            key, scan.scan_id, scan.boot_id, scan.started_at, scan.finished_at, scan.coverage_hash, present)
            for key, scan in scans.items()) for target in capture.targets},
            completed=tuple(FinishedNameScan(key, scan.scan_id, scan.finished_at) for key, scan in scans.items()))

    commit(round_(observed, NOW.timestamp() + 1, True, publish=False), True)
    assert counts(observed) == states()
    scans = round_(observed, NOW.timestamp() + 100, True, publish=False)
    assert counts(observed) == states(awaiting=2)
    # The round finishes without concluding about either name, as when a file being saved could hold them.
    commit(scans, None)
    assert counts(observed) == states(inconclusive=2)


def test_a_count_is_dated_by_its_latest_disappearance_and_inspect_dates_each_name(observed):
    record = observed.store.remember('Use `old_a.py` and `old_b.py`.', now=NOW).record
    check_names(observed, NOW.timestamp() + 1, {'old_a.py', 'old_b.py'})
    check_names(observed, NOW.timestamp() + 100, {'old_b.py'})
    check_names(observed, NOW.timestamp() + 200, set())
    check_names(observed, NOW.timestamp() + 201 + ABSENCE_SECONDS, set())
    gone = names(observed, record.id)
    assert names_count(gone) == {'missing': 2, 'since': '2026-10-20T00:03:21Z'}
    assert [(item['reference'], item['since']) for item in names_details(gone)['items']] == [
        ('old_a.py', '2026-10-20T00:01:41Z'), ('old_b.py', '2026-10-20T00:03:21Z')]


def test_a_name_whose_first_check_a_file_being_written_blocked_is_inconclusive(observed):
    """A file being written during the memory's first check could hold its code name, so that check concluded
    nothing about it and wrote no history for it. Once the round finishes, the name says the check was
    inconclusive for it, not that it still awaits one; the file name, which no such file could hold, was concluded."""
    from daecore.memory.name_state import FinishedNameScan
    from tests.memory.test_name_coverage import coverage

    scope = replace(coverage(), excluded=(('src/tool.py', 'unstable'),))
    scans = {}
    for entry in observed.registry.workspaces:
        writer = InventoryWriter(observed.index, entry.workspace_id, started_at=NOW.timestamp() + 1, boot_id='boot',
                                 policy_hash='policy', root_identity=entry.root_identity)
        scans[entry.workspace_id] = writer.finish(finished_at=NOW.timestamp() + 2, coverage_hash=scope.digest,
                                                  error=None, files_read=0, coverage=scope)
    capture = observed.store.capture_name_targets()
    observed.store.commit_name_observations(capture, {target: tuple(NameObservation(
        key, scan.scan_id, scan.boot_id, scan.started_at, scan.finished_at, scan.coverage_hash, False,
        coverage=scan.coverage) for key, scan in scans.items()) for target in capture.targets},
        completed=tuple(FinishedNameScan(key, scan.scan_id, scan.finished_at) for key, scan in scans.items()))
    assert not any(target.reference.value == 'OldAPI' for key in observed.store.name_histories((observed.record.id,))
                   for target in observed.store.database.name_targets() if target.key == key[2])
    assert counts(observed) == states(inconclusive=1, not_tracked=1)


def test_a_view_reads_the_round_markers_once(observed, monkeypatch):
    seed(observed)
    reads = []

    def read(reader, view):
        real = type(reader).name_observation_markers
        monkeypatch.setattr(type(reader), 'name_observation_markers',
                            lambda self, keys: reads.append(keys) or real(self, keys))
        record = reader.get_record(observed.record.id)
        view.queue_state()
        view.counts((record,))
        view.queue_state()

    _view(observed, read)
    assert len(reads) == 1


def test_an_acknowledged_disappearance_survives_removing_the_workspace_that_saw_it_last(observed):
    left, _right = observed.registry.workspaces
    round_(observed, NOW.timestamp() + 1, True)
    round_(observed, NOW.timestamp() + 50, {'ws-left': False, 'ws-right': True})
    round_(observed, NOW.timestamp() + 100, False)
    round_(observed, NOW.timestamp() + 101 + ABSENCE_SECONDS, False)
    acknowledge(observed, names(observed))
    assert names(observed) == () and counts(observed) == states()
    # Only another sighting starts a new disappearance; a registry change is not one.
    alone = Registry((left,))
    assert names(observed, registry=alone) == () and counts(observed, registry=alone) == states()


def test_an_acknowledged_disappearance_stays_acknowledged_when_a_workspace_is_added(observed):
    left, _right = observed.registry.workspaces
    alone = SimpleNamespace(**{**vars(observed), 'registry': Registry((left,))})
    round_(alone, NOW.timestamp() + 1, True)
    round_(alone, NOW.timestamp() + 100, False)
    round_(alone, NOW.timestamp() + 101 + ABSENCE_SECONDS, False)
    acknowledge(alone, names(alone))
    # The new workspace starts its own absence now, but the disappearance is the same one.
    round_(observed, NOW.timestamp() + 200 + ABSENCE_SECONDS, False)
    assert counts(observed) == states()


def test_an_acknowledged_disappearance_stays_out_of_every_count_while_a_workspace_awaits_a_check(observed):
    left, _right = observed.registry.workspaces
    alone = SimpleNamespace(**{**vars(observed), 'registry': Registry((left,))})
    round_(alone, NOW.timestamp() + 1, True)
    round_(alone, NOW.timestamp() + 100, False)
    round_(alone, NOW.timestamp() + 101 + ABSENCE_SECONDS, False)
    acknowledge(alone, names(alone))
    # The other workspace is registered but has no scan yet; nothing has seen the names since.
    assert counts(observed) == states()


@pytest.mark.parametrize('lost_first', (False, True), ids=('left-holding', 'lost-then-left'))
def test_a_project_removed_while_it_held_a_name_stops_tracking_it(observed, lost_first):
    """Removing the project where a name was last present creates no disappearance; one seen to go still counts."""
    left, _right = observed.registry.workspaces
    round_(observed, NOW.timestamp() + 1, True)
    round_(observed, NOW.timestamp() + 100, False)
    # This hour the left workspace cannot be checked while the right one sees the names.
    seen = NOW.timestamp() + 150 + ABSENCE_SECONDS

    def right_only(at, present):
        scan = round_(observed, at, present, publish=False)['ws-right']
        capture = observed.store.capture_name_targets()
        observed.store.commit_name_observations(capture, {target: (NameObservation(
            'ws-right', scan.scan_id, scan.boot_id, scan.started_at, scan.finished_at, scan.coverage_hash, present),)
            for target in capture.targets})

    right_only(seen, True)
    if lost_first:
        right_only(seen + 50, False)
    # Then the right workspace leaves, and the left one finds the names still missing.
    alone = Registry((left,))
    round_(SimpleNamespace(**{**vars(observed), 'registry': alone}), seen + 100, False)
    assert names(observed, registry=alone) == ()
    assert counts(observed, registry=alone) == (states(recently_missing=2) if lost_first else states(not_tracked=2))


def test_a_check_stopped_partway_counts_the_names_it_never_reached_as_awaiting_one(observed, monkeypatch):
    from daecore.memory import name_state

    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 1)
    monkeypatch.setattr(name_state, 'ROUND_BATCH_PAUSE_SECONDS', 0)
    scans = round_(observed, NOW.timestamp() + 1, True, publish=False)
    capture = observed.store.capture_name_targets()
    observations = {target: tuple(NameObservation(key, scan.scan_id, scan.boot_id, scan.started_at, scan.finished_at,
                                                  scan.coverage_hash, True) for key, scan in scans.items())
                    for target in capture.targets}
    checks = iter([False, True])
    with pytest.raises(InterruptedError):
        observed.store.commit_name_observations(capture, observations, cancelled=lambda: next(checks))
    # One name was stored and seen; the other was never reached, so it awaits a check.
    assert counts(observed) == states(awaiting=1)


def test_each_recently_missing_name_says_when_its_day_began(observed):
    """The operator can see each countdown: the name, its memory, and when the day started."""
    round_(observed, NOW.timestamp() + 1, True)
    round_(observed, NOW.timestamp() + 100, False)
    recent = []
    totals = _view(observed, lambda reader, view: view.counts((reader.get_record(observed.record.id),), recent=recent))
    assert totals == states(recently_missing=2)
    # The absence began when the check at +100 finished, after the last sighting.
    assert sorted(recent) == sorted((observed.record.id, name, NOW.timestamp() + 101) for name in ('OldAPI', 'old.py'))


def test_each_name_is_counted_in_exactly_one_state(observed):
    """Health counts a memory's names as they stand now, and only a day-old disappearance flags it."""
    left = observed.registry.workspaces[0]
    round_(observed, NOW.timestamp() + 1, True)
    assert counts(observed) == states()
    round_(observed, NOW.timestamp() + 100, False)
    assert counts(observed) == states(recently_missing=2)
    round_(observed, NOW.timestamp() + 101 + ABSENCE_SECONDS, False)
    assert counts(observed) == states(flagged=1)
    # A workspace whose check is running concludes nothing, so nothing can be gone everywhere.
    InventoryWriter(observed.index, left.workspace_id, started_at=NOW.timestamp() + 200 + ABSENCE_SECONDS,
                    boot_id='boot', policy_hash='policy', root_identity=left.root_identity)
    assert counts(observed) == states(awaiting=2)
    assert names(observed) == ()


def test_one_workspace_without_a_current_scan_hides_nothing_another_one_holds(observed):
    left, right = observed.registry.workspaces
    round_(observed, NOW.timestamp() + 1, {'ws-left': True, 'ws-right': False})
    InventoryWriter(observed.index, right.workspace_id, started_at=NOW.timestamp() + 200,
                    boot_id='boot', policy_hash='policy', root_identity=right.root_identity)
    assert counts(observed) == states()
    InventoryWriter(observed.index, left.workspace_id, started_at=NOW.timestamp() + 200,
                    boot_id='boot', policy_hash='policy', root_identity=left.root_identity)
    assert counts(observed) == states(awaiting=2)
    assert counts(observed, index=False) == states(awaiting=2)
    # With no workspace registered, no name can ever be checked.
    assert counts(observed, registry=Registry()) == states(not_tracked=2)


@pytest.mark.parametrize('payload', ['[]', '["root","recipe",true,[],[["",[]]],[]]'])
def test_malformed_derived_coverage_cannot_break_memory_reads(observed, payload):
    seed(observed)
    assert names(observed)
    with observed.index:
        observed.index.execute('UPDATE name_scans SET coverage=?', (payload,))
    assert names(observed) == ()


def test_a_memory_without_post_assertion_presence_remains_unflagged(observed):
    round_(observed, NOW.timestamp() + 1, True)
    new = observed.store.remember('Use `never.py`.', now=NOW + timedelta(seconds=50)).record
    round_(observed, NOW.timestamp() + 100, False)
    round_(observed, NOW.timestamp() + 101 + ABSENCE_SECONDS, False)
    assert names(observed) and names(observed, new.id) == ()


def test_notes_keep_history_correction_clears_it_and_undo_requires_a_fresh_scan(observed):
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
    assert names(observed) == ()
    round_(observed, at.timestamp() + 3, False)
    assert names(observed)


def test_git_history_alone_cannot_claim_a_current_live_scan(observed):
    seed(observed)
    round_(observed, NOW.timestamp() + 200 + ABSENCE_SECONDS, False, provenance='git')
    assert names(observed) == ()
    round_(observed, NOW.timestamp() + 300 + ABSENCE_SECONDS, False)
    assert names(observed)


@pytest.mark.parametrize('text', ['short_name', '界' * 2000, 'a' + '\u0301' * 2000, '\\"\n\t' * 2000])
def test_a_listing_counts_names_and_the_details_keep_each_one_exactly(observed, text):
    from daecore.memory.name_support import NamesCount
    from daecore.server.reply_contracts import validate_result

    seed(observed)
    sample = names(observed)[0]
    missing = tuple(replace(sample, name=text + str(number), workspaces=tuple(
        replace(sample.workspaces[0], workspace=text + str(workspace),
                history=replace(sample.workspaces[0].history, moved_to=text + '/moved.py'))
        for workspace in range(10))) for number in range(12))
    complete = names_details(missing)
    count = names_count(missing)
    # A listing carries only the count, however long or many the names are.
    # The count's date is the latest disappearance among the names: seed()'s first absent round, 101 seconds in.
    assert count == {'missing': 12, 'since': '2026-10-20T00:01:41Z'}
    assert validate_result(count, NamesCount, label='code_references') == count
    assert names_count(()) is None
    assert all(workspace['missing_since'] == '2026-10-20T00:01:41Z' and workspace['missing_basis'] == 'scan'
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
    assert combined['status'] == 'gone' and combined['code_references'] == {'missing': 1,
                                                                            'since': '2026-10-20T00:01:41Z'}
    assert validate_result(combined, MemorySupport, label='support') == combined
    legacy = support(source.id)
    assert 'code_references' not in legacy and validate_result(legacy, MemorySupport, label='support') == legacy
    unresolved = support(source.id, admit=lambda record: False, missing_names=names(observed, source.id))
    assert unresolved['status'] == 'unresolved' and unresolved['code_references'] == {
        'missing': 1, 'since': '2026-10-20T00:01:41Z'}
    assert validate_result(unresolved, MemorySupport, label='support') == unresolved
    for field in ('edge_id', 'memory_revision', 'target_id', 'tool'):
        malformed = {key: value for key, value in combined.items() if key != field}
        with pytest.raises(ValueError):
            validate_result(malformed, MemorySupport, label='support')
    schema = result_schema(MemorySupport)
    assert schema['$defs']['NamesOnlySupport']['additionalProperties'] is False
