"""File filters distinguish clear and possible evidence without guessing intent."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from itertools import count

import pytest

from daecore.memory.code_references import limits
from daecore.memory.code_references.files import NameFileError, NameFileRead
from daecore.memory.code_references.published_round import NameRound
from daecore.memory.code_references.targets import outside_every_root, root_parts, target_key
from daecore.memory.correction import (
    CorrectionRequest,
    Replacement,
    revert_correction,
    supersede_record,
)
from daecore.memory.records.authorship import MemoryAuthor
from daecore.request_deadline import ReadBudgetExceeded, read_budget
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.name_rounds import name_view, publish_round

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 1, tzinfo=UTC)
ROOTS = {'workspace': '/workspace', 'other': '/other'}


def _scan(store, *, offset=10, files=None, **options):
    """One round that checks the workspace project and finds every name; a written path matches its one file,
    and any other name both same-named files. A path outside the project's root is set aside."""
    capture = store.capture_name_targets()
    roots = root_parts((ROOTS['workspace'],))
    aside = frozenset(target_key(target) for target in capture.targets if outside_every_root(target.reference, roots))

    def matched(target, _workspace):
        if files is not None:
            return files
        if target.reference.value == 'server/config.py':
            return ('/workspace/server/config.py',)
        return ('/workspace/server/config.py', '/workspace/website/config.py')

    def witness(target, workspace):
        return 'server/config.py' if len(matched(target, workspace)) == 1 else None

    return publish_round(store, NOW.timestamp() + offset, True, capture=capture, set_aside=aside, files=matched,
                         witness=witness, **options)


def _view(reader, **options):
    return NameFileRead(reader, workspaces=('workspace',), roots=ROOTS, enabled_roots=ROOTS.values(), consent={},
                        **options)


def test_clear_and_possible_records_are_both_listable_and_can_be_separated(store):
    author = MemoryAuthor(workspace_id='workspace')
    clear = store.remember('Read `server/config.py`.', author=author, now=NOW).record
    possible = store.remember('Read `config.py`.', author=author, now=NOW).record
    other = store.remember('Elsewhere, read `config.py`.', author=MemoryAuthor(workspace_id='other'), now=NOW).record
    unscoped = store.remember('Read `config.py` without a workspace.', now=NOW).record
    _scan(store)
    with store.database.query_snapshot() as reader:
        view = _view(reader).select('server/config.py')
        assert set(view.matching_ids()) == {clear.id, possible.id}
        assert view.files(clear.id) == {'/workspace/server/config.py': 'clear'}
        assert view.files(possible.id) == {'/workspace/server/config.py': 'possible'}
        assert not view.matches(other.id) and not view.matches(unscoped.id)
        assert set(view.select('server/config.py', 'possible').matching_ids()) == {possible.id}
        assert set(view.select('server/config.py', 'clear').matching_ids()) == {clear.id}
        assert view.metadata()['files_unchecked'] == 0


def test_an_imported_memory_is_neither_matched_nor_unchecked(store):
    """Only owned memories' file names are tracked; an import naming the same file is outside the filter."""
    from daecore.memory.records.coordinates import Origin
    from tests._helpers.memory_state import set_exact_record_state
    from tests._helpers.records import make_record

    owned = store.remember('Read `server/config.py`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW).record
    imported = make_record('Read `server/config.py`.', origin=Origin.IMPORTED, origin_subtype='codex',
                           metadata={'_daecore_source_id': 'src_' + '1' * 32})
    set_exact_record_state(store, [imported])
    _scan(store)
    with store.database.query_snapshot() as reader:
        # No consent filter, so the import reaches the read and only its ownership keeps it out.
        view = NameFileRead(reader, workspaces=('workspace',), roots=ROOTS, enabled_roots=ROOTS.values(),
                            consent=None).select('server/config.py')
        assert view.matching_ids() == (owned.id,)
        assert view.metadata()['files_unchecked'] == 0


def test_a_path_no_enabled_project_holds_is_neither_matched_nor_unchecked(store):
    author = MemoryAuthor(workspace_id='workspace')
    clear = store.remember('Read `server/config.py`.', author=author, now=NOW).record
    store.remember('Edit `~/.config/server/config.py`.', author=author, now=NOW)
    _scan(store)
    with store.database.query_snapshot() as reader:
        view = _view(reader).select('server/config.py')
        assert view.matching_ids() == (clear.id,) and view.metadata()['files_unchecked'] == 0


def test_a_bare_name_is_only_possible_even_when_its_workspace_holds_one_such_file(store):
    """The memory may mean a same-named file elsewhere, so one witness does not make it clear."""
    record = store.remember('Read `config.py`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW).record
    _scan(store, files=('/workspace/server/config.py',))
    with store.database.query_snapshot() as reader:
        view = _view(reader)
        assert view.files(record.id) == {'/workspace/server/config.py': 'possible'}
        assert not view.select('server/config.py', 'clear').matching_ids()


def test_one_file_the_check_did_not_prove_is_only_possible(store):
    record = store.remember('Read `server/config.py`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW).record
    path = '/workspace/server/config.py'
    publish_round(store, NOW.timestamp() + 10, True, files=lambda *_: (path,), witness=lambda *_: None)
    with store.database.query_snapshot() as reader:
        assert _view(reader).files(record.id) == {path: 'possible'}


def test_a_name_without_a_result_in_a_project_is_unchecked_there(store):
    """The first check could not look in ``other``, so nothing is known of the file there."""
    store.remember('Read `server/config.py`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW)
    _scan(store, workspaces=('workspace', 'other'), unchecked={'other': 'scan_incomplete'})
    with store.database.query_snapshot() as reader:
        for workspace, waiting in (('workspace', 0), ('other', 1)):
            view = NameFileRead(reader, workspaces=(workspace,), roots=ROOTS, enabled_roots=ROOTS.values(), consent={})
            view.prepare()
            assert view.metadata()['files_unchecked'] == waiting, workspace


def test_a_bare_name_from_another_project_waits_for_a_check_after_an_undo(store):
    """No row of this project speaks for the name, so only the release of its result shows that it is old."""
    record = store.remember('Read `config.py`.', author=MemoryAuthor(workspace_id='other'), now=NOW).record
    _scan(store)
    at = NOW + timedelta(minutes=1)
    correction = supersede_record(store, record.id, CorrectionRequest(
        reason='Retire the instructions.', now=at, expected_revisions=reviewed_revisions(store, record.id),
    ))
    revert_correction(store, correction['correction_id'], now=at + timedelta(seconds=10))
    with store.database.query_snapshot() as reader:
        view = _view(reader)
        assert view.files(record.id) == {} and view.metadata()['files_unchecked'] == 1


def test_the_date_shown_is_that_of_the_oldest_evidence(store):
    """A check that met the file while it was being written keeps the evidence of the one before it, and its date."""
    from dataclasses import replace

    from tests.memory.test_name_coverage import coverage

    store.remember('Read `server/config.py`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW)
    plain = coverage()
    _scan(store, coverage=plain, coverage_hash=plain.digest)
    writing = replace(plain, excluded=(('server/config.py', 'unstable'),))
    publish_round(store, NOW.timestamp() + 3600, False, coverage=writing, coverage_hash=writing.digest)
    with store.database.query_snapshot() as reader:
        view = _view(reader)
        view.prepare()
        assert view.metadata()['files_checked_at'] == '2026-11-01T00:00:11Z'


def test_a_bare_query_lists_its_candidate_paths_instead_of_choosing_one(store):
    store.remember('Read `config.py`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW)
    _scan(store)
    with store.database.query_snapshot() as reader, pytest.raises(NameFileError) as failure:
        _view(reader).select('config.py')
    assert failure.value.code == 'ambiguous_name'
    assert '/workspace/server/config.py' in str(failure.value)
    assert '/workspace/website/config.py' in str(failure.value)


def test_listing_streams_in_the_read_snapshot_and_a_late_exact_alias_beats_every_folded_hit(store):
    author = MemoryAuthor(workspace_id='workspace')
    record = store.remember('Read `config.py`.', author=author, now=NOW).record
    server, website = '/workspace/server/config.py', '/workspace/website/config.py'
    listing = [('A/link/NAME.py', website), *((f'B/{i:04}', website) for i in range(520)),
               ('C/link/name.py', server), ('D/link/Name.py', website)]
    assert _scan(store, aliases={'workspace': listing}).published
    with store.database.query_snapshot() as reader:
        root, rows = NameRound(reader).listing('workspace', 'name.py')
        assert root == '/workspace' and iter(rows) is rows
        assert [tuple(row) for row in rows] == [pair for pair in listing if not pair[0].startswith('B/')]
        view = _view(reader)
        assert view.select('link/name.py').files(record.id) == {server: 'possible'}
        with pytest.raises(NameFileError) as error:
            view.select('link/NamE.py')
        assert error.value.code == 'ambiguous_name'


@pytest.mark.parametrize(('asked', 'listed'), [
    ('ÄRGER.md', 'link/ärger.md'), ('link/Ärger.md', 'link/ärger.md'),
    # The Kelvin sign is not an ASCII letter, and its lower case is one.
    ('kelvin.md', 'link/\u212aelvin.md'), ('\u212aelvin.md', 'link/Kelvin.md'),
])
def test_a_listed_name_is_found_in_any_case_whatever_its_letters(store, asked, listed):
    """The database chooses the listed files by name, and it folds the case of ASCII letters alone."""
    record = store.remember('Read `config.py`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW).record
    server = '/workspace/server/config.py'
    assert _scan(store, aliases={'workspace': [('a/other.md', '/workspace/other.md'), (listed, server)]}).published
    with store.database.query_snapshot() as reader:
        assert _view(reader).select(asked).files(record.id) == {server: 'possible'}


def test_logical_aliases_keep_the_last_normalized_key_before_filtering_physical_files(store):
    record = store.remember('Read `config.py`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW).record
    server, website = '/workspace/server/config.py', '/workspace/website/config.py'
    listing = [('a/../link.py', website), ('link.py', server),
               ('b/../other.py', server), ('other.py', '/workspace/unreferenced.py')]
    assert _scan(store, aliases={'workspace': listing}).published
    with store.database.query_snapshot() as reader:
        view = _view(reader)
        assert view.select('link.py').files(record.id) == {server: 'possible'}
        assert not view.select('other.py').matching_ids()


def test_deadline_during_a_listing_cannot_return_a_partial_match(store, monkeypatch):
    record = store.remember('Read `config.py`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW).record
    listed = [(f'{i:04}/alias.py', '/workspace/server/config.py') for i in range(300)]
    listed.append(('last/alias.py', '/workspace/website/config.py'))
    assert _scan(store, aliases={'workspace': listed}).published
    with store.database.query_snapshot() as reader:
        view = _view(reader)
        view.prepare()
        listing, streams = view.round.listing, []

        def track_listing(workspace, file_name):
            root, pairs = listing(workspace, file_name)
            streams.append(pairs)
            return root, pairs

        monkeypatch.setattr(view.round, 'listing', track_listing)
        with read_budget(clock=count().__next__, within=12), pytest.raises(ReadBudgetExceeded):
            view.select('alias.py')
        assert len(streams) == 1 and next(streams[0], None) is None
        with pytest.raises(NameFileError) as error:
            view.select('alias.py')
        assert error.value.code == 'ambiguous_name'
        assert view.select('last/alias.py').files(record.id) == {'/workspace/website/config.py': 'possible'}


def test_a_linked_spelling_finds_the_file_through_the_published_file_listing(store):
    """A path written through a linked folder reaches the physical file a check matched, by the logical names the
    project's check listed, and still does while later checks cannot check the project, as its matches carry.
    Before any check listed the project's files, such a spelling is refused, not unmatched."""
    record = store.remember('Read `server/config.py`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW).record
    _scan(store, unchecked={'workspace': 'scan_incomplete'})
    with store.database.query_snapshot() as reader, pytest.raises(NameFileError) as failure:
        _view(reader).select('linked/config.py')
    assert failure.value.code == 'file_checks_unavailable'
    listed = tuple((logical, '/workspace/server/config.py') for logical in ('server/config.py', 'linked/config.py'))
    _scan(store, offset=20, aliases={'workspace': listed})
    with store.database.query_snapshot() as reader:
        assert _view(reader).select('linked/config.py').matching_ids() == (record.id,)
    _scan(store, offset=30, unchecked={'workspace': 'scan_incomplete'})
    with store.database.query_snapshot() as reader:
        assert _view(reader).select('linked/config.py').matching_ids() == (record.id,)


def test_a_linked_spelling_is_read_under_the_root_its_listing_used(store):
    """A project registered again at another root reads the published listing under the root that check used,
    until a check lists it again."""
    record = store.remember('Read `server/config.py`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW).record
    listed = (('linked/config.py', '/workspace/server/config.py'), ('server/config.py', '/workspace/server/config.py'))
    _scan(store, aliases={'workspace': listed})
    with store.database.query_snapshot() as reader:
        moved = NameFileRead(reader, workspaces=('workspace',), roots={'workspace': '/elsewhere'},
                             enabled_roots=('/elsewhere',), consent={})
        assert moved.select('/workspace/linked/config.py').matching_ids() == (record.id,)


def test_a_new_assertion_is_unchecked_until_it_gets_its_own_observation(store):
    author = MemoryAuthor(workspace_id='workspace')
    record = store.remember('Read `server/config.py`.', author=author, now=NOW).record
    _scan(store)
    store.remember(record.content, author=author, now=NOW + timedelta(minutes=1))
    with store.database.query_snapshot() as reader:
        view = _view(reader)
        assert view.files(record.id) == {}
        assert view.metadata()['files_unchecked'] == 1
        assert view.metadata()['files_checked_at'] == '2026-11-01T00:00:11Z'


@pytest.mark.parametrize('scanned', (10, 30 * 86400), ids=('before-the-undo', 'dated-after-the-undo'))
def test_undo_waits_for_a_fresh_check_before_restoring_file_evidence(store, scanned):
    """An undo brings back the earlier text, but only a check that captured it after the undo counts for it,
    even one whose scans a clock set back dates after the undo."""
    author = MemoryAuthor(workspace_id='workspace')
    winner = store.remember('Read `server/config.py`.', author=author, now=NOW).record
    loser = store.remember('Use the old configuration.', now=NOW).record
    _scan(store, offset=scanned)
    at = NOW + timedelta(minutes=1)
    correction = supersede_record(store, loser.id, CorrectionRequest(
        reason='Use the existing instructions.', now=at,
        expected_revisions=reviewed_revisions(store, loser.id, winner=winner),
    ), replacement=Replacement(winner))
    with store.database.query_snapshot() as reader:
        assert _view(reader).files(winner.id) == {}
        assert _view(reader).metadata()['files_unchecked'] == 1
    revert_correction(store, correction['correction_id'], now=at + timedelta(seconds=10))
    with store.database.query_snapshot() as reader:
        assert _view(reader).files(winner.id) == {}
        assert _view(reader).metadata()['files_unchecked'] == 1
    # A check that could not check the project republishes its matches: no evidence for the restored text.
    _scan(store, offset=scanned + 100, unchecked={'workspace': 'scan_incomplete'})
    with store.database.query_snapshot() as reader:
        assert _view(reader).files(winner.id) == {}
        assert _view(reader).metadata()['files_unchecked'] == 1
    _scan(store, offset=scanned + 200)
    with store.database.query_snapshot() as reader:
        assert _view(reader).files(winner.id) == {'/workspace/server/config.py': 'clear'}
        assert _view(reader).metadata()['files_unchecked'] == 0


@pytest.mark.parametrize('blocked', ('left-and-came-back', 'file-being-written'))
def test_files_found_before_an_undo_wait_for_a_check_of_the_restored_text(store, blocked):
    """Files a check matched before an undo stay hidden from the restored text while its project's evidence is
    still that check's: the project left and came back without a check, or a file being written blocked it."""
    from dataclasses import replace

    from tests.memory.test_name_coverage import coverage

    record = store.remember('Read `server/config.py`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW).record
    plain = coverage()
    _scan(store, coverage=plain, coverage_hash=plain.digest)
    at = NOW + timedelta(minutes=1)
    correction = supersede_record(store, record.id, CorrectionRequest(
        reason='Retire the instructions.', now=at, expected_revisions=reviewed_revisions(store, record.id),
    ))
    revert_correction(store, correction['correction_id'], now=at + timedelta(seconds=10))
    if blocked == 'left-and-came-back':
        publish_round(store, at.timestamp() + 20, False, workspaces=('other',))
        publish_round(store, at.timestamp() + 30, False, workspaces=('workspace', 'other'),
                      unchecked={'workspace': 'scan_incomplete'})
    else:
        writing = replace(plain, excluded=(('server/config.py', 'unstable'),))
        report = publish_round(store, at.timestamp() + 20, False, coverage=writing, coverage_hash=writing.digest)
        assert report.counts['workspace']['unstable'] == 1
    with store.database.query_snapshot() as reader:
        view = _view(reader)
        assert view.files(record.id) == {}
        assert view.metadata()['files_unchecked'] == 1


def test_a_path_no_project_can_hold_stays_set_aside_after_an_undo(store):
    """A spelling outside every project's root was set aside by the published check, so an undo leaves it neither
    awaiting a check nor unchecked: no check could look for it."""
    record = store.remember('Edit `~/.config/server/config.py`.', author=MemoryAuthor(workspace_id='workspace'),
                            now=NOW).record
    _scan(store)
    at = NOW + timedelta(minutes=1)
    correction = supersede_record(store, record.id, CorrectionRequest(
        reason='Retire the instructions.', now=at, expected_revisions=reviewed_revisions(store, record.id),
    ))
    revert_correction(store, correction['correction_id'], now=at + timedelta(seconds=10))
    found = name_view(store, workspaces=('workspace',)).assess(store.get(record.id), exhaustive=True)
    assert found.awaiting_check == 0
    with store.database.query_snapshot() as reader:
        assert _view(reader).metadata()['files_unchecked'] == 0


def test_a_path_no_project_can_hold_is_not_unchecked_before_any_check_captures_it(store):
    """A text saved after the published check awaits the next one, but a path outside every project's root is not
    a file any check looks for, so it never counts as unchecked."""
    _scan(store)
    store.remember('Edit `~/.config/server/config.py`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW)
    with store.database.query_snapshot() as reader:
        assert _view(reader).metadata()['files_unchecked'] == 0


def test_a_path_only_a_disabled_project_holds_is_not_unchecked_either(store):
    """A path inside a registered but disabled project's root is set aside by the next check, as health counts
    it, so a filter over an enabled project does not count it as unchecked."""
    from daecore.file_read import lexical_path

    _scan(store)
    # Spelled as checks spell a file under that root, so only the root's being disabled sets it aside.
    inside_other = lexical_path(ROOTS['other']).as_posix() + '/src/a.py'
    store.remember(f'Edit `{inside_other}`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW)
    with store.database.query_snapshot() as reader:
        view = NameFileRead(reader, workspaces=('workspace',), roots=ROOTS, enabled_roots=(ROOTS['workspace'],),
                            consent={})
        assert view.metadata()['files_unchecked'] == 0


def test_a_check_that_listed_no_files_is_carried_as_an_empty_listing(store):
    """A project whose check listed no files has an empty listing, carried while later rounds cannot check it:
    a linked spelling then matches nothing instead of being refused as never listed."""
    store.remember('Read `server/config.py`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW)
    for offset in (10, 20, 30):
        _scan(store, offset=offset, **({} if offset == 10 else {'unchecked': {'workspace': 'scan_incomplete'}}))
        with store.database.query_snapshot() as reader:
            assert _view(reader).select('linked/config.py').matching_ids() == ()


def test_clear_occurrence_wins_when_the_same_record_also_names_the_file_ambiguously(store):
    record = store.remember('Compare `server/config.py` with `config.py`.',
                            author=MemoryAuthor(workspace_id='workspace'), now=NOW).record
    _scan(store)
    with store.database.query_snapshot() as reader:
        assert _view(reader).files(record.id) == {
            '/workspace/server/config.py': 'clear', '/workspace/website/config.py': 'possible',
        }


def test_unselected_unscanned_workspace_does_not_refuse_a_ready_selection(store):
    _scan(store)
    with store.database.query_snapshot() as reader:
        assert _view(reader).metadata()['files_unchecked'] == 0
        with pytest.raises(NameFileError) as failure:
            NameFileRead(reader, workspaces=('workspace', 'other'), roots=ROOTS, enabled_roots=ROOTS.values(), consent={})
        assert failure.value.code == 'file_checks_unavailable'


def test_a_round_stopped_partway_cannot_hide_an_unchecked_file_later_in_the_body(store, monkeypatch):
    _scan(store)
    record = store.remember('Call `aaa_function` before reading `z/file.py`.', now=NOW).record
    monkeypatch.setattr(limits, 'ROUND_BATCH_ROWS', 1)
    monkeypatch.setattr(limits, 'ROUND_BATCH_PAUSE_SECONDS', 0)
    checks = iter([False] * 4 + [True])
    with pytest.raises(InterruptedError):
        _scan(store, offset=20, cancelled=lambda: next(checks))
    with store.database.query_snapshot() as reader:
        view = _view(reader)
        assert view.files(record.id) == {}
        assert view.metadata()['files_unchecked'] == 1
