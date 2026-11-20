"""File filters distinguish clear and possible evidence without guessing intent."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory import name_state
from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.name_files import NameFileError, NameFileRead
from daecore.memory.name_state import FinishedNameScan, NameObservation, root_parts
from daecore.memory.records.authorship import MemoryAuthor
from tests._helpers.memory_revisions import reviewed_revisions

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 1, tzinfo=UTC)
ROOTS = {'workspace': '/workspace', 'other': '/other'}
TRACKED = root_parts(ROOTS.values())


def _scan(store):
    capture = store.capture_name_targets()
    at = NOW.timestamp() + 10
    observations = {}
    for target in capture.targets:
        paths = ('/workspace/server/config.py',) if target.reference.value == 'server/config.py' else (
            '/workspace/server/config.py', '/workspace/website/config.py')
        observations[target] = (NameObservation('workspace', 'scan', 'boot', at, at + 1, 'a' * 64, True,
                                               witness_path='server/config.py' if len(paths) == 1 else None, file_paths=paths),)
    store.commit_name_observations(capture, observations, completed=(FinishedNameScan('workspace', 'scan', at + 1),))


def _view(reader, **options):
    return NameFileRead(reader, workspaces=('workspace',), roots=ROOTS, tracked_roots=TRACKED, consent={}, **options)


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
        view = NameFileRead(reader, workspaces=('workspace',), roots=ROOTS, tracked_roots=TRACKED,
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
    capture = store.capture_name_targets()
    at = NOW.timestamp() + 10
    witnessed = NameObservation('workspace', 'scan', 'boot', at, at + 1, 'a' * 64, True,
                                witness_path='server/config.py', file_paths=('/workspace/server/config.py',))
    store.commit_name_observations(capture, {target: (witnessed,) for target in capture.targets},
                                   completed=(FinishedNameScan('workspace', 'scan', at + 1),))
    with store.database.query_snapshot() as reader:
        view = _view(reader)
        assert view.files(record.id) == {'/workspace/server/config.py': 'possible'}
        assert not view.select('server/config.py', 'clear').matching_ids()


def test_a_bare_query_lists_its_candidate_paths_instead_of_choosing_one(store):
    store.remember('Read `config.py`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW)
    _scan(store)
    with store.database.query_snapshot() as reader, pytest.raises(NameFileError) as failure:
        _view(reader).select('config.py')
    assert failure.value.code == 'ambiguous_name'
    assert '/workspace/server/config.py' in str(failure.value)
    assert '/workspace/website/config.py' in str(failure.value)


def test_a_linked_spelling_finds_the_file_through_the_completed_file_listing(store):
    """A path written through a linked folder reaches the physical file a check matched, by the logical names the
    project's completed file listing holds; with no listing to read, such a spelling is refused, not unmatched."""
    import json
    import sqlite3

    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from daecore.storage.index.name_inventory import (
        InventoryFile,
        InventoryWriter,
        encode_tokens,
        init_name_inventory,
    )

    def scan_header():
        return InventoryWriter(index, 'workspace', started_at=NOW.timestamp() + 10, boot_id='boot',
                               policy_hash='policy', root_identity='root')

    record = store.remember('Read `server/config.py`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW).record
    index = sqlite3.connect(':memory:', isolation_level=None)
    try:
        init_name_inventory(index)
        with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['projection-outbox'], initiator=Initiator.SCHEDULER):
            writer = scan_header()
            for logical in ('server/config.py', 'linked/config.py'):
                writer.put(InventoryFile(logical, json.dumps(['file', '/workspace/server/config.py']), 'not_code',
                                         None, encode_tokens(())))
            scan = writer.finish(finished_at=NOW.timestamp() + 11, coverage_hash='c' * 64, error=None, files_read=0)
        assert scan.complete
        # The check that listed those files matched the memory's name.
        capture = store.capture_name_targets()
        store.commit_name_observations(capture, {target: (NameObservation(
            'workspace', scan.scan_id, scan.boot_id, scan.started_at, scan.finished_at, scan.coverage_hash, True,
            witness_path='server/config.py', file_paths=('/workspace/server/config.py',)),)
            for target in capture.targets}, completed=(FinishedNameScan('workspace', scan.scan_id, scan.finished_at),))
        index.execute('BEGIN')  # a read pins one index snapshot
        with store.database.query_snapshot() as reader:
            assert _view(reader, index=index).select('linked/config.py').matching_ids() == (record.id,)
        index.execute('ROLLBACK')
        with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['projection-outbox'], initiator=Initiator.SCHEDULER):
            scan_header()  # the next scan has begun, so no listing is complete
        index.execute('BEGIN')
        with store.database.query_snapshot() as reader, pytest.raises(NameFileError) as failure:
            _view(reader, index=index).select('linked/config.py')
        assert failure.value.code == 'file_checks_unavailable'
    finally:
        index.close()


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


def test_undo_restores_a_reused_winners_prior_file_evidence(store):
    author = MemoryAuthor(workspace_id='workspace')
    winner = store.remember('Read `server/config.py`.', author=author, now=NOW).record
    loser = store.remember('Use the old configuration.', now=NOW).record
    _scan(store)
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
        assert _view(reader).files(winner.id) == {'/workspace/server/config.py': 'clear'}
        assert _view(reader).metadata()['files_unchecked'] == 0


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
            NameFileRead(reader, workspaces=('workspace', 'other'), roots=ROOTS, tracked_roots=TRACKED, consent={})
        assert failure.value.code == 'file_checks_unavailable'


def test_partial_name_publication_cannot_hide_an_unchecked_file_later_in_the_body(store, monkeypatch):
    _scan(store)
    record = store.remember('Call `aaa_function` before reading `z/file.py`.', now=NOW).record
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 1)
    monkeypatch.setattr(name_state, 'ROUND_BATCH_PAUSE_SECONDS', 0)
    capture = store.capture_name_targets()
    at = NOW.timestamp() + 20
    observation = NameObservation('workspace', 'partial', 'boot', at, at + 1, 'a' * 64, True)
    checks = iter((False, True))
    with pytest.raises(InterruptedError):
        store.commit_name_observations(capture, {target: (observation,) for target in capture.targets},
                                      cancelled=lambda: next(checks))
    with store.database.query_snapshot() as reader:
        view = _view(reader)
        assert view.files(record.id) == {}
        assert view.metadata()['files_unchecked'] == 1


def test_older_mixed_code_and_file_evidence_without_saved_paths_is_disclosed(store):
    record = store.remember('Call `Type.method`.', author=MemoryAuthor(workspace_id='workspace'), now=NOW).record
    capture = store.capture_name_targets()
    target, = capture.targets
    assert target.reference.kinds >= {'filename', 'identifier'}
    at = NOW.timestamp() + 10
    observation = NameObservation('workspace', 'older', 'boot', at, at + 1, 'a' * 64, True)
    store.commit_name_observations(capture, {target: (observation,)},
                                   completed=(FinishedNameScan('workspace', 'older', at + 1),))
    with store.database.query_snapshot() as reader:
        assert _view(reader).metadata()['files_unchecked'] == 0
    store.commit_name_observations(store.capture_name_targets(), {},
                                   completed=(FinishedNameScan('workspace', 'newer', at + 2),))
    with store.database.query_snapshot() as reader:
        view = _view(reader)
        assert view.files(record.id) == {}
        assert view.metadata()['files_unchecked'] == 1
