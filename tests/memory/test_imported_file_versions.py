"""Each imported file keeps its members: its accepted version, the passages in file order, the memories they are
and where their words lie, and the memories that left it and await withdrawal. A file's record is written with the
passages that changed, in one transaction, or not at all."""
from __future__ import annotations

import hashlib
from contextlib import closing, suppress
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.native_import import (
    NativeReconciliation,
    discover_native_memory_sources,
    import_native_memory_sources,
    native_mirror_record_ids,
    remove_native_mirror,
)
from daecore.memory.records.origin_rights import mirrored_file
from daecore.memory.store import MemoryStore
from tests._helpers.native_import import (
    _config,
    _file_version,
    _grant_consent,
    _revoke_consent,
    _wire_home,
)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


class _Folder:
    """One consented Codex memory folder; its files are written, then synced on demand."""

    def __init__(self, tmp_path, monkeypatch) -> None:
        self.home = _wire_home(monkeypatch, tmp_path)
        monkeypatch.setenv('CODEX_HOME', str(self.home / '.codex'))
        self.path = self.home / '.codex' / 'memories'
        self.path.mkdir(parents=True)
        (self.path / 'MEMORY.md').write_text('A seeded note.\n', encoding='utf-8')
        _grant_consent(discover_native_memory_sources(self.home)[0])
        self.config = _config(tmp_path)

    def write(self, name: str, text: str) -> None:
        (self.path / name).write_bytes(text.encode('utf-8'))

    def sync(self, **options):
        return import_native_memory_sources(self.config, [discover_native_memory_sources(self.home)[0]], **options)

    def records(self) -> dict:
        with closing(MemoryStore(self.config)) as store:
            return {record.id: record for record in store.list_records(include_inactive=True)}

    def state(self):
        """Every stored memory as written, every entry, and each file's record."""
        with closing(MemoryStore(self.config)) as store:
            records = store.list_records(include_inactive=True)
            entries = [event.to_dict() for event in store.database.list_events()]
        return ({record.id: record.to_dict() for record in records}, entries,
                {record.metadata['_daecore_source_path']: _file_version(self.config, record) for record in records})

    def missing(self) -> dict[str, int]:
        """How many looks have found each memory missing, for the memories found missing at all."""
        with closing(MemoryStore(self.config)) as store:
            return {record_id: state.missing_readable_epochs
                    for record_id, state in store.database.read_mirror_presence_states().items()
                    if state.missing_readable_epochs}


@pytest.fixture
def folder(tmp_path, monkeypatch) -> _Folder:
    return _Folder(tmp_path, monkeypatch)


def _version(folder: _Folder, name: str = 'MEMORY.md'):
    path = str(folder.path / name)
    record = next(record for record in folder.records().values() if record.metadata['_daecore_source_path'] == path)
    return _file_version(folder.config, record)


def _look(epoch: str) -> NativeReconciliation:
    """One observation of the folder, needing no wait after the one before."""
    return NativeReconciliation(epoch_id=epoch, observed_at=datetime.now(tz=UTC), minimum_epoch_separation=timedelta(0))


def _seen_gone(path, epoch: str = 'gone') -> NativeReconciliation:
    """A reconciliation that observed ``path`` deleted, needing no wait between looks."""
    return replace(_look(epoch), positive_removed_paths=(path,))


def _without(folder: _Folder, path):
    """The folder as a read made while ``path`` was gone saw it."""
    source = discover_native_memory_sources(folder.home)[0]
    return replace(source, files=tuple(item for item in source.files if item.path.name != path.name))


def _hold(folder: _Folder, record) -> str:
    """Damage one stored memory and hold it, as a store that cannot read it does; returns its intact bytes."""
    import json

    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold

    with closing(MemoryStore(folder.config)) as store:
        connection = store.database._connection()
        intact = connection.execute('SELECT payload FROM records WHERE id = ?', (record.id,)).fetchone()[0]
        damaged = json.dumps({**json.loads(intact), 'schema_version': -1}, sort_keys=True)
        connection.execute('UPDATE records SET payload = ? WHERE id = ?', (damaged, record.id))
        assert create_hold(connection, record_id=record.id, raw_payload=damaged,
                           failure=PayloadFailure('payload_schema_invalid', -1),
                           current_runtime_identity='test-runtime')
        connection.commit()
    return intact


def _release(folder: _Folder, record, intact: str) -> None:
    """Repair a held memory's bytes and release its hold."""
    from daecore.memory.canonical.record_holds import payload_sha256, release_hold

    with closing(MemoryStore(folder.config)) as store:
        connection = store.database._connection()
        connection.execute('UPDATE records SET payload = ? WHERE id = ?', (intact, record.id))
        release_hold(connection, record_id=record.id, raw_hash=payload_sha256(intact),
                     current_runtime_identity='test-runtime')
        connection.commit()


def test_a_version_lists_each_passage_in_file_order_where_its_words_lie(folder):
    text = '# Group 🧭\r\n\r\nScope wörds.\r\n\r\n## Tips\r\n\r\n    Use Decimal — always.\r\n'
    folder.write('MEMORY.md', text)
    folder.sync()

    version, records = _version(folder), folder.records()

    # The digest is of the bytes read; the spans are UTF-8 offsets in the normalized text.
    assert version.digest == hashlib.sha256(text.encode('utf-8')).hexdigest()
    normalized = text.replace('\r\n', '\n').encode('utf-8')
    assert [records[member.record_id].content for member in version.members] == [
        '# Group 🧭\n\nScope wörds.', '# Group 🧭\n\n## Tips\n\n    Use Decimal — always.']
    for member in version.members:
        record = records[member.record_id]
        assert member.incarnation_id == record.incarnation_id
        assert member.passage_digest == record.metadata['_daecore_chunk_hash'].removeprefix('sha256:')
        words = record.content[record.metadata.get('_daecore_header_length', 0):]
        assert normalized[member.words_start:member.words_end].decode('utf-8') == words


def test_a_replayed_file_keeps_its_version_and_an_edit_accepts_the_next(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    first = _version(folder)

    replay = folder.sync()
    assert (replay.unchanged_replays, _version(folder)) == (1, first)

    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta, edited.\n')
    folder.sync()
    second = _version(folder)
    assert second.digest != first.digest
    assert [member.record_id for member in second.members] == [member.record_id for member in first.members]


def _packing_rows(folder):
    with closing(MemoryStore(folder.config)) as store:
        return dict(store.database._connection().execute(
            "SELECT key, value FROM runtime_state WHERE key GLOB 'native_packing:*'"))


@pytest.mark.parametrize('damage', ['absent', 'truncated', 'different'])
def test_missing_or_stale_proof_costs_a_parse_and_never_changes_history(folder, monkeypatch, damage):
    from daecore.documents import import_markdown

    assert folder.sync().files_written == 1
    before = folder.state()
    receipts = _packing_rows(folder)
    (key,) = receipts
    with closing(MemoryStore(folder.config)) as store:
        db = store.database
        pending = db.pending_file_publications()
        assert pending
        conn = db._connection()
        if damage == 'absent':
            conn.execute('DELETE FROM runtime_state WHERE key=?', (key,))
        else:
            value = 'short' if damage == 'truncated' else 'f' * 64
            conn.execute('UPDATE runtime_state SET value=? WHERE key=?', (value, key))
        conn.commit()

    calls = []
    original = import_markdown.read_import_markdown

    def observed(raw, path):
        calls.append(path)
        return original(raw, path)

    monkeypatch.setattr(import_markdown, 'read_import_markdown', observed)
    damaged = _packing_rows(folder)
    assert folder.sync(touch_unchanged=False).unchanged_replays == 1
    assert _packing_rows(folder) == damaged
    assert folder.sync().unchanged_replays == 1
    assert _packing_rows(folder) == receipts
    assert folder.sync().unchanged_replays == 1
    assert calls == [folder.path / 'MEMORY.md'] * 2
    assert folder.state() == before
    with closing(MemoryStore(folder.config)) as store:
        assert store.database.pending_file_publications() == pending


def test_unchanged_file_with_wrong_member_span_is_reparsed_and_repaired(folder):
    assert folder.sync().files_written == 1
    first = _version(folder)
    with closing(MemoryStore(folder.config)) as store:
        conn = store.database._connection()
        conn.execute('UPDATE imported_file_members SET words_end=words_end-1')
        conn.commit()
    assert _version(folder).members != first.members
    assert folder.sync().files_written == 1
    assert _version(folder).members == first.members


def test_new_reader_or_packer_must_earn_a_new_receipt(folder, monkeypatch):
    from daecore.chunking import contract
    from daecore.documents import import_markdown, readers

    assert folder.sync().files_written == 1
    before = folder.state()
    calls = []
    original = import_markdown.read_import_markdown

    def observe(raw, path):
        calls.append(path)
        return original(raw, path)

    monkeypatch.setattr(import_markdown, 'read_import_markdown', observe)
    for owner, name in ((readers, 'READER_CONTRACT_VERSION'), (contract, 'CHUNKING_CONTRACT_VERSION')):
        calls.clear()
        prior = _packing_rows(folder)
        monkeypatch.setattr(owner, name, getattr(owner, name) + 1)
        assert folder.sync().unchanged_replays == 1
        assert _packing_rows(folder) != prior
        assert folder.sync().unchanged_replays == 1
        assert calls == [folder.path / 'MEMORY.md']
        assert folder.state() == before


def test_verified_replay_rechecks_the_capture_before_clearing_absence(folder, monkeypatch):
    from daecore import file_read

    folder.write('memory_summary.md', 'A second file.')
    assert folder.sync().files_written == 2
    path = folder.path / 'memory_summary.md'
    original = path.read_bytes()
    before = folder.state()
    path.unlink()
    assert folder.sync(reconciliation=_look('missing')).records_pending_removal == 1
    missing = folder.missing()
    path.write_bytes(original)
    read = file_read.read_bounded_regular

    def change_just_before_check(candidate, **options):
        if candidate == path:
            path.write_bytes(b'Edited during sync.')
        return read(candidate, **options)

    with monkeypatch.context() as patch:
        patch.setattr(file_read, 'read_bounded_regular', change_just_before_check)
        report = folder.sync(file=path, reconciliation=_look('changed'))
    assert len(report.errors) == 1 and 'source changed' in report.errors[0]
    assert report.unchanged_replays == 0 and folder.missing() == missing
    assert folder.state() == before
    assert folder.sync().records_updated == 1


def test_file_receipt_leaves_with_the_last_member_or_disconnect(folder):
    folder.write('memory_summary.md', 'A second file.')
    assert folder.sync().files_written == 2
    assert len(_packing_rows(folder)) == 2
    (folder.path / 'memory_summary.md').unlink()
    assert folder.sync(reconciliation=_look('gone-1')).records_pending_removal == 1
    assert folder.sync(reconciliation=_look('gone-2')).records_withdrawn == 1
    assert len(_packing_rows(folder)) == 1
    source = discover_native_memory_sources(folder.home)[0]
    _revoke_consent(source)
    remove_native_mirror(folder.config, source.consent_key, native_mirror_record_ids(folder.config, source.consent_key))
    assert not _packing_rows(folder)


def test_a_version_the_store_cannot_accept_keeps_none_of_its_files_writes(folder, monkeypatch):
    """The passages and the version commit together: when the version names a memory wrongly, the passages
    written before it in that transaction are not kept either."""
    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    before = folder.state()
    receipts = _packing_rows(folder)
    commit = CanonicalDatabase.commit_native_file

    def misnamed(self, records, events, *, members, **written):
        return commit(self, records, events, members=[replace(members[0], incarnation_id='0' * 64), *members[1:]],
                      **written)

    monkeypatch.setattr(CanonicalDatabase, 'commit_native_file', misnamed)
    folder.write('MEMORY.md', '## A\n\nAlpha, edited.\n\n## B\n\nBeta, edited.\n')

    report = folder.sync()

    assert len(report.errors) == 1 and 'names a memory' in report.errors[0]
    assert folder.state() == before
    assert _packing_rows(folder) == receipts


def test_one_refused_passage_leaves_its_whole_file_as_it_was(folder):
    """A stored passage dated after the refresh's clock refuses the file: its changed sibling before it is not
    written either, and once the stored date is right again one sync accepts the whole file."""
    from tests._helpers.memory_state import set_exact_record_state

    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    first, second = (folder.records()[member.record_id] for member in _version(folder).members)
    ahead = deepcopy(second)
    ahead.updated_at = second.updated_at + timedelta(days=1)
    with closing(MemoryStore(folder.config)) as store:
        set_exact_record_state(store, [ahead])
    before = folder.state()
    folder.write('MEMORY.md', '## A\n\nAlpha, edited.\n\n## B\n\nBeta, edited.\n')

    report = folder.sync()

    assert len(report.errors) == 1 and 'precedes retained state' in report.errors[0]
    assert folder.state() == before
    with closing(MemoryStore(folder.config)) as store:
        set_exact_record_state(store, [second])
    assert folder.sync().records_updated == 2
    accepted = _version(folder)
    assert [member.record_id for member in accepted.members] == [first.id, second.id]
    assert [folder.records()[member.record_id].content for member in accepted.members] == [
        '## A\n\nAlpha, edited.', '## B\n\nBeta, edited.']


def test_a_refresh_of_one_file_judges_no_other_file(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.write('memory_summary.md', '## B\n\nBeta.\n\n## C\n\nGamma.\n')
    folder.sync()
    summary = _version(folder, 'memory_summary.md')
    folder.write('memory_summary.md', '## B\n\nBeta.\n')
    folder.write('MEMORY.md', '## A\n\nAlpha, edited.\n')

    report = folder.sync(file=folder.path / 'MEMORY.md')

    assert (report.records_updated, report.records_pending_removal, report.skipped_unchanged) == (1, 0, 0)
    assert _version(folder, 'memory_summary.md') == summary
    assert folder.sync().records_pending_removal == 1


def test_a_deleted_file_leaves_with_its_record(folder):
    folder.write('memory_summary.md', '## B\n\nBeta.\n')
    folder.sync()
    path = folder.path / 'memory_summary.md'
    (record,) = (record for record in folder.records().values() if record.metadata['_daecore_source_path'] == str(path))
    assert _file_version(folder.config, record) is not None
    path.unlink()

    report = folder.sync(file=path, reconciliation=_seen_gone(path, 'deleted'))

    assert report.records_withdrawn == 1
    assert record.id not in folder.records()
    assert _file_version(folder.config, record) is None


def test_a_blank_file_keeps_its_passage_awaiting_and_hands_it_to_nothing_new(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.sync()
    (record,) = folder.records().values()
    folder.write('MEMORY.md', '\n   \n')

    report = folder.sync()

    assert report.records_pending_removal == 1
    blank = _file_version(folder.config, record)
    assert (blank.digest, blank.members, blank.awaiting) == (
        hashlib.sha256(b'\n   \n').hexdigest(), (), (record.id,))
    # An unrelated passage written before the removal is confirmed is a new memory, not the waiting one.
    folder.write('MEMORY.md', '## B\n\nBeta.\n')
    folder.sync()
    current = _file_version(folder.config, record)
    (member,) = current.members
    assert (member.record_id != record.id, current.awaiting) == (True, (record.id,))


def test_a_file_without_memories_keeps_no_record(folder):
    """A file of headings alone has no member, and an emptied file's record goes with its last waiting memory."""
    folder.write('memory_summary.md', '# Only headings\n\n## Here\n')
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.sync()
    folder.write('MEMORY.md', '\n')
    folder.sync()
    path = folder.path / 'MEMORY.md'
    path.unlink()

    assert folder.sync(file=path, reconciliation=_seen_gone(path)).records_withdrawn == 1

    assert folder.records() == {}
    with closing(MemoryStore(folder.config)) as store:
        connection = store.database._connection()
        assert connection.execute('SELECT count(*) FROM imported_files').fetchone()[0] == 0


def test_a_passage_a_write_lists_carries_no_absence_evidence(folder):
    """A file's write clears the absence evidence of every passage it places, in the same commit: a crash before the
    reconciliation that follows cannot leave a passage that came back one look from deletion."""
    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    version = _version(folder)
    back = folder.records()[version.members[1].record_id]
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    assert folder.sync().records_pending_removal == 1
    assert folder.missing() == {back.id: 1}
    with closing(MemoryStore(folder.config)) as store:
        current = store.database.read_imported_file(*mirrored_file(back.metadata))
        assert current.awaiting == (back.id,)
        store.database.commit_native_file([], [], source_id=mirrored_file(back.metadata)[0],
                                          path=mirrored_file(back.metadata)[1], digest=current.digest,
                                          imported_at=current.imported_at,
                                          members=[*current.members, version.members[1]], awaiting=[])
    assert folder.missing() == {}


def test_a_file_read_back_unchanged_forgets_its_passages_absence_in_the_read(folder, monkeypatch):
    """A file back byte for byte clears its passages' absence evidence as it is read, before the reconciliation
    that follows: after a crash between the two, and a stale deletion after that, its removal still takes two new
    looks."""
    class _Crash(Exception):
        pass

    def crash(*args, **kwargs):
        raise _Crash

    folder.write('memory_summary.md', '## B\n\nBeta.\n')
    folder.sync()
    path = folder.path / 'memory_summary.md'
    (member,) = _version(folder, 'memory_summary.md').members
    path.unlink()
    assert folder.sync(reconciliation=_look('gone-once')).records_pending_removal == 1
    folder.write('memory_summary.md', '## B\n\nBeta.\n')
    with monkeypatch.context() as patched, suppress(_Crash):
        # The reconciliation after the read stops at its first read, as a process killed there would.
        patched.setattr(CanonicalDatabase, 'read_native_source_records', crash)
        folder.sync(reconciliation=_look('back'))
    assert folder.missing() == {}

    stale = import_native_memory_sources(folder.config, [_without(folder, path)], file=path,
                                         reconciliation=_seen_gone(path, 'stale'))
    assert (stale.records_withdrawn, folder.missing()) == (0, {})
    path.unlink()
    assert folder.sync(reconciliation=_look('gone-1')).records_withdrawn == 0
    assert folder.sync(reconciliation=_look('gone-2')).records_withdrawn == 1


def test_a_file_refresh_leaves_a_file_its_folder_could_not_read_unjudged(folder):
    folder.write('memory_summary.md', '## B\n\nBeta.\n')
    folder.sync()
    path = folder.path / 'memory_summary.md'
    unread = replace(_without(folder, path), blocked_files=(path,))

    for epoch in ('first', 'second'):
        report = import_native_memory_sources(folder.config, [unread], file=path, reconciliation=_look(epoch))
        assert (report.records_pending_removal, report.records_withdrawn) == (0, 0)


def test_a_deletion_seen_earlier_judges_nothing_once_the_file_is_back(folder):
    """A read made while the file was gone already counted it missing once; the file is back when a deletion seen
    before is acted on, so that stale read cannot count as the second look."""
    folder.write('memory_summary.md', '## B\n\nBeta.\n')
    folder.sync()
    path = folder.path / 'memory_summary.md'
    (member,) = _version(folder, 'memory_summary.md').members
    assert import_native_memory_sources(folder.config, [_without(folder, path)],
                                        reconciliation=_look('missed')).records_pending_removal == 1

    report = import_native_memory_sources(folder.config, [_without(folder, path)], file=path,
                                          reconciliation=_seen_gone(path))

    assert (report.records_withdrawn, report.records_pending_removal) == (0, 0)
    assert member.record_id in folder.records() and folder.missing() == {member.record_id: 1}


def test_a_deleted_member_takes_the_places_of_its_files_others(folder):
    """A memory deleted from its place leaves a version that no longer says what the file holds: the file keeps no
    digest, and its held member waits without a place."""
    folder.write('memory_summary.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    readable, held = (folder.records()[member.record_id] for member in _version(folder, 'memory_summary.md').members)
    _hold(folder, held)
    path = folder.path / 'memory_summary.md'
    path.unlink()

    report = folder.sync(file=path, reconciliation=_seen_gone(path))

    assert report.records_withdrawn == 1
    left = _file_version(folder.config, readable)
    assert (left.digest, left.members, left.awaiting) == (None, (), (held.id,))


def test_a_memory_that_lost_its_place_returns_only_by_its_exact_words(folder):
    """Once its file's version stopped holding, a memory is claimed again only by its own words: an unrelated passage
    in the recreated file is a new memory, not the survivor."""
    folder.write('memory_summary.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    held = folder.records()[_version(folder, 'memory_summary.md').members[1].record_id]
    intact = _hold(folder, held)
    path = folder.path / 'memory_summary.md'
    path.unlink()
    assert folder.sync(file=path, reconciliation=_seen_gone(path)).records_withdrawn == 1
    _release(folder, held, intact)

    folder.write('memory_summary.md', '## C\n\nGamma.\n')
    folder.sync()
    (new,) = _version(folder, 'memory_summary.md').members
    assert new.record_id != held.id
    folder.write('memory_summary.md', '## C\n\nGamma.\n\n## B\n\nBeta.\n')
    folder.sync()
    assert [member.record_id for member in _version(folder, 'memory_summary.md').members] == [new.record_id, held.id]


def test_a_passage_back_after_its_folder_moved_keeps_its_memory(folder, tmp_path, monkeypatch):
    """A memory waiting for withdrawal is found by its id, not where its file was: after the folder moves, its
    edited words coming back are the same memory."""
    import shutil

    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    second = _version(folder).members[1].record_id
    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta, edited.\n')
    folder.sync()
    assert _version(folder).members[1].record_id == second
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.sync()
    moved = tmp_path / 'codex-elsewhere'
    shutil.move(str(folder.home / '.codex'), str(moved))
    monkeypatch.setenv('CODEX_HOME', str(moved))
    folder.path = moved / 'memories'

    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta, edited.\n')
    folder.sync()

    assert _version(folder).members[1].record_id == second


def test_a_passage_gone_after_its_folder_moved_is_withdrawn_where_its_file_is_now(folder, tmp_path, monkeypatch):
    """A memory that leaves its file is not written again, so it still names the folder's old place; its absence is
    judged where the file is now, and two looks there withdraw it."""
    import shutil

    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    gone = _version(folder).members[1].record_id
    moved = tmp_path / 'codex-elsewhere'
    shutil.move(str(folder.home / '.codex'), str(moved))
    monkeypatch.setenv('CODEX_HOME', str(moved))
    folder.path = moved / 'memories'
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')

    assert folder.sync(reconciliation=_look('one')).records_pending_removal == 1
    assert folder.sync(reconciliation=_look('two')).records_withdrawn == 1
    assert gone not in folder.records()


def test_a_write_cannot_drop_a_memory_its_file_holds(folder):
    """A memory leaves its file's record only when it is deleted: a write whose list leaves out a waiting member is
    refused whole."""
    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.sync()
    (record,) = (record for record in folder.records().values() if record.content == '## A\n\nAlpha.')
    source_id, path = mirrored_file(record.metadata)
    before = _file_version(folder.config, record)
    assert len(before.awaiting) == 1

    with closing(MemoryStore(folder.config)) as store, pytest.raises(Exception, match='gain or lose'):
        store.database.commit_native_file([], [], source_id=source_id, path=path, digest=before.digest,
                                          imported_at=before.imported_at, members=list(before.members), awaiting=[])

    assert _file_version(folder.config, record) == before


def test_a_new_passage_cannot_take_over_a_memory_its_file_does_not_hold(folder):
    """A file's write rewrites only its own members: a stored memory under the id a new passage would take, but in
    no file, refuses the file rather than being overwritten."""
    folder.write('memory_summary.md', '## A\n\nAlpha.\n')
    folder.sync()
    (member,) = _version(folder, 'memory_summary.md').members
    before = folder.records()[member.record_id]
    with closing(MemoryStore(folder.config)) as store:
        connection = store.database._connection()
        connection.execute('DELETE FROM imported_file_members WHERE record_id = ?', (member.record_id,))
        connection.execute('DELETE FROM imported_files WHERE source_id = ? AND path = ?', mirrored_file(before.metadata))
        connection.commit()
    folder.write('memory_summary.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')

    report = folder.sync()

    assert len(report.errors) == 1 and 'cannot take over' in report.errors[0]
    assert folder.records()[member.record_id].to_dict() == before.to_dict()


def test_a_passage_leaving_its_file_refuses_the_file_while_stored_after_the_clock(folder):
    from tests._helpers.memory_state import set_exact_record_state

    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    leaving = folder.records()[_version(folder).members[1].record_id]
    ahead = deepcopy(leaving)
    ahead.updated_at = leaving.updated_at + timedelta(days=1)
    with closing(MemoryStore(folder.config)) as store:
        set_exact_record_state(store, [ahead])
    before = folder.state()
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')

    report = folder.sync()

    assert len(report.errors) == 1 and 'precedes retained state' in report.errors[0]
    assert folder.state() == before


def test_a_refresh_reads_only_its_own_sources_memories(folder):
    """Reconciling a source decodes that source's mirrors alone: a damaged memory elsewhere in the store is left
    exactly as it was, not put on hold by an import."""
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.sync()
    with closing(MemoryStore(folder.config)) as store:
        owned = store.remember('An owned note kept apart from every import.').record
        connection = store.database._connection()
        connection.execute('UPDATE records SET payload = ? WHERE id = ?', ('{', owned.id))
        connection.commit()
    folder.write('MEMORY.md', '## A\n\nAlpha, edited.\n')

    assert folder.sync().records_updated == 1

    with closing(MemoryStore(folder.config)) as store:
        connection = store.database._connection()
        assert connection.execute('SELECT COUNT(*) FROM record_holds').fetchone()[0] == 0
        assert connection.execute('SELECT payload FROM records WHERE id = ?', (owned.id,)).fetchone()[0] == '{'


def test_disconnecting_a_source_drops_its_file_records(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.sync()
    (record,) = folder.records().values()
    folder.write('MEMORY.md', '\n')
    folder.sync()
    assert _file_version(folder.config, record).awaiting == (record.id,)
    source = discover_native_memory_sources(folder.home)[0]
    _revoke_consent(source)

    remove_native_mirror(folder.config, source.consent_key, native_mirror_record_ids(folder.config, source.consent_key))

    assert folder.records() == {}
    assert _file_version(folder.config, record) is None


_GROUP = ('# {name}\n\n## Decisions\n\n{name} chose the plan.\n\n## Lessons\n\n{name} learned the lesson.\n\n'
          '## Open questions\n\n{name} left a question.\n\n')


def _drained(folder: _Folder) -> set[str]:
    """The memories queued for a search update, the queue then emptied as the worker would."""
    with closing(MemoryStore(folder.config)) as store:
        obligations = store.database.pending_projection()
        for obligation in obligations:
            store.database.complete_projection(obligation.seq)
    return {obligation.record_id for obligation in obligations}


def test_a_prepended_task_group_writes_only_its_own_passages(folder):
    """An agent's memory file lists task groups newest first, each repeating the same three subheadings. A new
    group at the top writes its own three memories and queues only them for search; every other memory keeps its
    record exactly. An edit of one passage then writes that memory alone, with one refresh entry."""
    groups = ''.join(_GROUP.format(name=f'Task {number}') for number in (3, 2, 1))
    folder.write('MEMORY.md', groups)
    folder.sync()
    _drained(folder)
    before, entries, _files = folder.state()

    folder.write('MEMORY.md', _GROUP.format(name='Task 4') + groups)
    report = folder.sync()
    after, grown, files = folder.state()
    added = after.keys() - before.keys()
    assert (report.records_imported, report.records_updated, report.skipped_unchanged) == (3, 0, 9)
    assert {after[record_id]['content'].rpartition('\n')[2] for record_id in added} == {
        'Task 4 chose the plan.', 'Task 4 learned the lesson.', 'Task 4 left a question.'}
    assert {record_id: after[record_id] for record_id in before} == before
    assert _drained(folder) == added
    assert {entry['record_id'] for entry in grown[len(entries):]} == added
    (version,) = files.values()
    assert len(version.members) == 12 and not version.awaiting

    folder.write('MEMORY.md', (_GROUP.format(name='Task 4') + groups).replace(
        'Task 2 learned the lesson.', 'Task 2 learned a better lesson.'))
    report = folder.sync()
    edited, final, _files = folder.state()
    assert (report.records_imported, report.records_updated, report.skipped_unchanged) == (0, 1, 11)
    (changed,) = [record_id for record_id in after if edited[record_id] != after[record_id]]
    assert edited[changed]['content'].endswith('Task 2 learned a better lesson.')
    assert [(entry['record_id'], entry['reason']) for entry in final[len(grown):]] == [
        (changed, 'native external memory refreshed')]
    assert _drained(folder) == {changed}


def test_a_folder_move_gives_each_memory_of_an_unchanged_file_its_new_place(folder, tmp_path, monkeypatch):
    """A file whose folder moved is found through the path each of its memories keeps, so its memories are written
    again with the new place even though their words did not change."""
    import shutil

    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    moved = tmp_path / 'codex-elsewhere'
    shutil.move(str(folder.home / '.codex'), str(moved))
    monkeypatch.setenv('CODEX_HOME', str(moved))
    folder.path = moved / 'memories'

    report = folder.sync()

    assert (report.records_imported, report.records_updated, report.skipped_unchanged) == (0, 2, 0)
    assert {record.metadata['_daecore_source_path'] for record in folder.records().values()} == {
        str(folder.path / 'MEMORY.md')}


def test_passages_that_only_trade_places_renew_the_sources_receipt(folder):
    """Two passages trading places change the file's accepted version while writing no memory. A pass that keeps an
    unchanged source's receipt still renews it then; an identical replay leaves it alone."""
    from daecore.memory.consent import consent_state, save_consent_entries

    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    marker = '2000-01-01T00:00:00Z'
    save_consent_entries({key: {**entry, 'last_indexed_at': marker} for key, entry in consent_state().items()})

    def receipts():
        return {entry['last_indexed_at'] for entry in consent_state().values()}

    assert folder.sync(touch_unchanged=False).changes == 0
    assert receipts() == {marker}
    folder.write('MEMORY.md', '## B\n\nBeta.\n\n## A\n\nAlpha.\n')
    report = folder.sync(touch_unchanged=False)
    assert (report.changed_records, report.files_written) == (0, 1)
    assert marker not in receipts()
