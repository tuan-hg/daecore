"""Each imported file keeps one accepted version: its passages in file order, the memories they are, and where
their words lie. The version is written with the passages that changed, in one transaction, or not at all."""
from __future__ import annotations

import hashlib
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.native_import import (
    NativeReconciliation,
    discover_native_memory_sources,
    import_native_memory_sources,
)
from daecore.memory.store import MemoryStore
from tests._helpers.native_import import _config, _file_version, _grant_consent, _wire_home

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
        """Every stored memory as written, every entry, and each file's version."""
        with closing(MemoryStore(self.config)) as store:
            records = store.list_records(include_inactive=True)
            entries = [event.to_dict() for event in store.database.list_events()]
        return ({record.id: record.to_dict() for record in records}, entries,
                {record.metadata['_daecore_source_path']: _file_version(self.config, record) for record in records})


@pytest.fixture
def folder(tmp_path, monkeypatch) -> _Folder:
    return _Folder(tmp_path, monkeypatch)


def _version(folder: _Folder, name: str = 'MEMORY.md'):
    path = str(folder.path / name)
    record = next(record for record in folder.records().values() if record.metadata['_daecore_source_path'] == path)
    return _file_version(folder.config, record)


def test_a_version_lists_each_passage_in_file_order_where_its_words_lie(folder):
    text = '# Group\n\nScope words.\n\n## Tips\n\n    Use Decimal.\n'
    folder.write('MEMORY.md', text)
    folder.sync()

    version, records = _version(folder), folder.records()

    data = text.encode('utf-8')
    assert version.digest == hashlib.sha256(data).hexdigest()
    assert [records[member.record_id].content for member in version.members] == [
        '# Group\n\nScope words.', '# Group\n\n## Tips\n\n    Use Decimal.']
    for member in version.members:
        record = records[member.record_id]
        assert member.incarnation_id == record.incarnation_id
        assert member.passage_digest == record.metadata['_daecore_chunk_hash'].removeprefix('sha256:')
        assert record.content.endswith(data[member.words_start:member.words_end].decode('utf-8'))


def test_a_replayed_file_keeps_its_version_and_an_edit_accepts_the_next(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    first = _version(folder)

    replay = folder.sync()
    assert (replay.unchanged_replays, _version(folder)) == (1, first)

    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta, edited.\n')
    folder.sync()
    second = _version(folder)
    assert second.version == first.version + 1
    assert [member.record_id for member in second.members] == [member.record_id for member in first.members]


def test_a_version_the_store_cannot_accept_keeps_none_of_its_files_writes(folder, monkeypatch):
    """The passages and the version commit together: when the version names a memory wrongly, the passages
    written before it in that transaction are not kept either."""
    folder.write('MEMORY.md', '## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    folder.sync()
    before = folder.state()
    commit = CanonicalDatabase.commit_native_file

    def misnamed(self, records, events, *, members, **written):
        return commit(self, records, events, members=[replace(members[0], incarnation_id='0' * 64), *members[1:]],
                      **written)

    monkeypatch.setattr(CanonicalDatabase, 'commit_native_file', misnamed)
    folder.write('MEMORY.md', '## A\n\nAlpha, edited.\n\n## B\n\nBeta, edited.\n')

    report = folder.sync()

    assert len(report.errors) == 1 and 'names a memory' in report.errors[0]
    assert folder.state() == before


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


def test_a_deleted_file_leaves_with_its_version(folder):
    folder.write('memory_summary.md', '## B\n\nBeta.\n')
    folder.sync()
    path = folder.path / 'memory_summary.md'
    (record,) = (record for record in folder.records().values() if record.metadata['_daecore_source_path'] == str(path))
    assert _file_version(folder.config, record) is not None
    path.unlink()

    report = folder.sync(file=path, reconciliation=NativeReconciliation(
        epoch_id='deleted', observed_at=datetime.now(tz=UTC), minimum_epoch_separation=timedelta(0),
        positive_removed_paths=(path,),
    ))

    assert report.records_withdrawn == 1
    assert record.id not in folder.records()
    assert _file_version(folder.config, record) is None


def test_a_blank_file_keeps_no_version_and_its_passages_await_removal(folder):
    folder.write('MEMORY.md', '## A\n\nAlpha.\n')
    folder.sync()
    (record,) = folder.records().values()
    folder.write('MEMORY.md', '\n   \n')

    report = folder.sync()

    assert report.records_pending_removal == 1
    assert _file_version(folder.config, record) is None
