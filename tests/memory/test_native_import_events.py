"""A watcher edit can judge only the files its current source still owns."""
import os
from collections import Counter
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from daecore import file_probe
from daecore.memory import native_import
from daecore.memory.store import MemoryStore
from tests._helpers.native_import import _config, _grant_consent, _reconciliation, _wire_home
from tests.memory.test_native_import_refusals import _link_folder

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    home = _wire_home(monkeypatch, tmp_path)
    folder = home / '.codex/memories_v2/rollout_summaries'
    folder.mkdir(parents=True)
    for name in ('a', 'b', 'c', 'd'):
        (folder / f'{name}.md').write_text(f'Keep session {name}.', encoding='utf-8')
    source, = native_import.discover_native_memory_sources(home)
    _grant_consent(source)
    config = _config(tmp_path)
    with closing(MemoryStore(config)) as store:
        initial = native_import.import_native_memory_sources(config, [source], store=store)
        assert initial.records_imported == 4
        yield config, store, source, folder


def _edit(mirror, path, *, removed=False):
    config, store, source, _ = mirror
    listed = native_import.refresh_native_memory_source(source)
    assert native_import.native_file_event((listed,), path, gone=removed)
    evidence = _reconciliation(1, positive_removed_paths=(path,) if removed else ())
    return native_import.import_native_memory_sources(
        config, [listed], store=store, file=path, complete_source_set=False, reconciliation=evidence,
    )


def test_an_edit_matches_an_alias_without_reading_a_sibling(mirror, tmp_path):
    _, store, _, folder = mirror
    alias = tmp_path / 'alias'
    _link_folder(alias, folder)
    (folder / 'b.md').write_text('Keep session b. A later change.', encoding='utf-8')
    (folder / 'a.md').unlink()
    report = _edit(mirror, alias / 'b.md')
    assert report.files_seen == report.records_updated == 1
    assert not report.errors and report.file_outcomes == {folder / 'b.md': None}
    assert store.database.read_mirror_presence_states() == {}
    assert len(store.list_records()) == 4
    deleted = _edit(mirror, folder / 'a.md', removed=True)
    assert deleted.files_seen == 0 and deleted.records_withdrawn == 1
    assert {record.content for record in store.list_records()} == {
        'Keep session b. A later change.', 'Keep session c.', 'Keep session d.',
    }


def test_a_return_during_the_store_read_cancels_the_deletion(mirror, monkeypatch):
    _, store, _, folder = mirror
    note = folder / 'a.md'
    record = next(row for row in store.list_records() if row.content == 'Keep session a.')
    note.unlink()
    read = store.database.read_native_source_records

    def return_at_reconciliation(*args, **kwargs):
        records = read(*args, **kwargs)
        note.write_text('Keep session a. It came back.', encoding='utf-8')
        return records

    with monkeypatch.context() as during:
        during.setattr(store.database, 'read_native_source_records', return_at_reconciliation)
        stale = _edit(mirror, note, removed=True)
    assert not stale.records_withdrawn and not stale.records_pending_removal
    assert note not in stale.file_outcomes
    assert store.get(record.id).incarnation_id == record.incarnation_id
    fresh = _edit(mirror, note)
    assert fresh.records_updated == 1
    assert store.get(record.id).content == 'Keep session a. It came back.'


def test_a_retargeted_root_cannot_confirm_a_removal(mirror, monkeypatch, tmp_path):
    config, store, source, folder = mirror
    link = tmp_path / 'current'
    _link_folder(link, source.path)
    new_root = tmp_path / 'replacement'
    new_root.mkdir()
    note = folder / 'a.md'
    note.unlink()
    listed = native_import.refresh_native_memory_source(replace(source, path=link))
    exists = file_probe.path_exists
    checks = 0

    def change_target(path, **kwargs):
        nonlocal checks
        if path == note:
            checks += 1
            if checks == 2:
                link.rename(tmp_path / 'previous')
                _link_folder(link, new_root)
        return exists(path, **kwargs)

    monkeypatch.setattr(file_probe, 'path_exists', change_target)
    with pytest.raises(OSError, match='folder moved'):
        native_import.import_native_memory_sources(
            config, [listed], store=store, file=note, complete_source_set=False,
            reconciliation=_reconciliation(1, positive_removed_paths=(note,)),
        )
    assert len(store.list_records()) == 4
    assert store.database.read_mirror_presence_states() == {}


def test_sibling_paths_are_checked_once_per_decision(mirror, monkeypatch):
    config, store, source, folder = mirror
    target = folder / 'd.md'
    target.write_text('Keep session d. New words.', encoding='utf-8')
    listed = native_import.refresh_native_memory_source(source)
    realpath = os.path.realpath
    calls = Counter()

    def counted(path, *args, **kwargs):
        calls[Path(path).name] += 1
        return realpath(path, *args, **kwargs)

    monkeypatch.setattr(os.path, 'realpath', counted)
    assert native_import.native_file_event((listed,), target, gone=False)
    report = native_import.import_native_memory_sources(
        config, [listed], store=store, file=target, complete_source_set=False,
    )
    assert report.records_updated == report.files_seen == 1
    # Fresh lookups for file selection and reconciliation on either side of the write.
    assert [calls[name] for name in ('a.md', 'b.md', 'c.md')] == [2, 2, 2]
