"""Agent-memory listings preserve names, order and authority across a changing folder."""
import os
from collections import Counter
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from daecore import filesystem_walk
from daecore.input_budget import MAX_NATIVE_MEMORY_BYTES
from daecore.memory import consent, native_import
from daecore.memory.native_providers import SOURCE_CLAUDE, UnsupportedNativeProviderError
from daecore.memory.store import MemoryStore
from daecore.sync import consent as connections
from daecore.sync.discovery import persist_native_discovery
from tests._helpers.native_import import _config, _grant_consent, _revoke_consent, _wire_home
from tests.memory.test_native_import_refusals import _link_folder


def _source(folder):
    return native_import.NativeMemorySource(SOURCE_CLAUDE, folder, (), 'imported:claude-code:project')


def test_missing_folder_does_not_hide_an_unknown_provider(tmp_path):
    source = replace(_source(tmp_path / 'absent'), kind='unknown')
    with pytest.raises(UnsupportedNativeProviderError):
        native_import.refresh_native_memory_source(source)


def test_a_larger_replacement_keeps_its_mirror_blocked(tmp_path, monkeypatch):
    folder = tmp_path.resolve()
    note = folder / 'user_one.md'
    note.touch()
    replacement = folder / '.git/new'
    replacement.parent.mkdir()
    with replacement.open('wb') as stream:
        stream.truncate(MAX_NATIVE_MEMORY_BYTES + 1)
    original = Path.stat

    def replace_before_check(path, *args, **kwargs):
        if path == note and replacement.exists():
            replacement.replace(note)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', replace_before_check)
    source = _source(folder)
    assert native_import.refresh_native_memory_source(source) == replace(
        source, withdrawal_safe=True, blocked_files=(note,),
    )


def test_one_lookup_per_ordinary_name_keeps_the_original_file_order(tmp_path, monkeypatch):
    folder = tmp_path.resolve()
    (folder / 'a').mkdir()
    names = ['a/project_first.md', 'user_second.md', 'z.md']
    for name in reversed(names):
        (folder / name).write_text(name, encoding='utf-8')
    (folder / 'b.md').hardlink_to(folder / 'z.md')
    (folder / 'MEMORY.md').touch()
    (folder / 'a/other.txt').touch()
    (folder / '.git').mkdir()
    (folder / '.git/private.md').touch()
    realpath = os.path.realpath
    calls = Counter()

    def counted(path, *args, **kwargs):
        calls[Path(path).name] += 1
        return realpath(path, *args, **kwargs)

    monkeypatch.setattr(os.path, 'realpath', counted)
    source = _source(folder)
    assert native_import.refresh_native_memory_source(source) == replace(
        source, withdrawal_safe=True, unrecognized=('a/',),
        files=tuple(native_import.NativeMemoryFile(folder / name, Path(name).name, label) for name, label in (
            (names[0], 'project'), ('b.md', 'topic'), (names[1], 'user'), (names[2], 'topic'),
        )),
    )
    for name in ('project_first.md', 'b.md', 'user_second.md', 'z.md'):
        assert calls[name] <= 1


def test_repeated_directories_and_an_outside_link_keep_their_first_spelling(tmp_path):
    folder = tmp_path.resolve() / 'memory'
    nested = folder / 'z'
    nested.mkdir(parents=True)
    note = nested / 'feedback_one.md'
    note.touch()
    (folder / 'b.md').touch()
    outside = tmp_path / 'elsewhere'
    outside.mkdir()
    (outside / 'private.md').touch()
    _link_folder(folder / 'a', nested)
    _link_folder(nested / 'loop', folder)
    _link_folder(folder / 'outside', outside)
    source = _source(folder)
    assert native_import.refresh_native_memory_source(source) == replace(
        source, withdrawal_safe=True,
        files=(native_import.NativeMemoryFile(note, note.name, 'feedback'),
               native_import.NativeMemoryFile(folder / 'b.md', 'b.md', 'topic')),
        blocked_files=(folder / 'outside',), outside_links=(folder / 'outside',),
    )


def test_a_file_alias_wins_before_sorting_and_counts_against_the_limit(tmp_path, monkeypatch):
    folder = tmp_path.resolve()
    (folder / 'a').mkdir()
    note = folder / 'a/topic.md'
    note.touch()
    (folder / 'b.md').touch()
    try:
        (folder / 'z.md').symlink_to(note)
    except OSError as exc:
        pytest.skip(f'file links need a privilege here: {exc}')
    source = _source(folder)
    found = native_import.refresh_native_memory_source(source)
    assert [item.path for item in found.files] == [folder / 'b.md', note]
    (folder / 'a/zz.md').touch()
    monkeypatch.setattr(filesystem_walk, 'MAX_TRAVERSAL_FILES', 3)
    with pytest.raises(filesystem_walk.TraversalIncompleteError) as failure:
        native_import.refresh_native_memory_source(source)
    assert failure.value.report.files_seen == 4
    assert failure.value.report.files_returned == 2


@pytest.mark.usefixtures('canonical_store_authority')
def test_disconnect_during_listing_blocks_import_until_reconnected(tmp_path, monkeypatch):
    home = _wire_home(monkeypatch, tmp_path)
    folder = home / '.codex/memories'
    folder.mkdir(parents=True)
    note = folder / 'MEMORY.md'
    note.write_text('First revision.', encoding='utf-8')
    source, = native_import.discover_native_memory_sources(home)
    _grant_consent(source)
    persist_native_discovery([source], complete_scan=True)
    config = _config(tmp_path)
    monkeypatch.setattr('daecore.config.load_config', lambda: config)
    ref = consent.consent_state()[source.consent_key]['source_ref']
    original = os.scandir

    def disconnect(path):
        if filesystem_walk.logical_path(path) == folder:
            _revoke_consent(source)
        return original(path)

    with monkeypatch.context() as during:
        during.setattr(os, 'scandir', disconnect)
        refreshed = native_import.refresh_native_memory_source(source)
    late = native_import.import_native_memory_sources(config, [refreshed])
    assert late.errors == ['imported:codex: native source is not connected']
    with closing(MemoryStore(config)) as store:
        assert not store.list_records()
    note.write_text('Second revision.', encoding='utf-8')
    assert connections.apply_connect(connections.plan_connect(ref)).reconciled
    with closing(MemoryStore(config)) as store:
        record, = store.list_records()
        assert record.content == 'Second revision.'
