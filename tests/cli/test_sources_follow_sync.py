"""`daecore sources` shows a connected source as sync reads it, after a full scan as after any other pass."""
from __future__ import annotations

import json
import shutil
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from daecore.memory.native_folders import read_folder_states
from daecore.memory.native_import import NativeImportReport, discover_native_memory_sources
from daecore.sync.catchup import _catch_up_native
from daecore.sync.discovery import persist_native_discovery
from daecore.sync.full_scan import FullScan
from daecore.sync.snapshot import load_source_snapshot
from tests._helpers.native_import import _claude_project_dir_name, _grant_consent, _wire_home


def _native_records():
    return [record for record in load_source_snapshot().sources if record.kind == 'native']


def test_a_connected_folder_stays_available_after_a_scan_stops_naming_it(tmp_path, monkeypatch):
    """Removing Claude's `autoMemoryDirectory` setting leaves the folder on disk and connected,
    so sync keeps reading it and `sources` must not call it unavailable."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    custom = fake_home / 'shared-notes'
    custom.mkdir()
    (custom / 'debugging.md').write_text('Check the lock first.', encoding='utf-8')
    settings = fake_home / '.claude' / 'settings.json'
    settings.parent.mkdir()
    settings.write_text(json.dumps({'autoMemoryDirectory': str(custom)}), encoding='utf-8')
    (shared,) = discover_native_memory_sources(fake_home)
    persist_native_discovery([shared], complete_scan=True)
    _grant_consent(shared)
    settings.write_text('{}', encoding='utf-8')

    for _pass in range(3):
        scan = FullScan()
        assert scan.run()

        assert [(source.path, source.readable) for source in scan.sources] == [(custom, True)]
        (record,) = _native_records()
        assert (record.availability, record.paths) == ('available', (str(custom),))
        assert read_folder_states() == {}


def test_every_folder_sync_reads_is_listed_and_none_is_offered_as_new(tmp_path, monkeypatch):
    """Claude keeps one memory folder per directory it ran in. Removing a project subdirectory
    leaves its memory folder on disk; a scan then files that folder under a new name, while sync
    still reads it through the workspace's connection."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    workspace = tmp_path / 'project'
    (workspace / 'tools').mkdir(parents=True)
    folders = []
    for directory in (workspace, workspace / 'tools'):
        memory = fake_home / '.claude' / 'projects' / _claude_project_dir_name(directory) / 'memory'
        memory.mkdir(parents=True)
        (memory / 'project_note.md').write_text('A remembered fact.', encoding='utf-8')
        folders.append(str(memory))
    registry = SimpleNamespace(
        workspaces=(SimpleNamespace(root_path=str(workspace), workspace_id='ws-sample', display_name='sample'),),
        enabled_workspaces=lambda: (),
    )
    report = NativeImportReport()
    registered = patch('daecore.workspace.registry.load_registry', lambda: registry)
    with registered:
        both = discover_native_memory_sources(fake_home)
        assert len({source.consent_key for source in both}) == 1
        persist_native_discovery(both, complete_scan=True, workspace_display={'ws-sample': 'sample'})
        _grant_consent(*both)
        shutil.rmtree(workspace / 'tools')

    for _pass in range(3):
        with registered, \
                patch('daecore.memory.native_import.import_native_memory_sources', lambda *_a, **_kw: report), \
                patch('daecore.config.load_config', lambda: None):
            lanes = _catch_up_native()

        assert not [lane.detail for lane in lanes if lane.detail == 'available; not connected']
        (record,) = _native_records()
        assert (record.consent, record.availability) == ('consented', 'available')
        assert sorted(record.paths) == sorted(folders)
        assert read_folder_states() == {}


def test_another_tool_reading_the_same_folder_is_still_offered(tmp_path, monkeypatch):
    """Each tool reads a folder by its own rules, so a folder one tool's connection lists
    does not make the other tool's memory there connected."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    shared = fake_home / '.codex' / 'memories'
    shared.mkdir(parents=True)
    (shared / 'MEMORY.md').write_text('Prefer small commits.', encoding='utf-8')
    settings = fake_home / '.claude' / 'settings.json'
    settings.parent.mkdir()
    settings.write_text(json.dumps({'autoMemoryDirectory': str(shared)}), encoding='utf-8')
    found = discover_native_memory_sources(fake_home, include_empty=True)
    assert sorted(source.kind for source in found) == ['claude-code', 'codex']
    persist_native_discovery(found, complete_scan=True)
    _grant_consent(*(source for source in found if source.kind == 'claude-code'))

    by_tool = {record.family: record.consent for record in _native_records()}

    assert by_tool == {'claude': 'consented', 'codex': 'unconsented'}


def test_a_pass_that_could_not_record_what_it_read_is_not_complete(tmp_path, monkeypatch):
    """The daemon may be refused a write partway through a pass. A pass that read a connected
    folder without recording it must count as unfinished, so it is run again soon."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    custom = fake_home / 'shared-notes'
    custom.mkdir()
    (custom / 'debugging.md').write_text('Check the lock first.', encoding='utf-8')
    settings = fake_home / '.claude' / 'settings.json'
    settings.parent.mkdir()
    settings.write_text(json.dumps({'autoMemoryDirectory': str(custom)}), encoding='utf-8')
    (shared,) = discover_native_memory_sources(fake_home)
    persist_native_discovery([shared], complete_scan=True)
    _grant_consent(shared)
    settings.write_text('{}', encoding='utf-8')
    answers = iter([True, False])

    scan = FullScan(admission=lambda: nullcontext(next(answers)))

    assert scan.run()
    assert [source.path for source in scan.sources] == [custom]
    assert not scan.recorded
