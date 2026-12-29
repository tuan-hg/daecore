"""Which connection each of Claude Code's memory folders belongs to, through any order of changes."""
from __future__ import annotations

import random
import shutil
from dataclasses import replace

import pytest

from daecore.memory.consent import (
    consent_state,
    consent_write_guard,
    save_consent_entries,
)
from daecore.memory.native_import import discover_native_memory_sources
from daecore.sync.consent import decline_install_sources, grant_install_sources
from daecore.sync.discovery import persist_native_discovery, read_native_discovery
from daecore.sync.full_scan import FullScan
from daecore.workspace.identity import root_key
from daecore.workspace.registry import Registry, WorkspaceEntry, load_registry
from tests._helpers.native_import import _claude_project_dir_name, _config, _wire_home
from tests._helpers.workspace_registry import register_workspace, save_registry

PROJECTS = ('proj', 'proj/web', 'proj/web/api', 'other', 'other/docs')


class _Changes:
    """Random changes to workspaces, memory folders and connections."""

    def __init__(self, seed, tmp_path, home):
        self.pick, self.work, self.home, self.ids = random.Random(seed), tmp_path / 'work', home, 0
        for name in PROJECTS:
            (self.work / name).mkdir(parents=True, exist_ok=True)

    def step(self):
        change = self.pick.choice((
            self.use_project, self.use_project, self.delete_folder, self.add_workspace, self.add_workspace,
            self.remove_workspace, self.move_workspace, self.disable_workspace, self.connect_one, self.refuse_one,
            self.switch_off,
        ))
        change()
        return change.__name__

    def folder(self, name):
        return self.home / '.claude' / 'projects' / _claude_project_dir_name(self.work / name) / 'memory'

    def use_project(self):
        folder = self.folder(self.pick.choice(PROJECTS))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'feedback_a.md').write_text('A rule.', encoding='utf-8')

    def delete_folder(self):
        folder = self.folder(self.pick.choice(PROJECTS))
        if folder.exists():
            shutil.rmtree(folder.parent)

    def add_workspace(self):
        root = str(self.work / self.pick.choice(PROJECTS))
        if all(root_key(entry.root_path) != root_key(root) for entry in load_registry().workspaces):
            self.ids += 1
            register_workspace(WorkspaceEntry(f'ws-{self.ids:x}aaaaaaaaa', self.pick.choice(('proj', 'app')), root))

    def _change_one(self, change):
        entries = list(load_registry().workspaces)
        if entries:
            changed = change(entries.pop(self.pick.randrange(len(entries))))
            save_registry(Registry(workspaces=(*entries, *changed)))

    def remove_workspace(self):
        self._change_one(lambda entry: ())

    def disable_workspace(self):
        self._change_one(lambda entry: (replace(entry, disabled=not entry.disabled),))

    def move_workspace(self):
        root = str(self.work / self.pick.choice(PROJECTS))
        if all(root_key(entry.root_path) != root_key(root) for entry in load_registry().workspaces):
            self._change_one(lambda entry: (replace(entry, root_path=root),))

    def _undecided(self):
        sources = discover_native_memory_sources(self.home)
        persist_native_discovery(sources, complete_scan=True)
        keys = sorted({source.consent_key for source in sources} - set(consent_state()))
        chosen = self.pick.choice(keys) if keys else None
        return [source for source in sources if source.consent_key == chosen]

    def connect_one(self):
        grant_install_sources(self._undecided())

    def refuse_one(self):
        decline_install_sources(self._undecided())

    def switch_off(self):
        from daecore.sync.consent import apply_disconnect, plan_disconnect

        connected = [entry['source_ref'] for entry in consent_state().values() if entry['enabled']]
        if connected:
            apply_disconnect(plan_disconnect(self.pick.choice(sorted(connected))))


def _listed():
    """Each listed folder's connection key and segment, and whether it is connected."""
    return {
        root_key(path): (key, segment, entry['enabled'])
        for key, entry in consent_state().items() for path, segment in entry['source_segments'].items()
    }


@pytest.mark.parametrize('seed', range(6))
@pytest.mark.usefixtures('canonical_store_authority')
def test_every_folder_keeps_its_connection_through_any_changes(seed, tmp_path, monkeypatch):
    changes = _Changes(seed, tmp_path, _wire_home(monkeypatch, tmp_path))
    monkeypatch.setattr('daecore.config.load_config', lambda *_, **__: _config(tmp_path))
    history = []
    for _ in range(14):
        history.append(changes.step())
        before = _listed()
        scan = FullScan()

        assert scan.run(), history

        places = [(source.consent_key, source.segment_key) for source in scan.discovered]
        assert len(places) == len(set(places)), history
        for source in scan.discovered:
            known = before.get(root_key(source.path))
            if known is not None:
                assert (source.consent_key, source.segment_key) == known[:2], history
        read = {root_key(source.path) for source in scan.sources if source.readable}
        on_disk = {root_key(source.path) for source in scan.discovered}
        assert {path for path, (_, _, connected) in before.items() if connected and path in on_disk} <= read, history
        assert not read & {path for path, (_, _, connected) in before.items() if not connected}, history
        # Both files must read back, each source once and under the workspace its connection has.
        rows = {row.consent_key: row for row in read_native_discovery()}
        for key, entry in consent_state().items():
            if key in rows and entry['enabled']:
                assert (rows[key].source_ref, rows[key].workspace_id) == (
                    entry['source_ref'], entry['workspace_id']), history


@pytest.fixture
def places(tmp_path, monkeypatch):
    """Discovery's answer for each project: its connection key and workspace."""
    changes = _Changes(0, tmp_path, _wire_home(monkeypatch, tmp_path))

    def found():
        by_folder = {source.path: source for source in discover_native_memory_sources(changes.home)}
        return {name: (by_folder[changes.folder(name)].consent_key, by_folder[changes.folder(name)].workspace_id)
                for name in PROJECTS if changes.folder(name) in by_folder}

    def use(*names):
        for name in names:
            changes.folder(name).mkdir(parents=True)
            (changes.folder(name) / 'feedback_a.md').write_text('A rule.', encoding='utf-8')
        return found()

    found.use, found.changes = use, changes
    return found


def _rewrite(**entries):
    """Save connections as given, by key; a value changes that entry's fields."""
    with consent_write_guard():
        state = consent_state()
        save_consent_entries({key: {**state[key], **fields} for key, fields in entries.items()})


def _workspace(places, name, workspace_id):
    return WorkspaceEntry(workspace_id, 'app', str(places.changes.work / name))


def test_a_connected_entry_goes_before_a_refusal_of_the_same_folder(places):
    """Earlier releases could list one folder in two entries."""
    before = places.use('proj', 'proj/web')
    sources = discover_native_memory_sources(places.changes.home)
    grant_install_sources(sources)
    proj, web = before['proj'][0], before['proj/web'][0]
    both = {path: name for name, path in (('', str(places.changes.folder('proj'))),
                                          ('web', str(places.changes.folder('proj/web'))))}
    for connected, refused in ((proj, web), (web, proj)):
        refusal = {'enabled': False, 'lifecycle': 'disconnected', 'disconnected_at': '2026-12-29T00:00:00Z'}
        _rewrite(**{key: {'source_paths': sorted(both), 'source_segments': both, 'enabled': True,
                          'lifecycle': 'pending', 'disconnected_at': None, **(refusal if key == refused else {})}
                    for key in (connected, refused)})

        assert {key for key, _ in places().values()} == {connected}


def test_a_refusal_that_lists_no_folder_still_covers_the_project_it_names(places):
    register_workspace(_workspace(places, 'proj', 'ws-goneaaaaaa'))
    [(key, _)] = places.use('proj').values()
    decline_install_sources(discover_native_memory_sources(places.changes.home))
    _rewrite(**{key: {'source_paths': [], 'source_segments': {}}})

    save_registry(Registry(workspaces=(_workspace(places, 'proj', 'ws-newbbbbbbb'),)))

    assert places() == {'proj': (key, 'ws-newbbbbbbb')}


def test_a_workspace_at_the_place_another_left_starts_a_connection_of_its_own(places):
    register_workspace(_workspace(places, 'proj', 'ws-firstaaaaa'))
    key, _ = places.use('proj')['proj']
    grant_install_sources(discover_native_memory_sources(places.changes.home))

    save_registry(Registry(workspaces=(
        _workspace(places, 'other', 'ws-firstaaaaa'), _workspace(places, 'proj', 'ws-nextbbbbbb'),
    )))
    found = places.use('proj/web', 'other')

    assert found['proj'] == found['other'] == (key, 'ws-firstaaaaa')
    own_key, workspace_id = found['proj/web']
    assert workspace_id == 'ws-nextbbbbbb' and own_key.startswith(f'{key}@')
