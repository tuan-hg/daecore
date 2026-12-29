"""Connected agent memory keeps syncing, as the same memories, however the workspaces around it change."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from daecore.memory.consent import consent_state
from daecore.memory.native_import import discover_native_memory_sources
from daecore.memory.store import MemoryStore
from daecore.sync.consent import (
    apply_disconnect,
    connect_registered_workspaces,
    grant_install_sources,
    plan_disconnect,
)
from daecore.sync.discovery import persist_native_discovery, read_native_discovery
from daecore.sync.full_scan import FullScan
from daecore.sync.reattach import import_native_sources
from daecore.workspace.identity import short_suffix
from daecore.workspace.registry import Registry, WorkspaceEntry, load_registry
from tests._helpers.native_import import _claude_project_dir_name, _config, _wire_home
from tests._helpers.workspace_registry import register_workspace, save_registry

pytestmark = pytest.mark.usefixtures('canonical_store_authority', 'offline_passage_geometry')


class _Machine:
    """Projects with Claude Code memory on one computer, and the passes `daecore sync` runs over them."""

    def __init__(self, tmp_path, monkeypatch):
        self.home, self.config, self.root = _wire_home(monkeypatch, tmp_path), _config(tmp_path), tmp_path
        monkeypatch.setattr('daecore.config.load_config', lambda *_, **__: self.config)

    def write_memory(self, project, text):
        folder = self.home / '.claude' / 'projects' / _claude_project_dir_name(project) / 'memory'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'feedback_a.md').write_text(text, encoding='utf-8')
        return folder

    def project(self, name, *, workspace_id=None):
        project = self.root / 'work' / name
        project.mkdir(parents=True, exist_ok=True)
        self.write_memory(project, f'A rule of {project.name}.')
        if workspace_id is not None:
            register_workspace(WorkspaceEntry(workspace_id, 'app', str(project)))
        return project

    def connect(self):
        """Approve every folder found outside a workspace, as setup does."""
        sources = discover_native_memory_sources(self.home)
        persist_native_discovery(sources, complete_scan=True)
        grant_install_sources(sources)
        self.sync()

    def sync(self):
        """Two full passes, because the second one reads the files the first one wrote."""
        for _ in range(2):
            scan = FullScan()
            assert scan.run()
            report = import_native_sources(self.config, scan.sources)
            assert not report.problems and not report.skipped

    def memories(self):
        """Each current memory's text, with its id and workspace."""
        store = MemoryStore(self.config)
        try:
            return {record.content: (record.id, record.workspace_id) for record in store.list_records()}
        finally:
            store.close()


@pytest.fixture
def machine(tmp_path, monkeypatch):
    return _Machine(tmp_path, monkeypatch)


def _names():
    return sorted(entry['source_ref'] for entry in consent_state().values())


def test_memory_of_a_removed_workspace_keeps_syncing(machine):
    one = machine.project('one', workspace_id='ws-oneaaaaaaa')
    machine.sync()
    kept = machine.memories()['A rule of one.']

    save_registry(Registry())
    machine.sync()
    assert machine.memories() == {'A rule of one.': kept}

    machine.write_memory(one, 'A changed rule of one.')
    machine.sync()
    assert set(machine.memories()) == {'A changed rule of one.'}


def test_memory_follows_a_workspace_that_was_added_again(machine):
    one = machine.project('one', workspace_id='ws-oneaaaaaaa')
    machine.sync()
    [(kept, _)] = machine.memories().values()

    save_registry(Registry())
    register_workspace(WorkspaceEntry('ws-newbbbbbbb', 'renamed', str(one)))
    machine.sync()

    assert machine.memories() == {'A rule of one.': (kept, 'ws-newbbbbbbb')}
    assert _names() == [f'claude:app@{short_suffix("ws-newbbbbbbb")}']
    assert [row.source_ref for row in read_native_discovery()] == _names()


def test_a_moved_workspace_reads_the_memory_of_both_places(machine):
    """Claude names its folder after the project's path, so a moved project gets a second one."""
    machine.project('one', workspace_id='ws-oneaaaaaaa')
    machine.sync()
    kept = machine.memories()['A rule of one.']

    moved = machine.root / 'elsewhere' / 'one'
    moved.mkdir(parents=True)
    [entry] = load_registry().workspaces
    save_registry(Registry(workspaces=(replace(entry, root_path=str(moved)),)))
    machine.sync()
    assert machine.memories() == {'A rule of one.': kept}

    machine.write_memory(moved, 'A rule written at the new place.')
    machine.sync()

    memories = machine.memories()
    assert memories.pop('A rule of one.') == kept
    assert {workspace for _, workspace in memories.values()} == {'ws-oneaaaaaaa'}
    assert set(memories) == {'A rule written at the new place.'}


@pytest.mark.parametrize('before', ['outside a workspace', 'in workspaces of their own'])
def test_two_connections_stay_apart_when_their_parent_becomes_the_workspace(machine, before):
    ids = ('ws-oneaaaaaaa', 'ws-twobbbbbbb') if before.startswith('in') else (None, None)
    for name, workspace_id in zip(('one', 'two'), ids, strict=True):
        machine.project(name, workspace_id=workspace_id)
    machine.sync() if before.startswith('in') else machine.connect()
    kept = {text: record_id for text, (record_id, _) in machine.memories().items()}
    keys = set(consent_state())
    assert len(kept) == len(keys) == 2

    save_registry(Registry(workspaces=(
        WorkspaceEntry('ws-parentcccc', 'work', str(machine.root / 'work')),
    )))
    machine.sync()

    assert machine.memories() == {text: (record_id, 'ws-parentcccc') for text, record_id in kept.items()}
    assert set(consent_state()) == keys
    # Both were named after a workspace called "app", and a name belongs to one source.
    assert len(set(_names())) == 2
    assert {row.consent_key for row in read_native_discovery()} == keys


@pytest.mark.parametrize('ending', ['disconnected', 'never connected'])
def test_a_refused_folder_stays_out_when_its_parent_becomes_a_workspace(machine, ending):
    from daecore.sync.consent import decline_install_sources

    proj, web = machine.project('proj'), machine.project('proj/web')
    sources = discover_native_memory_sources(machine.home)
    [web_source] = [source for source in sources if source.path.parent.name == _claude_project_dir_name(web)]
    if ending == 'disconnected':
        machine.connect()
        apply_disconnect(plan_disconnect(consent_state()[web_source.consent_key]['source_ref']))
    else:
        persist_native_discovery(sources, complete_scan=True)
        grant_install_sources([source for source in sources if source is not web_source])
        decline_install_sources([web_source])
    machine.sync()
    assert set(machine.memories()) == {'A rule of proj.'}

    register_workspace(WorkspaceEntry('ws-projaaaaaa', 'proj', str(proj)))
    machine.sync()

    assert set(machine.memories()) == {'A rule of proj.'}


def test_adding_a_workspace_connects_its_memory_beside_a_refused_subfolder(machine):
    """A refusal covers the folders it lists. Adding the workspace is the yes for the others."""
    web = machine.project('proj/web')
    machine.connect()
    apply_disconnect(plan_disconnect(_names()[0]))

    register_workspace(WorkspaceEntry('ws-projaaaaaa', 'proj', str(web.parent)))
    machine.sync()
    assert machine.memories() == {}

    machine.project('proj')
    machine.sync()
    assert set(machine.memories()) == {'A rule of proj.'}

    machine.write_memory(web, 'Still refused.')
    machine.project('proj/api')
    machine.sync()
    assert set(machine.memories()) == {'A rule of proj.', 'A rule of api.'}


def test_a_refused_workspace_stays_refused_when_it_is_added_again(machine):
    one = machine.project('one', workspace_id='ws-oneaaaaaaa')
    machine.sync()
    apply_disconnect(plan_disconnect(_names()[0]))
    save_registry(Registry())
    register_workspace(WorkspaceEntry('ws-newbbbbbbb', 'one', str(one)))
    machine.project('one/pkg')

    machine.sync()

    assert machine.memories() == {}
    assert connect_registered_workspaces(discover_native_memory_sources(machine.home), load_registry()) == ()


def test_a_connected_folder_can_become_claudes_shared_folder(machine):
    """`autoMemoryDirectory` may name the folder of a project that is connected already."""
    one = machine.project('one', workspace_id='ws-oneaaaaaaa')
    machine.sync()
    kept = machine.memories()

    folder = machine.home / '.claude' / 'projects' / _claude_project_dir_name(one) / 'memory'
    (machine.home / '.claude' / 'settings.json').write_text(
        json.dumps({'autoMemoryDirectory': str(folder)}), encoding='utf-8')
    machine.sync()

    assert machine.memories() == kept
