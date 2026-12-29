"""Setup asks again when the file that records the connected agent memory is damaged, and brings the memories back."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import _atomic_file, term
from daecore.config import authority_config_path, load_config
from daecore.memory.consent import DamagedConsentError, consent_path, consent_state
from daecore.memory.native_import import discover_native_memory_sources
from daecore.memory.store import MemoryStore
from daecore.sync.discovery import discovery_path
from daecore.sync.full_scan import FullScan
from daecore.sync.reattach import import_native_sources
from daecore.workspace.registry import Registry, WorkspaceEntry
from tests._helpers.native_import import _claude_project_dir_name
from tests._helpers.workspace_registry import save_registry

pytestmark = pytest.mark.usefixtures('canonical_store_authority', 'offline_passage_geometry')
DAMAGED = b'{"schema_version": 3, "sour'
ONLY_MEMORY = frozenset({'setup', 'refresh', 'doctor'})


@pytest.fixture
def projects(install_project):
    """Memory of a workspace, of a project in it that was connected on its own first, and of one outside it."""
    names = {'whole': install_project, 'part': install_project / 'part', 'outside': install_project.parent / 'outside'}
    for name, project in names.items():
        project.mkdir(exist_ok=True)
        memory = Path.home() / '.claude' / 'projects' / _claude_project_dir_name(project) / 'memory'
        memory.mkdir(parents=True)
        (memory / 'feedback_a.md').write_text(f'A rule of {name}.', encoding='utf-8')
    return names


def _only_workspace(workspace_id, root):
    save_registry(Registry(workspaces=(WorkspaceEntry(workspace_id, 'work', str(root)),)))
    authority_config_path().write_text(
        f'schema_version = 2\n[workspace."{workspace_id}".discovery]\nenabled = false\n', encoding='utf-8')


@pytest.fixture
def connected(apply_install_plan, projects):
    """Every folder connected by setup, before the workspace that holds two of them was added."""
    apply_install_plan(skip=ONLY_MEMORY, confirm_detected=True)
    _only_workspace('ws-installaaaa', projects['whole'])
    apply_install_plan(skip=ONLY_MEMORY, yes=True)
    return consent_state()


def _damage():
    consent_path().write_bytes(DAMAGED)


def _person(monkeypatch, answer):
    """Someone at a terminal, who ticks the groups for which ``answer`` is true."""
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr('questionary.checkbox', lambda *_a, choices, **_kw: SimpleNamespace(
        ask=lambda: [choice.value for choice in choices if answer(choice.value)]))


def _memories():
    from daecore.memory.consent import imported_record_is_eligible

    store = MemoryStore(load_config())
    try:
        return {record.content: record.id for record in store.list_records() if imported_record_is_eligible(record)}
    finally:
        store.close()


def _step(result):
    return next(step for step in result.steps if step.name == 'native-memory')


def _of(name, projects):
    return lambda group: group[0].path.parent.name == _claude_project_dir_name(projects[name])


def test_the_folders_chosen_again_get_their_memories_back(connected, projects, apply_install_plan, monkeypatch):
    before = _memories()
    assert set(before) == {'A rule of whole.', 'A rule of part.', 'A rule of outside.'}
    _damage()
    with pytest.raises(DamagedConsentError, match='run `daecore setup`'):
        consent_state()
    _person(monkeypatch, lambda group: not _of('part', projects)(group))
    # Without the file for a moment, a sync could connect memory the person had refused.
    published = _atomic_file.atomic_write_bytes
    monkeypatch.setattr(_atomic_file, 'atomic_write_bytes', lambda path, payload, **options: (
        consent_path().exists() and published(path, payload, **options)))

    plan, result = apply_install_plan(skip=ONLY_MEMORY, yes=False)

    assert _step(result).status == 'ok'
    assert _memories() == {text: kept for text, kept in before.items() if text != 'A rule of part.'}
    state = consent_state()
    for key, entry in connected.items():
        if key in state:
            assert [state[key][field] for field in ('source_id', 'source_ref', 'source_segments', 'workspace_id')] == [
                entry[field] for field in ('source_id', 'source_ref', 'source_segments', 'workspace_id')]
    [part] = [entry for entry in state.values() if 'part' in entry['consent_key']]
    assert (part['enabled'], part['lifecycle']) == (False, 'disconnected')
    assert consent_path().with_name('external_imports.damaged.json').read_bytes() == DAMAGED
    assert plan.native_memory.replaces_damaged


def test_a_folder_refused_again_stays_out_when_its_parent_becomes_a_workspace(
    connected, projects, apply_install_plan, monkeypatch,
):
    """A folder outside every workspace is asked about too, and its no must last like the others."""
    _damage()
    _person(monkeypatch, lambda group: not _of('outside', projects)(group))
    apply_install_plan(skip=ONLY_MEMORY, yes=False)

    _only_workspace('ws-parentaaaa', projects['outside'].parent)
    scan = FullScan()
    assert scan.run()
    import_native_sources(load_config(), scan.sources)

    assert set(_memories()) == {'A rule of whole.', 'A rule of part.'}
    [outside] = [entry for entry in consent_state().values() if entry['consent_key'].endswith('outside')]
    assert outside['enabled'] is False


def test_the_option_that_connects_every_folder_is_an_answer_too(connected, apply_install_plan):
    before = _memories()
    _damage()

    _plan, result = apply_install_plan(skip=ONLY_MEMORY, confirm_detected=True)

    assert _step(result).status == 'ok'
    assert _memories() == before


def test_an_unattended_setup_leaves_the_damaged_file_and_names_the_fix(connected, apply_install_plan):
    _damage()

    _plan, result = apply_install_plan(skip=ONLY_MEMORY, yes=True)

    assert _step(result).status == 'failed'
    assert 'run `daecore setup` in a terminal' in _step(result).note
    assert consent_path().read_bytes() == DAMAGED


def test_answers_that_stop_partway_replace_nothing(connected, apply_install_plan, monkeypatch):
    """A folder without an answer might be one the person had refused."""
    _damage()
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr('questionary.checkbox', lambda *_a, **_kw: 1 / 0)
    answers = iter([True])

    def confirm(*_args, **_kwargs):
        for answer in answers:
            return answer
        raise EOFError

    monkeypatch.setattr(term, 'confirm', confirm)

    _plan, result = apply_install_plan(skip=ONLY_MEMORY, yes=False)

    assert _step(result).status == 'failed'
    assert consent_path().read_bytes() == DAMAGED


def test_with_no_folder_to_ask_about_setup_starts_an_empty_file(apply_install_plan, install_project, monkeypatch):
    apply_install_plan(skip=ONLY_MEMORY)
    _damage()
    _person(monkeypatch, lambda group: True)

    _plan, result = apply_install_plan(skip=ONLY_MEMORY, yes=False)

    assert _step(result).status == 'ok'
    assert consent_state() == {}


def test_memories_come_back_when_the_scan_record_is_damaged_too(connected, apply_install_plan, monkeypatch):
    """Each source then gets a new identity, and takes back the one its kept memories carry."""
    before = _memories()
    _damage()
    discovery_path().write_bytes(DAMAGED)
    _person(monkeypatch, lambda group: True)

    _plan, result = apply_install_plan(skip=ONLY_MEMORY, yes=False)

    assert _step(result).status == 'ok'
    assert _memories()['A rule of outside.'] == before['A rule of outside.']
    assert json.loads(discovery_path().read_text(encoding='utf-8'))['sources']


def test_a_file_repaired_while_setup_was_open_is_kept(connected, apply_install_plan, monkeypatch):
    from daecore.memory.consent import SourceConsentError
    from daecore.sync.consent import replace_damaged_connections

    saved = consent_path().read_bytes()

    with pytest.raises(SourceConsentError, match='changed while setup was open'):
        replace_damaged_connections(discover_native_memory_sources(), [])

    assert consent_path().read_bytes() == saved


def test_a_file_of_a_newer_daecore_is_not_called_damaged(connected, apply_install_plan):
    """Setup would throw away choices that the newer Daecore can read."""
    newer = json.dumps({'schema_version': 99, 'sources': [], 'more': True}).encode()
    consent_path().write_bytes(newer)

    _plan, result = apply_install_plan(skip=ONLY_MEMORY, confirm_detected=True)

    assert _step(result).status == 'failed' and 'unsupported schema 99' in _step(result).note
    assert consent_path().read_bytes() == newer
