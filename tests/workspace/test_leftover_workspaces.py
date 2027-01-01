"""A workspace deleted from the workspace list by hand: who reports it, and how `daecore remove` finishes the deletion."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.cli.commands.remove import cmd_remove
from daecore.config import AuthorityConfigError, load_authority_document, load_config
from daecore.memory import native_import
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
from daecore.paths import home
from daecore.retrieval import embedders, rebuild
from daecore.retrieval.build.loss_checks import LossNotProven
from daecore.retrieval.build.source_selection import build_blocker
from daecore.retrieval.workspace_withdrawal import leftover_removals
from daecore.storage.index import connections
from daecore.storage.index.generations import candidates
from daecore.workspace.project_membership import apply_project, local_descriptor, read_projects
from daecore.workspace.registry import WorkspaceEntry, load_registry
from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry
from tests._helpers.workspace_registry import forget_workspaces, register_workspace, save_registry
from tests.indexing.test_sweep import _Embedder

pytestmark = pytest.mark.usefixtures('isolated_daecore_home', 'model_free_release')

NOTES, PHOTOS, AGAIN = 'ws-aaaaaaaaaa', 'ws-bbbbbbbbbb', 'ws-cccccccccc'


class Installation:
    """Two indexed workspaces, ``notes`` and ``photos``, whose files a person then edits by hand."""

    def __init__(self, root: Path):
        self.root = root
        for key, name in ((NOTES, 'notes'), (PHOTOS, 'photos')):
            self.register(key, name, root / name)
        self.build()

    def register(self, key: str, name: str, folder: Path) -> None:
        (folder / 'docs').mkdir(parents=True, exist_ok=True)
        (folder / 'docs' / 'guide.md').write_text(f'# {name}\n\nWhat the {name} workspace says.\n', encoding='utf-8')
        register_workspace(WorkspaceEntry(key, name, str(folder), added_at='2026-12-23T00:00:00Z'))
        self.write_settings()
        with operation_scope('daecore.cli.absorb', initiator=Initiator.CLI):
            apply_project(load_registry(), local_descriptor(load_registry().get(key)))

    def write_settings(self) -> None:
        sync_authority_with_registry({entry.workspace_id: docs_source_stanza(entry.workspace_id)
                                      for entry in load_registry().workspaces})

    def build(self, **options) -> None:
        with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
            rebuild.build_global_index(load_config(), load_registry(), **options)

    def delete_by_hand(self, key: str, *, settings: bool = True) -> None:
        registry = load_registry()
        save_registry(replace(registry, workspaces=tuple(e for e in registry.workspaces if e.workspace_id != key)))
        if settings:
            self.write_settings()

    def holds(self) -> dict[str, int]:
        with closing(connections.open_db_readonly(home() / 'index.db', allow_wal=True)) as conn:
            return dict(tuple(row) for row in conn.execute(
                'SELECT workspace_id, COUNT(*) FROM chunks WHERE memory_id IS NULL GROUP BY 1'))


@pytest.fixture
def installation(tmp_path, monkeypatch):
    monkeypatch.setattr(embedders, 'make_embedder', lambda *_args, **_kwargs: _Embedder())
    monkeypatch.setattr(native_import, 'discover_native_memory_sources', lambda **_kwargs: [])
    return Installation(tmp_path)


def remove(workspace: str, capsys, *, preview: bool = False, cancel: bool = False) -> tuple[int, dict]:
    capsys.readouterr()
    with operation_scope('daecore.cli.unregister' + ('.preview' if preview else ''), initiator=Initiator.CLI,
                         trace_routine_lifecycle=False):
        code = cmd_remove(SimpleNamespace(workspace=workspace, dry_run=preview, yes=not preview, json=True, cancel=cancel))
    return code, json.loads(capsys.readouterr().out)


def offered() -> tuple[str, ...]:
    """The commands Doctor gives for what the index holds and the list does not name."""
    with closing(connections.open_db_readonly(home() / 'index.db', allow_wal=True)) as conn:
        return leftover_removals(load_config(), conn, named=True)


@pytest.mark.parametrize('settings', [True, False], ids=['both files edited', 'only the list edited'])
@pytest.mark.parametrize('called', ['photos', 'photos@bbbbbbbb', PHOTOS])
def test_remove_finishes_a_deletion_made_by_hand(installation, capsys, settings, called):
    installation.delete_by_hand(PHOTOS, settings=settings)
    before = {path: path.read_bytes() for path in (home() / 'daecore.toml', home() / 'workspaces.toml')}

    code, preview = remove(called, capsys, preview=True)
    assert (code, preview['chunk_count'], preview['document_count'], preview['pending']) == (0, 1, 1, False)
    assert {path: path.read_bytes() for path in before} == before and installation.holds() == {NOTES: 1, PHOTOS: 1}

    code, result = remove(called, capsys)
    assert (code, result['workspace'], result['removed_chunks']) == (0, 'photos', 1)
    assert installation.holds() == {NOTES: 1}
    assert set(load_authority_document().stanzas) == {NOTES} == {e.workspace_id for e in load_registry().workspaces}
    if not settings:  # The file loads again, so it is the copy to fall back on.
        assert (home() / 'daecore.toml.last-valid').read_bytes() == (home() / 'daecore.toml').read_bytes()
    assert (installation.root / 'photos' / 'docs' / 'guide.md').exists()
    assert remove(called, capsys)[1]['error'].endswith('is not registered')


def test_a_name_means_the_listed_workspace_before_any_leftover(installation, capsys):
    installation.delete_by_hand(PHOTOS)
    installation.register(AGAIN, 'photos', installation.root / 'photos again')
    installation.build()
    assert installation.holds() == {NOTES: 1, PHOTOS: 1, AGAIN: 1}
    assert offered() == ('daecore remove photos@bbbbbbbb',)

    assert remove('photos', capsys, preview=True)[1]['workspace_id'] == AGAIN
    assert remove('photos@bbbbbbbb', capsys)[1]['workspace_id'] == PHOTOS
    assert installation.holds() == {NOTES: 1, AGAIN: 1} and load_registry().get(AGAIN) is not None


def test_two_leftovers_of_one_name_are_never_chosen_between(installation, capsys):
    installation.delete_by_hand(PHOTOS)
    installation.register(AGAIN, 'photos', installation.root / 'photos again')
    installation.build()
    installation.delete_by_hand(AGAIN)

    code, refused = remove('photos', capsys)
    assert code == 1 and 'photos@bbbbbbbb' in refused['error'] and 'photos@cccccccc' in refused['error']
    assert installation.holds() == {NOTES: 1, PHOTOS: 1, AGAIN: 1}


def test_the_id_works_when_no_name_was_kept(installation, capsys, monkeypatch):
    from daecore.workspace import project_membership

    installation.delete_by_hand(PHOTOS)
    monkeypatch.setattr(project_membership, 'read_projects', lambda *_args, **_kwargs: 1 / 0)
    assert offered() == (f'daecore remove {PHOTOS}',)
    assert remove('photos', capsys)[0] == 1
    assert remove(PHOTOS, capsys)[0] == 0 and installation.holds() == {NOTES: 1}


def test_the_last_workspace_can_be_a_leftover(installation, capsys):
    installation.delete_by_hand(NOTES)
    installation.delete_by_hand(PHOTOS)
    assert remove('photos', capsys)[0] == remove('notes', capsys)[0] == 0
    assert installation.holds() == {} and not load_registry().workspaces


def test_removal_frees_the_projects_linked_to_a_leftover(installation, capsys):
    """A link to a workspace that is gone would keep `daecore add` from offering the project again."""
    installation.delete_by_hand(NOTES)
    remove('notes', capsys)
    installation.register(AGAIN, 'notes', installation.root / 'notes again')
    registry = load_registry()
    offers = read_projects(registry).offers(registry.get(AGAIN), None)
    with operation_scope('daecore.cli.absorb', initiator=Initiator.CLI):
        apply_project(registry, local_descriptor(registry.get(AGAIN)), accepted=offers)
    installation.build()
    installation.delete_by_hand(AGAIN)
    assert read_projects(load_registry()).descriptors[NOTES].linked_id == AGAIN
    assert remove('notes', capsys)[1]['workspace_id'] == AGAIN
    assert read_projects(load_registry()).descriptors[NOTES].linked_id is None


@pytest.mark.parametrize('change', ['settings', 'list', 'index'])
def test_an_approved_removal_refuses_what_changed_since_its_review(installation, monkeypatch, capsys, change):
    from daecore import approval
    from daecore.workspace import project_membership

    installation.delete_by_hand(PHOTOS)
    freed, apply = [], project_membership.apply_project
    monkeypatch.setattr(project_membership, 'apply_project', lambda *args, **kwargs: (
        freed.append(kwargs.get('removed')), apply(*args, **kwargs)))

    def edit_meanwhile(**_kwargs):
        if change == 'settings':
            with (home() / 'daecore.toml').open('a', encoding='utf-8') as settings:
                settings.write('\n[updates]\ncheck = false\n')
        elif change == 'list':
            installation.register(AGAIN, 'other', installation.root / 'other')
        else:
            with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
                with closing(connections.open_db(home() / 'index.db')) as conn:
                    conn.execute('DELETE FROM documents WHERE workspace_id=?', (PHOTOS,))
                    conn.commit()
        return SimpleNamespace(approved=True, detail=None)

    monkeypatch.setattr(approval, 'approve_binary', edit_meanwhile)
    code, refused = remove('photos', capsys)
    assert code != 0 and 'review a new plan' in refused['error']
    assert installation.holds()[PHOTOS] == 1 and True not in freed


def test_a_removal_stopped_before_the_settings_write_is_finished_by_the_next(installation, monkeypatch, capsys):
    from daecore import _atomic_file

    installation.delete_by_hand(PHOTOS, settings=False)
    write = _atomic_file.atomic_write_bytes
    with monkeypatch.context() as stopped:
        stopped.setattr(_atomic_file, 'atomic_write_bytes', lambda path, *args, **kwargs: (
            Path(path).name != 'daecore.toml' and write(path, *args, **kwargs)))
        assert remove('photos', capsys)[0] == 1
    assert installation.holds() == {NOTES: 1}
    with pytest.raises(AuthorityConfigError):
        load_config()
    assert remove('photos', capsys)[1]['removed_chunks'] == 0
    assert set(load_authority_document().stanzas) == {NOTES} and load_config()


def test_a_finished_deletion_does_not_come_back_with_the_list(installation, capsys):
    """A person deletes the entry in an editor, `daecore remove` finishes it, and later the list is damaged."""
    path = home() / 'workspaces.toml'
    kept, _, deleted = path.read_bytes().rpartition(b'[[workspaces]]')
    assert PHOTOS.encode() in deleted
    path.write_bytes(kept)
    assert remove(PHOTOS, capsys)[0] == 0

    path.write_bytes(kept + b'broken = ')

    assert {entry.workspace_id for entry in load_registry().workspaces} == {NOTES} == set(load_authority_document().stanzas)
    load_config()


def test_a_mistyped_name_is_reported_as_that(installation, capsys):
    installation.delete_by_hand(PHOTOS)
    assert remove('fotos', capsys)[1]['error'] == "workspace 'fotos' is not registered"
    (home() / 'daecore.toml').unlink()
    forget_workspaces()
    assert 'no workspaces are registered' in remove('fotos', capsys)[1]['error']


def test_the_review_says_what_is_left_and_what_stays(installation, capsys):
    installation.delete_by_hand(PHOTOS, settings=False)
    with operation_scope('daecore.cli.unregister.preview', initiator=Initiator.CLI, trace_routine_lifecycle=False):
        assert cmd_remove(SimpleNamespace(workspace='photos', dry_run=True, yes=False, json=False, cancel=False)) == 0
    rows = [' '.join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert 'Found only what is left of it; the workspace list no longer names it' in rows
    assert any(row.startswith('Removes 1 file') and row.endswith('its section of daecore.toml') for row in rows)
    assert 'Keeps saved memories, and the original files on disk' in rows


def test_nothing_is_pending_to_cancel_for_a_leftover(installation, capsys):
    installation.delete_by_hand(PHOTOS)
    code, result = remove('photos', capsys, cancel=True)
    assert code == 0 and result['cancellation_applied'] is False
    assert installation.holds() == {NOTES: 1, PHOTOS: 1}


def test_the_settings_error_names_the_command_that_clears_it(installation):
    """It used to say to delete the section too, which is how a workspace became a leftover."""
    installation.delete_by_hand(PHOTOS, settings=False)
    with pytest.raises(AuthorityConfigError) as refused:
        load_config()
    message = str(refused.value)
    assert message.endswith(f'run `daecore remove {PHOTOS}` to finish removing it') and 'stanza or absorb' not in message

    # As printed, in a process of its own: the command must start although the settings do not load.
    done = subprocess.run([sys.executable, '-m', 'daecore.cli', 'remove', PHOTOS, '--yes', '--json'],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    assert json.loads(done.stdout)['removed_chunks'] == 1 and load_config()


@pytest.mark.parametrize('how', ['deleted by hand', 'disabled', 'folder missing'])
def test_a_rebuild_that_must_lose_a_workspace_stops_before_it_starts(installation, capsys, how):
    if how == 'disabled':
        from daecore.workspace.registry_changes import set_workspace_disabled

        with operation_scope('daecore.cli.disable', initiator=Initiator.CLI):
            set_workspace_disabled(PHOTOS, True)
    elif how == 'folder missing':
        shutil.rmtree(installation.root / 'photos')
    else:
        installation.delete_by_hand(PHOTOS)
        assert build_blocker(load_config(), copies=False) == (
            'a full rebuild reads every file again, but photos is not registered',
            'run `daecore remove photos` to clear what is left of it')
        assert build_blocker(load_config(), copies=True) is None
    with pytest.raises(LossNotProven, match='`daecore remove photos`'):
        installation.build(cold=True)
    # A half-built index would refuse the removal that the message asks for.
    assert candidates.next_generation_candidate(home() / 'index.db') is None
    assert remove('photos', capsys)[0] == 0
    installation.build(cold=True)
    assert installation.holds() == {NOTES: 1}


def test_an_ordinary_rebuild_keeps_a_leftover(installation):
    """Only the person's own command drops passages: an older list put back would lose every newer workspace."""
    installation.delete_by_hand(PHOTOS)
    installation.build()
    assert installation.holds() == {NOTES: 1, PHOTOS: 1}
