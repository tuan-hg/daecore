"""`daecore add` on the new folder of a workspace that moved."""
from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.cli.commands.add import cmd_add
from daecore.workspace.filesystem import root_identity
from daecore.workspace.registry import load_registry
from daecore.workspace.scope import workspace_at_root
from tests._helpers.model_stubs import model_free_release_stack
from tests.term.shape import closing_verdicts

pytestmark = pytest.mark.usefixtures('isolated_daecore_home', 'absorb_authority')

_PAGES = ('guide', 'recipes', 'travel')


def _add(root, **options) -> int:
    with model_free_release_stack():
        return cmd_add(SimpleNamespace(path=str(root), **{'yes': True, **options}))


@pytest.fixture
def notes(tmp_path, capsys):
    """A workspace of three files, added and indexed."""
    root = tmp_path / 'notes'
    (root / 'docs').mkdir(parents=True)
    for page in _PAGES:
        (root / 'docs' / f'{page}.md').write_text(
            f'# {page.title()}\n\n' + f'The {page} page explains how the household plans its {page} for the year. ' * 8,
            encoding='utf-8')
    assert _add(root) == exit_codes.OK
    capsys.readouterr()
    return workspace_at_root(load_registry(), str(root))


def _elsewhere(entry, tmp_path, *, keep_original=False):
    """The workspace's files in a folder the filesystem does not know, as after a move to another drive."""
    moved = tmp_path / 'archive' / 'notes'
    shutil.copytree(entry.root_path, moved)
    if not keep_original:
        shutil.rmtree(entry.root_path)
    return moved


def _answer(monkeypatch, *answers) -> list:
    """Answer add's questions in a terminal. Returns the answers nobody asked for."""
    left = list(answers)
    monkeypatch.setattr('sys.stdin', SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr('builtins.input', lambda *_prompt: left.pop(0))
    monkeypatch.setenv('NO_COLOR', '1')
    return left


def _folders() -> dict:
    return {entry.workspace_id: workspace_at_root(load_registry(), entry.root_path).root_path
            for entry in load_registry().workspaces}


def test_the_same_folder_under_a_new_name_is_moved_without_naming_the_workspace(notes, tmp_path, capsys):
    moved = tmp_path / 'renamed'
    Path(notes.root_path).rename(moved)
    if not getattr(moved.stat(), 'st_birthtime_ns', 0):
        pytest.skip('this system gives Daecore no creation time, so it cannot prove a move')
    assert _add(moved, json=True) == exit_codes.OK
    result = json.loads(capsys.readouterr().out)
    assert (result['change'], result['workspace_id'], result['looks_like']) == ('reattach', notes.workspace_id, None)
    assert result['publication_complete'] and result['workspace_chunk_count']
    entry, = load_registry().workspaces
    assert (entry.workspace_id, entry.root_identity) == (notes.workspace_id, root_identity(moved))


def test_a_proven_move_of_a_disabled_workspace_asks_to_enable_it(notes, tmp_path, capsys):
    from daecore.workspace.config_transaction import set_workspace_disabled

    moved = tmp_path / 'renamed'
    Path(notes.root_path).rename(moved)
    if not getattr(moved.stat(), 'st_birthtime_ns', 0):
        pytest.skip('this system gives Daecore no creation time, so it cannot prove a move')
    set_workspace_disabled(notes.workspace_id, True)
    assert _add(moved) == exit_codes.DISABLED
    assert 'daecore enable notes' in capsys.readouterr().out
    assert len(load_registry().workspaces) == 1


def test_a_folder_with_the_files_of_a_missing_workspace_is_moved_on_a_yes(notes, tmp_path, monkeypatch, capsys):
    moved = _elsewhere(notes, tmp_path)
    (moved / 'docs' / 'travel.md').write_text('# Travel\n\nRewritten since the move.\n', encoding='utf-8')
    unasked = _answer(monkeypatch, 'y')
    assert _add(moved, yes=False) == exit_codes.OK
    shown = capsys.readouterr().out
    assert 'Did notes move to this folder?' in shown and 'your notes workspace: 2 of its 3 files are here' in ' '.join(shown.split())
    assert not unasked
    entry, = load_registry().workspaces
    assert (entry.workspace_id, entry.availability, entry.root_identity) == (
        notes.workspace_id, 'available', root_identity(moved))


def test_the_same_folder_can_be_added_as_a_separate_workspace(notes, tmp_path, monkeypatch, capsys):
    copy = _elsewhere(notes, tmp_path)
    # The second answer is to add's ordinary question about the new folder.
    unasked = _answer(monkeypatch, 's', 'y')
    assert _add(copy, yes=False) == exit_codes.OK
    shown = capsys.readouterr().out
    assert shown.count('Looks like') == shown.count('Did notes move') == 1 and 'index its 3 files?' in shown
    assert not unasked
    folders = _folders()
    assert len(folders) == 2 and folders[notes.workspace_id] == notes.root_path


def test_cancelling_the_question_changes_nothing(notes, tmp_path, monkeypatch, capsys):
    before = load_registry()
    _answer(monkeypatch, '')
    assert _add(_elsewhere(notes, tmp_path), yes=False) == exit_codes.FAILED
    assert 'nothing was moved or added' in closing_verdicts(capsys.readouterr().out)[0].casefold()
    assert load_registry() == before


def test_a_preview_shows_the_likely_move_and_moves_nothing(notes, tmp_path, capsys):
    before = load_registry()
    moved = _elsewhere(notes, tmp_path)
    assert _add(moved, yes=False, dry_run=True, json=True) == exit_codes.OK
    preview = json.loads(capsys.readouterr().out)
    assert (preview['change'], preview['workspace_id']) == ('reattach', notes.workspace_id)
    assert preview['looks_like'] == {'files_found': 3, 'files_held': 3}
    assert load_registry() == before


@pytest.mark.parametrize('options', [{}, {'json': True}, {'yes': False}], ids=['--yes', '--json', 'no terminal'])
def test_without_an_answer_add_changes_nothing_and_says_what_to_do(notes, tmp_path, monkeypatch, capsys, options):
    """A copy or a fresh clone looks the same, so `--yes` cannot answer for the person."""
    before = load_registry()
    moved = _elsewhere(notes, tmp_path)
    monkeypatch.setattr('sys.stdin', SimpleNamespace(isatty=lambda: False))
    assert _add(moved, **options) == exit_codes.FAILED
    shown = capsys.readouterr().out
    if options.get('json'):
        result = json.loads(shown)
        assert result['ok'] is False and result['looks_like'] == {'files_found': 3, 'files_held': 3}
        shown = result['error']
    else:
        assert 'nothing was moved or added' in closing_verdicts(shown)[0].casefold()
    shown = ' '.join(shown.split())
    assert 'only you can tell whether notes moved here' in shown and 'in a terminal' in shown
    assert load_registry() == before
    # The other way out it names: without the old workspace, the folder is a new one.
    from daecore.cli.commands.remove import cmd_remove

    assert '`daecore remove notes`' in shown
    assert cmd_remove(SimpleNamespace(workspace='notes', yes=True)) == exit_codes.OK
    assert _add(moved) == exit_codes.OK
    entry, = load_registry().workspaces
    assert entry.workspace_id != notes.workspace_id


def _original_still_there(entry, moved):
    (moved.parent / 'unrelated.txt').write_text('The original folder was kept.', encoding='utf-8')


def _mostly_other_files(entry, moved):
    for page in _PAGES[1:]:
        (moved / 'docs' / f'{page}.md').write_text('# Another page\n', encoding='utf-8')


def _disabled(entry, moved):
    from daecore.workspace.config_transaction import set_workspace_disabled

    set_workspace_disabled(entry.workspace_id, True)


def _being_removed(entry, moved):
    from tests._helpers.workspace_registry import save_registry

    registry = load_registry()
    save_registry(replace(registry, workspaces=tuple(
        replace(row, availability='removing') if row.workspace_id == entry.workspace_id else row
        for row in registry.workspaces)))


def _no_index(entry, moved):
    home = moved.parents[1] / 'home'
    for path in [path for path in home.rglob('index*.db*') if path.is_file()]:
        path.unlink()


@pytest.mark.parametrize('change', [_original_still_there, _mostly_other_files, _disabled, _being_removed, _no_index])
def test_a_folder_that_is_not_a_moved_workspace_is_previewed_as_a_new_one(notes, tmp_path, capsys, change):
    moved = _elsewhere(notes, tmp_path, keep_original=change is _original_still_there)
    change(notes, moved)
    assert _add(moved, yes=False, dry_run=True, json=True) == exit_codes.OK
    preview = json.loads(capsys.readouterr().out)
    assert preview['change'] == 'register' and 'looks_like' not in preview
    assert preview['workspace_id'] != notes.workspace_id


def test_the_workspace_that_shares_the_most_files_is_the_one_offered(notes, tmp_path, capsys):
    smaller = tmp_path / 'excerpt'
    (smaller / 'docs').mkdir(parents=True)
    shutil.copy2(Path(notes.root_path) / 'docs' / 'guide.md', smaller / 'docs' / 'guide.md')
    assert _add(smaller) == exit_codes.OK
    shutil.rmtree(smaller)
    moved = _elsewhere(notes, tmp_path)
    capsys.readouterr()
    assert _add(moved, yes=False, dry_run=True, json=True) == exit_codes.OK
    assert json.loads(capsys.readouterr().out)['workspace_id'] == notes.workspace_id
