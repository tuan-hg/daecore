"""Adding a folder that holds something Daecore cannot read: the rest is indexed, and what is left out is named."""
from __future__ import annotations

import json
import os
import sys
from contextlib import closing, contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.config import load_config
from daecore.storage.index import connections, file_ledger
from daecore.workspace.registry import load_registry
from tests._helpers.locked_folder import deny_listing
from tests._helpers.model_stubs import model_free_release_stack
from tests.cli._adding import add_folder
from tests.indexing.test_ledger_candidate import _unlistable
from tests.term.shape import closing_verdicts

pytestmark = pytest.mark.usefixtures('isolated_daecore_home', 'absorb_authority')


def _project(tmp_path, *names):
    root = tmp_path / 'atlas'
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'# {path.stem}\n\n' + f'The {path.stem} page explains one part of the release process. ' * 6, encoding='utf-8')
    return root


def _indexed() -> set[str]:
    """The files that search can find in the one workspace."""
    entry, = load_registry().workspaces
    with closing(connections.open_db_readonly(load_config().index_path, allow_wal=True)) as conn:
        assert not file_ledger.initial_indexing(conn, (entry.workspace_id,))
        return {row[0] for row in conn.execute('SELECT DISTINCT source_path FROM chunks WHERE workspace_id=?', (entry.workspace_id,))}


def _flat(text: str) -> str:
    return ' '.join(text.split())


def test_a_locked_folder_is_named_and_the_rest_is_searchable(tmp_path, capsys):
    root = _project(tmp_path, 'guide.md', 'docs/setup.md', 'private/plan.md')
    with deny_listing(root / 'private'):
        assert add_folder(root, dry_run=False) == exit_codes.OK
        shown = capsys.readouterr().out
        assert _indexed() == {'guide.md', 'docs/setup.md'}
        # Adding it again has nothing left to do.
        assert add_folder(root) == exit_codes.OK
    assert 'Files 2 to index Not readable private (permission denied)' in _flat(shown)
    assert 'Daecore adds what is there once it can read it' in _flat(shown)
    assert closing_verdicts(shown) == ["Workspace ready — 2 passages in workspace 'atlas'"]


def test_the_locked_folder_arrives_with_the_next_refresh_that_can_read_it(tmp_path):
    from daecore.retrieval.rebuild import rebuild_index

    root = _project(tmp_path, 'guide.md', 'private/plan.md')
    with deny_listing(root / 'private'):
        assert add_folder(root) == exit_codes.OK
    entry, = load_registry().workspaces
    with model_free_release_stack():
        rebuild_index(load_config(), load_registry(), workspace_id=entry.workspace_id)
    assert _indexed() == {'guide.md', 'private/plan.md'}


def test_json_names_what_was_left_out(tmp_path, capsys):
    root = _project(tmp_path, 'guide.md', 'private/plan.md')
    with deny_listing(root / 'private'):
        assert add_folder(root, json=True) == exit_codes.OK
    reply = json.loads(capsys.readouterr().out)
    assert reply['ok'] and reply['complete'] and reply['documents'] == ['guide.md']
    assert [(gap['kind'], gap['path']) for gap in reply['not_read']] == [('folder', 'private')]


@pytest.mark.skipif(sys.platform == 'darwin', reason='macOS refuses to create such a name')
def test_a_name_that_cannot_be_encoded_leaves_out_only_that_file(tmp_path, capsys):
    root = _project(tmp_path, 'guide.md', 'docs/setup.md')
    odd = 'odd\ud800.md' if os.name == 'nt' else os.fsdecode(b'odd\xff.md')
    (root / 'docs' / odd).write_text('# Odd\n\nNo index key can hold this name.', encoding='utf-8')
    assert add_folder(root) == exit_codes.OK
    assert 'Not readable a name in docs that Daecore cannot use; rename it to include it' in _flat(capsys.readouterr().out)
    assert _indexed() == {'guide.md', 'docs/setup.md'}


@pytest.mark.parametrize('why', ['locked', 'stopped early'])
def test_a_project_folder_that_cannot_be_listed_is_not_added(tmp_path, monkeypatch, capsys, why):
    root = _project(tmp_path, 'guide.md', 'docs/setup.md')
    if why == 'stopped early':
        from daecore import filesystem_walk

        limits = filesystem_walk.TraversalLimits(files=1, directories=1)
        monkeypatch.setattr(filesystem_walk.TraversalLimits, 'production', classmethod(lambda _cls: limits))
        assert add_folder(root) == exit_codes.FAILED
    else:
        with _unlistable(root):
            assert add_folder(root) == exit_codes.FAILED
    out = _flat(capsys.readouterr().out)
    reason = 'permission denied' if why == 'locked' else 'it holds more than Daecore can list in one look'
    assert f'{root} cannot be listed: {reason}' in out and 'ws-' not in out
    assert not load_registry().workspaces


@pytest.fixture
def stopping(monkeypatch):
    """Stop an indexing run at its second file, after the first one can be searched."""
    from daecore.testing import crashpoints

    @contextmanager
    def stop():
        reached = []

        def interrupt(name, *_args, **_kwargs):
            reached.append(name)
            if reached.count('ledger-file-before-commit') == 2:
                raise OSError('stopped at the second file')

        with monkeypatch.context() as stopped:
            stopped.setattr(crashpoints, 'crashpoint', interrupt)
            yield

    return stop


@pytest.mark.parametrize('locked', ['from the start', 'since the first try'])
def test_an_interrupted_add_finishes_beside_a_locked_folder(tmp_path, stopping, capsys, locked):
    from daecore.retrieval.rebuild import rebuild_index

    root = _project(tmp_path, 'guide.md', 'docs/setup.md', 'private/plan.md')
    with deny_listing(root / 'private') if locked == 'from the start' else nullcontext(), stopping():
        assert add_folder(root) == exit_codes.PARTIAL
    # The first finished file is searchable before the rest, beside a locked folder too.
    assert 'Completed files are searchable' in _flat(capsys.readouterr().out)
    with deny_listing(root / 'private'):
        assert add_folder(root) == exit_codes.OK
        assert 'Not readable private' in _flat(capsys.readouterr().out)
        assert _indexed() == {'guide.md', 'docs/setup.md'}
        # What waits in the locked folder does not leave the workspace unfinished.
        assert add_folder(root) == exit_codes.OK
        assert 'This folder is already added' in _flat(capsys.readouterr().out)
    entry, = load_registry().workspaces
    with model_free_release_stack():
        rebuild_index(load_config(), load_registry(), workspace_id=entry.workspace_id)
    assert _indexed() == {'guide.md', 'docs/setup.md', 'private/plan.md'}


def test_the_review_still_checks_every_file_it_can_read(tmp_path, monkeypatch, capsys):
    from daecore.cli.commands.add import cmd_add

    root = _project(tmp_path, 'guide.md', 'docs/setup.md', 'private/plan.md')
    (root / 'docs' / 'short.md').write_text('A short note.', encoding='utf-8')
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr('builtins.input', lambda *_: 'n')
    with deny_listing(root / 'private'):
        assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.FAILED
    out = _flat(capsys.readouterr().out)
    assert 'Suggestions docs/short.md — flagged (1 nearly empty)' in out
    # A line could also leave out something nobody can see, so none is offered here.
    assert 'Lines to save' not in out and 'Not checked' not in out and 'None' not in out
