"""Adding a workspace again after its folder was replaced or moved."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.cli.commands.add import cmd_add
from daecore.workspace.registry import load_registry
from daecore.workspace.scope import workspace_at_root
from tests.cli._adding import add_folder, make_workspace
from tests.term.shape import closing_verdicts

pytestmark = pytest.mark.usefixtures('isolated_daecore_home', 'absorb_authority')


def test_add_recreated_root_adopts_it_through_catchup(tmp_path):
    from contextlib import closing

    from daecore.config import load_config
    from daecore.storage.index import connections
    from daecore.workspace.filesystem import root_identity

    root = tmp_path / 'repo'
    make_workspace(root, doc_name='old.md', body='# Old\n\nThe old checkout describes the retired deployment process.\n')
    assert add_folder(root) == 0
    original = workspace_at_root(load_registry(), str(root))
    (root / 'docs' / 'old.md').unlink()
    (root / 'docs').rmdir()
    root.rmdir()
    # Some file systems give the next new folder the number the removed one had, and the
    # recreated root would then be the same folder to Daecore. These take those numbers first.
    for holder in ('holds-a-number', 'holds-another'):
        (tmp_path / holder).mkdir()
    make_workspace(root, doc_name='new.md', body='# New\n\nThe new checkout describes the current deployment process.\n')
    assert root_identity(root) != original.root_identity
    assert add_folder(root) == 0
    adopted = load_registry().get(original.workspace_id)
    assert adopted.root_identity == root_identity(root)
    assert adopted.source_ref == original.source_ref and adopted.availability == 'available'
    with closing(connections.open_db_readonly(load_config().index_path, allow_wal=True)) as conn:
        paths = {row[0] for row in conn.execute('SELECT source_path FROM chunks WHERE workspace_id=?',
                                               (original.workspace_id,))}
    assert 'docs/new.md' in paths and 'docs/old.md' not in paths


def test_a_failed_rebuild_after_a_root_move_is_told_once_and_both_screens_point_to_sync(
    tmp_path, monkeypatch, capsys,
) -> None:
    """The move's screen says the move landed and its files are not searchable yet; a repeated add says the
    files still wait. Each names `daecore sync` once, the repair for a workspace waiting to catch up."""
    old_root = tmp_path / 'original'
    make_workspace(old_root, doc_name='guide.md', body='# Guide\n\nUse this guide to configure the workspace.\n')
    assert add_folder(old_root) == exit_codes.OK
    entry = workspace_at_root(load_registry(), str(old_root))
    new_root = tmp_path / 'moved'
    old_root.rename(new_root)

    def unavailable(_workspace_id):
        raise OSError('corpus build unavailable')

    with monkeypatch.context() as scoped:
        scoped.setattr('daecore.workspace.intake.rebuild_registered_workspace', unavailable)
        # One answer to both questions: whether to approve a proven move, and whether an unproven one is a move.
        scoped.setattr('sys.stdin', SimpleNamespace(isatty=lambda: True))
        scoped.setattr('builtins.input', lambda *_prompt: 'y')
        capsys.readouterr()
        assert cmd_add(SimpleNamespace(path=str(new_root), yes=False)) == exit_codes.PARTIAL
    moved = capsys.readouterr().out
    assert load_registry().get(entry.workspace_id).availability == 'catchup'
    assert moved.count('corpus build unavailable') == 1 and moved.count('fix: daecore sync') == 1
    assert closing_verdicts(moved) == [f'Moved in part — It now lives at {new_root}; its files are not searchable yet']
    assert cmd_add(SimpleNamespace(path=str(new_root), yes=True)) == exit_codes.PARTIAL
    retry = capsys.readouterr().out
    assert 'Not searchable yet' in retry and retry.count('fix: daecore sync') == 1
    assert closing_verdicts(retry) == ['Added in part']


def test_a_failed_rebuild_of_a_replaced_folder_reports_it_and_a_retry_stays_incomplete(
    tmp_path, monkeypatch, capsys,
) -> None:
    """A workspace given the folder that replaced its own is partial when the rebuild failed, and repeating `add`
    does not call it complete."""
    import json
    import shutil

    root, clone = tmp_path / 'original', tmp_path / 'clone'
    make_workspace(root, doc_name='guide.md', body='# Guide\n\nUse this guide to configure the workspace.\n')
    assert add_folder(root) == exit_codes.OK
    capsys.readouterr()
    entry = workspace_at_root(load_registry(), str(root))
    shutil.copytree(root, clone)  # Beside the original, so it is another folder.
    shutil.rmtree(root)
    clone.rename(root)

    def unavailable(_workspace_id):
        raise OSError('corpus build unavailable')

    with monkeypatch.context() as scoped:
        scoped.setattr('daecore.workspace.intake.rebuild_registered_workspace', unavailable)
        replaced = cmd_add(SimpleNamespace(path=str(root), yes=True, json=True))
    result = json.loads(capsys.readouterr().out)
    # The registry stores forward slashes; the change landed whatever the spelling.
    assert replaced == exit_codes.PARTIAL and result['root_moved'] is True
    assert load_registry().get(entry.workspace_id).availability == 'catchup'

    retry = cmd_add(SimpleNamespace(path=str(root), yes=True, json=True))
    result = json.loads(capsys.readouterr().out)
    assert retry == exit_codes.PARTIAL
    assert result['complete'] is False and result['detail'] == 'corpus catch-up is pending'
