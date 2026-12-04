"""Losing a declared folder during refresh cannot authorize removing its passages."""
import sys
from contextlib import closing

import pytest

from daecore.cli.entry import main
from daecore.config import load_config
from daecore.retrieval.rebuild import rebuild_index
from daecore.storage.index import connections
from daecore.storage.index.pointer import read_pointer
from daecore.workspace.registry import WorkspaceEntry, load_registry
from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry
from tests._helpers.workspace_registry import register_workspace


@pytest.mark.usefixtures('index_and_store_write_authority')
def test_a_declared_folder_lost_during_refresh_keeps_its_served_passages(tmp_path, monkeypatch,
                                                                        controlled_embedder, capsys):
    _refresh_with_lost_anchor(tmp_path, monkeypatch, controlled_embedder, capsys, folder_anchor=True)


@pytest.mark.usefixtures('index_and_store_write_authority')
def test_a_declared_file_removed_from_a_listable_folder_during_refresh_is_withdrawn(
        tmp_path, monkeypatch, controlled_embedder, capsys):
    _refresh_with_lost_anchor(tmp_path, monkeypatch, controlled_embedder, capsys, folder_anchor=False)


@pytest.mark.usefixtures('index_and_store_write_authority')
@pytest.mark.parametrize('folder_anchor', [False, True])
def test_refresh_checks_every_anchor_when_a_named_files_folder_disappears(
        tmp_path, monkeypatch, controlled_embedder, capsys, folder_anchor):
    _refresh_with_lost_anchor(tmp_path, monkeypatch, controlled_embedder, capsys,
                              folder_anchor=folder_anchor, move_parent=True)


def _refresh_with_lost_anchor(tmp_path, monkeypatch, controlled_embedder, capsys, *, folder_anchor, move_parent=False):
    root = tmp_path / 'project'
    folder = root / 'bundle'
    folder.mkdir(parents=True)
    guide = folder / 'guide.md'
    guide.write_text('# Guide\n\nThe guide belongs to the declared source.')
    stable = root / 'stable.md'
    stable.write_text('# Stable\n\nA separate document keeps this workspace populated.')
    policy = (docs_source_stanza('ws-project', name='manuals', path='bundle') if folder_anchor else
              '\n'.join(docs_source_stanza('ws-project', name=name, path='bundle/guide.md', files=())
                        for name in ('guide', 'handbook')))
    if folder_anchor and move_parent:
        policy = docs_source_stanza('ws-project', name='nested', path='bundle/guide.md', files=()) + '\n' + policy
    register_workspace(WorkspaceEntry('ws-project', 'Project', str(root)))
    sync_authority_with_registry({'ws-project': policy})
    config = load_config(repo_root=root)
    rebuild_index(config, load_registry())
    pointer = read_pointer(config.index_path)

    def paths():
        with closing(connections.open_db(config.index_path)) as conn:
            return {row[0] for row in conn.execute('SELECT source_path FROM chunks WHERE memory_id IS NULL')}

    original = paths()
    assert pointer and original == {'stable.md', 'bundle/guide.md'}
    stable.write_text('# Stable\n\nNew text guarantees an embedding during the next refresh.')
    embed = controlled_embedder.embed
    offline = tmp_path / 'removed'

    def move_during_embedding(texts, **kwargs):
        anchor = folder if folder_anchor or move_parent else guide
        if anchor.exists():
            anchor.rename(offline)
        return embed(texts, **kwargs)

    monkeypatch.setattr(controlled_embedder, 'embed', move_during_embedding)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'refresh', '--all'])
    capsys.readouterr()
    with pytest.raises(SystemExit) as completed:
        main()
    output = capsys.readouterr()
    if folder_anchor:
        assert (offline / 'guide.md').is_file()
        assert completed.value.code == 1
        assert 'bundle' in output.err and 'manuals' in output.err
        assert read_pointer(config.index_path) == pointer
        assert paths() == original
    else:
        assert (offline / 'guide.md').is_file() if move_parent else offline.is_file() and folder.is_dir()
        assert completed.value.code == 0, output.err
        assert read_pointer(config.index_path).generation == pointer.generation + 1
        assert paths() == {'stable.md'}
