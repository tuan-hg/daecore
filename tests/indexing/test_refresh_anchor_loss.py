"""Losing a declared folder during refresh cannot authorize removing its passages."""
import sys
from contextlib import closing

import pytest

from daecore.cli.entry import main
from daecore.config import load_config
from daecore.retrieval.rebuild import rebuild_index
from daecore.storage.index import connections
from daecore.storage.index.pointer import read_pointer
from daecore.workspace.registry import WorkspaceEntry, load_registry, register_workspace
from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry


@pytest.mark.usefixtures('index_and_store_write_authority')
def test_a_declared_folder_lost_during_refresh_keeps_its_served_passages(tmp_path, monkeypatch,
                                                                        controlled_embedder, capsys):
    root = tmp_path / 'project'
    folder = root / 'bundle'
    folder.mkdir(parents=True)
    guide = folder / 'guide.md'
    guide.write_text('# Guide\n\nThe guide belongs to the declared source.')
    stable = root / 'stable.md'
    stable.write_text('# Stable\n\nA separate document keeps this workspace populated.')
    policy = docs_source_stanza('ws-project', name='manuals', path='bundle')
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
        if folder.exists():
            folder.rename(offline)
        return embed(texts, **kwargs)

    monkeypatch.setattr(controlled_embedder, 'embed', move_during_embedding)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'refresh', '--all'])
    capsys.readouterr()
    with pytest.raises(SystemExit) as completed:
        main()
    assert (offline / 'guide.md').is_file()
    output = capsys.readouterr()
    assert completed.value.code == 1
    assert 'bundle' in output.err and 'manuals' in output.err
    assert read_pointer(config.index_path) == pointer
    assert paths() == original
