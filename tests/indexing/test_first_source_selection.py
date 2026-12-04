"""A declaration that selects nothing is visible even before it has passages to lose."""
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


@pytest.mark.usefixtures('model_free_release', 'index_and_store_write_authority')
def test_an_unmatched_declaration_warns_on_enrollment_and_protects_its_later_passages(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'project'
    notes = root / 'notes'
    notes.mkdir(parents=True)
    (root / 'guide.md').write_text('# Guide\n\nThis guide remains searchable throughout.')
    register_workspace(WorkspaceEntry('ws-project', 'Project', str(root)))
    sync_authority_with_registry({'ws-project': docs_source_stanza('ws-project', name='minutes', path='notes')})
    config = load_config(repo_root=root)

    def passages():
        with closing(connections.open_db(config.index_path)) as conn:
            return {tuple(row) for row in conn.execute('SELECT source_path, id FROM chunks WHERE memory_id IS NULL')}

    result = rebuild_index(config, load_registry())
    assert not result.get('publication_incomplete')
    assert {path for path, _ in passages()} == {'guide.md'}
    warning = capsys.readouterr().err
    assert 'matched no files' in warning and 'minutes' in warning and 'ws-project' in warning

    added = notes / 'meeting.md'
    added.write_text('# Meeting\n\nThe meeting records a decision with reasons.')
    rebuild_index(config, load_registry())
    before, pointer = passages(), read_pointer(config.index_path)
    assert {path for path, _ in before} == {'guide.md', 'notes/meeting.md'}
    added.unlink()
    capsys.readouterr()
    monkeypatch.setattr(sys, 'argv', ['daecore', 'refresh', '--all'])
    (root / 'guide.md').write_text('# Guide\n\nThe other file now has new instructions for readers.')
    with pytest.raises(SystemExit) as completed:
        main()
    assert completed.value.code == 0
    assert 'minutes' in capsys.readouterr().err
    assert read_pointer(config.index_path).generation == pointer.generation + 1
    after = passages()
    assert {item for item in after if item[0] == 'notes/meeting.md'} == {
        item for item in before if item[0] == 'notes/meeting.md'}
    assert {item for item in after if item[0] == 'guide.md'} - before
    with closing(connections.open_db(config.index_path)) as conn:
        assert conn.execute("SELECT pending FROM ledger_files WHERE source_path='notes/meeting.md'").fetchone()[0] == 'held'
