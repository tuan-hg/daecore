"""File changes after a build's last look pass through the publication handoff to the live worker."""
from contextlib import closing
from hashlib import sha256

import pytest

from daecore.retrieval import rebuild
from daecore.server.lifecycle import ServingContext
from daecore.storage.index import connections, file_ledger, pointer
from daecore.workspace.registry import load_registry
from tests.indexing.test_ledger_candidate import _note, _Workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')


@pytest.mark.parametrize('when', ['before-switch', 'after-switch'])
@pytest.mark.parametrize('scope', [None, 'ws-a'], ids=['full', 'scoped'])
def test_changes_around_a_switch_settle_in_the_new_generation(tmp_path, monkeypatch, when, scope):
    from daecore.testing import crashpoints

    work = _Workspaces(tmp_path, {'ws-a': {name: _note(name) for name in ('edit.md', 'remove.md', 'keep.md')}})
    before = pointer.read_pointer(work.config.index_path)
    cfg = work.workspace('ws-a').config
    checkpoint = 'ledger-publication-' + ('handed-over' if when == 'before-switch' else 'switched')
    touched = []

    def change(name, *args, **kwargs):
        if name == checkpoint:
            touched.append(name)
            work.write('ws-a', 'edit.md', _note('Edited'))
            work.write('ws-a', 'new.md', _note('New'))
            (work.roots['ws-a'] / 'docs/remove.md').unlink()

    with monkeypatch.context() as during:
        during.setattr(crashpoints, 'crashpoint', change)
        result = rebuild.rebuild_index(work.config, load_registry(), workspace_id=scope)
    assert touched == [checkpoint] and result['generation'] == before.generation + 1
    with closing(connections.open_db_readonly(work.served_path())) as conn:
        state = file_ledger.read_workspace(conn, 'ws-a')
        assert state.sweep_requested > state.sweep_covered
    with ServingContext(cfg) as serving:
        assert serving.file_turns.check_workspace(cfg, trigger='startup').end == 'complete'
        assert serving.file_turns.drain_ready(cfg, embed=work.embed).end == 'empty'
    with closing(connections.open_db_readonly(work.served_path())) as conn:
        stored = file_ledger.read_files(conn, 'ws-a')
        assert set(stored) == {'docs/edit.md', 'docs/new.md', 'docs/keep.md'}
        assert stored['docs/edit.md'].stored_fingerprint == sha256(_note('Edited')).hexdigest()
        assert stored['docs/new.md'].stored_fingerprint == sha256(_note('New')).hexdigest()
    assert pointer.read_pointer(work.config.index_path).generation == result['generation']
