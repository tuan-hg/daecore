"""A failed pointer write keeps the served generation and the recoverable candidate."""
from __future__ import annotations

from contextlib import closing

import pytest

from daecore.retrieval import rebuild
from daecore.storage.index import connections, pointer
from daecore.storage.index.generations import publication
from daecore.workspace.registry import load_registry
from tests.indexing.test_ledger_candidate import _note, _Workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')


def _flip_then_fail_commit(monkeypatch):
    """A commit whose pointer replacement lands and whose verification fails.

    The real ``commit_generation`` runs to completion — marker, staged pointer,
    durable rename — and the injected failure then reports exactly what a
    post-replacement readback error reports: ``committed=True``.
    """
    real_commit = publication.commit_generation

    def _commit(base, built, **kwargs):
        real_commit(base, built, **kwargs)
        raise publication.PointerDurabilityError(
            'injected readback failure after the replacement', committed=True,
        )

    monkeypatch.setattr(publication, 'commit_generation', _commit)


def _fail_before_commit(monkeypatch):
    """A commit that fails before the replacement is ever attempted."""

    def _commit(base, built, **kwargs):
        raise publication.IndexIntegrityError('injected pre-commit verification failure')

    monkeypatch.setattr(publication, 'commit_generation', _commit)


# ---------------------------------------------------------------------------
# build_workspace_index
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('switched', [False, True], ids=['before-switch', 'after-switch'])
def test_a_scoped_refresh_keeps_the_generation_each_side_of_the_switch(tmp_path, monkeypatch, switched):
    work = _Workspaces(tmp_path, {'ws-a': {'guide.md': _note('Before')}})
    base = work.config.index_path
    before = pointer.read_pointer(base)
    work.write('ws-a', 'guide.md', _note('After'))
    if switched:
        _flip_then_fail_commit(monkeypatch)
        error = publication.PointerDurabilityError
    else:
        _fail_before_commit(monkeypatch)
        error = publication.IndexIntegrityError

    with pytest.raises(error):
        rebuild.rebuild_index(work.config, load_registry(), workspace_id='ws-a')

    served = pointer.read_pointer(base)
    assert served.generation == before.generation + int(switched)
    with closing(connections.open_db_readonly(served.path)) as conn:
        assert conn.execute('SELECT COUNT(*) FROM chunks WHERE workspace_id = ?', ('ws-a',)).fetchone()[0] == 1
    assert pointer.generation_path(base, before.generation + 1).is_file()
