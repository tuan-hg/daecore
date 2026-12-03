from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest

from daecore.storage.index import connections
from tests._helpers.model_stubs import model_free_release_stack as _stub_embedder
from tests._helpers.watching import apply_file_turn
from tests.indexing.test_ledger_candidate import _Workspaces

pytestmark = pytest.mark.usefixtures('held_decoder', 'index_and_store_write_authority', 'model_free_release')
_WSID = 'ws-a'
BODY_A = 'A note with enough material for indexing.'


def _html(heading: str, body: str) -> str:
    return f'<html><body><h2>{heading}</h2><p>{body}</p></body></html>'


def _workspace(repo):
    # A native document keeps the parser path and its passage geometry; text formats are packed.
    work = _Workspaces(repo, {_WSID: {'notes.html': _html('Small', BODY_A).encode()}})
    return work.workspace(_WSID).config, work.roots[_WSID] / 'docs/notes.html'



def test_delta_refuses_index_without_geometry_version_metadata(
    tmp_path: Path,
    index_and_store_write_authority,
) -> None:
    config, source = _workspace(tmp_path)
    conn = connections.open_db(str(config.index_path))
    try:
        conn.execute("DELETE FROM daecore_meta WHERE key = 'geometry_version'")
        conn.commit()
    finally:
        conn.close()
    source.write_text("## Changed\n\nchanged body\n", encoding="utf-8")

    with _stub_embedder():
        assert apply_file_turn(config, source) == 'contract'
    with closing(connections.open_db_readonly(config.index_path)) as conn:
        assert conn.execute('SELECT COUNT(*) FROM chunks WHERE workspace_id=?', (_WSID,)).fetchone()[0] == 1


def test_deletion_delta_refuses_index_without_geometry_version_metadata(
    tmp_path: Path,
    index_and_store_write_authority,
) -> None:
    config, source = _workspace(tmp_path)
    conn = connections.open_db(str(config.index_path))
    try:
        conn.execute("DELETE FROM daecore_meta WHERE key = 'geometry_version'")
        conn.commit()
    finally:
        conn.close()
    source.unlink()

    with _stub_embedder():
        assert apply_file_turn(config, source) == 'contract'
    with closing(connections.open_db_readonly(config.index_path)) as conn:
        assert conn.execute('SELECT COUNT(*) FROM chunks WHERE workspace_id=?', (_WSID,)).fetchone()[0] == 1
