"""A file edited while a build reads it is indexed as the build captured it."""
import hashlib

import pytest


@pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')
@pytest.mark.parametrize('scope', ['all workspaces', 'one workspace'])
def test_an_edit_undone_during_a_build_never_reaches_the_index(tmp_path, monkeypatch, scope):
    from contextlib import closing

    from daecore.config import load_config
    from daecore.retrieval import file_ingest, rebuild
    from daecore.storage.index import connections, file_ledger
    from daecore.workspace.registry import load_registry
    from tests.indexing.test_file_ingest import _workspaces

    root = _workspaces(tmp_path, **{'ws-a': {'decision.md': b'# Original\n\nFirst version.\n'}})['ws-a']
    config = load_config(repo_root=root)
    note = root / 'docs' / 'decision.md'
    revision = b'# Decision\n\nKeep the checked revision throughout the parse.\n'
    note.write_bytes(revision)
    read = file_ingest.packed_files.read_file
    parsed = []

    def read_during_edit(*args, **kwargs):
        assert kwargs['source_path'] == 'docs/decision.md'
        note.write_bytes(b'# Decision\n\nTransient revision.\n')
        try:
            result = read(*args, **kwargs)
            parsed.append(result.result.document.text)
            return result
        finally:
            note.write_bytes(revision)

    monkeypatch.setattr(file_ingest.packed_files, 'read_file', read_during_edit)
    result = rebuild.rebuild_index(config, load_registry(), workspace_id=None if scope == 'all workspaces' else 'ws-a')
    assert result['generation']
    assert parsed == [revision.decode()]
    with closing(connections.open_db(config.index_path)) as conn:
        row = file_ledger.read_file(conn, 'ws-a', 'docs/decision.md')
    assert row.verdict == 'indexed' and row.stored_fingerprint == hashlib.sha256(revision).hexdigest()
