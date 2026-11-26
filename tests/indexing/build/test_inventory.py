"""A survey and the published index use the same scoped, prefix-free file keys."""
from contextlib import closing
from hashlib import sha256

import pytest

from daecore.storage.index import connections, file_ledger
from tests.indexing.test_ledger_candidate import _note, _Workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')


def test_a_survey_agrees_with_the_published_keys_and_fingerprints_in_each_workspace(tmp_path):
    inputs = {ws: {'shared.md': _note(ws), 'nested/deep.md': _note(ws + ' deep')} for ws in ('ws-a', 'ws-b')}
    work = _Workspaces(tmp_path, inputs)
    with closing(connections.open_db_readonly(work.served_path())) as conn:
        for ws, docs in inputs.items():
            survey = work.workspace(ws).survey()
            assert survey.complete
            keys = {f'docs/{name}': sha256(data).hexdigest() for name, data in docs.items()}
            assert set(survey.files) == set(keys)
            stored = file_ledger.read_files(conn, ws)
            assert {key: row.verdict_fingerprint for key, row in stored.items()} == keys
            assert all((seen.lane, seen.source_name) == (stored[key].lane, stored[key].source_name)
                       for key, seen in survey.files.items())
