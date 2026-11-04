"""Workspace identity projection regressions."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore.memory.records.authorship import MemoryAuthor
from tests._helpers.memory_store import store_config

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class WorkspaceIdOnRowTests:
    def test_to_searcher_row_includes_workspace_id(self, tmp_path):
        from daecore.memory.index_projection import record_to_chunk
        from daecore.memory.store import MemoryStore

        record = MemoryStore(store_config(tmp_path)).remember(
            'hello from a workspace', author=MemoryAuthor(workspace_id='ws-repo-a'),
        ).record
        row = record_to_chunk(record)
        assert row.get('workspace_id') == 'ws-repo-a'

    def test_to_searcher_row_workspace_id_none_passes_through(self, tmp_path):
        from daecore.memory.index_projection import record_to_chunk
        from daecore.memory.store import MemoryStore

        record = MemoryStore(store_config(tmp_path)).remember('no workspace').record
        row = record_to_chunk(record)
        assert 'workspace_id' in row
        assert row['workspace_id'] is None
