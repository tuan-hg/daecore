"""Workspace identity projection regressions."""
from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _stub_sqlite_vec():
    if 'sqlite_vec' not in sys.modules:
        mod = types.ModuleType('sqlite_vec')
        mod.load = lambda _conn: None
        mod.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = mod


_stub_sqlite_vec()


class WorkspaceIdOnRowTests:
    def test_to_searcher_row_includes_workspace_id(self, tmp_path):
        from daecore.memory.index_projection import record_to_chunk
        from daecore.memory.store import MemoryStore

        record = MemoryStore(tmp_path).remember(
            'hello from a workspace', workspace_id='ws-repo-a',
        ).record
        row = record_to_chunk(record)
        assert row.get('workspace_id') == 'ws-repo-a'

    def test_to_searcher_row_workspace_id_none_passes_through(self, tmp_path):
        from daecore.memory.index_projection import record_to_chunk
        from daecore.memory.store import MemoryStore

        record = MemoryStore(tmp_path).remember('no workspace').record
        row = record_to_chunk(record)
        assert 'workspace_id' in row
        assert row['workspace_id'] is None
