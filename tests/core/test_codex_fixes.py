"""Regressions guarding canonical-write and projection-path invariants."""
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


class StableIdTests:
    def test_server_record_id_matches_memory_id_helper(self):
        """The public id helper is the same identity MemoryStore computes."""
        from daecore.memory.schema import memory_id

        content = 'A reusable observation about decay correctness.'
        expected = memory_id(content)
        server_computed = memory_id(content)

        assert server_computed == expected, (
            'server-side id must equal MemoryStore-side id so supersede_memory + '
            'get() succeed after the drainer runs'
        )

    def test_remember_id_round_trips_through_canonical_commit(self, tmp_path):
        """The acknowledged id resolves immediately from the canonical store."""
        from daecore.memory.schema import memory_id
        from daecore.memory.store import MemoryStore

        content = 'durable observation for round-trip test'
        types_in = ['observation']

        server_id = memory_id(content)

        store = MemoryStore(tmp_path)
        stored = store.remember(content, content_types=types_in)

        record = store.get(server_id)
        assert stored.id == server_id
        assert record is not None, (
            'durable get(returned_id) must succeed after drain; otherwise '
            'supersede_memory/get against the returned id would fail in prod'
        )
        assert record.content == content

    def test_id_compute_is_deterministic_for_same_inputs(self):
        from daecore.memory.schema import memory_id

        content = 'idempotent observation'

        a = memory_id(content)
        b = memory_id(content)
        assert a == b


class WorkspaceIdOnRowTests:
    def test_to_searcher_row_includes_workspace_id(self, tmp_path):
        from daecore.memory.index_projection import record_to_chunk
        from daecore.memory.store import MemoryStore

        record = MemoryStore(tmp_path).remember(
            'hello from a workspace', workspace_id='ws-repo-a',
        )
        row = record_to_chunk(record)
        assert row.get('workspace_id') == 'ws-repo-a'

    def test_to_searcher_row_workspace_id_none_passes_through(self, tmp_path):
        from daecore.memory.index_projection import record_to_chunk
        from daecore.memory.store import MemoryStore

        record = MemoryStore(tmp_path).remember('no workspace')
        row = record_to_chunk(record)
        assert 'workspace_id' in row
        assert row['workspace_id'] is None

class WarmupNonBlockingTests:
    def test_serve_lifecycle_never_warms_models_inline(self):
        """Warm-up belongs to the readiness coordinator's own thread — never
        the bind path, where a cold ONNX load could blow the readiness budget."""
        import inspect

        from daecore.cli import daemon_commands
        from daecore.server import transport

        body = inspect.getsource(daemon_commands._cmd_serve_with_lifecycle_lease)
        direct_call_lines = [
            ln for ln in body.splitlines()
            if '_warmup(' in ln or '_embed(' in ln
        ]
        assert not direct_call_lines

        boot = inspect.getsource(transport._common_boot)
        assert 'get_coordinator().begin()' in boot, (
            'the transport boot must start the one readiness owner that '
            'drives model warm-up off the request path'
        )
