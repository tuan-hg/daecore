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
        from daecore.memory.schema import (
            MemoryTier,
            memory_id,
            tier_for_content_types,
        )
        from daecore.memory.store import (
            TIER_CONTENT_BYTE_LIMITS,
            _constrain_content,
        )

        content = 'A reusable observation about decay correctness.'
        types_in = ['observation']

        resolved_tier = tier_for_content_types(types_in)
        constrained, _ = _constrain_content(content, TIER_CONTENT_BYTE_LIMITS[resolved_tier])
        expected = memory_id(constrained)

        resolved_tier_2 = MemoryTier(resolved_tier)
        constrained_2, _ = _constrain_content(
            content, TIER_CONTENT_BYTE_LIMITS[resolved_tier_2],
        )
        server_computed = memory_id(constrained_2)

        assert server_computed == expected, (
            'server-side id must equal MemoryStore-side id so supersede_memory + '
            'get() succeed after the drainer runs'
        )

    def test_remember_id_round_trips_through_canonical_commit(self, tmp_path):
        """The acknowledged id resolves immediately from the canonical store."""
        from daecore.memory.schema import (
            memory_id,
            tier_for_content_types,
        )
        from daecore.memory.store import (
            TIER_CONTENT_BYTE_LIMITS,
            MemoryStore,
            _constrain_content,
        )

        content = 'durable observation for round-trip test'
        types_in = ['observation']

        tier = tier_for_content_types(types_in)
        constrained, _ = _constrain_content(content, TIER_CONTENT_BYTE_LIMITS[tier])
        server_id = memory_id(constrained)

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
        from daecore.memory.schema import memory_id, tier_for_content_types
        from daecore.memory.store import (
            TIER_CONTENT_BYTE_LIMITS,
            _constrain_content,
        )

        content = 'idempotent observation'
        tier = tier_for_content_types(['observation'])
        constrained, _ = _constrain_content(content, TIER_CONTENT_BYTE_LIMITS[tier])

        a = memory_id(constrained)
        b = memory_id(constrained)
        assert a == b


class PerSourceProjectionLeakTests:
    def test_search_source_body_does_not_add_pending_memory(self):
        """Corpus source recall must not union pending memory obligations."""
        src = (ROOT / 'src' / 'daecore' / 'server' / 'search.py').read_text(encoding='utf-8')
        start = src.find('def _search_source(')
        assert start >= 0
        end = src.find('def _search_corpus(', start)
        assert end > start
        body = src[start:end]
        assert 'pending_projection' not in body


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

class ScannerFlagPersistenceTests:
    def test_memory_store_persists_scanner_flagged_to_metadata(self, tmp_path):
        """MemoryStore.remember(scanner_flagged=True) sets metadata.scanner_flagged=True."""
        from daecore.memory.store import MemoryStore

        store = MemoryStore(tmp_path)
        record = store.remember(
            content='flagged content for persistence test',
            content_types=['observation'],
            scanner_flagged=True,
        )

        assert record.metadata.get('scanner_flagged') is True


class WarmupNonBlockingTests:
    def test_cli_source_spawns_warmup_on_thread(self):
        """The delegated serve lifecycle hands warmup to a daemon thread."""
        src = (ROOT / 'src' / 'daecore' / 'cli' / 'daemon_commands.py').read_text(encoding='utf-8')
        start = src.find('def _cmd_serve_with_lifecycle_lease(')
        assert start >= 0
        end = src.find('\ndef ', start + 1)
        body = src[start:end] if end > 0 else src[start:]

        assert 'target=_preflight_warmup' in body, (
            'the serve lifecycle must hand warmup to a background thread so a cold '
            'model load cannot exceed the launcher readiness budget'
        )
        direct_call_lines = [
            ln for ln in body.splitlines()
            if ln.strip().startswith(('_preflight_warmup(', '_preflight_embed_warmup('))
        ]
        assert not direct_call_lines
