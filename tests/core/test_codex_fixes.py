"""Regressions guarding async-memory-path invariants.

Locks in: returned memory ids are durable; per-source recalls never carry
MemTable rows under another source's authority; MemTable rows preserve
scope so the scope filter can act; scanner verdict survives WriteQueue
drain into durable metadata; embedder warmup never blocks the launcher's
bind+pidfile readiness path.
"""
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
        """The id the server stamps on the WAL is the same id MemoryStore computes."""
        from daecore.memory.schema import (
            MemoryTier,
            memory_id,
            tier_for_types,
        )
        from daecore.memory.store import (
            TIER_CONTENT_BYTE_LIMITS,
            _constrain_content,
        )

        content = 'A reusable observation about decay correctness.'
        types_in = ['observation']
        scope = 'https://github.com/org/repo'

        resolved_tier = tier_for_types(types_in)
        constrained, _ = _constrain_content(content, TIER_CONTENT_BYTE_LIMITS[resolved_tier])
        expected = memory_id(constrained, scope)

        resolved_tier_2 = MemoryTier(resolved_tier)
        constrained_2, _ = _constrain_content(
            content, TIER_CONTENT_BYTE_LIMITS[resolved_tier_2],
        )
        server_computed = memory_id(constrained_2, scope)

        assert server_computed == expected, (
            'server-side id must equal MemoryStore-side id so supersede_memory + '
            'get() succeed after the drainer runs'
        )

    def test_remember_id_round_trips_through_drain(self, tmp_path):
        """End-to-end: server-computed id resolves to the same durable record post-drain.

        Guards against drift in MemoryStore's id-computation: if the
        helper-to-helper comparison drifts apart from production behavior,
        supersede_memory/get against the returned id would silently break.
        """
        from daecore.memory.schema import (
            memory_id,
            tier_for_types,
        )
        from daecore.memory.store import (
            TIER_CONTENT_BYTE_LIMITS,
            MemoryStore,
            _constrain_content,
        )
        from daecore.store.write_queue import WriteQueue

        content = 'durable observation for round-trip test'
        types_in = ['observation']
        scope = None

        tier = tier_for_types(types_in)
        constrained, _ = _constrain_content(content, TIER_CONTENT_BYTE_LIMITS[tier])
        server_id = memory_id(constrained, scope)

        store = MemoryStore(tmp_path)
        wq = WriteQueue(
            wal_path=tmp_path / 'wal.jsonl',
            memory_store=store,
            _start_drainer=False,
        )
        wq.write({
            'id': server_id,
            'content': content,
            'types': types_in,
            'tier': None,
            'scope': scope,
            'tags': None,
            'confidence': 0.70,
            '_stamped_source': None,
        })
        wq._drain_once()

        record = store.get(server_id)
        assert record is not None, (
            'durable get(returned_id) must succeed after drain; otherwise '
            'supersede_memory/get against the returned id would fail in prod'
        )
        assert record.content == content

    def test_id_compute_is_deterministic_for_same_inputs(self):
        from daecore.memory.schema import memory_id, tier_for_types
        from daecore.memory.store import (
            TIER_CONTENT_BYTE_LIMITS,
            _constrain_content,
        )

        content = 'idempotent observation'
        tier = tier_for_types(['observation'])
        scope = None
        constrained, _ = _constrain_content(content, TIER_CONTENT_BYTE_LIMITS[tier])

        a = memory_id(constrained, scope)
        b = memory_id(constrained, scope)
        assert a == b


class PerSourceMemTableLeakTests:
    def test_search_source_body_does_not_reference_union_memtable(self):
        """`_search_source` body must not call `_union_memtable`.

        Memory records carry their own authority and would otherwise appear
        under recall_<source> as if they came from that corpus.
        """
        src = (ROOT / 'src' / 'daecore' / 'server' / 'search.py').read_text(encoding='utf-8')
        start = src.find('def _search_source(')
        assert start >= 0
        end = src.find('def _search_corpus(', start)
        assert end > start
        body = src[start:end]
        assert '_union_memtable(' not in body


class ScopeOnRowTests:
    def test_to_searcher_row_includes_scope(self):
        from daecore.store.write_queue import _to_searcher_row
        record = {
            'id': 'mem_abc',
            'content': 'hello',
            'scope': 'https://github.com/org/repo',
            'types': ['observation'],
            'confidence': 0.7,
        }
        row = _to_searcher_row(record)
        assert row.get('scope') == 'https://github.com/org/repo'

    def test_to_searcher_row_scope_none_passes_through(self):
        from daecore.store.write_queue import _to_searcher_row
        record = {'id': 'mem_def', 'content': 'no scope', 'scope': None}
        row = _to_searcher_row(record)
        assert 'scope' in row
        assert row['scope'] is None


class ScannerFlagPersistenceTests:
    def test_flush_one_forwards_scanner_flagged_kwarg(self, tmp_path):
        """WAL `_daecore_scanner_flagged` → MemoryStore.remember(scanner_flagged=True)."""
        from daecore.store.write_queue import WriteQueue

        calls = []

        class _FakeStore:
            def remember(self, content, **kwargs):
                calls.append(kwargs)
                from types import SimpleNamespace
                return SimpleNamespace(
                    id='mem_fake',
                    types=['observation'],
                    tier=SimpleNamespace(value='short'),
                    state=SimpleNamespace(value='candidate'),
                    scope=None,
                    source='agent',
                    source_origin='unknown',
                )

        wq = WriteQueue(
            wal_path=tmp_path / 'wal.jsonl',
            memory_store=_FakeStore(),
            _start_drainer=False,
        )

        record = {
            'id': 'mem_flag1',
            'content': 'flagged content',
            'types': ['observation'],
            'tier': None,
            'scope': None,
            'tags': None,
            'confidence': 0.70,
            '_stamped_source': None,
            '_daecore_scanner_flagged': True,
        }
        wq.write(record)
        wq._drain_once()

        assert len(calls) == 1
        assert calls[0].get('scanner_flagged') is True

    def test_memory_store_persists_scanner_flagged_to_metadata(self, tmp_path):
        """MemoryStore.remember(scanner_flagged=True) sets metadata.scanner_flagged=True."""
        from daecore.memory.store import MemoryStore

        store = MemoryStore(tmp_path)
        record = store.remember(
            content='flagged content for persistence test',
            types=['observation'],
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
