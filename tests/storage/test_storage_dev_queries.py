"""Tests for :mod:`daecore.storage.dev_queries`.

The demo-seed helper drives ``daecore console --demo``. Pin three contracts:

  - Refusal modes when the index is absent or empty.
  - Deterministic output for a given ``seed`` so screenshot reproducibility
    holds across runs.
  - Output is well-formed JSONL with the chunk-shape the UI expects.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Stub sqlite_vec so `from daecore.storage import open_db` does not fail
# at module import in environments without the C extension.
import types  # noqa: E402

if 'sqlite_vec' not in sys.modules:
    m = types.ModuleType('sqlite_vec')
    m.load = lambda _c: None
    m.serialize_float32 = lambda v: v
    sys.modules['sqlite_vec'] = m

from daecore.storage import open_db  # noqa: E402
from daecore.storage.dev_queries import (  # noqa: E402
    SeedDemoResult,
    seed_demo_queries,
)


def _make_index_with_chunks(path: Path, n: int) -> None:
    """Build a minimal chunks table with ``n`` rows the seeder can sample."""
    conn = open_db(path)
    try:
        conn.execute(
            'CREATE TABLE IF NOT EXISTS chunks ('
            'id TEXT PRIMARY KEY, source TEXT, source_path TEXT, '
            'section_path TEXT, content TEXT)'
        )
        for i in range(n):
            conn.execute(
                'INSERT INTO chunks(id, source, source_path, section_path, content) '
                'VALUES (?, ?, ?, ?, ?)',
                (
                    f'c{i:04d}',
                    'lessons' if i % 2 == 0 else 'errors',
                    f'docs/note-{i}.md',
                    f'H1/H2 #{i}',
                    f'content body {i}',
                ),
            )
        conn.commit()
    finally:
        conn.close()


class TestSeedDemoQueriesRefusal:
    def test_no_index_returns_no_index_status(self, tmp_path):
        result = seed_demo_queries(
            tmp_path / 'does-not-exist.db',
            tmp_path / 'queries.jsonl',
        )
        assert isinstance(result, SeedDemoResult)
        assert result.status == 'no_index'
        assert result.written == 0
        assert not (tmp_path / 'queries.jsonl').exists()

    def test_empty_index_returns_no_chunks_status(self, tmp_path):
        index_path = tmp_path / 'index.db'
        _make_index_with_chunks(index_path, n=0)
        result = seed_demo_queries(index_path, tmp_path / 'queries.jsonl')
        assert result.status == 'no_chunks'
        assert result.written == 0
        assert not (tmp_path / 'queries.jsonl').exists()


class TestSeedDemoQueriesSuccess:
    def test_writes_count_entries_when_index_has_chunks(self, tmp_path):
        index_path = tmp_path / 'index.db'
        log_path = tmp_path / 'queries.jsonl'
        _make_index_with_chunks(index_path, n=20)
        result = seed_demo_queries(index_path, log_path, count=30)
        assert result.status == 'seeded'
        assert result.written == 30
        lines = log_path.read_text(encoding='utf-8').splitlines()
        assert len(lines) == 30

    def test_appends_rather_than_overwriting(self, tmp_path):
        index_path = tmp_path / 'index.db'
        log_path = tmp_path / 'queries.jsonl'
        _make_index_with_chunks(index_path, n=20)
        log_path.write_text('{"id":"preexisting","ts":"2026-01-01T00:00:00.000Z"}\n')
        result = seed_demo_queries(index_path, log_path, count=5)
        assert result.status == 'seeded'
        lines = log_path.read_text(encoding='utf-8').splitlines()
        assert len(lines) == 6
        assert json.loads(lines[0])['id'] == 'preexisting'

    def test_creates_log_parent_directory(self, tmp_path):
        index_path = tmp_path / 'index.db'
        log_path = tmp_path / 'deep' / 'nested' / 'queries.jsonl'
        _make_index_with_chunks(index_path, n=5)
        result = seed_demo_queries(index_path, log_path, count=3)
        assert result.status == 'seeded'
        assert log_path.exists()


class TestSeedDemoQueriesDeterminism:
    def test_same_seed_produces_same_output(self, tmp_path):
        index_path = tmp_path / 'index.db'
        _make_index_with_chunks(index_path, n=20)
        log_a = tmp_path / 'a.jsonl'
        log_b = tmp_path / 'b.jsonl'
        seed_demo_queries(index_path, log_a, seed=42, count=10)
        seed_demo_queries(index_path, log_b, seed=42, count=10)
        # The timestamp embeds wall-clock, so compare structural fields only.
        a_entries = [json.loads(line) for line in log_a.read_text().splitlines()]
        b_entries = [json.loads(line) for line in log_b.read_text().splitlines()]
        for ea, eb in zip(a_entries, b_entries, strict=True):
            assert ea['tool'] == eb['tool']
            assert ea['query'] == eb['query']
            assert ea['chunk_count'] == eb['chunk_count']
            assert ea['cache_hit'] == eb['cache_hit']
            assert ea['duration_ms'] == eb['duration_ms']
            assert [c['chunk_id'] for c in ea['chunks']] == \
                   [c['chunk_id'] for c in eb['chunks']]

    def test_different_seeds_produce_different_output(self, tmp_path):
        index_path = tmp_path / 'index.db'
        _make_index_with_chunks(index_path, n=20)
        log_a = tmp_path / 'a.jsonl'
        log_b = tmp_path / 'b.jsonl'
        seed_demo_queries(index_path, log_a, seed=1, count=10)
        seed_demo_queries(index_path, log_b, seed=2, count=10)
        a_tools = [json.loads(line)['tool'] for line in log_a.read_text().splitlines()]
        b_tools = [json.loads(line)['tool'] for line in log_b.read_text().splitlines()]
        # 10 picks from 11 templates with different RNG seeds — at least one diff.
        assert a_tools != b_tools


class TestSeedDemoQueriesShape:
    def test_entry_has_all_required_fields(self, tmp_path):
        index_path = tmp_path / 'index.db'
        log_path = tmp_path / 'queries.jsonl'
        _make_index_with_chunks(index_path, n=20)
        seed_demo_queries(index_path, log_path, count=3)
        for line in log_path.read_text().splitlines():
            entry = json.loads(line)
            assert set(entry) >= {
                'id', 'ts', 'tool', 'query', 'chunk_count', 'duration_ms',
                'cache_hit', 'chunks', 'result_schema_version',
                'channel_status',
            }
            assert entry['result_schema_version'] == 2
            assert entry['channel_status']['corpus']['delivered_rows'] == len(
                entry['chunks'],
            )
            assert entry['channel_status']['memory']['attempted'] is False
            assert entry['id'].startswith('q-')
            assert entry['chunk_count'] == len(entry['chunks'])
            for chunk in entry['chunks']:
                assert set(chunk) >= {
                    'chunk_id', 'source', 'source_path', 'section_path',
                    'score', 'score_layers',
                }
                assert 'final' in chunk['score_layers']
                assert chunk['shown'] == 'delivered'
