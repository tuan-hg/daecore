"""Tests for `daecore ui --demo` query log seeding (cli._seed_demo_queries).

The seeder resolves chunk_ids from the live index and synthesizes 30
queries spread over 7 days. These tests fixture a tiny in-memory index
with 5 chunks and lock the output schema + distribution behavior so
screenshot reproducibility doesn't regress silently.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path


def _stub_deps():
    if 'sqlite_vec' not in sys.modules:
        m = types.ModuleType('sqlite_vec')
        m.load = lambda _c: None
        m.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = m


_stub_deps()

from daecore import cli  # noqa: E402


class _Args:
    """Minimal argparse.Namespace stand-in for `_load_config`."""

    def __init__(self, config_path: Path | None = None):
        self.config = str(config_path) if config_path else None


def _build_index_with_chunks(db_path: Path, n: int) -> None:
    """Create a fresh DB at `db_path` and insert `n` synthetic chunks.

    Bypasses storage.insert_chunk because the seeder only needs the
    `chunks` table — vec_chunks/chunks_fts/refs aren't read by
    `_seed_demo_queries`'s SELECT.
    """
    import sqlite3
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            'CREATE TABLE IF NOT EXISTS chunks ('
            'id TEXT PRIMARY KEY, source TEXT NOT NULL, source_path TEXT, '
            'section_path TEXT, content TEXT NOT NULL, date TEXT, type TEXT, '
            'title TEXT, metadata TEXT, created_at INTEGER NOT NULL, '
            'updated_at INTEGER NOT NULL)'
        )
        for i in range(n):
            conn.execute(
                'INSERT INTO chunks (id, source, source_path, section_path, '
                'content, date, type, title, metadata, created_at, updated_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    f'chunk-{i:03d}',
                    'lessons' if i % 2 == 0 else 'errors',
                    f'docs/agents/logs/seed-{i}.md',
                    f'## section-{i}',
                    f'body {i}',
                    '2026-04-30',
                    'note',
                    f'Title {i}',
                    '{}',
                    0,
                    0,
                ),
            )
        conn.commit()
    finally:
        conn.close()


class _IsolatedEnv:
    """Redirect DAECORE_INDEX + DAECORE_QUERY_LOG_PATH to tmpfiles."""

    def __enter__(self):
        self.dir = tempfile.mkdtemp(prefix='daecore-seed-')
        self.index_path = Path(self.dir) / 'index.db'
        self.log_path = Path(self.dir) / 'queries.jsonl'
        self._prev_idx = os.environ.get('DAECORE_INDEX')
        self._prev_log = os.environ.get('DAECORE_QUERY_LOG_PATH')
        os.environ['DAECORE_INDEX'] = str(self.index_path)
        os.environ['DAECORE_QUERY_LOG_PATH'] = str(self.log_path)
        return self

    def __exit__(self, *exc):
        for k, prev in (('DAECORE_INDEX', self._prev_idx), ('DAECORE_QUERY_LOG_PATH', self._prev_log)):
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
        try:
            for f in Path(self.dir).rglob('*'):
                if f.is_file():
                    f.unlink()
            Path(self.dir).rmdir()
        except OSError:
            pass


class SeedDemoQueriesTests(unittest.TestCase):
    def test_skips_when_index_missing(self):
        with _IsolatedEnv() as env:
            self.assertFalse(env.index_path.exists())
            cli._seed_demo_queries(_Args())
            # No log written when there's no index — we don't fabricate
            # chunk_ids.
            self.assertFalse(env.log_path.exists())

    def test_writes_30_entries_with_valid_schema(self):
        with _IsolatedEnv() as env:
            _build_index_with_chunks(env.index_path, n=5)
            cli._seed_demo_queries(_Args())
            self.assertTrue(env.log_path.exists())

            lines = env.log_path.read_text(encoding='utf-8').splitlines()
            self.assertEqual(len(lines), 30, 'seeder should write exactly 30 entries')

            for line in lines:
                entry = json.loads(line)
                self.assertIn('id', entry)
                self.assertIn('ts', entry)
                self.assertIn('tool', entry)
                self.assertIn('query', entry)
                self.assertIn('chunk_count', entry)
                self.assertIn('duration_ms', entry)
                self.assertIn('cache_hit', entry)
                self.assertIn('chunks', entry)
                self.assertGreaterEqual(len(entry['chunks']), 2)
                self.assertLessEqual(len(entry['chunks']), 5)
                for c in entry['chunks']:
                    self.assertIn('chunk_id', c)
                    self.assertTrue(c['chunk_id'].startswith('chunk-'))
                    self.assertIn('source', c)
                    self.assertIn('source_path', c)
                    self.assertIn('score', c)
                    self.assertIn('score_layers', c)

    def test_includes_prepare_context_for_path_renderer(self):
        # UI_DESIGN §14a: prepare_context renders queries as file paths,
        # not text. The demo set must include at least one such row so
        # screenshots exercise the discriminant.
        with _IsolatedEnv() as env:
            _build_index_with_chunks(env.index_path, n=5)
            cli._seed_demo_queries(_Args())
            tools = {json.loads(line)['tool'] for line in env.log_path.read_text().splitlines()}
            self.assertIn(
                'prepare_context',
                tools,
                'prepare_context must appear at least once for the path-renderer demo',
            )

    def test_timestamps_span_last_seven_days(self):
        with _IsolatedEnv() as env:
            _build_index_with_chunks(env.index_path, n=5)
            cli._seed_demo_queries(_Args())
            now = datetime.now(UTC)
            seven_days_ago = now - timedelta(days=7)
            for line in env.log_path.read_text().splitlines():
                entry = json.loads(line)
                ts = datetime.fromisoformat(entry['ts'].replace('Z', '+00:00'))
                # Loose bounds: >=7d span allowed, future events disallowed.
                self.assertLessEqual(ts, now + timedelta(seconds=1))
                self.assertGreaterEqual(ts, seven_days_ago - timedelta(seconds=1))

    def test_is_deterministic(self):
        # Reproducibility for screenshots: two seeded runs against the
        # same index produce the same queries (modulo timestamp drift,
        # which uses datetime.now()). We check tool ordering and chunk
        # picks, both seeded by the random.Random(0xDEAD_BEEF).
        with _IsolatedEnv() as env:
            _build_index_with_chunks(env.index_path, n=5)
            cli._seed_demo_queries(_Args())
            tools_a = [json.loads(line)['tool'] for line in env.log_path.read_text().splitlines()]
            chunks_a = [
                tuple(c['chunk_id'] for c in json.loads(line)['chunks'])
                for line in env.log_path.read_text().splitlines()
            ]

        with _IsolatedEnv() as env:
            _build_index_with_chunks(env.index_path, n=5)
            cli._seed_demo_queries(_Args())
            tools_b = [json.loads(line)['tool'] for line in env.log_path.read_text().splitlines()]
            chunks_b = [
                tuple(c['chunk_id'] for c in json.loads(line)['chunks'])
                for line in env.log_path.read_text().splitlines()
            ]

        self.assertEqual(tools_a, tools_b)
        self.assertEqual(chunks_a, chunks_b)


if __name__ == '__main__':
    unittest.main()
