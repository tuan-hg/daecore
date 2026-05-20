"""Tests for daecore.query_log: append, retention, read, truncate."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from daecore.observability import query_log


class _IsolatedLog:
    """Context manager: redirect query/candidate logs to temp files."""
    def __enter__(self):
        self.tmp = Path(tempfile.mktemp(suffix='.jsonl'))
        self.candidates = Path(tempfile.mktemp(suffix='.candidates.jsonl'))
        self._prev = os.environ.get('DAECORE_QUERY_LOG_PATH')
        self._prev_candidates = os.environ.get('DAECORE_EVAL_CANDIDATES_PATH')
        os.environ['DAECORE_QUERY_LOG_PATH'] = str(self.tmp)
        os.environ['DAECORE_EVAL_CANDIDATES_PATH'] = str(self.candidates)
        return self.tmp
    def __exit__(self, *exc):
        if self.tmp.exists():
            self.tmp.unlink()
        if self.candidates.exists():
            self.candidates.unlink()
        if self._prev is None:
            os.environ.pop('DAECORE_QUERY_LOG_PATH', None)
        else:
            os.environ['DAECORE_QUERY_LOG_PATH'] = self._prev
        if self._prev_candidates is None:
            os.environ.pop('DAECORE_EVAL_CANDIDATES_PATH', None)
        else:
            os.environ['DAECORE_EVAL_CANDIDATES_PATH'] = self._prev_candidates


class AppendTests(unittest.TestCase):
    def test_append_writes_one_line_per_call(self):
        with _IsolatedLog() as path:
            query_log.append_recall(
                tool='recall_lessons', query='x', results=[], duration_ms=10,
            )
            query_log.append_recall(
                tool='recall_errors', query='y', results=[], duration_ms=20,
            )
            self.assertEqual(len(path.read_text().splitlines()), 2)

    def test_append_disabled_returns_none(self):
        os.environ['DAECORE_QUERY_LOG'] = '0'
        try:
            with _IsolatedLog() as path:
                rv = query_log.append_recall(
                    tool='r', query='q', results=[], duration_ms=1,
                )
                self.assertIsNone(rv)
                self.assertFalse(path.exists())
        finally:
            os.environ.pop('DAECORE_QUERY_LOG')

    def test_chunks_projected_to_schema_shape(self):
        with _IsolatedLog():
            query_log.append_recall(
                tool='recall_lessons',
                query='stripe webhook',
                results=[{
                    'chunk_id': 'abc123',
                    'source': 'lessons',
                    'source_path': 'docs/x.md',
                    'section_path': '## stripe',
                    'score': 0.91,
                }],
                duration_ms=47,
                cache_hit=False,
            )
            entries, _ = query_log.read_entries()
            self.assertEqual(len(entries), 1)
            chunks = entries[0]['chunks']
            self.assertEqual(chunks[0]['chunk_id'], 'abc123')
            self.assertEqual(chunks[0]['source'], 'lessons')
            self.assertEqual(chunks[0]['score'], 0.91)
            self.assertEqual(chunks[0]['score_layers'], {'final': 0.91})

    def test_append_records_agent_runtime_and_session(self):
        # ADR Decision 5: producer attribution stamped at the call site.
        # Both agent_runtime and agent_session must round-trip into the entry.
        with _IsolatedLog() as path:
            query_log.append_recall(
                tool='recall_lessons',
                query='ledger reversal',
                results=[],
                duration_ms=12,
                agent_runtime='claude-code',
                agent_session='sess-abc-123',
            )
            entry = json.loads(path.read_text().splitlines()[0])
            self.assertEqual(entry['agent_runtime'], 'claude-code')
            self.assertEqual(entry['agent_session'], 'sess-abc-123')

    def test_append_omits_attribution_fields_when_not_provided(self):
        # Pre-Phase-1 entries on disk lack `agent_runtime`/`agent_session`;
        # the writer must not synthesize them when the caller doesn't supply
        # values, so existing telemetry tooling that keys on field-presence
        # keeps working.
        with _IsolatedLog() as path:
            query_log.append_recall(
                tool='recall_lessons', query='q', results=[], duration_ms=1,
            )
            entry = json.loads(path.read_text().splitlines()[0])
            self.assertNotIn('agent_runtime', entry)
            self.assertNotIn('agent_session', entry)

    def test_zero_result_recall_mines_eval_candidate(self):
        with _IsolatedLog():
            query_log.append_recall(
                tool='recall_lessons',
                query='missing migration trap',
                results=[],
                duration_ms=14,
                max_results=5,
                agent_runtime='codex-cli',
                agent_session='sess-1',
            )
            candidates, total = query_log.read_eval_candidates()
            self.assertEqual(total, 1)
            self.assertEqual(candidates[0]['state'], 'candidate')
            self.assertEqual(candidates[0]['source'], 'auto_weak_recall_signal')
            self.assertEqual(candidates[0]['signals'][0]['reason'], 'zero_results')
            self.assertFalse(candidates[0]['promotion']['eligible'])
            self.assertEqual(candidates[0]['agent_runtime'], 'codex-cli')

    def test_strong_recall_does_not_mine_eval_candidate(self):
        with _IsolatedLog():
            query_log.append_recall(
                tool='recall_lessons',
                query='known ledger trap',
                results=[{
                    'chunk_id': 'c1',
                    'source': 'lessons',
                    'source_path': 'docs/lessons.md',
                    'section_path': '## ledger',
                    'score': 0.92,
                }],
                duration_ms=8,
                max_results=1,
            )
            candidates, total = query_log.read_eval_candidates()
            self.assertEqual(total, 0)
            self.assertEqual(candidates, [])

    def test_low_score_and_ambiguous_recall_mines_one_deduped_candidate(self):
        with _IsolatedLog():
            for _ in range(2):
                query_log.append_recall(
                    tool='recall_rules',
                    query='state machine rollback edge',
                    results=[
                        {'chunk_id': 'c1', 'source': 'rules', 'score': 0.24},
                        {'chunk_id': 'c2', 'source': 'rules', 'score': 0.23},
                    ],
                    duration_ms=11,
                    max_results=5,
                )
            candidates, total = query_log.read_eval_candidates()
            self.assertEqual(total, 1)
            reasons = {signal['reason'] for signal in candidates[0]['signals']}
            self.assertIn('low_top_score', reasons)
            self.assertIn('ambiguous_top_scores', reasons)
            self.assertIn('underfilled_results', reasons)
            self.assertEqual(candidates[0]['occurrence_count'], 2)

    def test_eval_candidate_mining_can_be_disabled(self):
        os.environ['DAECORE_EVAL_CANDIDATES'] = '0'
        try:
            with _IsolatedLog():
                query_log.append_recall(
                    tool='recall_lessons',
                    query='missing migration trap',
                    results=[],
                    duration_ms=14,
                )
                _candidates, total = query_log.read_eval_candidates()
                self.assertEqual(total, 0)
        finally:
            os.environ.pop('DAECORE_EVAL_CANDIDATES', None)


class ReadEntriesTests(unittest.TestCase):
    def _seed(self, path: Path, entries: list[dict]):
        with open(path, 'w', encoding='utf-8') as f:
            for e in entries:
                f.write(json.dumps(e))
                f.write('\n')

    def test_filter_by_source(self):
        with _IsolatedLog() as path:
            self._seed(path, [
                {'id': 'q1', 'ts': '2026-04-30T10:00:00.000Z', 'tool': 'recall_lessons',
                 'query': 'a', 'chunks': [{'chunk_id': 'c1', 'source': 'lessons'}]},
                {'id': 'q2', 'ts': '2026-04-30T10:01:00.000Z', 'tool': 'recall_errors',
                 'query': 'b', 'chunks': [{'chunk_id': 'c2', 'source': 'errors'}]},
            ])
            entries, total = query_log.read_entries(source='lessons')
            self.assertEqual(total, 1)
            self.assertEqual(entries[0]['id'], 'q1')

    def test_filter_by_time_range(self):
        with _IsolatedLog() as path:
            self._seed(path, [
                {'id': 'q1', 'ts': '2026-04-29T00:00:00.000Z', 'tool': 't', 'query': 'a',
                 'chunks': []},
                {'id': 'q2', 'ts': '2026-04-30T00:00:00.000Z', 'tool': 't', 'query': 'b',
                 'chunks': []},
                {'id': 'q3', 'ts': '2026-05-01T00:00:00.000Z', 'tool': 't', 'query': 'c',
                 'chunks': []},
            ])
            since = datetime(2026, 4, 30, tzinfo=UTC)
            entries, total = query_log.read_entries(since=since)
            self.assertEqual(total, 2)
            self.assertEqual([e['id'] for e in entries], ['q3', 'q2'])  # newest-first

    def test_pagination(self):
        with _IsolatedLog() as path:
            self._seed(path, [
                {'id': f'q{i}', 'ts': f'2026-04-30T10:{i:02d}:00.000Z', 'tool': 't',
                 'query': str(i), 'chunks': []}
                for i in range(20)
            ])
            entries, total = query_log.read_entries(limit=5, offset=0)
            self.assertEqual(total, 20)
            self.assertEqual(len(entries), 5)
            entries2, _ = query_log.read_entries(limit=5, offset=15)
            self.assertEqual(len(entries2), 5)


class PruneStaleTests(unittest.TestCase):
    def _seed(self, path: Path, entries: list[dict]):
        with open(path, 'w', encoding='utf-8') as f:
            for e in entries:
                f.write(json.dumps(e))
                f.write('\n')

    def test_drops_old_entries_keeps_recent(self):
        with _IsolatedLog() as path:
            now = datetime.now(UTC)
            old = now - timedelta(days=40)
            recent = now - timedelta(days=5)
            self._seed(path, [
                {'id': 'old', 'ts': old.isoformat().replace('+00:00', 'Z'),
                 'tool': 't', 'query': 'a', 'chunks': []},
                {'id': 'recent', 'ts': recent.isoformat().replace('+00:00', 'Z'),
                 'tool': 't', 'query': 'b', 'chunks': []},
            ])
            dropped = query_log.prune_stale()
            self.assertEqual(dropped, 1)
            entries, _ = query_log.read_entries()
            self.assertEqual([e['id'] for e in entries], ['recent'])

    def test_idempotent(self):
        with _IsolatedLog() as path:
            now = datetime.now(UTC)
            old = now - timedelta(days=40)
            self._seed(path, [
                {'id': 'old', 'ts': old.isoformat().replace('+00:00', 'Z'),
                 'tool': 't', 'query': 'a', 'chunks': []},
            ])
            self.assertEqual(query_log.prune_stale(), 1)
            self.assertEqual(query_log.prune_stale(), 0)  # second pass: nothing left


class TruncateTests(unittest.TestCase):
    def test_truncate_clears_file(self):
        with _IsolatedLog() as path:
            query_log.append_recall(
                tool='r', query='q', results=[], duration_ms=1,
            )
            self.assertGreater(path.stat().st_size, 0)
            self.assertTrue(query_log.truncate())
            self.assertEqual(path.stat().st_size, 0)

    def test_truncate_when_missing_succeeds(self):
        with _IsolatedLog():
            self.assertTrue(query_log.truncate())


if __name__ == '__main__':
    unittest.main()
