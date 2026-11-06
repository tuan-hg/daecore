"""Tests for daecore.query_log: append, retention, and reads."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from daecore.observability import query_log
from tests._helpers.query_log import channel_status, read_query_entries

_TELEMETRY_TEST_KEY = b'k' * 32


def _seal_entries(path: Path, entries: list[dict]) -> None:
    from daecore.observability.telemetry_seal import seal_line

    with open(path, 'w', encoding='utf-8') as f:
        for e in entries:
            f.write(seal_line(json.dumps(e), _TELEMETRY_TEST_KEY))
            f.write('\n')


def _open_entries(path: Path) -> list[dict]:
    from daecore.observability.telemetry_seal import open_line

    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        opened = open_line(line, _TELEMETRY_TEST_KEY)
        assert opened is not None, 'sealed line must open with the pinned key'
        rows.append(json.loads(opened))
    return rows


class _IsolatedLog:
    """Context manager: redirect the query log to a temp file."""
    def __enter__(self):
        from daecore.observability.telemetry_seal import configure_telemetry_key

        configure_telemetry_key(_TELEMETRY_TEST_KEY)
        # A private directory, so no other process can claim the log's name first.
        self.directory = Path(tempfile.mkdtemp())
        self.tmp = self.directory / 'queries.jsonl'
        self._prev = os.environ.get('DAECORE_QUERY_LOG_PATH')
        os.environ['DAECORE_QUERY_LOG_PATH'] = str(self.tmp)
        return self.tmp
    def __exit__(self, *exc):
        from daecore.observability.telemetry_seal import reset_telemetry_key

        reset_telemetry_key()
        shutil.rmtree(self.directory)
        if self._prev is None:
            os.environ.pop('DAECORE_QUERY_LOG_PATH', None)
        else:
            os.environ['DAECORE_QUERY_LOG_PATH'] = self._prev


class AppendTests(unittest.TestCase):
    def test_append_writes_one_line_per_call(self):
        with _IsolatedLog() as path:
            query_log.append_recall(
                tool='recall_risks', query='x', results=[], duration_ms=10,
                channel_status=channel_status(),
            )
            query_log.append_recall(
                tool='recall_handoffs', query='y', results=[], duration_ms=20,
                channel_status=channel_status(),
            )
            self.assertEqual(len(path.read_text().splitlines()), 2)

    def test_retired_environment_switch_does_not_disable_the_writer(self):
        os.environ['DAECORE_QUERY_LOG'] = '0'
        try:
            with _IsolatedLog() as path:
                rv = query_log.append_recall(
                    tool='r', query='q', results=[], duration_ms=1,
                    channel_status=channel_status(),
                )
                self.assertIsNotNone(rv)
                self.assertEqual(_open_entries(path)[0]['query'], 'q')
        finally:
            os.environ.pop('DAECORE_QUERY_LOG')

    def test_chunks_projected_to_schema_shape(self):
        with _IsolatedLog():
            query_log.append_recall(
                tool='recall_risks',
                query='stripe webhook',
                results=[{
                    'chunk_id': 'abc123',
                    'source': 'lessons',
                    'source_path': 'docs/x.md',
                    'section_path': '## stripe',
                    'score': 0.91,
                    'shown': 'delivered',
                }],
                duration_ms=47,
                channel_status=channel_status(corpus=1),
            )
            entries, _ = read_query_entries()
            self.assertEqual(len(entries), 1)
            chunks = entries[0]['chunks']
            self.assertEqual(chunks[0]['chunk_id'], 'abc123')
            self.assertEqual(chunks[0]['source'], 'lessons')
            self.assertEqual(chunks[0]['score'], 0.91)
            self.assertEqual(chunks[0]['score_layers'], {'final': 0.91})

    def test_append_records_agent_runtime_and_session(self):
        # Producer attribution is stamped at the call site.
        # Both agent_runtime and agent_session must round-trip into the entry.
        with _IsolatedLog() as path:
            query_log.append_recall(
                tool='recall_risks',
                query='ledger reversal',
                results=[],
                duration_ms=12,
                channel_status=channel_status(),
                agent_runtime='claude-code',
                agent_session='sess-abc-123',
            )
            entry = _open_entries(path)[0]
            self.assertEqual(entry['agent_runtime'], 'claude-code')
            self.assertEqual(entry['agent_session'], 'sess-abc-123')

    def test_append_omits_attribution_fields_when_not_provided(self):
        # Older entries on disk lack `agent_runtime`/`agent_session`;
        # the writer must not synthesize them when the caller doesn't supply
        # values, so existing telemetry tooling that keys on field-presence
        # keeps working.
        with _IsolatedLog() as path:
            query_log.append_recall(
                tool='recall_risks', query='q', results=[], duration_ms=1,
                channel_status=channel_status(),
            )
            entry = _open_entries(path)[0]
            self.assertNotIn('agent_runtime', entry)
            self.assertNotIn('agent_session', entry)

class RetentionTests(unittest.TestCase):
    """Telemetry is retained indefinitely: no pruner exists, old rows stay."""

    def test_age_pruning_is_retired(self):
        self.assertFalse(hasattr(query_log, 'prune_stale'))
        self.assertFalse(hasattr(query_log, 'RETENTION_DAYS'))

    def test_entries_far_older_than_any_window_remain_readable(self):
        with _IsolatedLog() as path:
            now = datetime.now(UTC)
            ancient = now - timedelta(days=400)
            _seal_entries(path, [
                {'id': 'ancient', 'ts': ancient.isoformat().replace('+00:00', 'Z'),
                 'tool': 't', 'query': 'a', 'chunks': []},
                {'id': 'recent', 'ts': now.isoformat().replace('+00:00', 'Z'),
                 'tool': 't', 'query': 'b', 'chunks': []},
            ])
            entries, total = read_query_entries()
            self.assertEqual(total, 2)
            self.assertEqual([e['id'] for e in entries], ['recent', 'ancient'])


if __name__ == '__main__':
    unittest.main()
