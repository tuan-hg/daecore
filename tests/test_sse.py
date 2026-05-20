"""Functional test for the SSE watcher pipeline.

Closes the gap that test_ui_server.py left: the EventBroadcaster
poll → broadcast → stream path actually delivering events on file
changes was untested. The advisor flagged this as a regression hole.

Uses `asyncio.run()` to drive the coroutines from synchronous
unittest cases — avoids adding pytest-asyncio as a dep.
"""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path

from daecore.observability import query_log
from daecore.ui.sse import EventBroadcaster, _safe_json, _sse_format


class _IsolatedLog:
    def __enter__(self):
        self.tmp = Path(tempfile.mktemp(suffix='.jsonl'))
        self._prev = os.environ.get('DAECORE_QUERY_LOG_PATH')
        os.environ['DAECORE_QUERY_LOG_PATH'] = str(self.tmp)
        return self.tmp

    def __exit__(self, *exc):
        if self.tmp.exists():
            self.tmp.unlink()
        if self._prev is None:
            os.environ.pop('DAECORE_QUERY_LOG_PATH', None)
        else:
            os.environ['DAECORE_QUERY_LOG_PATH'] = self._prev


class FormatHelpersTests(unittest.TestCase):
    def test_sse_format_shape(self):
        out = _sse_format(event='query_recorded', data={'id': 'q1'})
        self.assertIn(b'event: query_recorded', out)
        self.assertIn(b'data: {"id":"q1"}', out)
        self.assertTrue(out.endswith(b'\n\n'))

    def test_safe_json_rejects_garbage(self):
        self.assertIsNone(_safe_json('not json'))
        self.assertIsNone(_safe_json('{"unclosed'))

    def test_safe_json_accepts_dict(self):
        self.assertEqual(_safe_json('{"a": 1}'), {'a': 1})


class WatcherPipelineTests(unittest.TestCase):
    """The functional gap the advisor flagged: file-tail → broadcast.

    Each test:
      1. Sets DAECORE_QUERY_LOG_PATH to a tmp file
      2. Constructs an EventBroadcaster (which pins the path at __init__)
      3. Subscribes a client queue
      4. Appends a line to the file
      5. Drives _poll_once and asserts the queue receives the event
    """

    def test_new_line_emits_query_recorded_event(self):
        asyncio.run(self._new_line_emits_event())

    async def _new_line_emits_event(self):
        with _IsolatedLog() as path:
            # Initialize the file with one historical line so the
            # watcher's cursor pins past it (otherwise it would emit it
            # as a fresh event on first poll).
            self._append_entry(path, {
                'id': 'q-historical', 'ts': '2026-04-30T10:00:00.000Z',
                'tool': 'recall_lessons', 'query': 'old', 'chunks': [],
                'chunk_count': 0, 'duration_ms': 5, 'cache_hit': False,
            })
            broadcaster = EventBroadcaster()
            broadcaster._initialize_cursor()
            client_q = await broadcaster.subscribe()

            # Append a new line — watcher should pick this one up.
            self._append_entry(path, {
                'id': 'q-new', 'ts': '2026-04-30T10:01:00.000Z',
                'tool': 'recall_lessons', 'query': 'fresh',
                'chunks': [{'chunk_id': 'abc', 'source': 'lessons',
                            'source_path': 'docs/x.md',
                            'section_path': '## a', 'score': 0.9}],
                'chunk_count': 1, 'duration_ms': 10, 'cache_hit': False,
            })
            await broadcaster._poll_log_once()

            # Drain queue; expect exactly one event for the new line.
            msg = await asyncio.wait_for(client_q.get(), timeout=1.0)
            self.assertEqual(msg['event'], 'query_recorded')
            data = msg['data']
            self.assertEqual(data['id'], 'q-new')
            self.assertEqual(data['tool'], 'recall_lessons')
            self.assertEqual(data['chunk_ids'], ['abc'])
            self.assertEqual(data['chunk_count'], 1)
            # No further events queued.
            self.assertTrue(client_q.empty())

    def test_truncate_emits_log_truncated_event(self):
        asyncio.run(self._truncate_emits_event())

    async def _truncate_emits_event(self):
        """When DELETE /api/queries truncates the file, the watcher
        emits log_truncated so the UI drops in-memory state (recent
        activations, queries cache) that referenced the dropped rows.
        Critically the watcher must NOT re-emit the surviving (zero)
        lines as `query_recorded` events — only the truncate signal.
        """
        with _IsolatedLog() as path:
            self._append_entry(path, {
                'id': 'q1', 'ts': '2026-04-30T10:00:00.000Z',
                'tool': 't', 'query': 'a', 'chunks': [],
                'chunk_count': 0, 'duration_ms': 1, 'cache_hit': False,
            })
            broadcaster = EventBroadcaster()
            broadcaster._initialize_cursor()
            client_q = await broadcaster.subscribe()

            query_log.truncate()
            await broadcaster._poll_log_once()

            msg = await asyncio.wait_for(client_q.get(), timeout=1.0)
            self.assertEqual(msg['event'], 'log_truncated')
            self.assertTrue(client_q.empty(), 'no further events')

    def test_broadcast_to_multiple_clients(self):
        asyncio.run(self._broadcast_fans_out())

    async def _broadcast_fans_out(self):
        with _IsolatedLog() as path:
            broadcaster = EventBroadcaster()
            broadcaster._initialize_cursor()
            q1 = await broadcaster.subscribe()
            q2 = await broadcaster.subscribe()

            self._append_entry(path, {
                'id': 'q-fanout', 'ts': '2026-04-30T10:00:00.000Z',
                'tool': 'recall_lessons', 'query': 'q', 'chunks': [],
                'chunk_count': 0, 'duration_ms': 1, 'cache_hit': False,
            })
            await broadcaster._poll_log_once()

            m1 = await asyncio.wait_for(q1.get(), timeout=1.0)
            m2 = await asyncio.wait_for(q2.get(), timeout=1.0)
            self.assertEqual(m1['data']['id'], 'q-fanout')
            self.assertEqual(m2['data']['id'], 'q-fanout')

    def test_unsubscribe_drops_queue(self):
        asyncio.run(self._unsubscribe_drops())

    async def _unsubscribe_drops(self):
        broadcaster = EventBroadcaster()
        q = await broadcaster.subscribe()
        self.assertIn(q, broadcaster._clients)
        broadcaster.unsubscribe(q)
        self.assertNotIn(q, broadcaster._clients)

    def test_invalid_json_line_skipped(self):
        asyncio.run(self._invalid_json_skipped())

    async def _invalid_json_skipped(self):
        with _IsolatedLog() as path:
            broadcaster = EventBroadcaster()
            broadcaster._initialize_cursor()
            client_q = await broadcaster.subscribe()

            # Malformed line — must not crash the watcher.
            with open(path, 'a', encoding='utf-8') as f:
                f.write('this is not json\n')
            await broadcaster._poll_log_once()

            # No event for the malformed line.
            with self.assertRaises(asyncio.TimeoutError):
                await asyncio.wait_for(client_q.get(), timeout=0.2)

    @staticmethod
    def _append_entry(path: Path, entry: dict) -> None:
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry))
            f.write('\n')


class IndexWatcherTests(unittest.TestCase):
    """Verifies the second poll path: index DB rebuild_nonce → index_rebuilt.

    `daecore refresh` runs out-of-process from `daecore ui`, so the only
    way the UI knows is by polling the index DB metadata. These tests
    exercise that the watcher reads `rebuild_nonce` from `daecore_meta`
    and broadcasts `index_rebuilt` only when it actually changes.
    """

    def test_rebuild_nonce_change_emits_index_rebuilt(self):
        asyncio.run(self._nonce_change_emits())

    async def _nonce_change_emits(self):
        import sqlite3
        import time

        with _IsolatedLog():
            db_path = Path(tempfile.mktemp(suffix='.db'))
            try:
                _make_meta_db(db_path, rebuild_nonce='nonce-A')
                broadcaster = EventBroadcaster(index_path=db_path)
                broadcaster._initialize_cursor()
                client_q = await broadcaster.subscribe()

                # Bump nonce and the file mtime so the watcher's mtime
                # fast-path doesn't skip the read. Sleep covers the
                # whole-second mtime granularity on some filesystems.
                time.sleep(1.05)
                conn = sqlite3.connect(str(db_path))
                try:
                    conn.execute(
                        "UPDATE daecore_meta SET value = 'nonce-B' WHERE key = 'rebuild_nonce'"
                    )
                    conn.commit()
                finally:
                    conn.close()

                await broadcaster._poll_index_once()
                msg = await asyncio.wait_for(client_q.get(), timeout=1.0)
                self.assertEqual(msg['event'], 'index_rebuilt')
                self.assertEqual(msg['data']['rebuild_nonce'], 'nonce-B')
            finally:
                if db_path.exists():
                    db_path.unlink()

    def test_unchanged_nonce_does_not_emit(self):
        asyncio.run(self._unchanged_silent())

    async def _unchanged_silent(self):
        import time

        with _IsolatedLog():
            db_path = Path(tempfile.mktemp(suffix='.db'))
            try:
                _make_meta_db(db_path, rebuild_nonce='nonce-X')
                broadcaster = EventBroadcaster(index_path=db_path)
                broadcaster._initialize_cursor()
                client_q = await broadcaster.subscribe()

                # No DB write — same nonce. mtime unchanged → fast path
                # short-circuits; no event.
                time.sleep(0.05)
                await broadcaster._poll_index_once()
                with self.assertRaises(asyncio.TimeoutError):
                    await asyncio.wait_for(client_q.get(), timeout=0.2)
            finally:
                if db_path.exists():
                    db_path.unlink()

    def test_missing_index_path_is_silent_noop(self):
        asyncio.run(self._missing_path_noop())

    async def _missing_path_noop(self):
        with _IsolatedLog():
            broadcaster = EventBroadcaster(index_path=None)
            broadcaster._initialize_cursor()
            client_q = await broadcaster.subscribe()
            await broadcaster._poll_index_once()
            with self.assertRaises(asyncio.TimeoutError):
                await asyncio.wait_for(client_q.get(), timeout=0.2)


def _make_meta_db(db_path: Path, *, rebuild_nonce: str) -> None:
    """Minimal DB with just the `daecore_meta` row the watcher reads.

    Bypasses daecore.storage.open_db() because that path runs full schema
    init and pulls sqlite_vec. The watcher only needs `daecore_meta` to
    answer the rebuild_nonce question.
    """
    import sqlite3
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute('CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT)')
        conn.execute(
            'INSERT INTO daecore_meta (key, value) VALUES (?, ?)',
            ('rebuild_nonce', rebuild_nonce),
        )
        conn.commit()
    finally:
        conn.close()


if __name__ == '__main__':
    unittest.main()
