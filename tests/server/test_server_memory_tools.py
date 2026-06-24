"""daecore.server regression tests."""
import json
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path

from tests._server_test_helpers import (  # noqa: E402
    _BASIC_TOML,
    _load_server_with_config,
    _stub_deps,
)

_stub_deps()

class RecallMemoryTests(unittest.TestCase):
    """Pin the `recall_memory` MCP tool surface (ADR 2026-05-08).

    Memory is a peer source — same shape as `recall_<corpus>` tools but
    routed through `retrieve_memory_context` so lifecycle gates apply
    and recall activates the returned memories.
    """

    def test_recall_memory_registered_alongside_other_recalls(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        tool_names = set(server.mcp._tools)
        self.assertIn('recall_memory', tool_names)

    def test_instructions_mention_recall_memory(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        text = server._INSTRUCTIONS
        self.assertIn('recall_memory', text)
        # Authority signal must be visible to agents reading the table.
        # Whitespace-collapse the text since the table wraps "lower\n   authority"
        # across lines.
        flat = ' '.join(text.lower().split())
        self.assertIn('lower default authority than canon', flat)

    def test_instructions_frame_daecore_as_live_context_layer(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        flat = ' '.join(server._INSTRUCTIONS.lower().split())

        self.assertIn('live agent context layer', flat)
        self.assertIn('not just memory', flat)
        self.assertIn('not a generic mcp search server', flat)
        self.assertIn('live/configured canonical corpus', flat)
        self.assertIn('subject to index freshness', flat)
        self.assertIn('generated memory', flat)
        self.assertIn('timeline/history context', flat)
        self.assertIn('lifecycle/conflict governance', flat)
        self.assertIn('authority layers', flat)
        self.assertIn('canonical corpus has higher default authority', flat)
        self.assertIn('conflict is an investigation trigger', flat)
        self.assertIn('canon may be stale', flat)
        self.assertIn('generated memory may be correct', flat)

    def test_instructions_route_write_intent_to_remember_not_brief(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        flat = ' '.join(server._INSTRUCTIONS.lower().split())
        self.assertIn('lazy-loaded tool surfaces', flat)
        self.assertIn('daecore remember write durable memory', flat)
        self.assertIn('brief("remember: ...")', flat)
        self.assertIn('retrieval-only', flat)
        self.assertIn('will not persist memory', flat)

    def test_tool_docstrings_make_remember_discoverable_and_brief_read_only(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        remember_doc = ' '.join((server.remember.__doc__ or '').lower().split())
        brief_doc = ' '.join((server.brief.__doc__ or '').lower().split())

        self.assertIn('write, store, save', remember_doc)
        self.assertIn('tool discovery', remember_doc)
        self.assertIn('daecore remember write durable memory', remember_doc)
        self.assertIn('retrieval-only', brief_doc)
        self.assertIn('live/configured canonical corpus', brief_doc)
        self.assertIn('subject to index freshness', brief_doc)
        self.assertIn('conflict still requires investigation', brief_doc)
        self.assertIn('canon may be stale', brief_doc)
        self.assertIn('generated memory may be correct', brief_doc)
        self.assertIn('never persists generated memory', brief_doc)

    def test_recall_memory_renders_memory_items(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        items = [
            {
                'memory_id': 'm-abc',
                'tier': 'long',
                'state': 'validated',
                'text': 'fee chart for regional payouts is in product spec',
                'composite_score': 0.91,
                'lifecycle_score': 0.55,
                'authority_score': 0.76,
            },
        ]
        fake_context = {'items': items, 'filtered_total': 0,
                        'filtered_reasons': {}}
        # Patch both the lazy import target and the MemoryStore so the
        # tool runs without touching the real memory SQL store.
        with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=fake_context), \
             patch('daecore.memory.MemoryStore', autospec=True) as fake_store:
            fake_store.return_value = object()
            body = server.recall_memory('regional payout fees')
        banner = body.splitlines()[0]
        self.assertIn(' · 1 memory store · ', banner)
        self.assertIn(' · 1 memory found · ', banner)
        self.assertIn(' · 1 memory retrieved · ', banner)
        self.assertNotIn('hits', banner)
        self.assertIn('Generated Memory', body)
        self.assertIn('memory:m-abc', body)
        self.assertIn('long', body)
        self.assertIn('validated', body)

    def test_recall_memory_zero_result_routing_nudge(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        empty_context = {'items': [], 'filtered_total': 0,
                         'filtered_reasons': {}}
        with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=empty_context), \
             patch('daecore.memory.MemoryStore', autospec=True):
            body = server.recall_memory('topic with no memory')
        # Zero-result body must point the agent at canonical fallbacks
        # instead of leaving them stranded.
        self.assertIn('No matching generated memory', body)
        self.assertIn('brief', body)
        self.assertIn('recall_<source>', body)

    def test_recall_memory_renders_pending_memtable_content(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        empty_context = {'items': [], 'filtered_total': 0,
                         'filtered_reasons': {}}

        class FakeWriteQueue:
            def scan(self, query, limit=20):
                return [
                    {
                        'chunk_id': 'mem-pending',
                        'content': 'pending memtable content about topic10',
                        'scope': 'scope-a',
                        'score': 0.5,
                    },
                ]

        with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=empty_context), \
             patch('daecore.memory.MemoryStore', autospec=True), \
             patch.object(server, '_get_write_queue', return_value=FakeWriteQueue()):
            body = server.recall_memory('topic10', scope='scope-a')

        self.assertIn('memory:mem-pending', body)
        self.assertIn('pending memtable content about topic10', body)

    def test_recall_memory_applies_strict_scope_by_default(self):
        from unittest.mock import patch

        from daecore.config.schema import ScopeConfig

        server, _ = _load_server_with_config(_BASIC_TOML)
        server._state._config = replace(
            server._state._config,
            scope=ScopeConfig(mode='strict', _auto_detected=False),
        )
        empty_context = {'items': [], 'filtered_total': 0,
                         'filtered_reasons': {}}

        with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=empty_context) as fake_retrieve, \
             patch('daecore.memory.MemoryStore', autospec=True), \
             patch.object(server, '_detect_scope', return_value='scope-a'):
            server.recall_memory('q')

        self.assertEqual(fake_retrieve.call_args.kwargs['scope'], 'scope-a')

    def test_recall_memory_logs_max_results_to_query_log(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        empty = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
        with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=empty), \
             patch('daecore.memory.MemoryStore', autospec=True), \
             patch.object(server.query_log, 'append_recall') as fake_log:
            server.recall_memory('q', max_results=7)
        fake_log.assert_called_once()
        kwargs = fake_log.call_args.kwargs
        self.assertEqual(kwargs['tool'], 'recall_memory')
        self.assertEqual(kwargs['max_results'], 7)
        self.assertFalse(kwargs['cache_hit'])

    def test_recall_memory_clamps_invalid_inputs(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        empty = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
        with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=empty) as fake_retrieve, \
             patch('daecore.memory.MemoryStore', autospec=True):
            # Non-int (e.g. None) clamps to the per-tool default.
            server.recall_memory('q', max_results=None)
            self.assertEqual(fake_retrieve.call_args.kwargs['limit'], 20)
            fake_retrieve.reset_mock()
            # Negative ints clamp to the floor (1), not the default.
            server.recall_memory('q', max_results=-5)
            self.assertEqual(fake_retrieve.call_args.kwargs['limit'], 1)
            fake_retrieve.reset_mock()
            # Above-cap ints clamp to _MCP_MAX_RESULTS.
            server.recall_memory('q', max_results=10_000)
            self.assertEqual(
                fake_retrieve.call_args.kwargs['limit'],
                server._MCP_MAX_RESULTS,
            )

    def test_recall_memory_rejects_blank_query(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        body = server.recall_memory('   ')
        self.assertTrue(body.startswith('ERROR'))


class BriefBudgetTests(unittest.TestCase):
    """Pin the 10+10 budget contract from the 2026-05-08 ADR.

    Default budget is 10 corpus + 10 memory = 20 chunks total. Legacy
    `max_per_source` callers must keep working via DeprecationWarning
    + per-source-quota → max_corpus mapping.
    """

    def test_default_budget_is_10_corpus_10_memory(self):
        import inspect
        server, _ = _load_server_with_config(_BASIC_TOML)
        sig = inspect.signature(server.brief)
        self.assertEqual(sig.parameters['max_corpus'].default, 10)
        self.assertEqual(sig.parameters['max_memory'].default, 10)

    def test_json_format_returns_parseable_json_without_banner(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()
        empty_memory = {'items': [], 'filtered_total': 0,
                        'filtered_reasons': {}}
        with patch.object(server, '_search_corpus', return_value=[]), \
             patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=empty_memory), \
             patch('daecore.memory.MemoryStore', autospec=True):
            body = server.brief('q', format='json')

        payload = json.loads(body)
        self.assertEqual(payload['query'], 'q')
        self.assertNotIn('Daecore:', body.splitlines()[0])

    def test_markdown_banner_counts_context_items_not_hits(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()
        corpus = [{
            'chunk_id': 'corpus-1',
            'source': 'lessons',
            'source_path': 'lessons.md',
            'text': 'corpus context',
            'score': 0.9,
        }]
        memory = {
            'items': [{
                'memory_id': 'mem-1',
                'tier': 'long',
                'state': 'active',
                'text': 'memory context',
                'composite_score': 0.8,
            }],
            'filtered_total': 1,
            'filtered_reasons': {'unvalidated_candidate': 1},
        }
        with patch.object(server, '_search_corpus', return_value=corpus), \
             patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=memory), \
             patch('daecore.memory.MemoryStore', autospec=True):
            body = server.brief('q')

        banner = body.splitlines()[0]
        self.assertIn(' · 2 sources · ', banner)
        self.assertIn(' · 3 results found · ', banner)
        self.assertIn(' · 2 context items retrieved · ', banner)
        self.assertNotIn('hits', banner)
        # Assert the count phrase only — not the trailing punctuation. The
        # banner may append an honest "; index build in progress — results
        # incomplete" note when the global index has no built rows yet (the
        # test env has an empty ~/.daecore index), which is correct behavior
        # and orthogonal to what this test checks (context-item counts, not hits).
        self.assertIn(
            '**Retrieval:** 2 sources searched; 3 results found; '
            '2 context items retrieved (1 canonical corpus, '
            '1 generated memory; 1 memory filtered)',
            body,
        )

    def test_brief_retrieves_memory_on_repeated_calls(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()
        empty_memory = {'items': [], 'filtered_total': 0,
                        'filtered_reasons': {}}
        with patch.object(server, '_search_corpus', return_value=[]), \
             patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=empty_memory) as fake_retrieve, \
             patch('daecore.memory.MemoryStore', autospec=True):
            server.brief('q')
            server.brief('q')

        self.assertEqual(fake_retrieve.call_count, 2)

    def test_brief_applies_strict_scope_by_default(self):
        from unittest.mock import patch

        from daecore.config.schema import ScopeConfig

        server, _ = _load_server_with_config(_BASIC_TOML)
        server._state._config = replace(
            server._state._config,
            scope=ScopeConfig(mode='strict', _auto_detected=False),
        )
        server._cache_clear()
        empty_memory = {'items': [], 'filtered_total': 0,
                        'filtered_reasons': {}}

        with patch.object(server, '_search_corpus', return_value=[]), \
             patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=empty_memory) as fake_retrieve, \
             patch('daecore.memory.MemoryStore', autospec=True), \
             patch.object(server, '_detect_scope', return_value='scope-a'):
            server.brief('q')

        self.assertEqual(fake_retrieve.call_args.kwargs['scope'], 'scope-a')

    def test_brief_uses_single_global_corpus_search(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()
        empty_memory = {'items': [], 'filtered_total': 0,
                        'filtered_reasons': {}}

        with patch.object(server, '_search_corpus', return_value=[]) as fake_search, \
             patch.object(server, '_search_source',
                          side_effect=AssertionError('per-source fanout used')), \
             patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=empty_memory), \
             patch('daecore.memory.MemoryStore', autospec=True):
            server.brief('q', max_corpus=8, max_memory=6)

        fake_search.assert_called_once()
        self.assertEqual(fake_search.call_args.kwargs['top_k'], 8)
        self.assertEqual(fake_search.call_args.kwargs['top_n'], 32)

    def test_reflex_actionable_source_profile_excludes_handoffs(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(
            'schema_version = 1\n'
            '[[sources]]\n'
            'name = "lessons"\n'
            'path = "docs/lessons.md"\n'
            '[[sources]]\n'
            'name = "errors"\n'
            'path = "docs/errors.md"\n'
            '[[sources]]\n'
            'name = "handoffs"\n'
            'path = ".claude/handoffs"\n'
            'parser = "markdown"\n'
            '[[sources]]\n'
            'name = "decisions"\n'
            'path = "docs/decisions"\n'
            'parser = "markdown"\n'
        )
        server._cache_clear()
        empty_memory = {'items': [], 'filtered_total': 0,
                        'filtered_reasons': {}}
        calls = []

        def fake_source(_query, _embedding, *, source_filter, top_k, **_kwargs):
            calls.append((source_filter, top_k))
            return [{
                'chunk_id': f'{source_filter}-1',
                'source': source_filter,
                'source_path': f'{source_filter}.md',
                'text': source_filter,
                'score': 0.9,
            }]

        with patch.object(server, '_search_corpus',
                          side_effect=AssertionError('global corpus search used')), \
             patch.object(server, '_search_source', side_effect=fake_source), \
             patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=empty_memory), \
             patch('daecore.memory.MemoryStore', autospec=True):
            body = server.brief(
                'fix webhook bug',
                max_corpus=8,
                max_memory=0,
                source_profile='reflex_actionable',
                format='json',
            )

        payload = json.loads(body)
        sources = [item['source'] for item in payload['items']]
        self.assertIn('lessons', sources)
        self.assertIn('errors', sources)
        self.assertNotIn('handoffs', sources)
        self.assertNotIn('decisions', sources)
        self.assertEqual([name for name, _cap in calls], ['lessons', 'errors'])

    def test_unknown_source_profile_returns_error(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        body = server.brief('q', source_profile='not-a-profile')
        self.assertIn('ERROR: unknown source_profile', body)

    def test_brief_degrades_when_memory_store_is_unavailable(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()

        with patch.object(server, '_search_corpus', return_value=[]), \
             patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch('daecore.memory.MemoryStore',
                   side_effect=PermissionError('store lock denied')):
            body = server.brief('q')

        self.assertIn('brief', body)
        self.assertIn('memory_store_unavailable', body)
        self.assertNotIn('Error executing tool', body)


class Phase1AttributionExtractionTests(unittest.TestCase):
    """ADR `2026-05-08-daecore-memory-write-policy.md` Decision 5 — server-side
    extraction of MCP `clientInfo.name` into the producer-attribution fields
    that downstream `query_log.append_recall` and `Daecore.remember()` consume.
    """

    def _ctx_with_client(self, client_name, *, session_obj=None):
        """Build a stub Context that mimics FastMCP's session.client_params
        chain. Production reads `ctx.session.client_params.clientInfo.name`.
        """
        info = types.SimpleNamespace(name=client_name)
        params = types.SimpleNamespace(clientInfo=info)
        sess = session_obj if session_obj is not None else types.SimpleNamespace()
        sess.client_params = params
        return types.SimpleNamespace(session=sess)

    def test_returns_unknown_runtime_when_ctx_is_none(self):
        # CLI-invoked code paths and eager warmup probes pass ctx=None; the
        # helper must still return a (runtime, session) pair so callers don't
        # have to special-case missing attribution.
        server, _ = _load_server_with_config(_BASIC_TOML)
        runtime, session = server._extract_agent_attribution(None)
        self.assertEqual(runtime, 'unknown')
        self.assertTrue(session, "session id must be non-empty even on fallback")

    def test_normalises_client_name_to_lowercase_hyphenated(self):
        # 'Claude Code', 'claude-code', 'Claude  Code' all collapse to
        # 'claude-code' so cross-IDE telemetry doesn't fragment per-spelling.
        server, _ = _load_server_with_config(_BASIC_TOML)
        for raw in ('Claude Code', 'claude-code', 'Claude  Code', 'CLAUDE CODE'):
            ctx = self._ctx_with_client(raw)
            runtime, _ = server._extract_agent_attribution(ctx)
            self.assertEqual(runtime, 'claude-code', f'raw={raw!r}')

    def test_session_id_is_stable_across_calls_in_same_session(self):
        # Telemetry stability + coactivation-graph correctness depend on
        # one ServerSession yielding one stamped id across calls (records
        # that surface together within one session form coactivation
        # edges; promotion is keyed on distinct queries, not sessions —
        # see ADR Decision 3 / 2026-05-09 amendment).
        server, _ = _load_server_with_config(_BASIC_TOML)
        sess = types.SimpleNamespace()
        ctx_a = self._ctx_with_client('claude-code', session_obj=sess)
        ctx_b = self._ctx_with_client('claude-code', session_obj=sess)
        _, sid_a = server._extract_agent_attribution(ctx_a)
        _, sid_b = server._extract_agent_attribution(ctx_b)
        self.assertEqual(sid_a, sid_b)

    def test_distinct_sessions_get_distinct_ids(self):
        # Two distinct ServerSession instances must produce distinct
        # session ids — otherwise the coactivation graph would gain
        # spurious edges across unrelated connections.
        server, _ = _load_server_with_config(_BASIC_TOML)
        ctx_a = self._ctx_with_client('claude-code')
        ctx_b = self._ctx_with_client('claude-code')
        _, sid_a = server._extract_agent_attribution(ctx_a)
        _, sid_b = server._extract_agent_attribution(ctx_b)
        self.assertNotEqual(sid_a, sid_b)

    def test_ctx_none_returns_stable_process_session_id(self):
        # CLI invocations, eager warmup probes, and tests pass ctx=None.
        # The helper must return the *same* session id across repeated
        # ctx-less calls within one process — otherwise every CLI tool
        # call burns a fresh "session" and corrupts session-keyed
        # analytics. Process-lifetime UUID stamped at module import; see
        # ADR Decision 5 / 2026-05-09 amendment.
        server, _ = _load_server_with_config(_BASIC_TOML)
        _, sid_a = server._extract_agent_attribution(None)
        _, sid_b = server._extract_agent_attribution(None)
        self.assertEqual(sid_a, sid_b)
        self.assertEqual(sid_a, server._PROCESS_SESSION_ID)

    def test_falls_back_when_clientinfo_absent(self):
        # MCP spec requires clients send clientInfo on initialize, but the
        # transport may expose `client_params` with `clientInfo=None` (older
        # SDK versions). Helper must degrade gracefully.
        server, _ = _load_server_with_config(_BASIC_TOML)
        sess = types.SimpleNamespace(
            client_params=types.SimpleNamespace(clientInfo=None),
        )
        ctx = types.SimpleNamespace(session=sess)
        runtime, session = server._extract_agent_attribution(ctx)
        self.assertEqual(runtime, 'unknown')
        self.assertTrue(session)


class Phase25McpRememberTests(unittest.TestCase):
    """Memory-write policy multi-type regression coverage. The
    `remember` MCP tool is the agent-reachable write surface — it
    forces `state='candidate'` (per Decision 3 tiered-trust), stamps
    `source` from MCP `clientInfo.name`, and auto-detects `scope` from
    the server's working directory.
    """

    def _temp_store_config(self, td):
        root = Path(td)
        return types.SimpleNamespace(repo_root=root, index_path=root / 'index.db')

    def _ctx_with_client(self, client_name):
        info = types.SimpleNamespace(name=client_name)
        params = types.SimpleNamespace(clientInfo=info)
        sess = types.SimpleNamespace()
        sess.client_params = params
        return types.SimpleNamespace(session=sess)

    def _stop_queue(self, server):
        if server._state._write_queue is not None:
            server._state._write_queue.stop()
            server._state._write_queue = None

    def test_remember_registered_as_mcp_tool(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        self.assertIn('remember', set(server.mcp._tools))

    def _flush_queue(self, server, td):
        """Force a synchronous drainer flush into the temp-dir MemoryStore.

        Delta 1 routes `remember` through WriteQueue (WAL-first). Tests that
        verify durable store state must force a drain before reading the store,
        because the background drainer thread has not yet run.
        """
        from daecore.memory import MemoryStore

        store = MemoryStore(self._temp_store_config(td))
        # Swap the write_queue singleton's memory_store to the test store,
        # then drain. Reset the singleton so subsequent calls get a fresh one.
        wq = server._get_write_queue()
        wq._memory_store = store
        wq._drain_once()
        self._stop_queue(server)  # reset so next call gets a fresh singleton

    def test_write_queue_wal_tracks_active_memory_store(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            server._state._write_queue = None

            wq = server._get_write_queue()

            try:
                self.assertEqual(
                    wq._wal_path,
                    Path(td) / '.daecore' / 'write_queue.wal.jsonl',
                )
            finally:
                self._stop_queue(server)

    def test_remember_writes_record_in_candidate_state(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            server._state._write_queue = None  # ensure fresh queue uses this config
            ctx = self._ctx_with_client('claude-code')
            body = server.remember(
                content="trap: cosine threshold mis-tuned for BGE",
                ctx=ctx,
            )
            self.assertIn('Stored `mem_', body)
            self.assertIn('status: candidate', body)  # Decision 3: freeform -> candidate
            self._flush_queue(server, td)
            from daecore.memory import MemoryStore
            store = MemoryStore(self._temp_store_config(td))
            records = list(store.list_records())
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].state.value, 'candidate')

    def test_remember_success_output_is_compact_and_actionable(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            server._state._write_queue = None
            ctx = self._ctx_with_client('Codex CLI')
            body = server.remember(
                content="pattern: compact MCP output keeps the useful fields",
                tags=['ui'],
                confidence=0.84,
                ctx=ctx,
            )

            self.assertIn('Stored `mem_', body)
            self.assertIn('status: candidate | facets: classified at flush (async)', body)
            self.assertIn('durability: WAL acknowledged; background flush pending', body)
            self.assertIn('source: codex-cli', body)
            self.assertIn('scope:', body)
            self.assertNotIn('WAL-acked, drainer pending', body)
            self.assertNotIn('persistence:', body)

    def test_remember_stamps_source_from_clientinfo(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            server._state._write_queue = None
            ctx = self._ctx_with_client('Codex CLI')
            server.remember(content="observation a", ctx=ctx)
            self._flush_queue(server, td)
            from daecore.memory import MemoryStore
            store = MemoryStore(self._temp_store_config(td))
            r = list(store.list_records())[0]
            # `Codex CLI` normalises to `codex-cli` per `_extract_agent_attribution`.
            self.assertEqual(r.source, 'codex-cli')
            self.assertEqual(r.source_origin, 'stamped')

    def test_remember_stamps_agent_authored_epistemic_class(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            server._state._write_queue = None
            ctx = self._ctx_with_client('claude-code')
            server.remember(content="observation for epistemic stamping", ctx=ctx)
            self._flush_queue(server, td)
            from daecore.memory import MemoryStore
            store = MemoryStore(self._temp_store_config(td))
            r = list(store.list_records())[0]
            # daecore_remember writes are agent-authored, not the imported
            # catch-all default. Guards write-path -> flush -> store stamping.
            self.assertEqual(r.epistemic_class, 'agent_authored')

    def test_remember_agent_scope_override(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            server._state._write_queue = None
            ctx = self._ctx_with_client('claude-code')
            server.remember(
                content="cross-repo memory",
                scope='git@github.com:user/other-repo.git',
                ctx=ctx,
            )
            self._flush_queue(server, td)
            from daecore.memory import MemoryStore
            store = MemoryStore(self._temp_store_config(td))
            r = list(store.list_records())[0]
            self.assertEqual(r.scope, 'git@github.com:user/other-repo.git')

    def test_remember_auto_detects_scope_when_omitted(self):
        # Server detects scope from the loaded config's repo root; on a
        # test repo without a git remote the fallback is that absolute
        # repo-root path. It must not use the process cwd, because MCP
        # launchers often start outside the target workspace.
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            server._state._write_queue = None
            ctx = self._ctx_with_client('claude-code')
            server.remember(content="auto-scope memory", ctx=ctx)
            self._flush_queue(server, td)
            from daecore.memory import MemoryStore
            store = MemoryStore(self._temp_store_config(td))
            r = list(store.list_records())[0]
            self.assertEqual(r.scope, str(Path(td).resolve()))

    def test_remember_reports_unpersisted_write_failure(self):
        # Delta 1: remember now routes through WriteQueue.write (WAL-first).
        # Simulate a WAL write failure by patching WriteQueue.write directly.
        server, _ = _load_server_with_config(_BASIC_TOML)
        import unittest.mock
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            server._state._write_queue = None
            ctx = self._ctx_with_client('claude-code')
            with unittest.mock.patch(
                'daecore.store.write_queue.WriteQueue.write',
                side_effect=OSError('timed out waiting for memory store lock'),
            ):
                body = server.remember(
                    content="write should not claim success",
                    ctx=ctx,
                )

            try:
                self.assertIn('ERROR', body)
                self.assertIn('timed out waiting for memory store lock', body)
            finally:
                self._stop_queue(server)

    def test_remember_reports_unpersisted_write_os_errors(self):
        # Delta 1: patch WriteQueue.write to simulate a disk failure.
        server, _ = _load_server_with_config(_BASIC_TOML)
        import unittest.mock
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            server._state._write_queue = None
            ctx = self._ctx_with_client('claude-code')
            with unittest.mock.patch(
                'daecore.store.write_queue.WriteQueue.write',
                side_effect=OSError('disk write failed'),
            ):
                body = server.remember(
                    content="write should not claim success",
                    ctx=ctx,
                )

            try:
                self.assertIn('ERROR', body)
                self.assertIn('disk write failed', body)
            finally:
                self._stop_queue(server)


class Phase2RecallMemoryScopeMcpTests(unittest.TestCase):
    """ADR Decision 6. The `recall_memory` MCP tool exposes a
    `scope=` parameter so agents working across related repos can pin
    recall to a single workspace's memories. Zero-result on a scoped
    recall hints the agent at the broader span before falling back to
    canonical sources.
    """

    def test_recall_memory_filters_by_scope(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)

        captured: dict = {}

        def fake_retrieve(store, query, *, limit, scope=None, **_kw):
            captured['scope'] = scope
            return {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}

        with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   side_effect=fake_retrieve), \
             patch('daecore.memory.MemoryStore', autospec=True):
            server.recall_memory('q', scope='git@github.com:user/repo-a.git')
        self.assertEqual(captured['scope'], 'git@github.com:user/repo-a.git')

    def test_recall_memory_zero_result_with_scope_hints_at_broader_span(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        empty = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
        with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=empty), \
             patch('daecore.memory.MemoryStore', autospec=True):
            body = server.recall_memory('q', scope='git@github.com:user/repo-a.git')
        # Body must mention the scope and the unscoped recall fallback
        # so the agent knows there's a broader span to try.
        self.assertIn('git@github.com:user/repo-a.git', body)
        self.assertIn('recall_memory(query)', body)


class Phase3AutoHealRoundTripTests(unittest.TestCase):
    """End-to-end pin for the ADR's auto-heal claim — the gradient
    actually fires in production, not just in unit-test isolation. The
    flow: write CANDIDATE → recall_memory surfaces it (cold-start fix:
    `include_candidates=True` default) → distinct queries trigger the
    promotion gate → state→ACTIVE. Without the cold-start fix, the
    record is filtered as `unvalidated_candidate` and never reaches
    `activate(query=)` — auto-heal stays doc-only.
    """

    def _temp_store_config(self, td):
        return types.SimpleNamespace(repo_root=Path(td))

    def test_candidate_record_promotes_via_two_distinct_recalls(self):
        # Naked round trip — no resolve step. CANDIDATE write + two
        # recall_memory calls with distinct queries must promote the
        # record to ACTIVE through the lifecycle gate.
        from daecore.memory import MemoryState, MemoryStore, MemoryTier
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._state._config = cfg
            store = MemoryStore(cfg)
            seeded = store.remember(
                "circuit breaker timeout retry policy stripe",
                tier=MemoryTier.SHORT,
                state=MemoryState.CANDIDATE,
            )
            self.assertEqual(seeded.state, MemoryState.CANDIDATE)

            # Two distinct queries that should match the seeded content.
            server.recall_memory('circuit breaker timeout')
            server.recall_memory('retry policy stripe')

            after = store.get(seeded.id)
            self.assertEqual(
                after.state, MemoryState.ACTIVE,
                "promotion gate failed to fire; cold-start dead-end "
                "live again — distinct_recall_queries=" + repr(after.distinct_recall_queries),
            )
            self.assertGreaterEqual(len(after.distinct_recall_queries), 2)

    def test_resolve_canonical_stale_then_two_recalls_promotes(self):
        # User's auto-heal narrative: memory survives a flagged conflict
        # via canonical_stale resolution, then two distinct recalls flip
        # state→ACTIVE through the promotion gate. Pins the END-TO-END
        # gradient the ADR amendment describes.
        from daecore.memory import MemoryState, MemoryStore, MemoryTier
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._state._config = cfg
            store = MemoryStore(cfg)
            seeded = store.remember(
                "memory says use exponential backoff with full jitter",
                tier=MemoryTier.SHORT,
                state=MemoryState.CANDIDATE,
                confidence=0.70,
            )
            ctx = types.SimpleNamespace(
                session=types.SimpleNamespace(
                    client_params=types.SimpleNamespace(
                        clientInfo=types.SimpleNamespace(name='claude-code'),
                    ),
                ),
            )

            server.flag_conflict(
                memory_record_id=seeded.id,
                canonical_chunk_id='lessons.md::backoff-policy',
                note='canonical says equal jitter; memory says full jitter',
                ctx=ctx,
            )
            server.resolve_conflict(
                memory_record_id=seeded.id,
                resolution='canonical_stale',
                note='re-checked AWS post — full jitter is current best practice',
                ctx=ctx,
            )

            # Now exercise the recall path twice with distinct queries.
            server.recall_memory('exponential backoff')
            server.recall_memory('jitter retry strategy')

            after = store.get(seeded.id)
            self.assertEqual(
                after.state, MemoryState.ACTIVE,
                "auto-heal gradient failed end-to-end; "
                "distinct_recall_queries=" + repr(after.distinct_recall_queries),
            )
            # canonical_stale boost survived through the recall+activate
            # path — the +0.05 nudge persists despite intervening events.
            self.assertGreaterEqual(after.confidence, 0.74)

    def test_recall_memory_excludes_candidates_when_opted_out(self):
        # The opposite mode — caller wants the strict canonical-style
        # gating (e.g., feeding downstream consumers). Confirms the
        # parameter still has teeth when explicitly set False.
        from daecore.memory import MemoryState, MemoryStore, MemoryTier
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._state._config = cfg
            store = MemoryStore(cfg)
            store.remember(
                "candidate-only content about X",
                tier=MemoryTier.SHORT,
                state=MemoryState.CANDIDATE,
            )
            body = server.recall_memory(
                'candidate content X', include_candidates=False,
            )
            # CANDIDATE record is filtered out → zero-result body fires.
            self.assertIn('No matching generated memory', body)


class Phase25RecallActivateWiringTests(unittest.TestCase):
    """ADR Decision 3 / 2026-05-09 amendment. The `candidate → active`
    promotion gate is fed by `MemoryStore.activate(record_id, RECALLED,
    query=...)` calls from the recall path. This test pins that the live
    recall composer threads `query=` through.
    """

    def test_retrieve_memory_context_threads_query_to_activate(self):
        # Direct test of the composer (the chokepoint for both
        # `recall_memory` MCP tool and `brief`). Two
        # distinct queries surfacing the same record must promote it.
        from daecore.memory import MemoryState, MemoryStore, MemoryTier
        from daecore.retrieval.context_composer import retrieve_memory_context
        with tempfile.TemporaryDirectory() as td:
            cfg = types.SimpleNamespace(repo_root=Path(td))
            store = MemoryStore(cfg)
            seeded = store.remember(
                "circuit breaker timeout retry policy",
                tier=MemoryTier.SHORT,
                state=MemoryState.CANDIDATE,
            )
            # First query: gate not yet satisfied; promotion shouldn't
            # fire on a single distinct query.
            retrieve_memory_context(
                store, "circuit breaker timeout", limit=5,
                include_candidates=True,
            )
            r1 = store.get(seeded.id)
            self.assertEqual(r1.state, MemoryState.CANDIDATE)
            self.assertEqual(r1.distinct_recall_queries, ['circuit breaker timeout'])
            # Second distinct query: gate fires.
            retrieve_memory_context(
                store, "retry policy stripe", limit=5,
                include_candidates=True,
            )
            r2 = store.get(seeded.id)
            self.assertEqual(r2.state, MemoryState.ACTIVE)


class Phase3FlagConflictTests(unittest.TestCase):
    """ADR `2026-05-08-daecore-memory-write-policy.md` Decision 4.
    `flag_conflict` is the agent-side sidecar for "I just observed
    a memory and a canonical chunk contradicting each other" — appends
    a `conflict_with_canonical` event, increments the record's
    `conflict_count`, leaves content / strength / state untouched.
    """

    def _temp_store_config(self, td):
        return types.SimpleNamespace(repo_root=Path(td))

    def _ctx_with_client(self, client_name):
        info = types.SimpleNamespace(name=client_name)
        params = types.SimpleNamespace(clientInfo=info)
        sess = types.SimpleNamespace()
        sess.client_params = params
        return types.SimpleNamespace(session=sess)

    def test_flag_conflict_registered_as_mcp_tool(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        self.assertIn('flag_conflict', set(server.mcp._tools))

    def test_flag_conflict_appends_event_and_bumps_conflict_count(self):
        from daecore.memory import MemoryEventType, MemoryStore, MemoryTier
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._state._config = cfg
            store = MemoryStore(cfg)
            seeded = store.remember(
                "memory says recipe uses Stripe.id",
                tier=MemoryTier.SHORT,
            )
            initial_count = seeded.conflict_count

            ctx = self._ctx_with_client('claude-code')
            body = server.flag_conflict(
                memory_record_id=seeded.id,
                canonical_chunk_id='lessons.md::stripe-fees-note',
                note='Memory says Stripe.id is the idempotency key, but lessons.md says use sub-keys for split charges.',
                ctx=ctx,
            )
            self.assertIn('Flagged conflict', body)
            self.assertIn(seeded.id, body)
            self.assertIn('lessons.md::stripe-fees-note', body)

            # Record's conflict_count incremented; content / state /
            # strength all unchanged.
            after = store.get(seeded.id)
            self.assertEqual(after.conflict_count, initial_count + 1)
            self.assertEqual(after.content, seeded.content)
            self.assertEqual(after.state, seeded.state)
            self.assertEqual(after.strength, seeded.strength)

            # Event is durable in events.jsonl with the right metadata.
            events = [e for e in store.list_events()
                      if e.record_id == seeded.id
                      and e.event_type == MemoryEventType.CONFLICT_WITH_CANONICAL]
            self.assertEqual(len(events), 1)
            ev = events[0]
            self.assertEqual(ev.metadata['canonical_chunk_id'], 'lessons.md::stripe-fees-note')
            self.assertEqual(ev.metadata['agent_runtime'], 'claude-code')
            self.assertIn('agent_session', ev.metadata)
            self.assertIn('Stripe.id is the idempotency key', ev.metadata['note'])

    def test_flag_conflict_unknown_record_returns_error(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            ctx = self._ctx_with_client('claude-code')
            body = server.flag_conflict(
                memory_record_id='mem_does_not_exist',
                canonical_chunk_id='canonical.md::x',
                note='note',
                ctx=ctx,
            )
            self.assertIn('ERROR', body)
            self.assertIn('not found', body)

    def test_flag_conflict_rejects_empty_inputs(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        ctx = self._ctx_with_client('claude-code')
        # Each empty field must yield a clear error, not silently
        # accept and emit a junk event.
        self.assertIn('ERROR', server.flag_conflict(
            memory_record_id='', canonical_chunk_id='c', note='n', ctx=ctx,
        ))
        self.assertIn('ERROR', server.flag_conflict(
            memory_record_id='m', canonical_chunk_id='', note='n', ctx=ctx,
        ))
        self.assertIn('ERROR', server.flag_conflict(
            memory_record_id='m', canonical_chunk_id='c', note='', ctx=ctx,
        ))

    def test_flag_conflict_does_not_change_strength_or_state(self):
        # Distinct from `MemoryEventType.CONTRADICTED` (which has an
        # ACTIVATION_PROFILES entry penalising strength). Conflict-flag
        # is informational only — the memory may be right, the canonical
        # may be stale; review pipeline decides.
        from daecore.memory import MemoryStore, MemoryTier
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._state._config = cfg
            store = MemoryStore(cfg)
            r = store.remember("disputed claim", tier=MemoryTier.SHORT)
            initial_strength = r.strength
            initial_state = r.state

            ctx = self._ctx_with_client('claude-code')
            for i in range(3):
                server.flag_conflict(
                    memory_record_id=r.id,
                    canonical_chunk_id=f'canonical-{i}',
                    note=f'flagged {i}',
                    ctx=ctx,
                )
            after = store.get(r.id)
            self.assertEqual(after.conflict_count, 3)
            self.assertEqual(after.state, initial_state)
            # Strength may have moved due to other activations; assert
            # it's NOT been penalised by the conflict flagging path.
            self.assertGreaterEqual(after.strength, initial_strength)

    def test_resolve_conflict_registered_as_mcp_tool(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        self.assertIn('resolve_conflict', set(server.mcp._tools))

    def test_resolve_canonical_stale_nudges_confidence_up(self):
        # Auto-heal — memory survived verification, gets a small
        # confidence boost. Lifecycle absorbs the signal via
        # search_memory's composite score (weight 0.15 on confidence).
        from daecore.memory import MemoryEventType, MemoryStore, MemoryTier
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._state._config = cfg
            store = MemoryStore(cfg)
            r = store.remember(
                "memory says X",
                tier=MemoryTier.SHORT,
                confidence=0.70,
            )
            ctx = self._ctx_with_client('claude-code')
            body = server.resolve_conflict(
                memory_record_id=r.id,
                resolution='canonical_stale',
                note='Re-checked the canonical lessons.md entry — it predates the migration.',
                ctx=ctx,
            )
            self.assertIn('canonical_stale', body)
            self.assertIn('0.700', body)
            self.assertIn('0.750', body)
            after = store.get(r.id)
            self.assertAlmostEqual(after.confidence, 0.75, places=4)
            self.assertEqual(after.conflict_count, 1)
            # State unchanged — no direct mutation per ADR amendment.
            self.assertEqual(after.state, r.state)
            events = [e for e in store.list_events()
                      if e.record_id == r.id
                      and e.event_type == MemoryEventType.CONFLICT_RESOLVED]
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0].metadata['resolution'], 'canonical_stale')
            self.assertAlmostEqual(events[0].metadata['prior_confidence'], 0.70, places=4)
            self.assertAlmostEqual(events[0].metadata['new_confidence'], 0.75, places=4)

    def test_resolve_memory_outdated_drops_confidence_no_state_flip(self):
        # The auto-heal "memory was wrong" path: confidence drops -0.10
        # so the record ranks lower in subsequent recalls; eventually
        # decays via half-life if not re-recalled. State stays put so
        # the memory remains discoverable / recoverable.
        from daecore.memory import MemoryStore, MemoryTier
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._state._config = cfg
            store = MemoryStore(cfg)
            r = store.remember(
                "memory says X",
                tier=MemoryTier.SHORT,
                confidence=0.70,
            )
            ctx = self._ctx_with_client('claude-code')
            server.resolve_conflict(
                memory_record_id=r.id,
                resolution='memory_outdated',
                note='Canonical is right; memory was based on stale info.',
                ctx=ctx,
            )
            after = store.get(r.id)
            self.assertAlmostEqual(after.confidence, 0.60, places=4)
            self.assertEqual(after.state, r.state)  # no direct state flip

    def test_resolve_both_valid_is_pure_annotation(self):
        from daecore.memory import MemoryStore, MemoryTier
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._state._config = cfg
            store = MemoryStore(cfg)
            r = store.remember(
                "context-dependent claim",
                tier=MemoryTier.SHORT,
                confidence=0.65,
            )
            ctx = self._ctx_with_client('claude-code')
            server.resolve_conflict(
                memory_record_id=r.id,
                resolution='both_valid',
                note='Memory holds in EU mode; canonical describes US mode.',
                ctx=ctx,
            )
            after = store.get(r.id)
            # Confidence unchanged; only conflict_count and updated_at moved.
            self.assertAlmostEqual(after.confidence, 0.65, places=4)
            self.assertEqual(after.conflict_count, 1)

    def test_resolve_confidence_clamps_at_bounds(self):
        from daecore.memory import MemoryStore, MemoryTier
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._state._config = cfg
            store = MemoryStore(cfg)
            high = store.remember("high-conf", tier=MemoryTier.SHORT, confidence=0.98)
            low = store.remember("low-conf", tier=MemoryTier.SHORT, confidence=0.05)
            ctx = self._ctx_with_client('claude-code')

            server.resolve_conflict(
                memory_record_id=high.id,
                resolution='canonical_stale',
                note='verified high',
                ctx=ctx,
            )
            self.assertAlmostEqual(store.get(high.id).confidence, 1.0, places=4)
            server.resolve_conflict(
                memory_record_id=low.id,
                resolution='memory_outdated',
                note='wrong low',
                ctx=ctx,
            )
            self.assertAlmostEqual(store.get(low.id).confidence, 0.0, places=4)

    def test_resolve_rejects_invalid_resolution(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            ctx = self._ctx_with_client('claude-code')
            body = server.resolve_conflict(
                memory_record_id='m', resolution='made_up', note='n', ctx=ctx,
            )
            self.assertIn('ERROR', body)
            self.assertIn('made_up', body)

    def test_resolve_unknown_record_returns_error(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            ctx = self._ctx_with_client('claude-code')
            body = server.resolve_conflict(
                memory_record_id='mem_does_not_exist',
                resolution='canonical_stale',
                note='n',
                ctx=ctx,
            )
            self.assertIn('ERROR', body)
            self.assertIn('not found', body)

    def test_flag_conflict_truncates_long_note_in_event_reason(self):
        # `MemoryEvent.reason` is a short summary; full note still lives
        # in `metadata['note']`. Pin the truncation so a future change
        # doesn't accidentally bloat the events.jsonl reason field.
        from daecore.memory import MemoryEventType, MemoryStore, MemoryTier
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._state._config = cfg
            store = MemoryStore(cfg)
            r = store.remember("disputed", tier=MemoryTier.SHORT)
            ctx = self._ctx_with_client('claude-code')
            long_note = 'X' * 500
            server.flag_conflict(
                memory_record_id=r.id,
                canonical_chunk_id='c',
                note=long_note,
                ctx=ctx,
            )
            events = [e for e in store.list_events()
                      if e.record_id == r.id
                      and e.event_type == MemoryEventType.CONFLICT_WITH_CANONICAL]
            self.assertEqual(len(events[0].reason), 200)
            # Full note preserved in metadata.
            self.assertEqual(events[0].metadata['note'], long_note)
