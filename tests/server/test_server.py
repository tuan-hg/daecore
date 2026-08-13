"""daecore.server regression tests."""
import inspect
import json
import os
import tempfile
import types
import unittest
from pathlib import Path

import pytest

from tests._server_test_helpers import (  # noqa: E402
    _BASIC_TOML,
    _load_server_with_config,
    _stub_deps,
)

_stub_deps()


def test_get_model_warm_path_never_reenters_model_staging(monkeypatch):
    from daecore.inference import model_registry
    from daecore.server import lifecycle

    warm = object()
    monkeypatch.setattr(lifecycle._state, '_model', warm)
    monkeypatch.setattr(
        model_registry,
        'register_embed_model',
        lambda *_args, **_kwargs: pytest.fail('warm model path re-entered staging'),
    )

    assert lifecycle._get_model() is warm

class AutoToolRegistrationTests(unittest.TestCase):
    def test_fixed_recall_surface_registered(self):
        # The recall surface is fully fixed: exactly the facet tools, timeline,
        # history, and the generic helpers. No per-source recall_<name> tools.
        server, _ = _load_server_with_config(_BASIC_TOML)
        tool_names = set(server.mcp._tools)
        # Fixed facet tools always present.
        self.assertIn('recall_risks', tool_names)
        self.assertIn('recall_decisions', tool_names)
        self.assertIn('recall_constraints', tool_names)
        self.assertIn('recall_mechanism', tool_names)
        self.assertIn('recall_procedure', tool_names)
        self.assertIn('recall_timeline', tool_names)
        self.assertIn('recall_history', tool_names)
        # Generic helpers.
        self.assertIn('brief', tool_names)
        self.assertIn('refresh_archive', tool_names)
        self.assertIn('health', tool_names)
        # Retired tools absent.
        self.assertNotIn('recall_' + 'lessons', tool_names)
        self.assertNotIn('recall_' + 'errors', tool_names)
        self.assertNotIn('recall_' + 'learnings', tool_names)
        self.assertNotIn('recall_' + 'rules', tool_names)
        self.assertNotIn('recall_' + 'design', tool_names)
        self.assertNotIn('prepare_context', tool_names)
        self.assertNotIn('prepare_agent_context', tool_names)

    def test_explicit_toml_sources_do_not_mint_recall_tools(self):
        # Even when a daecore.toml declares custom sources (handoffs,
        # project_notes), no per-source recall_<name> tools are minted.
        # The fixed facet tools are the entire public recall surface.
        ws_toml = (
            'schema_version = 2\n'
            '[[workspace."ws-test".sources]]\n'
            'name = "decisions"\n'
            'path = "docs/decisions"\n'
            '[[workspace."ws-test".sources]]\n'
            'name = "handoffs"\n'
            'path = ".claude/handoffs"\n'
            'glob = "*.md"\n'
            '[[workspace."ws-test".sources]]\n'
            'name = "project_notes"\n'
            'path = "docs/notes"\n'
        )
        server, _ = _load_server_with_config(ws_toml)
        tool_names = set(server.mcp._tools)

        # Fixed facet tools are present regardless of source config.
        for facet_tool in ('recall_decisions', 'recall_constraints', 'recall_mechanism',
                           'recall_procedure', 'recall_risks', 'recall_timeline',
                           'recall_history'):
            self.assertIn(facet_tool, tool_names, f'{facet_tool} must always register')

        # No per-source tools are minted, even for explicitly declared sources.
        self.assertNotIn('recall_handoffs', tool_names)
        self.assertNotIn('recall_project_notes', tool_names)

    def test_every_memory_bearing_recall_defaults_to_candidate_visibility(self):
        from daecore.server.tools import memory as memory_tools
        from daecore.server.tools import recall as recall_tools

        functions = [
            memory_tools.recall_memory,
            recall_tools._make_facet_recall_tool("recall_risks", ["trap"]),
            recall_tools._make_timeline_recall_tool(),
            recall_tools._make_history_recall_tool(),
        ]
        for function in functions:
            parameter = inspect.signature(function).parameters["include_candidates"]
            self.assertIs(
                parameter.default,
                True,
                getattr(function, "__name__", repr(function)),
            )

    def test_agentic_workflow_prompts_registered(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        prompt_names = set(server.mcp._prompts)
        self.assertIn('daecore_maintain_memory', prompt_names)
        self.assertIn('daecore_review_branch', prompt_names)
        self.assertIn('daecore_debug_error', prompt_names)
        self.assertIn('daecore_plan_feature', prompt_names)
        self.assertIn('daecore_release_check', prompt_names)

    def test_inventory_resources_registered(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        resource_uris = set(server.mcp._resources)
        self.assertIn('daecore://sources', resource_uris)
        self.assertIn('daecore://index/stats', resource_uris)
        self.assertIn('daecore://memory/stats', resource_uris)
        self.assertIn('daecore://eval/candidates', resource_uris)

    def test_source_resource_reads_workspace_authority_not_empty_global_config(self):
        server, _ = _load_server_with_config(_BASIC_TOML)

        payload = json.loads(server.resource_sources())

        self.assertEqual(payload['source_count'], 2)
        self.assertEqual(
            {(row['workspace_id'], row['name']) for row in payload['sources']},
            {('ws-test', 'lessons'), ('ws-test', 'errors')},
        )


class HealthToolTests(unittest.TestCase):
    def test_health_source_breakdown_is_bounded(self):
        from daecore.server.tools.admin import _render_source_counts

        rendered = _render_source_counts({
            f'docs/source-{index:03}.md': index
            for index in range(1, 41)
        })

        self.assertLessEqual(len(rendered.splitlines()), 22)
        self.assertIn('20 other sources', rendered)
        self.assertNotIn('docs/source-001.md', rendered)

    def test_health_proves_memory_plane_when_index_is_missing(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        index_path = Path(tmp.name) / 'missing-index.db'
        toml = _BASIC_TOML + f'\n[index]\npath = "{index_path.as_posix()}"\n'
        server, _ = _load_server_with_config(toml)
        old_memory_health_block = server._memory_health_block
        server._memory_health_block = lambda _config: (
            '  memory_path:   test-memory\n'
            '  memories:      0 records (0 active), 0 events, 0 edges'
        )
        try:
            out = server.health()
        finally:
            server._memory_health_block = old_memory_health_block

        self.assertIn('index missing', out)
        self.assertIn('memory_path:   test-memory', out)
        self.assertIn('memories:      0 records', out)

    def test_health_reports_last_index_duration(self):
        from daecore import storage
        from daecore.retrieval.indexer import LAST_INDEX_DURATION_MS_META

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        index_path = Path(tmp.name) / 'index.db'
        toml = _BASIC_TOML + f'\n[index]\npath = "{index_path.as_posix()}"\n'
        server, _ = _load_server_with_config(toml)
        cfg = server._get_config()
        conn = storage.open_db(str(cfg.index_path))
        try:
            storage.init_schema(conn, embed_dim=3)
            storage.set_meta(conn, 'embedder_model', 'BAAI/bge-base-en-v1.5')
            storage.set_meta(conn, 'embedder_dim', '3')
            storage.set_meta(conn, 'schema_version', '8')
            storage.set_meta(conn, 'indexed_at', '1700000000')
            storage.set_meta(conn, LAST_INDEX_DURATION_MS_META, '1234.500')
            conn.commit()
        finally:
            conn.close()

        previous_timeout = os.environ.get('DAECORE_MCP_TOOL_TIMEOUT_SEC')
        os.environ['DAECORE_MCP_TOOL_TIMEOUT_SEC'] = '0'
        old_memory_health_block = server._memory_health_block
        server._memory_health_block = lambda _config: '  memory_path:   test'
        try:
            out = server.health()
        finally:
            server._memory_health_block = old_memory_health_block
            if previous_timeout is None:
                os.environ.pop('DAECORE_MCP_TOOL_TIMEOUT_SEC', None)
            else:
                os.environ['DAECORE_MCP_TOOL_TIMEOUT_SEC'] = previous_timeout

        self.assertIn('last_index_duration: 1.2s', out)

    @pytest.mark.usefixtures('generation_publication_authority')
    def test_health_and_index_resource_pin_the_resolved_generation(self):
        import json
        from unittest import mock

        from daecore import storage
        from daecore.retrieval import strategy
        from daecore.storage.index_generations import begin_generation, commit_generation

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        index_base = Path(tmp.name) / 'index.db'
        generation = begin_generation(index_base)
        conn = storage.open_db(generation)
        try:
            storage.init_schema(conn, embed_dim=3)
            storage.set_meta(conn, 'embedder_model', 'BAAI/bge-base-en-v1.5')
            storage.set_meta(conn, 'embedder_dim', '3')
            storage.set_meta(conn, 'config_hash', 'build-config-abc123')
            conn.commit()
        finally:
            conn.close()
        commit_generation(index_base, generation)

        toml = _BASIC_TOML + f'\n[index]\npath = "{index_base.as_posix()}"\n'
        server, _ = _load_server_with_config(toml)
        previous_timeout = os.environ.get('DAECORE_MCP_TOOL_TIMEOUT_SEC')
        os.environ['DAECORE_MCP_TOOL_TIMEOUT_SEC'] = '0'
        old_memory_health_block = server._memory_health_block
        server._memory_health_block = lambda _config: '  memory_path:   test'
        try:
            with mock.patch.object(strategy, 'TIER1_SCALE_PROBE_CHUNKS', 0):
                health = server.health()
                resource = json.loads(server.resource_index_stats())
        finally:
            server._memory_health_block = old_memory_health_block
            if previous_timeout is None:
                os.environ.pop('DAECORE_MCP_TOOL_TIMEOUT_SEC', None)
            else:
                os.environ['DAECORE_MCP_TOOL_TIMEOUT_SEC'] = previous_timeout

        self.assertIn(f'index_path:    {generation}', health)
        self.assertIn('generation:    1', health)
        self.assertIn('index_config_hash: build-config-abc123', health)
        self.assertIn('scale_status:  evidence_required', health)
        self.assertIn('Exact scan latency and space are not validated', health)
        self.assertEqual(resource['index_path'], str(index_base))
        self.assertEqual(resource['resolved_index_path'], str(generation))
        self.assertEqual(resource['generation'], 1)
        self.assertEqual(resource['index_config_hash'], 'build-config-abc123')
        self.assertEqual(resource['scale_status'], 'evidence_required')
        self.assertIn('not validated', resource['scale_notice'])
        self.assertEqual(resource['reranker_model'], server._get_config().reranker_model)
        self.assertEqual(resource['fusion']['mode'], server._get_config().fusion.mode)


class PublicToolInventoryTests(unittest.TestCase):
    def test_registered_tools_match_authoritative_inventory_exactly(self):
        # Reload through the shared isolation helper: earlier server tests
        # intentionally mutate/reload the module and install a lightweight
        # MCPServer double in sys.modules.
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES

        registered = frozenset(server.mcp._tools)
        self.assertEqual(registered, PUBLIC_MCP_TOOL_NAMES)


class ReconstituteErrorsTests(unittest.TestCase):
    def test_groups_sibling_bullets_in_canonical_order(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        results = [
            {
                'text': 'Sample\n**Fix:** ran the fix',
                'source': 'errors',
                'source_path': 'errors.md',
                'section_path': '## 2026-04-22 — Sample :: Fix',
                'date': '2026-04-22', 'title': 'Sample', 'score': 0.85,
            },
            {
                'text': 'Some unrelated lesson',
                'source': 'lessons', 'source_path': 'lessons.md',
                'section_path': None, 'date': None, 'title': None, 'score': 0.62,
            },
            {
                'text': 'Sample\n**Issue:** the issue',
                'source': 'errors',
                'source_path': 'errors.md',
                'section_path': '## 2026-04-22 — Sample :: Issue',
                'date': '2026-04-22', 'title': 'Sample', 'score': 0.78,
            },
        ]
        out = server._reconstitute_errors_entries(results)
        self.assertEqual(len(out), 2)
        merged = out[0]
        self.assertIn('**Issue:**', merged['text'])
        self.assertIn('**Fix:**', merged['text'])
        self.assertLess(merged['text'].index('**Issue:**'), merged['text'].index('**Fix:**'))
        self.assertEqual(merged['score'], 0.85)

    def test_passes_non_bullet_chunks_through(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        results = [
            {'text': 'A', 'section_path': '## A', 'source_path': 'a.md', 'score': 0.9,
             'title': None, 'date': None, 'source': 'rules'},
            {'text': 'B', 'section_path': None, 'source_path': 'b.md', 'score': 0.8,
             'title': None, 'date': None, 'source': 'lessons'},
        ]
        out = server._reconstitute_errors_entries(results)
        self.assertEqual([r['text'] for r in out], ['A', 'B'])


class ResolveContextPathTests(unittest.TestCase):
    def test_path_inside_repo_root_resolves(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / 'doc.md'
            doc.write_text('hi', encoding='utf-8')
            from daecore.config import Config, FusionConfig
            cfg = Config(
                repo_root=Path(tmp),
                config_path=None,
                index_path=Path(tmp) / 'index.db',
                embedder_model='x', reranker_model='y',
                fusion=FusionConfig(),
                sources=(),
            )
            resolved = server._resolve_context_path(str(doc), cfg)
        self.assertIsInstance(resolved, Path)

    def test_path_outside_repo_root_rejected(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.config import Config, FusionConfig
        with tempfile.TemporaryDirectory() as repo_dir, tempfile.TemporaryDirectory() as outside_dir:
            outside_doc = Path(outside_dir) / 'doc.md'
            outside_doc.write_text('hi', encoding='utf-8')
            cfg = Config(
                repo_root=Path(repo_dir),
                config_path=None,
                index_path=Path(repo_dir) / 'index.db',
                embedder_model='x', reranker_model='y',
                fusion=FusionConfig(),
                sources=(),
            )
            result = server._resolve_context_path(str(outside_doc), cfg)
        self.assertIsInstance(result, str)
        self.assertIn('must be inside the repo', result)


class CollectTermsTests(unittest.TestCase):
    def test_description_and_headings_extracted(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.config import Config, FusionConfig
        cfg = Config(
            repo_root=Path('.'),
            config_path=None,
            index_path=Path('x.db'),
            embedder_model='x', reranker_model='y',
            fusion=FusionConfig(),
            sources=(),
        )
        content = (
            'description: review webhook flow\n'
            '# Doc Title\n'
            '## First Heading\n'
            'api/ledger\n'
            'api/auth\n'
        )
        terms = server._collect_terms(content, cfg)
        self.assertEqual(
            terms,
            ['review webhook flow', 'Doc Title', 'First Heading'],
        )


class SearchCorpusQueryVariantTests(unittest.TestCase):
    def test_search_corpus_passes_decomposed_query_variants(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.config import FusionConfig

        query = "What caused webhook retries and how should workers handle idempotency?"
        calls = {}

        class _FakeSearcher:
            def _rowids_for_facets(self, *_args, **_kwargs):
                return {1, 2, 3}

            def hybrid_search(self, query_text, query_embedding, **kwargs):
                calls['query_text'] = query_text
                calls['query_embedding'] = query_embedding
                calls['kwargs'] = kwargs
                return [{'text': 'hit', 'score': 0.9}]

        class _FakeModel:
            def embed(self, texts):
                calls['embedded_texts'] = list(texts)
                for idx, _ in enumerate(calls['embedded_texts'], start=1):
                    yield f'variant-emb-{idx}'

        old_get_config = server._get_config
        old_get_searcher = server._get_searcher
        old_get_model = server._get_model
        try:
            server._get_config = lambda: types.SimpleNamespace(
                fusion=FusionConfig(),
                sources=(),
                index_signature=lambda: 'sig-1',
            )
            server._get_searcher = lambda: _FakeSearcher()
            server._get_model = lambda: _FakeModel()
            out = server._search_corpus(
                query,
                'full-emb',
                top_k=5,
                top_n=20,
                dense_threshold=0.35,
            )
        finally:
            server._get_config = old_get_config
            server._get_searcher = old_get_searcher
            server._get_model = old_get_model

        self.assertEqual(out[0]['text'], 'hit')
        self.assertEqual(out[0]['score'], 0.9)
        self.assertIn('evidence', out[0])
        self.assertEqual(calls['query_text'], query)
        self.assertEqual(calls['query_embedding'], 'full-emb')
        # _QUERY_VARIANT_MAX caps decomposition at the original + ONE subquery
        # (each variant runs a dense pass per lane — the cap is the dense-time
        # budget, not a parsing limit).
        self.assertEqual(
            calls['kwargs']['query_variants'],
            [
                (query, 'full-emb'),
                ('What caused webhook retries', 'variant-emb-1'),
            ],
        )
        self.assertEqual(
            calls['embedded_texts'],
            ['What caused webhook retries'],
        )

    def test_search_corpus_attaches_evidence_contract(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.config import FusionConfig

        class _FakeSearcher:
            def _rowids_for_facets(self, *_args, **_kwargs):
                return {1, 2, 3}

            def hybrid_search(self, *_args, **_kwargs):
                return [{
                    'chunk_id': 'abc123',
                    'text': 'hit',
                    'source': 'lessons',
                    'source_path': 'docs/lessons.md',
                    'section_path': '## Hit',
                    'score': 0.9,
                }]

        old_get_config = server._get_config
        old_get_searcher = server._get_searcher
        old_get_model = server._get_model
        try:
            server._get_config = lambda: types.SimpleNamespace(
                fusion=FusionConfig(),
                sources=(),
                index_signature=lambda: 'sig-1',
            )
            server._get_searcher = lambda: _FakeSearcher()
            server._get_model = lambda: types.SimpleNamespace(embed=lambda texts: iter([]))
            out = server._search_corpus(
                'query',
                'emb',
                top_k=5,
                top_n=20,
                dense_threshold=0.35,
            )
        finally:
            server._get_config = old_get_config
            server._get_searcher = old_get_searcher
            server._get_model = old_get_model

        evidence = out[0]['evidence']
        self.assertEqual(evidence['chunk_id'], 'abc123')
        self.assertEqual(evidence['source_path'], 'docs/lessons.md')
        self.assertEqual(evidence['retrieval_pipeline'], 'hybrid_rerank')
        self.assertEqual(evidence['index_signature'], 'sig-1')
        # Corpus rows never carry pending memory obligations; pending_projection
        # belongs to the generated-memory channel exclusively.
        self.assertNotIn('pending_projection', out[0])
        self.assertNotIn('pending_projection', evidence)

    def test_search_corpus_uses_one_unfiltered_global_search(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.config import FusionConfig

        query = "What prior traps apply to this review?"
        calls = {}

        class _FakeSearcher:
            def _rowids_for_facets(self, content_types, **kwargs):
                calls['facet_args'] = (content_types, kwargs)
                return {1, 2, 3}

            def hybrid_search(self, query_text, query_embedding, **kwargs):
                calls['query_text'] = query_text
                calls['query_embedding'] = query_embedding
                calls['kwargs'] = kwargs
                return [{
                    'chunk_id': 'abc123',
                    'text': 'hit',
                    'source': 'lessons',
                    'source_path': 'docs/lessons.md',
                    'section_path': '## Hit',
                    'score': 0.9,
                }]

        class _FakeModel:
            def embed(self, texts):
                calls['embedded_texts'] = list(texts)
                for idx, _ in enumerate(calls['embedded_texts'], start=1):
                    yield f'variant-emb-{idx}'

        old_get_config = server._get_config
        old_get_searcher = server._get_searcher
        old_get_model = server._get_model
        try:
            server._get_config = lambda: types.SimpleNamespace(
                fusion=FusionConfig(),
                sources=(
                    types.SimpleNamespace(reconstitute=False),
                    types.SimpleNamespace(reconstitute=False),
                ),
                index_signature=lambda: 'sig-1',
            )
            server._get_searcher = lambda: _FakeSearcher()
            server._get_model = lambda: _FakeModel()
            out = server._search_corpus(
                query,
                'full-emb',
                top_k=5,
                top_n=20,
                dense_threshold=0.35,
            )
        finally:
            server._get_config = old_get_config
            server._get_searcher = old_get_searcher
            server._get_model = old_get_model

        self.assertEqual(out[0]['text'], 'hit')
        self.assertEqual(calls['query_text'], query)
        self.assertEqual(calls['query_embedding'], 'full-emb')
        self.assertNotIn('source_filter', calls['kwargs'])
        self.assertEqual(calls['kwargs']['top_k'], 5)
        self.assertEqual(calls['kwargs']['top_n'], 20)
        # The global search is unfiltered by source and by facet; corpus-only
        # membership is structural — `_rowids_for_facets` returns corpus rowids
        # exclusively (memory rows come from `_rowids_for_memory`, a separate
        # channel) and serving always narrows to live corpus_state.
        self.assertEqual(calls['facet_args'], (None, {'corpus_state': 'live'}))
        self.assertEqual(calls['kwargs']['facet_rowids'], {1, 2, 3})
