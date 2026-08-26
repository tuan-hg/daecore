"""daecore.server regression tests."""
import inspect
import json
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
    from daecore.inference.model import registry as model_registry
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
        # The recall surface is fully fixed: one relevance operation, the two
        # continuity reads, the exact-record inspection, and the generic
        # helpers. No per-source and no per-facet recall_<name> tools.
        server, _ = _load_server_with_config(_BASIC_TOML)
        tool_names = set(server.mcp._tools)
        self.assertIn('recall', tool_names)
        self.assertIn('recall_timeline', tool_names)
        self.assertIn('recall_history', tool_names)
        self.assertIn('inspect_memory', tool_names)
        # Generic helpers.
        self.assertIn('refresh_archive', tool_names)
        self.assertIn('health', tool_names)
        # Retired tools absent — no aliases, so a client that kept a stale
        # name gets an unknown-tool error rather than a silently different
        # answer from a compatibility shim.
        for retired in (
            'brief', 'recall_memory', 'recall_decisions', 'recall_constraints',
            'recall_mechanism', 'recall_procedure', 'recall_risks',
            'inspect_evidence', 'recall_lessons', 'recall_errors',
            'recall_learnings', 'recall_rules', 'recall_design',
            'prepare_context', 'prepare_agent_context',
        ):
            self.assertNotIn(retired, tool_names)

    def test_explicit_toml_sources_do_not_mint_recall_tools(self):
        # Even when a daecore.toml declares custom sources (handoffs,
        # project_notes), no per-source recall_<name> tools are minted: one
        # relevance operation is the entire public recall surface.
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

        for fixed in ('recall', 'recall_timeline', 'recall_history'):
            self.assertIn(fixed, tool_names, f'{fixed} must always register')

        # No per-source tools are minted, even for explicitly declared sources.
        self.assertNotIn('recall_handoffs', tool_names)
        self.assertNotIn('recall_project_notes', tool_names)
        self.assertNotIn('recall_decisions', tool_names)

    def test_no_recall_operation_exposes_an_attention_visibility_toggle(self):
        # Dormancy bounds unsolicited delivery, never searchability. A caller
        # -facing toggle would let "outside the working set" behave like "not
        # searchable" and silently lose evidence the caller asked for.
        from daecore.server.tools import recall as recall_tools

        functions = [
            recall_tools.recall,
            recall_tools._make_timeline_recall_tool(),
            recall_tools._make_history_recall_tool(),
        ]
        for function in functions:
            parameters = inspect.signature(function).parameters
            for retired in ('include_candidates', 'include_dormant', 'attention'):
                self.assertNotIn(
                    retired,
                    parameters,
                    getattr(function, "__name__", repr(function)),
                )

    def test_agentic_workflow_prompts_registered(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        prompt_names = set(server.mcp._prompts)
        self.assertIn('daecore_review_branch', prompt_names)
        self.assertIn('daecore_debug_error', prompt_names)
        self.assertIn('daecore_plan_feature', prompt_names)
        self.assertIn('daecore_release_check', prompt_names)
        self.assertNotIn('daecore_maintain_memory', prompt_names)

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
