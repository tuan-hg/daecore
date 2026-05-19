"""daecore.server — _reconstitute_errors_entries, _resolve_context_path,
_make_recall_tool registration, _collect_terms.
"""
import importlib
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path


def _stub_deps():
    """Stub heavy deps so server module imports cheaply in CI."""
    if 'sqlite_vec' not in sys.modules:
        m = types.ModuleType('sqlite_vec')
        m.load = lambda _c: None
        m.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = m
    # mcp.server.fastmcp.FastMCP — stub for tests that don't actually run the server.
    if 'mcp.server.fastmcp' not in sys.modules:
        fm = types.ModuleType('mcp.server.fastmcp')

        class _FakeFastMCP:
            def __init__(self, *_args, **_kwargs):
                self._tools: list[str] = []
                self._prompts: list[str] = []
                self._resources: list[str] = []

            def tool(self, name=None):
                def _decorator(fn):
                    self._tools.append(name or fn.__name__)
                    return fn
                return _decorator

            def prompt(self, name=None, **_kwargs):
                def _decorator(fn):
                    self._prompts.append(name or fn.__name__)
                    return fn
                return _decorator

            def resource(self, uri, **_kwargs):
                def _decorator(fn):
                    self._resources.append(uri)
                    return fn
                return _decorator

            def run(self, transport='stdio'):
                pass

        # Per-tool MCP Context stub. Production FastMCP injects a real
        # Context instance with `.session.client_params.clientInfo.name`
        # for producer-attribution; tests pass `ctx=None` (or omit) and
        # `_extract_agent_attribution` falls back to 'unknown' / fresh UUID.
        class _FakeContext:
            session = None
            request_context = None

        fm.FastMCP = _FakeFastMCP
        fm.Context = _FakeContext
        ms = types.ModuleType('mcp.server')
        ms.fastmcp = fm
        m = types.ModuleType('mcp')
        m.server = ms
        sys.modules['mcp'] = m
        sys.modules['mcp.server'] = ms
        sys.modules['mcp.server.fastmcp'] = fm


_stub_deps()


def _load_server_with_config(toml_text: str):
    """Write a fresh daecore.toml, point DAECORE_CONFIG at it, fresh-import server."""
    tmp = tempfile.NamedTemporaryFile(
        mode='w', suffix='.toml', delete=False, encoding='utf-8',
    )
    tmp.write(toml_text)
    tmp.close()
    os.environ['DAECORE_CONFIG'] = tmp.name

    # Ensure a clean import each call.
    for mod_name in list(sys.modules):
        if mod_name.startswith('daecore.server') or mod_name == 'daecore.server':
            del sys.modules[mod_name]
        elif mod_name.startswith('daecore.config'):
            del sys.modules[mod_name]

    from daecore import server  # noqa: WPS433
    return server, tmp.name


_BASIC_TOML = (
    'schema_version = 1\n'
    '[[sources]]\n'
    'name = "lessons"\n'
    'path = "docs/lessons.md"\n'
    'parser = "bullet_lessons"\n'
    '[[sources]]\n'
    'name = "errors"\n'
    'path = "docs/errors.md"\n'
    'parser = "bullet_errors"\n'
    'reconstitute = true\n'
)


class AutoToolRegistrationTests(unittest.TestCase):
    def test_recall_tool_per_source_plus_generics(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        tool_names = set(server.mcp._tools)
        self.assertIn('recall_lessons', tool_names)
        self.assertIn('recall_errors', tool_names)
        self.assertIn('prepare_context', tool_names)
        self.assertIn('prepare_agent_context', tool_names)
        self.assertIn('refresh_archive', tool_names)
        self.assertIn('health', tool_names)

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
            from daecore.config import Config, FusionConfig, GraphConfig
            cfg = Config(
                repo_root=Path(tmp),
                config_path=None,
                index_path=Path(tmp) / 'index.db',
                embedder_model='x', reranker_model='y',
                fusion=FusionConfig(),
                sources=(),
                graph=GraphConfig(),
                prepare_context_patterns=(),
            )
            resolved = server._resolve_context_path(str(doc), cfg)
        self.assertIsInstance(resolved, Path)

    def test_path_outside_repo_root_rejected(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.config import Config, FusionConfig, GraphConfig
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
                graph=GraphConfig(),
                prepare_context_patterns=(),
            )
            result = server._resolve_context_path(str(outside_doc), cfg)
        self.assertIsInstance(result, str)
        self.assertIn('must be inside the repo', result)


class CollectTermsTests(unittest.TestCase):
    def test_description_headings_and_path_extractor(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.config import Config, FusionConfig, GraphConfig
        cfg = Config(
            repo_root=Path('.'),
            config_path=None,
            index_path=Path('x.db'),
            embedder_model='x', reranker_model='y',
            fusion=FusionConfig(),
            sources=(),
            graph=GraphConfig(),
            prepare_context_patterns=(r'api/[a-z][\w-]*',),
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
            ['review webhook flow', 'Doc Title', 'First Heading', 'ledger', 'auth'],
        )

    def test_multi_capture_pattern_keeps_last_nonempty_group(self):
        """`re.findall` returns tuples for 2+ groups; we used to drop them.

        NF-3 fix: take the LAST non-empty group. `(ADR|IDR)-(\\d+)` against
        `IDR-007` previously produced no terms; now produces `007`.
        """
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.config import Config, FusionConfig, GraphConfig
        cfg = Config(
            repo_root=Path('.'),
            config_path=None,
            index_path=Path('x.db'),
            embedder_model='x', reranker_model='y',
            fusion=FusionConfig(),
            sources=(),
            graph=GraphConfig(),
            prepare_context_patterns=(r'(ADR|IDR)-(\d+)',),
        )
        content = 'See IDR-007 for the rationale, plus ADR-12 background.\n'
        terms = server._collect_terms(content, cfg)
        self.assertEqual(terms, ['007', '12'])


class SearchSourceQueryVariantTests(unittest.TestCase):
    def test_search_source_passes_decomposed_query_variants(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.config import FusionConfig

        query = "What caused webhook retries and how should workers handle idempotency?"
        calls = {}

        class _FakeSearcher:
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
            server._get_config = lambda: types.SimpleNamespace(fusion=FusionConfig())
            server._get_searcher = lambda: _FakeSearcher()
            server._get_model = lambda: _FakeModel()
            out = server._search_source(
                query,
                'full-emb',
                source_filter='lessons',
                top_k=5,
                top_n=20,
                dense_threshold=0.35,
                reconstitute=False,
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
        self.assertEqual(
            calls['kwargs']['query_variants'],
            [
                (query, 'full-emb'),
                ('What caused webhook retries', 'variant-emb-1'),
                ('How should workers handle idempotency', 'variant-emb-2'),
            ],
        )
        self.assertEqual(
            calls['embedded_texts'],
            [
                'What caused webhook retries',
                'How should workers handle idempotency',
            ],
        )

    def test_search_source_attaches_evidence_contract(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.config import FusionConfig

        class _FakeSearcher:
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
                index_signature=lambda: 'sig-1',
            )
            server._get_searcher = lambda: _FakeSearcher()
            server._get_model = lambda: types.SimpleNamespace(embed=lambda texts: iter([]))
            out = server._search_source(
                'query',
                'emb',
                source_filter='lessons',
                top_k=5,
                top_n=20,
                dense_threshold=0.35,
                reconstitute=False,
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

    def test_search_corpus_uses_one_unfiltered_global_search(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.config import FusionConfig

        query = "What prior traps apply to this review?"
        calls = {}

        class _FakeSearcher:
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


class RefreshArchiveGuardTests(unittest.TestCase):
    """NF-5: refresh_archive over MCP must require DAECORE_MCP_ALLOW_REFRESH=1.

    Prompt-injected agent calling refresh_archive should be a no-op with
    a clear error string, not a free DoS / corpus-swap vector.
    """
    def setUp(self):
        self._old = os.environ.pop('DAECORE_MCP_ALLOW_REFRESH', None)

    def tearDown(self):
        if self._old is not None:
            os.environ['DAECORE_MCP_ALLOW_REFRESH'] = self._old
        else:
            os.environ.pop('DAECORE_MCP_ALLOW_REFRESH', None)

    def test_default_off_returns_guard_message(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        result = server.refresh_archive()
        self.assertIn('DAECORE_MCP_ALLOW_REFRESH', result)
        self.assertIn('disabled over MCP', result)

    def test_opt_in_lets_it_through(self):
        """When the user opts in, the function tries to actually run.

        We don't drive a full rebuild here (no real index in tmp), but
        we DO assert it gets past the guard — the failure mode after
        crossing the gate is a regular config/index error, not the
        guard string.
        """
        os.environ['DAECORE_MCP_ALLOW_REFRESH'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)
        try:
            result = server.refresh_archive()
        except Exception as e:
            # Any error EXCEPT the guard string is fine — proves we
            # got past the gate and into the rebuild path.
            self.assertNotIn('DAECORE_MCP_ALLOW_REFRESH', str(e))
            return
        self.assertNotIn('disabled over MCP', result)


class BackgroundRebuildEmptySwapGuardTests(unittest.TestCase):
    """Codex finding: `_background_rebuild_and_swap` must NOT swap a
    zero-chunk temp DB over a populated existing index. Without the
    guard, a typo'd `[[sources]]` path or a missing-on-boot synced
    corpus dir during startup would silently wipe the working index.
    """

    def test_zero_chunks_against_populated_skips_swap(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        # Pretend `build_index_into` produced 0 chunks AND the existing
        # index file is populated. The swap path must refuse.
        from daecore import indexer
        with (
            patch.object(
                indexer, 'build_index_into',
                return_value={'chunk_count': 0, 'cached': 0, 'embedded': 0},
            ),
            patch.object(
                indexer, '_existing_index_is_populated',
                return_value=True,
            ),
            patch('os.replace') as mock_replace,
        ):
            # The Path.with_suffix produces a sibling .rebuild file.
            # We need it to "exist" briefly so the cleanup path tries
            # to unlink it after the guard refuses the swap.
            with patch.object(Path, 'exists', return_value=False):
                server._background_rebuild_and_swap()
            mock_replace.assert_not_called()

    def test_zero_chunks_with_override_env_proceeds(self):
        """`DAECORE_ALLOW_EMPTY_REBUILD=1` opts back into the original
        behavior (intentional clear). Mirrors `build_index`'s gate."""
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore import indexer
        os.environ['DAECORE_ALLOW_EMPTY_REBUILD'] = '1'
        try:
            with (
                patch.object(
                    indexer, 'build_index_into',
                    return_value={'chunk_count': 0},
                ),
                patch.object(
                    indexer, '_existing_index_is_populated',
                    return_value=True,
                ),
                patch('os.replace') as mock_replace,
                patch.object(Path, 'exists', return_value=False),
            ):
                # Doesn't matter if the swap actually completes — we just
                # want to confirm the guard does NOT short-circuit before
                # `os.replace` would be called.
                try:
                    server._background_rebuild_and_swap()
                except Exception:
                    pass  # downstream errors are out of scope
                mock_replace.assert_called()
        finally:
            os.environ.pop('DAECORE_ALLOW_EMPTY_REBUILD', None)


class VerifySchemaFtsCheckTests(unittest.TestCase):
    """NF-4: verify_schema must surface missing chunks_fts.

    Without this check the searcher's BM25 lane silently falls back to
    dense-only on FTS corruption / missing-table — a ~10pp recall drop
    with no log line.
    """
    def test_missing_chunks_fts_raises_schema_mismatch(self):
        import sqlite3

        from daecore import storage

        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name
        try:
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            try:
                cur = conn.cursor()
                # Build only what verify_schema's earlier checks need; skip chunks_fts.
                cur.execute('CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT)')
                cur.executemany(
                    'INSERT INTO daecore_meta (key, value) VALUES (?, ?)',
                    [('schema_version', str(storage.SCHEMA_VERSION)),
                     ('embedder_dim', str(storage.EMBED_DIM))],
                )
                cur.execute('CREATE TABLE chunks (id TEXT PRIMARY KEY, content TEXT)')
                cur.execute('CREATE TABLE vec_chunks (rowid INTEGER PRIMARY KEY, embedding BLOB)')
                conn.commit()
                with self.assertRaises(storage.SchemaMismatchError) as ctx:
                    storage.verify_schema(conn, embed_dim=storage.EMBED_DIM)
                self.assertIn('chunks_fts', str(ctx.exception))
                self.assertIn('BM25', str(ctx.exception))
            finally:
                conn.close()
        finally:
            try:
                os.unlink(db_path)
            except OSError:
                pass


class McpInputClampTests(unittest.TestCase):
    """MCP input clamps for `query`, `threshold`, `max_results`.

    Untrusted MCP tool inputs were once passed through unchecked. Long
    queries OOM the embedder; NaN/Inf thresholds silently disable the
    filter; oversized `max_results` balloons response payloads. The
    `_clamp_*` helpers tested here are the boundary-checks in front of
    every tool entry point.
    """

    @classmethod
    def setUpClass(cls):
        cls.server, _ = _load_server_with_config(_BASIC_TOML)

    def test_clamp_query_rejects_non_string(self):
        with self.assertRaises(ValueError):
            self.server._clamp_query(123)
        with self.assertRaises(ValueError):
            self.server._clamp_query(None)

    def test_clamp_query_rejects_empty(self):
        with self.assertRaises(ValueError):
            self.server._clamp_query('')
        with self.assertRaises(ValueError):
            self.server._clamp_query('   ')

    def test_clamp_query_caps_long_input(self):
        long = 'x' * 10_000
        out = self.server._clamp_query(long)
        self.assertEqual(len(out), self.server._MCP_MAX_QUERY_CHARS)

    def test_clamp_query_passes_short_through(self):
        self.assertEqual(self.server._clamp_query('hello'), 'hello')

    def test_clamp_threshold_returns_default_on_garbage(self):
        d = self.server._MCP_DEFAULT_THRESHOLD
        self.assertEqual(self.server._clamp_threshold('not-a-number'), d)
        self.assertEqual(self.server._clamp_threshold(None), d)

    def test_clamp_threshold_rejects_nan_and_inf(self):
        # NaN / Inf would silently disable the threshold filter.
        d = self.server._MCP_DEFAULT_THRESHOLD
        self.assertEqual(self.server._clamp_threshold(float('nan')), d)
        self.assertEqual(self.server._clamp_threshold(float('inf')), d)
        self.assertEqual(self.server._clamp_threshold(float('-inf')), d)

    def test_clamp_threshold_clips_to_unit_interval(self):
        self.assertEqual(self.server._clamp_threshold(-0.5), 0.0)
        self.assertEqual(self.server._clamp_threshold(1.5), 1.0)
        self.assertEqual(self.server._clamp_threshold(0.42), 0.42)

    def test_clamp_max_results_caps_upper_bound(self):
        self.assertEqual(self.server._clamp_max_results(99999), self.server._MCP_MAX_RESULTS)

    def test_clamp_max_results_floors_zero_and_negative(self):
        self.assertEqual(self.server._clamp_max_results(0), 1)
        self.assertEqual(self.server._clamp_max_results(-5), 1)

    def test_clamp_max_results_default_on_garbage(self):
        # Unparseable input falls back to default 20, NOT to 1 (which
        # would silently shrink result sets in the noisy case).
        self.assertEqual(self.server._clamp_max_results('not-an-int'), 20)
        self.assertEqual(self.server._clamp_max_results(None), 20)


class BannerTests(unittest.TestCase):
    """The one-line `**\\`Daecore\\`** · tool · N hits · Tms` banner.

    The banner is the visible signal that an MCP tool result came from
    Daecore. Behavioural pins:
      * Default style is `badge` (bold + tinted `Daecore`).
      * `DAECORE_BANNER_STYLE` selects bold / code / badge; unknown values
        fall back to badge silently (env vars are user input — never crash).
      * `DAECORE_BANNER=0` suppresses the banner entirely (CI / pipelines that
        re-render output don't want a markdown header injected).
      * Hit count is singular-aware (`1 hit`, `2 hits`).
      * `hits=None` skips the hit segment but still shows latency.
    """

    def setUp(self):
        _stub_deps()
        self.server = importlib.import_module('daecore.server')
        # Snapshot env so style toggles don't leak across tests.
        self._saved_env = {
            k: os.environ.get(k)
            for k in ('DAECORE_BANNER', 'DAECORE_BANNER_STYLE')
        }
        for k in ('DAECORE_BANNER', 'DAECORE_BANNER_STYLE'):
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_default_is_badge_style(self):
        b = self.server._format_banner('prepare_context', 4, 47.0)
        self.assertTrue(b.startswith('**`Daecore`**'))
        self.assertIn(' · prepare_context · ', b)
        self.assertIn(' · 4 hits · ', b)
        self.assertTrue(b.endswith(' · 47ms'))

    def test_bold_style(self):
        os.environ['DAECORE_BANNER_STYLE'] = 'bold'
        b = self.server._format_banner('recall_lessons', 1, 12.4)
        self.assertTrue(b.startswith('**Daecore** · '))
        # No backtick token in bold variant.
        self.assertNotIn('`Daecore`', b)

    def test_code_style(self):
        os.environ['DAECORE_BANNER_STYLE'] = 'code'
        b = self.server._format_banner('recall_lessons', 0, 8.0)
        self.assertTrue(b.startswith('`Daecore` · '))
        # No bold wrap in code variant.
        self.assertFalse(b.startswith('**'))

    def test_unknown_style_falls_back_to_badge(self):
        # User input via env var — we can't crash on garbage, but we
        # also can't silently render it (would mean any string becomes
        # a style alias). Fall back to the safe default.
        os.environ['DAECORE_BANNER_STYLE'] = 'rainbow'
        b = self.server._format_banner('health', 2537, 4.2)
        self.assertTrue(b.startswith('**`Daecore`**'))

    def test_singular_hit_pluralization(self):
        b = self.server._format_banner('recall_lessons', 1, 5.0)
        self.assertIn(' · 1 hit · ', b)
        self.assertNotIn('1 hits', b)

    def test_hits_none_skips_segment(self):
        # `refresh_archive` reports chunk count as hits, but a future
        # tool may not have a meaningful "hit" semantic — `hits=None`
        # must drop the segment cleanly without leaving an empty `· ·`.
        b = self.server._format_banner('some_tool', None, 100.0)
        self.assertNotIn(' · None ', b)
        self.assertNotIn(' ·  · ', b)
        self.assertEqual(b, '**`Daecore`** · some_tool · 100ms')

    def test_banner_disabled_returns_body_unchanged(self):
        os.environ['DAECORE_BANNER'] = '0'
        body = 'plain tool output'
        out = self.server._wrap_with_banner('recall_lessons', body, 3, 50.0)
        self.assertEqual(out, body)

    def test_wrap_prepends_banner_with_blank_line(self):
        # Two newlines between banner and body so a markdown renderer
        # treats them as separate blocks (otherwise the body's first
        # heading collides with the banner line).
        body = '## Some Heading\n- bullet'
        out = self.server._wrap_with_banner('prepare_context', body, 1, 10.0)
        lines = out.split('\n')
        self.assertEqual(lines[1], '')
        self.assertTrue(lines[0].startswith('**`Daecore`**'))
        self.assertEqual('\n'.join(lines[2:]), body)


class ResultCacheTests(unittest.TestCase):
    """LRU result cache. Covers:
      * miss returns None, then put + get returns the body
      * bound = `_CACHE_MAX`; oldest entry evicted on overflow
      * `_cache_clear` empties everything
      * `DAECORE_RESULT_CACHE=0` disables cache entirely (get returns None
        even after put)
      * mtime-based invalidation: changing the index DB mtime drops the
        cache on next read (defends against out-of-band CLI rebuilds)
    """

    def setUp(self):
        _stub_deps()
        self.server = importlib.import_module('daecore.server')
        # Each test starts with a clean cache.
        self.server._cache_clear()
        # Pin the mtime watermark above any real file's mtime so the
        # automatic stale-detection in `_cache_get` doesn't flush our
        # synthetic entries on the first read. Tests that exercise the
        # mtime path override this explicitly.
        self.server._CACHE_INDEX_MTIME = float('inf')
        self._saved = os.environ.get('DAECORE_RESULT_CACHE')
        os.environ.pop('DAECORE_RESULT_CACHE', None)

    def tearDown(self):
        if self._saved is None:
            os.environ.pop('DAECORE_RESULT_CACHE', None)
        else:
            os.environ['DAECORE_RESULT_CACHE'] = self._saved
        self.server._cache_clear()

    def test_miss_then_hit(self):
        key = ('recall_lessons', 'a query', 0.35, 20)
        self.assertIsNone(self.server._cache_get(key))
        self.server._cache_put(key, 'BODY', 5)
        # Second get hits. _cache_put stores a (body, hits, results)
        # 3-tuple — the trailing `results` field caches the raw search
        # output so SSE `query_recorded` events fire on cache hits too.
        got = self.server._cache_get(key)
        self.assertEqual(got, ('BODY', 5, None))

    def test_lru_eviction_at_bound(self):
        # Fill past the bound and confirm the oldest entry is evicted.
        bound = self.server._CACHE_MAX
        for i in range(bound + 5):
            self.server._cache_put(('t', f'q{i}', 0.0, 1), f'b{i}', i)
        # Cache holds at most _CACHE_MAX entries.
        self.assertLessEqual(len(self.server._RESULT_CACHE), bound)
        # The very first inserts were evicted.
        self.assertIsNone(self.server._cache_get(('t', 'q0', 0.0, 1)))
        # Recent inserts survived.
        recent_key = ('t', f'q{bound + 4}', 0.0, 1)
        self.assertIsNotNone(self.server._cache_get(recent_key))

    def test_clear_empties(self):
        self.server._cache_put(('t', 'q', 0.0, 1), 'b', 1)
        self.server._cache_clear()
        self.assertIsNone(self.server._cache_get(('t', 'q', 0.0, 1)))

    def test_disabled_via_env_returns_none(self):
        os.environ['DAECORE_RESULT_CACHE'] = '0'
        # Even after put, get returns None when disabled.
        self.server._cache_put(('t', 'q', 0.0, 1), 'b', 1)
        self.assertIsNone(self.server._cache_get(('t', 'q', 0.0, 1)))

    def test_mtime_invalidation(self):
        # Pin the watermark to a known finite value so we control the
        # whole test flow (setUp's `inf` would mask the bump).
        from unittest.mock import patch

        self.server._CACHE_INDEX_MTIME = 1000.0

        key = ('t', 'q', 0.0, 1)
        self.server._cache_put(key, 'OLD', 1)

        # First get with a stat that doesn't exceed the watermark — hit.
        class _SameStat:
            st_mtime = 1000.0

        with patch.object(Path, 'stat', return_value=_SameStat()):
            # 3-tuple shape mirrors the (body, hits, results) write path.
            self.assertEqual(self.server._cache_get(key), ('OLD', 1, None))

        # Bump mtime past the watermark — next get must invalidate.
        class _NewerStat:
            st_mtime = 2000.0

        with patch.object(Path, 'stat', return_value=_NewerStat()):
            self.assertIsNone(self.server._cache_get(key))


class MetadataPropagationTests(unittest.TestCase):
    """The MCP server advertises `instructions` to the client and each
    auto-generated `recall_<source>` carries a sharpened "Call when:"
    docstring. These are the levers Claude reads to decide whether to
    invoke a tool — losing them silently regresses proactive use.
    """

    def test_fastmcp_instructions_present(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        # FastMCP stub stores constructor kwargs on the instance via
        # **_kwargs; assert the instructions string was passed through.
        self.assertTrue(hasattr(server, '_INSTRUCTIONS'))
        text = server._INSTRUCTIONS
        # Spot-check the actionable sentences agents need to read.
        # Case-insensitive — phrasing may evolve, the semantic anchor is
        # the proactive-call guidance.
        lower = text.lower()
        self.assertIn('call proactively', lower)
        self.assertIn('recall_<source>', text)
        self.assertIn('prepare_context', text)
        # Post-2026-05-06 routing redesign: instructions must enumerate
        # source intents so agents pick by intent rather than reflex.
        self.assertIn('INTENT-TO-TOOL TABLE', text)
        self.assertIn('prepare_brief', text)

    def test_recall_tool_docstring_has_use_when(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        # `_make_recall_tool` takes both the focal source and the full
        # source list (used to build the zero-result routing nudge — see
        # `_routing_nudge`).
        from daecore.config import SourceConfig
        src = SourceConfig(
            name='lessons',
            parser='bullet_lessons',
            path='x.md',
            purpose='Past failures and patterns.',
            examples=('what gotcha exists for X?',),
        )
        other = SourceConfig(
            name='decisions',
            parser='markdown_section',
            path='d',
            purpose='Design rationale.',
        )
        tool = server._make_recall_tool(src, (src, other))
        self.assertIn('**Use when:**', tool.__doc__)
        self.assertIn('Past failures and patterns', tool.__doc__)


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
        self.assertIn('authority than canonical', flat)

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
        with patch('daecore.context_composer.retrieve_memory_context',
                   return_value=fake_context), \
             patch('daecore.memory.MemoryStore', autospec=True) as fake_store:
            fake_store.return_value = object()
            body = server.recall_memory('regional payout fees')
        self.assertIn('Generated Memory', body)
        self.assertIn('memory:m-abc', body)
        self.assertIn('long', body)
        self.assertIn('validated', body)

    def test_recall_memory_zero_result_routing_nudge(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        empty_context = {'items': [], 'filtered_total': 0,
                         'filtered_reasons': {}}
        with patch('daecore.context_composer.retrieve_memory_context',
                   return_value=empty_context), \
             patch('daecore.memory.MemoryStore', autospec=True):
            body = server.recall_memory('topic with no memory')
        # Zero-result body must point the agent at canonical fallbacks
        # instead of leaving them stranded.
        self.assertIn('No matching generated memory', body)
        self.assertIn('prepare_brief', body)
        self.assertIn('recall_<source>', body)

    def test_recall_memory_logs_max_results_to_query_log(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        empty = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
        with patch('daecore.context_composer.retrieve_memory_context',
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
        with patch('daecore.context_composer.retrieve_memory_context',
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


class PrepareAgentContextBudgetTests(unittest.TestCase):
    """Pin the 10+10 budget contract from the 2026-05-08 ADR.

    Default budget is 10 corpus + 10 memory = 20 chunks total. Legacy
    `max_per_source` callers must keep working via DeprecationWarning
    + per-source-quota → max_corpus mapping.
    """

    def test_default_budget_is_10_corpus_10_memory(self):
        import inspect
        server, _ = _load_server_with_config(_BASIC_TOML)
        sig = inspect.signature(server.prepare_agent_context)
        self.assertEqual(sig.parameters['max_corpus'].default, 10)
        self.assertEqual(sig.parameters['max_memory'].default, 10)
        self.assertIsNone(sig.parameters['max_per_source'].default)

    def test_legacy_max_per_source_emits_deprecation_warning(self):
        import warnings
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        empty_memory = {'items': [], 'filtered_total': 0,
                        'filtered_reasons': {}}
        with patch.object(server, '_search_corpus', return_value=[]), \
             patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch('daecore.context_composer.retrieve_memory_context',
                   return_value=empty_memory), \
             patch('daecore.memory.MemoryStore', autospec=True):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                server.prepare_agent_context('q', max_per_source=4)
            deprecation = [w for w in caught
                           if issubclass(w.category, DeprecationWarning)]
            self.assertEqual(len(deprecation), 1)
            self.assertIn('max_per_source', str(deprecation[0].message))

    def test_json_format_returns_parseable_json_without_banner(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()
        empty_memory = {'items': [], 'filtered_total': 0,
                        'filtered_reasons': {}}
        with patch.object(server, '_search_corpus', return_value=[]), \
             patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch('daecore.context_composer.retrieve_memory_context',
                   return_value=empty_memory), \
             patch('daecore.memory.MemoryStore', autospec=True):
            body = server.prepare_agent_context('q', format='json')

        payload = json.loads(body)
        self.assertEqual(payload['query'], 'q')
        self.assertNotIn('Daecore:', body.splitlines()[0])

    def test_prepare_agent_context_retrieves_memory_on_repeated_calls(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()
        empty_memory = {'items': [], 'filtered_total': 0,
                        'filtered_reasons': {}}
        with patch.object(server, '_search_corpus', return_value=[]), \
             patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch('daecore.context_composer.retrieve_memory_context',
                   return_value=empty_memory) as fake_retrieve, \
             patch('daecore.memory.MemoryStore', autospec=True):
            server.prepare_agent_context('q')
            server.prepare_agent_context('q')

        self.assertEqual(fake_retrieve.call_count, 2)

    def test_prepare_agent_context_uses_single_global_corpus_search(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()
        empty_memory = {'items': [], 'filtered_total': 0,
                        'filtered_reasons': {}}

        with patch.object(server, '_search_corpus', return_value=[]) as fake_search, \
             patch.object(server, '_search_source',
                          side_effect=AssertionError('per-source fanout used')), \
             patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch('daecore.context_composer.retrieve_memory_context',
                   return_value=empty_memory), \
             patch('daecore.memory.MemoryStore', autospec=True):
            server.prepare_agent_context('q', max_corpus=8, max_memory=6)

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
            'parser = "bullet_lessons"\n'
            '[[sources]]\n'
            'name = "errors"\n'
            'path = "docs/errors.md"\n'
            'parser = "bullet_errors"\n'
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
             patch('daecore.context_composer.retrieve_memory_context',
                   return_value=empty_memory), \
             patch('daecore.memory.MemoryStore', autospec=True):
            body = server.prepare_agent_context(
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
        body = server.prepare_agent_context('q', source_profile='not-a-profile')
        self.assertIn('ERROR: unknown source_profile', body)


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
    """ADR `2026-05-08-daecore-memory-write-policy.md` Phase 2.5. The
    `remember` MCP tool is the agent-reachable write surface — it
    forces `state='candidate'` (per Decision 3 tiered-trust), stamps
    `source` from MCP `clientInfo.name`, and auto-detects `scope` from
    the server's working directory.
    """

    def _temp_store_config(self, td):
        return types.SimpleNamespace(repo_root=Path(td))

    def _ctx_with_client(self, client_name):
        info = types.SimpleNamespace(name=client_name)
        params = types.SimpleNamespace(clientInfo=info)
        sess = types.SimpleNamespace()
        sess.client_params = params
        return types.SimpleNamespace(session=sess)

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
        from daecore.store.write_queue import WriteQueue

        store = MemoryStore(self._temp_store_config(td))
        # Swap the write_queue singleton's memory_store to the test store,
        # then drain. Reset the singleton so subsequent calls get a fresh one.
        wq = server._get_write_queue()
        wq._memory_store = store
        wq._drain_once()
        server._write_queue = None  # reset so next call gets a fresh singleton

    def test_remember_writes_record_in_candidate_state(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._config = self._temp_store_config(td)
            server._write_queue = None  # ensure fresh queue uses this config
            ctx = self._ctx_with_client('claude-code')
            body = server.remember(
                content="trap: cosine threshold mis-tuned for BGE",
                types=['trap', 'pattern'],
                ctx=ctx,
            )
            self.assertIn('Stored memory', body)
            self.assertIn('candidate', body)  # Decision 3: freeform → candidate
            self._flush_queue(server, td)
            from daecore.memory import MemoryStore
            store = MemoryStore(self._temp_store_config(td))
            records = list(store.list_records())
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].state.value, 'candidate')
            self.assertEqual(records[0].types, ['trap', 'pattern'])

    def test_remember_stamps_source_from_clientinfo(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._config = self._temp_store_config(td)
            server._write_queue = None
            ctx = self._ctx_with_client('Codex CLI')
            server.remember(content="observation a", ctx=ctx)
            self._flush_queue(server, td)
            from daecore.memory import MemoryStore
            store = MemoryStore(self._temp_store_config(td))
            r = list(store.list_records())[0]
            # `Codex CLI` normalises to `codex-cli` per `_extract_agent_attribution`.
            self.assertEqual(r.source, 'codex-cli')
            self.assertEqual(r.source_origin, 'stamped')

    def test_remember_agent_scope_override(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._config = self._temp_store_config(td)
            server._write_queue = None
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
            server._config = self._temp_store_config(td)
            server._write_queue = None
            ctx = self._ctx_with_client('claude-code')
            server.remember(content="auto-scope memory", ctx=ctx)
            self._flush_queue(server, td)
            from daecore.memory import MemoryStore
            store = MemoryStore(self._temp_store_config(td))
            r = list(store.list_records())[0]
            self.assertEqual(r.scope, str(Path(td).resolve()))

    def test_remember_invalid_tier_returns_error(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._config = self._temp_store_config(td)
            ctx = self._ctx_with_client('claude-code')
            body = server.remember(
                content="broken tier",
                tier='galactic',
                ctx=ctx,
            )
            self.assertIn('ERROR', body)

    def test_remember_reports_unpersisted_write_failure(self):
        # Delta 1: remember now routes through WriteQueue.write (WAL-first).
        # Simulate a WAL write failure by patching WriteQueue.write directly.
        server, _ = _load_server_with_config(_BASIC_TOML)
        import unittest.mock
        with tempfile.TemporaryDirectory() as td:
            server._config = self._temp_store_config(td)
            server._write_queue = None
            ctx = self._ctx_with_client('claude-code')
            with unittest.mock.patch(
                'daecore.store.write_queue.WriteQueue.write',
                side_effect=OSError('timed out waiting for memory store lock'),
            ):
                body = server.remember(
                    content="write should not claim success",
                    ctx=ctx,
                )

            self.assertIn('ERROR', body)
            self.assertIn('timed out waiting for memory store lock', body)

    def test_remember_reports_unpersisted_write_os_errors(self):
        # Delta 1: patch WriteQueue.write to simulate a disk failure.
        server, _ = _load_server_with_config(_BASIC_TOML)
        import unittest.mock
        with tempfile.TemporaryDirectory() as td:
            server._config = self._temp_store_config(td)
            server._write_queue = None
            ctx = self._ctx_with_client('claude-code')
            with unittest.mock.patch(
                'daecore.store.write_queue.WriteQueue.write',
                side_effect=OSError('disk write failed'),
            ):
                body = server.remember(
                    content="write should not claim success",
                    ctx=ctx,
                )

            self.assertIn('ERROR', body)
            self.assertIn('disk write failed', body)


class Phase2RecallMemoryScopeMcpTests(unittest.TestCase):
    """ADR Decision 6 / Phase 2. The `recall_memory` MCP tool exposes a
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

        with patch('daecore.context_composer.retrieve_memory_context',
                   side_effect=fake_retrieve), \
             patch('daecore.memory.MemoryStore', autospec=True):
            server.recall_memory('q', scope='git@github.com:user/repo-a.git')
        self.assertEqual(captured['scope'], 'git@github.com:user/repo-a.git')

    def test_recall_memory_zero_result_with_scope_hints_at_broader_span(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        empty = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
        with patch('daecore.context_composer.retrieve_memory_context',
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
        # record to ACTIVE through the Phase 1.5 gate.
        from daecore.memory import MemoryStore, MemoryState, MemoryTier
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._config = cfg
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
        from daecore.memory import MemoryStore, MemoryState, MemoryTier
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._config = cfg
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
        from daecore.memory import MemoryStore, MemoryState, MemoryTier
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._config = cfg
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
        # `recall_memory` MCP tool and `prepare_agent_context`). Two
        # distinct queries surfacing the same record must promote it.
        from daecore.memory import MemoryStore, MemoryState, MemoryTier
        from daecore.context_composer import retrieve_memory_context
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
    """ADR `2026-05-08-daecore-memory-write-policy.md` Decision 4 / Phase 3.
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
        from daecore.memory import MemoryStore, MemoryEventType, MemoryTier
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._config = cfg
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
            server._config = self._temp_store_config(td)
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
        from daecore.memory import MemoryStore, MemoryTier, MemoryState
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._config = cfg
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
        from daecore.memory import MemoryStore, MemoryEventType, MemoryTier
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._config = cfg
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
            server._config = cfg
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
            server._config = cfg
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
            server._config = cfg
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
            server._config = self._temp_store_config(td)
            ctx = self._ctx_with_client('claude-code')
            body = server.resolve_conflict(
                memory_record_id='m', resolution='made_up', note='n', ctx=ctx,
            )
            self.assertIn('ERROR', body)
            self.assertIn('made_up', body)

    def test_resolve_unknown_record_returns_error(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._config = self._temp_store_config(td)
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
        from daecore.memory import MemoryStore, MemoryEventType, MemoryTier
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._config = cfg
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


class Phase8bProfileWarmupTests(unittest.TestCase):
    """Cold-start instrumentation — `DAECORE_PROFILE_WARMUP=1` env gate.

    Lines emit to stderr only when the env var is `'1'`. Silent
    default protects production stderr; opt-in dictates the surgery
    in `.claude/handoffs/2026-05-09-daecore-latency-phase8b.md`.

    File sink is always-on (see `_profile_io`); these tests assert the
    stderr surface specifically. The fixture redirects the file sink
    to a tempdir so production `~/.daecore/profile.log` stays clean
    during test runs.
    """

    def setUp(self) -> None:
        from daecore import _profile_io
        self._orig = os.environ.pop('DAECORE_PROFILE_WARMUP', None)
        self._orig_log_path = os.environ.pop('DAECORE_PROFILE_LOG_PATH', None)
        self._tmpdir = tempfile.mkdtemp(prefix='daecore-profile-test-')
        os.environ['DAECORE_PROFILE_LOG_PATH'] = str(Path(self._tmpdir) / 'profile.log')
        _profile_io._reset_for_tests()

    def tearDown(self) -> None:
        from daecore import _profile_io
        _profile_io._reset_for_tests()
        if self._orig is None:
            os.environ.pop('DAECORE_PROFILE_WARMUP', None)
        else:
            os.environ['DAECORE_PROFILE_WARMUP'] = self._orig
        if self._orig_log_path is None:
            os.environ.pop('DAECORE_PROFILE_LOG_PATH', None)
        else:
            os.environ['DAECORE_PROFILE_LOG_PATH'] = self._orig_log_path
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def _capture(self, server, fn, *args, **kwargs):
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            fn(*args, **kwargs)
        return buf.getvalue()

    def test_profile_silent_when_env_unset(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(server, server._profile, 'config_load', 12.3)
        self.assertEqual(out, '')

    def test_profile_silent_when_env_zero(self):
        os.environ['DAECORE_PROFILE_WARMUP'] = '0'
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(server, server._profile, 'config_load', 12.3)
        self.assertEqual(out, '')

    def test_profile_emits_when_env_one(self):
        os.environ['DAECORE_PROFILE_WARMUP'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(server, server._profile, 'config_load', 12.3)
        self.assertEqual(out.strip(), 'daecore profile: config_load 12.3ms')

    def test_profile_state_dump_when_env_one(self):
        os.environ['DAECORE_PROFILE_WARMUP'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(
            server, server._profile_state,
            first_build=False, stale=True, skip=False,
        )
        self.assertIn('daecore profile: state', out)
        self.assertIn('first_build=False', out)
        self.assertIn('stale=True', out)
        self.assertIn('skip=False', out)

    def test_profile_state_silent_when_env_unset(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(
            server, server._profile_state, first_build=True, stale=False, skip=False,
        )
        self.assertEqual(out, '')

    def test_profile_format_one_decimal_ms(self):
        # Decimal precision pinned: post-trace grep relies on `\d+\.\dms` shape.
        os.environ['DAECORE_PROFILE_WARMUP'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(server, server._profile, 'embedder_warmup', 8400.234)
        self.assertEqual(out.strip(), 'daecore profile: embedder_warmup 8400.2ms')


class Phase8bProfileRecallTests(unittest.TestCase):
    """Per-call recall instrumentation — `DAECORE_PROFILE_RECALL=1` env gate.

    Phase 8b reframe (2026-05-09): warmup trace showed cold-start is
    1.9s (well under 3s p95); the 766s hangs in the MCP debug log
    live in the recall path, not warmup. `_profile_recall` distinct
    prefix (`daecore recall profile:`) so warmup and recall traces
    grep apart cleanly. Marker stages (cache_hit / cache_miss) emit
    without a duration; timed stages share warmup's `\\d+\\.\\dms`
    decimal contract.

    File sink is always-on (see `_profile_io`); these tests assert the
    stderr surface specifically. The fixture redirects the file sink
    to a tempdir so production `~/.daecore/profile.log` stays clean
    during test runs.
    """

    def setUp(self) -> None:
        from daecore import _profile_io
        self._orig = os.environ.pop('DAECORE_PROFILE_RECALL', None)
        # Also clear warmup env so cross-talk can't masquerade as a pass.
        self._orig_warmup = os.environ.pop('DAECORE_PROFILE_WARMUP', None)
        self._orig_log_path = os.environ.pop('DAECORE_PROFILE_LOG_PATH', None)
        self._tmpdir = tempfile.mkdtemp(prefix='daecore-profile-test-')
        os.environ['DAECORE_PROFILE_LOG_PATH'] = str(Path(self._tmpdir) / 'profile.log')
        _profile_io._reset_for_tests()

    def tearDown(self) -> None:
        from daecore import _profile_io
        _profile_io._reset_for_tests()
        if self._orig is None:
            os.environ.pop('DAECORE_PROFILE_RECALL', None)
        else:
            os.environ['DAECORE_PROFILE_RECALL'] = self._orig
        if self._orig_warmup is not None:
            os.environ['DAECORE_PROFILE_WARMUP'] = self._orig_warmup
        if self._orig_log_path is None:
            os.environ.pop('DAECORE_PROFILE_LOG_PATH', None)
        else:
            os.environ['DAECORE_PROFILE_LOG_PATH'] = self._orig_log_path
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def _capture(self, server, fn, *args, **kwargs):
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            fn(*args, **kwargs)
        return buf.getvalue()

    def test_profile_recall_silent_when_env_unset(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(server, server._profile_recall, 'query_embed', 145.3)
        self.assertEqual(out, '')

    def test_profile_recall_silent_when_warmup_only_set(self):
        # Recall env is the gate; warmup env must NOT enable recall.
        os.environ['DAECORE_PROFILE_WARMUP'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(server, server._profile_recall, 'query_embed', 145.3)
        self.assertEqual(out, '')

    def test_profile_recall_emits_timed_stage(self):
        os.environ['DAECORE_PROFILE_RECALL'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(server, server._profile_recall, 'query_embed', 145.345)
        self.assertEqual(out.strip(), 'daecore recall profile: query_embed 145.3ms')

    def test_profile_recall_emits_marker_stage(self):
        # `dt_ms=None` means a no-duration marker (cache_hit / cache_miss).
        os.environ['DAECORE_PROFILE_RECALL'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(server, server._profile_recall, 'cache_hit')
        self.assertEqual(out.strip(), 'daecore recall profile: cache_hit')

    def test_searcher_module_has_profile_recall_helper(self):
        # `searcher.py` library code carries its own `_profile_recall` so
        # `hybrid_search` instrumentation doesn't import `server`. Validate
        # the surface exists and respects the same env gate.
        from daecore import searcher
        os.environ['DAECORE_PROFILE_RECALL'] = '1'
        out = self._capture(server := searcher, searcher._profile_recall,
                            'search_rerank', 1842.91)
        self.assertEqual(out.strip(), 'daecore recall profile: search_rerank 1842.9ms')

    def test_searcher_profile_recall_silent_when_env_unset(self):
        from daecore import searcher
        out = self._capture(searcher, searcher._profile_recall, 'search_dense', 12.4)
        self.assertEqual(out, '')


class Phase8bRerankerEagerLoadTests(unittest.TestCase):
    """Win #1 default-flipped rerank to opt-in (`DAECORE_RERANK_MODE` ∈
    {'replace','merge'} required), but warmup was still eagerly loading
    the reranker model — Phase 8b trace 2026-05-09 caught this costing
    ~7 minutes on cold disk Windows + DirectML while a concurrent
    recall's `_embed` blocked 294687ms on shared compute. Gate eager
    load on the same env contract the recall path uses; lazy-load via
    `searcher._rerank -> _init_reranker` covers the case where mode is
    enabled later.
    """

    def setUp(self) -> None:
        self._orig_mode = os.environ.pop('DAECORE_RERANK_MODE', None)

    def tearDown(self) -> None:
        if self._orig_mode is None:
            os.environ.pop('DAECORE_RERANK_MODE', None)
        else:
            os.environ['DAECORE_RERANK_MODE'] = self._orig_mode

    def test_unset_env_skips_eager_load(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        mode, eager = server._resolve_rerank_eager()
        self.assertEqual(mode, '')
        self.assertFalse(eager)

    def test_empty_env_skips_eager_load(self):
        os.environ['DAECORE_RERANK_MODE'] = ''
        server, _ = _load_server_with_config(_BASIC_TOML)
        mode, eager = server._resolve_rerank_eager()
        self.assertFalse(eager)

    def test_replace_mode_triggers_eager_load(self):
        os.environ['DAECORE_RERANK_MODE'] = 'replace'
        server, _ = _load_server_with_config(_BASIC_TOML)
        mode, eager = server._resolve_rerank_eager()
        self.assertEqual(mode, 'replace')
        self.assertTrue(eager)

    def test_merge_mode_triggers_eager_load(self):
        os.environ['DAECORE_RERANK_MODE'] = 'merge'
        server, _ = _load_server_with_config(_BASIC_TOML)
        mode, eager = server._resolve_rerank_eager()
        self.assertEqual(mode, 'merge')
        self.assertTrue(eager)

    def test_uppercase_mode_normalized_to_lower(self):
        # The recall path at searcher.py:937-938 lowercases before the
        # set-membership check; warmup must match the same contract or
        # mode='REPLACE' would silently disable eager load while still
        # triggering rerank at recall time (worst of both worlds).
        os.environ['DAECORE_RERANK_MODE'] = 'REPLACE'
        server, _ = _load_server_with_config(_BASIC_TOML)
        mode, eager = server._resolve_rerank_eager()
        self.assertEqual(mode, 'replace')
        self.assertTrue(eager)

    def test_unknown_mode_skips_eager_load(self):
        # Anything outside {replace, merge} is a no-op at recall time;
        # warmup must agree.
        os.environ['DAECORE_RERANK_MODE'] = 'off'
        server, _ = _load_server_with_config(_BASIC_TOML)
        mode, eager = server._resolve_rerank_eager()
        self.assertEqual(mode, 'off')
        self.assertFalse(eager)

    # Integration coverage (warmup wires through the helper correctly) is
    # left to the live trace on `~/.daecore/profile.log` rather than mocking
    # _warmup's full dependency graph here — earlier tests in this file
    # patch `server._get_config` via `try/finally` blocks against a
    # specific module instance, and even with `_load_server_with_config`
    # re-importing `daecore.server` on each call, we hit residual state when
    # the integration-style stubs run after those patches. The wiring is a
    # one-line guard (`if not rerank_eager: return`) directly readable in
    # `server._warmup`'s `_track_rerank` closure; the helper-level tests
    # above lock the env-var contract.


class Phase8bProfileFileSinkTests(unittest.TestCase):
    """File sink — durable trace capture for `/mcp` reconnect scenarios.

    Stderr-gated emission alone misses the 766s recall hang because
    Claude Code's MCP subprocess stderr isn't surfaced and `/mcp`
    reconnect respawns daecore-mcp with the parent's launch-time env.
    The file sink (`_profile_io.profile_write`) writes every profile
    line to `~/.daecore/profile.log` (overrideable via
    `DAECORE_PROFILE_LOG_PATH`) regardless of the stderr env gate, so
    the next reproduction lands on disk for post-mortem.
    """

    def setUp(self) -> None:
        from daecore import _profile_io
        self._orig_warmup = os.environ.pop('DAECORE_PROFILE_WARMUP', None)
        self._orig_recall = os.environ.pop('DAECORE_PROFILE_RECALL', None)
        self._orig_disable = os.environ.pop('DAECORE_DISABLE_PROFILE_FILE', None)
        self._orig_log_path = os.environ.pop('DAECORE_PROFILE_LOG_PATH', None)
        self._tmpdir = tempfile.mkdtemp(prefix='daecore-profile-test-')
        self._log_path = Path(self._tmpdir) / 'profile.log'
        os.environ['DAECORE_PROFILE_LOG_PATH'] = str(self._log_path)
        _profile_io._reset_for_tests()

    def tearDown(self) -> None:
        from daecore import _profile_io
        _profile_io._reset_for_tests()
        for key, val in [
            ('DAECORE_PROFILE_WARMUP', self._orig_warmup),
            ('DAECORE_PROFILE_RECALL', self._orig_recall),
            ('DAECORE_DISABLE_PROFILE_FILE', self._orig_disable),
            ('DAECORE_PROFILE_LOG_PATH', self._orig_log_path),
        ]:
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_recall_appends_to_log_even_when_stderr_gate_unset(self):
        # The whole point: file sink is independent of DAECORE_PROFILE_RECALL.
        # If you can't capture the hang via stderr, the file is the fallback.
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._profile_recall('query_embed', 145.345)
        contents = self._log_path.read_text(encoding='utf-8')
        self.assertIn('daecore recall profile: query_embed 145.3ms', contents)

    def test_warmup_appends_to_log_even_when_stderr_gate_unset(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._profile('embedder_warmup', 8400.234)
        contents = self._log_path.read_text(encoding='utf-8')
        self.assertIn('daecore profile: embedder_warmup 8400.2ms', contents)

    def test_warmup_state_appends_to_log_even_when_stderr_gate_unset(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._profile_state(first_build=False, stale=True, skip=False)
        contents = self._log_path.read_text(encoding='utf-8')
        self.assertIn('daecore profile: state', contents)
        self.assertIn('first_build=False', contents)
        self.assertIn('stale=True', contents)

    def test_searcher_recall_appends_to_log_even_when_stderr_gate_unset(self):
        # `searcher._profile_recall` is the duplicated copy used by
        # `hybrid_search` callsites — must hit the same file sink.
        from daecore import searcher
        searcher._profile_recall('search_dense', 18.0)
        contents = self._log_path.read_text(encoding='utf-8')
        self.assertIn('daecore recall profile: search_dense 18.0ms', contents)

    def test_marker_stage_appends_without_duration(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._profile_recall('cache_hit')
        contents = self._log_path.read_text(encoding='utf-8')
        self.assertIn('daecore recall profile: cache_hit\n', contents)
        # Marker lines must not carry a duration suffix.
        self.assertNotRegex(
            contents, r'daecore recall profile: cache_hit \d+\.\dms',
        )

    def test_disable_env_skips_file_write(self):
        os.environ['DAECORE_DISABLE_PROFILE_FILE'] = '1'
        from daecore import _profile_io
        _profile_io._reset_for_tests()  # re-resolve path with disable flag
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._profile_recall('query_embed', 145.3)
        # File should not exist (or be empty) since writes were skipped.
        self.assertFalse(
            self._log_path.exists() and self._log_path.stat().st_size > 0,
            f'profile.log unexpectedly populated at {self._log_path}',
        )

    def test_log_line_has_utc_timestamp_prefix(self):
        # Timestamp is the correlation key with mcp-logs-daecore/*.jsonl.
        # Format: ISO-8601 UTC `YYYY-MM-DDTHH:MM:SSZ` followed by a space.
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._profile_recall('query_embed', 145.3)
        contents = self._log_path.read_text(encoding='utf-8')
        self.assertRegex(
            contents,
            r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z daecore recall profile:',
        )

    def test_oversized_log_rotates_at_handle_open(self):
        # Pre-seed the log with >10MB so the next open triggers rotation.
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open('w', encoding='utf-8') as f:
            f.write('x' * (10 * 1024 * 1024 + 1))
        from daecore import _profile_io
        _profile_io._reset_for_tests()
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._profile_recall('query_embed', 145.3)
        backup = Path(str(self._log_path) + '.1')
        self.assertTrue(backup.exists(), 'rotation backup not created')
        # New log should be small (just the freshly-written line).
        self.assertLess(self._log_path.stat().st_size, 1024)

    def test_path_change_between_calls_reopens_handle(self):
        # Test fixtures override DAECORE_PROFILE_LOG_PATH across cases; the
        # cached handle must invalidate when the resolved path differs.
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._profile_recall('first_call', 1.0)
        # Redirect to a second tempfile mid-test (no _reset_for_tests call —
        # the helper itself must detect the change).
        second_path = Path(self._tmpdir) / 'profile-second.log'
        os.environ['DAECORE_PROFILE_LOG_PATH'] = str(second_path)
        server._profile_recall('second_call', 2.0)
        self.assertIn('first_call', self._log_path.read_text(encoding='utf-8'))
        self.assertIn('second_call', second_path.read_text(encoding='utf-8'))
        # First file must NOT contain the second call.
        self.assertNotIn('second_call', self._log_path.read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
