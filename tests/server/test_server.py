"""daecore.server regression tests."""
import inspect
import json
import tempfile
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
        self.assertIn('recent_context', tool_names)
        self.assertIn('inspect_memory', tool_names)
        # Generic diagnostic; index rebuild remains operator-only through CLI.
        self.assertNotIn('refresh_archive', tool_names)
        self.assertIn('health', tool_names)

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

        for fixed in ('recall', 'recall_timeline', 'recent_context'):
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
            recall_tools._make_recent_context_tool(),
        ]
        for function in functions:
            parameters = inspect.signature(function).parameters
            for forbidden in ('include_candidates', 'include_dormant', 'attention'):
                self.assertNotIn(
                    forbidden,
                    parameters,
                    getattr(function, "__name__", repr(function)),
                )

    def test_no_workflow_prompts_registered(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        prompt_names = set(server.mcp._prompts)
        self.assertEqual(prompt_names, set())

    def test_inventory_resources_registered(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        resource_uris = set(server.mcp._resources)
        self.assertEqual(
            resource_uris,
            {
                'daecore://capabilities',
                'daecore://sources',
                'daecore://index/stats',
                'daecore://memory/stats',
            },
        )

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


class ResolveContextPathTests(unittest.TestCase):
    def test_path_inside_repo_root_resolves(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / 'doc.md'
            doc.write_text('hi', encoding='utf-8')
            from daecore.config import Config
            cfg = Config(
                repo_root=Path(tmp),
                config_path=None,
                index_path=Path(tmp) / 'index.db',
                embedder_model='x', reranker_model='y',
                sources=(),
            )
            resolved = server._resolve_context_path(str(doc), cfg)
        self.assertIsInstance(resolved, Path)

    def test_path_outside_repo_root_rejected(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.config import Config
        with tempfile.TemporaryDirectory() as repo_dir, tempfile.TemporaryDirectory() as outside_dir:
            outside_doc = Path(outside_dir) / 'doc.md'
            outside_doc.write_text('hi', encoding='utf-8')
            cfg = Config(
                repo_root=Path(repo_dir),
                config_path=None,
                index_path=Path(repo_dir) / 'index.db',
                embedder_model='x', reranker_model='y',
                sources=(),
            )
            result = server._resolve_context_path(str(outside_doc), cfg)
        self.assertIsInstance(result, str)
        self.assertIn('must be inside the repo', result)


class CollectTermsTests(unittest.TestCase):
    def test_description_and_headings_extracted(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.config import Config
        cfg = Config(
            repo_root=Path('.'),
            config_path=None,
            index_path=Path('x.db'),
            embedder_model='x', reranker_model='y',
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
