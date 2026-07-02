"""Query-time memory federation for the recall tools — relevance-only.

The D22 facet gate is reversed: the memory channel is membership-monotone like
brief, ranked by relevance, with content_types kept only as a per-item label.
"""
from __future__ import annotations

import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from daecore import storage
from daecore.config import FusionConfig
from daecore.server.tools import recall as _recall
from tests._server_test_helpers import (
    _BASIC_TOML,
    _load_server_with_config,
    _stub_deps,
)
from tests.server.test_facet_routing import (
    _DIM,
    _EMBEDDER_LABEL,
    _build_facet_db,
    _open_searcher,
    _vec_for,
)

_stub_deps()


def _normalize_banner_timing(body: str) -> str:
    return re.sub(r'\d+ms', 'Nms', body)


def _decision_memory_item(*, memory_id: str = 'mem-trap', text: str = 'trap memory') -> dict:
    return {
        'memory_id': memory_id,
        'tier': 'long',
        'state': 'active',
        'text': text,
        'composite_score': 0.95,
        'lifecycle_score': 0.55,
        'authority_score': 0.76,
        'authority': 'generated_memory',
        'content_types': ['trap'],
        'score': 0.9,
    }


def _observation_memory_item() -> dict:
    return {
        'memory_id': 'mem-obs',
        'tier': 'short',
        'state': 'active',
        'text': 'observation-only note',
        'composite_score': 0.99,
        'lifecycle_score': 0.40,
        'authority_score': 0.68,
        'authority': 'generated_memory',
        'content_types': ['observation'],
        'score': 0.95,
    }


class FacetMemoryFederationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._server, self._toml = _load_server_with_config(_BASIC_TOML)
        self.addCleanup(lambda: os.unlink(self._toml))

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_path = Path(self._tmp.name) / 'index.db'
        _build_facet_db(self.db_path)
        self._searcher = _open_searcher(self.db_path)
        self.addCleanup(self._searcher.close)

        self._real_get_config = self._server._get_config
        self._real_get_searcher = self._server._get_searcher
        self._real_get_model = self._server._get_model
        self._real_embed = self._server._embed
        self._real_cache_get = self._server._cache_get
        self._real_cache_put = self._server._cache_put

        self._server._get_searcher = lambda: self._searcher
        self._server._embed = lambda text: _vec_for(text)
        self._server._get_model = lambda: SimpleNamespace(embed=lambda texts: iter([]))
        self._server._get_config = lambda: SimpleNamespace(
            fusion=FusionConfig(),
            index_path=str(self.db_path),
            index_signature=lambda: 'facet-sig',
            repo_root=str(self.db_path.parent),
            scope=SimpleNamespace(mode='all', _auto_detected=False),
        )
        self._server._cache_get = lambda key: None
        self._server._cache_put = lambda *args, **kwargs: None

        def _restore() -> None:
            self._server._get_config = self._real_get_config
            self._server._get_searcher = self._real_get_searcher
            self._server._get_model = self._real_get_model
            self._server._embed = self._real_embed
            self._server._cache_get = self._real_cache_get
            self._server._cache_put = self._real_cache_put

        self.addCleanup(_restore)

        self.tool = _recall._make_facet_recall_tool(
            'recall_risks', ['trap'], reconstitute=True,
        )

    def _call(self, query: str, **kwargs) -> str:
        return self.tool(query, threshold=-1.0, ctx=None, **kwargs)

    def test_canonical_corpus_ranks_above_facet_matching_memory(self) -> None:
        fake_context = {
            'items': [_decision_memory_item(text='incident error root cause memory')],
            'filtered_total': 0,
            'filtered_reasons': {},
        }
        with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=fake_context), \
             patch('daecore.memory.MemoryStore', autospec=True):
            body = self._call('incident error root cause')

        corpus_pos = body.find('docs/trap-')
        memory_pos = body.find('memory:mem-trap')
        self.assertGreater(corpus_pos, -1)
        self.assertGreater(memory_pos, -1)
        self.assertLess(corpus_pos, memory_pos)
        self.assertIn('authority=generated_memory', body)
        self.assertIn('<corpus-excerpt', body)
        self.assertIn('source="generated_memory"', body)

    def test_memory_channel_is_relevance_only_not_facet_filtered(self) -> None:
        # Membership-monotone (RFC I2): the memory channel ranks by relevance,
        # NOT by the content_types stamp. An off-facet but relevant memory item
        # surfaces (labeled with its type), the same as brief — reverses the
        # prior D22 facet gate that hid it.
        fake_context = {
            'items': [_observation_memory_item(), _decision_memory_item()],
            'filtered_total': 0,
            'filtered_reasons': {},
        }
        with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=fake_context), \
             patch('daecore.memory.MemoryStore', autospec=True):
            body = self._call('incident error root cause')

        self.assertIn('memory:mem-trap', body)
        self.assertIn('memory:mem-obs', body)

    def test_include_memory_false_matches_corpus_only_output(self) -> None:
        fake_context = {
            'items': [_decision_memory_item()],
            'filtered_total': 0,
            'filtered_reasons': {},
        }
        with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=fake_context) as retrieve, \
             patch('daecore.memory.MemoryStore', autospec=True):
            corpus_only = self._call('incident error root cause', include_memory=False)
            retrieve.assert_not_called()
            with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                       return_value={'items': [], 'filtered_total': 0, 'filtered_reasons': {}}):
                federated_empty_memory = self._call(
                    'incident error root cause',
                    include_memory=True,
                )

        self.assertEqual(
            _normalize_banner_timing(corpus_only),
            _normalize_banner_timing(federated_empty_memory),
        )
        self.assertNotIn('Generated Memory (evidence)', corpus_only)
        self.assertNotIn('Generated Memory (evidence)', federated_empty_memory)

    def test_memory_store_failure_degrades_to_corpus_only(self) -> None:
        with patch('daecore.memory.MemoryStore', side_effect=OSError('store locked')):
            body = self._call('incident error root cause')

        self.assertIn('docs/trap-', body)
        self.assertNotIn('Generated Memory (evidence)', body)
        self.assertNotIn('ERROR:', body)

    def test_authority_invariant_memory_never_precedes_corpus(self) -> None:
        high_memory = _decision_memory_item()
        high_memory['composite_score'] = 9.99
        fake_context = {
            'items': [high_memory],
            'filtered_total': 0,
            'filtered_reasons': {},
        }
        with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=fake_context), \
             patch('daecore.memory.MemoryStore', autospec=True):
            body = self._call('incident error root cause')

        corpus_pos = body.find('<corpus-excerpt source=')
        memory_pos = body.find('source="generated_memory"')
        self.assertGreater(corpus_pos, -1)
        self.assertGreater(memory_pos, -1)
        self.assertLess(corpus_pos, memory_pos)

    # --- federation must honor the caller's explicit narrowing filters ---

    def _federation_disabled(self, **kwargs) -> None:
        fake_context = {
            'items': [_decision_memory_item()],
            'filtered_total': 0,
            'filtered_reasons': {},
        }
        with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=fake_context) as retrieve, \
             patch('daecore.memory.MemoryStore', autospec=True):
            body = self._call('incident error root cause', **kwargs)
        retrieve.assert_not_called()
        self.assertNotIn('memory:mem-trap', body)
        self.assertNotIn('Generated Memory (evidence)', body)

    def _federation_enabled(self, **kwargs) -> None:
        fake_context = {
            'items': [_decision_memory_item()],
            'filtered_total': 0,
            'filtered_reasons': {},
        }
        with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=fake_context), \
             patch('daecore.memory.MemoryStore', autospec=True):
            body = self._call('incident error root cause', **kwargs)
        self.assertIn('memory:mem-trap', body)

    def test_authority_canonical_disables_memory_federation(self) -> None:
        self._federation_disabled(authority='canonical')

    def test_memory_class_corpus_disables_memory_federation(self) -> None:
        self._federation_disabled(memory_class='corpus')

    def test_lifecycle_filter_disables_memory_federation(self) -> None:
        self._federation_disabled(lifecycle='active')

    def test_authority_generated_memory_keeps_federation(self) -> None:
        self._federation_enabled(authority='generated_memory')

    def test_memory_class_written_keeps_federation(self) -> None:
        self._federation_enabled(memory_class='written')

    def test_include_derived_does_not_disable_memory(self) -> None:
        # include_derived is additive (corpus shelf-class); it must not gate the
        # generated-memory channel.
        self._federation_enabled(include_derived=True)

    def test_include_superseded_threads_to_retrieve(self) -> None:
        # include_superseded is the opt-in heavy read that attaches a corrected
        # memory winner's retired predecessor; it must reach retrieve_memory_context.
        fake_context = {
            'items': [_decision_memory_item()],
            'filtered_total': 0,
            'filtered_reasons': {},
        }
        with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=fake_context) as retrieve, \
             patch('daecore.memory.MemoryStore', autospec=True):
            self._call('incident error root cause', include_superseded=True)
        self.assertTrue(retrieve.call_args.kwargs['include_superseded'])

    def test_include_superseded_defaults_false(self) -> None:
        fake_context = {
            'items': [_decision_memory_item()],
            'filtered_total': 0,
            'filtered_reasons': {},
        }
        with patch('daecore.retrieval.context_composer.retrieve_memory_context',
                   return_value=fake_context) as retrieve, \
             patch('daecore.memory.MemoryStore', autospec=True):
            self._call('incident error root cause')
        self.assertFalse(retrieve.call_args.kwargs['include_superseded'])


class FacetMemoryFederationComposerTests(unittest.TestCase):
    def test_memory_item_carries_content_types_for_labeling(self) -> None:
        from datetime import UTC, datetime

        from daecore.memory import MemoryEventType, MemoryStore, MemoryTier
        from daecore.retrieval.context_composer import retrieve_memory_context

        now = datetime(2026, 6, 18, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(SimpleNamespace(repo_root=Path(td)))
            # Classify-only (D3): pin the facet set via the precomputed-posteriors
            # round-trip so the test is deterministic without the real model.
            record = store.remember(
                'Always validate trap handling before deploy.',
                tier=MemoryTier.LONG,
                now=now,
                types=['trap'],
                facet_posteriors={'trap': 0.95, 'decision': 0.02, 'constraint': 0.02, 'mechanism': 0.01},
                classifier_version='test-clf',
                tau_version='test-tau',
            )
            store.activate(record.id, MemoryEventType.VALIDATED, now=now)
            context = retrieve_memory_context(
                store,
                'trap handling',
                now=now,
                limit=5,
                record_activation=False,
            )
            self.assertEqual(context['items'][0]['content_types'], ['trap'])
