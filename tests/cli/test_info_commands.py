"""`daecore report info` — capability + feature-flag inventory."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import unittest
from unittest import mock

from daecore.cli import info_commands as info
from daecore.storage.schema import SCHEMA_VERSION


class ResolveModesTests(unittest.TestCase):
    """Feature flags must report EFFECTIVE behavior, normalised as the searcher
    normalises them — not raw env strings."""

    def _modes(self, env):
        import daecore.envconf as ec
        with mock.patch.object(ec, 'get', side_effect=lambda k: env.get(k)):
            return info._resolve_modes()

    def test_unset_defaults(self):
        m = self._modes({
            'DAECORE_OCI_RANK_MODE': '',
            'DAECORE_RERANK_MODE': '',
            'DAECORE_PARAPHRASE_ROUTE': True,
        })
        self.assertEqual(m['oci_rank'], 'on')          # '' -> on
        self.assertEqual(m['rerank'], 'off')           # '' -> off (fused order)
        self.assertTrue(m['paraphrase_route'])
        self.assertEqual(m['facet_weight'], 0.15)      # the OCI facet axis weight

    def test_explicit_overrides(self):
        m = self._modes({
            'DAECORE_OCI_RANK_MODE': 'shadow',
            'DAECORE_RERANK_MODE': 'replace',
            'DAECORE_PARAPHRASE_ROUTE': False,
        })
        self.assertEqual(m['oci_rank'], 'shadow')
        self.assertEqual(m['rerank'], 'replace')
        self.assertFalse(m['paraphrase_route'])

    def test_invalid_oci_mode_falls_back_to_on(self):
        m = self._modes({
            'DAECORE_OCI_RANK_MODE': 'bogus',
            'DAECORE_RERANK_MODE': 'bogus',
            'DAECORE_PARAPHRASE_ROUTE': True,
        })
        self.assertEqual(m['oci_rank'], 'on')   # unknown mode -> safe default
        self.assertEqual(m['rerank'], 'off')    # unknown rerank -> fused order


class CmdInfoTests(unittest.TestCase):
    def test_source_tree_version_uses_package_fallback(self):
        from daecore import __version__
        from daecore.cli.info_commands import _daecore_version

        self.assertEqual(_daecore_version(), __version__)

    def test_json_degrades_without_config(self):
        with mock.patch.object(info, '_load_config', side_effect=RuntimeError('no toml')), \
             mock.patch('daecore.inference.comprehension_classifier.available', return_value=False):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = info.cmd_info(argparse.Namespace(json=True, config=None))
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertIsNone(payload['embedder'])         # no config -> unknown models
        self.assertIn('config_error', payload)
        self.assertIn('modes', payload)                 # flags still reported
        self.assertFalse(payload['classifier_available'])

    def test_human_render_with_index(self):
        cfg = mock.Mock()
        cfg.embedder_model = 'BAAI/bge-base-en-v1.5'
        cfg.reranker_model = 'jinaai/jina-reranker-v1-turbo-en'
        schema = str(SCHEMA_VERSION)
        idx = {'schema': schema, 'chunks': 5, 'embedder_dim': '768', 'indexed_at': None}
        with mock.patch.object(info, '_load_config', return_value=cfg), \
             mock.patch.object(info, '_index_facts', return_value=idx), \
             mock.patch('daecore.inference.comprehension_classifier.available', return_value=True):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = info.cmd_info(argparse.Namespace(json=False, config=None))
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        for token in ('daecore report info', 'models', 'retrieval', 'index',
                      'bge-base', 'jina-reranker', '768', schema, 'facet'):
            self.assertIn(token, out)

    def test_no_index_is_a_valid_state(self):
        cfg = mock.Mock()
        cfg.embedder_model = 'e'
        cfg.reranker_model = 'r'
        with mock.patch.object(info, '_load_config', return_value=cfg), \
             mock.patch.object(info, '_index_facts', return_value=None), \
             mock.patch('daecore.inference.comprehension_classifier.available', return_value=False):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = info.cmd_info(argparse.Namespace(json=False, config=None))
        self.assertEqual(rc, 0)
        self.assertIn('no index', buf.getvalue())


if __name__ == '__main__':
    unittest.main()
