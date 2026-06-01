"""Unit tests for load_config validation (ConfigError paths) + resolution.

Defect class: invalid daecore.toml must fail closed with a clear
ConfigError rather than booting a silently-wrong corpus. Each case below
pins one validation branch in ``_build_config`` / ``_parse_*``.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.config import ConfigError, load_config  # noqa: E402

_MINIMAL = 'schema_version = 1\n[[sources]]\nname = "docs"\npath = "docs"\n'


class ConfigLoaderTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._root = Path(tempfile.mkdtemp(prefix='daecore-config-'))

    def tearDown(self) -> None:
        shutil.rmtree(self._root, ignore_errors=True)

    def _load(self, toml_text: str):
        path = self._root / 'daecore.toml'
        path.write_text(toml_text, encoding='utf-8')
        return load_config(config_path=path, repo_root=self._root)


class ValidConfigTests(ConfigLoaderTestBase):
    def test_minimal_config_loads(self) -> None:
        config = self._load(_MINIMAL)
        self.assertEqual(len(config.sources), 1)
        self.assertEqual(config.sources[0].name, 'docs')
        # Per-repo default index lives inside the repo root. Compare
        # resolved paths: the loader resolves repo_root, while mkdtemp may
        # hand back a Windows 8.3 short path.
        self.assertEqual(
            config.index_path.resolve(),
            (self._root / '.daecore' / 'index.db').resolve(),
        )

    def test_missing_config_file_raises(self) -> None:
        with self.assertRaises(ConfigError):
            load_config(config_path=self._root / 'nope.toml', repo_root=self._root)


class ConfigErrorBranchTests(ConfigLoaderTestBase):
    def test_each_invalid_config_raises_config_error(self) -> None:
        cases = {
            'schema_mismatch': 'schema_version = 99\n[[sources]]\nname="a"\npath="d"\n',
            'no_sources': 'schema_version = 1\n',
            'duplicate_name': (
                'schema_version=1\n[[sources]]\nname="a"\npath="x"\n'
                '[[sources]]\nname="a"\npath="y"\n'
            ),
            'bad_source_name': 'schema_version=1\n[[sources]]\nname="Bad-Name"\npath="x"\n',
            'source_missing_path': 'schema_version=1\n[[sources]]\nname="a"\n',
            'bad_fusion_mode': (
                'schema_version=1\n[fusion]\nmode="nonsense"\n'
                '[[sources]]\nname="a"\npath="x"\n'
            ),
            'bad_graph_type': (
                'schema_version=1\n[graph]\nenabled=true\n'
                '[[graph.patterns]]\ntype="bogus"\nregex="x"\n'
                '[[sources]]\nname="a"\npath="x"\n'
            ),
            'induce_threshold_out_of_range': (
                'schema_version=1\n[induce]\nconfidence_threshold=2.0\n'
                '[[sources]]\nname="a"\npath="x"\n'
            ),
            'induce_min_corpus_zero': (
                'schema_version=1\n[induce]\nmin_corpus_size=0\n'
                '[[sources]]\nname="a"\npath="x"\n'
            ),
            'mcp_rate_limit_zero': (
                'schema_version=1\n[mcp]\nrate_limit_per_min=0\n'
                '[[sources]]\nname="a"\npath="x"\n'
            ),
            'mcp_timeout_negative': (
                'schema_version=1\n[mcp]\ntool_timeout_sec=-1\n'
                '[[sources]]\nname="a"\npath="x"\n'
            ),
            'scope_mode_invalid': (
                'schema_version=1\n[scope]\nmode="halfway"\n'
                '[[sources]]\nname="a"\npath="x"\n'
            ),
            'classifier_threshold_out_of_range': (
                'schema_version=1\n[induce.classifier]\nscore_threshold=5\n'
                '[[sources]]\nname="a"\npath="x"\n'
            ),
        }
        for label, toml_text in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(ConfigError):
                    self._load(toml_text)


class OverrideConfigTests(ConfigLoaderTestBase):
    """`[[overrides]]` parse + validation + index-signature invalidation."""

    _BASE = 'schema_version=1\n[[sources]]\nname="a"\npath="x"\n'

    def test_override_fully_parsed(self) -> None:
        config = self._load(
            self._BASE
            + '[[overrides]]\n'
            'path_glob = "docs/decisions/**"\n'
            'content_type = "decision"\n'
            'authority = "canonical"\n'
            'lifecycle = "active"\n'
        )
        self.assertEqual(len(config.overrides), 1)
        ov = config.overrides[0]
        self.assertEqual(ov.path_glob, 'docs/decisions/**')
        self.assertEqual(ov.content_type, 'decision')
        self.assertEqual(ov.authority, 'canonical')
        self.assertEqual(ov.lifecycle, 'active')

    def test_no_overrides_is_empty_tuple(self) -> None:
        self.assertEqual(self._load(self._BASE).overrides, ())

    def test_partial_pin_allowed(self) -> None:
        # Pinning only authority is valid; other facets fall through.
        config = self._load(self._BASE + '[[overrides]]\npath_glob="docs/**"\nauthority="local"\n')
        self.assertEqual(config.overrides[0].authority, 'local')
        self.assertIsNone(config.overrides[0].content_type)

    def test_override_changes_index_signature(self) -> None:
        base = self._load(self._BASE)
        with_ov = self._load(self._BASE + '[[overrides]]\npath_glob="docs/**"\ncontent_type="rule"\n')
        self.assertNotEqual(base.index_signature(), with_ov.index_signature())

    def test_invalid_overrides_raise(self) -> None:
        cases = {
            'bad_content_type': '[[overrides]]\npath_glob="d/**"\ncontent_type="bogus"\n',
            'bad_authority': '[[overrides]]\npath_glob="d/**"\nauthority="supreme"\n',
            'bad_lifecycle': '[[overrides]]\npath_glob="d/**"\nlifecycle="zombie"\n',
            'no_pins': '[[overrides]]\npath_glob="d/**"\n',
            'missing_path_glob': '[[overrides]]\ncontent_type="rule"\n',
            'blank_path_glob': '[[overrides]]\npath_glob=""\ncontent_type="rule"\n',
        }
        for label, frag in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(ConfigError):
                    self._load(self._BASE + frag)


class RootConfigTests(ConfigLoaderTestBase):
    """`[[roots]]` authority parse + validation + index-signature invalidation."""

    _BASE = 'schema_version=1\n[[sources]]\nname="a"\npath="x"\n'

    def test_roots_parsed_with_authority(self) -> None:
        config = self._load(self._BASE + '[[roots]]\npath="docs"\nauthority="local"\n')
        self.assertEqual(len(config.roots), 1)
        self.assertEqual((config.roots[0].path, config.roots[0].authority), ("docs", "local"))

    def test_root_authority_defaults_canonical(self) -> None:
        config = self._load(self._BASE + '[[roots]]\npath="docs"\n')
        self.assertEqual(config.roots[0].authority, "canonical")

    def test_no_roots_is_empty_tuple(self) -> None:
        self.assertEqual(self._load(self._BASE).roots, ())

    def test_root_change_invalidates_index_signature(self) -> None:
        base = self._load(self._BASE)
        with_root = self._load(self._BASE + '[[roots]]\npath="docs"\nauthority="local"\n')
        self.assertNotEqual(base.index_signature(), with_root.index_signature())

    def test_invalid_roots_raise(self) -> None:
        cases = {
            'bad_authority': '[[roots]]\npath="docs"\nauthority="supreme"\n',
            'missing_path': '[[roots]]\nauthority="local"\n',
            'blank_path': '[[roots]]\npath=""\n',
        }
        for label, frag in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(ConfigError):
                    self._load(self._BASE + frag)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
