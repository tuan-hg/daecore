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


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
