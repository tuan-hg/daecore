"""Unit tests for load_config validation (ConfigError paths) + resolution.

Defect class: invalid daecore.toml must fail closed with a clear
ConfigError rather than booting a silently-wrong corpus. Each case below
pins one validation branch in ``_build_config`` / ``_parse_*``.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.config import ConfigError  # noqa: E402
from daecore.paths import home  # noqa: E402
from tests._config_factory import load_test_config  # noqa: E402

_MINIMAL = 'schema_version = 1\n[[sources]]\nname = "docs"\npath = "docs"\n'


class ConfigLoaderTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._root = Path(tempfile.mkdtemp(prefix='daecore-config-'))
        # Isolate DAECORE_HOME so load_config() resolves home() to a temp dir,
        # not the real ~/.daecore. Without this, _build_config reads the real
        # registry and the real index.db (silent test pollution).
        self._home_dir = Path(tempfile.mkdtemp(prefix='daecore-home-'))
        self._saved_home = os.environ.get('DAECORE_HOME')
        os.environ['DAECORE_HOME'] = str(self._home_dir)

    def tearDown(self) -> None:
        if self._saved_home is None:
            os.environ.pop('DAECORE_HOME', None)
        else:
            os.environ['DAECORE_HOME'] = self._saved_home
        shutil.rmtree(self._root, ignore_errors=True)
        shutil.rmtree(self._home_dir, ignore_errors=True)

    def _load(self, toml_text: str):
        path = self._root / 'daecore.toml'
        path.write_text(toml_text, encoding='utf-8')
        return load_test_config(path, repo_root=self._root)


class IndexOverrideTests(ConfigLoaderTestBase):
    """Index defaults to ~/.daecore/index.db; only the authority's
    [index].path relocates it. The retired DAECORE_INDEX env override is
    permanently inert — geometry lives in the configuration authority."""

    def test_env_index_override_is_inert(self) -> None:
        target = self._root / 'custom' / 'idx.db'
        saved = os.environ.get('DAECORE_INDEX')
        os.environ['DAECORE_INDEX'] = str(target)
        try:
            cfg = self._load(_MINIMAL)
        finally:
            if saved is None:
                os.environ.pop('DAECORE_INDEX', None)
            else:
                os.environ['DAECORE_INDEX'] = saved
        self.assertEqual(
            cfg.index_path.resolve(), (home() / 'index.db').resolve(),
        )

    def test_toml_index_path_override_honored(self) -> None:
        target = self._root / 'toml-idx.db'
        cfg = self._load(_MINIMAL + f'[index]\npath = "{target.as_posix()}"\n')
        self.assertEqual(cfg.index_path.resolve(), target.resolve())


class ValidConfigTests(ConfigLoaderTestBase):
    def test_minimal_config_loads(self) -> None:
        config = self._load(_MINIMAL)
        self.assertEqual(len(config.sources), 1)
        self.assertEqual(config.sources[0].name, 'docs')
        # Global-only mode: index always resolves to ~/.daecore/index.db
        # (the isolated DAECORE_HOME temp dir, not the per-repo path).
        self.assertEqual(
            config.index_path.resolve(),
            (home() / 'index.db').resolve(),
        )
        self.assertTrue(config.is_global)

    def test_missing_config_file_raises(self) -> None:
        with self.assertRaises(ConfigError):
            load_test_config(
                self._root / 'nope.toml', repo_root=self._root,
            )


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
            'fusion_alpha_below_zero': (
                'schema_version=1\n[fusion]\nalpha=-0.1\n'
                '[[sources]]\nname="a"\npath="x"\n'
            ),
            'fusion_alpha_above_one': (
                'schema_version=1\n[fusion]\nalpha=1.1\n'
                '[[sources]]\nname="a"\npath="x"\n'
            ),
            'fusion_rrf_k_zero': (
                'schema_version=1\n[fusion]\nrrf_k=0\n'
                '[[sources]]\nname="a"\npath="x"\n'
            ),
            'negative_quiet_window': (
                'schema_version=1\n[live_reindex]\nquiet_window_ms=-1\n'
                '[[sources]]\nname="a"\npath="x"\n'
            ),
            'negative_max_wait': (
                'schema_version=1\n[live_reindex]\nmax_wait_ms=-1\n'
                '[[sources]]\nname="a"\npath="x"\n'
            ),
            'negative_idle_timeout': (
                'schema_version=1\n[daemon]\nidle_timeout_sec=-1\n'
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
            'retired_scope_table': (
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


class RetiredConfigTablesTests(ConfigLoaderTestBase):
    """`[[overrides]]` and `[[roots]]` are retired: a config still carrying
    them must refuse loudly, naming the table — never silently ignore it or
    resurrect the dissolved authority/lifecycle pins."""

    _BASE = 'schema_version=1\n[[sources]]\nname="a"\npath="x"\n'

    def test_retired_tables_refuse_by_name(self) -> None:
        cases = {
            'overrides': '[[overrides]]\npath_glob="docs/**"\nauthority="local"\n',
            'roots': '[[roots]]\npath="docs"\nauthority="local"\n',
            'graph': '[graph]\nenabled=true\n',
        }
        for label, frag in cases.items():
            with self.subTest(case=label):
                with self.assertRaisesRegex(ConfigError, label):
                    self._load(self._BASE + frag)

    def test_clean_config_has_no_retired_attributes(self) -> None:
        config = self._load(self._BASE)
        self.assertFalse(hasattr(config, 'overrides'))
        self.assertFalse(hasattr(config, 'roots'))

    def test_live_reindex_enabled_is_rejected_with_the_file_to_edit(self) -> None:
        with self.assertRaisesRegex(
            ConfigError,
            r'delete live_reindex\.enabled from .*daecore\.toml',
        ):
            self._load(
                self._BASE
                + '[live_reindex]\n'
                + 'enabled = true\n'
                + 'quiet_window_ms = 500\n'
            )

    def test_maintenance_decay_enabled_is_rejected_rather_than_ignored(self) -> None:
        # Real installations carry this key: it was documented and shipped.
        # Silently accepting it would be worse than the generic unsupported-key
        # error, because the operator would keep believing a sweep they armed
        # is still running when no such sweep exists any more.
        with self.assertRaisesRegex(
            ConfigError, r'delete maintenance\.decay_enabled',
        ):
            self._load(
                self._BASE
                + '[maintenance]\n'
                + 'decay_enabled = true\n'
                + 'interval_sec = 3600\n'
            )

    def test_the_surviving_maintenance_keys_still_load(self) -> None:
        config = self._load(
            self._BASE
            + '[maintenance]\n'
            + 'synthesis_enabled = true\n'
            + 'interval_sec = 900\n'
        )
        self.assertTrue(config.maintenance.synthesis_enabled)
        self.assertEqual(config.maintenance.interval_sec, 900)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
