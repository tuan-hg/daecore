"""Contract tests: every documented enum value parses through the loader.

A discriminator here is each ``VALID_*`` set in ``config.schema``. The
loader validates incoming toml against these sets; if a value is added to
the set but the parser path isn't taught to accept it (or vice versa), the
two drift. These tests enumerate each producer set and prove the loader
accepts every member.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.config import load_config  # noqa: E402
from daecore.config.schema import (  # noqa: E402
    VALID_FUSION_MODES,
    VALID_GRAPH_REF_TYPES,
    VALID_SCOPE_MODES,
)


@pytest.mark.contract
class ValidSetParityTests(unittest.TestCase):
    def setUp(self) -> None:
        self._root = Path(tempfile.mkdtemp(prefix='daecore-config-contract-'))

    def tearDown(self) -> None:
        shutil.rmtree(self._root, ignore_errors=True)

    def _load(self, toml_text: str):
        path = self._root / 'daecore.toml'
        path.write_text(toml_text, encoding='utf-8')
        return load_config(config_path=path, repo_root=self._root)

    def test_every_fusion_mode_parses(self) -> None:
        for mode in VALID_FUSION_MODES:
            with self.subTest(mode=mode):
                config = self._load(
                    f'schema_version=1\n[fusion]\nmode="{mode}"\n'
                    '[[sources]]\nname="a"\npath="x"\n'
                )
                self.assertEqual(config.fusion.mode, mode)

    def test_every_graph_ref_type_parses(self) -> None:
        for ref_type in VALID_GRAPH_REF_TYPES:
            with self.subTest(ref_type=ref_type):
                config = self._load(
                    'schema_version=1\n[graph]\nenabled=true\n'
                    f'[[graph.patterns]]\ntype="{ref_type}"\nregex="x"\n'
                    '[[sources]]\nname="a"\npath="x"\n'
                )
                self.assertEqual(config.graph.patterns[0].type, ref_type)

    def test_every_scope_mode_parses(self) -> None:
        for mode in VALID_SCOPE_MODES:
            with self.subTest(mode=mode):
                config = self._load(
                    f'schema_version=1\n[scope]\nmode="{mode}"\n'
                    '[[sources]]\nname="a"\npath="x"\n'
                )
                self.assertEqual(config.scope.mode, mode)
                # Explicit mode disables auto-detect.
                self.assertFalse(config.scope._auto_detected)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
