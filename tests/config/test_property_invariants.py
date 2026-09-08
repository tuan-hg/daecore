"""Property tests for configuration and index-signature invariants.

Properties pinned here:

  * Retired model environment overrides remain inert.
  * index_signature determinism — identical config inputs always hash to
    the same signature.
  * model selection stays release-managed; and
  * index_signature sensitivity — source policy changes flip the signature,
    while query-time fusion changes do not.
"""
from __future__ import annotations

import os
import shutil
import string
import sys
import tempfile
import unittest
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.config.schema import DEFAULT_EMBED_MODEL  # noqa: E402
from tests._config_factory import load_test_config as load_config  # noqa: E402

_PROFILE = settings(max_examples=30, deadline=2000)
_MODEL_NAME = st.text(alphabet=string.ascii_letters + string.digits + '-/._', min_size=1, max_size=24)


def _write(root: Path, toml_text: str) -> Path:
    path = root / 'daecore.toml'
    path.write_text(toml_text, encoding='utf-8')
    return path


@pytest.mark.property
class EmbedderPrecedenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._root = Path(tempfile.mkdtemp(prefix='daecore-config-prec-'))

    def tearDown(self) -> None:
        shutil.rmtree(self._root, ignore_errors=True)
        os.environ.pop('DAECORE_EMBED_MODEL', None)

    @_PROFILE
    @given(env_model=_MODEL_NAME)
    def test_retired_env_override_is_inert(self, env_model: str) -> None:
        path = _write(
            self._root,
            'schema_version=1\n'
            '[[sources]]\nname="a"\npath="x"\n',
        )
        os.environ['DAECORE_EMBED_MODEL'] = env_model
        try:
            config = load_config(config_path=path, repo_root=self._root)
            self.assertEqual(config.embedder_model, DEFAULT_EMBED_MODEL)
        finally:
            os.environ.pop('DAECORE_EMBED_MODEL', None)

    @_PROFILE
    @given(toml_model=_MODEL_NAME)
    def test_toml_model_selection_is_refused(self, toml_model: str) -> None:
        os.environ.pop('DAECORE_EMBED_MODEL', None)
        path = _write(
            self._root,
            f'schema_version=1\n[embedder]\nmodel="{toml_model}"\n'
            '[[sources]]\nname="a"\npath="x"\n',
        )
        if toml_model == DEFAULT_EMBED_MODEL:
            loaded = load_config(config_path=path, repo_root=self._root)
            self.assertEqual(loaded.embedder_model, DEFAULT_EMBED_MODEL)
        else:
            with self.assertRaisesRegex(ValueError, 'release-fixed'):
                load_config(config_path=path, repo_root=self._root)

    def test_default_used_when_neither_set(self) -> None:
        os.environ.pop('DAECORE_EMBED_MODEL', None)
        path = _write(self._root, 'schema_version=1\n[[sources]]\nname="a"\npath="x"\n')
        config = load_config(config_path=path, repo_root=self._root)
        self.assertEqual(config.embedder_model, DEFAULT_EMBED_MODEL)


@pytest.mark.property
class IndexSignatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self._root = Path(tempfile.mkdtemp(prefix='daecore-config-sig-'))

    def tearDown(self) -> None:
        shutil.rmtree(self._root, ignore_errors=True)

    def _load(self, toml_text: str):
        return load_config(config_path=_write(self._root, toml_text), repo_root=self._root)

    @_PROFILE
    @given(source_path=_MODEL_NAME)
    def test_signature_is_deterministic(self, source_path: str) -> None:
        toml = (
            'schema_version=1\n'
            f'[[sources]]\nname="a"\npath="{source_path}"\n'
        )
        self.assertEqual(self._load(toml).index_signature(), self._load(toml).index_signature())

    def test_source_change_flips_signature(self) -> None:
        base = 'schema_version=1\n[[sources]]\nname="a"\npath="x"\n'
        other = 'schema_version=1\n[[sources]]\nname="a"\npath="y"\n'
        self.assertNotEqual(self._load(base).index_signature(), self._load(other).index_signature())

    def test_request_timeout_does_not_affect_index_signature(self) -> None:
        base = 'schema_version=1\n[mcp]\ntool_timeout_sec=30\n[[sources]]\nname="a"\npath="x"\n'
        other = 'schema_version=1\n[mcp]\ntool_timeout_sec=60\n[[sources]]\nname="a"\npath="x"\n'
        self.assertEqual(self._load(base).index_signature(), self._load(other).index_signature())


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
