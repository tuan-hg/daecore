"""Property tests for config precedence + index-signature invariants.

Properties pinned here:

  * Override precedence — a non-empty ``DAECORE_EMBED_MODEL`` env var always
    wins over ``[embedder] model`` in toml, which wins over the default.
  * index_signature determinism — identical config inputs always hash to
    the same signature.
  * index_signature sensitivity — a field that affects index *contents*
    (embedder model) flips the signature; a query-time-only field
    (reranker model) does not.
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

from daecore.config import load_config  # noqa: E402
from daecore.config.schema import DEFAULT_EMBED_MODEL  # noqa: E402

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
    @given(env_model=_MODEL_NAME, toml_model=_MODEL_NAME)
    def test_env_overrides_toml(self, env_model: str, toml_model: str) -> None:
        path = _write(
            self._root,
            f'schema_version=1\n[embedder]\nmodel="{toml_model}"\n'
            '[[sources]]\nname="a"\npath="x"\n',
        )
        os.environ['DAECORE_EMBED_MODEL'] = env_model
        try:
            config = load_config(config_path=path, repo_root=self._root)
            # Env always wins when non-empty, regardless of the toml value.
            self.assertEqual(config.embedder_model, env_model)
        finally:
            os.environ.pop('DAECORE_EMBED_MODEL', None)

    @_PROFILE
    @given(toml_model=_MODEL_NAME)
    def test_toml_used_when_env_absent(self, toml_model: str) -> None:
        os.environ.pop('DAECORE_EMBED_MODEL', None)
        path = _write(
            self._root,
            f'schema_version=1\n[embedder]\nmodel="{toml_model}"\n'
            '[[sources]]\nname="a"\npath="x"\n',
        )
        config = load_config(config_path=path, repo_root=self._root)
        self.assertEqual(config.embedder_model, toml_model)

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
    @given(embed=_MODEL_NAME)
    def test_signature_is_deterministic(self, embed: str) -> None:
        toml = (
            f'schema_version=1\n[embedder]\nmodel="{embed}"\n'
            '[[sources]]\nname="a"\npath="x"\n'
        )
        self.assertEqual(self._load(toml).index_signature(), self._load(toml).index_signature())

    def test_embedder_change_flips_signature(self) -> None:
        base = 'schema_version=1\n[embedder]\nmodel="model-a"\n[[sources]]\nname="a"\npath="x"\n'
        other = 'schema_version=1\n[embedder]\nmodel="model-b"\n[[sources]]\nname="a"\npath="x"\n'
        self.assertNotEqual(self._load(base).index_signature(), self._load(other).index_signature())

    def test_reranker_change_does_not_affect_signature(self) -> None:
        # Reranker is query-time only; it must be excluded from the
        # index-contents signature so swapping it doesn't force a rebuild.
        base = 'schema_version=1\n[reranker]\nmodel="rr-a"\n[[sources]]\nname="a"\npath="x"\n'
        other = 'schema_version=1\n[reranker]\nmodel="rr-b"\n[[sources]]\nname="a"\npath="x"\n'
        self.assertEqual(self._load(base).index_signature(), self._load(other).index_signature())


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
