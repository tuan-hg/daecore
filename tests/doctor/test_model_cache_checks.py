"""Doctor model-cache detection coverage."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.checks import (  # noqa: E402
    _check_embedder_cache,
    _check_reranker_cache,
)


class FastEmbedCacheDetectionTests:
    def test_reranker_cache_accepts_fastembed_default_shape(self, monkeypatch, tmp_path):
        cache = tmp_path / 'fastembed_cache'
        model_dir = cache / 'models--jinaai--jina-reranker-v1-turbo-en'
        model_dir.mkdir(parents=True)
        monkeypatch.setenv('FASTEMBED_CACHE_PATH', str(cache))
        monkeypatch.setenv('HF_HOME', str(tmp_path / 'hf-cache'))

        cfg = SimpleNamespace(reranker_model='jinaai/jina-reranker-v1-turbo-en')

        _finding_1 = _check_reranker_cache(cfg)
        name, status, message = _finding_1.name, _finding_1.status, _finding_1.message
        assert name == 'reranker'
        assert status == 'OK'
        assert str(model_dir) in message

    def test_embedder_cache_accepts_fastembed_default_shape(self, monkeypatch, tmp_path):
        cache = tmp_path / 'fastembed_cache'
        model_dir = cache / 'models--BAAI--bge-base-en-v1.5'
        model_dir.mkdir(parents=True)
        monkeypatch.setenv('FASTEMBED_CACHE_PATH', str(cache))
        monkeypatch.setenv('HF_HOME', str(tmp_path / 'hf-cache'))

        cfg = SimpleNamespace(embedder_model='BAAI/bge-base-en-v1.5')

        _finding_2 = _check_embedder_cache(cfg)
        name, status, message = _finding_2.name, _finding_2.status, _finding_2.message
        assert name == 'embedder'
        assert status == 'OK'
        assert str(model_dir) in message
