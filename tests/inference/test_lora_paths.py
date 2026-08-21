import json
from pathlib import Path
from unittest import mock

import pytest


@pytest.fixture
def clean_model_path_env(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('DAECORE_MODELS_HOME', raising=False)


def test_lora_embedder_uses_the_same_user_cache_from_source(clean_model_path_env, tmp_path):
    from daecore.inference import lora_embedder

    expected = tmp_path / 'home' / 'models' / 'bge-base-lora'
    assert lora_embedder._resolve_default_onnx_dir() == expected


def test_lora_reranker_uses_the_same_user_cache_from_source(clean_model_path_env, tmp_path):
    from daecore.inference import lora_reranker

    expected = tmp_path / 'home' / 'models' / 'gte-reranker-modernbert'
    assert lora_reranker._resolve_default_onnx_dir() == expected
    assert lora_reranker._bundle_dir_for_model_id('daecore/custom-reranker') == (
        tmp_path / 'home' / 'models' / 'custom-reranker'
    )


def _bundle(path: Path) -> Path:
    path.mkdir()
    (path / 'tokenizer.json').write_text(
        json.dumps({'padding': {'pad_id': 0, 'pad_token': '[PAD]'}}),
        encoding='utf-8',
    )
    (path / 'model.onnx').write_bytes(b'')
    return path


def _session():
    session = mock.MagicMock()
    session.get_inputs.return_value = []
    session.get_providers.return_value = ['CPUExecutionProvider']
    return session


def test_lora_embedder_resolves_default_when_constructed(tmp_path, monkeypatch):
    from daecore.inference import lora_embedder

    current = _bundle(tmp_path / 'current')
    monkeypatch.setattr(lora_embedder, '_resolve_default_onnx_dir', lambda: current)
    with (
        mock.patch('onnxruntime.InferenceSession', return_value=_session()),
        mock.patch('tokenizers.Tokenizer.from_file', return_value=mock.MagicMock()),
    ):
        embedder = lora_embedder.LoraOnnxEmbedder()

    assert Path(embedder.onnx_dir) == current


def test_lora_reranker_resolves_default_when_constructed(tmp_path, monkeypatch):
    from daecore.inference import lora_reranker

    current = _bundle(tmp_path / 'current')
    monkeypatch.setattr(lora_reranker, '_resolve_default_onnx_dir', lambda: current)
    with (
        mock.patch('onnxruntime.InferenceSession', return_value=_session()),
        mock.patch('tokenizers.Tokenizer.from_file', return_value=mock.MagicMock()),
        mock.patch(
            'daecore.inference.providers.resident_session_options',
            return_value=mock.MagicMock(),
        ),
    ):
        reranker = lora_reranker.LoraOnnxReranker()

    assert Path(reranker.onnx_dir) == current
