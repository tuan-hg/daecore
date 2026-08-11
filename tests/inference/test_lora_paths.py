from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def clean_model_path_env(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    for name in (
        'DAECORE_MODELS_HOME', 'DAECORE_LORA_ONNX_DIR',
        'DAECORE_LORA_RERANKER_DIR',
    ):
        monkeypatch.delenv(name, raising=False)


def test_lora_embedder_source_tree_fallback(clean_model_path_env):
    from daecore.inference import lora_embedder

    expected = ROOT / 'models' / 'bge-base-lora'
    assert lora_embedder._resolve_default_onnx_dir() == expected
    assert lora_embedder.DEFAULT_ONNX_DIR == expected


def test_lora_reranker_source_tree_fallback(clean_model_path_env):
    from daecore.inference import lora_reranker

    expected = ROOT / 'models' / 'gte-reranker-modernbert'
    assert lora_reranker._resolve_default_onnx_dir() == expected
    assert lora_reranker.DEFAULT_ONNX_DIR == expected
    assert lora_reranker._bundle_dir_for_model_id('daecore/custom-reranker') == (
        ROOT / 'models' / 'custom-reranker'
    )
