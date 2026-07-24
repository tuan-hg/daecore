from __future__ import annotations

import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_lora_embedder_source_tree_fallback_points_at_repo_models(monkeypatch, tmp_path):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("DAECORE_MODELS_HOME", raising=False)
    monkeypatch.delenv("DAECORE_LORA_ONNX_DIR", raising=False)

    from daecore.inference import lora_embedder

    mod = importlib.reload(lora_embedder)

    assert mod.DEFAULT_ONNX_DIR == ROOT / "models" / "bge-base-lora"


def test_lora_reranker_source_tree_fallback_points_at_repo_models(monkeypatch, tmp_path):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("DAECORE_MODELS_HOME", raising=False)
    monkeypatch.delenv("DAECORE_LORA_RERANKER_DIR", raising=False)

    from daecore.inference import lora_reranker

    mod = importlib.reload(lora_reranker)

    assert mod.DEFAULT_ONNX_DIR == ROOT / "models" / "gte-reranker-modernbert"
    assert mod._bundle_dir_for_model_id("daecore/custom-reranker") == (
        ROOT / "models" / "custom-reranker"
    )
