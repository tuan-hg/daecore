"""Shared ONNX post-processing helpers for fine-tuning trainers.

Used by fine-tuning paths whose exact model and serving schedule have passed
dynamic-quantization parity checks.
"""
from __future__ import annotations

from pathlib import Path


def quantize_to_int8(fp32_onnx: Path, int8_onnx: Path) -> None:
    """Quantize a float32 ONNX graph to dynamic int8 weights.

    Dynamic int8 quantization reduces the model to ~¼ its float32 size and
    approximately doubles CPU inference throughput with less than 1pp accuracy
    drop on cross-encoder rerankers (measured on bge-reranker-base). The
    approach matches the ``model_int8.onnx`` convention used by local model
    bundles. Quantized artifacts still require model- and schedule-specific
    score parity; the registered ModernBERT reranker does not use this path.
    """
    # Import inside the function so top-level import of this module does not
    # require onnxruntime — the test suite mocks quantize_dynamic without
    # needing a live ONNX Runtime installation.
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(fp32_onnx), str(int8_onnx), weight_type=QuantType.QInt8)
