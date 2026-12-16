"""Open the packaged Ettin graph that scores correctly on Vulkan.

The model bundle's FP32 graph marks hidden positions with true/false tensors. On Vulkan the pinned
WebGPU plugin gets that mask wrong at token widths divisible by four, which moved scores by up to
0.6. The packaged graph computes the same mask from FP32 numbers and reads the bundle's weights.

Its relevance mapping is fitted to the corrected scores. A missing or damaged graph therefore
refuses the session instead of opening the bundle's graph. Like any missing model file, that needs
a repair: search keeps its first-pass order and reports the failure. Metal and the CPU keep the
bundle's graph.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from daecore.runtime_contracts import runtime_mode_for_provider

SCORER = 'ettin-vulkan-v1'
PACKAGE = Path(__file__).absolute().parent / '_scoring'
GRAPH = 'ettin-vulkan.onnx'
GRAPH_SHA256 = 'ae7c3b634e84a700d1fdab2ae3880a4950920793639f4c021f1eba7e2571f68d'
SOURCE = 'model.vulkan.onnx'
SOURCE_SIZE = 2243288
SOURCE_SHA256 = 'cf27725a15982be3a0c329aec48486e5e048de5b4d3028f0cf88915eafa79b40'


def replaces(path: Path, providers: list[str]) -> bool:
    """Only the registered reranker export on Vulkan. Other models can use the same file name."""
    return (runtime_mode_for_provider(providers[0]) == 'vulkan' and path.name == SOURCE
            and path.stat().st_size == SOURCE_SIZE
            and hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_SHA256)


def open_scorer(ort, path: Path, providers: list[str], arguments):
    """A session on the packaged graph and its identity, or None for every other model and device."""
    if not replaces(path, providers):
        return None
    try:
        graph = (PACKAGE / GRAPH).read_bytes()
    except OSError as exc:
        raise ValueError('The packaged Vulkan reranker graph is missing. Reinstall Daecore.') from exc
    if hashlib.sha256(graph).hexdigest() != GRAPH_SHA256:
        raise ValueError('The packaged Vulkan reranker graph failed verification. Reinstall Daecore.')
    session = arguments()
    session['sess_options'].add_session_config_entry(
        'session.model_external_initializers_file_folder_path', str(path.parent))
    return ort.InferenceSession(graph, **session), SCORER


__all__ = ['GRAPH_SHA256', 'SCORER', 'open_scorer']
