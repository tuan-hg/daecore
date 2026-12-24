"""Run the search model on CUDA in fewer steps.

The model's export spells out each normalization, rotation and activation as single sums and products. The packaged graph
gives the GPU one operator for each and reads the same weights. Its vectors equal the export's to rounding, not byte for
byte. ``scripts/build_search_graph.py`` makes the file.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

GRAPH = Path(__file__).absolute().parent / '_cuda' / 'search.onnx'
GRAPH_SHA256 = '7ff68c07b5b03bcb791a75049c3c98a7ae6b027d741783d0c6abf0140290b733'
# The one export whose steps and weights the graph stands for.
SOURCE_SHA256 = '59284e759bd0b94c5890a2df9df010b64e720e38840ecc985bc1e5d428301963'


def combined(model: bytes) -> bytes | None:
    """The packaged steps for this export, or None to run its own. Those give the same vectors, only slower."""
    if hashlib.sha256(model).hexdigest() != SOURCE_SHA256:
        return None
    try:
        graph = GRAPH.read_bytes()
    except OSError:
        return None
    return graph if hashlib.sha256(graph).hexdigest() == GRAPH_SHA256 else None


__all__ = ['GRAPH_SHA256', 'SOURCE_SHA256', 'combined']
