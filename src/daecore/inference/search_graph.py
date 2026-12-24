"""Run the search model on CUDA in fewer steps and in half precision, on a card that is good at it.

The model's export spells out each normalization, rotation and activation as single sums and products. The packaged
graph gives the GPU one operator for each, reads the same weights and computes mostly in half precision. A number
of a vector differs from the export's by up to 0.002. A ranking test showed that both may share an index.
``scripts/build_search_graph.py`` makes the file.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from daecore.inference.device_memory import cuda_generation
from daecore.inference.failures import AcceleratorError, is_capacity_refusal
from daecore.relay_support.diagnostics import stderr_note

GRAPH = Path(__file__).absolute().parent / '_cuda' / 'search.onnx'
GRAPH_SHA256 = '9628155fb98118219e03ed6af13a2135713f0288356e56aa0c9973c7620478e8'
# The one export whose steps and weights the graph stands for.
SOURCE_SHA256 = '59284e759bd0b94c5890a2df9df010b64e720e38840ecc985bc1e5d428301963'

# Earlier generations, such as GTX 10, need up to 64 times as long for half precision as for full.
FAST_HALF_PRECISION = 7
# Some GTX 16 cards are reported to give wrong numbers in half precision, so each card first computes a known answer:
# this text, repeated to fill two rows, the second one shorter. The numbers start the vectors that the export gives on a
# CPU. An RTX 3060 Ti comes within 0.0001 of them.
_TEXT = (2, 3250, 236787, 7293, 1109, 1816, 236787, 669, 3546, 15033, 886, 3550, 573, 1546, 16622, 236764, 834, 496, 3927,
         48068, 47670, 532, 711, 1186, 4171, 236761, 1)
_WIDTH, _SHORTER = 160, 60
_KNOWN = ((0.0578, 0.0008, -0.0193, 0.0042, -0.0172, -0.0057, -0.0147, 0.0288),
          (0.0466, -0.0034, -0.0102, -0.0005, -0.0144, -0.0076, -0.0130, 0.0227))
_TOLERANCE = 0.002


def open_packaged(ort, model: bytes, open_session):
    """A session with the packaged steps, or None when this export or this card needs the export's own.

    Those are slower, and their vectors may fill the same index.
    """
    if (hashlib.sha256(model).hexdigest() != SOURCE_SHA256 or (cuda_generation() or 0) < FAST_HALF_PRECISION
            or (steps := _packaged()) is None):
        return None
    try:
        session = open_session(steps)
        if _computes_known_answer(ort, session):
            return session
    except Exception as exc:  # noqa: BLE001 - ORT exposes several native exception types
        # A lack of memory says nothing about the card.
        if isinstance(exc, (MemoryError, AcceleratorError)) or is_capacity_refusal(exc):
            raise
        return None
    stderr_note('daecore: this graphics card gives wrong numbers in half precision, so the search model runs in full '
                'precision. Indexing is slower.', bounded=True)
    return None


def _packaged() -> bytes | None:
    """The packaged steps, or None when their file is missing or changed."""
    try:
        steps = GRAPH.read_bytes()
    except OSError:
        return None
    return steps if hashlib.sha256(steps).hexdigest() == GRAPH_SHA256 else None


def _computes_known_answer(ort, session) -> bool:
    import numpy as np

    tokens = np.resize(np.array(_TEXT, np.int64), (2, _WIDTH))
    mask = np.ones_like(tokens)
    mask[1, _SHORTER:] = 0
    # Give back the memory of this batch, or it counts as the model's own.
    release = ort.RunOptions()
    release.add_run_config_entry('memory.enable_memory_arena_shrinkage', 'gpu:0')
    [vectors] = session.run(None, {'input_ids': tokens, 'attention_mask': mask}, release)
    # A result that is not a number fails this comparison too.
    return bool((np.abs(vectors[:, :len(_KNOWN[0])] - np.array(_KNOWN)) < _TOLERANCE).all())


__all__ = ['GRAPH_SHA256', 'SOURCE_SHA256', 'open_packaged']
