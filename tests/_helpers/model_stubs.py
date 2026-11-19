"""Offline release-model boundary for retrieval build tests."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from daecore.inference.roles import classifier
from daecore.retrieval import embedders
from tests._helpers.chunk_geometry import FakeEmbedder, character_geometry


@contextmanager
def model_free_release_stack(*, geometry=None, monkeypatch=None, embedder=None):
    """Keep release identities while replacing model I/O and inference.

    Pytest fixtures use their patch controller so later test overrides unwind
    in the same stack. Standalone integration drivers use scoped mock patches.
    Mixing those lifetimes can restore a fixture stub after its scope has closed.
    """
    from daecore.retrieval.build import identity

    with ExitStack() as stack:
        bundle = Path(stack.enter_context(TemporaryDirectory(prefix='daecore-model-')))
        (bundle / 'model.onnx').write_bytes(b'controlled release-build model')
        replacements = (
            (embedders, 'embedder_providers', ['CPUExecutionProvider']),
            (embedders, 'make_embedder', embedder if embedder is not None else FakeEmbedder()),
            (classifier, 'load_default', None),
            (identity, 'passage_geometry_for_config', character_geometry() if geometry is None else geometry),
            (identity, 'stage_embedder_bundle', bundle),
            (identity, 'resolve_staged_embedder_bundle', bundle),
        )
        for target, name, value in replacements:
            replacement = MagicMock(return_value=value)
            if monkeypatch is None:
                stack.enter_context(patch.object(target, name, replacement))
            else:
                monkeypatch.setattr(target, name, replacement)
        yield


__all__ = ['model_free_release_stack']
