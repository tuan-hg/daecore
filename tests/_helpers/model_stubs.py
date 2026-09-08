"""Offline release-model boundary for retrieval build tests."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from daecore.retrieval import indexer
from tests._helpers.chunk_geometry import FakeEmbedder, character_geometry


@contextmanager
def model_free_release_stack(*, geometry=None):
    """Keep release identities while replacing model I/O and inference."""
    with ExitStack() as stack:
        bundle = Path(stack.enter_context(TemporaryDirectory(prefix='daecore-model-')))
        (bundle / 'model.onnx').write_bytes(b'controlled release-build model')
        stack.enter_context(patch.object(
            indexer, '_embedder_providers', return_value=['CPUExecutionProvider'],
        ))
        stack.enter_context(patch.object(
            indexer, 'make_embedder', return_value=FakeEmbedder(),
        ))
        stack.enter_context(patch.object(
            indexer, '_load_ingest_classifier', return_value=None,
        ))
        stack.enter_context(patch(
            'daecore.retrieval.build.identity.passage_geometry_for_config',
            return_value=character_geometry() if geometry is None else geometry,
        ))
        for name in ('stage_embedder_bundle', 'resolve_staged_embedder_bundle'):
            stack.enter_context(patch(
                f'daecore.retrieval.build.identity.{name}', return_value=bundle,
            ))
        yield


__all__ = ['model_free_release_stack']
