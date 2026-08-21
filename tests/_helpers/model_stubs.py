"""Offline release-model boundary for retrieval build tests."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from daecore.retrieval import indexer
from tests._helpers.chunk_geometry import FakeEmbedder, character_geometry


@contextmanager
def model_free_release_stack():
    """Keep release identities while replacing model I/O and inference."""
    with ExitStack() as stack:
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
            side_effect=lambda *_args, **_kwargs: character_geometry(),
        ))
        stack.enter_context(patch(
            'daecore.retrieval.build.identity.stage_embedder_bundle',
            return_value=None,
        ))
        yield


__all__ = ['model_free_release_stack']
