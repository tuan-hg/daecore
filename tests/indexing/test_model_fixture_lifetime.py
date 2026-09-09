"""Offline model fixtures must not replace later tests' runtime factories."""
import pytest

from daecore.retrieval import indexer
from tests._helpers.model_stubs import model_free_release_stack


def test_fixture_and_test_overrides_restore_the_original_factory():
    original = indexer.make_embedder
    with pytest.MonkeyPatch.context() as changes:
        with model_free_release_stack(monkeypatch=changes):
            changes.setattr(indexer, 'make_embedder', lambda **kwargs: 'test override')
            assert indexer.make_embedder() == 'test override'
    assert indexer.make_embedder is original


def test_standalone_model_scope_restores_the_original_factory():
    original = indexer.make_embedder
    with model_free_release_stack():
        assert indexer.make_embedder is not original
    assert indexer.make_embedder is original
