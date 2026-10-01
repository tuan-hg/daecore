"""Offline model fixtures must not replace later tests' runtime factories."""
import pytest

from daecore.retrieval import embedders
from tests._helpers.model_stubs import model_free_release_stack


def test_fixture_and_test_overrides_restore_the_original_factory():
    original = embedders.make_embedder
    with pytest.MonkeyPatch.context() as changes:
        with model_free_release_stack(monkeypatch=changes):
            changes.setattr(embedders, 'make_embedder', lambda **kwargs: 'test override')
            assert embedders.make_embedder() == 'test override'
    assert embedders.make_embedder is original


def test_standalone_model_scope_restores_the_original_factory():
    original = embedders.make_embedder
    with model_free_release_stack():
        assert embedders.make_embedder is not original
    assert embedders.make_embedder is original
