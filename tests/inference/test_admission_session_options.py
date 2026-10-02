from types import SimpleNamespace
from unittest import mock

import pytest

from daecore.inference import providers
from daecore.inference.providers import (
    admission_intra_op_threads,
    resident_session_options,
)
from daecore.retrieval import embedders
from daecore.storage.index import model_policy


def test_admission_auto_uses_bounded_smt_capacity() -> None:
    with (
        mock.patch("daecore.envconf.get", return_value=0),
        mock.patch("psutil.cpu_count", return_value=12),
        mock.patch("daecore.cpu_capacity.available_cpu_count", return_value=20),
    ):
        assert admission_intra_op_threads() == 18
    with (
        mock.patch("daecore.envconf.get", return_value=0),
        mock.patch("psutil.cpu_count", return_value=24),
        mock.patch("daecore.cpu_capacity.available_cpu_count", return_value=32),
    ):
        assert admission_intra_op_threads() == 18


def test_admission_auto_derives_a_bounded_target_without_physical_topology() -> None:
    with (
        mock.patch("daecore.envconf.get", return_value=0),
        mock.patch("psutil.cpu_count", return_value=None),
        mock.patch("daecore.cpu_capacity.available_cpu_count", return_value=20),
    ):
        assert admission_intra_op_threads() == 15


def test_admission_auto_respects_a_restricted_cpu_allocation() -> None:
    with (
        mock.patch("daecore.envconf.get", return_value=0),
        mock.patch("psutil.cpu_count", return_value=12),
        mock.patch("daecore.cpu_capacity.available_cpu_count", return_value=2),
    ):
        assert admission_intra_op_threads() == 2


def test_global_override_wins_for_admission() -> None:
    with mock.patch("daecore.envconf.get", return_value=9):
        assert admission_intra_op_threads() == 9


def test_explicit_thread_count_is_available_to_bounded_bulk_sessions() -> None:
    options = resident_session_options(intra_op_threads=7)

    assert options.intra_op_num_threads == 7
    with pytest.raises(ValueError, match="positive"):
        resident_session_options(intra_op_threads=0)


def test_admission_gets_bulk_threads_and_pinned_batch_geometry() -> None:
    captured = {}

    class _Tokenizer:
        truncation = None

        def to_str(self):
            return "{}"

        @classmethod
        def from_str(cls, _payload):
            return cls()

        def no_truncation(self):
            self.truncation = None

        def no_padding(self):
            return None

        def enable_truncation(self, *, max_length):
            self.truncation = {"max_length": max_length}

    class _FakeTextEmbedding:
        def __init__(self, model_id, **kwargs):
            captured["model_id"] = model_id.model_id
            captured.update(kwargs)
            self.model = SimpleNamespace(tokenizer=_Tokenizer())

        def embed(self, texts, batch_size, parallel=None):
            return iter(())

    with (
        mock.patch("daecore.inference.roles.embedding.ManagedTextEmbedding", _FakeTextEmbedding),
        mock.patch(
            "daecore.inference.model.registry.register_embed_model",
            return_value=None,
        ),
        mock.patch(
            "daecore.inference.providers.admission_intra_op_threads",
            return_value=12,
        ),
        mock.patch.object(model_policy, "check_model_allowed"),
        mock.patch.object(providers, "query_path_providers", side_effect=AssertionError("admission must not use the query GPU route")),
    ):
        result = embedders.make_admission_embedder(
            model_id="daecore/embeddinggemma-300m-memory-ft-v2",
        )

    assert captured["providers"] == ["CPUExecutionProvider"]
    assert captured["threads"] == 12
    assert captured["batch_limit"] == 1
    assert result.model.tokenizer.truncation == {"max_length": 512}
