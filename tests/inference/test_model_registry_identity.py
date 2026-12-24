"""Identity contracts for the registered dense model bundle."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest import mock

from daecore.config import DEFAULT_EMBED_MODEL
from daecore.inference.model import registry as mr
from daecore.inference.sequence_budget import (
    RETRIEVAL_PASSAGE_TOTAL_TOKENS,
)
from daecore.storage.index import model_policy

ROOT = Path(__file__).resolve().parents[2]
MODEL = "daecore/embeddinggemma-300m-memory-ft-v2"


class SpecConsistencyTests:
    def test_every_spec_dim_matches_storage_dim_table(self):
        for model_id, spec in mr.EMBED_MODEL_SPECS.items():
            assert model_policy.infer_embed_dim(model_id) == spec.dim, f"dim drift for {model_id}"

    def test_release_is_the_universal_default_and_allowlisted(self):
        assert model_policy.DEFAULT_EMBED_MODEL == MODEL
        assert DEFAULT_EMBED_MODEL == MODEL
        assert MODEL in model_policy.ALLOWED_EMBEDDER_MODELS
        assert MODEL in mr.EMBED_MODEL_SPECS

    def test_default_uses_distinct_query_and_passage_prefixes(self):
        assert mr.EMBED_MODEL_SPECS[MODEL].query_prefix == "task: search result | query: "
        assert mr.EMBED_MODEL_SPECS[MODEL].document_prefix == "title: none | text: "

    def test_release_ships_the_published_graph(self):
        assert mr.EMBED_MODEL_SPECS[MODEL].onnx_file == "model.onnx"

    def test_release_max_seq_len_reads_the_dense_passage_budget(self):
        assert mr.EMBED_MODEL_SPECS[MODEL].max_seq_len == RETRIEVAL_PASSAGE_TOTAL_TOKENS

    def test_release_revision_and_content_tokenizer_are_pinned(self):
        spec = mr.EMBED_MODEL_SPECS[MODEL]
        assert spec.revision == "c4c0c059469e617d57ba9643d4269ca2bd9b49f4"
        assert spec.content_tokenizer_sha256 == "fd0ed01e5ece1180b4ab14645493e7df6b18906717ace3075fafa53b35928b76"

    def test_embedder_fingerprint_changes_with_the_vectors(self):
        spec = mr.EMBED_MODEL_SPECS[MODEL]
        original = mr.embed_model_fingerprint(MODEL)
        for vectors, same in ((spec.vectors_from, True), (None, False)):
            with mock.patch.dict(mr.EMBED_MODEL_SPECS, {MODEL: replace(spec, revision="f" * 40, vectors_from=vectors)}):
                assert (mr.embed_model_fingerprint(MODEL) == original) is same

    def test_an_index_of_the_full_precision_file_stays_valid(self):
        # What Daecore wrote into every index before the smaller file.
        assert mr.embed_model_fingerprint(MODEL) == "9f31483661a86001a468fe29bb41c09c6fb3b2f5d51656174db8774e4a37dc14"
        names = {item.local_path: item.local_sha256 for item in mr.EMBED_MODEL_SPECS[MODEL].artifacts}
        stands_for = {name: mr.vector_file_sha256(MODEL, name, digest) for name, digest in names.items()}
        assert stands_for == {
            **names,
            "model.onnx": "04eb85c8ab0991122030856f246f4f9cb922a7c61c3045b8978a32df5d1cb4d3",
            "model.onnx.data": "56af931663f87a32abce8dd213bc87e595c1aafb12668b60408bf005cace2247",
        }
        assert mr.vector_file_sha256(MODEL, "model.onnx", "e" * 64) == "e" * 64
        assert mr.vector_file_sha256("another/model", "model.onnx", names["model.onnx"]) == names["model.onnx"]


# The tokenizer-drift staging refusal is pinned in
# tests/inference/test_model_registry.py against a fixture spec whose
# artifact manifest matches its fixture bytes, so the refusal under test is
# the tokenizer identity check rather than an earlier byte mismatch.
