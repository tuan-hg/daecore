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
        assert spec.revision == "6ca39f135a487199694dee9a11a5be944bfe8348"
        assert spec.content_tokenizer_sha256 == "fd0ed01e5ece1180b4ab14645493e7df6b18906717ace3075fafa53b35928b76"

    def test_embedder_fingerprint_changes_with_registered_artifacts(self):
        spec = mr.EMBED_MODEL_SPECS[MODEL]
        original = mr.embed_model_fingerprint(MODEL)
        with mock.patch.dict(
            mr.EMBED_MODEL_SPECS,
            {MODEL: replace(spec, revision="f" * 40)},
        ):
            changed = mr.embed_model_fingerprint(MODEL)

        assert original != changed
        assert original == mr.embed_model_fingerprint(MODEL)


# The tokenizer-drift staging refusal is pinned in
# tests/inference/test_model_registry.py against a fixture spec whose
# artifact manifest matches its fixture bytes, so the refusal under test is
# the tokenizer identity check rather than an earlier byte mismatch.
