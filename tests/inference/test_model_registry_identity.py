"""Identity contracts for the registered dense model bundle."""
from __future__ import annotations

import importlib
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from daecore.admission import identity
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

    def test_admission_fingerprint_binds_the_deterministic_cpu_realization(self, monkeypatch):
        base = mr.embed_model_fingerprint(MODEL)

        with (
            mock.patch(
                "daecore.inference.providers.admission_intra_op_threads",
                return_value=7,
            ),
            mock.patch("importlib.metadata.version", side_effect=lambda name: f"test-{name}"),
            monkeypatch.context() as runtime,
        ):
            runtime.setitem(sys.modules, "onnxruntime", SimpleNamespace(__version__="test-ort"))
            # Reload the owner to exercise its cached version identity through
            # the published fingerprint operation with fixed library versions.
            importlib.reload(identity)
            try:
                fingerprint = identity.admission_embedder_fingerprint(MODEL)
            finally:
                importlib.reload(identity)

        assert fingerprint == (f"{base}|admission-provider=CPUExecutionProvider"
            "|admission-max-tokens=512"
            "|admission-compaction="
            "full-sample-head-half-middle-quarter-late-quarter-roundtrip-v2"
            "|admission-batch-size=1|admission-runtime=55c5eb93d228560622a935cc7883867a202ee38443aeb679637d2913285587df"
            "|admission-intra-op-threads=7")

    def test_admission_fingerprint_reads_the_owned_token_budget(self):
        from daecore.admission import prototypes

        with mock.patch.object(prototypes, "ADMISSION_SAMPLE_MAX_TOKENS", 384):
            fingerprint = identity.admission_embedder_fingerprint(
                MODEL,
            )

        assert "|admission-max-tokens=384|" in fingerprint


# The tokenizer-drift staging refusal is pinned in
# tests/inference/test_model_registry.py against a fixture spec whose
# artifact manifest matches its fixture bytes, so the refusal under test is
# the tokenizer identity check rather than an earlier byte mismatch.
