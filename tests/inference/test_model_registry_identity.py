"""Identity contracts for the registered dense model bundle."""
from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from daecore import storage
from daecore.config import schema as config_schema
from daecore.inference.model import registry as mr
from daecore.inference.sequence_budget import (
    DENSE_SEQUENCE_BUDGET,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL = "daecore/embeddinggemma-300m-memory-ft-v1"


class SpecConsistencyTests(unittest.TestCase):
    def test_every_spec_dim_matches_storage_dim_table(self):
        for model_id, spec in mr.EMBED_MODEL_SPECS.items():
            self.assertEqual(
                storage.infer_embed_dim(model_id), spec.dim,
                f"dim drift for {model_id}",
            )

    def test_release_is_the_universal_default_and_allowlisted(self):
        self.assertEqual(storage.DEFAULT_EMBED_MODEL, MODEL)
        self.assertEqual(config_schema.DEFAULT_EMBED_MODEL, MODEL)
        self.assertIn(MODEL, storage.ALLOWED_EMBEDDER_MODELS)
        self.assertIn(MODEL, mr.EMBED_MODEL_SPECS)

    def test_default_uses_distinct_query_and_passage_prefixes(self):
        self.assertEqual(mr.EMBED_MODEL_SPECS[MODEL].query_prefix, "task: search result | query: ")
        self.assertEqual(mr.EMBED_MODEL_SPECS[MODEL].document_prefix, "title: none | text: ")

    def test_release_ships_the_published_graph(self):
        self.assertEqual(
            mr.EMBED_MODEL_SPECS[MODEL].onnx_file,
            "model.onnx",
        )

    def test_release_max_seq_len_reads_the_dense_passage_budget(self):
        self.assertEqual(
            mr.EMBED_MODEL_SPECS[MODEL].max_seq_len,
            DENSE_SEQUENCE_BUDGET,
        )

    def test_release_revision_and_content_tokenizer_are_pinned(self):
        spec = mr.EMBED_MODEL_SPECS[MODEL]
        self.assertEqual(spec.revision, "d4b3438923217e05c2ff7b85de77e74ea99be4f6")
        self.assertEqual(spec.content_tokenizer_sha256, "fd0ed01e5ece1180b4ab14645493e7df6b18906717ace3075fafa53b35928b76")

    def test_embedder_fingerprint_changes_with_registered_artifacts(self):
        spec = mr.EMBED_MODEL_SPECS[MODEL]
        original = mr.embed_model_fingerprint(MODEL)
        with mock.patch.dict(
            mr.EMBED_MODEL_SPECS,
            {MODEL: replace(spec, revision="f" * 40)},
        ):
            changed = mr.embed_model_fingerprint(MODEL)

        self.assertNotEqual(original, changed)
        self.assertEqual(original, mr.embed_model_fingerprint(MODEL))

    def test_admission_fingerprint_binds_the_deterministic_cpu_realization(self):
        base = mr.embed_model_fingerprint(MODEL)

        with (
            mock.patch(
                "daecore.inference.providers.admission_intra_op_threads",
                return_value=7,
            ),
            mock.patch.object(
                mr,
                "_admission_runtime_identity",
                return_value="runtime-a",
            ),
        ):
            fingerprint = mr.admission_embedder_fingerprint(MODEL)

        self.assertEqual(
            fingerprint,
            f"{base}|admission-provider=CPUExecutionProvider"
            "|admission-max-tokens=512"
            "|admission-compaction="
            "full-sample-head-half-middle-quarter-late-quarter-roundtrip-v2"
            "|admission-batch-size=1|admission-runtime=runtime-a"
            "|admission-intra-op-threads=7",
        )

    def test_admission_fingerprint_reads_the_owned_token_budget(self):
        from daecore.admission import prototypes

        with mock.patch.object(prototypes, "ADMISSION_SAMPLE_MAX_TOKENS", 384):
            fingerprint = mr.admission_embedder_fingerprint(
                MODEL,
            )

        self.assertIn("|admission-max-tokens=384|", fingerprint)


# The tokenizer-drift staging refusal is pinned in
# tests/inference/test_model_registry.py against a fixture spec whose
# artifact manifest matches its fixture bytes, so the refusal under test is
# the tokenizer identity check rather than an earlier byte mismatch.
