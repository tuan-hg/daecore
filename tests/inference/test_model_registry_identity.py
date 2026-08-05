"""Identity contracts for the registered dense model bundle."""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from daecore import storage
from daecore.config import schema as config_schema
from daecore.inference import model_registry as mr
from daecore.inference.sequence_budget import (
    DENSE_SEQUENCE_BUDGET,
    MODERNBERT_CONTENT_TOKENIZER_SHA256,
    content_tokenizer_fingerprint,
)

ROOT = Path(__file__).resolve().parents[2]
GTE = "Alibaba-NLP/gte-modernbert-base"


class SpecConsistencyTests(unittest.TestCase):
    def test_every_spec_dim_matches_storage_dim_table(self):
        for model_id, spec in mr.EMBED_MODEL_SPECS.items():
            self.assertEqual(
                storage.infer_embed_dim(model_id), spec.dim,
                f"dim drift for {model_id}",
            )

    def test_gte_is_the_universal_default_and_allowlisted(self):
        self.assertEqual(storage.DEFAULT_EMBED_MODEL, GTE)
        self.assertEqual(config_schema.DEFAULT_EMBED_MODEL, GTE)
        self.assertIn(GTE, storage.ALLOWED_EMBEDDER_MODELS)
        self.assertIn(GTE, mr.EMBED_MODEL_SPECS)

    def test_default_is_prefix_free(self):
        self.assertEqual(mr.EMBED_MODEL_SPECS[GTE].query_prefix, "")
        self.assertEqual(storage.EMBED_QUERY_PREFIX, "")

    def test_gte_ships_int8_artifact(self):
        self.assertEqual(
            mr.EMBED_MODEL_SPECS[GTE].onnx_file,
            "onnx/model_int8.onnx",
        )

    def test_gte_max_seq_len_reads_the_dense_passage_budget(self):
        self.assertEqual(
            mr.EMBED_MODEL_SPECS[GTE].max_seq_len,
            DENSE_SEQUENCE_BUDGET,
        )

    def test_gte_revision_and_content_tokenizer_are_pinned(self):
        spec = mr.EMBED_MODEL_SPECS[GTE]
        tokenizer_paths = (
            ROOT / "models" / "gte-modernbert-lora" / "tokenizer.json",
            ROOT / "models" / "gte-reranker-modernbert" / "tokenizer.json",
        )
        self.assertEqual(
            spec.revision,
            "e7f32e3c00f91d699e8c43b53106206bcc72bb22",
        )
        self.assertEqual(
            spec.content_tokenizer_sha256,
            MODERNBERT_CONTENT_TOKENIZER_SHA256,
        )
        available = [path for path in tokenizer_paths if path.is_file()]
        if not available:
            self.skipTest("registered GTE tokenizer artifacts are not installed")
        for tokenizer_path in available:
            self.assertEqual(
                content_tokenizer_fingerprint(tokenizer_path),
                spec.content_tokenizer_sha256,
            )

    def test_embedder_fingerprint_changes_with_registered_artifacts(self):
        spec = mr.EMBED_MODEL_SPECS[GTE]
        original = mr.embed_model_fingerprint(GTE)
        with mock.patch.dict(
            mr.EMBED_MODEL_SPECS,
            {GTE: replace(spec, revision="f" * 40)},
        ):
            changed = mr.embed_model_fingerprint(GTE)

        self.assertNotEqual(original, changed)
        self.assertEqual(original, mr.embed_model_fingerprint(GTE))

    def test_admission_fingerprint_binds_the_deterministic_cpu_realization(self):
        base = mr.embed_model_fingerprint(GTE)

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
            fingerprint = mr.admission_embedder_fingerprint(GTE)

        self.assertEqual(
            fingerprint,
            f"{base}|admission-provider=CPUExecutionProvider"
            "|admission-max-tokens=512"
            "|admission-compaction="
            "full-sample-head-half-middle-quarter-late-quarter-roundtrip-v2"
            "|admission-batch-size=1|admission-runtime=runtime-a",
        )

    def test_admission_fingerprint_reads_the_owned_token_budget(self):
        from daecore.admission import prototypes

        with mock.patch.object(prototypes, "ADMISSION_SAMPLE_MAX_TOKENS", 384):
            fingerprint = mr.admission_embedder_fingerprint(
                GTE,
            )

        self.assertIn("|admission-max-tokens=384|", fingerprint)


class StageIdentityTests(unittest.TestCase):
    @staticmethod
    def _snapshot_download(_repo, **kwargs):
        dest = Path(kwargs["local_dir"])
        spec = mr.EMBED_MODEL_SPECS[GTE]
        (dest / spec.onnx_file).parent.mkdir(parents=True, exist_ok=True)
        (dest / spec.onnx_file).write_bytes(b"\x00")
        for name in mr._REQUIRED_STAGE_FILES:
            payload = (
                {"model_max_length": 10 ** 30}
                if name == "tokenizer_config.json"
                else {}
            )
            (dest / name).write_text(json.dumps(payload), encoding="utf-8")
        return str(dest)

    def test_stage_rejects_content_tokenizer_drift(self):
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with tempfile.TemporaryDirectory() as td, mock.patch.object(
            mr, "models_home", return_value=Path(td) / "models",
        ), mock.patch(
            "huggingface_hub.snapshot_download",
            side_effect=self._snapshot_download,
        ), mock.patch.object(
            mr, "content_tokenizer_fingerprint", return_value="f" * 64,
        ):
            with self.assertRaisesRegex(
                RuntimeError, "content tokenizer does not match",
            ):
                mr._stage_model(spec)
            self.assertFalse(
                (mr._staged_dir(spec.model_id) / mr._STAGE_SENTINEL).is_file()
            )
