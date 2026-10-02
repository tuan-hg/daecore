"""Sequence-profile identity and safe-default contracts for reranking."""
from __future__ import annotations

import dataclasses
import inspect
import unittest

from daecore.inference import lora_reranker as reranker
from daecore.inference.model import registry as model_registry
from daecore.inference.sequence_budget import (
    DENSE_SEQUENCE_BUDGET,
    PRODUCTION_RERANK_PAIR_TOTAL_TOKENS,
    PRODUCTION_RERANK_SEQUENCE_PROFILE,
)
from daecore.storage.index import model_policy
from tests._helpers.rerank_staging import _fixture_realization


class SharedSequenceBudgetAlignmentTests(unittest.TestCase):
    def test_reranker_default_max_length_is_the_bert_family_floor(self):
        default = inspect.signature(
            reranker.LoraOnnxReranker.__init__
        ).parameters["max_length"].default
        self.assertEqual(default, 512)
        self.assertNotEqual(default, DENSE_SEQUENCE_BUDGET)

    def test_rerank_bundle_spec_default_is_the_bert_family_floor(self):
        spec = reranker.RerankBundleSpec(
            bundle_id="daecore/test-budget",
            hf_repo="org/test-budget",
            realizations=(_fixture_realization(),),
            revision="deadbeef",
        )
        self.assertEqual(spec.max_seq_len, 512)
        self.assertNotEqual(spec.max_seq_len, DENSE_SEQUENCE_BUDGET)

    def test_daecore_modernbert_bundle_uses_the_active_cuda_fp16_profile(self):
        spec = reranker.RERANK_BUNDLE_SPECS[model_policy.DEFAULT_RERANKER_MODEL]
        self.assertEqual(
            spec.max_seq_len,
            PRODUCTION_RERANK_PAIR_TOTAL_TOKENS,
        )
        self.assertIs(spec.sequence_profile, PRODUCTION_RERANK_SEQUENCE_PROFILE)
        self.assertEqual(
            PRODUCTION_RERANK_SEQUENCE_PROFILE.passage_total_tokens,
            DENSE_SEQUENCE_BUDGET,
        )
        self.assertEqual(PRODUCTION_RERANK_PAIR_TOTAL_TOKENS, 1153)
        realization = reranker._select_serving_realization(spec, ["CUDAExecutionProvider"])
        self.assertEqual(realization.onnx_file, "model.onnx")
        self.assertEqual(
            spec.serving_identity(realization)["artifact_sha256"],
            "7df4a3b3cd89d216c016abd7d169f0fd215e9f79c06a2ffed57bac1abf556073",
        )
        self.assertEqual(realization.precision, "fp16")
        self.assertEqual(realization.required_provider, "CUDAExecutionProvider")
        self.assertEqual(
            realization.runtime_requirement,
            "onnxruntime-gpu[cuda,cudnn]==1.24.4",
        )
        self.assertEqual(realization.geometry.max_rows, 16)
        self.assertEqual(realization.geometry.max_tokens, spec.max_seq_len)

    def test_production_profile_aligns_passage_with_embedder(self):
        embed_len = model_registry.EMBED_MODEL_SPECS[
            model_policy.DEFAULT_EMBED_MODEL
        ].max_seq_len
        self.assertEqual(
            embed_len,
            PRODUCTION_RERANK_SEQUENCE_PROFILE.passage_total_tokens,
        )
        self.assertEqual(embed_len, DENSE_SEQUENCE_BUDGET)

    def test_ranking_contract_is_independent_of_serving_realization(self):
        spec = reranker.RERANK_BUNDLE_SPECS[model_policy.DEFAULT_RERANKER_MODEL]
        alternate_graph = dataclasses.replace(spec.artifacts[0], source_sha256="b" * 64)
        alternate = dataclasses.replace(
            spec,
            artifacts=(alternate_graph, *spec.artifacts[1:]),
            realizations=(dataclasses.replace(
                spec.realizations[0],
                precision="fp32",
                required_provider="WebGpuExecutionProvider",
                runtime_requirement="onnxruntime-ep-webgpu==0.4.0",
                geometry=dataclasses.replace(spec.realizations[0].geometry, max_rows=1),
            ),),
        )

        self.assertEqual(
            spec.ranking_contract_identity(),
            alternate.ranking_contract_identity(),
        )
        self.assertNotEqual(
            spec.serving_identity(spec.realizations[0])["sha256"],
            alternate.serving_identity(alternate.realizations[0])["sha256"],
        )
