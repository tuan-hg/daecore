"""Sequence-profile identity and safe-default contracts for reranking."""
from __future__ import annotations

import dataclasses
import inspect
import unittest
from unittest import mock

from daecore import storage
from daecore.inference import lora_reranker as reranker
from daecore.inference.model import registry as model_registry
from daecore.inference.sequence_budget import (
    DENSE_SEQUENCE_BUDGET,
    PRODUCTION_RERANK_PAIR_TOTAL_TOKENS,
    PRODUCTION_RERANK_SEQUENCE_PROFILE,
)


class SharedSequenceBudgetAlignmentTests(unittest.TestCase):
    def test_custom_adaptive_defaults_match_the_utilization_contract(self):
        from daecore.envconf import REGISTRY

        self.assertEqual(REGISTRY["DAECORE_RERANK_GPU_THRESHOLD"].default, 85)
        self.assertEqual(REGISTRY["DAECORE_RERANK_STICKY_CPU_SECONDS"].default, 60)
        self.assertEqual(REGISTRY["DAECORE_RERANK_DECISION_CACHE_SEC"].default, 10)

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
            onnx_file="onnx/model_int8.onnx",
            revision="deadbeef",
        )
        self.assertEqual(spec.max_seq_len, 512)
        self.assertNotEqual(spec.max_seq_len, DENSE_SEQUENCE_BUDGET)

    def test_daecore_modernbert_bundle_uses_the_active_cuda_fp16_profile(self):
        spec = reranker.RERANK_BUNDLE_SPECS[storage.DEFAULT_RERANKER_MODEL]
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
        self.assertEqual(spec.onnx_file, "onnx/model_fp16.onnx")
        self.assertEqual(
            spec.artifact_sha256,
            "18acede2913b05211687cfd627d8b3d85bbb91ad36b44252263322760eb68d7b",
        )
        self.assertEqual(spec.precision, "fp16")
        self.assertEqual(spec.required_provider, "CUDAExecutionProvider")
        self.assertEqual(
            spec.runtime_requirement,
            "onnxruntime-gpu[cuda,cudnn]==1.24.4",
        )
        self.assertEqual(spec.batch_size, 4)
        self.assertTrue(spec.length_sort)

    def test_production_profile_aligns_passage_with_embedder(self):
        embed_len = model_registry.EMBED_MODEL_SPECS[
            storage.DEFAULT_EMBED_MODEL
        ].max_seq_len
        self.assertEqual(
            embed_len,
            PRODUCTION_RERANK_SEQUENCE_PROFILE.passage_total_tokens,
        )
        self.assertEqual(embed_len, DENSE_SEQUENCE_BUDGET)

    def test_ranking_contract_is_independent_of_serving_realization(self):
        spec = reranker.RERANK_BUNDLE_SPECS[storage.DEFAULT_RERANKER_MODEL]
        alternate_graph = dataclasses.replace(spec.artifacts[0], source_sha256="b" * 64)
        alternate = dataclasses.replace(
            spec,
            artifacts=(alternate_graph, *spec.artifacts[1:]),
            precision="fp32",
            required_provider="OpenVINOExecutionProvider",
            runtime_requirement="onnxruntime-openvino==1.24.0",
            batch_size=1,
            length_sort=False,
        )

        self.assertEqual(
            spec.ranking_contract_identity(),
            alternate.ranking_contract_identity(),
        )
        self.assertNotEqual(
            spec.serving_identity()["sha256"],
            alternate.serving_identity()["sha256"],
        )

    def test_realizations_address_distinct_managed_bundles(self):
        # The realization discriminator is structural: a different graph means
        # a different manifest, and the sentinel payload binds bundle name,
        # pinned revision, and that manifest — so realizations can never
        # overwrite one another and both retain their exact identity on disk.
        spec = reranker.RERANK_BUNDLE_SPECS[storage.DEFAULT_RERANKER_MODEL]
        directml = spec.serving_realizations[0]
        cuda_bundle = spec.managed_bundle()
        dml_bundle = directml.managed_bundle()
        self.assertNotEqual(cuda_bundle.dir(), dml_bundle.dir())
        self.assertEqual(spec.realization, "cuda-fp16")
        self.assertEqual(directml.realization, "dml-fp32")
        for bundle in (cuda_bundle, dml_bundle):
            payload = bundle.sentinel_payload()
            self.assertEqual(payload["schema"], "daecore.model-bundle.v1")
            self.assertEqual(payload["revision"], spec.revision)
            self.assertEqual(payload["manifest_sha256"], bundle.manifest_sha256)
        self.assertNotEqual(
            cuda_bundle.manifest_sha256, dml_bundle.manifest_sha256,
        )

    @staticmethod
    def _custom_adaptive_reranker():
        class _FastembedShaped:
            def __init__(self):
                self.calls = []

            def rerank(self, query, passages, batch_size=64):
                passages = list(passages)
                self.calls.append((query, passages, batch_size))
                return [0.0] * len(passages)

        gpu = _FastembedShaped()
        with mock.patch.object(reranker.AdaptiveReranker, '_init_nvml', return_value=None):
            wrapped = reranker.AdaptiveReranker(
                factory=lambda _providers: gpu,
                providers_gpu=['DmlExecutionProvider'],
                providers_cpu=['CPUExecutionProvider'],
            )
        return wrapped, gpu

    def test_custom_adaptive_reranker_keeps_the_bounded_default_batch(self):
        wrapped, gpu = self._custom_adaptive_reranker()

        self.assertEqual(list(wrapped.rerank('query', ['a', 'b'])), [0.0, 0.0])
        self.assertEqual(gpu.calls, [('query', ['a', 'b'], 16)])
        self.assertEqual(wrapped.batch_size, 16)

    def test_custom_adaptive_warmup_falls_back_when_backend_has_no_hook(self):
        wrapped, _gpu = self._custom_adaptive_reranker()

        query, passages = wrapped.warmup_inputs(batch_size=3)

        self.assertEqual(query, 'warmup retrieval query')
        self.assertEqual(
            passages,
            ['Warmup context passage for local retrieval inference.'] * 3,
        )

    def test_adaptive_reranker_exposes_the_realization_contract(self):
        wrapped, gpu = self._custom_adaptive_reranker()
        gpu.ranking_contract_sha256 = "a" * 64
        gpu.serving_realization_sha256 = "b" * 64
        gpu.sequence_profile = object()

        self.assertEqual(wrapped.ranking_contract_sha256, "a" * 64)
        self.assertEqual(wrapped.serving_realization_sha256, "b" * 64)
        self.assertIs(wrapped.sequence_profile, gpu.sequence_profile)
