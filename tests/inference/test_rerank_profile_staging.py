"""Sequence-profile identity and safe-default contracts for reranking."""
from __future__ import annotations

import dataclasses
import inspect

from daecore.inference.model import registry as model_registry
from daecore.inference.roles import lora_reranker as reranker
from daecore.inference.sequence_budget import (
    DENSE_SEQUENCE_BUDGET,
    PRODUCTION_RERANK_PAIR_TOTAL_TOKENS,
    PRODUCTION_RERANK_SEQUENCE_PROFILE,
)
from daecore.storage.index import model_policy
from tests._helpers.rerank_staging import _fixture_realization


def test_registered_serving_identities_keep_the_qualified_score_mapping():
    # These published identities bind the packaged calibration. Changing one
    # requires a newly qualified mapping, even when inference itself is unchanged.
    expected = {
        'cuda-fp16': 'bb87e78ec567a2b9f4a12860df1c91152edaf5b8bf1bd7f7777232fba9507b55',
        'vulkan-fp32': '8f94ce4b56ddf2fed6492a3759b03d34cf27231f1c8574b8bdfef939d7e3c4c9',
    }
    actual = {
        realization.realization: spec.serving_identity(realization)['sha256']
        for spec in reranker.RERANK_BUNDLE_SPECS.values()
        for realization in spec.realizations
    }
    assert actual == expected


class SharedSequenceBudgetAlignmentTests:
    def test_reranker_default_max_length_is_the_bert_family_floor(self):
        default = inspect.signature(
            reranker.LoraOnnxReranker.__init__
        ).parameters["max_length"].default
        assert default == 512
        assert default != DENSE_SEQUENCE_BUDGET

    def test_rerank_bundle_spec_default_is_the_bert_family_floor(self):
        spec = reranker.RerankBundleSpec(
            bundle_id="daecore/test-budget",
            hf_repo="org/test-budget",
            realizations=(_fixture_realization(),),
            revision="deadbeef",
        )
        assert spec.max_seq_len == 512
        assert spec.max_seq_len != DENSE_SEQUENCE_BUDGET

    def test_daecore_modernbert_bundle_uses_the_active_cuda_fp16_profile(self):
        spec = reranker.RERANK_BUNDLE_SPECS[model_policy.DEFAULT_RERANKER_MODEL]
        assert spec.max_seq_len == PRODUCTION_RERANK_PAIR_TOTAL_TOKENS
        assert spec.sequence_profile is PRODUCTION_RERANK_SEQUENCE_PROFILE
        assert PRODUCTION_RERANK_SEQUENCE_PROFILE.passage_total_tokens == DENSE_SEQUENCE_BUDGET
        assert PRODUCTION_RERANK_PAIR_TOTAL_TOKENS == 1153
        realization = reranker._select_serving_realization(spec, ["CUDAExecutionProvider"])
        assert realization.onnx_file == "model.onnx"
        assert spec.serving_identity(realization)["artifact_sha256"] == "7df4a3b3cd89d216c016abd7d169f0fd215e9f79c06a2ffed57bac1abf556073"
        assert realization.precision == "fp16"
        assert realization.required_provider == "CUDAExecutionProvider"
        assert realization.runtime_requirement == "onnxruntime-gpu[cuda,cudnn]==1.24.4"
        assert realization.geometry.max_rows == 16
        assert realization.geometry.max_tokens == spec.max_seq_len

    def test_production_profile_aligns_passage_with_embedder(self):
        embed_len = model_registry.EMBED_MODEL_SPECS[
            model_policy.DEFAULT_EMBED_MODEL
        ].max_seq_len
        assert embed_len == PRODUCTION_RERANK_SEQUENCE_PROFILE.passage_total_tokens
        assert embed_len == DENSE_SEQUENCE_BUDGET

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

        assert spec.ranking_contract_identity() == alternate.ranking_contract_identity()
        assert spec.serving_identity(spec.realizations[0])["sha256"] != alternate.serving_identity(alternate.realizations[0])["sha256"]
