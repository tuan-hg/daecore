"""Fixed release registry of execution profiles.

Exactly three profiles exist in this release: CPU everywhere, DirectML, and
the CUDA hybrid. Registration is data, not detection: hardware probing and
provider lists never mint a profile, and there are no dormant entries for
unqualified futures (complete CUDA embedding, CPU reranking, CoreML, WinML
arrive only through a later release that registers them with evidence).

Identity literals here (model ids, revisions, realization keys) intentionally
restate the pinned values owned by ``daecore.storage.model_policy``,
``daecore.inference.model.registry``, ``daecore.inference.lora_reranker``,
and ``daecore.inference.classifier`` so this module stays import-light for
early CLI/status paths; a drift-guard test binds every literal to its owner.
"""
from __future__ import annotations

from daecore.inference.profile.contracts import (
    CPU_PROVIDER,
    CUDA_PROVIDER,
    DML_PROVIDER,
    EmbeddingCompatibilityContract,
    ExecutionProfile,
    ModelRole,
    RolePlacement,
)

EMBED_MODEL_ID = "Alibaba-NLP/gte-modernbert-base"
RERANKER_MODEL_ID = "daecore/gte-reranker-modernbert"
CLASSIFIER_BUNDLE_ID = "daecore/classifier"

# Realization keys name provider-bound graph executions. The reranker keys
# must equal ``RerankBundleSpec.realization`` for the registered realizations;
# the embedder keys carry the registered int8 graph's execution precision
# (distinct from the index's stored-vector byte encoding, which stays
# ``float32-le`` in the build contract).
EMBED_INT8_CPU = "int8-cpu"
EMBED_INT8_DML = "int8-dml"
RERANK_CUDA_FP16 = "cuda-fp16"
RERANK_DML_FP32 = "dml-fp32"
CLASSIFY_FP32_CPU = "fp32-cpu"
CLASSIFY_FP32_DML = "fp32-dml"

# The one approved embedding pairing of this release: corpus vectors from the
# pinned int8 graph on CPU or DirectML, the query vector from the same graph
# on CPU. The contract permits those vectors to be queried together; changing
# the corpus realization still rebuilds the stored vectors. The contract pins the graph
# revision: a re-registered embedder graph must mint a new contract id even
# under the same public model name.
GTE_INT8_QUERY_CPU_V1 = EmbeddingCompatibilityContract(
    contract_id="gte-modernbert-int8.query-cpu.v1",
    model_id=EMBED_MODEL_ID,
    revision="e7f32e3c00f91d699e8c43b53106206bcc72bb22",
    onnx_file="onnx/model_int8.onnx",
    approved_corpus_realizations=(EMBED_INT8_CPU, EMBED_INT8_DML),
    approved_query_realization=EMBED_INT8_CPU,
)

COMPATIBILITY_CONTRACTS: dict[str, EmbeddingCompatibilityContract] = {
    GTE_INT8_QUERY_CPU_V1.contract_id: GTE_INT8_QUERY_CPU_V1,
}


def _placements(
    *,
    corpus_provider: str,
    corpus_chain: tuple[str, ...],
    corpus_realization: str,
    rerank: RolePlacement,
    bulk_classify_provider: str,
    bulk_classify_chain: tuple[str, ...],
    bulk_classify_realization: str,
) -> tuple[RolePlacement, ...]:
    return (
        RolePlacement(
            role=ModelRole.CORPUS_EMBEDDING,
            provider=corpus_provider,
            provider_chain=corpus_chain,
            realization=corpus_realization,
            model_id=EMBED_MODEL_ID,
            detail="bulk corpus and watched-file chunk embedding",
        ),
        RolePlacement(
            role=ModelRole.QUERY_EMBEDDING,
            provider=CPU_PROVIDER,
            provider_chain=(CPU_PROVIDER,),
            realization=EMBED_INT8_CPU,
            model_id=EMBED_MODEL_ID,
            detail="single query vector; CPU by compatibility contract",
        ),
        rerank,
        RolePlacement(
            role=ModelRole.BULK_CLASSIFICATION,
            provider=bulk_classify_provider,
            provider_chain=bulk_classify_chain,
            realization=bulk_classify_realization,
            model_id=CLASSIFIER_BUNDLE_ID,
            detail="bulk ingest facet classification",
        ),
        RolePlacement(
            role=ModelRole.WRITE_CLASSIFICATION,
            provider=CPU_PROVIDER,
            provider_chain=(CPU_PROVIDER,),
            realization=CLASSIFY_FP32_CPU,
            model_id=CLASSIFIER_BUNDLE_ID,
            detail="asynchronous write classification; CPU by thread-safety contract",
        ),
    )


_RERANK_NOT_SERVED = RolePlacement(
    role=ModelRole.RERANKING,
    provider=None,
    provider_chain=(),
    realization=None,
    model_id=RERANKER_MODEL_ID,
    detail="no qualified CPU rerank realization; search serves fusion order",
)

CPU_V1 = ExecutionProfile(
    profile_id="cpu.v1",
    mode="cpu",
    label="CPU",
    placements=_placements(
        corpus_provider=CPU_PROVIDER,
        corpus_chain=(CPU_PROVIDER,),
        corpus_realization=EMBED_INT8_CPU,
        rerank=_RERANK_NOT_SERVED,
        bulk_classify_provider=CPU_PROVIDER,
        bulk_classify_chain=(CPU_PROVIDER,),
        bulk_classify_realization=CLASSIFY_FP32_CPU,
    ),
    embedding_compatibility=GTE_INT8_QUERY_CPU_V1,
    supported_platforms=(),  # universal floor — resolution never refuses it
    supported_machines=(),
    gpu_requirement=None,
)

DML_V1 = ExecutionProfile(
    profile_id="dml.v1",
    mode="dml",
    label="DirectML",
    placements=_placements(
        corpus_provider=DML_PROVIDER,
        # The trailing CPU entry is the DirectML realizations' declared
        # shape/control allowance, not whole-graph fallback; placement
        # verification proves substantive compute stays on DirectML.
        corpus_chain=(DML_PROVIDER, CPU_PROVIDER),
        corpus_realization=EMBED_INT8_DML,
        rerank=RolePlacement(
            role=ModelRole.RERANKING,
            provider=DML_PROVIDER,
            provider_chain=(DML_PROVIDER, CPU_PROVIDER),
            realization=RERANK_DML_FP32,
            model_id=RERANKER_MODEL_ID,
            detail="registered DirectML FP32 realization",
        ),
        bulk_classify_provider=DML_PROVIDER,
        bulk_classify_chain=(DML_PROVIDER, CPU_PROVIDER),
        bulk_classify_realization=CLASSIFY_FP32_DML,
    ),
    embedding_compatibility=GTE_INT8_QUERY_CPU_V1,
    supported_platforms=("win32",),
    supported_machines=("AMD64",),
    gpu_requirement="dx12",
)

# The CUDA profile is deliberately hybrid: the registered int8 embedder graph
# has no CUDA realization (its QDQ operators partition onto CPU with hundreds
# of boundary copies), so corpus embedding stays on CPU while reranking runs
# on CUDA. Bulk classification stays on its qualified CPU realization until a
# CUDA classifier campaign is promoted. A complete CUDA embedder arrives only
# as a separately qualified future registration.
CUDA_V1 = ExecutionProfile(
    profile_id="cuda-hybrid.v1",
    mode="cuda",
    label="CUDA hybrid",
    placements=_placements(
        corpus_provider=CPU_PROVIDER,
        corpus_chain=(CPU_PROVIDER,),
        corpus_realization=EMBED_INT8_CPU,
        rerank=RolePlacement(
            role=ModelRole.RERANKING,
            provider=CUDA_PROVIDER,
            provider_chain=(CUDA_PROVIDER, CPU_PROVIDER),
            realization=RERANK_CUDA_FP16,
            model_id=RERANKER_MODEL_ID,
            detail="registered CUDA FP16 realization; CPU shape/control allowance",
        ),
        bulk_classify_provider=CPU_PROVIDER,
        bulk_classify_chain=(CPU_PROVIDER,),
        bulk_classify_realization=CLASSIFY_FP32_CPU,
    ),
    embedding_compatibility=GTE_INT8_QUERY_CPU_V1,
    supported_platforms=("win32", "linux"),
    supported_machines=("AMD64", "X86_64"),
    gpu_requirement="nvidia",
)

RELEASE_PROFILES: dict[str, ExecutionProfile] = {
    CPU_V1.profile_id: CPU_V1,
    DML_V1.profile_id: DML_V1,
    CUDA_V1.profile_id: CUDA_V1,
}

_PROFILE_BY_MODE = {profile.mode: profile for profile in RELEASE_PROFILES.values()}

FLOOR_PROFILE = CPU_V1

SUPPORTED_MODES = ("auto", "cpu", "dml", "cuda")


def get_profile(profile_id: str) -> ExecutionProfile | None:
    return RELEASE_PROFILES.get(profile_id)


def profile_for_mode(mode: str) -> ExecutionProfile:
    """The profile a mode currently resolves to. Raises on unknown modes."""
    try:
        return _PROFILE_BY_MODE[mode]
    except KeyError as exc:
        raise ValueError(f"unsupported accelerator mode: {mode}") from exc


def get_compatibility_contract(
    contract_id: str,
) -> EmbeddingCompatibilityContract | None:
    return COMPATIBILITY_CONTRACTS.get(contract_id)


__all__ = [
    "CLASSIFIER_BUNDLE_ID",
    "CLASSIFY_FP32_CPU",
    "CLASSIFY_FP32_DML",
    "COMPATIBILITY_CONTRACTS",
    "CPU_V1",
    "CUDA_V1",
    "DML_V1",
    "EMBED_INT8_CPU",
    "EMBED_INT8_DML",
    "EMBED_MODEL_ID",
    "FLOOR_PROFILE",
    "GTE_INT8_QUERY_CPU_V1",
    "RELEASE_PROFILES",
    "RERANKER_MODEL_ID",
    "RERANK_CUDA_FP16",
    "RERANK_DML_FP32",
    "SUPPORTED_MODES",
    "get_compatibility_contract",
    "get_profile",
    "profile_for_mode",
]
