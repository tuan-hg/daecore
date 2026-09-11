"""Current production placements, one profile per accelerator mode.

Profile state keeps update metadata; previous releases keep their own
model registrations. This registry contains no historical or future models.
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
from daecore.model_ids import EMBEDDER_MODEL_ID, RERANKER_MODEL_ID

CLASSIFIER_BUNDLE_ID = "daecore/classifier"
CLASSIFY_GLICLASS_CPU = "gliclass-fp32-cpu"
CLASSIFY_GLICLASS_CUDA = "gliclass-fp32-cuda"
CLASSIFY_GLICLASS_DML = "gliclass-fp32-dml"
EMBED_GEMMA_FP32_CUDA = "fp32-cuda"
EMBED_GEMMA_FP32_CPU = "fp32-cpu"
EMBED_GEMMA_FP32_DML = "fp32-dml"
RERANK_ETTIN_FP16_CUDA = "cuda-fp16"
RERANK_ETTIN_FP32_DML = "dml-fp32"

GEMMA_FP32_QUERY_FP32_V1 = EmbeddingCompatibilityContract(
    contract_id="embeddinggemma-300m-memory-ft-v1-fp32.query-fp32.v1",
    model_id=EMBEDDER_MODEL_ID,
    revision="d4b3438923217e05c2ff7b85de77e74ea99be4f6",
    onnx_file="model.onnx",
    approved_corpus_realizations=(EMBED_GEMMA_FP32_CUDA, EMBED_GEMMA_FP32_CPU, EMBED_GEMMA_FP32_DML),
    approved_query_realizations=(EMBED_GEMMA_FP32_CUDA, EMBED_GEMMA_FP32_CPU),
)


COMPATIBILITY_CONTRACTS = {GEMMA_FP32_QUERY_FP32_V1.contract_id: GEMMA_FP32_QUERY_FP32_V1}


def _placements(
    *,
    corpus_provider: str,
    corpus_chain: tuple[str, ...],
    corpus_realization: str,
    rerank: RolePlacement,
    bulk_classify_provider: str,
    bulk_classify_chain: tuple[str, ...],
    bulk_classify_realization: str,
    bulk_classify_fallbacks: tuple[str, ...] = (),
    write_classify_provider: str = CPU_PROVIDER,
    write_classify_chain: tuple[str, ...] = (CPU_PROVIDER,),
    write_classify_realization: str = CLASSIFY_GLICLASS_CPU,
    write_classify_fallbacks: tuple[str, ...] = (),
    write_classify_detail: str = "asynchronous write classification; CPU by thread-safety contract",
    corpus_detail: str = "bulk corpus and watched-file chunk embedding",
    query_provider: str = CPU_PROVIDER,
    query_chain: tuple[str, ...] = (CPU_PROVIDER,),
    query_realization: str = EMBED_GEMMA_FP32_CPU,
    query_detail: str = "single query vector; qualified CPU realization",
) -> tuple[RolePlacement, ...]:
    return (
        RolePlacement(
            role=ModelRole.CORPUS_EMBEDDING,
            provider=corpus_provider,
            provider_chain=corpus_chain,
            realization=corpus_realization,
            model_id=EMBEDDER_MODEL_ID,
            detail=corpus_detail,
        ),
        RolePlacement(
            role=ModelRole.QUERY_EMBEDDING,
            provider=query_provider,
            provider_chain=query_chain,
            realization=query_realization,
            model_id=EMBEDDER_MODEL_ID,
            detail=query_detail,
        ),
        rerank,
        RolePlacement(
            role=ModelRole.BULK_CLASSIFICATION,
            provider=bulk_classify_provider,
            provider_chain=bulk_classify_chain,
            realization=bulk_classify_realization,
            model_id=CLASSIFIER_BUNDLE_ID,
            detail="bulk ingest facet classification",
            fallback_realizations=bulk_classify_fallbacks,
        ),
        RolePlacement(
            role=ModelRole.WRITE_CLASSIFICATION,
            provider=write_classify_provider,
            provider_chain=write_classify_chain,
            realization=write_classify_realization,
            model_id=CLASSIFIER_BUNDLE_ID,
            detail=write_classify_detail,
            fallback_realizations=write_classify_fallbacks,
        ),
    )


_RERANK_ETTIN_CUDA = RolePlacement(
    role=ModelRole.RERANKING,
    provider=CUDA_PROVIDER,
    provider_chain=(CUDA_PROVIDER, CPU_PROVIDER),
    realization=RERANK_ETTIN_FP16_CUDA,
    model_id=RERANKER_MODEL_ID,
    detail="Ettin CUDA FP16 realization; CPU shape/control allowance; no qualified fallback tier",
)

_RERANK_ETTIN_NOT_SERVED = RolePlacement(
    role=ModelRole.RERANKING,
    provider=None,
    provider_chain=(),
    realization=None,
    model_id=RERANKER_MODEL_ID,
    detail="no qualified CPU Ettin realization; search serves fusion order with flagged results",
)

_RERANK_ETTIN_DML = RolePlacement(
    role=ModelRole.RERANKING,
    provider=DML_PROVIDER,
    provider_chain=(DML_PROVIDER, CPU_PROVIDER),
    realization=RERANK_ETTIN_FP32_DML,
    model_id=RERANKER_MODEL_ID,
    detail="Ettin DirectML FP32 realization; shared weights; CPU shape/control allowance; no qualified fallback tier",
)

_GEMMA_QUERY_CPU_DETAIL = "single query vector; fp32 CPU realization, parity-qualified against CUDA and DirectML"

CPU_PROFILE = ExecutionProfile(
    profile_id="cpu.r2",
    mode="cpu",
    label="CPU",
    placements=_placements(
        corpus_provider=CPU_PROVIDER,
        corpus_chain=(CPU_PROVIDER,),
        corpus_realization=EMBED_GEMMA_FP32_CPU,
        query_realization=EMBED_GEMMA_FP32_CPU,
        query_detail=_GEMMA_QUERY_CPU_DETAIL,
        rerank=_RERANK_ETTIN_NOT_SERVED,
        bulk_classify_provider=CPU_PROVIDER,
        bulk_classify_chain=(CPU_PROVIDER,),
        bulk_classify_realization=CLASSIFY_GLICLASS_CPU,
        write_classify_realization=CLASSIFY_GLICLASS_CPU,
    ),
    embedding_compatibility=GEMMA_FP32_QUERY_FP32_V1,
    supported_platforms=(),
    supported_machines=(),
    gpu_requirement=None,
)

DML_PROFILE = ExecutionProfile(
    profile_id="dml.r2",
    mode="dml",
    label="DirectML",
    placements=_placements(
        corpus_provider=DML_PROVIDER,
        corpus_chain=(DML_PROVIDER, CPU_PROVIDER),
        corpus_realization=EMBED_GEMMA_FP32_DML,
        query_realization=EMBED_GEMMA_FP32_CPU,
        query_detail=_GEMMA_QUERY_CPU_DETAIL,
        rerank=_RERANK_ETTIN_DML,
        bulk_classify_provider=DML_PROVIDER,
        bulk_classify_chain=(DML_PROVIDER, CPU_PROVIDER),
        bulk_classify_realization=CLASSIFY_GLICLASS_DML,
        bulk_classify_fallbacks=(CLASSIFY_GLICLASS_CPU,),
        write_classify_realization=CLASSIFY_GLICLASS_CPU,
        write_classify_detail=(
            "asynchronous write classification; CPU because the DirectML "
            "worker serialises every caller"
        ),
    ),
    embedding_compatibility=GEMMA_FP32_QUERY_FP32_V1,
    supported_platforms=("win32",),
    supported_machines=("AMD64",),
    gpu_requirement="dx12",
)

CUDA_PROFILE = ExecutionProfile(
    profile_id="cuda-hybrid.r2",
    mode="cuda",
    label="CUDA",
    placements=_placements(
        corpus_provider=CUDA_PROVIDER,
        corpus_chain=(CUDA_PROVIDER, CPU_PROVIDER),
        corpus_realization=EMBED_GEMMA_FP32_CUDA,
        corpus_detail="bulk corpus and watched-file chunk embedding; CPU shape/control allowance",
        query_provider=CUDA_PROVIDER,
        query_chain=(CUDA_PROVIDER, CPU_PROVIDER),
        query_realization=EMBED_GEMMA_FP32_CUDA,
        query_detail="single query vector; the fp32 CUDA realization the corpus shares",
        rerank=_RERANK_ETTIN_CUDA,
        bulk_classify_provider=CUDA_PROVIDER,
        bulk_classify_chain=(CUDA_PROVIDER, CPU_PROVIDER),
        bulk_classify_realization=CLASSIFY_GLICLASS_CUDA,
        bulk_classify_fallbacks=(CLASSIFY_GLICLASS_CPU,),
        write_classify_provider=CUDA_PROVIDER,
        write_classify_chain=(CUDA_PROVIDER, CPU_PROVIDER),
        write_classify_realization=CLASSIFY_GLICLASS_CUDA,
        write_classify_fallbacks=(CLASSIFY_GLICLASS_CPU,),
        write_classify_detail=(
            "asynchronous write classification; CUDA sessions are thread-safe "
            "and the resident session fits the device budget"
        ),
    ),
    embedding_compatibility=GEMMA_FP32_QUERY_FP32_V1,
    supported_platforms=("win32", "linux"),
    supported_machines=("AMD64", "X86_64"),
    gpu_requirement="nvidia",
)

PROFILES: dict[str, ExecutionProfile] = {
    p.profile_id: p for p in (CPU_PROFILE, DML_PROFILE, CUDA_PROFILE)
}
_PROFILE_BY_MODE = {p.mode: p for p in PROFILES.values()}
FLOOR_PROFILE = CPU_PROFILE
SUPPORTED_MODES = ("auto", "cpu", "dml", "cuda")


def get_profile(profile_id: str) -> ExecutionProfile | None:
    """A profile served by this release, or None."""
    return PROFILES.get(profile_id)


def profile_for_mode(mode: str) -> ExecutionProfile:
    """The current profile for an operator accelerator choice."""
    try:
        return _PROFILE_BY_MODE[mode]
    except KeyError:
        raise ValueError(f"unknown accelerator mode: {mode!r}") from None


def get_compatibility_contract(contract_id: str) -> EmbeddingCompatibilityContract | None:
    return COMPATIBILITY_CONTRACTS.get(contract_id)
