"""Current production placements, one profile per accelerator mode.

Profile state keeps update metadata; previous releases keep their own
model registrations. This registry contains no historical or future models.
"""
from __future__ import annotations

from daecore.inference.profile.contracts import (
    EmbeddingCompatibilityContract,
    ExecutionProfile,
    ModelRole,
    RolePlacement,
)
from daecore.model_ids import EMBEDDER_MODEL_ID, RERANKER_MODEL_ID
from daecore.runtime_contracts import (
    CPU_PROVIDER,
    CUDA_PROVIDER,
    SUPPORTED_ACCELERATOR_MODES,
    WEBGPU_PROVIDER,
)

CLASSIFIER_BUNDLE_ID = "daecore/classifier"
CLASSIFY_GLICLASS_CPU = "gliclass-fp32-cpu"
CLASSIFY_GLICLASS_CUDA = "gliclass-fp32-cuda"
CLASSIFY_GLICLASS_VULKAN = "gliclass-fp32-vulkan"
CLASSIFY_GLICLASS_METAL = "gliclass-fp32-metal"
EMBED_GEMMA_FP32_CUDA = "fp32-cuda"
EMBED_GEMMA_FP32_CPU = "fp32-cpu"
EMBED_GEMMA_FP32_VULKAN = "fp32-vulkan"
EMBED_GEMMA_FP32_METAL = "fp32-metal"
RERANK_ETTIN_FP16_CUDA = "cuda-fp16"
RERANK_ETTIN_FP32_CPU = "cpu-fp32"
RERANK_ETTIN_FP32_VULKAN = "vulkan-fp32"
RERANK_ETTIN_FP32_METAL = "metal-fp32"

GEMMA_FP32_QUERY_FP32_V2 = EmbeddingCompatibilityContract(
    contract_id="embeddinggemma-300m-memory-ft-v2-fp32.query-fp32.v1",
    model_id=EMBEDDER_MODEL_ID,
    revision="6ca39f135a487199694dee9a11a5be944bfe8348",
    onnx_file="model.onnx",
    approved_corpus_realizations=(EMBED_GEMMA_FP32_CUDA, EMBED_GEMMA_FP32_CPU, EMBED_GEMMA_FP32_VULKAN),
    approved_query_realizations=(EMBED_GEMMA_FP32_CUDA, EMBED_GEMMA_FP32_CPU),
)


GEMMA_METAL_QUERY_CPU_V1 = EmbeddingCompatibilityContract(
    contract_id="embeddinggemma-300m-memory-ft-v2-metal.query-fp32.v1",
    model_id=GEMMA_FP32_QUERY_FP32_V2.model_id,
    revision=GEMMA_FP32_QUERY_FP32_V2.revision,
    onnx_file=GEMMA_FP32_QUERY_FP32_V2.onnx_file,
    approved_corpus_realizations=(EMBED_GEMMA_FP32_METAL,),
    approved_query_realizations=(EMBED_GEMMA_FP32_CPU,),
)

COMPATIBILITY_CONTRACTS = {
    contract.contract_id: contract
    for contract in (GEMMA_FP32_QUERY_FP32_V2, GEMMA_METAL_QUERY_CPU_V1)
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
    bulk_classify_fallbacks: tuple[str, ...] = (),
    corpus_detail: str = "bulk corpus and watched-file chunk embedding",
    query_provider: str = CPU_PROVIDER,
    query_chain: tuple[str, ...] = (CPU_PROVIDER,),
    query_realization: str = EMBED_GEMMA_FP32_CPU,
    query_detail: str = "single query vector; qualified CPU realization",
    query_fallbacks: tuple[str, ...] = (),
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
            fallback_realizations=query_fallbacks,
        ),
        rerank,
        RolePlacement(
            role=ModelRole.BULK_CLASSIFICATION,
            provider=bulk_classify_provider,
            provider_chain=bulk_classify_chain,
            realization=bulk_classify_realization,
            model_id=CLASSIFIER_BUNDLE_ID,
            detail="background facet labeling",
            fallback_realizations=bulk_classify_fallbacks,
        ),
    )


_RERANK_ETTIN_CUDA = RolePlacement(
    role=ModelRole.RERANKING,
    provider=CUDA_PROVIDER,
    provider_chain=(CUDA_PROVIDER, CPU_PROVIDER),
    realization=RERANK_ETTIN_FP16_CUDA,
    model_id=RERANKER_MODEL_ID,
    detail="Ettin CUDA FP16 realization; CPU shape/control allowance; the CPU realization while CUDA cannot serve",
    fallback_realizations=(RERANK_ETTIN_FP32_CPU,),
)

_RERANK_ETTIN_CPU = RolePlacement(
    role=ModelRole.RERANKING,
    provider=CPU_PROVIDER,
    provider_chain=(CPU_PROVIDER,),
    realization=RERANK_ETTIN_FP32_CPU,
    model_id=RERANKER_MODEL_ID,
    detail="Ettin CPU FP32 realization of the Vulkan graph and shared weights; whole head, four rows per batch",
)

_RERANK_ETTIN_VULKAN = RolePlacement(
    role=ModelRole.RERANKING,
    provider=WEBGPU_PROVIDER,
    provider_chain=(WEBGPU_PROVIDER, CPU_PROVIDER),
    realization=RERANK_ETTIN_FP32_VULKAN,
    model_id=RERANKER_MODEL_ID,
    detail="Ettin Vulkan FP32 realization; shared weights; CPU shape/control allowance; "
           "the CPU realization while Vulkan cannot serve",
    fallback_realizations=(RERANK_ETTIN_FP32_CPU,),
)

_GEMMA_QUERY_CPU_DETAIL = "single query vector; fp32 CPU realization, parity-qualified against CUDA and Vulkan"

CPU_PROFILE = ExecutionProfile(
    profile_id="cpu.r4",
    mode="cpu",
    label="CPU",
    placements=_placements(
        corpus_provider=CPU_PROVIDER,
        corpus_chain=(CPU_PROVIDER,),
        corpus_realization=EMBED_GEMMA_FP32_CPU,
        query_realization=EMBED_GEMMA_FP32_CPU,
        query_detail=_GEMMA_QUERY_CPU_DETAIL,
        rerank=_RERANK_ETTIN_CPU,
        bulk_classify_provider=CPU_PROVIDER,
        bulk_classify_chain=(CPU_PROVIDER,),
        bulk_classify_realization=CLASSIFY_GLICLASS_CPU,
    ),
    embedding_compatibility=GEMMA_FP32_QUERY_FP32_V2,
    supported_platforms=(),
    supported_machines=(),
    gpu_requirement=None,
)

VULKAN_PROFILE = ExecutionProfile(
    profile_id="vulkan.r1",
    mode="vulkan",
    label="Vulkan",
    placements=_placements(
        corpus_provider=WEBGPU_PROVIDER,
        corpus_chain=(WEBGPU_PROVIDER, CPU_PROVIDER),
        corpus_realization=EMBED_GEMMA_FP32_VULKAN,
        query_realization=EMBED_GEMMA_FP32_CPU,
        query_detail=_GEMMA_QUERY_CPU_DETAIL,
        rerank=_RERANK_ETTIN_VULKAN,
        bulk_classify_provider=WEBGPU_PROVIDER,
        bulk_classify_chain=(WEBGPU_PROVIDER, CPU_PROVIDER),
        bulk_classify_realization=CLASSIFY_GLICLASS_VULKAN,
        bulk_classify_fallbacks=(CLASSIFY_GLICLASS_CPU,),
    ),
    embedding_compatibility=GEMMA_FP32_QUERY_FP32_V2,
    supported_platforms=("win32", "linux"),
    supported_machines=("AMD64", "X86_64"),
    gpu_requirement="vulkan",
)

CUDA_PROFILE = ExecutionProfile(
    profile_id="cuda-hybrid.r3",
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
        query_detail="single query vector; the fp32 CUDA realization the corpus shares; "
                     "the approved fp32 CPU realization while CUDA cannot serve",
        query_fallbacks=(EMBED_GEMMA_FP32_CPU,),
        rerank=_RERANK_ETTIN_CUDA,
        bulk_classify_provider=CUDA_PROVIDER,
        bulk_classify_chain=(CUDA_PROVIDER, CPU_PROVIDER),
        bulk_classify_realization=CLASSIFY_GLICLASS_CUDA,
        bulk_classify_fallbacks=(CLASSIFY_GLICLASS_CPU,),
    ),
    embedding_compatibility=GEMMA_FP32_QUERY_FP32_V2,
    supported_platforms=("win32", "linux"),
    supported_machines=("AMD64", "X86_64"),
    gpu_requirement="nvidia",
)

METAL_PROFILE = ExecutionProfile(
    profile_id="metal.r1",
    mode="metal",
    label="Metal",
    placements=_placements(
        corpus_provider=WEBGPU_PROVIDER,
        corpus_chain=(WEBGPU_PROVIDER, CPU_PROVIDER),
        corpus_realization=EMBED_GEMMA_FP32_METAL,
        query_realization=EMBED_GEMMA_FP32_CPU,
        query_detail="single query vector; fp32 CPU realization paired with Metal corpus vectors",
        rerank=RolePlacement(
            role=ModelRole.RERANKING,
            provider=WEBGPU_PROVIDER,
            provider_chain=(WEBGPU_PROVIDER, CPU_PROVIDER),
            realization=RERANK_ETTIN_FP32_METAL,
            model_id=RERANKER_MODEL_ID,
            detail="Ettin Metal FP32 realization; shared graph and weights; CPU shape/control allowance; "
                   "the CPU realization while Metal cannot serve",
            fallback_realizations=(RERANK_ETTIN_FP32_CPU,),
        ),
        bulk_classify_provider=WEBGPU_PROVIDER,
        bulk_classify_chain=(WEBGPU_PROVIDER, CPU_PROVIDER),
        bulk_classify_realization=CLASSIFY_GLICLASS_METAL,
        bulk_classify_fallbacks=(CLASSIFY_GLICLASS_CPU,),
    ),
    embedding_compatibility=GEMMA_METAL_QUERY_CPU_V1,
    supported_platforms=("darwin",),
    supported_machines=("ARM64", "AARCH64"),
    gpu_requirement="apple",
)

PROFILES: dict[str, ExecutionProfile] = {
    p.profile_id: p for p in (CPU_PROFILE, VULKAN_PROFILE, CUDA_PROFILE, METAL_PROFILE)
}
_PROFILE_BY_MODE = {p.mode: p for p in PROFILES.values()}
FLOOR_PROFILE = CPU_PROFILE
SUPPORTED_MODES = SUPPORTED_ACCELERATOR_MODES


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
