"""Fixed release registry of execution profiles.

Three profile families exist, one per accelerator mode: CPU everywhere,
DirectML, and the CUDA hybrid. Each family carries one SELECTABLE profile —
what automatic resolution and ``daecore update`` select for the mode — and
may carry a CANDIDATE profile (registered for the next model milestone,
selectable only once its bundle pin activates it) and a RETAINED profile
(the milestone before, recognised so recorded state and rollback journals
stay valid, never selected again). Registration is data, not detection:
hardware probing and provider lists never mint a profile, and there are no
dormant entries for unqualified futures (complete CUDA embedding, CPU
reranking, CoreML, WinML arrive only through a later release that
registers them with evidence).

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
# ``float32-le`` in the build contract); the classifier keys must equal the
# ``ClassifierRealization.key`` values the pinned bundle declares, and a new
# classifier graph mints new keys so a recorded role never names two graphs.
EMBED_INT8_CPU = "int8-cpu"
EMBED_INT8_DML = "int8-dml"
RERANK_CUDA_FP16 = "cuda-fp16"
RERANK_DML_FP32 = "dml-fp32"
CLASSIFY_FP32_CPU = "fp32-cpu"
CLASSIFY_FP32_DML = "fp32-dml"
CLASSIFY_GLICLASS_CPU = "gliclass-fp32-cpu"
CLASSIFY_GLICLASS_CUDA = "gliclass-fp32-cuda"
CLASSIFY_GLICLASS_DML = "gliclass-fp32-dml"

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
    bulk_classify_fallbacks: tuple[str, ...] = (),
    write_classify_provider: str = CPU_PROVIDER,
    write_classify_chain: tuple[str, ...] = (CPU_PROVIDER,),
    write_classify_realization: str = CLASSIFY_FP32_CPU,
    write_classify_fallbacks: tuple[str, ...] = (),
    write_classify_detail: str = "asynchronous write classification; CPU by thread-safety contract",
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


_RERANK_NOT_SERVED = RolePlacement(
    role=ModelRole.RERANKING,
    provider=None,
    provider_chain=(),
    realization=None,
    model_id=RERANKER_MODEL_ID,
    detail="no qualified CPU rerank realization; search serves fusion order",
)

_RERANK_DML = RolePlacement(
    role=ModelRole.RERANKING,
    provider=DML_PROVIDER,
    provider_chain=(DML_PROVIDER, CPU_PROVIDER),
    realization=RERANK_DML_FP32,
    model_id=RERANKER_MODEL_ID,
    detail="registered DirectML FP32 realization",
)

_RERANK_CUDA = RolePlacement(
    role=ModelRole.RERANKING,
    provider=CUDA_PROVIDER,
    provider_chain=(CUDA_PROVIDER, CPU_PROVIDER),
    realization=RERANK_CUDA_FP16,
    model_id=RERANKER_MODEL_ID,
    detail="registered CUDA FP16 realization; CPU shape/control allowance",
)

# --- The interim-classifier milestone (retained since C1) -------------------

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
        rerank=_RERANK_DML,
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
# on CUDA. Bulk classification stays on its qualified CPU realization under
# the interim classifier. A complete CUDA embedder arrives only as a
# separately qualified future registration.
CUDA_V1 = ExecutionProfile(
    profile_id="cuda-hybrid.v1",
    mode="cuda",
    label="CUDA hybrid",
    placements=_placements(
        corpus_provider=CPU_PROVIDER,
        corpus_chain=(CPU_PROVIDER,),
        corpus_realization=EMBED_INT8_CPU,
        rerank=_RERANK_CUDA,
        bulk_classify_provider=CPU_PROVIDER,
        bulk_classify_chain=(CPU_PROVIDER,),
        bulk_classify_realization=CLASSIFY_FP32_CPU,
    ),
    embedding_compatibility=GTE_INT8_QUERY_CPU_V1,
    supported_platforms=("win32", "linux"),
    supported_machines=("AMD64", "X86_64"),
    gpu_requirement="nvidia",
)

# --- The GLiClass bridge profiles ---------------------------------------------
#
# Each bridge keeps its predecessor's retrieval placements unchanged and
# replaces only the classifier: the qualified GLiClass graph on the fastest
# provider proved for it, with its fallback tier named as data. Every
# accelerated tier falls through to CPU alone: a DirectML tier under the
# CUDA profile would need a second ONNX Runtime distribution beside the CUDA
# one, doubling the accelerator install footprint, and it shares the
# physical GPU whose fault it would be covering. A fallthrough is a visible degradation to repair, never an
# accepted operating mode. Asynchronous writes run on CUDA under the CUDA
# bridge — CUDA sessions are thread-safe and the write role measured 20 ms
# per section against 331 ms on CPU — and stay on CPU under DirectML, whose
# worker serialises every caller.

CPU_C1 = ExecutionProfile(
    profile_id="cpu.c1",
    mode="cpu",
    label="CPU",
    placements=_placements(
        corpus_provider=CPU_PROVIDER,
        corpus_chain=(CPU_PROVIDER,),
        corpus_realization=EMBED_INT8_CPU,
        rerank=_RERANK_NOT_SERVED,
        bulk_classify_provider=CPU_PROVIDER,
        bulk_classify_chain=(CPU_PROVIDER,),
        bulk_classify_realization=CLASSIFY_GLICLASS_CPU,
        write_classify_realization=CLASSIFY_GLICLASS_CPU,
    ),
    embedding_compatibility=GTE_INT8_QUERY_CPU_V1,
    supported_platforms=(),
    supported_machines=(),
    gpu_requirement=None,
)

DML_C1 = ExecutionProfile(
    profile_id="dml.c1",
    mode="dml",
    label="DirectML",
    placements=_placements(
        corpus_provider=DML_PROVIDER,
        corpus_chain=(DML_PROVIDER, CPU_PROVIDER),
        corpus_realization=EMBED_INT8_DML,
        rerank=_RERANK_DML,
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
    embedding_compatibility=GTE_INT8_QUERY_CPU_V1,
    supported_platforms=("win32",),
    supported_machines=("AMD64",),
    gpu_requirement="dx12",
)

CUDA_C1 = ExecutionProfile(
    profile_id="cuda-hybrid.c1",
    mode="cuda",
    label="CUDA hybrid",
    placements=_placements(
        corpus_provider=CPU_PROVIDER,
        corpus_chain=(CPU_PROVIDER,),
        corpus_realization=EMBED_INT8_CPU,
        rerank=_RERANK_CUDA,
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
    embedding_compatibility=GTE_INT8_QUERY_CPU_V1,
    supported_platforms=("win32", "linux"),
    supported_machines=("AMD64", "X86_64"),
    gpu_requirement="nvidia",
)

# --- Registration state ------------------------------------------------------
#
# SELECTABLE_PROFILES is what resolution and update select. The bridges
# became selectable in the same change that pinned the GLiClass bundle, so
# a selectable profile never names a classifier realization the pinned
# bundle does not serve; the interim-classifier set is RETAINED — recognised
# for recorded state and rollback, never selected. No CANDIDATE profile is
# registered until a later model rollout registers its own.

SELECTABLE_PROFILES: dict[str, ExecutionProfile] = {
    CPU_C1.profile_id: CPU_C1,
    DML_C1.profile_id: DML_C1,
    CUDA_C1.profile_id: CUDA_C1,
}

CANDIDATE_PROFILES: dict[str, ExecutionProfile] = {}

RETAINED_PROFILES: dict[str, ExecutionProfile] = {
    CPU_V1.profile_id: CPU_V1,
    DML_V1.profile_id: DML_V1,
    CUDA_V1.profile_id: CUDA_V1,
}

# The existing name of the selectable set, kept for its consumers.
RELEASE_PROFILES = SELECTABLE_PROFILES

REGISTERED_PROFILES: dict[str, ExecutionProfile] = {
    **RETAINED_PROFILES,
    **SELECTABLE_PROFILES,
    **CANDIDATE_PROFILES,
}

_PROFILE_BY_MODE = {profile.mode: profile for profile in SELECTABLE_PROFILES.values()}

FLOOR_PROFILE = SELECTABLE_PROFILES["cpu.c1"]

SUPPORTED_MODES = ("auto", "cpu", "dml", "cuda")


def get_profile(profile_id: str) -> ExecutionProfile | None:
    """Any registered profile — selectable, candidate, or retained — by id."""
    return REGISTERED_PROFILES.get(profile_id)


def profile_for_mode(mode: str) -> ExecutionProfile:
    """The selectable profile of ``mode``."""
    try:
        return _PROFILE_BY_MODE[mode]
    except KeyError:
        raise ValueError(f"unknown accelerator mode: {mode!r}") from None


def registration_state(profile_id: str) -> str | None:
    """``selectable`` | ``candidate`` | ``retained``, or ``None`` when unregistered."""
    if profile_id in SELECTABLE_PROFILES:
        return "selectable"
    if profile_id in CANDIDATE_PROFILES:
        return "candidate"
    if profile_id in RETAINED_PROFILES:
        return "retained"
    return None


def is_selectable(profile_id: str) -> bool:
    return profile_id in SELECTABLE_PROFILES


def successor_for(profile: ExecutionProfile) -> ExecutionProfile:
    """The selectable profile a recorded non-selectable profile's mode now maps to."""
    return profile_for_mode(profile.mode)


def get_compatibility_contract(
    contract_id: str,
) -> EmbeddingCompatibilityContract | None:
    return COMPATIBILITY_CONTRACTS.get(contract_id)


__all__ = [
    "CANDIDATE_PROFILES",
    "CLASSIFIER_BUNDLE_ID",
    "CLASSIFY_FP32_CPU",
    "CLASSIFY_FP32_DML",
    "CLASSIFY_GLICLASS_CPU",
    "CLASSIFY_GLICLASS_CUDA",
    "CLASSIFY_GLICLASS_DML",
    "COMPATIBILITY_CONTRACTS",
    "CPU_C1",
    "CPU_V1",
    "CUDA_C1",
    "CUDA_V1",
    "DML_C1",
    "DML_V1",
    "EMBED_INT8_CPU",
    "EMBED_INT8_DML",
    "EMBED_MODEL_ID",
    "FLOOR_PROFILE",
    "GTE_INT8_QUERY_CPU_V1",
    "REGISTERED_PROFILES",
    "RELEASE_PROFILES",
    "RERANKER_MODEL_ID",
    "RERANK_CUDA_FP16",
    "RERANK_DML_FP32",
    "RETAINED_PROFILES",
    "SELECTABLE_PROFILES",
    "SUPPORTED_MODES",
    "get_compatibility_contract",
    "get_profile",
    "is_selectable",
    "profile_for_mode",
    "registration_state",
    "successor_for",
]
