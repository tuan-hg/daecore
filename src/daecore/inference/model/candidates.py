"""Candidate model registrations for the next retrieval milestone.

The published dense retriever and cross-encoder reranker are registered here
as pins and identities: the public repository, immutable revision, and
artifact manifest each was published at, the graph inside the bundle, the one
provider-bound realization qualified for it, the embedding-compatibility
contract the milestone approves, and the ranking-profile identity it
activates as one transaction. Serving-contract facts (prefixes, token
budgets, batch shape) stay in the tracked model registry records until the
retrieval structural cut registers the consumers that read them.

Nothing here is selectable. The serving registries, the release model
policy, the registered compatibility contracts, and every registered
execution profile stay unaware of these entries, so no configuration,
resolution, update, or serving path can reach a candidate. Candidate
preparation stages them through the shared managed-bundle layer into bundle
directories of their own, beside the serving models.
"""
from __future__ import annotations

from dataclasses import dataclass

from daecore.inference.model.assets import ArtifactFile, ManagedBundle
from daecore.inference.model.registry import EmbedModelSpec
from daecore.inference.profile.contracts import (
    CPU_PROVIDER,
    CUDA_PROVIDER,
    EmbeddingCompatibilityContract,
)


@dataclass(frozen=True)
class CandidateModel:
    """A published model the milestone activates: identity, pin, and qualified realization.

    ``model_id`` is the identity configuration will name once the milestone
    activates it; ``realization`` is the key its execution profile binds, in
    the role's existing convention (precision-provider for embedders,
    provider-precision for rerankers) and scoped by ``model_id`` as every
    placement is. ``graph`` names the ONNX file inside the bundle; its
    parameters live in the external-data file beside it, so both are
    registered artifacts.
    """

    model_id: str
    bundle: ManagedBundle
    graph: str
    provider: str
    realization: str

    def __post_init__(self) -> None:
        registered = {artifact.local_path for artifact in self.bundle.artifacts}
        if not {self.graph, f"{self.graph}.data"} <= registered:
            raise ValueError(
                f"{self.model_id}: the graph and its external data must be "
                "registered artifacts of the bundle"
            )

    @property
    def provider_chain(self) -> tuple[str, ...]:
        """The chain a session is built with: the qualified provider, then CPU
        for the shape and control nodes the placement proof allows there."""
        return (self.provider, CPU_PROVIDER)


# Published 2026-09-07 at immutable revisions and verified anonymously from an
# isolated hub home; every artifact carries the byte count and sha256 of the
# publication manifest, and a bundle that does not reproduce them is never
# staged.
EMBED_GEMMA_FP32_CUDA = "fp32-cuda"
RERANK_ETTIN_FP16_CUDA = "cuda-fp16"

CANDIDATE_DENSE_RETRIEVER = CandidateModel(
    model_id="daecore/embeddinggemma-300m-memory-ft-v1",
    bundle=ManagedBundle(
        bundle="embeddinggemma-300m-memory-ft-v1",
        hf_repo="Daecore/embeddinggemma-300m-memory-ft-v1",
        revision="6d8d8574a1e99dd2ec3e39ee156b41d75dd243b0",
        artifacts=(
            ArtifactFile(
                "model.onnx", "model.onnx",
                "762a731f7de165618d4711c2b33833ed6e8f37dc5c0072541855f2c475f2c11e",
                4_392_186,
            ),
            ArtifactFile(
                "model.onnx.data", "model.onnx.data",
                "4b85e2e4939fed463e7e80ca06cb6da1aaf6a7e7650eda0cf403b765e5825601",
                1_230_372_864,
            ),
            ArtifactFile(
                "config.json", "config.json",
                "2e7a9b20dbb222f797fecfe0ff9309e94d00003202b0432d8a5f98b678e6e964",
                1_484,
            ),
            ArtifactFile(
                "serving.json", "serving.json",
                "8d90eb8497a8eb443496b34fc65a9778968389b685616231f7f71a8f666e2367",
                768,
            ),
            ArtifactFile(
                "tokenizer.json", "tokenizer.json",
                "216e2a79606fe879c9f17c529c71cd241338407fd5646b595ffd3c4b9ea1d503",
                33_385_262,
            ),
            ArtifactFile(
                "tokenizer_config.json", "tokenizer_config.json",
                "5cf4fdd1d8d40f8107f3fb5e3e92449c039c835d9c32e578443347a2183bc338",
                861_682,
            ),
            ArtifactFile(
                "special_tokens_map.json", "special_tokens_map.json",
                "2f7b0adf4fb469770bb1490e3e35df87b1dc578246c5e7e6fc76ecf33213a397",
                662,
            ),
            ArtifactFile(
                "added_tokens.json", "added_tokens.json",
                "50b2f405ba56a26d4913fd772089992252d7f942123cc0a034d96424221ba946",
                35,
            ),
        ),
    ),
    graph="model.onnx",
    provider=CUDA_PROVIDER,
    realization=EMBED_GEMMA_FP32_CUDA,
)

CANDIDATE_RERANKER = CandidateModel(
    model_id="daecore/ettin-150m-memory-reranker-ft-v1",
    bundle=ManagedBundle(
        bundle="ettin-150m-memory-reranker-ft-v1",
        hf_repo="Daecore/ettin-150m-memory-reranker-ft-v1",
        revision="bc82ea21969c97d7b84dce96bc26e1bdb915f200",
        artifacts=(
            ArtifactFile(
                "model.onnx", "model.onnx",
                "7df4a3b3cd89d216c016abd7d169f0fd215e9f79c06a2ffed57bac1abf556073",
                2_231_565,
            ),
            ArtifactFile(
                "model.onnx.data", "model.onnx.data",
                "78ddab681c2f506d62bbcd475fec5c10c62d867ed60d97a0170828efaff5bdde",
                299_270_144,
            ),
            ArtifactFile(
                "config.json", "config.json",
                "a897acffc99f97238bb5bc0e1bccd6b7fe8fdfebe1450d4db3a9ab026cce6795",
                2_020,
            ),
            ArtifactFile(
                "serving.json", "serving.json",
                "381c2fba69bd65cd1e90eac10b4048f1bcaac35f77bac358709194e05432f742",
                704,
            ),
            ArtifactFile(
                "tokenizer.json", "tokenizer.json",
                "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
                3_583_228,
            ),
            ArtifactFile(
                "tokenizer_config.json", "tokenizer_config.json",
                "49f7e9eb9f8224fb11a34784684bfff2dd896f5f7941be3b56f5be54b194685d",
                488,
            ),
        ),
    ),
    graph="model.onnx",
    provider=CUDA_PROVIDER,
    realization=RERANK_ETTIN_FP16_CUDA,
)

CANDIDATE_DENSE_EMBED_SPEC = EmbedModelSpec(
    model_id=CANDIDATE_DENSE_RETRIEVER.model_id,
    dim=768,
    hf_repo=CANDIDATE_DENSE_RETRIEVER.bundle.hf_repo,
    onnx_file=CANDIDATE_DENSE_RETRIEVER.graph,
    revision=CANDIDATE_DENSE_RETRIEVER.bundle.revision,
    content_tokenizer_sha256='fd0ed01e5ece1180b4ab14645493e7df6b18906717ace3075fafa53b35928b76',
    artifacts=CANDIDATE_DENSE_RETRIEVER.bundle.artifacts,
    pooling='DISABLED',
    normalize=False,
    max_seq_len=1024,
    query_max_seq_len=128,
    query_prefix='task: search result | query: ',
    document_prefix='title: none | text: ',
    license='gemma',
    unsupported_providers=('DmlExecutionProvider',),
)

CANDIDATES: tuple[CandidateModel, ...] = (CANDIDATE_DENSE_RETRIEVER, CANDIDATE_RERANKER)

# The one pairing the milestone may approve: corpus and query vectors from the
# same fp32 graph on CUDA, the only realization qualified for it. A CPU query
# realization is unqualified until measured, so the contract does not name one.
CANDIDATE_EMBEDDING_COMPATIBILITY = EmbeddingCompatibilityContract(
    contract_id="embeddinggemma-300m-memory-ft-v1-fp32.query-cuda.v1",
    model_id=CANDIDATE_DENSE_RETRIEVER.model_id,
    revision=CANDIDATE_DENSE_RETRIEVER.bundle.revision,
    onnx_file=CANDIDATE_DENSE_RETRIEVER.graph,
    approved_corpus_realizations=(EMBED_GEMMA_FP32_CUDA,),
    approved_query_realization=EMBED_GEMMA_FP32_CUDA,
)

# The ranking profile the milestone activates with these models: the tracked
# bundle manifest's fused BM25-plus-dense first stage and fixed top-50 reranker.
CANDIDATE_RANKING_PROFILE = "memory-retrieval-bundle-v1"


__all__ = [
    "CANDIDATES",
    "CANDIDATE_DENSE_RETRIEVER",
    "CANDIDATE_EMBEDDING_COMPATIBILITY",
    "CANDIDATE_RANKING_PROFILE",
    "CANDIDATE_RERANKER",
    "EMBED_GEMMA_FP32_CUDA",
    "RERANK_ETTIN_FP16_CUDA",
    "CandidateModel",
]
