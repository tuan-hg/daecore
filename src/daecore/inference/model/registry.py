"""Register and stage the release-pinned ONNX embedder for FastEmbed.

The registry owns the graph, tokenizer, input prefixes, and qualified
providers. Unknown model ids never fall through to an ambient download.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import cache
from importlib import metadata
from pathlib import Path

from daecore.inference.batch_geometry import RealizationGeometry
from daecore.inference.model.assets import (
    ArtifactFile,
    ManagedBundle,
    ModelStageBusy,
    bundle_ready,
    stage_managed_bundle,
)
from daecore.inference.sequence_budget import (
    content_tokenizer_fingerprint,
)
from daecore.model_ids import EMBEDDER_MODEL_ID, EMBEDDING_DIMENSION

# Increment when dense-vector production semantics change independently of
# model or tokenizer artifact bytes, such as pooling or normalization.
EMBEDDING_CONTRACT_VERSION = 1


@dataclass(frozen=True)
class EmbedModelSpec:
    """What fastembed needs to register + serve a custom ONNX encoder, plus the
    query prefix the searcher must apply (empty for prefix-free models)."""

    model_id: str
    dim: int
    hf_repo: str
    onnx_file: str
    revision: str
    content_tokenizer_sha256: str
    artifacts: tuple[ArtifactFile, ...]
    pooling: str = "CLS"  # 'CLS' | 'MEAN' | 'DISABLED'
    normalize: bool = True
    # Conservative default for BERT-family encoders with 512-position
    # embeddings. A larger budget requires an explicit compatible spec.
    max_seq_len: int = 512
    query_prefix: str = ""
    document_prefix: str = ""
    query_max_seq_len: int | None = None
    license: str = ""
    # Execution providers this exact ONNX realization must never be served
    # on. The registered graph is the serving contract, and a provider that
    # cannot execute its operators natively partitions the graph instead of
    # refusing it — ONNX Runtime silently splits execution across CPU and
    # the accelerator with a boundary copy per split. The provider selectors
    # cannot know this (they see hardware, not the graph), so the spec that
    # pins the graph also pins its provider exclusions.
    unsupported_providers: tuple[str, ...] = ()
    batch_geometry: tuple[tuple[str, RealizationGeometry], ...] = ()

    def __post_init__(self) -> None:
        providers = [provider for provider, _ in self.batch_geometry]
        if len(providers) != len(set(providers)):
            raise ValueError('embedding providers must have one batch geometry each')
        if any(geometry.max_tokens != self.max_seq_len for _, geometry in self.batch_geometry):
            raise ValueError('embedding batch geometry must match the passage token limit')
        if not isinstance(self.query_prefix, str) or not isinstance(self.document_prefix, str):
            raise ValueError("embedding prefixes must be strings")
        if self.query_max_seq_len is not None and (
            isinstance(self.query_max_seq_len, bool)
            or not isinstance(self.query_max_seq_len, int)
            or not 1 <= self.query_max_seq_len <= self.max_seq_len
        ):
            raise ValueError("query token budget must fit the model sequence limit")


EMBED_MODEL_SPECS: dict[str, EmbedModelSpec] = {
    EMBEDDER_MODEL_ID: EmbedModelSpec(
        model_id=EMBEDDER_MODEL_ID,
        dim=EMBEDDING_DIMENSION,
        hf_repo="Daecore/embeddinggemma-300m-memory-ft-v2",
        onnx_file="model.onnx",
        revision="6ca39f135a487199694dee9a11a5be944bfe8348",
        content_tokenizer_sha256="fd0ed01e5ece1180b4ab14645493e7df6b18906717ace3075fafa53b35928b76",
        artifacts=(
            ArtifactFile(
                'model.onnx', 'model.onnx',
                '04eb85c8ab0991122030856f246f4f9cb922a7c61c3045b8978a32df5d1cb4d3', 4392411,
            ),
            ArtifactFile(
                'model.onnx.data', 'model.onnx.data',
                '56af931663f87a32abce8dd213bc87e595c1aafb12668b60408bf005cace2247', 1230372864,
            ),
            ArtifactFile(
                'config.json', 'config.json',
                'ca1f955552087e2025d4cd2781efc3683fdd9d7f2b1b93cd67bb04eb95adfaf0', 1515,
            ),
            ArtifactFile(
                'serving.json', 'serving.json',
                '17cf2e92caa17ad8fdd3ff37b24afe148c8bea2ecd4724e084565387ae7cd668', 804,
            ),
            ArtifactFile(
                'tokenizer.json', 'tokenizer.json',
                '216e2a79606fe879c9f17c529c71cd241338407fd5646b595ffd3c4b9ea1d503', 33385262,
            ),
            ArtifactFile(
                'tokenizer_config.json', 'tokenizer_config.json',
                '5cf4fdd1d8d40f8107f3fb5e3e92449c039c835d9c32e578443347a2183bc338', 861682,
            ),
            ArtifactFile(
                'special_tokens_map.json', 'special_tokens_map.json',
                '2f7b0adf4fb469770bb1490e3e35df87b1dc578246c5e7e6fc76ecf33213a397', 662,
            ),
            ArtifactFile(
                'added_tokens.json', 'added_tokens.json',
                '50b2f405ba56a26d4913fd772089992252d7f942123cc0a034d96424221ba946', 35,
            ),
            ArtifactFile(
                'vulkan-derivation.json', 'vulkan-derivation.json',
                '3a8bd536fa3c6bf70bea7c70d3b452e3911ca1f6032ff5a1aa2bc0c1d9056fac', 767,
            ),
        ),
        pooling="DISABLED",
        normalize=False,
        max_seq_len=1024,
        query_max_seq_len=128,
        query_prefix="task: search result | query: ",
        document_prefix="title: none | text: ",
        license="gemma",
        batch_geometry=(
            ("CPUExecutionProvider", RealizationGeometry(
                max_tokens=1024, floor_rows=1, max_rows=4,
                session_bytes=1280 << 20, bytes_per_row_token=256 << 10,
                reference_ms_per_row=1100,
            )),
            ("CUDAExecutionProvider", RealizationGeometry(
                max_tokens=1024, floor_rows=1, max_rows=32,
                session_bytes=1536 << 20, bytes_per_row_token=256 << 10,
                reference_ms_per_row=60,
            )),
            ("WebGpuExecutionProvider", RealizationGeometry(
                max_tokens=1024, floor_rows=1, max_rows=8,
                session_bytes=1536 << 20, bytes_per_row_token=512 << 10,
                reference_ms_per_row=100,
            )),
        ),
    ),
}


class ModelStagingInProgress(RuntimeError):
    """Another stager holds the bundle lock and this caller refused to wait.

    Not a staging failure: the download is proceeding normally somewhere else.
    Callers on a deadline (an MCP tool, the server's model getter) raise this
    instead of parking for the length of a first-run download, so the wait
    surfaces as a fast retryable refusal rather than a blown tool deadline."""


def embed_bundle(model_id: str) -> ManagedBundle | None:
    """The managed-bundle identity for a registered embedder, else ``None``."""
    spec = get_embed_spec(model_id)
    if spec is None:
        return None
    return ManagedBundle(
        bundle=spec.model_id.replace("/", "--"),
        hf_repo=spec.hf_repo,
        revision=spec.revision,
        artifacts=spec.artifacts,
    )


def get_embed_spec(model_id: str) -> EmbedModelSpec | None:
    return EMBED_MODEL_SPECS.get(model_id)


def staged_embed_onnx_path(model_id: str) -> Path | None:
    """Return the verified staged graph for assurance without downloading it."""
    spec = get_embed_spec(model_id)
    bundle = embed_bundle(model_id)
    if spec is None or bundle is None or not bundle_ready(bundle):
        return None
    path = bundle.dir() / spec.onnx_file
    return path if path.is_file() else None




def filter_embed_providers(model_id: str, providers) -> list[str]:
    """Remove providers the registered spec for ``model_id`` excludes.

    Pure data policy — no I/O and no operator messaging (callers own the
    demotion notice). An unknown id has no exclusions here, but the release
    model validator refuses it before construction. Filtering can
    never return an empty list: CPU is every graph's floor realization.
    """
    resolved = list(providers)
    spec = get_embed_spec(model_id)
    unsupported = set(spec.unsupported_providers) if spec is not None else set()
    if not unsupported:
        return resolved
    filtered = [p for p in resolved if p not in unsupported]
    return filtered or ["CPUExecutionProvider"]


def embed_model_fingerprint(model_id: str) -> str:
    """Stable semantic identity for one configured embedding model.

    The release model binds the pinned artifact revision, tokenizer, pooling,
    normalization, and sequence geometry. The id-only fallback remains for
    synthetic evaluation identities; it grants no production model access.
    """
    spec = get_embed_spec(model_id)
    payload: dict[str, object] = {
        "schema": "daecore.embed-model.v1",
        "model_id": model_id,
    }
    if spec is not None:
        payload["registered_spec"] = {
            "content_tokenizer_sha256": spec.content_tokenizer_sha256,
            "dim": spec.dim,
            "hf_repo": spec.hf_repo,
            "max_seq_len": spec.max_seq_len,
            "normalize": spec.normalize,
            "onnx_file": spec.onnx_file,
            "pooling": spec.pooling,
            "query_prefix": spec.query_prefix,
            "revision": spec.revision,
        }
        # Preserve the unchanged incumbent's identity. New role semantics are
        # part of the fingerprint as soon as a model declares them.
        if spec.document_prefix:
            payload["registered_spec"]["document_prefix"] = spec.document_prefix
        if spec.query_max_seq_len is not None:
            payload["registered_spec"]["query_max_seq_len"] = spec.query_max_seq_len
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@cache
def _admission_runtime_identity() -> str:
    """Hash inference-library versions that can change admission vectors."""

    versions: dict[str, str] = {}
    for distribution in ("fastembed", "tokenizers"):
        try:
            versions[distribution] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            continue
    try:
        import onnxruntime
    except ImportError:
        pass
    else:
        # Bind the implementation that Python actually imported. Stale
        # metadata for an inactive DirectML/CUDA distribution must not evict a
        # CPU-only admission cache.
        versions["onnxruntime"] = str(onnxruntime.__version__)
    material = {
        "schema": "daecore.admission-runtime.v1",
        "distributions": versions,
    }
    encoded = json.dumps(
        material,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def admission_embedder_fingerprint(
    model_id: str,
) -> str:
    """Identity of the deterministic file-admission embedding realization.

    Admission thresholds are provider-sensitive. The production admission
    path therefore binds its CPU-only realization separately from the model's
    provider-neutral dense-index identity.
    """

    from daecore.admission.prototypes import ADMISSION_SAMPLE_MAX_TOKENS
    from daecore.inference.admission_teacher import (
        ADMISSION_TEACHER_BATCH_SIZE,
        ADMISSION_TEACHER_GEOMETRY,
    )
    from daecore.inference.providers import admission_intra_op_threads

    return (
        f"{embed_model_fingerprint(model_id)}"
        "|admission-provider=CPUExecutionProvider"
        f"|admission-max-tokens={ADMISSION_SAMPLE_MAX_TOKENS}"
        f"|admission-compaction={ADMISSION_TEACHER_GEOMETRY}"
        f"|admission-batch-size={ADMISSION_TEACHER_BATCH_SIZE}"
        f"|admission-runtime={_admission_runtime_identity()}"
        f"|admission-intra-op-threads={admission_intra_op_threads()}"
    )


def _stage_model(spec: EmbedModelSpec, *, wait: bool = True) -> Path:
    """Deliver the spec's registered artifacts through the shared managed
    layer, verifying the tokenizer before publication.
    Idempotent, resumable, and concurrency-safe across threads AND processes.

    ``wait=False`` refuses to queue behind a stage already running: it raises
    :class:`ModelStagingInProgress` instead. Only the WAITER changes — the
    stager holding the lock still runs the full idempotent, sentinel-last
    stage."""
    bundle = ManagedBundle(
        bundle=spec.model_id.replace("/", "--"),
        hf_repo=spec.hf_repo,
        revision=spec.revision,
        artifacts=spec.artifacts,
    )

    def _verify_tokenizer(dest: Path) -> None:
        if content_tokenizer_fingerprint(dest / "tokenizer.json") != spec.content_tokenizer_sha256:
            raise RuntimeError(
                f"staging {spec.model_id}: content tokenizer does not match "
                "the registered model identity"
            )

    try:
        return stage_managed_bundle(
            bundle,
            wait=wait,
            verify_extra=_verify_tokenizer,
            label=spec.model_id,
        )
    except ModelStageBusy as exc:
        # The underlying message is load-bearing: the wait=True timeout names
        # the lock file and the stalled-holder/no-byte-range-locks diagnosis,
        # which must reach the operator, not only ``__cause__``.
        raise ModelStagingInProgress(f"{spec.model_id}: {exc}") from exc


def _register_custom(spec: EmbedModelSpec) -> None:
    """Idempotent ``add_custom_model`` — fastembed raises if a model id is
    registered twice, so register only when not already known."""
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    if any(spec.model_id == m["model"] for m in TextEmbedding.list_supported_models()):
        return
    pooling = {
        "CLS": PoolingType.CLS,
        "MEAN": PoolingType.MEAN,
        "DISABLED": PoolingType.DISABLED,
    }[spec.pooling]
    TextEmbedding.add_custom_model(
        model=spec.model_id,
        pooling=pooling,
        normalization=spec.normalize,
        sources=ModelSource(hf=spec.hf_repo),
        dim=spec.dim,
        model_file=spec.onnx_file,
        license=spec.license,
    )


def register_embed_model(model_id: str, *, wait: bool = True) -> str:
    """Register and stage the release-fixed embedder for fastembed.

    ``wait=False`` raises :class:`ModelStagingInProgress` rather than queueing
    behind a stage another thread is already running — for callers under a
    deadline, where reporting "staging" beats blocking past it. Build paths
    keep the default: they exist to produce the bundle and must wait for it.
    """
    spec = get_embed_spec(model_id)
    if spec is None:
        raise ValueError(f"embedder model {model_id!r} is not registered by this Daecore release")
    _register_custom(spec)
    staged = _stage_model(spec, wait=wait)
    bundle = embed_bundle(model_id)
    if bundle is None:  # pragma: no cover - the spec lookup above proved it
        raise RuntimeError(f"registered embedder has no managed bundle: {model_id}")
    # Claim only after `_stage_model` has released the stage lock. The cache
    # collector takes cache -> stage, so publishing from inside staging would
    # invert the lock order.
    from daecore.inference.model.cache import record_runtime_bundle

    record_runtime_bundle(bundle, wait=wait)
    return str(staged)


def open_registered_embed_model(model_id: str) -> str:
    """Register an already-published embedder without staging or ownership writes.

    Serving subprocesses use this after the parent has resolved the exact
    managed path. A missing or incomplete bundle is refused; this function
    never downloads, repairs, publishes, or records cache ownership.
    """
    spec = get_embed_spec(model_id)
    bundle = embed_bundle(model_id)
    if spec is None or bundle is None:
        raise ValueError(f"embedder model {model_id!r} is not registered by this Daecore release")
    if not bundle_ready(bundle):
        raise FileNotFoundError(
            f"registered embedder bundle is missing or incomplete: {bundle.dir()}"
        )
    _register_custom(spec)
    return str(bundle.dir())
