"""Production embedder registry — register and stage non-native ONNX encoders.

fastembed serves its own native models by id, but daecore's default embedder is
a standard ONNX encoder that fastembed does not ship in its registry
(`gte-modernbert-base`). Such a model needs two things before
`TextEmbedding(id)` can load it:

  1. Registration via ``add_custom_model`` (pooling / normalization / ONNX file
     / HF source) so fastembed knows how to build it.
  2. A local copy whose tokenizer carries a *finite* truncation length.
     ModernBERT ships ``model_max_length`` = HF's "very large integer" sentinel
     (~1e30) and no ``max_length`` key; fastembed feeds that straight into the
     Rust tokenizer's ``enable_truncation`` and it overflows. fastembed exposes
     no length override, so the files are staged to a local directory with the
     sentinel clamped, and loaded via ``specific_model_path``.

The production registry contains exactly the release-fixed Daecore embedder.
Candidate-model evaluation uses its own harnesses; the runtime never falls
through from an unknown id to an ambient fastembed download.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import cache
from importlib import metadata
from pathlib import Path

from daecore.inference.model.assets import (
    ArtifactFile,
    ManagedBundle,
    ModelStageBusy,
    bundle_ready,
    stage_managed_bundle,
)
from daecore.inference.sequence_budget import (
    DENSE_SEQUENCE_BUDGET,
    MODERNBERT_CONTENT_TOKENIZER_SHA256,
    content_tokenizer_fingerprint,
)

# The registered int8 graph changes sample vectors with batch cardinality and
# neighbours, even when sequence lengths match. Admission is a hard per-file
# decision boundary, so the teacher runs one sample per forward pass.
ADMISSION_CPU_BATCH_CAP = 1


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

    def __post_init__(self) -> None:
        if not isinstance(self.query_prefix, str) or not isinstance(self.document_prefix, str):
            raise ValueError('embedding prefixes must be strings')
        if (self.query_max_seq_len is not None and
                (isinstance(self.query_max_seq_len, bool) or not isinstance(self.query_max_seq_len, int)
                 or not 1 <= self.query_max_seq_len <= self.max_seq_len)):
            raise ValueError('query token budget must fit the model sequence limit')


# The installed identity pinned for tokenizer_config.json below is the digest
# of `_clamp_tokenizer_max_length`'s output with model_max_length clamped to
# THIS value. `max_seq_len` (= DENSE_SEQUENCE_BUDGET) feeds that clamp at
# staging time and the result is verified against the pinned identity, so a
# budget change without a recomputed pin would make the default embedder
# unstageable for every user with a hard verification error. A drift-guard
# test ties the three values together; to change the budget, re-download the
# pinned revision's tokenizer_config.json, re-clamp, re-hash, and update
# installed_sha256/installed_bytes together with this constant.
_PINNED_TOKENIZER_CLAMP = 1024

# The one ONNX encoder the production runtime serves. Dim here MUST match
# ``storage._DIM_BY_MODEL_PREFIX`` (drift-guarded by tests).
EMBED_MODEL_SPECS: dict[str, EmbedModelSpec] = {
    # Universal default embedder: ModernBERT CLS encoder, prefix-free, 768-dim.
    # int8 keeps the per-user first-run download ~150 MB (vs ~596 MB fp32);
    # the int8↔fp32 retrieval parity is gated before shipping.
    "Alibaba-NLP/gte-modernbert-base": EmbedModelSpec(
        model_id="Alibaba-NLP/gte-modernbert-base",
        dim=768,
        hf_repo="Alibaba-NLP/gte-modernbert-base",
        onnx_file="onnx/model_int8.onnx",
        revision="e7f32e3c00f91d699e8c43b53106206bcc72bb22",
        content_tokenizer_sha256=MODERNBERT_CONTENT_TOKENIZER_SHA256,
        artifacts=(
            ArtifactFile(
                "onnx/model_int8.onnx", "onnx/model_int8.onnx",
                "bae96b276d342bf86eeee07c1bdbc0c75bb82bf4033941aab7fabc1e33ee3b44",
                150_218_016,
            ),
            ArtifactFile(
                "config.json", "config.json",
                "8ba54dc3d35d7194f5178a4194b649f146753e02dabd22bdca5c5cbac15069ed",
                1_184,
            ),
            ArtifactFile(
                "tokenizer.json", "tokenizer.json",
                "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
                3_583_228,
            ),
            # Daecore clamps the upstream overflow sentinel before serving, so
            # this artifact carries BOTH identities: the bytes the pinned
            # revision serves and the exact clamped bytes the bundle keeps.
            ArtifactFile(
                "tokenizer_config.json", "tokenizer_config.json",
                "9654072f7c873161814043cf08cb5ed72f71d0b935abcd4e267935cb34352c21",
                20_867,
                installed_sha256=(
                    "ea3d6eea76b4b90fe5b93da8843b4459681d41509b0e07a45e8cc34c4069d2ff"
                ),
                installed_bytes=15_463,
            ),
            ArtifactFile(
                "special_tokens_map.json", "special_tokens_map.json",
                "ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049",
                694,
            ),
        ),
        pooling="CLS",
        normalize=True,
        # EXPLICIT opt-in (never the dataclass default -- see
        # EmbedModelSpec.max_seq_len): ModernBERT's rotary position
        # embeddings generalize past 512, so this is the one spec allowed
        # to use the larger dense-passage budget. The registered reranker
        # independently bounds the query while preserving this same passage
        # envelope.
        max_seq_len=DENSE_SEQUENCE_BUDGET,
        query_prefix="",
        license="Apache-2.0",
        # The int8 QDQ operators have no CUDA kernels: ONNX Runtime
        # partitions this graph into hundreds of CPU<->GPU fragments (264
        # Memcpy nodes observed), most compute lands on the CPU anyway, and
        # one full-batch boundary tensor can exhaust the CUDA arena outright
        # (an unrecoverable build failure on 8 GB cards). CPU and DirectML
        # are the measured serving realizations for this file.
        unsupported_providers=("CUDAExecutionProvider",),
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
    """The staged registered graph for ``model_id`` when present on disk.

    Read-only: never stages or downloads. Returns the spec's ``onnx_file``
    inside the verified staged bundle, or ``None`` when there is no spec or
    the bundle has not passed staging verification (unverified bytes are not
    trustworthy enough to probe against).
    """
    spec = get_embed_spec(model_id)
    bundle = embed_bundle(model_id)
    if spec is None or bundle is None:
        return None
    if not bundle_ready(bundle):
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

    return (
        f"{embed_model_fingerprint(model_id)}"
        "|admission-provider=CPUExecutionProvider"
        f"|admission-max-tokens={ADMISSION_SAMPLE_MAX_TOKENS}"
        f"|admission-compaction={ADMISSION_TEACHER_GEOMETRY}"
        f"|admission-batch-size={ADMISSION_TEACHER_BATCH_SIZE}"
        f"|admission-runtime={_admission_runtime_identity()}"
    )


def _clamp_tokenizer_max_length(tc_path: Path, cap: int) -> None:
    """Rewrite ``tokenizer_config.json`` so fastembed reads a finite truncation
    length. No-op when the existing value is already a finite number ≤ cap
    (int OR float — some tokenizers ship e.g. 512.0; only an overflow sentinel
    or an over-cap value gets clamped, never a legitimate smaller length)."""
    tc = json.loads(tc_path.read_text(encoding="utf-8"))
    cur = tc.get("model_max_length")
    if not isinstance(cur, int | float) or isinstance(cur, bool) or cur > cap:
        tc["model_max_length"] = cap
        tc_path.write_text(json.dumps(tc), encoding="utf-8")


def _stage_model(spec: EmbedModelSpec, *, wait: bool = True) -> Path:
    """Deliver the spec's registered artifacts through the shared managed
    layer, clamping the tokenizer truncation sentinel before publication.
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

    def _transform(item: ArtifactFile, path: Path) -> None:
        if item.local_path == "tokenizer_config.json":
            _clamp_tokenizer_max_length(path, spec.max_seq_len)

    def _verify_tokenizer(dest: Path) -> None:
        if (
            content_tokenizer_fingerprint(dest / "tokenizer.json")
            != spec.content_tokenizer_sha256
        ):
            raise RuntimeError(
                f"staging {spec.model_id}: content tokenizer does not match "
                "the registered model identity"
            )

    try:
        return stage_managed_bundle(
            bundle,
            wait=wait,
            transform=_transform,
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
        raise ValueError(
            f"embedder model {model_id!r} is not registered by this Daecore release"
        )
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
        raise ValueError(
            f"embedder model {model_id!r} is not registered by this Daecore release"
        )
    if not bundle_ready(bundle):
        raise FileNotFoundError(
            f"registered embedder bundle is missing or incomplete: {bundle.dir()}"
        )
    _register_custom(spec)
    return str(bundle.dir())
