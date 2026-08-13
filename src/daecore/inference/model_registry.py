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

`daecore/`-prefixed ids are served by ``LoraOnnxEmbedder`` instead and never
reach this module; fastembed-native ids (e.g. ``BAAI/bge-base-en-v1.5``) have no
spec here and load straight from fastembed.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import sys
import threading
import warnings
from dataclasses import dataclass
from functools import cache
from importlib import metadata
from pathlib import Path

from daecore import envconf
from daecore.inference.sequence_budget import (
    DENSE_SEQUENCE_BUDGET,
    MODERNBERT_CONTENT_TOKENIZER_SHA256,
    content_tokenizer_fingerprint,
)
from daecore.paths import models_home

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
    pooling: str = "CLS"  # 'CLS' | 'MEAN' | 'DISABLED'
    normalize: bool = True
    # Conservative default for BERT-family encoders with 512-position
    # embeddings. A larger budget requires an explicit compatible spec.
    max_seq_len: int = 512
    query_prefix: str = ""
    license: str = ""
    # Execution providers this exact ONNX realization must never be served
    # on. The registered graph is the serving contract, and a provider that
    # cannot execute its operators natively partitions the graph instead of
    # refusing it — ONNX Runtime silently splits execution across CPU and
    # the accelerator with a boundary copy per split. The provider selectors
    # cannot know this (they see hardware, not the graph), so the spec that
    # pins the graph also pins its provider exclusions.
    unsupported_providers: tuple[str, ...] = ()


# Custom ONNX encoders daecore can serve as the configured embedder. A model
# that is neither here nor in fastembed's native registry cannot be served — the
# allow-list (``storage.ALLOWED_EMBEDDER_MODELS``) keeps that from happening
# silently. Dim here MUST match ``storage._DIM_BY_MODEL_PREFIX`` (drift-guarded
# by ``tests/inference/test_model_registry.py``).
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

# Files fastembed's ``specific_model_path`` loader requires alongside the ONNX
# graph (config + the three tokenizer files).
_REQUIRED_STAGE_FILES: tuple[str, ...] = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)

_STAGE_SENTINEL = ".staged-ok"


def _embed_stage_identity(spec: EmbedModelSpec) -> dict[str, object]:
    """Exact registered model and passage geometry represented on disk."""

    return {
        "schema": "daecore.embed-bundle-stage.v2",
        "model_id": spec.model_id,
        "revision": spec.revision,
        "max_seq_len": spec.max_seq_len,
        "content_tokenizer_sha256": spec.content_tokenizer_sha256,
    }

# Serializes concurrent stagers (e.g. the warmup thread and a first-build
# thread both racing the same cold model). A DEDICATED lock — never the daemon's
# singleton/rebuild locks — so it can be held across the download without
# stalling the bind or request paths.
_STAGE_LOCK = threading.Lock()

# True once a server boot path arms `suppress_staging_progress`. Module-level
# rather than an env probe so an in-process server and a CLI run in the same
# interpreter cannot be confused for one another.
_SERVER_CONTEXT = False


class ModelStagingInProgress(RuntimeError):
    """Another thread holds the staging lock and this caller refused to wait.

    Not a staging failure: the download is proceeding normally somewhere else.
    Callers on a deadline (an MCP tool, the server's model getter) raise this
    instead of parking for the length of a first-run download, so the wait
    surfaces as a fast retryable refusal rather than a blown tool deadline."""


def staging_in_progress() -> bool:
    """True while some thread is inside the embedder staging critical section.

    A probe, never a wait: it takes the lock non-blockingly and gives it back
    immediately, so asking the question can never become the blocking it is
    meant to detect."""
    if _STAGE_LOCK.acquire(blocking=False):
        _STAGE_LOCK.release()
        return False
    return True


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
    if spec is None:
        return None
    dest = _staged_dir(spec.model_id)
    if not _staged_ok(dest, spec):
        return None
    path = dest / spec.onnx_file
    return path if path.is_file() else None


def filter_embed_providers(model_id: str, providers) -> list[str]:
    """Remove providers the registered spec for ``model_id`` excludes.

    Pure data policy — no I/O and no operator messaging (callers own the
    demotion notice). Models without a spec (fastembed-native ids and
    ``daecore/``-prefixed bundles) pass through unchanged. Filtering can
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

    Registered models bind the pinned artifact revision, tokenizer, pooling,
    normalization, and sequence geometry. Native or bring-your-own ids retain
    a stable id-only identity because this registry has no artifact manifest
    for them.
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


def _staged_dir(model_id: str) -> Path:
    return models_home() / "staged" / model_id.replace("/", "--")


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


def _stage_files_complete(dest: Path, spec: EmbedModelSpec) -> bool:
    return all(
        (dest / relative).is_file()
        for relative in (spec.onnx_file, *_REQUIRED_STAGE_FILES)
    )


def _current_staged_ok(dest: Path, spec: EmbedModelSpec) -> bool:
    """True when ``dest`` holds a complete current-identity bundle.

    Requires the ONNX graph AND every file the ``specific_model_path`` loader
    needs (``_REQUIRED_STAGE_FILES``) AND the sentinel (written LAST, after a
    verified download + clamp, recording the cap). Checking the sentinel alone
    is not enough: a partial/interrupted ``snapshot_download`` that wrote the
    ONNX + sentinel but dropped a tokenizer/config file would otherwise be
    trusted forever, failing every warm/refresh/search until the cache is
    hand-deleted. The sentinel proves "staging is complete"; the file set proves "the
    bundle is whole"."""
    sentinel = dest / _STAGE_SENTINEL
    if not sentinel.is_file():
        return False
    try:
        recorded = json.loads(sentinel.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if recorded != _embed_stage_identity(spec):
        return False
    return _stage_files_complete(dest, spec)


def _legacy_staged_ok(dest: Path, spec: EmbedModelSpec) -> bool:
    """Accept the old numeric marker only when its exact revision is provable."""
    sentinel = dest / _STAGE_SENTINEL
    try:
        if sentinel.read_text(encoding="utf-8").strip() != str(spec.max_seq_len):
            return False
        if not _stage_files_complete(dest, spec):
            return False
        tokenizer_config = json.loads(
            (dest / "tokenizer_config.json").read_text(encoding="utf-8")
        )
        max_length = tokenizer_config.get("model_max_length")
        if (
            not isinstance(max_length, int | float)
            or isinstance(max_length, bool)
            or max_length <= 0
            or max_length > spec.max_seq_len
        ):
            return False
        if (
            content_tokenizer_fingerprint(dest / "tokenizer.json")
            != spec.content_tokenizer_sha256
        ):
            return False
        for relative in (spec.onnx_file, *_REQUIRED_STAGE_FILES):
            metadata = (
                dest
                / ".cache"
                / "huggingface"
                / "download"
                / Path(f"{relative}.metadata")
            )
            if metadata.read_text(encoding="utf-8").splitlines()[0] != spec.revision:
                return False
    except (IndexError, OSError, TypeError, ValueError):
        return False
    return True


def _staged_ok(dest: Path, spec: EmbedModelSpec) -> bool:
    """True for a current bundle or a fully proven legacy bundle."""
    return _current_staged_ok(dest, spec) or _legacy_staged_ok(dest, spec)


def _write_stage_sentinel(dest: Path, spec: EmbedModelSpec) -> None:
    (dest / _STAGE_SENTINEL).write_text(
        json.dumps(
            _embed_stage_identity(spec),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def _stage_model(spec: EmbedModelSpec, *, wait: bool = True) -> Path:
    """Download the spec's ONNX + tokenizer files locally and clamp the
    tokenizer truncation length. Idempotent and concurrency-safe: a staged dir
    whose sentinel records the same cap is reused without a re-download, and the
    download itself is serialized by ``_STAGE_LOCK`` so two threads racing a
    cold model can't write the same dir concurrently.

    ``wait=False`` refuses to queue behind a stage already running: it raises
    :class:`ModelStagingInProgress` instead. Only the WAITER changes — the
    thread holding the lock still runs the full idempotent, sentinel-last
    stage."""
    dest = _staged_dir(spec.model_id)
    if _current_staged_ok(dest, spec):  # fast path, no lock
        return dest
    legacy_ok = _legacy_staged_ok(dest, spec)
    if legacy_ok and envconf.get('DAECORE_MODELS_READ_ONLY'):
        return dest
    if envconf.get('DAECORE_MODELS_READ_ONLY'):
        raise RuntimeError(
            f'model bundle is missing or incomplete in read-only model home: {dest}'
        )

    if not _STAGE_LOCK.acquire(blocking=wait):
        raise ModelStagingInProgress(
            f'{spec.model_id} is being staged by another thread'
        )
    try:
        # Double-checked: a sibling thread may have staged while this thread waited.
        if _current_staged_ok(dest, spec):
            return dest
        if _legacy_staged_ok(dest, spec):
            _write_stage_sentinel(dest, spec)
            return dest
        try:
            from huggingface_hub import snapshot_download
        except ImportError as e:  # pragma: no cover - huggingface_hub is a fastembed dep
            raise RuntimeError(
                "huggingface_hub is required to stage the embedder model"
            ) from e

        _quiet_hf_download()
        with _staging_output_guard(), warnings.catch_warnings():
            # The symlink/unauthenticated warnings are warnings.warn() calls;
            # silence them so a staging run on an undrained pipe (daemon warmup
            # thread) can't flood the buffer and block the bind path.
            warnings.simplefilter("ignore")
            snapshot_download(
                spec.hf_repo,
                revision=spec.revision,
                local_dir=str(dest),
                allow_patterns=[spec.onnx_file, *_REQUIRED_STAGE_FILES],
            )
        _clamp_tokenizer_max_length(dest / "tokenizer_config.json", spec.max_seq_len)
        # Validate the FULL required set landed before writing the sentinel.
        # A snapshot that silently dropped a file (HF repo layout change,
        # interrupted/partial download) must NOT be marked ready — the sentinel
        # is the only signal _staged_ok trusts, so an unguarded write would
        # cache an unusable bundle permanently.
        missing = [
            f for f in (spec.onnx_file, *_REQUIRED_STAGE_FILES)
            if not (dest / f).is_file()
        ]
        if missing:
            raise RuntimeError(
                f"staging {spec.model_id} is incomplete — snapshot_download did "
                f"not produce {missing}; refusing to mark the bundle ready"
            )
        observed_tokenizer = content_tokenizer_fingerprint(
            dest / "tokenizer.json"
        )
        if observed_tokenizer != spec.content_tokenizer_sha256:
            raise RuntimeError(
                f"staging {spec.model_id}: content tokenizer does not match "
                "the registered model identity"
            )
        _write_stage_sentinel(dest, spec)
    finally:
        # Released in `finally`: a checksum/completeness refusal raises out of
        # the critical section, and leaking the lock there would leave every
        # later caller reporting a stage that is not running.
        _STAGE_LOCK.release()
    return dest


def suppress_staging_progress() -> None:
    """Mark this process as a server, so staging never draws progress.

    Armed by the server boot path. A server's stderr is an undrained pipe: a
    progress bar written to it fills the OS buffer and blocks the daemon's bind
    path, so a download there must stay silent no matter what the stream claims
    about itself."""
    global _SERVER_CONTEXT
    _SERVER_CONTEXT = True


def _staging_progress_allowed() -> bool:
    """True when a staging download may draw its progress bar.

    A first-run ``daecore refresh`` stages ~150 MB inline; with progress
    suppressed the command looks hung for minutes with nothing to distinguish
    it from a stall. Progress is therefore restored for an operator watching a
    terminal, and only there: a redirected stream has nobody to read the
    carriage returns, and a server process must stay silent regardless."""
    if _SERVER_CONTEXT:
        return False
    try:
        return bool(sys.stderr.isatty())
    except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
        return False


def _staging_output_guard():
    """Step an active CLI rail aside while the hub draws its progress bar.

    The bar is a third-party direct write to the same terminal: without this
    the rail repaints over it and leaves stale rows behind, which is worse than
    no progress at all. Inert when progress is suppressed, and never a hard
    dependency — if the renderer cannot be reached there is no rail to
    suspend."""
    if not _staging_progress_allowed():
        return contextlib.nullcontext()
    try:
        from daecore import term
        return term.suspend_live_output(stream=sys.stderr)
    except Exception:  # noqa: BLE001 — cosmetic guard, never fail staging
        return contextlib.nullcontext()


def _quiet_hf_download() -> None:
    """Suppress huggingface_hub's stderr chatter (telemetry, symlink +
    unauthenticated-request warnings, and — outside an attached terminal —
    progress bars). Staging can run on the daemon warmup thread whose stderr is
    an undrained pipe; unbounded chatter fills the OS buffer and blocks the
    daemon's bind path. Also keeps install/daemon transcripts clean. setdefault
    preserves any explicit operator override."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    if not _staging_progress_allowed():
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        try:
            from huggingface_hub.utils import disable_progress_bars
            disable_progress_bars()
        except Exception:  # noqa: BLE001 — best-effort quieting, never fail staging
            pass
        return
    if "HF_HUB_DISABLE_PROGRESS_BARS" in os.environ:
        return  # explicit operator opt-out outranks the terminal
    try:
        # The hub's progress switch is process-global and sticky: an earlier
        # non-interactive stage in this process would otherwise keep bars off
        # for the terminal-attached one that follows.
        from huggingface_hub.utils import enable_progress_bars
        enable_progress_bars()
    except Exception:  # noqa: BLE001 — progress is cosmetic, never fail staging
        pass


@contextlib.contextmanager
def quiet_hub_progress():
    """Keep ONE staging download's hub progress quiet, and only that one.

    For stages that stay silent regardless of the terminal (the reranker and
    write-classifier bundles). Two properties matter more than the silence:

    - It leaves no ``HF_HUB_DISABLE_PROGRESS_BARS`` behind. That variable is
      read as *operator intent* — `_quiet_hf_download` lets a present value
      outrank an attached terminal — so a stage that plants it permanently
      makes every later stage in the process look opted out, silencing an
      embedder download an operator is watching.
    - It drives the hub's programmatic switch, not the environment. The hub
      binds ``HF_HUB_DISABLE_PROGRESS_BARS`` into a module constant at import,
      so writing it after import quiets nothing in this process — it only
      misleads the code above.

    An explicitly set variable is honoured either way (``1`` already disables
    bars hub-side; ``0`` is an operator asking to see them) and so is a
    suppression already in force, which is left exactly as found."""
    revert = None
    if "HF_HUB_DISABLE_PROGRESS_BARS" not in os.environ:
        try:
            from huggingface_hub.utils import (
                are_progress_bars_disabled,
                disable_progress_bars,
                enable_progress_bars,
            )
            if not are_progress_bars_disabled():
                disable_progress_bars()
                revert = enable_progress_bars
        except Exception:  # noqa: BLE001 — quieting is cosmetic, never fail staging
            revert = None
    try:
        yield
    finally:
        # Restored in `finally`: the checksum/completeness refusals raise out
        # of the download, and a suppression left behind there silences the
        # next stage exactly as a process-wide one would.
        if revert is not None:
            revert()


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


def register_embed_model(model_id: str, *, wait: bool = True) -> str | None:
    """Make ``model_id`` loadable by fastembed; return the ``specific_model_path``
    to load it from, or ``None`` when fastembed resolves the id on its own.

    - ``daecore/``-prefixed → ``None`` (served by ``LoraOnnxEmbedder``).
    - no spec → ``None`` (assumed fastembed-native; the loader errors clearly if
      not).
    - spec'd custom encoder → register (idempotent) + stage, return the staged
      dir for ``TextEmbedding(model_id, specific_model_path=...)``.

    ``wait=False`` raises :class:`ModelStagingInProgress` rather than queueing
    behind a stage another thread is already running — for callers under a
    deadline, where reporting "staging" beats blocking past it. Build paths
    keep the default: they exist to produce the bundle and must wait for it.
    """
    if model_id.startswith("daecore/"):
        return None
    spec = get_embed_spec(model_id)
    if spec is None:
        return None
    _register_custom(spec)
    return str(_stage_model(spec, wait=wait))
