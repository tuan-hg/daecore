"""LoRA-tuned cross-encoder reranker for Daecore retrieval.

Companion to `lora_embedder.py`. Wraps a local ONNX bundle exported from a
peft-tuned `AutoModelForSequenceClassification` (a `bge-reranker-base`
fine-tune) with the same `.rerank(query, passages)` generator surface that
`fastembed.rerank.cross_encoder.TextCrossEncoder` exposes, so the searcher
treats both as interchangeable behind `make_reranker()`.

Output: raw classification logits (not sigmoid) — same convention as
fastembed's reranker. Higher = more relevant.

Tokenization uses the lightweight Rust `tokenizers` library directly,
NOT `transformers.AutoTokenizer` — see `lora_embedder.py` module docstring
for the cold-start motivation. Pair-mode `(query, passage)` tokenization
is bit-identical to `AutoTokenizer(qs, ps, padding=True, truncation=True,
max_length=N, return_tensors='np')` when padding/truncation are read
from the bundle's `tokenizer.json` metadata. RoBERTa-style bundles
(jina-reranker family) correctly omit `token_type_ids`.
"""
# This path serves int8 ONNX cross-encoders torch-free, and it is the DEFAULT
# reranker path: ``storage.DEFAULT_RERANKER_MODEL = daecore/gte-reranker-modernbert``
# ships active, staged on first use from a pinned, checksum-verified HF revision
# (``RERANK_BUNDLE_SPECS``) so a fresh install serves it zero-config. The same
# path also backs private LoRA bundles (bring-your-own via
# ``DAECORE_LORA_RERANKER_DIR`` or any ``daecore/<name>`` id). ``AdaptiveReranker``
# GPU↔CPU routing fires whenever a ``daecore/`` reranker is active. A fastembed
# cross-encoder (e.g. ``jinaai/jina-reranker-v1-turbo-en``) remains selectable
# from the allow-list via ``DAECORE_RERANKER=<id>``.
from __future__ import annotations

# Default location of the exported reranker ONNX bundle. Same resolution
# rules as lora_embedder.DEFAULT_ONNX_DIR: env override first, then the
# runtime model dir, then the source checkout's `<repo_root>/models/`.
import json as _json
import os as _os
import shutil as _shutil
import sys as _sys
import threading as _threading
import time as _time
from dataclasses import dataclass
from pathlib import Path

from daecore import envconf
from daecore.inference._locked_session import LockedSession
from daecore.inference.sequence_budget import DENSE_SEQUENCE_BUDGET
from daecore.observability import profile_io as _profile_io
from daecore.paths import models_home


def _emit_init(stage: str, dt_ms: float | None = None) -> None:
    """Reranker-init profile line; same dual-sink shape as `server._profile`.

    File sink always (durable trace for the next cold-start hang
    reproduction); stderr gated on `DAECORE_PROFILE_WARMUP=1` (interactive
    control). Stages prefix `rerank_init.` so they grep apart from outer
    warmup stages but stay in the same `daecore profile:` namespace.
    """
    if dt_ms is None:
        line = f"daecore profile: rerank_init.{stage}"
    else:
        line = f"daecore profile: rerank_init.{stage} {dt_ms:.1f}ms"
    _profile_io.profile_write(line)
    if bool(envconf.get('DAECORE_PROFILE_WARMUP')):
        print(line, file=_sys.stderr)


def _source_tree_models_dir() -> Path:
    """Return `<repo>/models` for source checkouts, else the runtime models dir."""
    if envconf.get('DAECORE_MODELS_HOME'):
        return models_home()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "daecore").is_dir():
            return parent / "models"
    return models_home()


def _resolve_default_onnx_dir() -> Path:
    """Fallback bundle dir for a bare `LoraOnnxReranker()` call with no
    explicit `onnx_dir`. `make_reranker()` never consults this: it always
    resolves an explicit `onnx_dir` itself first (a BYO dir, or
    `_bundle_dir_for_model_id()` for a staged bundle) before constructing
    `LoraOnnxReranker`. Mirrors `lora_embedder._resolve_default_onnx_dir`:
    env var → `~/.daecore/models/gte-reranker-modernbert/` runtime dir →
    source-tree default -- named after the current default reranker bundle
    (`storage.DEFAULT_RERANKER_MODEL`) so a bare construction resolves real,
    currently-staged bytes rather than a stale bundle name.
    """
    explicit = envconf.get('DAECORE_LORA_RERANKER_DIR')
    if explicit:
        return Path(explicit)
    runtime = models_home() / "gte-reranker-modernbert"
    if runtime.is_dir():
        return runtime
    return _source_tree_models_dir() / "gte-reranker-modernbert"


DEFAULT_ONNX_DIR = _resolve_default_onnx_dir()


class LoraOnnxReranker:
    """fastembed-shaped wrapper around a local ONNX cross-encoder."""

    # `max_length` defaults to the conservative BERT/RoBERTa-family floor
    # (absolute position embeddings cap natively at 512 -- e.g. a
    # bring-your-own bge-reranker-base LoRA export via
    # DAECORE_LORA_RERANKER_DIR, or any `daecore/<name>` id this module
    # doesn't recognize). Only a verified ModernBERT-LoRA bundle should get
    # the larger shared embed<->rerank alignment budget, and it must opt in
    # EXPLICITLY: `make_reranker()` passes `max_length=DENSE_SEQUENCE_BUDGET`
    # for a RERANK_BUNDLE_SPECS-registered id with no BYO directory
    # override -- see daecore.inference.sequence_budget.DENSE_SEQUENCE_BUDGET
    # and that function's `bundle_spec` gating. Never widen this default.
    def __init__(self, onnx_dir: str | Path | None = None,
                 providers=None, max_length: int = 512):
        # Trust-boundary note: same as `lora_embedder`. `onnx_dir` must
        # come from a trusted source — typically `DAECORE_LORA_RERANKER_DIR`
        # set by the user in their own shell. Don't point this at
        # third-party bundles you didn't produce or vet.
        t = _time.perf_counter()
        import onnxruntime as ort
        from tokenizers import Tokenizer
        _emit_init('lora.imports', (_time.perf_counter() - t) * 1000)

        self.onnx_dir = str(Path(onnx_dir) if onnx_dir else DEFAULT_ONNX_DIR)
        t = _time.perf_counter()
        # Bare Rust tokenizers — bit-identical pair-mode encoding to
        # `AutoTokenizer(qs, ps, padding=True, truncation=True,
        # max_length=N, return_tensors='np')` when padding/truncation
        # are configured from the bundle's own `tokenizer.json`. The
        # jina-reranker family is RoBERTa-based (<pad> id=1, no
        # token_type_ids); the BGE LoRA bundle is BERT-based ([PAD] id=0,
        # uses token_type_ids). Reading the pad config from the bundle
        # handles both without hard-coding either.
        tokenizer_json = f"{self.onnx_dir}/tokenizer.json"
        self.tokenizer = Tokenizer.from_file(tokenizer_json)
        with open(tokenizer_json, encoding='utf-8') as f:
            tj = _json.load(f)
        padding_meta = tj.get('padding') or {}
        pad_id = padding_meta.get('pad_id', 0)
        pad_token = padding_meta.get('pad_token', '[PAD]')
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)
        _emit_init('lora.tokenizer', (_time.perf_counter() - t) * 1000)
        # Prefer the int8 quantized weights if present (4x smaller, ~2x faster
        # CPU inference, <1pp accuracy drop on the bge-reranker-base LoRA).
        int8_path = Path(self.onnx_dir) / "model_int8.onnx"
        fp32_path = Path(self.onnx_dir) / "model.onnx"
        weights_path = int8_path if int8_path.exists() else fp32_path
        self.weights_path = str(weights_path)
        t = _time.perf_counter()
        from daecore.inference.providers import resident_session_options
        self.session = LockedSession(ort.InferenceSession(
            self.weights_path,
            sess_options=resident_session_options(),
            providers=providers or ["CPUExecutionProvider"],
        ))
        _emit_init('lora.session_create', (_time.perf_counter() - t) * 1000)
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.max_length = max_length

    def rerank(self, query: str, passages, batch_size: int = 16):
        """Yield one logit per passage (matches fastembed.TextCrossEncoder)."""
        import numpy as np

        passages = list(passages)
        if not passages:
            return
        for i in range(0, len(passages), batch_size):
            batch = passages[i:i + batch_size]
            # Pair-mode encoding: list of (query, passage) tuples. The
            # tokenizer's post-processor template (`A [SEP] B [SEP]` for
            # BERT, `<s> A </s></s> B </s>` for RoBERTa) lives inside
            # `tokenizer.json` and applies automatically.
            encs = self.tokenizer.encode_batch(
                list(zip([query] * len(batch), batch, strict=False)),
            )
            input_ids = np.array([e.ids for e in encs], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feeds = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self.input_names:
                # Some bundles (BERT-based) use segment ids; encode_batch
                # supplies them. RoBERTa-based bundles don't have this
                # input slot — `input_names` check guards both cases.
                feeds["token_type_ids"] = np.array(
                    [e.type_ids for e in encs], dtype=np.int64,
                )
            outputs = self.session.run(None, feeds)
            # Cross-encoder logits: shape (batch, 1) for SEQ_CLS num_labels=1.
            logits = outputs[0].squeeze(-1)
            for s in logits:
                yield float(s)


def is_lora_reranker(model_id: str) -> bool:
    return model_id.startswith("daecore/")


# ---------------------------------------------------------------------------
# Adaptive provider routing — switch GPU↔CPU based on GPU utilization
# ---------------------------------------------------------------------------

class AdaptiveReranker:
    """Per-call routing between a GPU-backed and CPU-backed reranker session.

    Defaults to GPU. When NVML reports GPU utilization above
    `GPU_BUSY_THRESHOLD_PCT`, routes the next call (and all calls within
    the sticky-CPU window) to CPU instead. Avoids hangs when CUDA training
    or another DirectX 12 process saturates the device queue.

    Env overrides:
      DAECORE_RERANK_GPU_THRESHOLD       int 0..100 (default 85)
      DAECORE_RERANK_STICKY_CPU_SECONDS  int (default 60)
      DAECORE_RERANK_DECISION_CACHE_SEC  int (default 10)
    """
    GPU_BUSY_THRESHOLD_PCT = int(envconf.get('DAECORE_RERANK_GPU_THRESHOLD'))
    STICKY_CPU_SECONDS = int(envconf.get('DAECORE_RERANK_STICKY_CPU_SECONDS'))
    DECISION_CACHE_SECONDS = int(envconf.get('DAECORE_RERANK_DECISION_CACHE_SEC'))

    def __init__(self, factory, providers_gpu, providers_cpu):
        """`factory(providers)` returns a reranker matching the fastembed-shaped
        `.rerank(query, passages, batch_size=N)` interface. The GPU session is
        loaded eagerly (the common path); the CPU session is lazy-initialized
        on the first GPU-busy detection to avoid the 270 MB of weights when
        training is not present.
        """
        import threading
        # Time the eager GPU factory call separately so cold-start traces
        # attribute time to the actual model load (`factory_call`) vs. the
        # surrounding AdaptiveReranker plumbing — the wrapper itself is
        # cheap; the model load inside `factory(providers_gpu)` is not.
        t = _time.perf_counter()
        self._gpu = factory(providers_gpu)
        _emit_init('factory_call', (_time.perf_counter() - t) * 1000)
        self._cpu = None
        self._cpu_lock = threading.Lock()
        self._factory = factory
        self._providers_cpu = providers_cpu
        self._sticky_cpu_until = 0.0
        self._last_check_at = 0.0
        self._last_decision = "gpu"
        self._time = _time.monotonic
        t = _time.perf_counter()
        self._nvml_handle = self._init_nvml()
        _emit_init('nvml_init', (_time.perf_counter() - t) * 1000)

    @staticmethod
    def _init_nvml():
        try:
            import pynvml
            pynvml.nvmlInit()
            return pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            # No NVIDIA GPU / NVML unavailable / driver mismatch — disable
            # the adaptive check; calls always route to GPU. The reranker
            # behaves identically to the non-adaptive path in that case.
            return None

    def _gpu_busy(self) -> bool:
        if self._nvml_handle is None:
            return False
        try:
            import pynvml
            util = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
            return util.gpu >= self.GPU_BUSY_THRESHOLD_PCT
        except Exception:
            return False

    def _route(self) -> str:
        now = self._time()
        # Sticky-CPU window: after a busy detection, prefer CPU for N
        # seconds so a brief GPU cooldown doesn't bounce traffic back into a
        # call that re-stalls.
        if now < self._sticky_cpu_until:
            return "cpu"
        # Decision cache: NVML query is ~1ms but burst traffic amortizes
        # it. Cache the route for a short window.
        if now - self._last_check_at < self.DECISION_CACHE_SECONDS:
            return self._last_decision
        self._last_check_at = now
        if self._gpu_busy():
            self._sticky_cpu_until = now + self.STICKY_CPU_SECONDS
            self._last_decision = "cpu"
        else:
            self._last_decision = "gpu"
        return self._last_decision

    def _ensure_cpu(self):
        if self._cpu is None:
            with self._cpu_lock:
                if self._cpu is None:
                    self._cpu = self._factory(self._providers_cpu)

    def rerank(self, query, passages, batch_size: int = 16):
        if self._route() == "cpu":
            self._ensure_cpu()
            yield from self._cpu.rerank(query, passages, batch_size=batch_size)
        else:
            yield from self._gpu.rerank(query, passages, batch_size=batch_size)


def _gpu_dispatch_available(providers) -> bool:
    """True if the requested provider list includes a GPU provider."""
    if not providers:
        return False
    return any(p in providers for p in ("DmlExecutionProvider", "CUDAExecutionProvider"))


def _bundle_dir_for_model_id(model_id: str) -> Path:
    """Resolve a `daecore/<bundle-name>` reranker bundle directory."""
    return _source_tree_models_dir() / model_id[len("daecore/"):]


@dataclass(frozen=True)
class RerankBundleSpec:
    """What to download to stand up a `daecore/<name>` reranker bundle on first
    use. The ONNX graph is flattened from the HF repo's `onnx/` subdir to the
    bundle root, where `LoraOnnxReranker` expects `model_int8.onnx`."""

    bundle_id: str
    hf_repo: str
    onnx_file: str  # path within the HF repo; flattened to model_int8.onnx
    revision: str   # immutable HF commit pin — never stage from a mutable `main`
    files: tuple = (
        "tokenizer.json", "config.json", "tokenizer_config.json",
        "special_tokens_map.json",
    )
    # Conservative floor, NOT the shared ModernBERT budget: BERT-family
    # cross-encoders (absolute position embeddings) cap natively at 512. A
    # new bundle spec that omits this field must land on the safe value,
    # never on DENSE_SEQUENCE_BUDGET (1024) by silent inheritance -- only a
    # ModernBERT-family bundle (rotary position embeddings) should opt into
    # 1024, and it must do so EXPLICITLY (see the gte-reranker-modernbert
    # entry in RERANK_BUNDLE_SPECS below), mirroring
    # EmbedModelSpec.max_seq_len.
    #
    # This value both sizes the staging sentinel (forces a re-stage when the
    # budget changes) AND is the real inference-time truncation length:
    # `make_reranker()` passes it explicitly as `LoraOnnxReranker.__init__`'s
    # `max_length` for any id registered in RERANK_BUNDLE_SPECS (unless a
    # DAECORE_LORA_RERANKER_DIR override substitutes different bytes at that
    # id -- see `make_reranker`). See
    # daecore.inference.sequence_budget.DENSE_SEQUENCE_BUDGET.
    max_seq_len: int = 512


# Reranker bundles daecore stages on first use (download-on-demand keeps the
# wheel small). A `daecore/<name>` id NOT listed here must be supplied on disk
# (e.g. a private LoRA bundle via DAECORE_LORA_RERANKER_DIR). The default
# off-the-shelf cross-encoder is served int8 + torch-free through the same
# LoraOnnxReranker path the LoRA bundles use.
#
# `make_reranker()` trusts every entry's `max_seq_len` as real, verified
# truncation length (not just a staging-sentinel size) and passes it
# straight to LoraOnnxReranker. RerankBundleSpec's default is the safe
# BERT-family floor (512), so a BERT-family bundle can rely on it; only a
# ModernBERT-family bundle (rotary position embeddings) sets
# `max_seq_len=DENSE_SEQUENCE_BUDGET` EXPLICITLY to opt into 1024.
RERANK_BUNDLE_SPECS: dict[str, RerankBundleSpec] = {
    "daecore/gte-reranker-modernbert": RerankBundleSpec(
        bundle_id="daecore/gte-reranker-modernbert",
        hf_repo="Alibaba-NLP/gte-reranker-modernbert-base",
        onnx_file="onnx/model_int8.onnx",
        revision="f7481e6055501a30fb19d090657df9ec1f79ab2c",
        # EXPLICIT opt-in (never the RerankBundleSpec default): ModernBERT
        # generalizes past 512, so this bundle -- and only a ModernBERT one
        # -- takes the larger shared embed<->rerank budget. Keeps 1024 the
        # live default reranker's real truncation window.
        max_seq_len=DENSE_SEQUENCE_BUDGET,
    ),
}

_RERANK_STAGE_SENTINEL = ".staged-ok"
# Dedicated lock so a warmup thread and a first-search thread racing the same
# cold bundle can't write the dir concurrently. Never the daemon's locks.
_RERANK_STAGE_LOCK = _threading.Lock()


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stage_scratch_cache(dest: Path) -> Path:
    """Per-bundle Hugging Face cache used ONLY while staging.

    Pointing `hf_hub_download` at the global hub cache left every artifact on
    disk twice — once as a cache blob, once as the flat staged copy — for no
    later benefit, since nothing reads the bundle through the hub. A dedicated
    cache confines the intermediate copy so it can be dropped once the bundle
    is verified. A SIBLING of the bundle dir, never a child: a scratch left by
    an interrupted stage must not sit inside the directory the reranker loads
    from. PER-PROCESS (pid-suffixed): the staging locks are in-process only,
    so a fixed shared path let `daecore runtime warm` and the daemon's warmup
    thread stage the same cold bundle concurrently and rmtree the cache out
    from under each other's in-flight transfer. A retry in a NEW process
    loses download resume from the old process's attempt; it never loses
    correctness."""
    return dest.with_name(f"{dest.name}.hf-cache.{_os.getpid()}")


# A scratch untouched this long is abandoned, not in-flight: no download
# takes a day, and resume only ever needs a scratch briefly.
_SCRATCH_STALE_SECONDS = 86_400.0


def _sweep_stale_scratches(dest: Path) -> None:
    """Remove sibling scratches abandoned by processes that never finished.

    Only STALE ones: a fresh sibling may be another process's in-flight
    download, and deleting it out from under that transfer is exactly the
    cross-process race the pid-scoped scratch exists to prevent. Best-effort
    throughout."""
    try:
        cutoff = _time.time() - _SCRATCH_STALE_SECONDS
        for sibling in dest.parent.glob(dest.name + ".hf-cache*"):
            try:
                if sibling.stat().st_mtime < cutoff:
                    _shutil.rmtree(sibling, ignore_errors=True)
            except OSError:
                continue
    except OSError:
        pass


def _drop_stage_scratch_cache(dest: Path) -> None:
    """Remove THIS process's staging cache once the flat bundle stands alone.

    Called after the sentinel (never before): while staging can still fail, the
    partial cache is what lets Hugging Face resume the download on the next
    attempt instead of restarting a multi-hundred-megabyte transfer. Also swept
    on the already-staged fast path so a scratch stranded by an earlier
    interrupted run does not outlive the bundle it was building. Only the
    pid-scoped scratch is dropped eagerly; siblings from other processes are
    swept once stale (see `_sweep_stale_scratches`). Best-effort — a Windows
    file handle still open on a cache blob costs disk, never correctness."""
    scratch = _stage_scratch_cache(dest)
    if scratch.exists():
        _shutil.rmtree(scratch, ignore_errors=True)
    _sweep_stale_scratches(dest)


def _bundle_staged_ok(dest: Path, spec: RerankBundleSpec) -> bool:
    """True only when `dest` holds a COMPLETE bundle at the spec's cap AND pinned
    revision. The sentinel (written LAST) records `max_seq_len` + the staged
    commit; a sentinel from a different — or pre-pin, revision-less — stage is
    rejected so the bundle re-stages. The file set proves the bundle is whole: a
    partial snapshot that wrote the ONNX + sentinel but dropped a tokenizer file
    must not be trusted forever."""
    sentinel = dest / _RERANK_STAGE_SENTINEL
    if not sentinel.is_file():
        return False
    parts = sentinel.read_text(encoding="utf-8").splitlines()
    if (len(parts) < 2 or parts[0].strip() != str(spec.max_seq_len)
            or parts[1].strip() != spec.revision):
        return False
    return all((dest / f).is_file() for f in ("model_int8.onnx", *spec.files))


def _stage_rerank_bundle(spec: RerankBundleSpec, dest: Path) -> Path:
    """Download the spec's int8 ONNX + tokenizer/config into `dest` (flat
    layout), pinned to spec.revision (an immutable commit) so the staged bundle
    can't drift with upstream `main`. hf_hub_download verifies each blob against
    that revision on download; the copy is then re-hashed against its source
    before the bundle is marked ready, so a corrupt copy is never trusted.
    Idempotent + concurrency-safe (sentinel + lock), mirroring the embedder's
    model_registry staging.

    The hub download lands in a per-bundle scratch cache instead of the global
    one, so exactly ONE persistent copy of each artifact survives staging (see
    `_stage_scratch_cache`)."""
    if _bundle_staged_ok(dest, spec):
        _drop_stage_scratch_cache(dest)
        return dest
    if envconf.get('DAECORE_MODELS_READ_ONLY'):
        raise RuntimeError(
            f'reranker bundle is missing or incomplete in read-only model home: {dest}'
        )
    with _RERANK_STAGE_LOCK:
        if _bundle_staged_ok(dest, spec):  # double-checked under the lock
            _drop_stage_scratch_cache(dest)
            return dest
        if not spec.revision:
            raise RuntimeError(
                f"reranker bundle {spec.bundle_id} has no pinned revision; "
                "refusing to stage from a mutable ref"
            )
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:  # pragma: no cover - hf_hub is a fastembed dep
            raise RuntimeError(
                "huggingface_hub is required to stage the reranker bundle"
            ) from e
        import os as _os

        from daecore.inference.model_registry import quiet_hub_progress
        _os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        dest.mkdir(parents=True, exist_ok=True)
        scratch = _stage_scratch_cache(dest)
        scratch.mkdir(parents=True, exist_ok=True)
        # Scoped to this download: suppression that outlived it would read as an
        # operator opting out of progress and silence a later embedder stage.
        with quiet_hub_progress():
            for repo_file, local_name in (
                (spec.onnx_file, "model_int8.onnx"), *((f, f) for f in spec.files)
            ):
                src = hf_hub_download(
                    spec.hf_repo, repo_file, revision=spec.revision,
                    cache_dir=str(scratch),
                )
                out = dest / local_name
                _shutil.copy2(src, out)
                if _sha256(out) != _sha256(src):
                    raise RuntimeError(
                        f"staging reranker {spec.bundle_id}: checksum mismatch on "
                        f"{local_name}; refusing to mark the bundle ready"
                    )
        # Validate the FULL set landed before writing the sentinel — an
        # unguarded sentinel on a partial download caches an unusable bundle.
        missing = [f for f in ("model_int8.onnx", *spec.files) if not (dest / f).is_file()]
        if missing:
            raise RuntimeError(
                f"staging reranker {spec.bundle_id} is incomplete — missing {missing}; "
                "refusing to mark the bundle ready"
            )
        (dest / _RERANK_STAGE_SENTINEL).write_text(
            f"{spec.max_seq_len}\n{spec.revision}", encoding="utf-8")
        # Sentinel written, so every artifact is present and checksum-verified:
        # the scratch cache is now pure duplication. Dropping it only here
        # keeps download resume available for every attempt that failed.
        _drop_stage_scratch_cache(dest)
    return dest


def _ensure_bundle_staged(model_id: str, onnx_dir: Path) -> Path:
    """Stage a known `daecore/` reranker bundle on first use. An unknown bundle
    id passes through unchanged — `LoraOnnxReranker` errors clearly if the dir
    is absent, preserving the bring-your-own-bundle contract."""
    spec = RERANK_BUNDLE_SPECS.get(model_id)
    if spec is None:
        return Path(onnx_dir)
    return _stage_rerank_bundle(spec, Path(onnx_dir))


def make_reranker(providers=None, model_id: str | None = None):
    """Return a reranker for `model_id` (defaults to `storage.RERANKER_MODEL`).

    Routes `daecore/<bundle-name>` ids to LoraOnnxReranker against
    `<repo>/models/<bundle-name>/`; else falls back to
    fastembed.TextCrossEncoder.

    Adaptive GPU↔CPU routing wraps the chosen reranker when `providers`
    requests a GPU provider AND NVML is available — single-path otherwise.
    `DAECORE_RERANK_GPU_THRESHOLD=0` disables the adaptive layer; the call
    routes straight to the GPU session every time.

    `DAECORE_LORA_RERANKER_DIR` overrides bundle resolution wholesale
    (for putting bundles outside the repo).

    Cold-start instrumentation: per-stage `_emit_init` calls capture
    where the cost lives — module imports vs. provider check vs. factory
    construction (the opaque part: `TextCrossEncoder` constructor or
    `LoraOnnxReranker` init). The fastembed path's `factory_call` stage
    is the one to watch on cold disk.
    """
    t_total = _time.perf_counter()
    _emit_init('entry')
    from daecore import storage
    effective = model_id or storage.RERANKER_MODEL
    t = _time.perf_counter()
    storage._check_model_allowed(effective, storage.ALLOWED_RERANKER_MODELS, 'reranker')
    _emit_init('provider_check', (_time.perf_counter() - t) * 1000)
    branch = 'lora' if effective.startswith("daecore/") else 'fastembed'
    if effective.startswith("daecore/"):
        env_dir = envconf.get('DAECORE_LORA_RERANKER_DIR')
        if env_dir:
            # User-provided bundle path — trust it, don't stage over it.
            # `effective`'s id string does NOT describe the bytes at this
            # path (a BYO directory can hold any architecture regardless of
            # the id it's served under), so `bundle_spec` stays None below
            # -- LoraOnnxReranker's own architecture-safe default applies;
            # the id alone must never imply ModernBERT.
            onnx_dir: Path | str = env_dir
            bundle_spec = None
        else:
            # Auto-resolved bundle: stage a known off-the-shelf bundle on first
            # use (download-on-demand) so a fresh install can serve it without a
            # pre-placed 140 MB binary. Unknown ids pass through untouched, and
            # `bundle_spec` is None for them too -- only a bundle daecore
            # vetted itself (RERANK_BUNDLE_SPECS) is trusted to want the
            # shared ModernBERT dense budget instead of LoraOnnxReranker's
            # own conservative default.
            onnx_dir = _ensure_bundle_staged(effective, _bundle_dir_for_model_id(effective))
            bundle_spec = RERANK_BUNDLE_SPECS.get(effective)

        def factory(p):
            # Architecture-aware gate: only a verified
            # ModernBERT-LoRA bundle opts into the shared dense budget
            # explicitly. Anything else -- an unrecognized `daecore/<name>`
            # id or a BYO directory override -- must fall through to
            # LoraOnnxReranker's own default instead of silently inheriting
            # 1024. See sequence_budget.DENSE_SEQUENCE_BUDGET.
            if bundle_spec is not None:
                return LoraOnnxReranker(
                    onnx_dir=onnx_dir, providers=p, max_length=bundle_spec.max_seq_len,
                )
            return LoraOnnxReranker(onnx_dir=onnx_dir, providers=p)
    else:
        t = _time.perf_counter()
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        _emit_init('fastembed_import', (_time.perf_counter() - t) * 1000)

        def factory(p):
            return TextCrossEncoder(effective, providers=p)

    # State line so traces grep cleanly: which branch + provider list.
    _profile_io.profile_write(
        f"daecore profile: rerank_init.state branch={branch} "
        f"model={effective} providers={providers or ['CPU']} "
        f"gpu_available={_gpu_dispatch_available(providers)}"
    )

    if not _gpu_dispatch_available(providers):
        # Caller asked for CPU-only — no adaptive layer needed.
        t = _time.perf_counter()
        result = factory(providers)
        _emit_init('factory_call', (_time.perf_counter() - t) * 1000)
        _emit_init('total', (_time.perf_counter() - t_total) * 1000)
        return result

    if AdaptiveReranker.GPU_BUSY_THRESHOLD_PCT <= 0:
        # Operator opt-out via env — bypass the adaptive wrapper.
        t = _time.perf_counter()
        result = factory(providers)
        _emit_init('factory_call', (_time.perf_counter() - t) * 1000)
        _emit_init('total', (_time.perf_counter() - t_total) * 1000)
        return result

    # AdaptiveReranker.__init__ calls factory(providers_gpu) eagerly on the
    # GPU side; the heavy load happens inside that call. Time the wrapper
    # constructor as a whole (factory_call shows up inside it).
    t = _time.perf_counter()
    wrapped = AdaptiveReranker(
        factory=factory,
        providers_gpu=providers,
        providers_cpu=["CPUExecutionProvider"],
    )
    _emit_init('adaptive_wrap_total', (_time.perf_counter() - t) * 1000)
    _emit_init('total', (_time.perf_counter() - t_total) * 1000)
    return wrapped
