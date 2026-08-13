"""LoRA-tuned cross-encoder reranker for Daecore retrieval.

Companion to `lora_embedder.py`. Wraps a local ONNX bundle exported from a
peft-tuned `AutoModelForSequenceClassification` (a `bge-reranker-base`
fine-tune) with the same `.rerank(query, passages)` generator surface that
`fastembed.rerank.cross_encoder.TextCrossEncoder` exposes, so the searcher
treats both as interchangeable behind `make_reranker()`.

Output: raw classification logits (not sigmoid) — same convention as
fastembed's reranker. Higher = more relevant.

Tokenization uses the lightweight Rust `tokenizers` library directly. An
eligible registered profile bounds query and passage content independently
before applying the tokenizer's pair template. Unregistered and bring-your-own
bundles retain the conservative 512-token pair-wide behavior.
"""
# This path serves ONNX cross-encoders torch-free, and it is the DEFAULT
# reranker path: ``storage.DEFAULT_RERANKER_MODEL = daecore/gte-reranker-modernbert``
# ships active, staged on first use from a pinned, checksum-verified HF revision
# (``RERANK_BUNDLE_SPECS``). The registered default has release-fixed CUDA
# FP16 and DirectML FP32 realizations. When neither provider is available the
# searcher serves fusion order. The same
# path also backs private LoRA bundles (bring-your-own via
# ``[reranker].lora_dir`` or any ``daecore/<name>`` id). Adaptive
# GPU-to-CPU routing remains available for unregistered/custom rerankers; the
# registered default never routes to an unqualified CPU artifact. A fastembed
# cross-encoder (e.g. ``jinaai/jina-reranker-v1-turbo-en``) remains selectable
# from the allow-list via ``[reranker].model``.
from __future__ import annotations

# Default location of the exported reranker ONNX bundle. Same resolution
# rules as lora_embedder._resolve_default_onnx_dir: configured lora_dir first, then
# the runtime model dir, then the source checkout's `<repo_root>/models/`.
import hashlib as _hashlib
import json as _json
import os as _os
import shutil as _shutil
import sys as _sys
import threading as _threading
import time as _time
from dataclasses import dataclass
from dataclasses import replace as _dc_replace
from pathlib import Path

from daecore import envconf
from daecore.inference._locked_session import LockedSession
from daecore.inference.accelerator import (
    CUDA_RUNTIME_REQUIREMENT,
    DML_RUNTIME_REQUIREMENT,
)
from daecore.inference.sequence_budget import (
    MODERNBERT_CONTENT_TOKENIZER_SHA256,
    MODERNBERT_PAIR_TEMPLATE_SHA256,
    PRODUCTION_RERANK_PAIR_TOTAL_TOKENS,
    PRODUCTION_RERANK_SEQUENCE_PROFILE,
    RerankQueryOverflow,
    RerankSequenceProfile,
    content_tokenizer_fingerprint,
    rerank_contract_identity,
    tokenizer_identity_fingerprints,
    tokenizer_post_processor_fingerprint,
)
from daecore.observability import profile_io as _profile_io
from daecore.paths import models_home

_DML_LATENCY_WINDOW = 50
_DML_LATENCY_LIMIT_SECONDS = 3.0
_DML_SLOW_STREAK_TO_WARN = 3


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
    `[reranker].lora_dir` → `~/.daecore/models/gte-reranker-modernbert/`
    runtime dir → source-tree default -- named after the current default
    reranker bundle (`storage.DEFAULT_RERANKER_MODEL`) so a bare
    construction resolves real, currently-staged bytes rather than a stale
    bundle name.
    """
    from daecore.config.loader import installation_lora_dir

    explicit = installation_lora_dir('reranker')
    if explicit:
        return Path(explicit)
    runtime = models_home() / "gte-reranker-modernbert"
    if runtime.is_dir():
        return runtime
    return _source_tree_models_dir() / "gte-reranker-modernbert"


class RerankerProviderUnavailable(RuntimeError):
    """The registered reranker cannot realize its required provider."""

    degradation_code = "reranker-provider-unavailable"


class LoraOnnxReranker:
    """fastembed-shaped wrapper around a local ONNX cross-encoder."""

    # Never widen this default. Only a registered bundle may opt into an
    # independent long-context profile; an id or directory name is not proof
    # of architecture or tokenizer compatibility.
    def __init__(
        self,
        onnx_dir: str | Path | None = None,
        providers=None,
        max_length: int = 512,
        *,
        sequence_profile: RerankSequenceProfile | None = None,
        expected_content_tokenizer_sha256: str | None = None,
        weights_name: str | None = None,
        required_provider: str | None = None,
        include_cpu_control_provider: bool = False,
        batch_size: int = 16,
        length_sort: bool = False,
    ):
        # Trust-boundary note: same as `lora_embedder`. `onnx_dir` must
        # come from a trusted source — typically `[reranker].lora_dir` set
        # by the user in their own configuration authority. Don't point
        # this at third-party bundles you didn't produce or vet.
        requested_providers = list(providers or ["CPUExecutionProvider"])
        if required_provider is not None and required_provider not in requested_providers:
            raise RerankerProviderUnavailable(
                f"{required_provider} is unavailable; the registered reranker "
                "will be skipped"
            )
        if batch_size < 1:
            raise ValueError('reranker batch size must be positive')

        t = _time.perf_counter()
        import onnxruntime as ort
        from tokenizers import Tokenizer
        _emit_init('lora.imports', (_time.perf_counter() - t) * 1000)

        self.onnx_dir = str(
            Path(onnx_dir) if onnx_dir else _resolve_default_onnx_dir()
        )
        t = _time.perf_counter()
        # Padding ids remain bundle-owned. Registered profiles disable the
        # tokenizer.json's pair-wide truncation and perform both input bounds
        # explicitly before applying its post-processor.
        tokenizer_json = f"{self.onnx_dir}/tokenizer.json"
        self.tokenizer = Tokenizer.from_file(tokenizer_json)
        with open(tokenizer_json, encoding='utf-8') as f:
            tj = _json.load(f)
        padding_meta = tj.get('padding') or {}
        self._pad_id = padding_meta.get('pad_id', 0)
        self._pad_token = padding_meta.get('pad_token', '[PAD]')
        self._pad_type_id = padding_meta.get('pad_type_id', 0)
        self.sequence_profile = sequence_profile
        self.batch_size = int(batch_size)
        self.length_sort = bool(length_sort)
        self.required_provider = required_provider
        self.include_cpu_control_provider = bool(include_cpu_control_provider)
        self._slow_full_window_streak = 0
        self._slow_warning_emitted = False
        if expected_content_tokenizer_sha256 is not None:
            observed = content_tokenizer_fingerprint(tokenizer_json)
            if observed != expected_content_tokenizer_sha256:
                raise RuntimeError(
                    'reranker content tokenizer does not match the '
                    'registered bundle identity'
                )
        if sequence_profile is None:
            self.tokenizer.enable_truncation(max_length=max_length)
            self.tokenizer.enable_padding(
                pad_id=self._pad_id,
                pad_token=self._pad_token,
                pad_type_id=self._pad_type_id,
            )
        else:
            self.tokenizer.no_truncation()
            self.tokenizer.no_padding()
            measured_single = len(self.tokenizer.encode('').ids)
            measured_pair = len(self.tokenizer.encode('', '').ids)
            if (
                measured_single != sequence_profile.single_template_tokens
                or measured_pair != sequence_profile.pair_template_tokens
            ):
                raise RuntimeError(
                    'reranker tokenizer template costs do not match the '
                    'registered sequence profile'
                )
            config_path = Path(self.onnx_dir) / 'config.json'
            config = _json.loads(config_path.read_text(encoding='utf-8'))
            model_limit = config.get('max_position_embeddings')
            if (
                not isinstance(model_limit, int)
                or sequence_profile.pair_total_tokens > model_limit
            ):
                raise RuntimeError(
                    'registered reranker pair envelope exceeds the model limit'
                )
        _emit_init('lora.tokenizer', (_time.perf_counter() - t) * 1000)
        if weights_name is not None:
            weights_path = Path(self.onnx_dir) / weights_name
        else:
            # Unregistered and BYO bundles retain their existing lookup order.
            int8_path = Path(self.onnx_dir) / "model_int8.onnx"
            fp32_path = Path(self.onnx_dir) / "model.onnx"
            weights_path = int8_path if int8_path.exists() else fp32_path
        self.weights_path = str(weights_path)
        t = _time.perf_counter()
        from daecore.inference.providers import resident_session_options
        session_options = resident_session_options()
        if required_provider is not None:
            requested_providers = [required_provider]
            if include_cpu_control_provider:
                if 'CPUExecutionProvider' not in list(providers or []):
                    raise RerankerProviderUnavailable(
                        'the registered provider chain requires CPUExecutionProvider'
                    )
                requested_providers.append('CPUExecutionProvider')
            else:
                session_options.add_session_config_entry(
                    'session.disable_cpu_ep_fallback', '1',
                )
        if required_provider == 'DmlExecutionProvider':
            session_options.enable_mem_pattern = False
            session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            session = ort.InferenceSession(
                self.weights_path,
                sess_options=session_options,
                providers=requested_providers,
            )
        except Exception as exc:
            if required_provider is None:
                raise
            raise RerankerProviderUnavailable(
                f"{required_provider} could not create the registered "
                f"reranker session: {exc}"
            ) from exc
        self.session = LockedSession(session)
        _emit_init('lora.session_create', (_time.perf_counter() - t) * 1000)
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.max_length = (
            sequence_profile.pair_total_tokens
            if sequence_profile is not None
            else max_length
        )

    def _encode_query(self, query: str):
        """Encode and enforce the registered query-content envelope."""

        if self.sequence_profile is None:
            raise RuntimeError('independent query encoding requires a sequence profile')
        encoding = self.tokenizer.encode(query, add_special_tokens=False)
        limit = self.sequence_profile.query_content_tokens
        if len(encoding.ids) <= limit:
            return encoding
        action = self.sequence_profile.query_overflow_action
        if action == 'truncate-query':
            encoding.truncate(limit)
            return encoding
        raise RerankQueryOverflow(
            actual_tokens=len(encoding.ids),
            limit=limit,
            action=action,
        )

    def _encode_pair(self, query_encoding, passage: str):
        """Assemble one pair without allowing query tokens to consume passage."""

        if self.sequence_profile is None:
            raise RuntimeError('independent pair encoding requires a sequence profile')
        passage_encoding = self.tokenizer.encode(
            passage,
            add_special_tokens=False,
        )
        passage_encoding.truncate(self.sequence_profile.passage_content_tokens)
        pair = self.tokenizer.post_process(
            query_encoding,
            passage_encoding,
            add_special_tokens=True,
        )
        if len(pair.ids) > self.sequence_profile.pair_total_tokens:
            raise RuntimeError('reranker emitted an over-budget pair')
        return pair

    def _encode_registered_batch(self, query: str, passages: list[str]):
        query_encoding = self._encode_query(query)
        encodings = [
            self._encode_pair(query_encoding, passage)
            for passage in passages
        ]
        return self._pad_encodings(encodings)

    def _pad_encodings(self, encodings):
        padded_length = max(len(encoding.ids) for encoding in encodings)
        for encoding in encodings:
            encoding.pad(
                padded_length,
                pad_id=self._pad_id,
                pad_type_id=self._pad_type_id,
                pad_token=self._pad_token,
            )
        return encodings

    def _score_encodings(self, encodings) -> list[float]:
        import numpy as np

        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array(
            [e.attention_mask for e in encodings], dtype=np.int64,
        )
        feeds = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.array(
                [e.type_ids for e in encodings], dtype=np.int64,
            )
        outputs = self.session.run(None, feeds)
        try:
            logits = np.asarray(outputs[0])
        except IndexError as exc:
            raise RuntimeError("reranker returned the wrong score count") from exc
        if logits.ndim == 2 and logits.shape[1] == 1:
            logits = logits[:, 0]
        if logits.ndim != 1 or logits.shape[0] != len(encodings):
            raise RuntimeError("reranker returned the wrong score count")
        if not np.isfinite(logits).all():
            raise RuntimeError("reranker returned non-finite scores")
        return [float(score) for score in logits]

    def warmup_inputs(self, batch_size: int | None = None) -> tuple[str, list[str]]:
        """Return a deterministic batch that reaches the registered envelope."""

        batch_size = self.batch_size if batch_size is None else int(batch_size)

        if self.sequence_profile is None:
            query = 'warmup retrieval query'
            passage = 'Warmup context passage for local retrieval inference.'
        else:
            candidates = (' context', ' passage', ' retrieval', ' data', ' a')
            fill = next(
                (
                    value
                    for value in candidates
                    if len(
                        self.tokenizer.encode(
                            value,
                            add_special_tokens=False,
                        ).ids
                    ) == 1
                ),
                None,
            )
            if fill is None:
                raise RuntimeError('registered tokenizer has no warmup fill token')
            query = fill * self.sequence_profile.query_content_tokens
            passage = fill * self.sequence_profile.passage_content_tokens
        return query, [passage for _ in range(batch_size)]

    def rerank(self, query: str, passages, batch_size: int | None = None):
        """Yield one logit per passage (matches fastembed.TextCrossEncoder)."""
        passages = list(passages)
        if not passages:
            return
        batch_size = self.batch_size if batch_size is None else int(batch_size)
        if batch_size < 1:
            raise ValueError('reranker batch size must be positive')
        track_dml_latency = (
            self.required_provider == 'DmlExecutionProvider'
            and len(passages) == _DML_LATENCY_WINDOW
            and not self._slow_warning_emitted
        )
        started_at = _time.perf_counter() if track_dml_latency else 0.0

        if self.sequence_profile is not None and self.length_sort:
            query_encoding = self._encode_query(query)
            indexed = [
                (index, self._encode_pair(query_encoding, passage))
                for index, passage in enumerate(passages)
            ]
            indexed.sort(key=lambda item: (len(item[1].ids), item[0]))
            restored: list[float | None] = [None] * len(passages)
            for i in range(0, len(indexed), batch_size):
                batch = indexed[i:i + batch_size]
                encodings = self._pad_encodings([item[1] for item in batch])
                scores = self._score_encodings(encodings)
                for (original_index, _encoding), score in zip(
                    batch, scores, strict=True,
                ):
                    restored[original_index] = score
            if any(score is None for score in restored):
                raise RuntimeError('reranker failed to restore every score')
            if track_dml_latency:
                elapsed = _time.perf_counter() - started_at
                if elapsed > _DML_LATENCY_LIMIT_SECONDS:
                    self._slow_full_window_streak += 1
                else:
                    self._slow_full_window_streak = 0
                if self._slow_full_window_streak >= _DML_SLOW_STREAK_TO_WARN:
                    print(
                        'daecore: DirectML reranking is consistently slow '
                        f'(more than {_DML_LATENCY_LIMIT_SECONDS:.1f}s for '
                        f'{_DML_SLOW_STREAK_TO_WARN} consecutive '
                        f'{_DML_LATENCY_WINDOW}-candidate calls). DirectML '
                        'remains active; on NVIDIA hardware, switch with '
                        '`daecore update --accelerator cuda` if lower latency '
                        'is required.',
                        file=_sys.stderr,
                    )
                    self._slow_warning_emitted = True
            for score in restored:
                yield float(score)
            return

        for i in range(0, len(passages), batch_size):
            batch = passages[i:i + batch_size]
            # Pair-mode encoding: list of (query, passage) tuples. The
            # tokenizer's post-processor template (`A [SEP] B [SEP]` for
            # BERT, `<s> A </s></s> B </s>` for RoBERTa) lives inside
            # `tokenizer.json` and applies automatically.
            encs = (
                self._encode_registered_batch(query, batch)
                if self.sequence_profile is not None
                else self.tokenizer.encode_batch(
                    list(zip([query] * len(batch), batch, strict=False)),
                )
            )
            yield from self._score_encodings(encs)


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
    DEFAULT_BATCH_SIZE = 16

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

    @property
    def batch_size(self) -> int:
        value = getattr(self._gpu, 'batch_size', self.DEFAULT_BATCH_SIZE)
        value = self.DEFAULT_BATCH_SIZE if value is None else int(value)
        if value < 1:
            raise ValueError('reranker batch size must be positive')
        return value

    def rerank(self, query, passages, batch_size: int | None = DEFAULT_BATCH_SIZE):
        batch_size = self.batch_size if batch_size is None else int(batch_size)
        if batch_size < 1:
            raise ValueError('reranker batch size must be positive')
        if self._route() == "cpu":
            self._ensure_cpu()
            yield from self._cpu.rerank(query, passages, batch_size=batch_size)
        else:
            yield from self._gpu.rerank(query, passages, batch_size=batch_size)

    def warmup_inputs(self, batch_size: int | None = None) -> tuple[str, list[str]]:
        """Use backend geometry when available, else the ordinary probe shape."""

        batch_size = self.batch_size if batch_size is None else int(batch_size)
        if batch_size < 1:
            raise ValueError('reranker batch size must be positive')
        backend_inputs = getattr(self._gpu, 'warmup_inputs', None)
        if callable(backend_inputs):
            return backend_inputs(batch_size=batch_size)
        return (
            'warmup retrieval query',
            [
                'Warmup context passage for local retrieval inference.'
                for _ in range(batch_size)
            ],
        )

    def __getattr__(self, name: str):
        gpu = self.__dict__.get("_gpu")
        if gpu is None:
            raise AttributeError(name)
        return getattr(gpu, name)


def _gpu_dispatch_available(providers) -> bool:
    """True if the requested provider list includes a GPU provider."""
    if not providers:
        return False
    return any(p in providers for p in ("DmlExecutionProvider", "CUDAExecutionProvider"))


def _bundle_dir_for_model_id(model_id: str) -> Path:
    """Resolve a `daecore/<bundle-name>` reranker bundle directory."""
    return _source_tree_models_dir() / model_id[len("daecore/"):]


def _identity_with_sha256(material: dict[str, object]) -> dict[str, object]:
    encoded = _json.dumps(
        material,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return {**material, "sha256": _hashlib.sha256(encoded).hexdigest()}


@dataclass(frozen=True)
class RerankBundleSpec:
    """What to download to stand up a `daecore/<name>` reranker bundle on first
    use. The ONNX graph is flattened from the HF repo's `onnx/` subdir to the
    bundle root under its source basename."""

    bundle_id: str
    hf_repo: str
    onnx_file: str  # path within the HF repo; flattened to its basename
    revision: str   # immutable HF commit pin — never stage from a mutable `main`
    files: tuple[str, ...] = (
        "tokenizer.json", "config.json", "tokenizer_config.json",
        "special_tokens_map.json",
    )
    # Safe total-pair floor for unregistered BERT-family bundles. A registered
    # independent profile replaces this with its larger assembled-pair cap.
    max_seq_len: int = 512
    sequence_profile: RerankSequenceProfile | None = None
    content_tokenizer_sha256: str | None = None
    pair_template_sha256: str | None = None
    artifact_sha256: str | None = None
    precision: str | None = None
    required_provider: str | None = None
    include_cpu_control_provider: bool = False
    runtime_requirement: str | None = None
    batch_size: int = 16
    length_sort: bool = False
    serving_realizations: tuple[RerankBundleSpec, ...] = ()

    @property
    def local_onnx_file(self) -> str:
        return Path(self.onnx_file).name

    def serving_identity(self) -> dict[str, object]:
        return _identity_with_sha256({
            "schema": "daecore.rerank-serving-realization.v2",
            "artifact_sha256": self.artifact_sha256,
            "include_cpu_control_provider": self.include_cpu_control_provider,
            "batch_size": self.batch_size,
            "length_sort": self.length_sort,
            "onnx_file": self.onnx_file,
            "precision": self.precision,
            "required_provider": self.required_provider,
            "runtime_requirement": self.runtime_requirement,
        })

    def ranking_contract_identity(self) -> dict[str, object] | None:
        if self.sequence_profile is None:
            return None
        if not self.content_tokenizer_sha256 or not self.pair_template_sha256:
            raise ValueError('registered reranker sequence profile is incomplete')
        return rerank_contract_identity(
            profile=self.sequence_profile,
            reranker_model=self.hf_repo,
            reranker_revision=self.revision,
            content_tokenizer_sha256=str(self.content_tokenizer_sha256),
            pair_template_sha256=str(self.pair_template_sha256),
        )

    def passage_geometry_identity(self) -> dict[str, object] | None:
        """Return only the reranker fields that can change stored passages."""

        if self.sequence_profile is None:
            return None
        if not self.content_tokenizer_sha256:
            raise ValueError("registered reranker passage geometry is incomplete")
        return _identity_with_sha256(
            {
                "schema": "daecore.rerank-passage-geometry.v1",
                "content_tokenizer_sha256": self.content_tokenizer_sha256,
                "passage_total_tokens": self.sequence_profile.passage_total_tokens,
                "single_template_tokens": self.sequence_profile.single_template_tokens,
            }
        )

# Reranker bundles daecore stages on first use (download-on-demand keeps the
# wheel small). A `daecore/<name>` id NOT listed here must be supplied on disk
# (e.g. a private LoRA bundle via `[reranker].lora_dir`). The default
# off-the-shelf cross-encoder is served torch-free through the same
# LoraOnnxReranker path the LoRA bundles use.
#
_GTE_RERANKER_CUDA = RerankBundleSpec(
    bundle_id="daecore/gte-reranker-modernbert",
    hf_repo="Alibaba-NLP/gte-reranker-modernbert-base",
    onnx_file="onnx/model_fp16.onnx",
    revision="f7481e6055501a30fb19d090657df9ec1f79ab2c",
    max_seq_len=PRODUCTION_RERANK_PAIR_TOTAL_TOKENS,
    sequence_profile=PRODUCTION_RERANK_SEQUENCE_PROFILE,
    content_tokenizer_sha256=MODERNBERT_CONTENT_TOKENIZER_SHA256,
    pair_template_sha256=MODERNBERT_PAIR_TEMPLATE_SHA256,
    artifact_sha256=(
        "18acede2913b05211687cfd627d8b3d85bbb91ad36b44252263322760eb68d7b"
    ),
    precision="fp16",
    required_provider="CUDAExecutionProvider",
    runtime_requirement=CUDA_RUNTIME_REQUIREMENT,
    batch_size=4,
    length_sort=True,
)

_GTE_RERANKER_DIRECTML = _dc_replace(
    _GTE_RERANKER_CUDA,
    onnx_file="onnx/model.onnx",
    artifact_sha256=(
        "c6d3226502addbcd4d2cf273802957ebf8a2a6bf94037dcb9b1d95bfc01e5d93"
    ),
    precision="fp32",
    required_provider="DmlExecutionProvider",
    include_cpu_control_provider=True,
    runtime_requirement=DML_RUNTIME_REQUIREMENT,
    batch_size=8,
)
_GTE_RERANKER_CUDA = _dc_replace(
    _GTE_RERANKER_CUDA,
    serving_realizations=(_GTE_RERANKER_DIRECTML,),
)

RERANK_BUNDLE_SPECS: dict[str, RerankBundleSpec] = {
    "daecore/gte-reranker-modernbert": _GTE_RERANKER_CUDA,
}

_RERANK_STAGE_SENTINEL = ".staged-ok"
# Dedicated lock so a warmup thread and a first-search thread racing the same
# cold bundle can't write the dir concurrently. Never the daemon's locks.
_RERANK_STAGE_LOCK = _threading.Lock()
_RERANK_BUNDLE_VERIFICATION_CACHE: dict[str, tuple[object, ...]] = {}
_RERANK_BUNDLE_VERIFICATION_CACHE_LOCK = _threading.Lock()
_RERANK_TOKENIZER_VERIFICATION_CACHE: dict[
    str,
    tuple[tuple[object, ...], bool],
] = {}


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _bundle_verification_stamp(
    dest: Path,
    spec: RerankBundleSpec,
    identity: dict[str, object],
) -> tuple[object, ...] | None:
    files = (_RERANK_STAGE_SENTINEL, spec.local_onnx_file, *spec.files)
    stats: list[tuple[object, ...]] = []
    try:
        for filename in files:
            stat = (dest / filename).stat()
            stats.append((
                filename,
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            ))
    except OSError:
        return None
    identity_json = _json.dumps(
        identity,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return identity_json, *stats


def _bundle_stage_identity(spec: RerankBundleSpec) -> dict[str, object]:
    """Exact ranking contract and serving realization staged together."""

    return {
        "schema": "daecore.rerank-bundle-stage.v4",
        "bundle_id": spec.bundle_id,
        "revision": spec.revision,
        "artifact": {
            "local_file": spec.local_onnx_file,
            "sha256": spec.artifact_sha256,
            "source_file": spec.onnx_file,
        },
        "max_seq_len": spec.max_seq_len,
        "content_tokenizer_sha256": spec.content_tokenizer_sha256,
        "pair_template_sha256": spec.pair_template_sha256,
        "ranking_contract": spec.ranking_contract_identity(),
        "serving_realization": spec.serving_identity(),
    }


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


def _registered_tokenizer_staged_ok(dest: Path, spec: RerankBundleSpec) -> bool:
    """Verify registered tokenizer bytes without requiring the ONNX graph."""

    path = dest / "tokenizer.json"
    try:
        stat = path.stat()
    except OSError:
        return False
    stamp = (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
        spec.content_tokenizer_sha256,
        spec.pair_template_sha256,
    )
    cache_key = str(path.resolve())
    with _RERANK_BUNDLE_VERIFICATION_CACHE_LOCK:
        cached = _RERANK_TOKENIZER_VERIFICATION_CACHE.get(cache_key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
    try:
        content_sha256, template_sha256 = tokenizer_identity_fingerprints(path)
        valid = (
            content_sha256 == spec.content_tokenizer_sha256
            and template_sha256 == spec.pair_template_sha256
        )
    except (OSError, TypeError, ValueError):
        valid = False
    with _RERANK_BUNDLE_VERIFICATION_CACHE_LOCK:
        if len(_RERANK_TOKENIZER_VERIFICATION_CACHE) >= 16:
            _RERANK_TOKENIZER_VERIFICATION_CACHE.clear()
        _RERANK_TOKENIZER_VERIFICATION_CACHE[cache_key] = (stamp, valid)
    return valid


def resolve_staged_reranker_tokenizer(model_id: str) -> Path | None:
    """Return a verified registered tokenizer already present on this host."""

    spec = RERANK_BUNDLE_SPECS.get(model_id)
    if spec is None:
        return None
    dest = _bundle_dir_for_model_id(model_id)
    tokenizer = dest / "tokenizer.json"
    return tokenizer if _registered_tokenizer_staged_ok(dest, spec) else None


def stage_reranker_tokenizer(model_id: str) -> Path | None:
    """Stage only registered tokenizer bytes needed by passage geometry."""

    spec = RERANK_BUNDLE_SPECS.get(model_id)
    if spec is None:
        return None
    existing = resolve_staged_reranker_tokenizer(model_id)
    if existing is not None:
        return existing
    dest = _bundle_dir_for_model_id(model_id)
    if envconf.get("DAECORE_MODELS_READ_ONLY"):
        raise RuntimeError(
            f"reranker tokenizer is missing or invalid in read-only model home: {dest}"
        )
    with _RERANK_STAGE_LOCK:
        existing = resolve_staged_reranker_tokenizer(model_id)
        if existing is not None:
            return existing
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:  # pragma: no cover - fastembed dependency
            raise RuntimeError(
                "huggingface_hub is required to stage the reranker tokenizer"
            ) from exc
        from daecore.inference.model_registry import quiet_hub_progress

        _os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        dest.mkdir(parents=True, exist_ok=True)
        scratch = _stage_scratch_cache(dest)
        scratch.mkdir(parents=True, exist_ok=True)
        with quiet_hub_progress():
            source = Path(
                hf_hub_download(
                    spec.hf_repo,
                    "tokenizer.json",
                    revision=spec.revision,
                    cache_dir=str(scratch),
                )
            )
        temporary = dest / f".tokenizer.json.{_os.getpid()}.tmp"
        try:
            _shutil.copy2(source, temporary)
            content_sha256, template_sha256 = tokenizer_identity_fingerprints(temporary)
            if (
                content_sha256 != spec.content_tokenizer_sha256
                or template_sha256 != spec.pair_template_sha256
            ):
                raise RuntimeError(
                    f"staging reranker {model_id}: tokenizer identity mismatch"
                )
            _os.replace(temporary, dest / "tokenizer.json")
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        _drop_stage_scratch_cache(dest)
        verified = resolve_staged_reranker_tokenizer(model_id)
        if verified is None:
            raise RuntimeError(
                f"staging reranker {model_id}: tokenizer verification failed"
            )
        return verified


def _bundle_staged_ok(dest: Path, spec: RerankBundleSpec) -> bool:
    """True only when the marker and staged bytes match the registered identity."""
    sentinel = dest / _RERANK_STAGE_SENTINEL
    if not sentinel.is_file():
        return False
    try:
        recorded = _json.loads(sentinel.read_text(encoding="utf-8"))
        current_identity = _bundle_stage_identity(spec)
    except (OSError, ValueError):
        return False
    if recorded != current_identity:
        return False
    complete = all(
        (dest / f).is_file()
        for f in (spec.local_onnx_file, *spec.files)
    )
    if not complete:
        return False
    cache_key = str(dest.resolve())
    stamp = _bundle_verification_stamp(dest, spec, current_identity)
    if stamp is None:
        return False
    with _RERANK_BUNDLE_VERIFICATION_CACHE_LOCK:
        if _RERANK_BUNDLE_VERIFICATION_CACHE.get(cache_key) == stamp:
            return True
    try:
        if (
            spec.artifact_sha256 is not None
            and _sha256(dest / spec.local_onnx_file) != spec.artifact_sha256
        ):
            return False
        tokenizer_path = dest / "tokenizer.json"
        if (
            spec.content_tokenizer_sha256 is not None
            and spec.pair_template_sha256 is not None
        ):
            observed_content, observed_template = tokenizer_identity_fingerprints(
                tokenizer_path
            )
            if observed_content != spec.content_tokenizer_sha256:
                return False
            if observed_template != spec.pair_template_sha256:
                return False
        else:
            if (
                spec.content_tokenizer_sha256 is not None
                and content_tokenizer_fingerprint(tokenizer_path)
                != spec.content_tokenizer_sha256
            ):
                return False
            if (
                spec.pair_template_sha256 is not None
                and tokenizer_post_processor_fingerprint(tokenizer_path)
                != spec.pair_template_sha256
            ):
                return False
    except (OSError, TypeError, ValueError):
        return False
    verified_stamp = _bundle_verification_stamp(dest, spec, current_identity)
    if verified_stamp != stamp:
        return False
    with _RERANK_BUNDLE_VERIFICATION_CACHE_LOCK:
        if len(_RERANK_BUNDLE_VERIFICATION_CACHE) >= 16:
            _RERANK_BUNDLE_VERIFICATION_CACHE.clear()
        _RERANK_BUNDLE_VERIFICATION_CACHE[cache_key] = verified_stamp
    return True


def _stage_rerank_bundle(spec: RerankBundleSpec, dest: Path) -> Path:
    """Download the spec's ONNX graph + tokenizer/config into `dest` (flat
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
                (spec.onnx_file, spec.local_onnx_file),
                *((f, f) for f in spec.files)
            ):
                src = hf_hub_download(
                    spec.hf_repo, repo_file, revision=spec.revision,
                    cache_dir=str(scratch),
                )
                out = dest / local_name
                _shutil.copy2(src, out)
                source_sha256 = _sha256(Path(src))
                staged_sha256 = _sha256(out)
                if staged_sha256 != source_sha256:
                    raise RuntimeError(
                        f"staging reranker {spec.bundle_id}: checksum mismatch on "
                        f"{local_name}; refusing to mark the bundle ready"
                    )
                if (
                    local_name == spec.local_onnx_file
                    and spec.artifact_sha256 is not None
                    and staged_sha256 != spec.artifact_sha256
                ):
                    raise RuntimeError(
                        f"staging reranker {spec.bundle_id}: registered artifact "
                        "checksum mismatch; refusing to mark the bundle ready"
                    )
        # Validate the FULL set landed before writing the sentinel — an
        # unguarded sentinel on a partial download caches an unusable bundle.
        missing = [
            f
            for f in (spec.local_onnx_file, *spec.files)
            if not (dest / f).is_file()
        ]
        if missing:
            raise RuntimeError(
                f"staging reranker {spec.bundle_id} is incomplete — missing {missing}; "
                "refusing to mark the bundle ready"
            )
        if spec.content_tokenizer_sha256 is not None:
            observed_tokenizer = content_tokenizer_fingerprint(
                dest / 'tokenizer.json'
            )
            if observed_tokenizer != spec.content_tokenizer_sha256:
                raise RuntimeError(
                    f"staging reranker {spec.bundle_id}: content tokenizer "
                    "does not match the registered profile"
                )
        if spec.pair_template_sha256 is not None:
            observed_template = tokenizer_post_processor_fingerprint(
                dest / 'tokenizer.json'
            )
            if observed_template != spec.pair_template_sha256:
                raise RuntimeError(
                    f"staging reranker {spec.bundle_id}: pair template "
                    "does not match the registered profile"
                )
        (dest / _RERANK_STAGE_SENTINEL).write_text(
            _json.dumps(
                _bundle_stage_identity(spec),
                ensure_ascii=False,
                separators=(',', ':'),
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        # A profile replacement may leave the superseded graph beside the
        # active one. Remove only known generated model artifacts after the
        # new sentinel is durable; tokenizer/config inputs remain untouched.
        for stale_name in ("model_int8.onnx", "model_fp16.onnx", "model.onnx"):
            if stale_name == spec.local_onnx_file:
                continue
            try:
                (dest / stale_name).unlink(missing_ok=True)
            except OSError:
                pass
        # Sentinel written, so every artifact is present and checksum-verified:
        # the scratch cache is now pure duplication. Dropping it only here
        # keeps download resume available for every attempt that failed.
        _drop_stage_scratch_cache(dest)
    return dest


def _select_serving_realization(
    primary: RerankBundleSpec,
    providers,
) -> RerankBundleSpec:
    """Select one release-fixed realization for the requested provider."""

    requested = list(providers or [])
    if primary.required_provider is None or primary.required_provider in requested:
        return primary
    for realization in primary.serving_realizations:
        if realization.required_provider in requested:
            return realization
    raise RerankerProviderUnavailable(
        f"{primary.required_provider} is unavailable; the registered "
        "reranker will be skipped"
    )


def _construct_registered(
    model_id: str,
    spec: RerankBundleSpec,
    providers,
) -> LoraOnnxReranker:
    """Stage and construct one registered serving realization.

    Verifies the pinned runtime, constructs the selected provider chain, then
    stamps the ranking-contract and serving-realization identities.
    """

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RerankerProviderUnavailable(
            f"{spec.required_provider} runtime is unavailable; the registered "
            "reranker will be skipped"
        ) from exc
    if spec.runtime_requirement:
        observed_version = str(getattr(ort, "__version__", "unknown"))
        expected_version = spec.runtime_requirement.rsplit("==", 1)[-1]
        if observed_version != expected_version:
            provider_mode = {
                "CUDAExecutionProvider": "cuda",
                "DmlExecutionProvider": "dml",
            }.get(spec.required_provider)
            repair = (
                f"daecore update --accelerator {provider_mode}"
                if provider_mode is not None
                else "daecore update"
            )
            raise RerankerProviderUnavailable(
                f"{spec.required_provider} reranking is unavailable because the installed "
                f"ONNX Runtime version is {observed_version}; the supported "
                f"version is {expected_version}. Upgrade and verify it with:\n\n"
                f"  {repair}"
            )
    if spec.required_provider == "CUDAExecutionProvider":
        # One process-wide, lock-protected preload path owns CUDA DLL setup.
        # Session construction below remains the authoritative failure surface.
        from daecore.inference.providers import _ensure_cuda_ready
        _ensure_cuda_ready(["CUDAExecutionProvider"])
    onnx_dir = _stage_rerank_bundle(spec, _bundle_dir_for_model_id(model_id))
    result = LoraOnnxReranker(
        onnx_dir=onnx_dir,
        providers=providers,
        max_length=spec.max_seq_len,
        sequence_profile=spec.sequence_profile,
        expected_content_tokenizer_sha256=spec.content_tokenizer_sha256,
        weights_name=spec.local_onnx_file,
        required_provider=spec.required_provider,
        include_cpu_control_provider=spec.include_cpu_control_provider,
        batch_size=spec.batch_size,
        length_sort=spec.length_sort,
    )
    required = spec.required_provider
    realized = list(result.session.get_providers())
    if required is not None and required not in realized:
        raise RerankerProviderUnavailable(
            f"{required} was requested but the ONNX session fell back to "
            f"{realized}; the registered reranker will be skipped"
        )
    ranking_contract = spec.ranking_contract_identity()
    serving_realization = spec.serving_identity()
    if ranking_contract is None:
        raise RuntimeError("registered reranker has no ranking contract identity")
    result.ranking_contract_sha256 = str(ranking_contract["sha256"])
    result.serving_realization_sha256 = str(serving_realization["sha256"])
    return result


def make_reranker(providers=None, model_id: str | None = None):
    """Return a reranker for `model_id` (defaults to `storage.RERANKER_MODEL`).

    Routes `daecore/<bundle-name>` ids to LoraOnnxReranker against
    `<repo>/models/<bundle-name>/`; else falls back to
    fastembed.TextCrossEncoder.

    The registered default serves one release-fixed CUDA or DirectML
    realization and verifies its pinned runtime, graph hash, and realized
    provider. Adaptive GPU-to-CPU routing remains available to
    custom or unregistered rerankers when `providers` requests a GPU provider.
    `DAECORE_RERANK_GPU_THRESHOLD=0` disables the adaptive layer; the call
    routes straight to the GPU session every time.

    `[reranker].lora_dir` overrides bundle resolution wholesale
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
    bundle_spec = None
    if effective.startswith("daecore/"):
        from daecore.config.loader import installation_lora_dir

        env_dir = installation_lora_dir('reranker')
        if env_dir:
            # User-provided bundle path — trust it, don't stage over it.
            # `effective`'s id string does NOT describe the bytes at this
            # path (a BYO directory can hold any architecture regardless of
            # the id it's served under), so `bundle_spec` stays None below
            # -- LoraOnnxReranker's own architecture-safe default applies;
            # the id alone must never imply ModernBERT.
            onnx_dir: Path | str = env_dir
        else:
            # Auto-resolved bundle: stage a known off-the-shelf bundle on first
            # use (download-on-demand) so a fresh install can serve it without a
            # pre-placed 140 MB binary. Unknown ids pass through untouched, and
            # `bundle_spec` is None for them too -- only a bundle daecore
            # vetted itself (RERANK_BUNDLE_SPECS) is trusted to want the
            # shared ModernBERT dense budget instead of LoraOnnxReranker's
            # own conservative default.
            bundle_spec = RERANK_BUNDLE_SPECS.get(effective)
            if bundle_spec is not None:
                # Admission first: the release-fixed realization selected for
                # the requested provider is staged and constructed by
                # `_construct_registered` on the registered fast path below.
                bundle_spec = _select_serving_realization(
                    bundle_spec, providers,
                )
            else:
                onnx_dir = _bundle_dir_for_model_id(effective)

        if bundle_spec is None:
            def factory(p):
                # Unknown ids and BYO directories keep the constructor's
                # conservative 512-token pair-wide default.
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

    if branch == 'lora' and bundle_spec is not None:
        # The registered default is one selected release-fixed profile. It must
        # neither enter the adaptive CPU path nor accept a provider chain that
        # is absent from its serving identity.
        t = _time.perf_counter()
        result = _construct_registered(effective, bundle_spec, providers)
        _emit_init('factory_call', (_time.perf_counter() - t) * 1000)
        _emit_init('total', (_time.perf_counter() - t_total) * 1000)
        return result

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
