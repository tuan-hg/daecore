"""Release-managed ONNX cross-encoder reranker for Daecore retrieval.

The historical module name is retained until the planned repository-wide
module reorganization. The production interface serves only the pinned
Daecore reranker manifest through ``make_reranker``.

Output: raw classification logits (not sigmoid) — same convention as
fastembed's reranker. Higher = more relevant.

Tokenization uses the lightweight Rust `tokenizers` library directly. An
registered profile bounds query and passage content independently before
applying the tokenizer's pair template.
"""
# This path serves ONNX cross-encoders torch-free, and it is the DEFAULT
# reranker path: ``storage.DEFAULT_RERANKER_MODEL = daecore/gte-reranker-modernbert``
# ships active, staged on first use from a pinned, checksum-verified HF revision
# (``RERANK_BUNDLE_SPECS``). The registered default has release-fixed CUDA
# FP16 and DirectML FP32 realizations. When neither provider is available the
# searcher serves fusion order. No user-selected graph or unqualified CPU
# fallback participates in this interface.
from __future__ import annotations

# The direct-constructor fallback is legacy test/evaluation plumbing only;
# production always passes a verified managed directory.
import hashlib as _hashlib
import json as _json
import sys as _sys
import threading as _threading
import time as _time
from dataclasses import dataclass
from dataclasses import replace as _dc_replace
from pathlib import Path

from daecore import envconf
from daecore._atomic_file import _replace_with_retry
from daecore.inference._locked_session import LockedSession
from daecore.inference.accelerator import (
    CUDA_RUNTIME_REQUIREMENT,
    DML_RUNTIME_REQUIREMENT,
)
from daecore.inference.directml_worker import create_resident_session
from daecore.inference.model.assets import (
    ArtifactFile,
    ManagedBundle,
    ModelAssetsReadOnly,
    _quiet_hub_noise,
    artifact_path,
    artifact_verified,
    bundle_ready,
    bundle_staging_dir,
    file_sha256,
    model_stage_lock,
    quiet_hub_progress,
    read_only_model_home,
    stage_managed_bundle,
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
# Reranking is optional serving work. A native-provider restart must never
# consume the MCP call's full 30-second deadline: fail this one stage within a
# generous multiple of the normal full-window target and let retrieval return
# the already-computed fusion order. Bulk embedding and classification retain
# their one crash retry because they do not sit on the interactive recall path.
_DML_OPERATION_TIMEOUT_SECONDS = 10.0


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


def _resolve_default_onnx_dir() -> Path:
    """Legacy direct-constructor fallback; production always passes a managed dir."""
    return models_home() / "gte-reranker-modernbert"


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
        # Production callers pass a directory produced by the exact managed
        # manifest. Direct construction remains an internal evaluation seam.
        requested_providers = list(providers or ["CPUExecutionProvider"])
        if required_provider is not None and required_provider not in requested_providers:
            raise RerankerProviderUnavailable(
                f"{required_provider} is unavailable; the registered reranker "
                "will be skipped"
            )
        if batch_size < 1:
            raise ValueError('reranker batch size must be positive')

        t = _time.perf_counter()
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
        if required_provider is not None:
            requested_providers = [required_provider]
            if include_cpu_control_provider:
                if 'CPUExecutionProvider' not in list(providers or []):
                    raise RerankerProviderUnavailable(
                        'the registered provider chain requires CPUExecutionProvider'
                    )
                requested_providers.append('CPUExecutionProvider')
        try:
            session = create_resident_session(
                self.weights_path,
                providers=requested_providers,
                disable_cpu_fallback=(
                    required_provider is not None
                    and not include_cpu_control_provider
                ),
                retry_on_crash=(required_provider != 'DmlExecutionProvider'),
                operation_timeout_sec=(
                    _DML_OPERATION_TIMEOUT_SECONDS
                    if required_provider == 'DmlExecutionProvider'
                    else None
                ),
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


def _gpu_dispatch_available(providers) -> bool:
    """True if the requested provider list includes a GPU provider."""
    if not providers:
        return False
    return any(p in providers for p in ("DmlExecutionProvider", "CUDAExecutionProvider"))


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
    """One serving realization of a `daecore/<name>` reranker bundle: the exact
    registered artifact set it downloads plus the provider chain it serves on.
    The ONNX graph is flattened from the HF repo's `onnx/` subdir to the
    bundle root under its source basename."""

    bundle_id: str
    hf_repo: str
    onnx_file: str  # path within the HF repo; flattened to its basename
    revision: str   # immutable HF commit pin — never stage from a mutable `main`
    # Complete registered manifest for THIS realization (graph + tokenizer +
    # config files) with exact byte counts and digests. Realizations that
    # select different graphs therefore have different manifests, and the
    # shared managed layer keeps their bundles in different directories.
    artifacts: tuple[ArtifactFile, ...] = ()
    # Safe total-pair floor for unregistered BERT-family bundles. A registered
    # independent profile replaces this with its larger assembled-pair cap.
    max_seq_len: int = 512
    sequence_profile: RerankSequenceProfile | None = None
    content_tokenizer_sha256: str | None = None
    pair_template_sha256: str | None = None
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

    @property
    def artifact_sha256(self) -> str | None:
        """The registered graph's source digest, from the artifact manifest."""
        for item in self.artifacts:
            if item.local_path == self.local_onnx_file:
                return item.source_sha256
        return None

    @property
    def realization(self) -> str | None:
        """Short realization key for status output, e.g. ``cuda-fp16``."""
        if self.required_provider is None:
            return None
        provider = {
            "CUDAExecutionProvider": "cuda",
            "DmlExecutionProvider": "dml",
            "CPUExecutionProvider": "cpu",
        }.get(self.required_provider, self.required_provider.lower())
        return f"{provider}-{self.precision}" if self.precision else provider

    def managed_bundle(self) -> ManagedBundle:
        if not self.artifacts:
            raise ValueError(
                f"reranker bundle {self.bundle_id} has no registered artifact manifest"
            )
        return ManagedBundle(
            bundle=self.bundle_id.removeprefix("daecore/"),
            hf_repo=self.hf_repo,
            revision=self.revision,
            artifacts=self.artifacts,
        )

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

# Release reranker realizations staged on first use (download-on-demand keeps
# the wheel small). The historical class/module name remains until the wider
# repository-structure refactor, but no private LoRA or unregistered model
# path reaches it in the supported runtime.
#
# Companion files every realization of the default reranker shares. The graph
# artifact differs per realization, so each realization's complete manifest —
# and therefore its managed bundle directory — is distinct.
_GTE_RERANKER_COMPANIONS: tuple[ArtifactFile, ...] = (
    ArtifactFile(
        "config.json", "config.json",
        "c9316ff715158502dad782f35454eee18de984160618dc30afe7508feb46b7ce",
        1_333,
    ),
    ArtifactFile(
        "tokenizer.json", "tokenizer.json",
        "2aea6ff4701d063e7e029b6be695a1659f2caaa2ae4fb0e8b18285818271becd",
        3_583_499,
    ),
    ArtifactFile(
        "tokenizer_config.json", "tokenizer_config.json",
        "626c86908d7c711f93b0feffd8657b782cc2727b391f9be190240e8cafb626d5",
        21_031,
    ),
    ArtifactFile(
        "special_tokens_map.json", "special_tokens_map.json",
        "ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049",
        694,
    ),
)

_GTE_RERANKER_CUDA = RerankBundleSpec(
    bundle_id="daecore/gte-reranker-modernbert",
    hf_repo="Alibaba-NLP/gte-reranker-modernbert-base",
    onnx_file="onnx/model_fp16.onnx",
    revision="f7481e6055501a30fb19d090657df9ec1f79ab2c",
    artifacts=(
        ArtifactFile(
            "onnx/model_fp16.onnx", "model_fp16.onnx",
            "18acede2913b05211687cfd627d8b3d85bbb91ad36b44252263322760eb68d7b",
            299_592_530,
        ),
        *_GTE_RERANKER_COMPANIONS,
    ),
    max_seq_len=PRODUCTION_RERANK_PAIR_TOTAL_TOKENS,
    sequence_profile=PRODUCTION_RERANK_SEQUENCE_PROFILE,
    content_tokenizer_sha256=MODERNBERT_CONTENT_TOKENIZER_SHA256,
    pair_template_sha256=MODERNBERT_PAIR_TEMPLATE_SHA256,
    precision="fp16",
    required_provider="CUDAExecutionProvider",
    # ONNX Runtime keeps this graph's shape-assembly and mask nodes on CPU
    # under CUDA (Concat/Gather/Unsqueeze/Equal/Where over tiny int64
    # values) and refuses a provider-only session outright. The CPU entry
    # is the same shape/control allowance DirectML declares; candidate
    # preparation profiles the graph to prove substantive work stays on CUDA.
    include_cpu_control_provider=True,
    runtime_requirement=CUDA_RUNTIME_REQUIREMENT,
    batch_size=4,
    length_sort=True,
)

_GTE_RERANKER_DIRECTML = _dc_replace(
    _GTE_RERANKER_CUDA,
    onnx_file="onnx/model.onnx",
    artifacts=(
        ArtifactFile(
            "onnx/model.onnx", "model.onnx",
            "c6d3226502addbcd4d2cf273802957ebf8a2a6bf94037dcb9b1d95bfc01e5d93",
            598_803_940,
        ),
        *_GTE_RERANKER_COMPANIONS,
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

# In-process memo for tokenizer identity checks: chunk-geometry paths may
# re-probe the registered tokenizer often, and re-fingerprinting a multi-MB
# JSON per probe is avoidable. The stat stamp guards only this process's memo;
# a fresh process always re-fingerprints once.
_RERANK_TOKENIZER_VERIFICATION_CACHE: dict[
    str,
    tuple[tuple[object, ...], bool],
] = {}
_RERANK_TOKENIZER_VERIFICATION_CACHE_LOCK = _threading.Lock()


def _tokenizer_artifact(spec: RerankBundleSpec) -> ArtifactFile | None:
    return next(
        (item for item in spec.artifacts if item.local_path == "tokenizer.json"),
        None,
    )


def _registered_tokenizer_staged_ok(dest: Path, spec: RerankBundleSpec) -> bool:
    """Verify registered tokenizer bytes without requiring the ONNX graph.

    Exact evidence: the registered artifact byte count and digest plus both
    tokenizer identity fingerprints. Memoized in-process behind a file-identity
    stamp so chunk-geometry probes stay cheap."""

    tokenizer_artifact = _tokenizer_artifact(spec)
    if tokenizer_artifact is None:
        return False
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
    with _RERANK_TOKENIZER_VERIFICATION_CACHE_LOCK:
        cached = _RERANK_TOKENIZER_VERIFICATION_CACHE.get(cache_key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
    try:
        valid = artifact_verified(dest, tokenizer_artifact)
        if valid:
            content_sha256, template_sha256 = tokenizer_identity_fingerprints(path)
            valid = (
                content_sha256 == spec.content_tokenizer_sha256
                and template_sha256 == spec.pair_template_sha256
            )
    except (OSError, TypeError, ValueError):
        valid = False
    with _RERANK_TOKENIZER_VERIFICATION_CACHE_LOCK:
        if len(_RERANK_TOKENIZER_VERIFICATION_CACHE) >= 16:
            _RERANK_TOKENIZER_VERIFICATION_CACHE.clear()
        _RERANK_TOKENIZER_VERIFICATION_CACHE[cache_key] = (stamp, valid)
    return valid


def resolve_staged_reranker_tokenizer(model_id: str) -> Path | None:
    """Return a verified registered tokenizer already present on this host.

    Every realization shares the same tokenizer bytes, so whichever
    realization's managed bundle holds a verified copy serves the geometry
    path — no realization selection and no download."""

    spec = RERANK_BUNDLE_SPECS.get(model_id)
    if spec is None:
        return None
    for realization in (spec, *spec.serving_realizations):
        dest = realization.managed_bundle().dir()
        if _registered_tokenizer_staged_ok(dest, realization):
            return dest / "tokenizer.json"
    return None


def stage_reranker_tokenizer(model_id: str) -> Path | None:
    """Stage only registered tokenizer bytes needed by passage geometry.

    Targets the primary realization's managed bundle directory; a later full
    stage of that realization skips the already-verified tokenizer artifact."""

    spec = RERANK_BUNDLE_SPECS.get(model_id)
    if spec is None:
        return None
    existing = resolve_staged_reranker_tokenizer(model_id)
    if existing is not None:
        return existing
    tokenizer_artifact = _tokenizer_artifact(spec)
    if tokenizer_artifact is None:
        return None
    dest = spec.managed_bundle().dir()
    if read_only_model_home():
        raise ModelAssetsReadOnly(
            f"reranker tokenizer is missing or invalid in read-only model home: {dest}"
        )
    with model_stage_lock(dest):
        existing = resolve_staged_reranker_tokenizer(model_id)
        if existing is not None:
            return existing
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:  # pragma: no cover - fastembed dependency
            raise RuntimeError(
                "huggingface_hub is required to stage the reranker tokenizer"
            ) from exc
        # Telemetry/symlink noise off, progress silence SCOPED: a quiet stage
        # must not plant the sticky progress opt-out the interactive policy
        # reads as operator intent (see `quiet_hub_download`).
        _quiet_hub_noise()
        dest.mkdir(parents=True, exist_ok=True)
        staging = bundle_staging_dir(dest)
        staging.mkdir(parents=True, exist_ok=True)
        with quiet_hub_progress():
            fetched = Path(
                hf_hub_download(
                    spec.hf_repo,
                    tokenizer_artifact.source_path,
                    revision=spec.revision,
                    local_dir=str(staging),
                )
            )
        try:
            if (
                fetched.stat().st_size != tokenizer_artifact.download_bytes
                or file_sha256(fetched) != tokenizer_artifact.source_sha256
            ):
                raise RuntimeError(
                    f"staging reranker {model_id}: tokenizer bytes do not match "
                    "the registered source identity"
                )
            content_sha256, template_sha256 = tokenizer_identity_fingerprints(fetched)
            if (
                content_sha256 != spec.content_tokenizer_sha256
                or template_sha256 != spec.pair_template_sha256
            ):
                raise RuntimeError(
                    f"staging reranker {model_id}: tokenizer identity mismatch"
                )
        except Exception:
            fetched.unlink(missing_ok=True)
            raise
        target = artifact_path(dest, tokenizer_artifact.local_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Retried: a concurrent verification reader holding the published
        # file open makes a bare os.replace fail with PermissionError on
        # Windows.
        _replace_with_retry(fetched, target)
        verified = resolve_staged_reranker_tokenizer(model_id)
        if verified is None:
            raise RuntimeError(
                f"staging reranker {model_id}: tokenizer verification failed"
            )
        # This sibling is shared with the full realization stage. It may hold
        # a complete graph downloaded just before an interrupted publication,
        # not only a `*.incomplete` transfer. Tokenizer-only preparation never
        # owns enough evidence to delete it; the full bundle stage cleans the
        # sibling after successful publication.
        return verified


def rerank_bundle_ready(spec: RerankBundleSpec) -> bool:
    """True when this realization's managed bundle verifies on disk."""
    try:
        return bundle_ready(spec.managed_bundle())
    except ValueError:
        return False


def _verify_reranker_tokenizer_identity(spec: RerankBundleSpec, dest: Path) -> None:
    """Registered tokenizer fingerprints, checked after byte verification."""
    tokenizer_path = dest / "tokenizer.json"
    if spec.content_tokenizer_sha256 is not None:
        if (
            content_tokenizer_fingerprint(tokenizer_path)
            != spec.content_tokenizer_sha256
        ):
            raise RuntimeError(
                f"staging reranker {spec.bundle_id}: content tokenizer "
                "does not match the registered profile"
            )
    if spec.pair_template_sha256 is not None:
        if (
            tokenizer_post_processor_fingerprint(tokenizer_path)
            != spec.pair_template_sha256
        ):
            raise RuntimeError(
                f"staging reranker {spec.bundle_id}: pair template "
                "does not match the registered profile"
            )


def _stage_rerank_bundle(spec: RerankBundleSpec, *, wait: bool = True) -> Path:
    """Deliver this realization's registered artifacts through the shared
    managed layer: pinned immutable revision, exact per-file verification,
    cross-process locking, resumable staging, sentinel-last publication.

    Each realization owns a distinct managed bundle directory, so staging the
    CUDA graph never disturbs a staged DirectML bundle (or vice versa) and a
    provider switch that returns later still finds its bytes on disk.
    Stays quiet even on an attached terminal: the reranker stages on serving
    paths whose progress rendering the caller owns."""
    return stage_managed_bundle(
        spec.managed_bundle(),
        wait=wait,
        quiet=True,
        verify_extra=lambda dest: _verify_reranker_tokenizer_identity(spec, dest),
        label=f"reranker {spec.bundle_id}",
    )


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
    *,
    wait: bool = True,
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
    onnx_dir = _stage_rerank_bundle(spec, wait=wait)
    # Claim immediately after staging releases its lock. If collection wins
    # this race, the claim fails before session construction; if the claim
    # wins, the graph stays protected throughout construction and serving.
    from daecore.inference.model.cache import record_runtime_bundle

    record_runtime_bundle(spec.managed_bundle(), wait=wait)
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
    result.model_manifest_sha256 = spec.managed_bundle().manifest_sha256
    return result


def make_reranker(
    providers=None,
    model_id: str | None = None,
    *,
    wait: bool = True,
):
    """Construct the release-fixed reranker realization for ``providers``.

    Deadline-bound serving callers pass ``wait=False`` so another process's
    first download becomes a fast fusion-only retry instead of a blocked tool
    call. Preparation and build callers retain the waiting default.
    """
    t_total = _time.perf_counter()
    _emit_init('entry')
    from daecore import storage
    effective = model_id or storage.RERANKER_MODEL
    t = _time.perf_counter()
    storage._check_model_allowed(effective, storage.ALLOWED_RERANKER_MODELS, 'reranker')
    _emit_init('provider_check', (_time.perf_counter() - t) * 1000)
    primary = RERANK_BUNDLE_SPECS.get(effective)
    if primary is None:
        raise ValueError(
            f"reranker model {effective!r} is not registered by this Daecore release"
        )
    bundle_spec = _select_serving_realization(primary, providers)

    # State line so traces grep cleanly: which branch + provider list.
    _profile_io.profile_write(
        f"daecore profile: rerank_init.state branch=managed "
        f"model={effective} providers={providers or ['CPU']} "
        f"gpu_available={_gpu_dispatch_available(providers)}"
    )

    # The registered default is one selected release-fixed profile. It never
    # enters the custom adaptive-routing path or accepts an unpinned CPU graph.
    t = _time.perf_counter()
    result = _construct_registered(effective, bundle_spec, providers, wait=wait)
    _emit_init('factory_call', (_time.perf_counter() - t) * 1000)
    _emit_init('total', (_time.perf_counter() - t_total) * 1000)
    return result
