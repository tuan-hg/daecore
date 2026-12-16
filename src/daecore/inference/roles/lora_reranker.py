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

from __future__ import annotations

import hashlib as _hashlib
import json as _json
import threading as _threading
import time as _time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path

from daecore import envconf
from daecore._exclusive_lock import ExecutionQueueLockError
from daecore.file_hash import sha256_file
from daecore.filesystem_walk import physical_path
from daecore.inference import vulkan_scorer
from daecore.inference.batch_geometry import (
    RealizationGeometry,
    SessionGeometry,
    padded_length,
)
from daecore.inference.execution import (
    declining,
    inference_batch,
    operation_seconds,
    request_lock,
    start_within,
)
from daecore.inference.failures import AcceleratorError
from daecore.inference.hardware import (
    CUDA_RUNTIME_REQUIREMENT,
    ONNX_RUNTIME_BASE_REQUIREMENT,
    WEBGPU_RUNTIME_REQUIREMENT,
)
from daecore.inference.model.assets import (
    ArtifactFile,
    ManagedBundle,
    ModelAssetsReadOnly,
    _quiet_hub_noise,
    artifact_path,
    artifact_verified,
    bundle_staging_dir,
    model_stage_lock,
    quiet_hub_progress,
    read_only_model_opens,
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
from daecore.inference.sessions.locked_session import LockedSession
from daecore.inference.sessions.model_worker import (
    create_resident_session,
)
from daecore.model_ids import RERANKER_MODEL_ID
from daecore.observability import profile_io as _profile_io
from daecore.operation_files import replace_file
from daecore.relay_support.diagnostics import stderr_note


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
    if bool(envconf.get("DAECORE_PROFILE_WARMUP")):
        stderr_note(line)


class RerankerProviderUnavailable(RuntimeError):
    """The registered reranker cannot realize its required provider."""

    degradation_code = "reranker-provider-unavailable"


@dataclass(frozen=True)
class _StopScope:
    # The pace to price with before the pass has run a batch of its own; None
    # takes the pace the session has measured, or the reference when it has none.
    pace: float | None


# Set around every recall's pass: stopping early keeps the order recall already
# has, which is better than a timeout. None outside the scope.
_STOP_UNLESS_FINISHING: ContextVar[_StopScope | None] = ContextVar('rerank_stop_unless_finishing', default=None)


@contextmanager
def stop_unless_finishing(pace: float | None = None):
    """Within this scope a rerank stops before any batch its remaining work cannot finish behind.

    Before each batch the rows still pending are priced at the realization's
    reference time, scaled by the pace this pass has kept so far, waits for its
    turn included. Before its first batch the scale is ``pace`` when given, else
    the pace the session has measured on earlier warm batches, else 1. When the
    price exceeds the request's remaining time, or the batch's turn, or the
    batch lock, comes later than that leaves, the pass raises `RerankStopped`
    with the scores it finished. Any other model wait in the scope that runs out
    declines the same way, while the call still has time to reply.
    """
    token = _STOP_UNLESS_FINISHING.set(_StopScope(None if pace is None else float(pace)))
    try:
        with declining():
            yield
    finally:
        _STOP_UNLESS_FINISHING.reset(token)


class RerankStopped(AcceleratorError):
    """A pass that stopped before its remaining work would overrun the request: the caller's limit, never a fault.

    ``scores`` holds one score per passage the pass finished and None for the rest, in the order given;
    ``pace`` is how much slower than the reference it ran, for pricing what is left.
    """

    def __init__(self, provider: str, detail: str, *, scores: list[float | None], pace: float):
        super().__init__('gpu_request_deadline', provider=provider, operation='reranking', detail=detail)
        self.scores = scores
        self.pace = pace


class LoraOnnxReranker:
    """fastembed-shaped wrapper around a local ONNX cross-encoder."""

    # Never widen this default. Only a registered bundle may opt into an
    # independent long-context profile; an id or directory name is not proof
    # of architecture or tokenizer compatibility.
    def __init__(
        self,
        onnx_dir: str | Path,
        providers=None,
        max_length: int = 512,
        *,
        sequence_profile: RerankSequenceProfile | None = None,
        expected_content_tokenizer_sha256: str | None = None,
        weights_name: str = "model.onnx",
        required_provider: str | None = None,
        include_cpu_control_provider: bool = False,
        batch_size: int = 16,
        length_sort: bool = False,
        geometry: RealizationGeometry | None = None,
        pad_multiple_of_four: bool = False,
    ):
        # Production callers pass a directory produced by the exact managed
        # manifest. Direct construction remains an internal evaluation seam.
        requested_providers = list(providers or ["CPUExecutionProvider"])
        if required_provider is not None and required_provider not in requested_providers:
            raise RerankerProviderUnavailable(
                f"{required_provider} is unavailable; the registered reranker will be skipped"
            )
        if batch_size < 1:
            raise ValueError("reranker batch size must be positive")

        t = _time.perf_counter()
        from tokenizers import Tokenizer

        _emit_init("lora.imports", (_time.perf_counter() - t) * 1000)

        self.onnx_dir = str(Path(onnx_dir))
        t = _time.perf_counter()
        # Padding ids remain bundle-owned. Registered profiles disable the
        # tokenizer.json's pair-wide truncation and perform both input bounds
        # explicitly before applying its post-processor.
        tokenizer_json = f"{self.onnx_dir}/tokenizer.json"
        self.tokenizer = Tokenizer.from_file(tokenizer_json)
        with open(tokenizer_json, encoding="utf-8") as f:
            tj = _json.load(f)
        padding_meta = tj.get("padding") or {}
        self._pad_id = padding_meta.get("pad_id", 0)
        self._pad_type_id = padding_meta.get("pad_type_id", 0)
        self.sequence_profile = sequence_profile
        self.pad_multiple_of_four = pad_multiple_of_four
        ceiling = sequence_profile.pair_total_tokens if sequence_profile is not None else max_length
        if pad_multiple_of_four and ceiling % 4 == 0:
            raise ValueError('the sequence envelope must leave room for Metal padding')
        self.batch_size = int(batch_size)
        self.length_sort = bool(length_sort)
        self._batch_lock = _threading.Lock()
        self._provider = required_provider or requested_providers[0]
        self._geometry = SessionGeometry(geometry, None) if geometry is not None else None
        self._budget_observed_at = float('-inf')
        if geometry is not None:
            self.batch_size = min(self.batch_size, geometry.max_rows)
            self.length_sort = True
        self.required_provider = required_provider
        # The registered realization key, stamped by the factory that chose it.
        self.realization: str | None = None
        self.include_cpu_control_provider = bool(include_cpu_control_provider)
        if expected_content_tokenizer_sha256 is not None:
            observed = content_tokenizer_fingerprint(tokenizer_json)
            if observed != expected_content_tokenizer_sha256:
                raise RuntimeError(
                    "reranker content tokenizer does not match the registered bundle identity"
                )
        if sequence_profile is None:
            self.tokenizer.enable_truncation(max_length=max_length)
            self.tokenizer.no_padding()
        else:
            self.tokenizer.no_truncation()
            self.tokenizer.no_padding()
            measured_single = len(self.tokenizer.encode("").ids)
            measured_pair = len(self.tokenizer.encode("", "").ids)
            if (
                measured_single != sequence_profile.single_template_tokens
                or measured_pair != sequence_profile.pair_template_tokens
            ):
                raise RuntimeError(
                    "reranker tokenizer template costs do not match the registered sequence profile"
                )
            config_path = Path(self.onnx_dir) / "config.json"
            config = _json.loads(config_path.read_text(encoding="utf-8"))
            model_limit = config.get("max_position_embeddings")
            if not isinstance(model_limit, int) or sequence_profile.pair_total_tokens > model_limit:
                raise RuntimeError("registered reranker pair envelope exceeds the model limit")
        _emit_init("lora.tokenizer", (_time.perf_counter() - t) * 1000)
        self.weights_path = str(Path(self.onnx_dir) / weights_name)
        t = _time.perf_counter()
        if required_provider is not None:
            requested_providers = [required_provider]
            if include_cpu_control_provider:
                if "CPUExecutionProvider" not in list(providers or []):
                    raise RerankerProviderUnavailable(
                        "the registered provider chain requires CPUExecutionProvider"
                    )
                requested_providers.append("CPUExecutionProvider")
        self._providers = requested_providers
        self._load_session()
        _emit_init("lora.session_create", (_time.perf_counter() - t) * 1000)
        self.max_length = (
            sequence_profile.pair_total_tokens if sequence_profile is not None else max_length
        )

    @property
    def provider(self) -> str:
        """The execution provider this reranker's session runs on."""
        return self._provider

    @property
    def scorer(self) -> str | None:
        """The CUDA graph the worker actually opened, independent of the requested profile."""
        if self.provider != 'CUDAExecutionProvider' or not hasattr(self.session, 'scorer'):
            return None
        # The worker validates the registered identifier before accepting a session.
        return 'fused_cuda' if self.session.scorer is not None else 'original'

    @property
    def execution_identity(self):
        """The resident session's identity, which a replacement session changes."""
        return self.session.execution_identity

    def _load_session(self) -> None:
        """Construct the registered session and retire its previous arena estimates."""
        try:
            session = create_resident_session(
                self.weights_path,
                providers=self._providers,
                # Only an accelerated realization forbids falling back to the CPU;
                # a CPU realization runs on that provider itself.
                disable_cpu_fallback=(
                    self.required_provider not in (None, "CPUExecutionProvider")
                    and not self.include_cpu_control_provider
                ),
                geometry=self._geometry.geometry if self._geometry is not None else None,
            )
        except Exception as exc:
            if isinstance(exc, (AcceleratorError, ExecutionQueueLockError)):
                raise
            if self.required_provider is None:
                raise
            raise RerankerProviderUnavailable(
                f"{self.required_provider} could not create the registered reranker session: {exc}"
            ) from exc
        self.session = LockedSession(session)
        if self._geometry is not None:
            self._geometry.session_started()
        self._budget_observed_at = float('-inf')
        self.input_names = {i.name for i in self.session.get_inputs()}

    def _observe_budget(self) -> None:
        if _time.monotonic() - self._budget_observed_at >= 2.0:
            reading = self.session.device_memory()
            self._geometry.observe_budget(reading)
            self._budget_observed_at = _time.monotonic()

    def query_window(self, query: str) -> tuple[int, int] | None:
        """This query's content tokens and the registered limit, or None without a sequence profile."""
        if self.sequence_profile is None:
            return None
        tokens = len(self.tokenizer.encode(query, add_special_tokens=False).ids)
        return tokens, self.sequence_profile.query_content_tokens

    def measured_pace(self) -> float | None:
        """This session's recent pace against its reference time, or ``None`` before it has one."""
        return self._geometry.measured_pace() if self._geometry is not None else None

    def close(self) -> None:
        """Release this session's worker model now, not when the last reference drops."""
        self.session.close()

    def _encode_query(self, query: str):
        """Encode and enforce the registered query-content envelope."""

        if self.sequence_profile is None:
            raise RuntimeError("independent query encoding requires a sequence profile")
        encoding = self.tokenizer.encode(query, add_special_tokens=False)
        limit = self.sequence_profile.query_content_tokens
        if len(encoding.ids) <= limit:
            return encoding
        action = self.sequence_profile.query_overflow_action
        if action == "truncate-query":
            encoding.truncate(limit)
            return encoding
        raise RerankQueryOverflow(
            actual_tokens=len(encoding.ids),
            limit=limit,
            action=action,
        )

    def _encode_pairs(self, query_encoding, passages):
        """Encode passages together while keeping each input's own token limit."""

        if self.sequence_profile is None:
            raise RuntimeError("independent pair encoding requires a sequence profile")
        # The batch API also accepts text pairs; a passage must remain one text.
        if any(not isinstance(passage, str) for passage in passages):
            raise TypeError("TextInputSequence must be str")
        passage_encodings = self.tokenizer.encode_batch(
            passages,
            add_special_tokens=False,
        )
        pairs = []
        for passage_encoding in passage_encodings:
            passage_encoding.truncate(self.sequence_profile.passage_content_tokens)
            pair = self.tokenizer.post_process(
                query_encoding,
                passage_encoding,
                add_special_tokens=True,
            )
            if len(pair.ids) > self.sequence_profile.pair_total_tokens:
                raise RuntimeError("reranker emitted an over-budget pair")
            pairs.append(pair)
        return pairs

    def _padded_token_count(self, tokens: int) -> int:
        # The pinned Metal reranker drifts at widths divisible by four. One
        # masked position selects the verified shape without changing content.
        return tokens + int(self.pad_multiple_of_four and tokens % 4 == 0)

    def _batch_inputs(self, encodings):
        """Right-pad only the numeric inputs. A retry may need the same rows at a shorter width."""
        import numpy as np

        ids = [encoding.ids for encoding in encodings]
        width = self._padded_token_count(max(map(len, ids)))
        shape = (len(ids), width)
        feeds = {
            "input_ids": np.full(shape, self._pad_id, dtype=np.int64),
            "attention_mask": np.zeros(shape, dtype=np.int64),
        }
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.full(shape, self._pad_type_id, dtype=np.int64)
        for i, (encoding, row) in enumerate(zip(encodings, ids, strict=True)):
            length = len(row)
            feeds["input_ids"][i, :length] = row
            feeds["attention_mask"][i, :length] = encoding.attention_mask
            if "token_type_ids" in feeds:
                feeds["token_type_ids"][i, :length] = encoding.type_ids
        return feeds

    def _score_encodings(self, encodings) -> list[float]:
        import numpy as np

        feeds = self._batch_inputs(encodings)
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
            query = "warmup retrieval query"
            passage = "Warmup context passage for local retrieval inference."
        else:
            candidates = (" context", " passage", " retrieval", " data", " a")
            fill = next(
                (
                    value
                    for value in candidates
                    if len(
                        self.tokenizer.encode(
                            value,
                            add_special_tokens=False,
                        ).ids
                    )
                    == 1
                ),
                None,
            )
            if fill is None:
                raise RuntimeError("registered tokenizer has no warmup fill token")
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
            raise ValueError("reranker batch size must be positive")
        encodings, lengths, pending = self._encoded(query, passages)
        restored: list[float | None] = [None] * len(passages)
        # A bucket this call lowered stays lowered for the rest of the call,
        # so no ceiling grows back within the call that lowered it.
        lowered: dict[int, int] = {}
        started, reference_done = _time.perf_counter(), 0.0
        scope = _STOP_UNLESS_FINISHING.get()
        start_pace = None if scope is None else self._start_pace(scope)
        while pending:
            plan = self._geometry
            # A pass that may decline waits for the batch lock, which another
            # call's batch may hold, no longer than its pricing leaves.
            waiting = (start_within(self._stop_unless_finishing(plan, lengths, pending, batch_size, restored,
                                                                self._pace(started, reference_done, start_pace)))
                       if plan is not None and start_pace is not None else nullcontext())
            try:
                batch_size, reference_done = self._run_batch(
                    waiting, encodings, lengths, pending, restored, lowered, batch_size,
                    started=started, reference_done=reference_done, start_pace=start_pace,
                )
            except AcceleratorError as exc:
                if start_pace is None or isinstance(exc, RerankStopped) or exc.code != 'gpu_request_deadline':
                    raise
                # A turn, the lock or another model wait ran out while the call still has time.
                raise RerankStopped(self._provider, exc.detail or str(exc), scores=list(restored),
                                    pace=self._pace(started, reference_done, start_pace)) from exc
        # Nothing is published if a later batch failed.
        yield from restored

    def _run_batch(self, waiting, encodings, lengths, pending, restored, lowered, batch_size, *,
                   started, reference_done, start_pace):
        """Score the next batch of ``pending`` into ``restored``; returns the batch size and reference time
        the pass carries on with."""
        # Serialize one bounded GPU batch, not an entire rerank request.
        # Concurrent requests cannot each spend the same session budget.
        with waiting, request_lock(self._batch_lock, provider=self._provider):
            plan = self._geometry
            if plan is not None:
                self._observe_budget()
            if self.length_sort:
                tokens = padded_length(self._padded_token_count(lengths[pending[0]]))
                rows = (min(batch_size, plan.batch_rows(tokens), lowered.get(tokens, batch_size))
                        if plan is not None else batch_size)
                indices = pending[:rows]
            else:
                indices = pending[:batch_size]
                if plan is not None:
                    tokens = padded_length(self._padded_token_count(max(lengths[index] for index in indices)))
                    indices = indices[:min(plan.batch_rows(tokens), lowered.get(tokens, batch_size))]
            tokens = padded_length(self._padded_token_count(max(lengths[index] for index in indices)))
            # A pass that may decline also bounds the wait for this batch's
            # turn by the slack its pricing left.
            turn = (start_within(self._stop_unless_finishing(plan, lengths, pending, batch_size, restored,
                                                             self._pace(started, reference_done, start_pace)))
                    if plan is not None and start_pace is not None else nullcontext())
            tick = _time.perf_counter()
            identity = self.session.execution_identity
            try:
                with turn, inference_batch(final=len(indices) == len(pending), plan=plan,
                                           rows=len(indices), tokens=tokens):
                    scores = self._score_encodings([encodings[index] for index in indices])
            except Exception as exc:
                if start_pace is not None and isinstance(exc, AcceleratorError) and exc.code == 'gpu_request_deadline':
                    raise  # The pass declines, keeping what it scored.
                if plan is None:
                    raise
                if (retry_rows := plan.retry_rows(exc, len(indices), tokens)) is not None:
                    lowered[tokens] = min(lowered.get(tokens, retry_rows), retry_rows)
                    if isinstance(exc, AcceleratorError) and exc.preflight_refusal:
                        batch_size = min(batch_size, retry_rows)
                else:
                    raise
                if self.session.execution_identity != identity:
                    plan.session_started()
                self._budget_observed_at = float('-inf')
                return batch_size, reference_done
            if plan is not None:
                if self.session.execution_identity != identity:
                    plan.session_started()
                    self._budget_observed_at = float('-inf')
                elapsed = getattr(self.session, 'last_run_seconds', None)
                seconds = elapsed if isinstance(elapsed, float) else _time.perf_counter() - tick
                plan.observe_completed(len(indices), tokens, seconds)
                reference_done += plan.geometry.expected_seconds(len(indices), tokens)
            for index, score in zip(indices, scores, strict=True):
                restored[index] = score
            del pending[:len(indices)]
        return batch_size, reference_done

    def _encoded(self, query: str, passages: list):
        """Each pair's encoding and length, and the order the pass scores them in."""
        if self.sequence_profile is not None:
            encodings = self._encode_pairs(self._encode_query(query), passages)
        else:
            encodings = self.tokenizer.encode_batch([(query, passage) for passage in passages])
        lengths = [sum(encoding.attention_mask) for encoding in encodings]
        pending = list(range(len(passages)))
        if self.length_sort:
            pending.sort(key=lengths.__getitem__, reverse=True)
        return encodings, lengths, pending

    def _start_pace(self, scope: _StopScope) -> float:
        """The pace a pass prices with before its first batch: the scope's, else the session's measured one."""
        if scope.pace is not None:
            return scope.pace
        measured = self._geometry.measured_pace() if self._geometry is not None else None
        return 1.0 if measured is None else measured

    @staticmethod
    def _pace(started: float, reference_done: float, start_pace: float | None) -> float:
        """How much slower than the reference this pass has run, or the given pace before its first batch."""
        if reference_done > 0:
            return (_time.perf_counter() - started) / reference_done
        return 1.0 if start_pace is None else start_pace

    def _reference_seconds(self, plan, lengths, pending, batch_size) -> float:
        reference = 0.0
        position = 0
        while position < len(pending):
            tokens = padded_length(self._padded_token_count(lengths[pending[position]]))
            rows = max(1, min(batch_size, plan.batch_rows(tokens)))
            reference += plan.geometry.expected_seconds(len(pending[position:position + rows]), tokens)
            position += rows
        return reference

    def _stop_unless_finishing(self, plan, lengths, pending, batch_size, restored, pace) -> float:
        """Raise `RerankStopped` before the next batch when the pending rows cannot finish in the request's
        remaining time at ``pace``.

        Returns the seconds this batch may still wait for its turn.
        """
        needed = self._reference_seconds(plan, lengths, pending, batch_size) * pace
        remaining = operation_seconds(float('inf'))
        if needed > remaining:
            # Bounded: this runs under the batch lock other borrowers wait on.
            stderr_note(f'daecore: reranking stopped before a batch it could not finish: about '
                        f'{needed:.1f}s of work remain and {remaining:.1f}s are left', bounded=True)
            # Not through the request's deadline result: the pass declines, and the
            # caller keeps what it already has.
            raise RerankStopped(self._provider, f'about {needed:.1f}s of ranking remain at this pass\'s pace, '
                                                f'with {remaining:.1f}s left', scores=list(restored), pace=pace)
        return remaining - needed


def _gpu_dispatch_available(providers) -> bool:
    """True if the requested provider list includes a GPU provider."""
    if not providers:
        return False
    return any(p in providers for p in ("WebGpuExecutionProvider", "CUDAExecutionProvider"))


def _identity_with_sha256(material: dict[str, object]) -> dict[str, object]:
    encoded = _json.dumps(
        material,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return {**material, "sha256": _hashlib.sha256(encoded).hexdigest()}


@dataclass(frozen=True)
class RerankRealization:
    """One qualified graph and execution policy within a shared model bundle."""

    onnx_file: str
    precision: str
    required_provider: str
    runtime_requirement: str
    geometry: RealizationGeometry
    include_cpu_control_provider: bool = False
    plugin_requirement: str = ""
    # Historical qualification input retained only in the published identity.
    # Admission and batch planning use measured capacity, never this value.
    qualified_session_bytes: int | None = None
    # A WebGPU provider has distinct native backends. The existing Vulkan
    # identity predates this discriminator and must retain its calibration.
    backend: str | None = None
    pad_multiple_of_four: bool = False
    # The graph in this package that serves in place of ``onnx_file``, whose
    # weights it reads. Its scores differ, so it is part of the identity.
    packaged_graph_sha256: str | None = None

    @property
    def local_onnx_file(self) -> str:
        return Path(self.onnx_file).name

    @property
    def realization(self) -> str:
        """Short realization key for status output, e.g. ``cuda-fp16``."""
        provider = self.backend or {
            "CUDAExecutionProvider": "cuda",
            "WebGpuExecutionProvider": "vulkan",
            "CPUExecutionProvider": "cpu",
        }.get(self.required_provider, self.required_provider.lower())
        return f"{provider}-{self.precision}"


@dataclass(frozen=True)
class RerankBundleSpec:
    """One immutable artifact set shared by its qualified execution policies.

    Graphs may differ by provider while sharing weights, tokenizer, staging,
    and cache ownership. Passage geometry is independent of graph selection.
    """

    bundle_id: str
    hf_repo: str
    revision: str
    realizations: tuple[RerankRealization, ...]
    artifacts: tuple[ArtifactFile, ...] = ()
    max_seq_len: int = 512
    sequence_profile: RerankSequenceProfile | None = None
    content_tokenizer_sha256: str | None = None
    pair_template_sha256: str | None = None

    def __post_init__(self) -> None:
        providers = [(item.required_provider, item.backend) for item in self.realizations]
        if not providers or len(set(providers)) != len(providers):
            raise ValueError("reranker requires one realization per supported provider/backend")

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

    def serving_identity(self, realization: RerankRealization) -> dict[str, object]:
        if realization not in self.realizations:
            raise ValueError("reranker realization does not belong to this bundle")
        artifact = next(
            (item for item in self.artifacts if item.local_path == realization.local_onnx_file),
            None,
        )
        if artifact is None:
            raise ValueError("reranker graph is absent from the registered manifest")
        return _identity_with_sha256(
            {
                "schema": "daecore.rerank-serving-realization.v2",
                "artifact_sha256": artifact.source_sha256,
                "include_cpu_control_provider": realization.include_cpu_control_provider,
                "batch_geometry": {
                    **asdict(realization.geometry),
                    # The v2 qualification record included these memory inputs.
                    # They bind its score mapping, not current admission policy.
                    **({'session_bytes': realization.qualified_session_bytes,
                        'headroom_fraction': 0.10,
                        'headroom_floor_bytes': 512 << 20}
                       if realization.qualified_session_bytes is not None else {}),
                },
                "onnx_file": realization.onnx_file,
                "precision": realization.precision,
                "required_provider": realization.required_provider,
                "runtime_requirement": realization.runtime_requirement,
                **({"plugin_requirement": realization.plugin_requirement}
                   if realization.plugin_requirement else {}),
                **({'backend': realization.backend} if realization.backend else {}),
                **({'sequence_padding': 'avoid-multiple-of-four'} if realization.pad_multiple_of_four else {}),
                **({'packaged_graph_sha256': realization.packaged_graph_sha256}
                   if realization.packaged_graph_sha256 else {}),
            }
        )

    def ranking_contract_identity(self) -> dict[str, object] | None:
        if self.sequence_profile is None:
            return None
        if not self.content_tokenizer_sha256 or not self.pair_template_sha256:
            raise ValueError("registered reranker sequence profile is incomplete")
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


RERANK_BUNDLE_SPECS: dict[str, RerankBundleSpec] = {
    RERANKER_MODEL_ID: RerankBundleSpec(
        bundle_id=RERANKER_MODEL_ID,
        hf_repo="Daecore/ettin-150m-memory-reranker-ft-v1",
        revision="f037e4840872b0cc83ce995e14b7fec52d3c4dde",
        realizations=(RerankRealization(
            onnx_file="model.onnx",
            precision="fp16",
            required_provider="CUDAExecutionProvider",
            include_cpu_control_provider=True,
            runtime_requirement=CUDA_RUNTIME_REQUIREMENT,
            qualified_session_bytes=768 << 20,
            geometry=RealizationGeometry(
                max_tokens=PRODUCTION_RERANK_PAIR_TOTAL_TOKENS, floor_rows=1, max_rows=16,
                bytes_per_row_token=256 << 10,
                reference_ms_per_row=47,
            ),
        ), RerankRealization(
            onnx_file="model.vulkan.onnx",
            precision="fp32",
            required_provider="WebGpuExecutionProvider",
            include_cpu_control_provider=True,
            runtime_requirement=ONNX_RUNTIME_BASE_REQUIREMENT,
            plugin_requirement=WEBGPU_RUNTIME_REQUIREMENT,
            qualified_session_bytes=1024 << 20,
            packaged_graph_sha256=vulkan_scorer.GRAPH_SHA256,
            geometry=RealizationGeometry(
                max_tokens=PRODUCTION_RERANK_PAIR_TOTAL_TOKENS, floor_rows=1, max_rows=4,
                bytes_per_row_token=512 << 10,
                reference_ms_per_row=200,
            ),
        ), RerankRealization(
            onnx_file="model.vulkan.onnx",
            precision="fp32",
            required_provider="WebGpuExecutionProvider",
            backend="metal",
            pad_multiple_of_four=True,
            include_cpu_control_provider=True,
            runtime_requirement=ONNX_RUNTIME_BASE_REQUIREMENT,
            plugin_requirement=WEBGPU_RUNTIME_REQUIREMENT,
            geometry=RealizationGeometry(
                max_tokens=PRODUCTION_RERANK_PAIR_TOTAL_TOKENS, floor_rows=1, max_rows=1,
                bytes_per_row_token=512 << 10,
                reference_ms_per_row=200,
            ),
        ), RerankRealization(
            # The bundle's FP32 graph and shared weights on the CPU itself. One
            # passage at a time is faster and uses less memory than a group,
            # with identical scores. Its relevance mapping binds these exact
            # values (1043.0 stays a float).
            onnx_file="model.vulkan.onnx",
            precision="fp32",
            required_provider="CPUExecutionProvider",
            runtime_requirement=ONNX_RUNTIME_BASE_REQUIREMENT,
            geometry=RealizationGeometry(
                max_tokens=PRODUCTION_RERANK_PAIR_TOTAL_TOKENS, floor_rows=1, max_rows=1,
                bytes_per_row_token=384 << 10,
                reference_ms_per_row=1043.0,
            ),
        )),
        artifacts=(
            ArtifactFile(
                'model.onnx', 'model.onnx',
                '7df4a3b3cd89d216c016abd7d169f0fd215e9f79c06a2ffed57bac1abf556073', 2231565,
            ),
            ArtifactFile(
                'model.onnx.data', 'model.onnx.data',
                '78ddab681c2f506d62bbcd475fec5c10c62d867ed60d97a0170828efaff5bdde', 299270144,
            ),
            ArtifactFile(
                'model.vulkan.onnx', 'model.vulkan.onnx',
                'cf27725a15982be3a0c329aec48486e5e048de5b4d3028f0cf88915eafa79b40', 2243288,
            ),
            ArtifactFile(
                'serving.vulkan.json', 'serving.vulkan.json',
                '908e092f9c2197fe1028ece2aa8aa142dc088528dacc7237b25c81bfdd44a837', 946,
            ),
            ArtifactFile(
                'config.json', 'config.json',
                'a897acffc99f97238bb5bc0e1bccd6b7fe8fdfebe1450d4db3a9ab026cce6795', 2020,
            ),
            ArtifactFile(
                'serving.json', 'serving.json',
                '381c2fba69bd65cd1e90eac10b4048f1bcaac35f77bac358709194e05432f742', 704,
            ),
            ArtifactFile(
                'tokenizer.json', 'tokenizer.json',
                '6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30', 3583228,
            ),
            ArtifactFile(
                'tokenizer_config.json', 'tokenizer_config.json',
                '49f7e9eb9f8224fb11a34784684bfff2dd896f5f7941be3b56f5be54b194685d', 488,
            ),
            ArtifactFile(
                'vulkan-derivation.json', 'vulkan-derivation.json',
                'e3b08005807fb6b9974d327fa8db1d90df317109879762be55397d8a4c42baa3', 972,
            ),
        ),
        max_seq_len=PRODUCTION_RERANK_PAIR_TOTAL_TOKENS,
        sequence_profile=PRODUCTION_RERANK_SEQUENCE_PROFILE,
        content_tokenizer_sha256=MODERNBERT_CONTENT_TOKENIZER_SHA256,
        pair_template_sha256=MODERNBERT_PAIR_TEMPLATE_SHA256,
    ),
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
    dest = spec.managed_bundle().dir()
    if _registered_tokenizer_staged_ok(dest, spec):
        return dest / "tokenizer.json"
    return None


def stage_reranker(model_id: str) -> Path:
    """Download and verify a registered reranker's whole bundle, every realization included, without loading it."""
    spec = RERANK_BUNDLE_SPECS.get(model_id)
    if spec is None:
        raise ValueError(f"reranker model {model_id!r} is not registered by this Daecore release")
    return _stage_rerank_bundle(spec)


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
    if read_only_model_opens():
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
                    local_dir=str(physical_path(staging)),
                )
            )
        try:
            if (
                fetched.stat().st_size != tokenizer_artifact.download_bytes
                or sha256_file(fetched) != tokenizer_artifact.source_sha256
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
                raise RuntimeError(f"staging reranker {model_id}: tokenizer identity mismatch")
        except Exception:
            fetched.unlink(missing_ok=True)
            raise
        target = artifact_path(dest, tokenizer_artifact.local_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Retried: a concurrent verification reader holding the published
        # file open makes a bare os.replace fail with PermissionError on
        # Windows.
        replace_file(fetched, target)
        verified = resolve_staged_reranker_tokenizer(model_id)
        if verified is None:
            raise RuntimeError(f"staging reranker {model_id}: tokenizer verification failed")
        # This sibling is shared with the full realization stage. It may hold
        # a complete graph downloaded just before an interrupted publication,
        # not only a `*.incomplete` transfer. Tokenizer-only preparation never
        # owns enough evidence to delete it; the full bundle stage cleans the
        # sibling after successful publication.
        return verified


def _verify_reranker_tokenizer_identity(spec: RerankBundleSpec, dest: Path) -> None:
    """Registered tokenizer fingerprints, checked after byte verification."""
    tokenizer_path = dest / "tokenizer.json"
    if spec.content_tokenizer_sha256 is not None:
        if content_tokenizer_fingerprint(tokenizer_path) != spec.content_tokenizer_sha256:
            raise RuntimeError(
                f"staging reranker {spec.bundle_id}: content tokenizer "
                "does not match the registered profile"
            )
    if spec.pair_template_sha256 is not None:
        if tokenizer_post_processor_fingerprint(tokenizer_path) != spec.pair_template_sha256:
            raise RuntimeError(
                f"staging reranker {spec.bundle_id}: pair template "
                "does not match the registered profile"
            )


def _stage_rerank_bundle(spec: RerankBundleSpec, *, wait: bool = True) -> Path:
    """Deliver the model's registered artifacts through the shared
    managed layer: pinned immutable revision, exact per-file verification,
    cross-process locking, resumable staging, sentinel-last publication.

    Stays quiet even on an attached terminal: the reranker stages on serving
    paths whose progress rendering the caller owns."""
    return stage_managed_bundle(
        spec.managed_bundle(),
        wait=wait,
        quiet=True,
        verify_extra=lambda dest: _verify_reranker_tokenizer_identity(spec, dest),
        label=f"reranker {spec.bundle_id}",
    )


def select_serving_realization(
    spec: RerankBundleSpec,
    providers,
) -> RerankRealization:
    """Select one release-fixed realization for the requested provider."""

    from daecore.runtime_contracts import WEBGPU_PROVIDER, runtime_mode_for_provider

    for provider in providers or ():
        for realization in spec.realizations:
            backend = realization.backend or 'vulkan'
            if (realization.required_provider == provider
                    and (provider != WEBGPU_PROVIDER or backend == runtime_mode_for_provider(provider))):
                return realization
    needed = ' or '.join(r.required_provider.removesuffix('ExecutionProvider') for r in spec.realizations)
    raise RerankerProviderUnavailable(f'the reranker needs {needed}, which this installation cannot run')


def _construct_registered(
    spec: RerankBundleSpec,
    providers,
    *,
    wait: bool = True,
    cache_wait: bool = True,
) -> LoraOnnxReranker:
    """Stage and construct one registered serving realization.

    Verifies the pinned runtime, constructs the selected provider chain, then
    stamps the ranking-contract and serving-realization identities.
    """

    realization = select_serving_realization(spec, providers)
    serving_realization = spec.serving_identity(realization)
    ranking_contract = spec.ranking_contract_identity()
    if ranking_contract is None:
        raise RuntimeError("registered reranker has no ranking contract identity")
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RerankerProviderUnavailable(
            f"{realization.required_provider} runtime is unavailable; the registered "
            "reranker will be skipped"
        ) from exc
    if realization.runtime_requirement:
        observed_version = str(getattr(ort, "__version__", "unknown"))
        expected_version = realization.runtime_requirement.rsplit("==", 1)[-1]
        if observed_version != expected_version:
            from daecore.runtime_contracts import runtime_mode_for_provider

            provider_mode = runtime_mode_for_provider(realization.required_provider)
            repair = (
                f"daecore setup --accelerator {provider_mode}"
                if provider_mode is not None
                else "daecore update"
            )
            raise RerankerProviderUnavailable(
                f"{realization.required_provider} reranking is unavailable because the installed "
                f"ONNX Runtime version is {observed_version}; the supported "
                f"version is {expected_version}. Upgrade and verify it with:\n\n"
                f"  {repair}"
            )
    onnx_dir = _stage_rerank_bundle(spec, wait=wait)
    # Claim immediately after staging releases its lock. If collection wins
    # this race, the claim fails before session construction; if the claim
    # wins, the graph stays protected throughout construction and serving.
    from daecore.inference.model.cache import record_runtime_bundle

    record_runtime_bundle(spec.managed_bundle(), wait=cache_wait)
    result = LoraOnnxReranker(
        onnx_dir=onnx_dir,
        providers=providers,
        max_length=spec.max_seq_len,
        sequence_profile=spec.sequence_profile,
        expected_content_tokenizer_sha256=spec.content_tokenizer_sha256,
        weights_name=realization.local_onnx_file,
        required_provider=realization.required_provider,
        include_cpu_control_provider=realization.include_cpu_control_provider,
        geometry=realization.geometry,
        pad_multiple_of_four=realization.pad_multiple_of_four,
    )
    required = realization.required_provider
    realized = list(result.session.get_providers())
    if required is not None and required not in realized:
        raise RerankerProviderUnavailable(
            f"{required} was requested but the ONNX session fell back to "
            f"{realized}; the registered reranker will be skipped"
        )
    if realization.packaged_graph_sha256 and result.session.scorer != vulkan_scorer.SCORER:
        # The bundle's own graph scores differently and would read the wrong relevance mapping.
        result.close()
        raise RerankerProviderUnavailable('the reranker did not open its packaged Vulkan graph')
    result.realization = realization.realization
    result.ranking_contract_sha256 = str(ranking_contract["sha256"])
    result.serving_realization_sha256 = str(serving_realization["sha256"])
    result.model_manifest_sha256 = spec.managed_bundle().manifest_sha256
    return result


def make_reranker(
    providers=None,
    model_id: str | None = None,
    *,
    wait: bool = True,
    cache_wait: bool = True,
):
    """Construct the release-fixed reranker realization for ``providers``.

    Deadline-bound serving callers disable both waits. Background startup may
    wait for the short cache-ownership update without waiting for another
    process's first download. Preparation callers retain both waiting defaults.
    """
    t_total = _time.perf_counter()
    _emit_init("entry")
    from daecore.storage.index import model_policy

    effective = model_id or model_policy.RERANKER_MODEL
    t = _time.perf_counter()
    model_policy.check_model_allowed(effective, model_policy.ALLOWED_RERANKER_MODELS, "reranker")
    _emit_init("provider_check", (_time.perf_counter() - t) * 1000)
    spec = RERANK_BUNDLE_SPECS.get(effective)
    if spec is None:
        raise ValueError(f"reranker model {effective!r} is not registered by this Daecore release")

    # State line so traces grep cleanly: which branch + provider list.
    _profile_io.profile_write(
        f"daecore profile: rerank_init.state branch=managed "
        f"model={effective} providers={providers or ['CPU']} "
        f"gpu_available={_gpu_dispatch_available(providers)}"
    )

    t = _time.perf_counter()
    result = _construct_registered(spec, providers, wait=wait, cache_wait=cache_wait)
    _emit_init("factory_call", (_time.perf_counter() - t) * 1000)
    _emit_init("total", (_time.perf_counter() - t_total) * 1000)
    return result
