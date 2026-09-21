"""Role-specific input geometry over one managed FastEmbed session."""

from __future__ import annotations

import threading
import time
from itertools import islice
from pathlib import Path

from fastembed.common.preprocessor_utils import load_tokenizer
from fastembed.text.custom_text_embedding import CustomTextEmbedding
from tokenizers import Tokenizer

from daecore.inference._locked_session import LockedSession
from daecore.inference.accelerator_worker import AcceleratorWorkerCrashed, needs_session_rebuild
from daecore.inference.batch_geometry import (
    PAD_MULTIPLE,
    SessionGeometry,
    is_capacity_refusal,
    padded_length,
)
from daecore.inference.device_memory import device_memory
from daecore.inference.execution import GPU_PROVIDERS, AcceleratorError, request_lock
from daecore.inference.model.registry import EmbedModelSpec


class _RoleEncoder(CustomTextEmbedding):
    def __init__(self, spec: EmbedModelSpec, *, geometry=None, **kwargs):
        self.input_spec = spec
        self._geometry = geometry
        super().__init__(spec.model_id, **kwargs)

    def _load_onnx_model(self, model_dir, model_file, threads, providers=None, **_kwargs):
        from daecore.inference.accelerator_worker import create_resident_session

        if not providers:
            raise ValueError("managed embedding requires an explicit provider chain")
        self.model = LockedSession(create_resident_session(
            Path(model_dir) / model_file,
            providers=list(providers),
            intra_op_threads=threads,
            retry_on_crash=False,
            geometry=self._geometry.geometry if self._geometry is not None else None,
        ))
        tokenizer, special_token_to_id = load_tokenizer(model_dir=model_dir)
        spec = self.input_spec
        # The passage tokenizer retains the constructor/padding controls used
        # by admission and DirectML. Queries own a separate fixed tokenizer;
        # configure replacements completely before publishing either tokenizer.
        tokenizer.enable_truncation(max_length=spec.max_seq_len)
        if providers[0] == "DmlExecutionProvider":
            tokenizer.enable_padding(
                **{**tokenizer.padding, "pad_to_multiple_of": PAD_MULTIPLE}
            )
        query_tokenizer = Tokenizer.from_str(tokenizer.to_str())
        query_tokenizer.enable_truncation(
            max_length=spec.query_max_seq_len or spec.max_seq_len
        )
        self.tokenizer, self._query_tokenizer = tokenizer, query_tokenizer
        self.special_token_to_id = special_token_to_id

    def tokenize(self, documents, *, input_role="passage", **kwargs):
        if input_role == "passage":
            tokenizer, prefix = self.tokenizer, self.input_spec.document_prefix
        elif input_role == "query":
            tokenizer, prefix = self._query_tokenizer, self.input_spec.query_prefix
        else:
            raise ValueError("embedding input_role must be passage or query")
        # Prefix and special tokens are inside the role's total envelope.
        return tokenizer.encode_batch([prefix + text for text in documents])


class ManagedTextEmbedding:
    """One session, explicit query/passage inputs, and bounded caller batches.

    Registration and bundle verification belong to the factory. This object
    owns input roles and delegates inference/pooling to the same FastEmbed
    encoder qualified by the release. FastEmbed parallel workers are disabled;
    GPU sessions use the shared native worker.
    """

    def __init__(self, spec: EmbedModelSpec, *, providers, threads, specific_model_path, batch_limit=None):
        if not providers:
            raise ValueError('managed embedding requires an explicit provider chain')
        geometry = dict(spec.batch_geometry).get(providers[0])
        if geometry is None:
            raise ValueError("embedding needs a qualified batch geometry for its provider")
        if batch_limit is not None and (isinstance(batch_limit, bool) or not isinstance(batch_limit, int) or batch_limit < 1):
            raise ValueError('embedding batch limit must be positive')
        self._provider = providers[0]
        self._batch_limit = min(batch_limit or geometry.max_rows, geometry.max_rows)
        self._geometry = SessionGeometry(
            geometry, None if self._provider in GPU_PROVIDERS else device_memory(self._provider),
            unknown_rows=1 if self._provider in GPU_PROVIDERS else None,
        )
        self.model = _RoleEncoder(
            spec,
            geometry=self._geometry,
            providers=providers,
            threads=threads,
            specific_model_path=specific_model_path,
        )
        self.input_spec = spec
        self._batch_lock = threading.Lock()
        self._budget_observed_at = 0.0
        self._geometry.session_started()

    def _observe_budget(self):
        if time.monotonic() - self._budget_observed_at >= 2.0:
            reading = (self.model.model.device_memory() if self._provider in GPU_PROVIDERS
                       else device_memory(self._provider))
            self._geometry.observe_budget(reading)
            self._budget_observed_at = time.monotonic()

    def _planned_embed(self, texts, batch_size, input_role):
        plan = self._geometry
        iterator = iter([texts] if isinstance(texts, str) else texts)
        # Bound tokenization and saved outputs even for a streaming full build.
        window_size = min(batch_size, plan.geometry.max_rows)
        while window := list(islice(iterator, window_size)):
            encodings = self.model.tokenize(window, input_role=input_role)
            lengths = [sum(encoding.attention_mask) for encoding in encodings]
            pending = sorted(range(len(window)), key=lengths.__getitem__, reverse=True)
            results = [None] * len(window)
            crash_retried = False
            while pending:
                # Release the model-local lock too between GPU batches, so a
                # queued interactive use of this same model can make progress.
                with request_lock(self._batch_lock, provider=self._provider):
                    self._observe_budget()
                    tokens = padded_length(lengths[pending[0]])
                    group = pending[:min(batch_size, plan.rows_for(tokens))]
                    tick = time.perf_counter()
                    try:
                        values = list(
                            self.model.embed(
                                [window[index] for index in group],
                                batch_size=len(group),
                                parallel=None,
                                input_role=input_role,
                            )
                        )
                    except Exception as exc:
                        if isinstance(exc, AcceleratorWorkerCrashed) and not crash_retried:
                            crash_retried = True
                        elif (retry_rows := plan.retry_rows(exc, len(group), tokens)) is not None:
                            if isinstance(exc, AcceleratorError) and exc.preflight_refusal:
                                batch_size = min(batch_size, retry_rows)
                        elif is_capacity_refusal(exc):
                            if isinstance(exc, AcceleratorError):
                                raise
                            if self._provider in GPU_PROVIDERS:
                                raise AcceleratorError('gpu_allocation_failed', provider=self._provider,
                                                       operation=f'{input_role} embedding', detail=str(exc)) from exc
                            raise RuntimeError('Embedding ran out of memory for one passage. Free memory and retry.') from exc
                        else:
                            raise
                        # DirectML can leave an OOM session unusable. Rebuild it
                        # before retrying the same unpublished rows at a safe size.
                        if needs_session_rebuild(exc, self._provider):
                            self.model.model.close()
                            self.model.load_onnx_model()
                            plan.session_started()
                        self._budget_observed_at = 0.0
                        continue
                    elapsed = getattr(self.model.model, 'last_run_seconds', None)
                    seconds = elapsed if isinstance(elapsed, float) else time.perf_counter() - tick
                    if len(values) != len(group):
                        raise RuntimeError("embedding batch returned the wrong number of vectors")
                    if plan.ran_like_overflow(len(group), tokens, seconds):
                        plan.note_overflow(len(group), tokens)
                    plan.note_completed_batch(len(group), tokens)
                    for index, value in zip(group, values, strict=True):
                        results[index] = value
                    del pending[:len(group)]
            yield from results

    def embed(self, texts, batch_size=64, parallel=None, *, input_role="passage"):
        if parallel is not None:
            raise ValueError("managed embedding does not use nested model workers")
        if input_role not in ("passage", "query"):
            raise ValueError("embedding input_role must be passage or query")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("embedding batch size must be positive")
        yield from self._planned_embed(texts, min(batch_size, self._batch_limit), input_role)


def create_embedder(
    model_id: str,
    *,
    providers: list[str],
    threads: int,
    specific_model_path: str,
    batch_limit: int | None = None,
):
    """Create the release embedder on its resolved, qualified provider chain."""
    from daecore.inference.model.registry import get_embed_spec

    spec = get_embed_spec(model_id)
    if spec is None:
        raise ValueError(f"unregistered Daecore embedder: {model_id!r}")
    if not providers or any(p in spec.unsupported_providers for p in providers):
        raise ValueError("the requested provider chain is not qualified for this embedder")
    return ManagedTextEmbedding(
        spec,
        providers=providers,
        threads=threads,
        specific_model_path=specific_model_path,
        batch_limit=batch_limit,
    )
