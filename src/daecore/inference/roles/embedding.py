"""Role-specific input geometry over one managed FastEmbed session."""

from __future__ import annotations

import threading
import time
import uuid
import weakref
from itertools import islice
from pathlib import Path
from typing import NamedTuple

from fastembed.common.preprocessor_utils import load_tokenizer
from fastembed.text.custom_text_embedding import CustomTextEmbedding

from daecore._exclusive_lock import ExecutionQueueLockError
from daecore.inference.batch_geometry import (
    PAD_MULTIPLE,
    SessionGeometry,
    padded_length,
)
from daecore.inference.execution import inference_batch, request_lock
from daecore.inference.failures import AcceleratorError, is_capacity_refusal
from daecore.inference.model.registry import EMBEDDING_QUERY_VIEW, EmbedModelSpec
from daecore.inference.profile import ModelRole
from daecore.inference.role_health import ROLE_HEALTH, session_identity
from daecore.inference.sequence_budget import QueryWindowExceeded
from daecore.inference.sessions.locked_session import LockedSession
from daecore.tokenizer_assets import query_tokenizer_for_bundle


def _padded_width(length, padding):
    multiple = padding['pad_to_multiple_of'] or 1
    return ((padding['length'] or length) + multiple - 1) // multiple * multiple


class _InputRow(NamedTuple):
    ids: list[int]
    attention_mask: list[int]


class _RoleEncoder(CustomTextEmbedding):
    def __init__(self, spec: EmbedModelSpec, *, geometry=None, **kwargs):
        self.input_spec = spec
        self._geometry = geometry
        super().__init__(spec.model_id, **kwargs)

    def _load_onnx_model(self, model_dir, model_file, threads, providers=None, **_kwargs):
        from daecore.inference.sessions.model_worker import create_resident_session

        if not providers:
            raise ValueError("managed embedding requires an explicit provider chain")
        tokenizer, special_token_to_id = load_tokenizer(model_dir=model_dir)
        spec = self.input_spec
        # The passage view alone is mutable. Query and chunk encodings share
        # the disk vocabulary when FastEmbed's special-token map preserves it.
        tokenizer.enable_truncation(max_length=spec.max_seq_len)
        if providers[0] == "WebGpuExecutionProvider":
            tokenizer.enable_padding(
                **{**tokenizer.padding, "pad_to_multiple_of": PAD_MULTIPLE}
            )
        query = query_tokenizer_for_bundle(Path(model_dir), tokenizer, verified_view=EMBEDDING_QUERY_VIEW), tokenizer.padding
        # Prepare all fallible tokenizer state before allocating a replacement.
        # A failed reload must not leave an unowned native session behind.
        self.model_path = Path(model_dir) / model_file
        session = LockedSession(create_resident_session(
            self.model_path,
            providers=list(providers),
            intra_op_threads=threads,
            geometry=self._geometry.geometry if self._geometry is not None else None,
        ))
        self.model = session
        self.tokenizer, self._query = tokenizer, query
        self.special_token_to_id = special_token_to_id

    def tokenize(self, documents, *, input_role="passage", prepared=None, **kwargs):
        if prepared is not None:
            # The planner encoded a whole window. FastEmbed needs only the
            # padding for this group, which may shrink again after a refusal.
            rows, longest = prepared
            padding = self._query[1]
            if not padding:
                return rows
            width = _padded_width(longest, padding)
            if width == len(rows[0]):
                return rows
            keep = slice(len(rows[0]) - width, None) if padding['direction'] == 'left' else slice(width)
            return [_InputRow(row.ids[keep], row.attention_mask[keep]) for row in rows]
        if input_role == "passage":
            return self.tokenizer.encode_batch([self.input_spec.document_prefix + text for text in documents])
        if input_role != "query":
            raise ValueError("embedding input_role must be passage or query")
        tokenizer, padding = self._query
        window = self.input_spec.query_max_seq_len or self.input_spec.max_seq_len
        encodings = []
        for text in documents:
            item = tokenizer.encode(self.input_spec.query_prefix + text)
            if len(item) > window:
                raise QueryWindowExceeded(model='embedder', tokens=len(item), limit=window)
            encodings.append(item)
        if padding and encodings:
            length = _padded_width(max(map(len, encodings)), padding)
            for item in encodings:
                item.pad(length, direction=padding['direction'], pad_id=padding['pad_id'],
                         pad_type_id=padding['pad_type_id'], pad_token=padding['pad_token'])
        return encodings


class _EmbeddingSession:
    """One encoder shared by explicit views; its proxy owns native replacement."""

    def __init__(self, encoder, provider):
        self.encoder, self.provider = encoder, provider
        self.identity = uuid.uuid4().hex
        self.closed = False
        self.lock = threading.RLock()
        self.views = weakref.WeakSet()

    def snapshot(self):
        # Construction is a dependency, never a lease across tokenization or
        # native batches. The executing session still owns scheduler admission.
        with request_lock(self.lock, provider=self.provider, availability_wait=False):
            if self.closed:
                raise ValueError('embedding session is closed')
            model = self.encoder.model
            return self.encoder, getattr(model, 'execution_identity', id(model))

    def close_view(self, view):
        with self.lock:
            if view._closed:
                return
            if not any(other is not view and not other._closed for other in self.views):
                self.encoder.model.close()
                self.closed = True
            self.views.discard(view)
            view._closed = True


def _session_contract(spec, providers, threads, path, batch_limit):
    import onnxruntime

    from daecore.inference.providers import provider_entries

    # Artifact bytes, preprocessing and geometry are release-bound by spec.
    # Provider entries bind stable execution/device options. The allocation
    # cap sampled at construction stays on that physical session; live
    # admission still checks every batch and is not a second sharing key.
    options = tuple((entry, ()) if isinstance(entry, str) else
                    (entry[0], tuple(sorted(entry[1].items())))
                    for entry in provider_entries(list(providers)))
    return (spec, tuple(providers), options, threads, str(Path(path).resolve()),
            batch_limit, onnxruntime.__version__)


class ManagedTextEmbedding:
    """An independent batch plan over one explicitly owned native session.

    Registration and bundle verification belong to the factory. This object
    owns input roles and delegates inference/pooling to the same FastEmbed
    encoder qualified by the release. FastEmbed parallel workers are disabled;
    every session runs in the model worker for its provider. ``role`` is the
    placement role this view serves, which its successful batches prove, whatever
    the input role of the text; a view that serves none (``role=None``) proves
    nothing.
    """

    def __init__(self, spec: EmbedModelSpec, *, providers, threads, specific_model_path,
                 batch_limit=None, share_with=None, role=ModelRole.CORPUS_EMBEDDING):
        if not providers:
            raise ValueError('managed embedding requires an explicit provider chain')
        geometry = dict(spec.batch_geometry).get(providers[0])
        if geometry is None:
            raise ValueError("embedding needs a qualified batch geometry for its provider")
        if batch_limit is not None and (isinstance(batch_limit, bool) or not isinstance(batch_limit, int) or batch_limit < 1):
            raise ValueError('embedding batch limit must be positive')
        self._provider = providers[0]
        self._role = role
        self._batch_limit = min(batch_limit or geometry.max_rows, geometry.max_rows)
        self._geometry = SessionGeometry(geometry, None)
        self._contract = _session_contract(spec, providers, threads, specific_model_path, self._batch_limit)
        self._closed = False
        self._native = None
        if isinstance(share_with, ManagedTextEmbedding) and self._contract == share_with._contract:
            candidate = share_with._native
            with candidate.lock:
                if not share_with._closed and not candidate.closed:
                    self._native = candidate
                    candidate.views.add(self)
        if self._native is None:
            encoder = _RoleEncoder(
                spec, geometry=self._geometry, providers=providers, threads=threads,
                specific_model_path=specific_model_path,
            )
            self._native = _EmbeddingSession(encoder, self._provider)
            self._native.views.add(self)
        self.input_spec = spec
        self._batch_lock = threading.Lock()
        self._budget_observed_at = 0.0
        session = self._native.encoder.model
        self._seen_generation = getattr(session, 'execution_identity', id(session))
        self._geometry.session_started()

    @property
    def model(self):
        return self._native.encoder

    @property
    def realized_provider(self) -> str:
        """The lead provider the built session actually runs on."""
        return self._native.encoder.model.get_providers()[0]

    def _realization_of(self, session) -> str | None:
        """The registered realization ``session`` runs as; None when it runs off this view's requested lead."""
        from daecore.inference.profile import realization_on

        lead = session.get_providers()[0]
        return realization_on(self._role, lead) if lead == self._provider else None

    @property
    def execution_identity(self):
        native = self._native
        if self._closed or native.closed:
            return None
        session = native.encoder.model
        token = getattr(session, 'execution_identity', id(session))
        # An identity observation cannot wait on reconstruction or retain an
        # invalidated generation. Retirement makes ready false before closing.
        if token is None or native.closed:
            return None
        return self._contract, native.identity, token

    def close(self):
        self._native.close_view(self)

    def _observe_budget(self):
        if time.monotonic() - self._budget_observed_at >= 2.0:
            reading = self.model.model.device_memory()
            self._geometry.observe_budget(reading)
            self._budget_observed_at = time.monotonic()

    def _planned_embed(self, texts, batch_size, input_role):
        plan = self._geometry
        iterator = iter([texts] if isinstance(texts, str) else texts)
        # Bound tokenization and saved outputs even for a streaming full build.
        window_size = min(batch_size, plan.geometry.max_rows)
        # A bucket this call lowered stays lowered for the rest of the call,
        # so no ceiling grows back within the call that lowered it.
        lowered: dict[int, int] = {}
        while window := list(islice(iterator, window_size)):
            encodings = self.model.tokenize(window, input_role=input_role)
            lengths = [sum(encoding.attention_mask) for encoding in encodings]
            pending = sorted(range(len(window)), key=lengths.__getitem__, reverse=True)
            results = [None] * len(window)
            while pending:
                # Release the model-local lock too between GPU batches, so a
                # queued interactive use of this same model can make progress.
                with request_lock(self._batch_lock, provider=self._provider):
                    if self._closed:
                        raise ValueError('embedding view is closed')
                    encoder, generation = self._native.snapshot()
                    if generation != self._seen_generation:
                        plan.session_started()
                        self._budget_observed_at = 0.0
                        self._seen_generation = generation
                    self._observe_budget()
                    tokens = padded_length(lengths[pending[0]])
                    group = pending[:min(batch_size, plan.batch_rows(tokens), lowered.get(tokens, batch_size))]
                    tick = time.perf_counter()
                    try:
                        # Each bounded window is an inference unit. Its last
                        # batch releases the arena without reading ahead from
                        # a lazy input or delaying already-complete outputs.
                        with inference_batch(final=len(group) == len(pending), plan=plan,
                                             rows=len(group), tokens=tokens):
                            values = list(
                                encoder.embed(
                                    [window[index] for index in group],
                                    batch_size=len(group),
                                    parallel=None,
                                    input_role=input_role,
                                    prepared=([encodings[i] for i in group], lengths[group[0]]),
                                )
                            )
                    except Exception as exc:
                        if isinstance(exc, ExecutionQueueLockError):
                            raise
                        if (retry_rows := plan.retry_rows(exc, len(group), tokens)) is not None:
                            lowered[tokens] = min(lowered.get(tokens, retry_rows), retry_rows)
                            if isinstance(exc, AcceleratorError) and exc.preflight_refusal:
                                batch_size = min(batch_size, retry_rows)
                        elif is_capacity_refusal(exc):
                            if isinstance(exc, AcceleratorError):
                                raise
                            raise AcceleratorError('gpu_allocation_failed', provider=self._provider,
                                                   operation=f'{input_role} embedding', detail=str(exc)) from exc
                        else:
                            # Caller expiry and unrelated input errors do not
                            # invalidate a healthy shared native session.
                            raise
                        self._budget_observed_at = 0.0
                        continue
                    actual = getattr(encoder.model, 'execution_identity', id(encoder.model))
                    if actual != generation:
                        plan.session_started()
                        self._seen_generation = actual
                        self._budget_observed_at = 0.0
                    elapsed = getattr(self.model.model, 'last_run_seconds', None)
                    seconds = elapsed if isinstance(elapsed, float) else time.perf_counter() - tick
                    if len(values) != len(group):
                        raise RuntimeError("embedding batch returned the wrong number of vectors")
                    if self._role is not None:
                        ROLE_HEALTH.succeeded(self._role, self._provider, model=getattr(encoder, 'model_path', None),
                                              realization=self._realization_of(encoder.model),
                                              session=session_identity(encoder.model))
                    plan.observe_completed(len(group), tokens, seconds)
                    for index, value in zip(group, values, strict=True):
                        results[index] = value
                    del pending[:len(group)]
            yield from results

    def embed(self, texts, batch_size=64, parallel=None, *, input_role="passage"):
        if self._closed:
            raise ValueError('embedding view is closed')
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
    share_with=None,
    role=ModelRole.CORPUS_EMBEDDING,
):
    """Create the release embedder on its resolved, qualified provider chain, serving ``role``."""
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
        share_with=share_with,
        role=role,
    )
