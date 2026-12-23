"""Role-specific input geometry over one managed embedding session."""

from __future__ import annotations

import threading
import time
import uuid
import weakref
from itertools import islice
from pathlib import Path
from typing import NamedTuple

import numpy as np
from tokenizers import Tokenizer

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


class _RoleEncoder:
    """The search model: its tokenizers for passages and queries, and one session in the model worker.

    The graph pools and normalizes its own output, so a run returns one finished vector per text.
    """

    def __init__(self, spec: EmbedModelSpec, *, providers, threads, specific_model_path, geometry=None):
        from daecore.inference.sessions.model_worker import create_resident_session

        if spec.pooling != 'DISABLED' or spec.normalize:
            raise ValueError('the embedding graph must pool and normalize its own output')
        self.input_spec = spec
        bundle = Path(specific_model_path)
        # Prepare everything that can fail in the tokenizers before a native session takes its memory.
        self.tokenizer = _passage_tokenizer(bundle, spec, providers[0])
        # Keep this read last. On Linux it also gives back the memory that the read above has freed.
        self._query = (query_tokenizer_for_bundle(bundle, self.tokenizer, verified_view=EMBEDDING_QUERY_VIEW),
                       self.tokenizer.padding)
        self.model_path = bundle / spec.onnx_file
        self.model = LockedSession(create_resident_session(
            self.model_path, providers=list(providers), intra_op_threads=threads,
            geometry=geometry.geometry if geometry is not None else None,
        ))

    def tokenize(self, documents, *, input_role='passage'):
        if input_role == 'passage':
            return self.tokenizer.encode_batch([self.input_spec.document_prefix + text for text in documents])
        if input_role == 'query':
            return self._tokenize_queries(documents)
        raise ValueError('embedding input_role must be passage or query')

    def _tokenize_queries(self, documents):
        """Queries share the vocabulary but are read whole: one past its window is refused, never cut."""
        tokenizer, padding = self._query
        window = self.input_spec.query_max_seq_len or self.input_spec.max_seq_len
        rows = []
        for text in documents:
            row = tokenizer.encode(self.input_spec.query_prefix + text)
            if len(row) > window:
                raise QueryWindowExceeded(model='embedder', tokens=len(row), limit=window)
            rows.append(row)
        width = _padded_width(max(map(len, rows), default=0), padding)
        for row in rows:
            row.pad(width, direction=padding['direction'], pad_id=padding['pad_id'],
                    pad_type_id=padding['pad_type_id'], pad_token=padding['pad_token'])
        return rows

    def _fit(self, rows, longest):
        """The rows with only the padding this group needs. The planner tokenized a whole window, and a group may
        shrink again after a refusal."""
        padding = self._query[1]
        width, held = _padded_width(longest, padding), len(rows[0])
        if width == held:
            return rows
        keep = slice(held - width, None) if padding['direction'] == 'left' else slice(width)
        return [_InputRow(row.ids[keep], row.attention_mask[keep]) for row in rows]

    def embed(self, rows, longest):
        """One vector per row of ``tokenize``, in order. ``longest`` counts the tokens of the longest text."""
        rows = self._fit(rows, longest)
        vectors = self.model.run(None, {
            'input_ids': np.array([row.ids for row in rows], dtype=np.int64),
            'attention_mask': np.array([row.attention_mask for row in rows], dtype=np.int64),
        })[0]
        if vectors.ndim != 2:
            raise ValueError(f'the embedding graph returned shape {vectors.shape}, not one vector per text')
        return vectors


def _passage_tokenizer(bundle: Path, spec: EmbedModelSpec, provider: str) -> Tokenizer:
    """The bundle's tokenizer, which carries its own padding, cut to the passage limit.

    Queries and chunk counts share its vocabulary. This view alone is mutable.
    """
    tokenizer = Tokenizer.from_file(str(bundle / 'tokenizer.json'))
    if tokenizer.padding is None:
        raise ValueError(f'the tokenizer in {bundle} names no padding')
    tokenizer.enable_truncation(max_length=spec.max_seq_len)
    if provider == 'WebGpuExecutionProvider':
        tokenizer.enable_padding(**{**tokenizer.padding, 'pad_to_multiple_of': PAD_MULTIPLE})
    return tokenizer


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


def _is_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


class _CallLimits:
    """How many rows one embed call may batch. What a refusal lowers stays lowered for the rest of the call, so no
    limit grows back within the call that lowered it."""

    def __init__(self, rows: int):
        self._rows = rows
        self._lowered: dict[int, int] = {}

    def rows_for(self, plan: SessionGeometry, tokens: int) -> int:
        return min(self._rows, plan.batch_rows(tokens), self._lowered.get(tokens, self._rows))

    def lower(self, tokens: int, rows: int, *, every_length: bool) -> None:
        self._lowered[tokens] = min(self._lowered.get(tokens, rows), rows)
        if every_length:
            self._rows = min(self._rows, rows)


class _Window:
    """The rows of a bounded run of texts, which wait longest first, and the vectors they receive."""

    def __init__(self, rows):
        self.rows = rows
        self.lengths = [sum(row.attention_mask) for row in rows]
        self.pending = sorted(range(len(rows)), key=self.lengths.__getitem__, reverse=True)
        self.results = [None] * len(rows)

    def finish(self, group, vectors) -> None:
        for index, vector in zip(group, vectors, strict=True):
            self.results[index] = vector
        del self.pending[:len(group)]


class ManagedTextEmbedding:
    """An independent batch plan over one explicitly owned native session.

    Registration and bundle verification belong to the factory. This object
    owns input roles. Every session runs in the model worker for its provider.
    ``role`` is the placement role this view serves, which its successful
    batches prove, whatever the input role of the text; a view that serves
    none (``role=None``) proves nothing.
    """

    def __init__(self, spec: EmbedModelSpec, *, providers, threads, specific_model_path,
                 batch_limit=None, share_with=None, role=ModelRole.CORPUS_EMBEDDING):
        if not providers:
            raise ValueError('managed embedding requires an explicit provider chain')
        geometry = dict(spec.batch_geometry).get(providers[0])
        if geometry is None:
            raise ValueError("embedding needs a qualified batch geometry for its provider")
        if batch_limit is not None and not _is_count(batch_limit):
            raise ValueError('embedding batch limit must be positive')
        self._provider = providers[0]
        self._role = role
        self._batch_limit = min(batch_limit or geometry.max_rows, geometry.max_rows)
        self._geometry = SessionGeometry(geometry, None)
        self._contract = _session_contract(spec, providers, threads, specific_model_path, self._batch_limit)
        self._closed = False
        self._native = self._session_of(share_with)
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

    def _session_of(self, other) -> _EmbeddingSession | None:
        """The open native session of a view with the same contract, joined, or None."""
        if not isinstance(other, ManagedTextEmbedding) or self._contract != other._contract:
            return None
        native = other._native
        with native.lock:
            if other._closed or native.closed:
                return None
            native.views.add(self)
            return native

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

    def _follow_session(self, generation) -> None:
        """Start the batch plan over once the native session has been replaced."""
        if generation != self._seen_generation:
            self._geometry.session_started()
            self._budget_observed_at = 0.0
            self._seen_generation = generation

    def _planned_embed(self, texts, batch_size, input_role):
        iterator = iter([texts] if isinstance(texts, str) else texts)
        # Bound tokenization and saved outputs even for a streaming full build.
        window_size = min(batch_size, self._geometry.geometry.max_rows)
        limits = _CallLimits(batch_size)
        while taken := list(islice(iterator, window_size)):
            window = _Window(self.model.tokenize(taken, input_role=input_role))
            while window.pending:
                # Release the model-local lock too between GPU batches, so a
                # queued interactive use of this same model can make progress.
                with request_lock(self._batch_lock, provider=self._provider):
                    self._embed_group(window, limits, input_role)
            yield from window.results

    def _embed_group(self, window: _Window, limits: _CallLimits, input_role: str) -> None:
        """Embed the longest waiting texts that fit one batch. A refusal leaves them waiting under a lower limit."""
        if self._closed:
            raise ValueError('embedding view is closed')
        encoder, generation = self._native.snapshot()
        self._follow_session(generation)
        self._observe_budget()
        tokens = padded_length(window.lengths[window.pending[0]])
        group = window.pending[:limits.rows_for(self._geometry, tokens)]
        started = time.perf_counter()
        try:
            # A window is one unit of work. Its last batch releases the arena without reading ahead from a lazy input
            # or holding back finished outputs.
            with inference_batch(final=len(group) == len(window.pending), plan=self._geometry,
                                 rows=len(group), tokens=tokens):
                vectors = list(encoder.embed([window.rows[index] for index in group], window.lengths[group[0]]))
        except Exception as exc:
            if not self._can_retry(exc, limits, len(group), tokens, input_role):
                raise
            self._budget_observed_at = 0.0
            return
        self._follow_session(getattr(encoder.model, 'execution_identity', id(encoder.model)))
        elapsed = getattr(encoder.model, 'last_run_seconds', None)
        seconds = elapsed if isinstance(elapsed, float) else time.perf_counter() - started
        if len(vectors) != len(group):
            raise RuntimeError("embedding batch returned the wrong number of vectors")
        if self._role is not None:
            ROLE_HEALTH.succeeded(self._role, self._provider, model=getattr(encoder, 'model_path', None),
                                  realization=self._realization_of(encoder.model),
                                  session=session_identity(encoder.model))
        self._geometry.observe_completed(len(group), tokens, seconds)
        window.finish(group, vectors)

    def _can_retry(self, exc: Exception, limits: _CallLimits, rows: int, tokens: int, input_role: str) -> bool:
        """Lower the call's limits when a smaller batch can still pass. False for a fault no batch size changes, such
        as caller expiry or a bad input, which does not invalidate a healthy shared native session."""
        if isinstance(exc, ExecutionQueueLockError):
            return False
        fewer = self._geometry.retry_rows(exc, rows, tokens)
        if fewer is not None:
            limits.lower(tokens, fewer, every_length=isinstance(exc, AcceleratorError) and exc.preflight_refusal)
            return True
        if is_capacity_refusal(exc) and not isinstance(exc, AcceleratorError):
            raise AcceleratorError('gpu_allocation_failed', provider=self._provider,
                                   operation=f'{input_role} embedding', detail=str(exc)) from exc
        return False

    def embed(self, texts, batch_size=64, parallel=None, *, input_role="passage"):
        if self._closed:
            raise ValueError('embedding view is closed')
        if parallel is not None:
            raise ValueError("managed embedding does not use nested model workers")
        if input_role not in ("passage", "query"):
            raise ValueError("embedding input_role must be passage or query")
        if not _is_count(batch_size):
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
