"""Embedders for builds: the factory and the build embedder lease."""
from __future__ import annotations

import sys
import time

from daecore import envconf, term
from daecore.inference.profile import ModelRole
from daecore.inference.providers import embedder_providers
from daecore.observability import profile_io as _profile_io
from daecore.storage.index import model_policy


def _emit_embed_init(stage: str, dt_ms: float | None = None) -> None:
    """Embedder-init profile line; same dual-sink shape as `server._profile`.

    File sink always (durable trace for the next cold-start hang
    reproduction); stderr gated on `DAECORE_PROFILE_WARMUP=1`. Prefix
    `embed_init.` mirrors `rerank_init.` so traces grep apart cleanly.
    """
    if dt_ms is None:
        line = f"daecore profile: embed_init.{stage}"
    else:
        line = f"daecore profile: embed_init.{stage} {dt_ms:.1f}ms"
    _profile_io.profile_write(line)
    if bool(envconf.get('DAECORE_PROFILE_WARMUP')):
        from daecore.term import emit_line
        emit_line(line, stream=sys.stderr)

# Tunable for memory pressure. fastembed default is 256 — far too large for
# bge-large on 8-16GB Windows boxes. 32 fits comfortably in <2GB peak.
EMBED_BATCH_SIZE = int(envconf.get('DAECORE_EMBED_BATCH_SIZE'))


def _embedder_seq_len(model_id: str | None) -> int:
    """The sequence window `model_id`'s embedder actually runs at — the driver of
    memory planning and progress estimates. Delegates to the
    single source of truth (`config.effective_embedder_max_seq`), which
    reads the model spec's `max_seq_len` or falls back to RETRIEVAL_PASSAGE_TOTAL_TOKENS."""
    from daecore.config import effective_embedder_max_seq
    return effective_embedder_max_seq(model_id or model_policy.EMBED_MODEL)


# One demotion notice per process: the filter runs on every embedder
# construction (builds, warm passes, memory projection), and the operator
# needs the fact once, not once per stage.
_provider_filter_noticed = False


def embed_providers_for_model(model_id: str, providers=None) -> list[str]:
    """Execution providers for serving `model_id`'s registered embed graph.

    Resolves the bulk-path providers when none are given, then removes any
    provider the registered spec excludes (`EmbedModelSpec.unsupported_providers`).
    ONNX Runtime does not refuse a graph its provider cannot execute natively —
    it silently partitions execution across CPU and the accelerator with a
    boundary copy per split, which for a quantized graph on CUDA means
    CPU-bound throughput plus arena-exhaustion build failures. The spec that
    pins the graph therefore also pins its exclusions; the reranker keeps its
    own selection. Demoting the lead provider is announced — an accelerator
    downgrade that only shows up as a slow build is how the CUDA pairing
    shipped unnoticed.
    """
    global _provider_filter_noticed
    resolved = (
        list(providers) if providers is not None else embedder_providers()
    )
    from daecore.inference.model.registry import filter_embed_providers

    filtered = filter_embed_providers(model_id, resolved)
    if resolved and filtered and filtered[0] != resolved[0]:
        if not _provider_filter_noticed:
            _provider_filter_noticed = True
            term.step(
                'warn',
                'Embedder provider demoted',
                detail=(
                    f'{model_id} does not serve on {resolved[0]}; bulk '
                    f'embedding runs on {filtered[0]}'
                ),
                stream=sys.stderr,
            )
        _profile_io.profile_write(
            'daecore profile: embed_init.provider_filter '
            f'{resolved[0]}->{filtered[0]}'
        )
    return filtered


def make_embedder(
    providers=None,
    model_id: str | None = None,
    *,
    cpu_batch_cap: int | None = None,
    share_with=None,
    role=ModelRole.CORPUS_EMBEDDING,
):
    """Return the release-fixed managed embedder, serving ``role``.

    ``model_id`` remains explicit so stored-index identity and every serving
    call meet at one validator; any value other than this release's pinned
    model is refused before network or model construction.

    Per-stage `_emit_embed_init` instrumentation captures where cold-start
    cost lives: provider resolution / model id check / module import /
    constructor call (the opaque part inside fastembed).
    The `factory_call` stage is the one to watch on cold disk
    — observed 1234s on Win11 reconnect 2026-05-09, even with CPU-only
    `query_path_providers()` (no GPU compilation involved).
    """
    t_total = time.perf_counter()
    _emit_embed_init('entry')
    if providers is None:
        t = time.perf_counter()
        providers = embedder_providers()
        _emit_embed_init('provider_resolve', (time.perf_counter() - t) * 1000)
    effective = model_id or model_policy.EMBED_MODEL
    t = time.perf_counter()
    # Release-model check before any download.
    model_policy.check_model_allowed(effective, model_policy.ALLOWED_EMBEDDER_MODELS, 'embedder')
    _emit_embed_init('allow_list_check', (time.perf_counter() - t) * 1000)
    # Registry exclusions apply to explicit provider lists too: an explicit
    # CUDA request for a graph with no CUDA realization is the same broken
    # session either way.
    providers = embed_providers_for_model(effective, providers)
    _profile_io.profile_write(
        f"daecore profile: embed_init.state branch=managed "
        f"model={effective} providers={providers}"
    )
    t = time.perf_counter()
    from daecore.inference.roles.embedding import create_embedder
    _emit_embed_init('fastembed_import', (time.perf_counter() - t) * 1000)
    # Register and stage the release ONNX encoder;
    # returns the exact local directory the release manifest stages.
    from daecore.inference.model.registry import register_embed_model
    specific_path = register_embed_model(effective)
    t = time.perf_counter()
    # The managed encoder uses the shared resident-session factory: bounded
    # threads, idle spinning disabled, and Vulkan isolated in its worker.
    from daecore.inference.providers import resident_intra_op_threads
    threads = resident_intra_op_threads()

    def _load_fastembed():
        return create_embedder(
            effective,
            providers=providers,
            threads=threads,
            specific_model_path=specific_path,
            batch_limit=cpu_batch_cap if providers[0] == "CPUExecutionProvider" else None,
            role=role,
            **({'share_with': share_with} if share_with is not None else {}),
        )

    result = _load_fastembed()
    _emit_embed_init('factory_call', (time.perf_counter() - t) * 1000)
    _emit_embed_init('total', (time.perf_counter() - t_total) * 1000)
    return result


class BuildEmbedderLease:
    """The build-local dense embedder session, constructed on first use with the configured providers."""

    def __init__(self, *, model_id: str, providers=None, cpu_batch_cap: int | None = None):
        self._model_id = model_id
        self._providers = tuple(providers) if providers is not None else None
        self._cpu_batch_cap = cpu_batch_cap
        self._session = None
        self.constructions = 0

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def live(self) -> bool:
        return self._session is not None

    def session(self):
        if self._session is None:
            providers = (
                list(self._providers) if self._providers is not None else None
            )
            if self._cpu_batch_cap is None:
                self._session = make_embedder(
                    providers=providers,
                    model_id=self._model_id,
                )
            else:
                self._session = make_embedder(
                    providers=providers,
                    model_id=self._model_id,
                    cpu_batch_cap=self._cpu_batch_cap,
                )
            self.constructions += 1
        return self._session

    def embed(self, texts, batch_size: int = EMBED_BATCH_SIZE, parallel=None):
        return self.session().embed(texts, batch_size=batch_size, parallel=parallel)

    def release(self) -> None:
        if self._session is not None:
            # Native finalizers defer disposal until later scheduler work.
            # Builds release now; retain the owner if close needs a retry.
            self._session.close()
            self._session = None


def embed_passages(chunks, embedder):
    """Embed the new passage texts in bounded batches under the build's embedder lease."""
    from itertools import batched

    from daecore.storage.index import chunk_projection
    from daecore.storage.index.vector_encoding import pack_embedding

    vectors = {}
    for batch in batched(chunks, EMBED_BATCH_SIZE):
        outputs = embedder.embed([c['content'] for c in batch], batch_size=len(batch), parallel=None)
        for chunk, vector in zip(batch, outputs, strict=True):
            chunk_id = chunk_projection.resolve_chunk_id(chunk, workspace_id=chunk['workspace_id'])
            vectors[chunk_id] = pack_embedding(vector)
    return vectors
