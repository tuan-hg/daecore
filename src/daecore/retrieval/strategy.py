"""
Daecore — index strategy selector.

Single source of truth for "what build/maintain strategy fits the current
corpus size + chosen embedder?". Designed to grow into Tiers 2-4 only when
measured workloads show the simple Tier-1 path is no longer sufficient.

## Tier 1 (current, shipped)

Single-process indexer, batched embedding (`batch_size=32, parallel=1`),
content-hash incremental cache, optional ONNX EP override for GPU
acceleration. Empirically validated:

    1881 chunks @ 1024-dim (bge-large-en-v1.5):
      - Cold rebuild (CPU)      ~85 min   (one-time per embedder swap)
      - Cold rebuild (DML/GPU)  ~2.1 min  (RTX 3060 Ti, DAECORE_USE_GPU=dml)
      - Warm rebuild            ~3-6 sec  (touches only changed chunks)
      - Peak RAM                <2 GB     (CPU); ~3 GB (DML — VRAM offloaded)

Good through ~100K chunks at the same embedder for query-latency reasons
(brute-force vector scan stays under 50ms p95). Cold-rebuild walltime is
the orthogonal concern — past ~10K chunks on CPU it starts to hurt; use
DAECORE_USE_GPU=dml to push that ceiling out. Warm rebuilds are constant
in `(chunks_changed × per-chunk-embed-time)` regardless of corpus size.

### GPU acceleration (Tier 1 sub-lever)

Set `DAECORE_USE_GPU=dml` (or `=cuda` if `onnxruntime-gpu` + CUDA 12 + cuDNN 9
runtime are installed) before running the indexer. The query path stays on
CPU regardless — single-shot inference latency is best on CPU; GPU's win
is bulk inference throughput. See `retrieval/indexer.py` for the
EP-pinning logic.

## Tier 2 (deferred — parallel embedding)

**Activation criteria** (BOTH must fire):
  - Cold rebuild p95 > 4 hours
  - OR peak RAM > 8 GB during embedding

**What it adds**: multi-process embedding workers (process pool sized by
CPU count). Each worker handles a chunk shard; rendezvous in a single
SQLite writer.

**Why deferred**: the cache+batched approach already keeps cold rebuilds
under 4hrs for any corpus Daecore should plausibly hold locally. Parallel adds
complexity (worker IPC, batch coordination, partial-failure semantics)
that earns its keep only when wall-clock is genuinely painful.

## Tier 3 (deferred — managed embedding service)

**Activation criteria**:
  - A fleet of daecore instances exists (multi-machine), OR
  - Embedder model load competes with foreground workloads on a shared box

**What it adds**: extract the embedder into a daemon (FastAPI / uvicorn)
with its own RAM budget. Daecore indexer talks to it over localhost or LAN.

**Why deferred**: single-user, single-machine workflow today.

## Tier 4 (deferred — vector database)

**Activation criteria**:
  - p95 query latency > 50ms in production traces, OR
  - sqlite-vec single-file no longer fits the durability story

**What it adds**: swap sqlite-vec for Qdrant / Milvus / pgvector. The
`storage.py` module is the abstraction boundary that makes this clean.

**Why deferred**: current sqlite-vec p95 is ~5ms on 1617 chunks at
1024-dim — three orders of magnitude under the threshold.

---

## Design rationale (2026-04-26 advisor consult)

> "Building dormant code for activation in 5-12 years is YAGNI in its
>  purest form. The 'future-proof architecture' story is the selector
>  function with stubs, not pre-implemented tiers."

Selector + documented thresholds IS the adaptive architecture. Each tier
gets implemented when its activation criteria fire — not before.
"""

# Tier 1 covers up to ~100K chunks at 768-dim brute-force vector scan.
# Past 100K, query p95 starts approaching 50ms (sqlite-vec is linear in
# corpus size for cosine search) and a Tier 4 vector DB starts to win.
# The cold-rebuild wall-clock concern is orthogonal — see LIMITATIONS.md
# for the per-embedder cold-rebuild envelope. With DAECORE_USE_GPU=dml,
# cold rebuild scales ~40x faster than CPU.
TIER1_MAX_CHUNKS = 100_000

INDEX_STRATEGIES = ('tier1_cached_bulk',)


def select_index_strategy(chunk_count: int) -> str:
    """Return the index strategy id for a given corpus size.

    Raises NotImplementedError for chunk counts beyond Tier 1's empirical
    envelope. The exception message points at activation criteria so a
    future operator knows what to build.
    """
    if chunk_count <= TIER1_MAX_CHUNKS:
        return 'tier1_cached_bulk'
    raise NotImplementedError(
        f"Tier 2+ index strategy not implemented (chunk_count={chunk_count}). "
        f"Tier 1 covers up to {TIER1_MAX_CHUNKS} chunks; past this, query "
        f"latency on the brute-force vector scan starts crossing 50ms p95 "
        f"and a real vector DB (Qdrant / Milvus / pgvector) wins. "
        f"Activation criteria for higher tiers are in this module's docstring."
    )


def describe_strategy(strategy: str) -> str:
    """Human-readable one-liner about the named strategy."""
    return {
        'tier1_cached_bulk': (
            "single-process indexer; batched embedding (batch_size=32, parallel=1); "
            "content-hash cache for incremental rebuilds. Cold rebuild scales "
            "linearly per embedder: bge-base-768 ~7min/2.5K chunks CPU, ~50s GPU; "
            "bge-large-1024 ~85min/1.9K chunks CPU, ~2min DML. "
            "Warm ~3-6s for <=10 changed chunks."
        ),
    }.get(strategy, '<unknown strategy>')
