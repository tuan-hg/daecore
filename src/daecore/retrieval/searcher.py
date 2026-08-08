"""
Daecore searcher — hybrid retrieval over SQLite (sqlite-vec + FTS5).

Two search modes:
  * `search(query_embedding, ...)`  — dense cosine via sqlite-vec, threshold filter,
    for callers that explicitly request the dense-only lane.
  * `hybrid_search(query_text, query_embedding, ...)` — FTS5 BM25 + sqlite-vec
    dense + RRF fusion + optional cross-encoder rerank.

Result shape:
    {text, source, date, type, title, source_path, section_path, score}

`text` is the public result-field name for `chunks.content`.
"""
import json
import math
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import sqlite_vec

from daecore import envconf, storage
from daecore.memory.coordinates import governance, standing
from daecore.observability import profile_io as _profile_io
from daecore.retrieval import oci_ranker
from daecore.retrieval.adaptive_topk import AdaptiveTopKPolicy
from daecore.retrieval.channel_fusion import (
    RERANK_MAX,
    FusedSearchResults,
    shared_order,
)
from daecore.storage import decode_content_types, decode_posteriors
from daecore.storage.encrypted import DB_ERRORS, DB_OPERATIONAL_ERRORS


class SearchResults(list):
    """A list subclass that carries adaptive-expansion metadata.

    Returned by `SemanticSearcher.search` / `hybrid_search` so callers
    can inspect whether `AdaptiveTopKPolicy` re-ran the underlying
    retrieval with a larger `top_k`. `expansion_metadata` is `None` when
    the policy did NOT fire (the common case); a dict when it did, with
    the shape documented in `_build_expansion_metadata`.

    Subclassing `list` preserves the existing `list[dict]` contract for
    indexing, iteration, `len`, and JSON-serialization once unwrapped —
    only attribute access exposes the new metadata, so existing callers
    that don't know about expansion stay correct without changes.
    """

    __slots__ = ("expansion_metadata",)

    def __init__(self, *args: Any, expansion_metadata: dict[str, Any] | None = None) -> None:
        super().__init__(*args)
        self.expansion_metadata: dict[str, Any] | None = expansion_metadata


def _build_expansion_metadata(
    *,
    triggers: list[str],
    original_top_k: int,
    expanded_top_k: int,
) -> dict[str, Any]:
    return {
        "triggered": True,
        "triggers": list(triggers),
        "original_max_results": int(original_top_k),
        "expanded_max_results": int(expanded_top_k),
    }


# Module-level singleton policy. AdaptiveTopKPolicy is a frozen dataclass
# with no per-call state; sharing one instance keeps construction off the
# hot path while remaining trivially overridable in tests via
# `monkeypatch.setattr(searcher_mod, "_ADAPTIVE_TOPK_POLICY", custom)`.
_ADAPTIVE_TOPK_POLICY = AdaptiveTopKPolicy()


def _profile_recall(stage: str, dt_ms: float | None = None) -> None:
    """Per-call recall profile — recall path, not warmup.

    Same dual-sink shape as `server._profile_recall`; duplicated here so
    `searcher.py` (library code) stays free of `server.py` imports
    (`server` depends on `searcher`, not the reverse). Stderr emission is
    gated on `DAECORE_PROFILE_RECALL=1`; the line is also appended to
    `~/.daecore/profile.log` unconditionally — see `_profile_io` for the
    rationale (`/mcp` reconnect doesn't propagate post-launch env vars).
    """
    if dt_ms is None:
        line = f"daecore recall profile: {stage}"
    else:
        line = f"daecore recall profile: {stage} {dt_ms:.1f}ms"
    _profile_io.profile_write(line)
    if not envconf.get('DAECORE_PROFILE_RECALL'):
        return
    from daecore.term import emit_line
    emit_line(line, stream=sys.stderr)

RRF_K_DEFAULT = 60  # Cormack 2009 — do not tune down without evidence.

# Reranker model id sourced from storage.RERANKER_MODEL (env-overridable).
# Imported lazily inside the searcher to keep module imports cheap.

# Vocabulary preflight: for short queries (≤ this many tokens), if ANY
# token is absent from the corpus FTS vocabulary, the BM25 lane is
# skipped for that variant — an out-of-vocab term proves the lexical
# lane cannot match, but says nothing about semantic neighbors, so the
# dense lane always runs. Long queries are exempt because off-topic
# noise words are common and shouldn't gate the lexical lane.
_VOCAB_PREFLIGHT_MAX_TOKENS = 5

# Reranker early-exit threshold. After fusion (BM25+dense), BEFORE the
# cross-encoder rerank step, if the top-3 dense scores are ALL below
# this floor, skip rerank and keep the fused order. The cross-encoder is the
# dominant cost in the pipeline (~50-200ms vs ~5-30ms for everything
# else); when no candidate has reasonable dense affinity to the query
# the rerank can't manufacture a good answer. 0.30 mirrors the default
# `dense_threshold` callers commonly pass — anything below it is the
# zone where `_build_results` would filter out the result anyway.
_RERANKER_EARLY_EXIT_THRESHOLD = 0.30

# Adaptive paraphrase-router thresholds. Empirically calibrated on the
# paraphrase-augmented evaluation set's BM25 / dense distributions:
# paraphrase queries cluster at BM25 top-1 ~ -17 (median)
# while typed queries (decision_rationale, factual_lookup, error_resolution,
# multi_hop, pattern_recognition) cluster at -20 to -30. Threshold at -15
# catches the worst-BM25 paraphrase tail while keeping false-positive rate
# on other types in the 5-15% range. Dense floor at 0.30 prevents routing
# genuinely-weak queries (where neither lane helps) onto the dense path
# where they have nothing to recover.
_PARAPHRASE_BM25_WEAK_THRESHOLD = -15.0
_PARAPHRASE_DENSE_MIN = 0.30

# Dense-cosine floors are EMBEDDER-SPECIFIC: a model's cosine distribution sets
# where "weak dense" begins. gte-modernbert relevant-hit cosines run ~0.64-0.84
# (min 0.64 / p1 0.66 / p50 0.75 on the held-out evaluation set) vs bge's ~0.3-0.6 — so the
# bge floors are inert under gte. Map (early_exit_floor, paraphrase_dense_min)
# per model prefix; the default keeps the bge-calibrated floors so a non-default
# embedder override is never silently mis-floored (e.g. a 0.64 early-exit
# dropping bge's legitimately-lower cosines).
#   - early-exit 0.64 sits just below gte's p1, so it short-circuits only
#     genuinely-hopeless queries, never a real hit.
#   - paraphrase floor 0.75 (gte's median has-relevant top-1): route dense-only
#     only when dense is clearly confident. A lower floor (0.55, also tested)
#     routed more weak-BM25 queries dense-only and was marginally
#     WORSE overall (over-routing drops useful BM25) WITHOUT recovering
#     paraphrase — gte's paraphrase regression (−0.167, n=30) is inherent to the
#     off-the-shelf model, not a routing artifact, and is recoverable only by a
#     domain fine-tune of the embedder, so the conservative floor is right.
_DEFAULT_DENSE_THRESHOLDS = (_RERANKER_EARLY_EXIT_THRESHOLD, _PARAPHRASE_DENSE_MIN)
_DENSE_THRESHOLDS_BY_PREFIX = {
    'Alibaba-NLP/gte-modernbert': (0.64, 0.75),
}


def _dense_thresholds_for(model_id: str) -> tuple[float, float]:
    """(early_exit_floor, paraphrase_dense_min) calibrated to the embedder's
    cosine distribution; bge-safe defaults for anything unmapped."""
    for prefix, vals in _DENSE_THRESHOLDS_BY_PREFIX.items():
        if model_id.startswith(prefix):
            return vals
    return _DEFAULT_DENSE_THRESHOLDS


# Original query + at most one conservative multi-hop subquery. Each variant
# runs its own dense pass per lane (corpus + memory), so this cap and
# DAECORE_DENSE_EXACT_MAX_ROWS jointly bound worst-case dense time:
# 2 variants x 2 lanes = 4 exact scans, ~13us/row x 50k rows ≈ 0.65s each,
# ≈ 2.6s worst case — inside the 5s p95 operation budget.
_QUERY_VARIANT_MAX = 2

# sqlite-vec refuses a KNN query whose `k` exceeds this ("k value in knn query
# too large, provided 4097 and the limit is 4096"), so the MATCH operator
# CANNOT answer a pool request wider than the cap — clamping `k` is the only
# way to keep that query legal. On a corpus larger than the cap the clamp is
# also a recall cut: every full-corpus pool consumer post-filters (source,
# facet, workspace, channel membership) AFTER the dense lane, and a row the
# filter would admit can sit arbitrarily deep in raw cosine order. Past the cap
# the exact scan below serves the pool instead; the clamp survives only as the
# fallback when that scan is unavailable, and then it degrades LOUDLY.
_SQLITE_VEC_KNN_LIMIT = 4096

# Depth of the SHARED fused rank basis (`hybrid_rank`, the cross-channel
# fallback ORDER key). 4x the KNN cap: strictly deeper than the pre-exact-scan
# world ever ranked, while keeping the shared fusion's cost bounded as the
# corpus grows — the exact scan may rank the whole corpus for candidate
# ACCESS, but a fallback comparison key needs nowhere near that depth, and a
# candidate past it in both lanes still orders by its corpus-wide dense
# cosine (`_shared_rank` tier 2), never by channel identity. Without this
# bound every `brief`/`recall_*` RRF-fused corpus-length rank lists per
# variant on the hottest serving path, growing linearly with every refresh.
_SHARED_RANK_BASIS_DEPTH = 4 * _SQLITE_VEC_KNN_LIMIT

# Exact fp32 cosine over every stored vector — the tier-0 dense posture, with
# no depth ceiling. `vec_distance_cosine` reproduces the vec0 KNN distances
# exactly (identical values, identical top-k membership), so widening a pool
# past the KNN cap changes only how deep the ranking goes, not what it means.
# Two shape details are load-bearing:
#   * the alias is NOT `distance` — `vec_chunks` is a vec0 table with a hidden
#     `distance` column, and a bare `distance` in WHERE binds to that hidden
#     column (silently matching nothing) rather than to the computed value.
#   * NULLS LAST — sqlite-vec emits NULL cosine distance for a zero vector and
#     SQLite sorts NULL first, so without this a zero vector would take rank 1
#     and consume a slot under `LIMIT`.
_DENSE_EXACT_SCAN_SQL = (
    'SELECT rowid, vec_distance_cosine(embedding, ?) AS dense_distance '
    'FROM vec_chunks ORDER BY dense_distance NULLS LAST LIMIT ?'
)

# Typed code for a dense pool that could not be served at the requested depth.
DENSE_POOL_TRUNCATED = 'dense_pool_truncated'

# Rowids per chunk-hydration statement. Under the lowest SQLITE_MAX_VARIABLE_NUMBER
# any supported build compiles with, so the batch size never has to track it.
_FETCH_ROWS_BATCH = 900

# One bounded retry can recover a sibling-crowded head without turning one
# query into repeated corpus-deep retrieval. Result budgets remain caps, not a
# promise to scan until every requested parent slot is filled.
_PARENT_DEDUPE_RETRY_FACTOR = 8

_WH_WORDS = ("what", "why", "how", "where", "when", "who", "which")

# Query-shape classification for the rerank gate. Cross-encoder LoRA was
# trained on question-passage pairs and degrades on bag-of-keyword input
# (paired n=265: covers_all@10 −3.40pp on keyword form vs +1.89pp on
# question form — 5pp swing in the rerank lane attributable to query
# shape alone). When `_classify_query_shape` returns 'keyword', `_rerank`
# applies a tighter cap (or skips entirely) so the question-trained
# reranker doesn't reorder a fused list that's already mostly correct.
#
# Detection: question if (`?` present) OR (starts with a wh-word/aux
# verb) OR (function-word ratio ≥ FUNCWORD_RATIO_THRESHOLD). All three
# checks are strictly conservative — false-positive question is harmless
# (existing prod behavior); false-negative question would tighten the
# cap unnecessarily, costing recall on borderline phrasing.
_QUESTION_SHAPE_AUX = (
    "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "have", "has", "had",
    "can", "could", "should", "would", "will", "shall", "may", "might",
)
_QUESTION_SHAPE_STEMS = _WH_WORDS + _QUESTION_SHAPE_AUX
_FUNCTION_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "of",
    "in", "on", "at", "to", "for", "with", "by", "from", "as", "this",
    "that", "these", "those", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "can", "could",
    "should", "would", "will", "shall", "may", "might", "not", "no",
    "what", "why", "how", "when", "where", "who", "which", "whose",
    "into", "onto", "over", "under", "between", "across", "through",
    "before", "after", "while", "during", "about", "against", "without",
    "it", "its", "they", "them", "their", "we", "us", "our", "you",
    "your", "i", "my", "me", "he", "she", "his", "her",
})
def _classify_query_shape(query_text: str) -> str:
    """Return 'question' or 'keyword' for the rerank gate.

    Conservative: any of three signals classifies as 'question'.
    Returns 'keyword' only if all three fail.
    """
    threshold = float(envconf.get('DAECORE_RERANK_FUNCWORD_THRESHOLD'))
    text = (query_text or "").strip()
    if not text:
        # Empty/whitespace queries don't reach rerank in practice, but
        # default to question-shape so the existing path handles them.
        return "question"
    if "?" in text:
        return "question"
    tokens = text.lower().split()
    if not tokens:
        return "question"
    if tokens[0] in _QUESTION_SHAPE_STEMS:
        return "question"
    fn_count = sum(1 for t in tokens if t in _FUNCTION_WORDS)
    if fn_count / len(tokens) >= threshold:
        return "question"
    return "keyword"


@dataclass(frozen=True)
class DenseDegradation:
    """A dense pool that was served shallower than the caller asked for.

    Carries the numbers a reader needs to judge the loss — how deep the pool
    was requested, how deep it was actually served, how large the corpus is —
    plus why the exact scan could not cover it. Exposed on the searcher as
    `dense_degradation` (same shape as `drift_report`) so a caller reads the
    ceiling instead of inferring it from a short result list.
    """

    code: str
    reason: str
    requested: int
    served: int
    corpus: int

    @property
    def message(self) -> str:
        return (
            f'{self.code}: a {self.requested}-vector dense pool was requested '
            f'over {self.corpus} vectors but only the {self.served} nearest '
            f'were served ({self.reason}). Rows a structural filter would '
            f'admit past that depth cannot surface.'
        )


def _is_finite_distance(value) -> bool:
    """Whether a raw cosine distance can become a similarity at all.

    NULL means absent (sqlite-vec scores a zero vector that way). A non-finite
    float is the dangerous case: `_dense_pairs` clamps the derived similarity
    into [-1, 1], and a clamped NaN emerges as 1.0 — an exact match — so it has
    to be dropped BEFORE the clamp rather than filtered after it.
    """
    if value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _dense_pairs(rows, distance_key: str = 'distance'):
    """Rows -> [(rowid, cosine_similarity), ...] for any dense query form.

    Non-finite distances are dropped HERE, before the clamp, for every form
    at once: the clamp turns a non-finite distance into ±1.0, and on the
    exact-scan form — whose SQL carries no finite upper bound the way the
    KNN form does — a ``-inf`` from a degenerate stored vector would
    otherwise clamp to 1.0 and take rank 1 on every corpus-deep query.
    NULL (sqlite-vec's zero-vector answer, and how SQLite surfaces NaN) is
    caught by the same predicate.
    Cosine distance is mathematically in [0, 2], but float32 arithmetic can
    round an exact or near-exact match just below zero. Preserve that best hit
    and clamp only the reported similarity to its valid range.
    """
    return [
        (int(r['rowid']), max(-1.0, min(1.0, 1.0 - float(r[distance_key]))))
        for r in rows
        if _is_finite_distance(r[distance_key])
    ]


def _degrade_note(searcher, detail: str) -> None:
    """Announce a schema-shape degrade (a `no such column` fault on a partial
    or older layout) ONCE per searcher, loudly, naming the fix — canon C4:
    reconcilable drift degrades LOUDLY, it never goes silently empty.

    Module-level (takes the searcher) so duck-typed callers — which supply only
    `conn` + the rowid caches — route through it without needing the method on
    their surface; `getattr`/`setattr` for the once-flag work on any object,
    real searcher or test namespace alike."""
    if getattr(searcher, '_schema_shape_noted', False):
        return
    searcher._schema_shape_noted = True
    print(
        f"daecore: index degraded — a query hit a missing column ({detail}); "
        f"serving partial/empty results. Run `daecore refresh` to rebuild.",
        file=sys.stderr,
    )


def _is_schema_shape_fault(exc: BaseException) -> bool:
    """Whether a database error is a missing-column fault on a partial layout.

    Shared so every containment site classifies the fault identically; a second
    inline copy of the test would be free to drift from this one.
    """
    return 'no such column' in str(exc).lower()


def _fetchall_or_degrade(searcher, sql: str, params=()):
    """Contain a post-open missing-column fault as an empty, loud result.

    The open-time classifier refuses non-current layouts. This remains a
    defensive boundary for external corruption after that check. Any other
    OperationalError propagates. Module-level placement covers duck-typed
    scoping callers as well as the primary search path.
    """
    try:
        return searcher.conn.execute(sql, params).fetchall()
    except DB_OPERATIONAL_ERRORS as e:
        if not _is_schema_shape_fault(e):
            raise
        _degrade_note(searcher, str(e))
        return []


class SemanticSearcher:
    """Hybrid retrieval over a Daecore SQLite index."""

    # Minimum seconds between reranker init attempts after a failure.
    # Without backoff a single transient init failure (ONNX provider
    # blip, transformers import race, model cache miss) would
    # permanently disable reranking for the process lifetime.
    _RERANKER_RETRY_SECONDS = 60.0

    # Class-level dense floors so a searcher built without __init__ (test
    # doubles via __new__) still has safe values; __init__ overrides these
    # with the embedder-calibrated floors.
    _early_exit_threshold = _RERANKER_EARLY_EXIT_THRESHOLD
    _paraphrase_dense_min = _PARAPHRASE_DENSE_MIN

    # Same reason: a __new__-built searcher must answer "was the dense pool
    # truncated?" with "no" rather than raising, and must announce by default.
    _dense_truncation_noted = False
    _announce_drift = True

    @property
    def _dense_degradation(self) -> DenseDegradation | None:
        """THREAD-LOCAL per-query state on the process-wide singleton.

        Up to `tool_runtime`'s worker-pool width of MCP tool calls run
        retrieval concurrently on this one searcher, each resetting the
        record at its entry point and reading it after retrieval returns.
        A plain attribute let one query's reset land between another's
        `_record_dense_truncation` and its read — erasing (or donating) a
        truncation record across queries. Thread-local storage gives each
        worker exactly the record its own query produced; the write and
        the read share a thread by construction (one tool call, one worker).
        """
        tls = self.__dict__.get('_dense_degradation_tls')
        return getattr(tls, 'record', None) if tls is not None else None

    @_dense_degradation.setter
    def _dense_degradation(self, record: DenseDegradation | None) -> None:
        tls = self.__dict__.get('_dense_degradation_tls')
        if tls is None:
            # Lazy for __new__-built test searchers; the production
            # instance creates it in __init__, before any worker exists.
            tls = threading.local()
            self.__dict__['_dense_degradation_tls'] = tls
        tls.record = record

    def __init__(
        self,
        db_path,
        embedder_model: str | None = None,
        reranker_model: str | None = None,
        announce_drift: bool = True,
    ):
        # Explicit `embedder_model` / `reranker_model` thread the
        # `Config.*` values through. `None` falls back to the env-time
        # `storage.EMBED_MODEL` / `storage.RERANKER_MODEL` for callers
        # that don't load a daecore.toml.
        self.db_path = str(db_path)
        self._embedder_model = embedder_model
        self._reranker_model = reranker_model
        self.conn: sqlite3.Connection | None = None
        self._reranker = None
        # True only after one successful inference, not merely session
        # construction. DirectML can defer substantial graph/provider work to
        # the first run, so object residency alone is not a truthful warmth
        # signal.
        self._reranker_warmed = False
        self._reranker_init_attempted = False
        self._reranker_failed_at: float | None = None
        self._drift: storage.DriftReport | None = None
        self._parent_geometry_available = False
        self._announce_drift = announce_drift
        self._dense_degradation: DenseDegradation | None = None
        self._dense_truncation_noted = False
        self._rowids_cache: dict[str, set[int]] = {}
        self._facet_rowids_cache: dict[tuple, set[int]] = {}
        self._workspace_rowids_cache: dict[tuple, set[int]] = {}
        # Dense floors calibrated to the configured embedder's cosine range.
        self._early_exit_threshold, self._paraphrase_dense_min = _dense_thresholds_for(
            self._effective_embedder_model())
        self._load()

    def _effective_embedder_model(self) -> str:
        return self._embedder_model or storage.EMBED_MODEL

    def _effective_reranker_model(self) -> str:
        return self._reranker_model or storage.RERANKER_MODEL

    @property
    def drift_report(self):
        """Read-path drift verdict from the last load (None if unloaded)."""
        return self._drift

    @property
    def parent_geometry_available(self) -> bool:
        """Whether this generation has the schema-17 parent passage contract."""
        return bool(getattr(self, '_parent_geometry_available', True))

    @property
    def dense_degradation(self) -> DenseDegradation | None:
        """The LAST query's dense-pool shortfall (None if it was complete).

        Reset at the top of every public retrieval entry point and re-recorded
        by the lane that truncates, so a post-retrieval read describes the pool
        that query actually ran over — a transient scan failure never outlives
        its own query, and the structural corpus-size ceiling re-records on
        every corpus-deep pool. Thread-local on the shared daemon searcher:
        a concurrent query's reset or record never crosses threads.
        """
        return self._dense_degradation

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _load(self):
        self._drift = None
        self._parent_geometry_available = False
        # Resolve a logical index path to its installed generation before the
        # existence gate: the bare path may not exist under a pointer layout,
        # and bailing here would leave conn=None silently for a valid index.
        from daecore.storage.index_generations import resolve_index_path
        p = resolve_index_path(Path(self.db_path))
        if not p.exists():
            self.conn = None
            return
        self.conn = storage.open_db(self.db_path)
        # Read-only drift classification (never mutates — an earlier version
        # called the destructive `init_schema` here, so a plain `daecore search`
        # against an older index could silently DROP populated tables). Only a
        # truly unreadable index (no chunks table) refuses construction; every
        # other drift degrades to the surviving lane(s) rather than blacking out
        # retrieval a working lane could still answer. The dim + model come from
        # the effective (config-or-env) embedder so the check matches the table.
        report = storage.check_version_drift(
            self.conn,
            embed_dim=storage.infer_embed_dim(self._effective_embedder_model()),
            embedder_model=self._effective_embedder_model(),
        )
        if report.refuse:
            self.conn.close()
            self.conn = None
            raise storage.SchemaMismatchError(report.message)
        chunk_columns = {
            str(row[1]) for row in self.conn.execute("PRAGMA table_info(chunks)")
        }
        self._parent_geometry_available = (
            storage.PARENT_GEOMETRY_COLUMNS.issubset(chunk_columns)
            and storage._table_present(self.conn.cursor(), "chunk_parents")
        )
        self._drift = report
        if report.degraded and self._announce_drift:
            # Loud like the reranker fallback — a degrade must never be silent.
            from daecore.term import emit_line
            emit_line(f"daecore: index degraded — {report.message}", stream=sys.stderr)

    def reload(self):
        """Re-open after an out-of-process reindex."""
        self.close()
        # A rebuild changes the corpus size the ceiling is judged against, so
        # the prior verdict says nothing about the new generation.
        self._dense_degradation = None
        self._dense_truncation_noted = False
        self._vocab_cache = None
        self._rowids_cache: dict[str, set[int]] = {}
        self._known_zones_cache = None
        self._load()

    def invalidate_caches(self):
        """Drop per-searcher caches without releasing the SQLite handle.

        Used by the live-reindex path: the index file changed in place
        (delta insert/delete) but the connection is still valid because
        SQLite handles concurrent writers. Only derived state computed
        against the old chunk set needs to be flushed.

        Today this is `_vocab_cache` (drives the vocab-preflight
        short-circuit in `hybrid_search`). Without invalidation, a
        newly-added document with a fresh term would be committed to
        SQLite but unretrievable for short queries — `_vocab` still
        reports the OLD vocabulary so `_query_definitely_misses`
        returns True and short-circuits. Future per-instance caches
        belong here too.
        """
        self._vocab_cache = None
        self._rowids_cache: dict[str, set[int]] = {}
        self._facet_rowids_cache: dict[tuple, set[int]] = {}
        self._workspace_rowids_cache: dict[tuple, set[int]] = {}
        self._known_zones_cache = None
        self._chunks_has_mc = None

    def close(self):
        """Release the SQLite handle. Required on Windows before unlinking."""
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None
        self._parent_geometry_available = False
        self._vocab_cache = None
        self._rowids_cache: dict[str, set[int]] = {}
        self._facet_rowids_cache: dict[tuple, set[int]] = {}
        self._workspace_rowids_cache: dict[tuple, set[int]] = {}
        self._known_zones_cache = None
        self._chunks_has_mc = None

    @property
    def _vocab(self) -> set[str]:
        """Corpus FTS vocabulary, lazily materialized from `chunks_fts_vocab`.

        Cost: one SELECT * over the FTS5 vocab virtual table on first
        access (~5-20ms for a few thousand chunks). Cached per searcher
        instance; invalidated on `reload()` / `close()`.

        Returns an empty set when the connection is closed or the
        `chunks_fts_vocab` virtual table can't be opened (older
        schemas, FTS5 disabled). Empty set means preflight always
        passes — fail-open on the latency optimization, never block a
        real query.
        """
        cached = getattr(self, '_vocab_cache', None)
        if cached is not None:
            return cached
        if self.conn is None:
            self._vocab_cache = set()
            return self._vocab_cache
        try:
            rows = self.conn.execute(
                "SELECT term FROM chunks_fts_vocab"
            ).fetchall()
            self._vocab_cache = {r[0].lower() for r in rows if r and r[0]}
        except DB_ERRORS:
            # FTS5 vocab table can be unavailable (e.g. mid-rebuild,
            # schema variant). Fail open — let the full pipeline run.
            self._vocab_cache = set()
        return self._vocab_cache

    def _query_definitely_misses(self, query_text: str) -> bool:
        """Vocabulary preflight: can the LEXICAL lane definitely not match?

        Returns True only when ALL of:
          - query has ≤ `_VOCAB_PREFLIGHT_MAX_TOKENS` tokens
          - corpus vocab is non-empty (fail-open if it is unknown)
          - at least one query token is absent from the corpus vocab

        True skips only the BM25 lane for this variant; the dense lane
        always runs. False is the safe default: both lanes run.
        """
        vocab = self._vocab
        if not vocab:
            return False
        # Cheap tokenization that mirrors FTS5's unicode61 split-on-non-word
        # behavior closely enough for vocab comparison. A more careful split
        # would only matter if a query token edge-case slipped through both
        # vocab AND BM25; the cost would be the few false-misses this catches.
        import re as _re
        tokens = [t for t in _re.split(r'\W+', query_text.lower()) if t]
        if not tokens:
            return False
        if len(tokens) > _VOCAB_PREFLIGHT_MAX_TOKENS:
            return False
        return any(t not in vocab for t in tokens)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    @property
    def chunk_count(self) -> int:
        if self.conn is None:
            return 0
        return storage.get_chunk_count(self.conn)

    @property
    def chunks(self):
        """List of chunk dicts (eval harness consumer). Lazy: read once."""
        if self.conn is None:
            return []
        rows = _fetchall_or_degrade(
            self,
            'SELECT rowid, * FROM chunks ORDER BY rowid',
        )
        return [
            {
                'rowid': r['rowid'],
                'id': r['id'],
                'source': r['source'],
                'source_path': r['source_path'],
                'section_path': r['section_path'],
                'text': r['content'],
                'content': r['content'],
                'date': r['date'],
                'type': r['type'],
                'title': r['title'],
                # Facet columns (NULL until the classifier populates them).
                'content_type': r['content_type'],
                'facet_confidence': r['facet_confidence'],
                'origin': r['origin'],
                'origin_subtype': r['origin_subtype'],
                'corpus_state': r['corpus_state'],
                'attention': r['attention'],
                # Per-document temporal stamp (NULL until ingest resolves one).
                'corpus_date': r['corpus_date'],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Reranker (lazy)
    # ------------------------------------------------------------------

    def _init_reranker(self):
        # Gated retry. If a prior attempt failed, allow a fresh try
        # after `_RERANKER_RETRY_SECONDS`. Long-lived MCP server
        # processes shouldn't degrade silently after one transient blip.
        import time as _time
        if self._reranker_init_attempted:
            if self._reranker is not None:
                return
            if self._reranker_failed_at is None:
                return
            if _time.monotonic() - self._reranker_failed_at < self._RERANKER_RETRY_SECONDS:
                return
            # Past backoff — fall through and retry once more.
        self._reranker_init_attempted = True
        try:
            # Use fully-qualified `daecore.*` imports. Bare `from indexer
            # import ...` works in editable / source-tree mode (cwd is on
            # sys.path) but silently fails under `pip install daecore`
            # — the `ModuleNotFoundError` would be swallowed by the
            # broad `except` below, leaving rerank invisibly disabled.
            from daecore.inference.lora_reranker import make_reranker
            from daecore.inference.providers import rerank_providers
            self._reranker = make_reranker(
                providers=rerank_providers(),
                model_id=self._effective_reranker_model(),
            )
            self._reranker_warmed = False
            self._reranker_failed_at = None
        except Exception as e:
            # Log once instead of swallowing silently. Without the log,
            # a failed reranker init is invisible — fusion-only recall
            # measurably degrades but the failure mode is subtle.
            import sys as _sys
            if getattr(e, 'degradation_code', None) == (
                'reranker-provider-unavailable'
            ):
                print(
                    f"daecore: reranker skipped ({e}); serving fusion-only "
                    f"retrieval (will retry in "
                    f"{int(self._RERANKER_RETRY_SECONDS)}s)",
                    file=_sys.stderr,
                )
            else:
                print(
                    f"daecore: reranker init failed ({type(e).__name__}: {e}); "
                    f"falling back to fusion-only retrieval (will retry in "
                    f"{int(self._RERANKER_RETRY_SECONDS)}s)",
                    file=_sys.stderr,
                )
            self._reranker = None
            self._reranker_warmed = False
            self._reranker_failed_at = _time.monotonic()

    def _warm_reranker(self) -> bool:
        """Initialize and execute one representative reranker batch.

        Session construction is not enough on accelerator providers that defer
        graph compilation or kernel setup until the first inference. A
        The synthetic batch matches the active runtime batch shape without
        touching corpus or memory content. Warmup is best-effort: a failed
        probe stays visibly cold and the ordinary recall path can retry.
        """
        self._init_reranker()
        if self._reranker is None:
            self._reranker_warmed = False
            return False
        try:
            batch_size = int(getattr(self._reranker, 'batch_size', 16))
            warmup_inputs = getattr(self._reranker, 'warmup_inputs', None)
            if callable(warmup_inputs):
                query, passages = warmup_inputs(batch_size=batch_size)
            else:
                query = 'warmup retrieval query'
                passages = [
                    'Warmup context passage for local retrieval inference.'
                    for _ in range(batch_size)
                ]
            scores = list(self._reranker.rerank(
                query,
                passages,
                batch_size=batch_size,
            ))
        except Exception as exc:  # noqa: BLE001 — warmup remains fail-soft
            import sys as _sys
            import time as _time

            # A session whose representative probe failed must not stay
            # installed: `_rerank` invokes any non-None session, so the next
            # recall would pay the deferred first-inference work inline — the
            # exact cold cost warmup exists to absorb. Tear down into the
            # failed/backoff state (`_init_reranker` owns the retry), which
            # also reads as "serve fusion-only" to the warm-admission gate.
            self._reranker = None
            self._reranker_warmed = False
            self._reranker_failed_at = _time.monotonic()
            print(
                f'daecore: reranker warmup probe failed '
                f'({type(exc).__name__}: {exc}); serving fusion-only until '
                f'the reranker retry succeeds',
                file=_sys.stderr,
            )
            return False
        if len(scores) == len(passages):
            self._reranker_warmed = True
            return True
        # A wrong-shape probe result is a failed probe: same teardown, same
        # backoff, so the warm-admission gate cannot wedge on a session that
        # will never report warm.
        import time as _time

        self._reranker = None
        self._reranker_warmed = False
        self._reranker_failed_at = _time.monotonic()
        return False

    # ------------------------------------------------------------------
    # Retrieval primitives — return ordered lists of chunk rowids
    # ------------------------------------------------------------------

    def _dense_retrieve(self, query_embedding, top_n):
        """Returns [(rowid, similarity), ...] sorted by descending similarity.

        A pool up to sqlite-vec's KNN cap is served by the MATCH operator.
        Anything wider is served by an exact full scan, because the callers
        that ask for a full-corpus pool (`search` under a source filter,
        `hybrid_search` under any structural filter, `fused_channel_search`
        for every channel) post-filter the pool and would otherwise lose every
        matching row ranked past the cap without saying so.
        """
        if self.conn is None or top_n <= 0:
            return []
        if query_embedding is None:
            return []  # no query vector (embedder unavailable) -> lexical lane only
        if self._drift is not None and not self._drift.dense_usable:
            return []  # dense suppressed by a drift verdict (wrong-shape/mismatched vectors)
        top_n = int(top_n)
        blob = sqlite_vec.serialize_float32(list(query_embedding))
        if top_n > _SQLITE_VEC_KNN_LIMIT:
            rows = self._dense_exact_scan(blob, top_n)
            if rows is not None:
                return _dense_pairs(rows, 'dense_distance')
            # The scan was refused and already recorded the shortfall; the
            # clamped KNN is the only lane left that sqlite-vec will run.
            top_n = _SQLITE_VEC_KNN_LIMIT
        rows = self.conn.execute(
            'SELECT rowid, distance FROM vec_chunks '
            'WHERE embedding MATCH ? AND k = ? AND distance < 3.4028235e38 '
            'ORDER BY distance',
            (blob, top_n),
        ).fetchall()
        # The finite float32 upper bound excludes NULL/NaN without imposing a
        # zero lower bound that could discard a near-identical hit rounded
        # just negative; `_dense_pairs` documents the residual Python checks.
        return _dense_pairs(rows)

    def _dense_retrieve_within(self, query_embedding, rowids, top_n=None):
        """Returns [(rowid, similarity), ...] ranked WITHIN `rowids` only.

        `_dense_retrieve` ranks the whole corpus, so a caller holding a small
        row set could not get its nearest member by asking for a depth equal to
        the set size: the window is global, and on a corpus-dominated index
        every slot can be filled by rows outside the set before the set's own
        best one is reached. Constraining the KNN query with `rowid IN (...)`
        makes the ranking itself scoped, so the answer no longer depends on how
        deep the set's rows happen to sit globally.

        `top_n` is the depth WITHIN the set (None = the whole set). Because the
        constraint is applied before `k`, each batch's `k` selects among that
        batch's members only, so merging the batches and re-sorting yields the
        exact in-set order.

        A scoped query is NOT a truncation of the global pool, so it never
        records a `dense_degradation`: nothing was requested at a depth the
        lane could not serve. The batch size keeps one statement's parameters
        (vector + k + rowids) under the lowest SQLITE_MAX_VARIABLE_NUMBER, and
        being far below sqlite-vec's KNN cap it also keeps `k` legal.

        A batch of exactly ONE rowid takes the direct distance form instead.
        SQLite rewrites a single-value `IN` to `rowid = ?`, and sqlite-vec
        answers an equality-constrained KNN query with NO ROWS AT ALL — which
        would make a workspace holding one memory row report "no match" for
        every query. Duplicates are collapsed first so that rewrite cannot be
        reached by a repeated rowid either. The direct form is a vec0 point
        lookup, so the branch costs nothing.
        """
        if self.conn is None or query_embedding is None:
            return []
        if self._drift is not None and not self._drift.dense_usable:
            return []  # dense suppressed by a drift verdict
        ids = list(dict.fromkeys(int(r) for r in rowids))
        if not ids:
            return []
        if top_n is not None:
            top_n = int(top_n)
            if top_n <= 0:
                return []
        blob = sqlite_vec.serialize_float32(list(query_embedding))
        pairs: list[tuple[int, float]] = []
        for start in range(0, len(ids), _FETCH_ROWS_BATCH):
            batch = ids[start:start + _FETCH_ROWS_BATCH]
            if len(batch) == 1:
                # The finite upper bound carries the same weight it does on the
                # KNN form: a NULL/NaN distance must not become a similarity.
                # `_dense_pairs` clamps, and a clamped NaN reads as 1.0 — a
                # perfect match, on the lane a one-memory-row workspace always
                # takes.
                sql = (
                    'SELECT rowid, vec_distance_cosine(embedding, ?) AS '
                    'dense_distance FROM vec_chunks WHERE rowid = ? '
                    'AND vec_distance_cosine(embedding, ?) < 3.4028235e38'
                )
                params = (blob, batch[0], blob)
                distance_key = 'dense_distance'
            else:
                depth = len(batch) if top_n is None else min(top_n, len(batch))
                placeholders = ','.join('?' * len(batch))
                sql = (
                    'SELECT rowid, distance FROM vec_chunks '
                    'WHERE embedding MATCH ? AND k = ? '
                    f'AND distance < 3.4028235e38 AND rowid IN ({placeholders}) '
                    'ORDER BY distance'
                )
                params = (blob, min(depth, _SQLITE_VEC_KNN_LIMIT), *batch)
                distance_key = 'distance'
            try:
                rows = self.conn.execute(sql, params).fetchall()
            except DB_OPERATIONAL_ERRORS as e:
                if not _is_schema_shape_fault(e):
                    raise
                # A partial set reads as a genuine in-set ranking, so abandon
                # the whole query the way `_fetch_rows` does.
                _degrade_note(self, str(e))
                return []
            # `_dense_pairs` drops non-finite distances centrally, before
            # the similarity clamp that would carry them through as ±1.0.
            pairs.extend(_dense_pairs(rows, distance_key))
        # Rowid breaks ties so the answer does not depend on how the caller's
        # container happened to segment into batches.
        pairs.sort(key=lambda pair: (-pair[1], pair[0]))
        return pairs if top_n is None else pairs[:top_n]

    def _dense_exact_scan(self, blob, top_n: int):
        """Exact fp32 cosine over every vector, or None when it is refused.

        Cost is linear in the corpus and unavoidable — an exact scan has no
        head to stop early at — so it is bounded by
        `DAECORE_DENSE_EXACT_MAX_ROWS`. Past that bound, and if the extension
        cannot run the scan at all, the dense lane genuinely cannot serve the
        requested depth; that residual ceiling is recorded as a typed
        degradation and announced, never absorbed by a silent clamp.
        """
        corpus = self.chunk_count
        try:
            ceiling = envconf.get('DAECORE_DENSE_EXACT_MAX_ROWS')
        except (TypeError, ValueError):
            # A NON-NUMERIC override raises inside envconf's int coercion —
            # before the isinstance guard below could ever see it — and an
            # uncaught raise here takes every corpus-deep recall down.
            ceiling = None
        if not isinstance(ceiling, int) or ceiling < 0:
            # Invalid config fails CLOSED to the registered default: the
            # ceiling exists to keep an unbounded linear scan off the serving
            # path, and a typo'd override must not remove the bound it meant
            # to adjust. `0` stays the documented, explicit no-bound value.
            ceiling = int(envconf.REGISTRY['DAECORE_DENSE_EXACT_MAX_ROWS'].default)
        if ceiling and corpus > ceiling:
            self._record_dense_truncation(
                requested=top_n, corpus=corpus,
                reason=(
                    f'exact scan declined: {corpus} vectors exceeds '
                    f'DAECORE_DENSE_EXACT_MAX_ROWS={ceiling}'
                ),
            )
            return None
        try:
            return self.conn.execute(_DENSE_EXACT_SCAN_SQL, (blob, top_n)).fetchall()
        except DB_ERRORS as exc:
            self._record_dense_truncation(
                requested=top_n, corpus=corpus,
                reason=f'exact scan failed ({type(exc).__name__}: {exc})',
            )
            return None

    def _record_dense_truncation(self, *, requested: int, corpus: int,
                                 reason: str) -> DenseDegradation:
        """Publish the shortfall on the searcher and announce it once.

        Once per searcher on stderr (a per-query line would drown the log on a
        corpus that is permanently past the bound) but the record itself is
        refreshed every time, so a reader always sees the latest numbers. The
        announcement honors `announce_drift` for the same reason the drift
        verdict does: a caller that renders `dense_degradation` itself would
        otherwise report the same ceiling twice.
        """
        corpus = int(corpus)
        # A corpus smaller than the cap is served whole even by the fallback,
        # so report the depth actually reachable rather than the raw cap.
        served = min(_SQLITE_VEC_KNN_LIMIT, corpus) if corpus else _SQLITE_VEC_KNN_LIMIT
        record = DenseDegradation(
            code=DENSE_POOL_TRUNCATED,
            reason=reason,
            requested=int(requested),
            served=served,
            corpus=corpus,
        )
        self._dense_degradation = record
        if not self._dense_truncation_noted:
            self._dense_truncation_noted = True
            if self._announce_drift:
                print(
                    f'daecore: dense recall degraded — {record.message}',
                    file=sys.stderr,
                )
        return record

    def _bm25_retrieve_scored(self, query_text, top_n):
        """Returns [(rowid, bm25_score), ...] in BM25 order (best first).

        FTS5 emits NEGATIVE scores; lower (more negative) = more relevant.
        Returns the raw FTS5 score; consumers (TM2C2) normalize as needed.
        """
        if self.conn is None or top_n <= 0 or not query_text.strip():
            return []
        if self._drift is not None and not self._drift.bm25_usable:
            return []  # BM25 suppressed by a drift verdict (missing FTS / unreadable layout)
        try:
            rows = self.conn.execute(
                'SELECT rowid, bm25(chunks_fts) AS score FROM chunks_fts '
                'WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?',
                (_fts_query(query_text), int(top_n)),
            ).fetchall()
        except DB_OPERATIONAL_ERRORS:
            return []
        return [(int(r['rowid']), float(r['score'])) for r in rows]

    # ------------------------------------------------------------------
    # Fusion + reranking
    # ------------------------------------------------------------------

    @staticmethod
    def _rrf_fuse(rankings, k=RRF_K_DEFAULT):
        """Reciprocal Rank Fusion. `rankings` is a list of ranked-id lists."""
        scores: dict[int, float] = {}
        for ranking in rankings:
            for rank, idx in enumerate(ranking):
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.keys(), key=lambda i: scores[i], reverse=True)

    @staticmethod
    def _tm2c2_fuse(dense_pairs, bm25_pairs, alpha=0.6):
        """Theoretical Min-Max Convex Combination of two scored lanes.

        `dense_pairs`: [(rowid, cosine_sim), ...]  larger = better, range [-1, 1]
        `bm25_pairs`:  [(rowid, fts5_bm25), ...]   FTS5 emits NEGATIVE scores,
                                                   smaller (more negative) = better
        Returns rowids sorted by `alpha * dense_norm + (1-alpha) * bm25_norm`.

        Per-lane min-max normalizes scores to [0, 1]; missing rowids get 0
        in that lane (the candidate didn't surface in that retriever's top_n).
        """
        if not dense_pairs and not bm25_pairs:
            return []

        dense_dict = {rid: float(sim) for rid, sim in dense_pairs}
        # Negate BM25 so larger = better, matching dense semantics for normalization.
        bm25_dict = {rid: -float(score) for rid, score in bm25_pairs}

        def _norm_range(values):
            if not values:
                return 0.0, 1.0
            v_min, v_max = min(values), max(values)
            range_size = v_max - v_min
            if range_size <= 0:
                # Single value or all-equal lane: degenerate min-max.
                # Without this branch `(v - v_min) / 1e-9` rounds to 0 for
                # the unique candidate, zeroing a strong dense match in
                # fusion. Treat as lane-best so it normalizes to 1.0.
                return v_min - 1.0, 1.0
            return v_min, range_size

        d_min, d_range = _norm_range(list(dense_dict.values()))
        b_min, b_range = _norm_range(list(bm25_dict.values()))

        candidates = set(dense_dict) | set(bm25_dict)
        fused: dict[int, float] = {}
        for rid in candidates:
            d_n = (dense_dict[rid] - d_min) / d_range if rid in dense_dict else 0.0
            b_n = (bm25_dict[rid] - b_min) / b_range if rid in bm25_dict else 0.0
            fused[rid] = alpha * d_n + (1 - alpha) * b_n

        return sorted(fused.keys(), key=lambda r: fused[r], reverse=True)

    def _rerank_cap(self, query_text, top_k=None):
        """Resolve the cross-encoder score depth for one query.

        Returns ``(cap, skip)``: ``skip`` means the query-shape gate elected to
        leave the fused order untouched. Every non-skipped mode is capped at
        ``RERANK_MAX`` so neither a large result request nor an environment
        override can widen production beyond 50 pairs. Shared by `_rerank` and
        the fused path so both resolve depth by exactly the same rules.

        Query-shape gate. The cross-encoder is question-fit; on keyword
        input it slightly hurts coverage (paired covers_all@10
        F−E = −3.40pp on n=265). Modes via DAECORE_RERANK_KEYWORD_MODE:
          skip  — return fused order unchanged on keyword shape
          cap   — apply DAECORE_RERANK_KEYWORD_CAP (default 10) instead
                  of the question-shape cap (default 20)
          off   — disable the gate entirely (ungated baseline)
        Default is `cap` because skip throws away the rerank lane's
        +0.24pp keyword MRR@10 lift; tightening the cap preserves the
        rerank ordering on the highest-confidence candidates while
        limiting how far the cross-encoder can disrupt fused order.

        Rerank *score depth* — how many fused candidates the cross-encoder
        scores. Cost is linear in this count, so score a bounded head and
        leave the tail in fused order instead of dropping it. Production
        holds a HARD 50-pair ceiling (`RERANK_MAX`): no result budget,
        keyword cap, or `DAECORE_RERANK_CAP` override may widen it. Question
        shape scores `min(_oci_window(top_k), RERANK_MAX)` — the ceiling at
        every live budget — so a cut at or past 50 is delivered partly in
        fused order. Keyword shape keeps the tight, deliberate keyword cap
        (clamped to the ceiling; 0 selects the ceiling, not "unbounded").
        DAECORE_RERANK_CAP > 0 lowers the depth (eval / escape hatch);
        values above the ceiling clamp to it.

        A fused recall resolves this once against its shared result budget.
        Corpus and generated memory therefore compete for one bounded head;
        channel identity does not create another cap or reserve model slots.
        """
        keyword_mode = envconf.get('DAECORE_RERANK_KEYWORD_MODE').lower()
        shape = _classify_query_shape(query_text)
        if shape == 'keyword' and keyword_mode == 'skip':
            return 0, True
        if shape == 'keyword' and keyword_mode == 'cap':
            cap = envconf.get('DAECORE_RERANK_KEYWORD_CAP')
            if not isinstance(cap, int) or cap < 0:
                cap = 0
            return min(cap or RERANK_MAX, RERANK_MAX), False
        env_cap = envconf.get('DAECORE_RERANK_CAP')
        if isinstance(env_cap, int) and env_cap > 0:
            return min(env_cap, RERANK_MAX), False
        return min(self._oci_window(top_k), RERANK_MAX), False

    @staticmethod
    def _rerank_requested() -> bool:
        """Whether the operator has rerank enabled at all, for either path.

        Both switches are honored: `DAECORE_DISABLE_RERANKER` short-circuits
        inside `_rerank`, and `DAECORE_RERANK_MODE` selects the mode the search
        paths consume ('replace'; anything else keeps the cheap fused order).
        Resolved here rather than at each call site so the two paths cannot
        answer the question differently — the fused path read only the first
        switch, so `DAECORE_RERANK_MODE=off` stopped disabling rerank the
        moment a recall federated memory.
        """
        if envconf.get('DAECORE_DISABLE_RERANKER'):
            return False
        return envconf.get('DAECORE_RERANK_MODE').lower() == 'replace'

    def _dense_early_exit(self, fused, dense_score_by_rowid) -> bool:
        """Whether the cross-encoder has nothing strong enough to work with.

        When the top-3 fused candidates all sit below the embedder-calibrated
        dense floor, scoring them costs the dominant per-query latency to
        confirm what `_build_results`'s dense threshold would reject anyway.
        Shared by both search paths so the decision cannot drift between them;
        it is a latency optimization and never drops a candidate.
        """
        top_dense = sorted(
            (dense_score_by_rowid.get(r, 0.0) for r in fused[:3]), reverse=True,
        )
        return bool(top_dense) and all(
            score < self._early_exit_threshold for score in top_dense
        )

    def _score_passages(self, query_text, rowids):
        """Cross-encode `rowids` against the query in ONE batched pass.

        Returns ``(scores_by_rowid, chunk_id_by_rowid)``, or ``(None, {})``
        when the reranker is unavailable or the call failed — the caller then
        keeps fused order rather than dropping candidates. This is the single
        expensive operation in a recall, so it is deliberately the only place
        that touches the model: callers compose whatever window they want and
        pay for exactly one invocation.
        """
        if not rowids:
            return {}, {}
        rows = self._fetch_rows(list(rowids))
        passages = [r['content'] for r in rows]
        # An empty `passages` means `_fetch_rows` filtered everything out
        # (stale candidate rowids that no longer exist). Report no scores
        # rather than letting `zip(rowids, [])` truncate and silently drop.
        if not passages:
            return None, {}
        kept_rowids = [int(r['rowid']) for r in rows]
        # Chunk ids let a fused caller carry the cross-encoder order onto built
        # results. A partial/synthetic row without the column simply has no
        # entry — it degrades to "unscored" downstream rather than raising.
        chunk_ids = {
            int(r['rowid']): self._row_get(r, 'id')
            for r in rows
            if self._row_get(r, 'id') is not None
        }
        from daecore.inference.sequence_budget import RerankQueryOverflow

        try:
            scores = list(self._reranker.rerank(query_text, passages))
        except RerankQueryOverflow as exc:
            if exc.action != 'bypass':
                raise
            import sys as _sys

            _profile_recall('search_rerank_query_overflow')
            print(
                f'daecore: reranker bypassed because the query has '
                f'{exc.actual_tokens} content tokens (limit {exc.limit}); '
                f'returning fusion-order candidates',
                file=_sys.stderr,
            )
            return None, {}
        except Exception as e:
            import sys as _sys
            print(
                f"daecore: reranker failed mid-rerank ({type(e).__name__}: {e}); "
                f"returning fusion-order candidates",
                file=_sys.stderr,
            )
            return None, {}
        # Defensive: if reranker returned the wrong count, fall back to avoid
        # silently dropping candidates by zip-truncation.
        if len(scores) != len(passages):
            return None, {}
        self._reranker_warmed = True
        return dict(zip(kept_rowids, scores, strict=True)), chunk_ids

    @staticmethod
    def _order_by_scores(head, tail, scores_by_rowid):
        """Reorder a scored head by score, then append unscored rows.

        Head candidates the row fetch filtered out trail the scored order, then
        the untouched tail follows in fused order — so @k beyond the score
        depth keeps fusion recall and nothing is silently truncated to the cap.
        """
        scored = sorted(
            ((rid, scores_by_rowid[rid]) for rid in head if rid in scores_by_rowid),
            key=lambda x: x[1], reverse=True,
        )
        ranked = [rid for rid, _ in scored]
        ranked.extend(rid for rid in head if rid not in scores_by_rowid)
        ranked.extend(tail)
        return ranked

    def _rerank(self, query_text, candidate_rowids, top_k=None):
        # Honor DAECORE_DISABLE_RERANKER to skip the rerank step at query
        # time without rebuilding. Model weights and serving realization are
        # query-time concerns; only a registered tokenizer or passage-envelope
        # change affects the persisted chunk-geometry signature.
        if envconf.get('DAECORE_DISABLE_RERANKER'):
            return candidate_rowids
        self._init_reranker()
        if self._reranker is None or not candidate_rowids:
            return candidate_rowids
        cap, skip = self._rerank_cap(query_text, top_k)
        if skip:
            return candidate_rowids
        head, tail = self._partition_parent_head(
            candidate_rowids,
            limit=cap or len(candidate_rowids),
        )
        scores_by_rowid, _chunk_ids = self._score_passages(query_text, head)
        if not scores_by_rowid:
            return candidate_rowids
        return self._order_by_scores(head, tail, scores_by_rowid)

    def _fetch_rows(self, rowids):
        """Fetch chunk rows in the requested order. Preserves rowid order.

        Issued in batches because the IN-list spends one SQL parameter per
        rowid and the paths that widen the dense pool to the whole corpus can
        hand in a corpus-sized list — past a build's SQLITE_MAX_VARIABLE_NUMBER
        a single statement raises instead of returning rows.

        A schema-shape degrade abandons the whole hydration rather than
        returning the batches that happened to land first: a partial row set is
        indistinguishable from a genuinely short ranking, which is the silent
        loss this path exists to avoid. `_degrade_note` still announces it.
        """
        if not rowids or self.conn is None:
            return []
        ids = [int(r) for r in rowids]
        by_rowid: dict[int, Any] = {}
        for start in range(0, len(ids), _FETCH_ROWS_BATCH):
            batch = ids[start:start + _FETCH_ROWS_BATCH]
            placeholders = ','.join('?' * len(batch))
            try:
                rows = self.conn.execute(
                    f'SELECT rowid, * FROM chunks WHERE rowid IN ({placeholders})',
                    tuple(batch),
                ).fetchall()
            except DB_OPERATIONAL_ERRORS as e:
                if not _is_schema_shape_fault(e):
                    raise
                _degrade_note(self, str(e))
                return []
            by_rowid.update({int(r['rowid']): r for r in rows})
        return [by_rowid[r] for r in ids if r in by_rowid]

    def _fetch_scope_rows(self, rowids):
        """``{rowid: row}`` over the workspace-class columns ONLY.

        `_scope_reorder` classifies its whole candidate list but reads just the
        two columns `_row_is_local` inspects, while full hydration carries
        `content` for every row — so deciding the reorder over a corpus-wide
        dense order would otherwise read the entire corpus text to answer a
        two-column question. Ranking is unaffected: the rows that survive the
        reorder are hydrated in full afterwards, from the bounded window.

        Batching and the schema-shape degrade match `_fetch_rows` exactly. The
        degrade is also outcome-identical for the column that can realistically
        be absent: naming `workspace_id` can fault where `SELECT rowid, *`
        would have returned rows without it, but such a row classifies as
        `null`, and `null` and the empty mapping's classification are the same
        admitted, floor-exempt, unboosted disposition. A layout missing
        `memory_id` is not a live case — `_rowids_for_memory` selects on that
        column, so memory retrieval is already down.
        """
        if not rowids or self.conn is None:
            return {}
        ids = [int(r) for r in rowids]
        by_rowid: dict[int, Any] = {}
        for start in range(0, len(ids), _FETCH_ROWS_BATCH):
            batch = ids[start:start + _FETCH_ROWS_BATCH]
            placeholders = ','.join('?' * len(batch))
            try:
                rows = self.conn.execute(
                    'SELECT rowid, memory_id, workspace_id FROM chunks '
                    f'WHERE rowid IN ({placeholders})',
                    tuple(batch),
                ).fetchall()
            except DB_OPERATIONAL_ERRORS as e:
                if not _is_schema_shape_fault(e):
                    raise
                _degrade_note(self, str(e))
                return {}
            by_rowid.update({int(r['rowid']): r for r in rows})
        return by_rowid

    @staticmethod
    def _row_get(row, key):
        """Read a nullable facet / temporal column. Present on full `_fetch_rows`
        rows; absent on minimal synthetic rows (and pre-facet callers) → None
        rather than raising, matching a NULL column. Handles sqlite3.Row
        (IndexError) and dict (KeyError)."""
        try:
            return row[key]
        except (KeyError, IndexError):
            return None

    def _to_result(self, row, score=None):
        origin = self._row_get(row, 'origin')
        origin_subtype = self._row_get(row, 'origin_subtype')
        raw_metadata = self._row_get(row, 'metadata')
        try:
            metadata = json.loads(raw_metadata) if isinstance(raw_metadata, str) else raw_metadata
        except (TypeError, json.JSONDecodeError):
            metadata = None
        if not isinstance(metadata, dict):
            metadata = {}
        # Minimal synthetic rows (and pre-facet callers) omit the origin
        # column entirely — degrade standing/governance to None like any
        # other nullable facet instead of raising out of the whole search.
        # Chunk rows are never revalidated on read, so a non-normalizable
        # (origin, origin_subtype) pair degrades the same way: one malformed
        # row must not take down every recall.
        try:
            row_standing = (
                standing(origin, origin_subtype).value if origin is not None else None
            )
            row_governance = governance(origin).value if origin is not None else None
        except ValueError:
            row_standing = None
            row_governance = None
        return {
            'chunk_id': row['id'],         # exposes chunk id for UI graph join
            'text': row['content'],
            'content': row['content'],
            # Descriptive columns degrade to None under a partial schema
            # (an interrupted migration): one missing column must not crash
            # result formatting after the query itself already degraded.
            "source": self._row_get(row, "source"),
            "source_path": self._row_get(row, "source_path"),
            "section_path": self._row_get(row, "section_path"),
            "date": self._row_get(row, "date"),
            "type": self._row_get(row, "type"),
            "title": self._row_get(row, "title"),
            "content_type": self._row_get(row, "content_type"),
            "content_types": decode_content_types(self._row_get(row, "content_types")),
            "facet_confidence": self._row_get(row, "facet_confidence"),
            "facet_posteriors": decode_posteriors(self._row_get(row, "facet_posteriors")),
            "memory_id": self._row_get(row, "memory_id"),
            "qrel_target_id": self._row_get(row, "qrel_target_id"),
            "source_uid": self._row_get(row, "source_uid"),
            "revision_occurrence_id": self._row_get(row, "revision_occurrence_id"),
            "content_revision_id": self._row_get(row, "content_revision_id"),
            "content_blob_id": self._row_get(row, "content_blob_id"),
            "atom_identity": self._row_get(row, "atom_identity"),
            "passage_content_hash": self._row_get(row, "passage_content_hash"),
            "geometry_version": self._row_get(row, "geometry_version"),
            "parent_id": self._row_get(row, "parent_id"),
            "parent_qrel_target_id": self._row_get(row, "parent_qrel_target_id"),
            "passage_ordinal": self._row_get(row, "passage_ordinal"),
            "passage_count": self._row_get(row, "passage_count"),
            "parent_excerpt": None,
            "correction_revision_identity": self._row_get(row, "correction_revision_identity"),
            "workspace_id": self._row_get(row, "workspace_id"),
            "origin": origin,
            "origin_subtype": origin_subtype,
            "standing": row_standing,
            "governance": row_governance,
            "corpus_state": self._row_get(row, "corpus_state"),
            "attention": self._row_get(row, "attention"),
            "overload": metadata.get("overload") is True,
            "zone": self._row_get(row, "zone"),
            "valid_at": self._row_get(row, "valid_at"),
            "invalid_at": self._row_get(row, "invalid_at"),
            "corpus_date": self._row_get(row, "corpus_date"),
            "score": round(float(score), 4) if score is not None else None,
        }

    def _attach_parent_context(self, results):
        """Attach a bounded, occurrence-safe excerpt from retained parents."""

        conn = getattr(self, "conn", None)
        if conn is None or not results:
            return results
        parent_ids = sorted(
            {
                str(result.get("parent_id"))
                for result in results
                if result.get("parent_id") and result.get("parent_id") != result.get("chunk_id")
            }
        )
        if not parent_ids:
            return results
        by_id = {}
        for start in range(0, len(parent_ids), _FETCH_ROWS_BATCH):
            batch = parent_ids[start : start + _FETCH_ROWS_BATCH]
            placeholders = ",".join("?" * len(batch))
            try:
                rows = conn.execute(
                    f"SELECT id, content FROM chunk_parents WHERE id IN ({placeholders})",
                    tuple(batch),
                ).fetchall()
            except DB_OPERATIONAL_ERRORS as exc:
                if not _is_schema_shape_fault(exc):
                    raise
                _degrade_note(self, str(exc))
                return results
            by_id.update({str(row["id"]): row["content"] for row in rows})
        for result in results:
            parent = by_id.get(str(result.get("parent_id") or ""))
            passage = str(result.get("text") or result.get("content") or "")
            result["parent_excerpt"] = self._bounded_parent_excerpt(parent, passage)
        return results

    @staticmethod
    def _rendered_passage_anchors(passage: str) -> list[str]:
        """Return literal source fragments from a structurally rendered child."""

        lines = passage.splitlines()
        table_marker = next(
            (
                index
                for index, line in enumerate(lines)
                if line.strip().startswith("<!-- table segment ")
            ),
            None,
        )
        fence_marker = next(
            (
                index
                for index, line in enumerate(lines)
                if line.strip().startswith("<!-- fence segment ")
            ),
            None,
        )
        if table_marker is not None:
            lines = lines[table_marker + 1 :]
        elif fence_marker is not None:
            payload = lines[fence_marker + 2 : -1]
            lines = payload or lines[fence_marker + 1 :]
        elif lines:
            first = lines[0].strip().casefold()
            tail = first.rsplit(" ", 1)[-1]
            if (
                first.startswith(("table ", "fence "))
                and " segment " in first
                and "/" in tail
            ):
                lines = lines[1:]

        candidates: list[str] = []
        for line in lines:
            stripped = line.strip()
            if not stripped or (
                stripped.startswith("<!--") and stripped.endswith("-->")
            ):
                continue
            candidates.append(stripped)
            if stripped.startswith("|") and stripped.endswith("|"):
                candidates.extend(
                    cell.strip().replace("\\|", "|")
                    for cell in stripped[1:-1].split("|")
                    if cell.strip()
                )
        return sorted(set(candidates), key=len, reverse=True)[:32]

    @staticmethod
    def _bounded_parent_excerpt(parent, passage: str, *, limit: int = 500) -> str | None:
        """Center on one unambiguous child; never guess between repeats."""

        if not isinstance(parent, str) or not parent or not passage:
            return None
        offset = parent.find(passage)
        if offset >= 0 and parent.find(passage, offset + 1) >= 0:
            return passage[:limit]
        match_length = len(passage)
        if offset < 0:
            for anchor in SemanticSearcher._rendered_passage_anchors(passage):
                anchor_offset = parent.find(anchor)
                if (
                    anchor_offset >= 0
                    and parent.find(anchor, anchor_offset + 1) < 0
                ):
                    offset = anchor_offset
                    match_length = len(anchor)
                    break
            else:
                return passage[:limit]
        if match_length >= limit and match_length == len(passage):
            return passage[:limit]
        context = max(0, limit - match_length)
        start = max(0, offset - context // 2)
        start = min(start, max(0, len(parent) - limit))
        return parent[start : start + limit]

    def _dedupe_ranked_rowids(self, rowids, *, limit: int):
        """Select bounded ranked rowids with at most one child per parent."""

        if limit < 1 or not rowids:
            return []
        # getattr, not direct access: search-path helpers must stay usable on
        # partially constructed searchers (fixtures build them via __new__),
        # and an unset flag means "assume geometry" — the parent lookup below
        # already tolerates a schema without geometry columns.
        if not getattr(self, '_parent_geometry_available', True):
            return list(rowids[:limit])
        conn = getattr(self, "conn", None)
        if conn is None or not callable(getattr(conn, "execute", None)):
            return list(rowids[:limit])
        selected = []
        seen: set[str] = set()
        batch_size = min(_FETCH_ROWS_BATCH, max(limit * 5, 50))
        for start in range(0, len(rowids), batch_size):
            batch = [int(rowid) for rowid in rowids[start : start + batch_size]]
            placeholders = ",".join("?" * len(batch))
            try:
                rows = conn.execute(
                    f"SELECT rowid, parent_id FROM chunks WHERE rowid IN ({placeholders})",
                    tuple(batch),
                ).fetchall()
            except DB_OPERATIONAL_ERRORS as exc:
                if not _is_schema_shape_fault(exc):
                    raise
                _degrade_note(self, str(exc))
                return list(rowids[:limit])
            parents = {int(row["rowid"]): str(row["parent_id"] or row["rowid"]) for row in rows}
            for rowid in batch:
                parent_id = parents.get(rowid, str(rowid))
                if parent_id in seen:
                    continue
                seen.add(parent_id)
                selected.append(rowid)
                if len(selected) >= limit:
                    return selected
        return selected

    def _partition_parent_head(self, rowids, *, limit: int):
        """Return one bounded representative per parent plus every other row.

        The parent-distinct head is the only part sent to the cross-encoder.
        The untouched remainder is still delivered to ``_build_results`` so a
        later sibling can survive a channel-specific dense threshold when the
        first representative cannot.
        """

        head = self._dedupe_ranked_rowids(rowids, limit=limit)
        head_ids = set(head)
        return head, [rowid for rowid in rowids if rowid not in head_ids]

    @staticmethod
    def _merge_channel_candidates(
        shared_order,
        channel_orders,
        dense_score_by_rowid,
    ):
        """Merge channel candidates without using channel iteration order.

        The bounded shared fusion basis remains authoritative. Candidates
        deeper than that basis are ordered by the only comparable signal still
        available across channels: dense cosine. BM25-only ties use their best
        within-channel rank and rowid for deterministic output.
        """

        candidates = {
            int(rowid)
            for order in channel_orders.values()
            for rowid in order
        }
        head = []
        seen = set()
        for rowid in shared_order:
            rowid = int(rowid)
            if rowid in candidates and rowid not in seen:
                head.append(rowid)
                seen.add(rowid)

        best_channel_rank: dict[int, int] = {}
        for order in channel_orders.values():
            for rank, rowid in enumerate(order):
                rowid = int(rowid)
                best_channel_rank[rowid] = min(
                    rank,
                    best_channel_rank.get(rowid, rank),
                )
        tail = sorted(
            candidates - seen,
            key=lambda rowid: (
                rowid not in dense_score_by_rowid,
                -float(dense_score_by_rowid.get(rowid, 0.0)),
                best_channel_rank.get(rowid, len(candidates)),
                rowid,
            ),
        )
        return [*head, *tail]

    @staticmethod
    def _filter_pairs_by_allowed(pairs, allowed_rowids):
        if allowed_rowids is None:
            return pairs
        return [(rowid, score) for rowid, score in pairs if rowid in allowed_rowids]

    @staticmethod
    def _filter_rowids(rowids, allowed_rowids):
        if allowed_rowids is None:
            return rowids
        return [rowid for rowid in rowids if rowid in allowed_rowids]

    @staticmethod
    def _oci_rank_config(per_tool=None):
        """Coordinate-ranking mode comes from the environment ('' inherits
        the on default; 'shadow' logs features without reordering; 'off'
        disables). The default coefficients are the module's hand-set
        conservative entry values.

        ``per_tool`` carries per-operation facet-weight (lambda) overrides and
        is EMPTY on the global/reflex path. Wiring per-op weights globally here
        would collide with the narrow-pool per-source recall tools
        (``recall_<source>``) and silently re-rank the reflex source-profile
        regime with weights it was never calibrated for. The full-pool
        operation path passes ``oci_ranker.OPERATION_COEFFICIENTS`` as a
        path-local ``per_tool`` instead, so only the operation tools carry it.
        Invalid env modes coerce to 'on' here — the single mode-resolution
        point — so a path-local config can never diverge on a mode typo."""
        mode = (envconf.get('DAECORE_OCI_RANK_MODE') or 'on').lower()
        if mode not in oci_ranker.MODES:
            mode = 'on'
        return oci_ranker.OciRankConfig(mode=mode, per_tool=per_tool or {})

    @staticmethod
    def _oci_window(top_k):
        """K-relative working-window input shared by rerank scoring and OCI
        promotion, floored at 50 (the evaluated operating point). Consumers
        clamp it to the hard `RERANK_MAX` production ceiling, so the served
        depth no longer exceeds a cut of 25+ — a candidate below rank 50
        cannot be promoted into the visible window. `top_k` None (direct
        _rerank callers) falls back to the floor."""
        return max(2 * top_k, 50) if top_k else 50

    def _resolved_foreign_floor(self, foreign_floor):
        """Resolve the foreign-admission dense floor.

        ``None`` -> no foreign floor (scoping inactive). A sentinel ``< 0``
        (the flag default ``-1.0``) -> the embedder-calibrated early-exit floor
        (``_dense_thresholds_for``'s first element). Any value in ``[0, 1]`` is
        used verbatim. This is the floor a FOREIGN-workspace row must clear to
        be admitted under the global posture; local rows are exempt.
        """
        if foreign_floor is None:
            return None
        if foreign_floor < 0:
            return self._early_exit_threshold
        return float(foreign_floor)

    def _row_is_local(self, row, local_workspace_ids):
        """Classify a corpus row against the active-workspace tuple.

        Returns ('global_memory' | 'local' | 'null' | 'foreign'):
          * 'global_memory' — store-owned memory; workspace provenance is
                              ignored for both membership and ranking.
          * 'local'   — workspace_id is in the active set; floor-exempt + boosted.
          * 'null'    — corpus workspace_id is NULL (installation-global / single-repo):
                        admitted, floor-exempt, but not boosted.
          * 'foreign' — any other workspace_id; must clear the foreign floor.

        Memory rows return ``global_memory`` before workspace provenance is inspected.
        """
        if self._row_get(row, 'memory_id') is not None:
            return 'global_memory'
        wsid = self._row_get(row, 'workspace_id')
        if wsid is None:
            return 'null'
        if local_workspace_ids and wsid in local_workspace_ids:
            return 'local'
        return 'foreign'

    def _scope_reorder(self, rowids, dense_score_by_rowid, *,
                       local_workspace_ids, foreign_floor):
        """Apply the global-posture local-boost + foreign-floor in fused-score
        space, returning a re-ordered rowid list.

        Mechanism (operator decision: additive boost AFTER fusion, BEFORE the
        top-k slice). Fusion (RRF) emits rank-space order with no comparable
        scores, so the boost operates on a monotonic rank-pseudo-score derived
        from incoming position: a list of length N scores its rows
        ``(N - index) / N`` in ``(0, 1]`` (rank 0 -> 1.0, last -> 1/N). The
        configured local boost (``DAECORE_RECALL_LOCAL_BOOST``, normalized rank
        units) is ADDED to local corpus rows; foreign corpus rows below the
        resolved foreign floor are DROPPED; NULL-workspace corpus rows are
        admitted, floor-exempt, unboosted. Store-owned memory is always admitted
        at its incoming score and never receives a workspace boost. Rows are
        then stably re-sorted by the boosted pseudo-score (ties keep incoming
        order).

        Provable no-op: with ``local_workspace_ids`` empty/None AND no foreign
        floor (foreign_floor None), every row scores its incoming pseudo-score
        with zero boost and clears (no floor), so the stable sort reproduces the
        incoming order EXACTLY — applied identically across the main, paraphrase,
        and rerank orderings that funnel through here.
        """
        resolved_floor = self._resolved_foreign_floor(foreign_floor)
        if not local_workspace_ids and resolved_floor is None:
            return rowids
        n = len(rowids)
        if n == 0:
            return rowids
        # With NO dense measurements at all — an embedder outage or a
        # drift-suppressed dense lane — the floor is UNEVALUABLE, not unmet.
        # Applying it would drop 100% of foreign rows regardless of BM25
        # strength, silently collapsing a global-posture recall to local +
        # NULL-workspace rows: the hard isolation the caller explicitly
        # opted out of. Foreign rows are admitted unboosted at their incoming
        # order instead; the caller's corpus_channel_degraded note carries
        # the quality caveat.
        floor_evaluable = bool(dense_score_by_rowid)
        rows_by_id = self._fetch_scope_rows(rowids)
        boost = float(envconf.get('DAECORE_RECALL_LOCAL_BOOST'))
        scored: list[tuple[float, int, int]] = []  # (-score, incoming_index, rowid)
        for index, rid in enumerate(rowids):
            rid = int(rid)
            pseudo = (n - index) / n
            row = rows_by_id.get(rid)
            klass = (
                self._row_is_local(row, local_workspace_ids)
                if row is not None else 'null'
            )
            if klass == 'foreign' and resolved_floor is not None and floor_evaluable:
                score = dense_score_by_rowid.get(rid)
                # Foreign rows MUST clear the dense floor to be admitted. A
                # foreign BM25-only hit (no dense score) cannot clear it and is
                # dropped — the floor is a dense-relevance gate, and an
                # unmeasured foreign row gets no benefit of the doubt while
                # the lane that measures is running.
                if score is None or score < resolved_floor:
                    continue
            if klass == 'local':
                pseudo += boost
            # global memory, null corpus, and admitted foreign corpus keep the
            # plain incoming pseudo-score.
            scored.append((-pseudo, index, rid))
        scored.sort()
        return [rid for _neg, _idx, rid in scored]

    def _build_results(self, rowids, dense_score_by_rowid, *, top_k,
                       dense_threshold, oci_context=None, oci_config=None,
                       oci_limit=None,
                       local_workspace_ids=None, foreign_floor=None):
        """Filter by `dense_threshold` first, then slice to top_k.

        Earlier versions sliced `rowids[:top_k]` before filtering, so a caller
        asking for top_k=N with a threshold could receive far fewer results
        even when more above-threshold candidates existed downstream. The
        threshold drops weak candidates; the slice trims the survivors to N.

        ``local_workspace_ids`` (+ ``foreign_floor``) apply the global-posture
        corpus-only soft scoping BEFORE the OCI window split: `_scope_reorder`
        boosts active-workspace corpus rows and drops below-floor foreign corpus
        rows in fused-score space. Store-owned memory is workspace-invariant.
        With both inactive (None / empty) the reorder is a provable no-op and
        the path is byte-identical to the pre-scoping behaviour.

        Coordinate-conditioned ranking runs as a permutation (never a
        membership change) so coordinate-strong rows can enter the visible
        top_k window. `oci_limit` bounds that permutation to the top-N working
        window: OCI reorders only `rowids[:oci_limit]` (the cross-encoder-
        vetted / fused-strong head), and `rowids[oci_limit:]` follow in
        incoming order without coordinate promotion. Once the retrieval pool is
        over-fetched this stops a deep strong-facet row from leapfrogging the
        visible window past fused-stronger candidates — a regime the facet
        coefficient (0.15, reaches the top-5) was never calibrated for. None
        permutes the whole pool (legacy / unbounded callers). Each emitted
        result carries its feature layer under 'oci'; shadow mode keeps order.
        """
        # Workspace-scoping boundary: scoping reads only the corpus `workspace_id` axis within
        # one operator's ~/.daecore. It NEVER reads project_id / store.enc (the
        # multi-CLIENT encryption axis), which is governed in the store layer.
        rowids = self._scope_reorder(
            rowids, dense_score_by_rowid,
            local_workspace_ids=local_workspace_ids,
            foreign_floor=foreign_floor,
        )
        if oci_limit is not None and 0 <= oci_limit < len(rowids):
            head_ids = rowids[:oci_limit]
            tail_ids = rowids[oci_limit:]
        else:
            head_ids = list(rowids)
            tail_ids = []
        rows = self._fetch_rows(head_ids)
        oci_layers = None
        if rows:
            rows, oci_layers = oci_ranker.rank(
                rows,
                config=oci_config or self._oci_rank_config(),
                context=oci_context or oci_ranker.QueryContext(),
            )
        # Local CORPUS rows are dense-threshold-exempt under the global posture.
        # Store-owned memory remains subject to the ordinary relevance cut and
        # never receives a workspace-derived admission or ranking advantage.
        def _cut(row, score):
            if dense_threshold is None or score is None or score >= dense_threshold:
                return False
            if local_workspace_ids and self._row_is_local(row, local_workspace_ids) == 'local':
                return False
            return True

        results = []
        seen_parents: set[str] = set()
        for index, row in enumerate(rows):
            score = dense_score_by_rowid.get(int(row['rowid']))
            if _cut(row, score):
                continue
            parent_id = str(self._row_get(row, "parent_id") or row["id"])
            if parent_id in seen_parents:
                continue
            seen_parents.add(parent_id)
            result = self._to_result(row, score=score)
            if oci_layers is not None:
                result['oci'] = oci_layers[index]
            results.append(result)
            if len(results) >= top_k:
                return self._attach_parent_context(results)
        # Tail beyond the OCI window: incoming (fused) order, no coordinate
        # promotion. Only fetched when the ranked head underfills top_k after
        # the dense-threshold filter (oci_limit >= 2*top_k makes this rare).
        for row in self._fetch_rows(tail_ids):
            score = dense_score_by_rowid.get(int(row['rowid']))
            if _cut(row, score):
                continue
            parent_id = str(self._row_get(row, "parent_id") or row["id"])
            if parent_id in seen_parents:
                continue
            seen_parents.add(parent_id)
            results.append(self._to_result(row, score=score))
            if len(results) >= top_k:
                break
        return self._attach_parent_context(results)

    # ------------------------------------------------------------------
    # Public search
    # ------------------------------------------------------------------

    def search(self, query_embedding, source_filter=None,
               threshold=0.35, max_results=20,
               query_text: str = "", expand_if_weak: bool = False,
               _already_expanded: bool = False):
        """Dense cosine search with similarity threshold filter.

        With `source_filter`, the dense pool widens to the entire
        corpus before filtering. sqlite-vec doesn't support a `WHERE`
        clause on the MATCH side, so a small over-fetch followed by
        post-filter would let cross-source dominators crowd out good
        in-source matches. Going wide is acceptable because sqlite-vec
        is brute-force and emitting all rows ranked is one pass.

        Returns a `SearchResults` (a `list[dict]` subclass) so the
        adaptive top-k expansion can attach `expansion_metadata` to
        the call's outcome without changing the per-item dict shape.

        `query_text` is optional for callers that have only the
        embedding; without it the `insufficient_zone_coverage` trigger
        can't fire (no tokens to match against the known-zone set),
        which is the conservative default. `_already_expanded` is a
        private one-shot cap; recursive re-runs set it True to prevent
        recursion beyond a single Fibonacci hop.
        """
        # Per-query truncation semantics: the post-retrieval read must
        # describe THIS query's pool. A structural ceiling re-records on
        # every corpus-deep query, so nothing durable is lost; a transient
        # scan failure must not outlive the query it failed.
        self._dense_degradation = None
        if self.chunk_count == 0:
            return SearchResults()

        # Pre-compute the allowed rowid set so the post-filter is a
        # cheap membership check instead of a per-row source compare.
        allowed_rowids = (
            self._rowids_for_source(source_filter) if source_filter else None
        )
        if allowed_rowids is not None and not allowed_rowids:
            return SearchResults()

        # Pool sizing:
        #   - No source filter: oversample 5x or 50, whichever larger.
        #   - With source filter: pool = full corpus to avoid missing
        #     in-source matches that other sources displaced from a
        #     too-small window.
        if allowed_rowids is None:
            pool_size = min(self.chunk_count, max(max_results * 5, 50))
        else:
            pool_size = self.chunk_count
        retry_ceiling = min(
            self.chunk_count,
            max(pool_size * 2, max_results * _PARENT_DEDUPE_RETRY_FACTOR),
        )
        kept_rowids = []
        scores_by_rowid = {}
        while True:
            pool = self._dense_retrieve(query_embedding, top_n=pool_size)
            if not pool:
                break
            candidate_rowids = []
            candidate_scores = {}
            for rowid, sim in pool:
                if sim < threshold:
                    continue
                if allowed_rowids is not None and rowid not in allowed_rowids:
                    continue
                candidate_rowids.append(rowid)
                candidate_scores[rowid] = sim

            distinct_rowids = self._dedupe_ranked_rowids(
                candidate_rowids,
                limit=max_results,
            )
            if len(distinct_rowids) >= len(kept_rowids):
                kept_rowids = distinct_rowids
                scores_by_rowid = {
                    rowid: candidate_scores[rowid] for rowid in distinct_rowids
                }
            # Passage siblings can occupy most of a narrow dense head. Widen
            # once when the head ends above threshold and still cannot fill the
            # requested number of distinct canonical parents.
            if (
                allowed_rowids is not None
                or len(distinct_rowids) >= max_results
                or pool_size >= retry_ceiling
                or pool[-1][1] < threshold
            ):
                break
            pool_size = retry_ceiling

        if not kept_rowids:
            return self._maybe_adaptive_expand(
                SearchResults(),
                kind="search",
                query_text=query_text,
                query_embedding=query_embedding,
                source_filter=source_filter,
                original_top_k=max_results,
                already_expanded=_already_expanded,
                expand_if_weak=expand_if_weak,
                threshold=threshold,
            )

        rows = self._fetch_rows(kept_rowids)
        results = [self._to_result(r, score=scores_by_rowid[int(r["rowid"])]) for r in rows]
        results.sort(key=lambda r: r["score"], reverse=True)
        self._attach_parent_context(results)
        return self._maybe_adaptive_expand(
            SearchResults(results),
            kind="search",
            query_text=query_text,
            query_embedding=query_embedding,
            source_filter=source_filter,
            original_top_k=max_results,
            already_expanded=_already_expanded,
            expand_if_weak=expand_if_weak,
            threshold=threshold,
        )

    def _generate_candidates(self, query_text, query_embedding, *,
                             channel_rowids, retrieval_top_n, top_n,
                             rrf_k, fusion, alpha, query_variants):
        """Run the lexical + dense lanes over every query variant and fuse.

        ``channel_rowids`` maps a channel name to its allowed rowid set (or
        None for unrestricted). Returns ``(rankings_by_channel,
        shared_rankings, dense_score_by_rowid, primary_dense_pairs,
        primary_bm25_pairs)``. ``shared_rankings`` retains each variant's
        pre-admission BM25+dense order so a fused caller can compare BM25-only
        rows across channels without pretending their missing cosine is zero.

        Split out of `hybrid_search` so a fused multi-channel pass runs the
        expensive lanes ONCE. Membership sets are filtered separately to keep
        each channel's downstream policies intact, then their admitted rows are
        reunited in the shared hybrid order. Those filters do not reserve
        cross-encoder capacity: only the combined rank decides which rows enter
        the bounded model head.
        """
        variants = _normalize_query_variant_pairs(
            query_text,
            query_embedding,
            query_variants,
        )

        rankings: dict[str, list[list[int]]] = {name: [] for name in channel_rowids}
        shared_rankings: list[list[int]] = []
        dense_score_by_rowid: dict[int, float] = {}
        # Capture the original query's lane scores for the paraphrase router.
        # Only set on the FIRST variant — multi-hop decomposition variants
        # are not the paraphrase regime. On a vocab-miss first variant the
        # BM25 capture is an empty list; the router's truthiness guard
        # treats that as "no BM25 signal" and stays off.
        primary_dense_pairs: list[tuple[int, float]] | None = None
        primary_bm25_pairs: list[tuple[int, float]] | None = None
        # Per-lane time accumulators across variants. Sum, not max,
        # because the lanes run sequentially per variant.
        dense_dt = 0.0
        bm25_dt = 0.0
        fusion_dt = 0.0
        for variant_text, variant_embedding in variants:
            # Vocabulary preflight. An out-of-vocab token proves only
            # that the LEXICAL lane cannot match — BM25 is skipped, the dense
            # lane still runs (semantic neighbors need no term overlap). With
            # decomposed queries this applies per-variant; a sibling subquery
            # may still carry the answer-bearing terms in vocab.
            lexical_misses = self._query_definitely_misses(variant_text)

            t = time.perf_counter()
            dense_pairs = self._dense_retrieve(variant_embedding, top_n=retrieval_top_n)
            dense_dt += (time.perf_counter() - t) * 1000
            if lexical_misses:
                bm25_pairs = []
            else:
                t = time.perf_counter()
                bm25_pairs = self._bm25_retrieve_scored(variant_text, top_n=retrieval_top_n)
                bm25_dt += (time.perf_counter() - t) * 1000
            if primary_dense_pairs is None:
                primary_dense_pairs = dense_pairs
                primary_bm25_pairs = bm25_pairs

            for rid, sim in dense_pairs:
                dense_score_by_rowid[rid] = max(
                    sim,
                    dense_score_by_rowid.get(rid, sim),
                )

            # Retain the pre-admission fusion order as the shared rank basis.
            # Per-channel filtering below is still load-bearing for candidate
            # access, but its compressed ranks cannot honestly interleave two
            # channels: removing different rows changes the rank positions.
            # The basis is BOUNDED (prefix of each lane): it is a fallback
            # comparison key, not an access path, so fusing corpus-length
            # lanes bought no ordering anyone reads while its cost grew with
            # every refresh. A row past the bound in both lanes keeps its
            # candidacy through the corpus-deep per-channel lanes below and
            # orders by its dense cosine instead of a hybrid rank.
            shared_dense = dense_pairs[:_SHARED_RANK_BASIS_DEPTH]
            shared_bm25 = bm25_pairs[:_SHARED_RANK_BASIS_DEPTH]
            if fusion == 'tm2c2':
                shared_variant_fused = self._tm2c2_fuse(
                    shared_dense, shared_bm25, alpha=alpha,
                )
            else:
                shared_variant_fused = self._rrf_fuse(
                    [
                        [r for r, _ in shared_bm25],
                        [r for r, _ in shared_dense],
                    ],
                    k=rrf_k,
                )
            if shared_variant_fused:
                shared_rankings.append(shared_variant_fused)

            # Filter the shared lane results by structural membership. These
            # lists retain downstream channel policy; the fused caller reunites
            # them before it chooses the model head.
            t = time.perf_counter()
            for name, allowed_rowids in channel_rowids.items():
                channel_dense = self._filter_pairs_by_allowed(dense_pairs, allowed_rowids)
                channel_bm25 = self._filter_pairs_by_allowed(bm25_pairs, allowed_rowids)
                # Keep passage siblings until channel-specific thresholds have
                # run. Collapsing here lets an earlier weak sibling erase a
                # later eligible one. The cross-encoder head and final results
                # enforce parent diversity at their own, correctly ordered
                # boundaries.
                channel_dense = channel_dense[:top_n]
                channel_bm25 = channel_bm25[:top_n]
                if fusion == 'tm2c2':
                    variant_fused = self._tm2c2_fuse(
                        channel_dense, channel_bm25, alpha=alpha,
                    )
                else:
                    dense_hits = [r for r, _ in channel_dense]
                    bm25_hits = [r for r, _ in channel_bm25]
                    variant_fused = self._rrf_fuse([bm25_hits, dense_hits], k=rrf_k)
                if variant_fused:
                    rankings[name].append(variant_fused)
            fusion_dt += (time.perf_counter() - t) * 1000

        _profile_recall('search_dense', dense_dt)
        _profile_recall('search_bm25', bm25_dt)
        _profile_recall('search_fusion', fusion_dt)
        return (
            rankings,
            shared_rankings,
            dense_score_by_rowid,
            primary_dense_pairs,
            primary_bm25_pairs,
        )

    def _maybe_expand_fused(self, ranked, *, query_text, budget, rerun):
        """Evaluate adaptive depth ONCE for a fused multi-channel pass.

        The single-channel path evaluates `AdaptiveTopKPolicy` per call, so
        before fusion a federated recall evaluated it twice — once per channel,
        each seeing only its own results. A fused pass has one candidate
        population and one budget, so the policy is evaluated once over the
        union in fused-relevance order and `rerun` re-runs the whole fused
        search at the next ladder value. One-shot, like the single-channel path.
        """
        if not isinstance(ranked, FusedSearchResults):
            ranked = FusedSearchResults(ranked)
        policy = _ADAPTIVE_TOPK_POLICY
        if not policy.enabled():
            return ranked
        union = shared_order(ranked)
        decision = policy.next_top_k(
            current_top_k=int(budget),
            results=union,
            query=query_text or "",
            expand_if_weak=False,
            known_zones=self._known_zones(),
        )
        if not decision.expanded:
            return ranked
        metadata = _build_expansion_metadata(
            triggers=decision.triggers,
            original_top_k=budget,
            expanded_top_k=decision.top_k,
        )
        if decision.top_k <= int(budget):
            ranked.expansion_metadata = metadata
            return ranked
        expanded = rerun(decision.top_k)
        if not isinstance(expanded, FusedSearchResults):
            expanded = FusedSearchResults(expanded)
        expanded.expansion_metadata = metadata
        return expanded

    def fused_channel_search(self, query_text, query_embedding, *,
                             channels, budget, top_n=20,
                             rrf_k=RRF_K_DEFAULT, fusion='rrf', alpha=0.6,
                             query_variants=None, _already_expanded=False):
        """Rank several channels of one index through ONE cross-encoder pass.

        `channels` is a sequence of `channel_fusion.RerankChannel`. The dense
        and lexical lanes run ONCE — they scan the whole index and would be
        identical work per channel — and form one fused candidate order across
        every eligible corpus and generated-memory row. The cross-encoder
        scores at most `RERANK_MAX` candidates from the head of that
        combined order. Channel membership filters eligibility without changing
        the shared rank or reserving reranker capacity; each channel is then
        rebuilt with its own post-ranking policy (coordinate config, dense
        floor, workspace priors) intact.

        Returns `{channel_name: [result, ...]}`. Every result scored in the
        pass carries `fused_rank`, its position in the single cross-encoder
        order, which is what lets a caller cut the channels against one budget
        on comparable relevance. The caller owns that final cut.

        This replaces one `hybrid_search` invocation per channel, which ran the
        lanes AND the cross-encoder once per channel and left the channels'
        scores on incomparable scales.
        """
        # Per-query truncation semantics — see `search()`: a transient scan
        # failure must not outlive the query it failed, and the structural
        # ceiling re-records on every corpus-deep query anyway.
        self._dense_degradation = None
        empty = FusedSearchResults({c.name: [] for c in channels})
        if self.chunk_count == 0 or not any(c.rowids for c in channels):
            return empty

        def _scale_depth(depth: int, next_k: int) -> int:
            """Widen a channel while preserving its existing over-fetch ratio."""
            if budget <= 0:
                return max(int(depth), int(next_k))
            return max(
                int(depth),
                int(next_k),
                math.ceil(int(depth) * int(next_k) / int(budget)),
            )

        def _rerun(next_k: int):
            expanded_channels = [
                replace(
                    channel,
                    top_k=_scale_depth(channel.top_k, next_k),
                )
                for channel in channels
            ]
            return self.fused_channel_search(
                query_text,
                query_embedding,
                channels=expanded_channels,
                budget=next_k,
                top_n=max(
                    int(top_n),
                    *(channel.top_k for channel in expanded_channels),
                ),
                rrf_k=rrf_k,
                fusion=fusion,
                alpha=alpha,
                query_variants=query_variants,
                _already_expanded=True,
            )

        # Every row in the combined top-50 must survive its channel's
        # admission cut. A global rank <= 50 implies a within-channel rank
        # <= 50, so this floor is sufficient without allocating a channel
        # quota.
        top_n = max(int(top_n), RERANK_MAX)
        retrieval_top_n = max(top_n, self.chunk_count)
        (
            rankings,
            shared_variant_rankings,
            dense_score_by_rowid,
            primary_dense_pairs,
            primary_bm25_pairs,
        ) = self._generate_candidates(
            query_text, query_embedding,
            channel_rowids={c.name: c.rowids for c in channels},
            retrieval_top_n=retrieval_top_n,
            top_n=top_n,
            rrf_k=rrf_k,
            fusion=fusion,
            alpha=alpha,
            query_variants=query_variants,
        )
        if not any(rankings.values()):
            if _already_expanded:
                return empty
            return self._maybe_expand_fused(
                empty,
                query_text=query_text,
                budget=budget,
                rerun=_rerun,
            )

        if self._paraphrase_route_fires(primary_bm25_pairs, primary_dense_pairs):
            # Routing fires once for the whole recall, then every channel takes
            # the SAME global dense order, filtered to its own membership and
            # built with its own policy. That is exact parity with the
            # single-channel path, which returns the dense order before the
            # cross-encoder — so nothing is scored here and no result carries a
            # `fused_rank`. The budget cut ranks them on the shared dense score,
            # which is the very signal the route decided to trust.
            _profile_recall('search_paraphrase_route')
            dense_order = [rowid for rowid, _score in primary_dense_pairs]
            t = time.perf_counter()
            routed = FusedSearchResults({
                channel.name: self._build_results(
                    self._filter_rowids(dense_order, channel.rowids),
                    dense_score_by_rowid,
                    top_k=channel.top_k,
                    dense_threshold=channel.dense_threshold,
                    oci_context=channel.oci_context,
                    oci_config=channel.oci_config,
                    oci_limit=min(
                        RERANK_MAX,
                        self._oci_window(budget),
                    ),
                    local_workspace_ids=channel.local_workspace_ids,
                    foreign_floor=channel.foreign_floor,
                )
                for channel in channels
            })
            _profile_recall('search_build', (time.perf_counter() - t) * 1000)
            if _already_expanded:
                return routed
            return self._maybe_expand_fused(
                routed,
                query_text=query_text,
                budget=budget,
                rerun=_rerun,
            )

        # Retain each channel's candidate list for downstream filtering and
        # over-fetch, but establish candidate access from one shared hybrid
        # order. Per-channel compressed ranks cannot be interleaved honestly.
        fused_by_channel: dict[str, list[int]] = {}
        for channel in channels:
            variant_rankings = rankings[channel.name]
            if not variant_rankings:
                fused_by_channel[channel.name] = []
                continue
            channel_fused = (
                variant_rankings[0]
                if len(variant_rankings) == 1
                else self._rrf_fuse(variant_rankings, k=rrf_k)
            )
            fused_by_channel[channel.name] = channel_fused

        # Establish the global hybrid order before channel filtering. This is
        # both the cross-encoder admission order and the honest fallback when
        # a row is outside the scored head, including BM25-only hits with no
        # cosine.
        shared_hybrid_order = (
            shared_variant_rankings[0]
            if len(shared_variant_rankings) == 1
            else self._rrf_fuse(shared_variant_rankings, k=rrf_k)
        )
        candidate_rowids = {
            rid for channel_fused in fused_by_channel.values() for rid in channel_fused
        }
        # One filtered pass over the corpus-sized shared order serves both
        # the admission order and the per-rowid hybrid ranks: dict insertion
        # order IS the filtered shared order.
        hybrid_rank_by_rowid = {
            rid: rank
            for rank, rid in enumerate(shared_hybrid_order)
            if rid in candidate_rowids
        }
        combined_fused = self._merge_channel_candidates(
            shared_hybrid_order,
            fused_by_channel,
            dense_score_by_rowid,
        )
        hybrid_rank_by_chunk = {
            str(row['id']): hybrid_rank_by_rowid[int(row['rowid'])]
            for row in self._fetch_rows(list(hybrid_rank_by_rowid))
        }

        rerank_enabled = self._rerank_requested()
        if rerank_enabled:
            self._init_reranker()
            rerank_enabled = self._reranker is not None
        cap, query_skip = (
            self._rerank_cap(query_text, budget)
            if rerank_enabled else (0, True)
        )
        # Defense in depth only: every live `_rerank_cap` return is already
        # clamped to the hard ceiling, and a zero cap always arrives with
        # its skip flag set, so `cap` is never read on that path.
        cap = min(cap, RERANK_MAX)
        non_empty_fused = [
            fused for fused in fused_by_channel.values() if fused
        ]
        # Early exit remains conservative: if any admitted population has a
        # strong dense head, pay for the one combined pass. This gate decides
        # whether the model runs, not which rows enter its top-50 window.
        combined_weak = bool(non_empty_fused) and all(
            self._dense_early_exit(fused, dense_score_by_rowid)
            for fused in non_empty_fused
        )
        skip_shared_pass = (
            not rerank_enabled or query_skip or combined_weak
        )
        if skip_shared_pass:
            scored_window: list[int] = []
            unscored_tail = combined_fused
        else:
            scored_window, unscored_tail = self._partition_parent_head(
                combined_fused,
                limit=cap,
            )

        # THE single cross-encoder pass.
        scores_by_rowid: dict[int, float] | None = {}
        chunk_ids: dict[int, str] = {}
        if rerank_enabled and scored_window:
            t = time.perf_counter()
            scores_by_rowid, chunk_ids = self._score_passages(
                query_text, scored_window,
            )
            _profile_recall('search_rerank', (time.perf_counter() - t) * 1000)
            _profile_recall(
                f'search_fused_window total={len(scored_window)},'
                + ','.join(
                    f'{channel.name}={sum(rid in channel.rowids for rid in scored_window)}'
                    for channel in channels
                ),
            )

        # One comparable order across every channel: the cross-encoder scored
        # all of them in the same pass, so a plain score sort IS the fused rank.
        fused_rank_by_chunk: dict[str, int] = {}
        if scores_by_rowid:
            for rank, (rid, _score) in enumerate(sorted(
                scores_by_rowid.items(), key=lambda kv: kv[1], reverse=True,
            )):
                chunk_id = chunk_ids.get(rid)
                if chunk_id is not None:
                    fused_rank_by_chunk[chunk_id] = rank

        combined_ordered = (
            self._order_by_scores(
                scored_window,
                unscored_tail,
                scores_by_rowid,
            )
            if scores_by_rowid else [*scored_window, *unscored_tail]
        )
        out = FusedSearchResults()
        t = time.perf_counter()
        for channel in channels:
            ordered = self._filter_rowids(combined_ordered, channel.rowids)
            results = self._build_results(
                ordered,
                dense_score_by_rowid,
                top_k=channel.top_k,
                dense_threshold=channel.dense_threshold,
                oci_context=channel.oci_context,
                oci_config=channel.oci_config,
                # OCI may permute only the head admitted by the shared
                # retrieval profile; it cannot widen cross-encoder access.
                oci_limit=min(
                    RERANK_MAX,
                    self._oci_window(budget),
                    len(ordered),
                ),
                local_workspace_ids=channel.local_workspace_ids,
                foreign_floor=channel.foreign_floor,
            )
            for result in results:
                hybrid_rank = hybrid_rank_by_chunk.get(result.get('chunk_id'))
                if hybrid_rank is not None:
                    result['hybrid_rank'] = hybrid_rank
                rank = fused_rank_by_chunk.get(result.get('chunk_id'))
                if rank is not None:
                    result['fused_rank'] = rank
            out[channel.name] = results
        _profile_recall('search_build', (time.perf_counter() - t) * 1000)
        if _already_expanded:
            return out
        return self._maybe_expand_fused(
            out,
            query_text=query_text,
            budget=budget,
            rerun=_rerun,
        )

    def hybrid_search(self, query_text, query_embedding,
                      source_filter=None, top_k=5, top_n=20,
                      rrf_k=RRF_K_DEFAULT, dense_threshold=None,
                      fusion='rrf', alpha=0.6,
                      query_variants=None,
                      expand_if_weak: bool = False,
                      rerank: bool = True,
                      _already_expanded: bool = False,
                      facet_rowids: set[int] | None = None,
                      workspace_rowids: set[int] | None = None,
                      local_workspace_ids: tuple[str, ...] | None = None,
                      foreign_floor: float | None = None,
                      oci_context: 'oci_ranker.QueryContext | None' = None,
                      oci_config: 'oci_ranker.OciRankConfig | None' = None):
        """BM25 + dense + (RRF or TM2C2) fusion + optional cross-encoder rerank.

        `fusion`: 'rrf' (rank-based, k=rrf_k) or 'tm2c2' (min-max normalized
        score-based convex combination, weight `alpha` on dense).

        ``query_variants`` lets callers pass ``[(query_text, embedding), ...]``
        for conservative multi-hop decomposition. The original query should be
        first; this method reranks the deduped union against ``query_text``.

        ``rerank=False`` is an explicit per-call cross-encoder bypass for
        retrieval-only workflows such as candidate mining. It overrides the
        process-wide default without changing concurrent production recalls.

        Returns a `SearchResults` (a `list[dict]` subclass) so adaptive
        top-k can attach `expansion_metadata` when the
        `AdaptiveTopKPolicy` fires. One-shot cap: recursive re-runs pass
        `_already_expanded=True` to prevent unbounded ladder climbing
        within a single call.

        Workspace scoping has two distinct, non-overlapping mechanisms:
          * ``workspace_rowids`` — HARD membership filter (explicit isolation:
            ``workspaces='active'`` / ``workspaces='<ws>'``). Intersected into the allowed-rowid
            set exactly like `facet_rowids` / `source_filter`; a foreign row
            CANNOT appear. Fail-closed.
          * ``local_workspace_ids`` (+ ``foreign_floor``) — SOFT ranking prior
            (the ``global`` default posture). NO membership filter: foreign rows
            are admitted if they clear the foreign dense-floor, local rows are
            floor-exempt + score-boosted. Threaded into `_build_results`.
        A caller passes one OR the other, never both: the resolver picks hard
        isolation vs soft boost from the posture.
        """
        # Per-query truncation semantics — see `search()`.
        self._dense_degradation = None
        if self.chunk_count == 0:
            return SearchResults()

        # Source-filter widening: sqlite-vec MATCH and FTS5 don't accept
        # WHERE-clause source predicates, so a small top_n followed by
        # post-filter can miss in-source candidates that cross-source
        # dominators displaced. When source_filter is set, retrieve from
        # the full corpus, post-filter, then trim back to top_n. Mirrors
        # the same fix in `search()`.
        allowed_rowids = self._rowids_for_source(source_filter) if source_filter else None
        if facet_rowids is not None:
            allowed_rowids = facet_rowids if allowed_rowids is None else (allowed_rowids & facet_rowids)
        if workspace_rowids is not None:
            allowed_rowids = workspace_rowids if allowed_rowids is None else (allowed_rowids & workspace_rowids)
        # An empty allowed_rowids (not None, but empty set) means no chunks can
        # match — return early rather than retrieving the full corpus for nothing.
        if allowed_rowids is not None and len(allowed_rowids) == 0:
            return SearchResults()
        candidate_top_n = min(self.chunk_count, max(top_n, RERANK_MAX))
        distinct_target = min(
            self.chunk_count,
            max(top_k, RERANK_MAX if rerank else top_k),
        )
        candidate_ceiling = min(
            self.chunk_count,
            max(
                candidate_top_n * 2,
                distinct_target * _PARENT_DEDUPE_RETRY_FACTOR,
            ),
        )
        if allowed_rowids is not None:
            # Filtering already makes retrieval corpus-deep. Ask for the
            # bounded sibling head once instead of repeating the full scan.
            candidate_top_n = candidate_ceiling
        retrieval_top_n = (
            candidate_top_n
            if allowed_rowids is None
            else self.chunk_count
        )
        fused = []
        variant_rankings = []
        dense_score_by_rowid = {}
        primary_dense_pairs = []
        primary_bm25_pairs = []
        while True:
            (
                candidate_rankings,
                _candidate_shared_rankings,
                candidate_dense_scores,
                candidate_dense_pairs,
                candidate_bm25_pairs,
            ) = self._generate_candidates(
                query_text, query_embedding,
                channel_rowids={'default': allowed_rowids},
                retrieval_top_n=retrieval_top_n,
                top_n=candidate_top_n,
                rrf_k=rrf_k,
                fusion=fusion,
                alpha=alpha,
                query_variants=query_variants,
            )
            candidate_variants = candidate_rankings['default']
            candidate_fused = (
                candidate_variants[0]
                if len(candidate_variants) == 1
                else self._rrf_fuse(candidate_variants, k=rrf_k)
            )
            if fused and not candidate_fused:
                break
            variant_rankings = candidate_variants
            fused = candidate_fused
            dense_score_by_rowid = candidate_dense_scores
            primary_dense_pairs = candidate_dense_pairs
            primary_bm25_pairs = candidate_bm25_pairs
            if (
                not fused
                or len(
                    self._dedupe_ranked_rowids(
                        fused,
                        limit=distinct_target,
                    )
                ) >= distinct_target
                or candidate_top_n >= candidate_ceiling
            ):
                break
            candidate_top_n = candidate_ceiling
            if allowed_rowids is None:
                retrieval_top_n = candidate_top_n

        if not variant_rankings:
            return self._maybe_adaptive_expand(
                SearchResults(),
                kind="hybrid",
                query_text=query_text,
                query_embedding=query_embedding,
                source_filter=source_filter,
                original_top_k=top_k,
                already_expanded=_already_expanded,
                expand_if_weak=expand_if_weak,
                facet_rowids=facet_rowids,
                workspace_rowids=workspace_rowids,
                local_workspace_ids=local_workspace_ids,
                foreign_floor=foreign_floor,
                hybrid_kwargs={
                    'top_n': top_n,
                    'rrf_k': rrf_k,
                    'dense_threshold': dense_threshold,
                    'fusion': fusion,
                    'alpha': alpha,
                    'query_variants': query_variants,
                    'rerank': rerank,
                    'oci_context': oci_context,
                    'oci_config': oci_config,
                },
            )

        if not fused:
            return self._maybe_adaptive_expand(
                SearchResults(),
                kind="hybrid",
                query_text=query_text,
                query_embedding=query_embedding,
                source_filter=source_filter,
                original_top_k=top_k,
                already_expanded=_already_expanded,
                expand_if_weak=expand_if_weak,
                facet_rowids=facet_rowids,
                workspace_rowids=workspace_rowids,
                local_workspace_ids=local_workspace_ids,
                foreign_floor=foreign_floor,
                hybrid_kwargs={
                    'top_n': top_n,
                    'rrf_k': rrf_k,
                    'dense_threshold': dense_threshold,
                    'fusion': fusion,
                    'alpha': alpha,
                    'query_variants': query_variants,
                    'rerank': rerank,
                    'oci_context': oci_context,
                    'oci_config': oci_config,
                },
            )

        routed = self._apply_paraphrase_router(
            primary_bm25_pairs=primary_bm25_pairs,
            primary_dense_pairs=primary_dense_pairs,
            allowed_rowids=allowed_rowids,
            dense_score_by_rowid=dense_score_by_rowid,
            top_k=top_k,
            dense_threshold=dense_threshold,
            local_workspace_ids=local_workspace_ids,
            foreign_floor=foreign_floor,
            oci_context=oci_context,
            oci_config=oci_config,
        )
        if routed is not None:
            return self._maybe_adaptive_expand(
                SearchResults(routed),
                kind="hybrid",
                query_text=query_text,
                query_embedding=query_embedding,
                source_filter=source_filter,
                original_top_k=top_k,
                already_expanded=_already_expanded,
                expand_if_weak=expand_if_weak,
                facet_rowids=facet_rowids,
                workspace_rowids=workspace_rowids,
                local_workspace_ids=local_workspace_ids,
                foreign_floor=foreign_floor,
                hybrid_kwargs={
                    'top_n': top_n,
                    'rrf_k': rrf_k,
                    'dense_threshold': dense_threshold,
                    'fusion': fusion,
                    'alpha': alpha,
                    'query_variants': query_variants,
                    'rerank': rerank,
                    'oci_context': oci_context,
                    'oci_config': oci_config,
                },
            )

        reranked = (
            self._apply_rerank_path(
                query_text=query_text,
                fused=fused,
                dense_score_by_rowid=dense_score_by_rowid,
                top_k=top_k,
                dense_threshold=dense_threshold,
                local_workspace_ids=local_workspace_ids,
                foreign_floor=foreign_floor,
                oci_context=oci_context,
                oci_config=oci_config,
            )
            if rerank
            else None
        )
        if reranked is not None:
            return self._maybe_adaptive_expand(
                SearchResults(reranked),
                kind="hybrid",
                query_text=query_text,
                query_embedding=query_embedding,
                source_filter=source_filter,
                original_top_k=top_k,
                already_expanded=_already_expanded,
                expand_if_weak=expand_if_weak,
                facet_rowids=facet_rowids,
                workspace_rowids=workspace_rowids,
                local_workspace_ids=local_workspace_ids,
                foreign_floor=foreign_floor,
                hybrid_kwargs={
                    'top_n': top_n,
                    'rrf_k': rrf_k,
                    'dense_threshold': dense_threshold,
                    'fusion': fusion,
                    'alpha': alpha,
                    'query_variants': query_variants,
                    'rerank': rerank,
                    'oci_context': oci_context,
                    'oci_config': oci_config,
                },
            )

        t = time.perf_counter()
        built = self._build_results(
            fused,
            dense_score_by_rowid,
            top_k=top_k,
            dense_threshold=dense_threshold,
            oci_context=oci_context,
            oci_config=oci_config,
            oci_limit=min(RERANK_MAX, self._oci_window(top_k)),
            local_workspace_ids=local_workspace_ids,
            foreign_floor=foreign_floor,
        )
        _profile_recall('search_build', (time.perf_counter() - t) * 1000)
        return self._maybe_adaptive_expand(
            SearchResults(built),
            kind="hybrid",
            query_text=query_text,
            query_embedding=query_embedding,
            source_filter=source_filter,
            original_top_k=top_k,
            already_expanded=_already_expanded,
            expand_if_weak=expand_if_weak,
            facet_rowids=facet_rowids,
            workspace_rowids=workspace_rowids,
            local_workspace_ids=local_workspace_ids,
            foreign_floor=foreign_floor,
            hybrid_kwargs={
                'top_n': top_n,
                'rrf_k': rrf_k,
                'dense_threshold': dense_threshold,
                'fusion': fusion,
                'alpha': alpha,
                'query_variants': query_variants,
                'rerank': rerank,
                'oci_context': oci_context,
                'oci_config': oci_config,
            },
        )

    def _paraphrase_route_fires(self, primary_bm25_pairs, primary_dense_pairs) -> bool:
        """Whether this QUERY sits in the paraphrase regime.

        Reads only the primary variant's lane outputs, which `_generate_candidates`
        captures over the whole index before any channel admission. The decision
        is therefore a property of the query, never of a channel, and both search
        paths must reach the same answer for the same query — the fused path
        discarded these pairs entirely, so a federated recall silently lost the
        routing a corpus-only recall still applied.
        """
        return bool(
            envconf.get('DAECORE_PARAPHRASE_ROUTE')
            and primary_bm25_pairs
            and primary_dense_pairs
            and primary_bm25_pairs[0][1] > _PARAPHRASE_BM25_WEAK_THRESHOLD
            and primary_dense_pairs[0][1] > self._paraphrase_dense_min
        )

    def _apply_paraphrase_router(
        self,
        *,
        primary_bm25_pairs,
        primary_dense_pairs,
        allowed_rowids,
        dense_score_by_rowid,
        top_k,
        dense_threshold,
        local_workspace_ids=None,
        foreign_floor=None,
        oci_context=None,
        oci_config=None,
    ):
        """Return dense-only paraphrase results when the router fires."""
        # Adaptive paraphrase router. When BM25 finds nothing strong (top-1
        # FTS5 score weaker than _PARAPHRASE_BM25_WEAK_THRESHOLD — note FTS5
        # bm25 returns negative scores; closer to zero = weaker) but dense
        # does (top-1 cosine over _PARAPHRASE_DENSE_MIN), the query is in the
        # natural-question / paraphrase regime where BM25 contributes
        # vocab-mismatch noise that drags fusion away from the dense-correct
        # chunk. Returning the dense order directly recovers the lift the
        # 2026-05-08 evaluation surfaced (paraphrase hit@20: 0.730 hybrid →
        # 0.841 dense, +11pp on the dominant agent-query failure mode) while
        # leaving every non-paraphrase type on the hybrid path. Fires before
        # the rerank early-exit so weak-dense queries with paraphrase signal
        # can still surface results. Disable via DAECORE_PARAPHRASE_ROUTE=0.
        if not self._paraphrase_route_fires(primary_bm25_pairs, primary_dense_pairs):
            return None
        dense_order = [r for r, _ in primary_dense_pairs]
        dense_order = self._filter_rowids(dense_order, allowed_rowids)
        _profile_recall('search_paraphrase_route')
        t = time.perf_counter()
        built = self._build_results(
            dense_order,
            dense_score_by_rowid,
            top_k=top_k,
            dense_threshold=dense_threshold,
            oci_context=oci_context,
            oci_config=oci_config,
            oci_limit=min(RERANK_MAX, self._oci_window(top_k)),
            local_workspace_ids=local_workspace_ids,
            foreign_floor=foreign_floor,
        )
        _profile_recall('search_build', (time.perf_counter() - t) * 1000)
        return built

    def _apply_rerank_path(
        self,
        *,
        query_text,
        fused,
        dense_score_by_rowid,
        top_k,
        dense_threshold,
        local_workspace_ids=None,
        foreign_floor=None,
        oci_context=None,
        oci_config=None,
    ):
        """Return reranked results unless DAECORE_RERANK_MODE is disabled."""
        # Rerank is default-on (mode 'replace'); set DAECORE_RERANK_MODE=off
        # to fall back to the cheap fused order.
        # Mode 'replace' runs the cross-encoder over a bounded head clamped
        # to the hard RERANK_MAX production ceiling (see _rerank_cap); the
        # tail keeps fused order. `oci_limit` is bound to the same ceiling —
        # mirroring the fused path — so the coordinate ranker conditions
        # exactly the cross-encoder-vetted head and can never promote a
        # relevance-unvetted row above scored evidence.
        # Anything other than 'replace' (incl. unset) keeps the cheap fused
        # order. The weighted-RRF 'merge' mode was removed: paired eval showed
        # it strictly dominated by 'replace' on adversarial paraphrase.
        if envconf.get('DAECORE_RERANK_MODE').lower() != 'replace':
            return None
        # Reranker early-exit. If the top-3 dense scores are all
        # below the early-exit floor, the cross-encoder has nothing
        # strong to work with — running it costs 50-200ms to confirm
        # what `_build_results`'s `dense_threshold` filter would reject
        # anyway. Saves the dominant per-query cost on truly-empty
        # queries that slipped past the vocab preflight. Only applied
        # when rerank is requested; without the cross-encoder there is
        # no expensive op to short-circuit, and the historical empty-
        # result return spuriously dropped weak-dense queries that the
        # K=20 agent-consumption metric would have credited.
        if self._dense_early_exit(fused, dense_score_by_rowid):
            # Skip the cross-encoder but fall through to the fused order (return
            # None, NOT []). Under default-on rerank this runs on every query; a
            # weak-dense query whose top fused candidates came from BM25 has
            # dense_score 0.0 for them, so returning [] would emit EMPTY results
            # even when BM25 found the answer. None = "rerank not worth it here,
            # keep the cheap fusion order" — a latency optimization, never a drop.
            return None
        t = time.perf_counter()
        reranked = self._rerank(query_text, fused, top_k=top_k)
        _profile_recall('search_rerank', (time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        built = self._build_results(
            reranked,
            dense_score_by_rowid,
            top_k=top_k,
            dense_threshold=dense_threshold,
            oci_context=oci_context,
            oci_config=oci_config,
            oci_limit=min(RERANK_MAX, self._oci_window(top_k)),
            local_workspace_ids=local_workspace_ids,
            foreign_floor=foreign_floor,
        )
        _profile_recall('search_build', (time.perf_counter() - t) * 1000)
        return built

    def _rowids_for_source(self, source):
        cached = self._rowids_cache.get(source)
        if cached is not None:
            return cached
        rows = _fetchall_or_degrade(self,
            'SELECT rowid FROM chunks WHERE source = ?', (source,),
        )
        result = {int(r['rowid']) for r in rows}
        self._rowids_cache[source] = result
        return result

    def _rowids_for_workspace(self, workspace_ids) -> set[int]:
        """Rowids for chunks scoped to the given workspaces.

        Memory rows are exempt because workspace selection is a corpus axis.
        In contrast, a corpus row
            with ``workspace_id IS NULL`` cannot prove membership in a strict
            pin and is excluded.

        Cached per sorted workspace_id tuple; invalidated alongside
        `_rowids_cache` in invalidate_caches() and close().
        """
        key = tuple(sorted(workspace_ids))
        cached = self._workspace_rowids_cache.get(key)
        if cached is not None:
            return cached
        if self.conn is None:
            self._workspace_rowids_cache[key] = set()
            return set()
        if key:
            placeholders = ','.join('?' for _ in key)
            sql = (
                f'SELECT rowid FROM chunks WHERE workspace_id IN ({placeholders})'
                ' OR memory_id IS NOT NULL'
            )
            params = list(key)
        else:
            sql = "SELECT rowid FROM chunks WHERE memory_id IS NOT NULL"
            params = []
        rows = _fetchall_or_degrade(self, sql, params)
        result = {int(r['rowid']) for r in rows}
        self._workspace_rowids_cache[key] = result
        return result

    def _rowids_for_facets(
        self,
        content_types,
        *,
        corpus_state=None,
    ) -> set[int]:
        """Return current corpus rowids, optionally narrowed by facet/state."""

        cache_key = ('corpus', tuple(content_types or ()), corpus_state)
        cached = self._facet_rowids_cache.get(cache_key)
        if cached is not None:
            return cached
        if self.conn is None:
            self._facet_rowids_cache[cache_key] = set()
            return set()
        conditions: list[str] = [
            'memory_id IS NULL',
            'served_to IS NULL',
            'invalid_at IS NULL',
        ]
        params: list = []
        if content_types:
            placeholders = ','.join('?' for _ in content_types)
            conditions.append(
                'EXISTS (SELECT 1 FROM json_each(chunks.content_types) AS ct '
                f'WHERE ct.value IN ({placeholders}))'
            )
            params.extend(content_types)
        if corpus_state is not None:
            conditions.append('corpus_state = ?')
            params.append(corpus_state)
        sql = 'SELECT rowid FROM chunks WHERE ' + ' AND '.join(conditions)
        rows = _fetchall_or_degrade(self, sql, params)
        result = {int(r['rowid']) for r in rows}
        self._facet_rowids_cache[cache_key] = result
        return result

    def _rowids_for_memory(
        self,
        *,
        include_candidates: bool = True,
        include_dormant: bool = False,
    ) -> set[int]:
        """Return current memory projection rowids for one attention posture."""

        cache_key = (
            'memory',
            bool(include_candidates),
            bool(include_dormant),
        )
        cached = self._facet_rowids_cache.get(cache_key)
        if cached is not None:
            return cached
        if self.conn is None:
            return set()
        attentions = ['established']
        if include_candidates:
            attentions.append('candidate')
        if include_dormant:
            attentions.append('dormant')
        placeholders = ','.join('?' for _ in attentions)
        rows = _fetchall_or_degrade(
            self,
            "SELECT rowid FROM chunks WHERE memory_id IS NOT NULL "
            "AND invalid_at IS NULL AND served_to IS NULL AND "
            f"attention IN ({placeholders})",
            attentions,
        )
        result = {int(row['rowid']) for row in rows}
        self._facet_rowids_cache[cache_key] = result
        return result

    # ------------------------------------------------------------------
    # Adaptive top-k (Fibonacci ladder)
    # ------------------------------------------------------------------

    def _known_zones(self) -> frozenset[str]:
        """Dynamically discover the set of zone tokens in the live index.

        Returns the distinct `source` values from the `chunks` table.
        These are the zone-equivalent tokens for canonical-corpus
        retrieval (one row per [[sources]] entry in daecore.toml). The
        adaptive policy uses this set to evaluate the
        `insufficient_zone_coverage` trigger against the user's query.

        Falls back to an empty set on any SQLite error so the trigger
        becomes inert rather than failing the search.
        """
        cached = getattr(self, "_known_zones_cache", None)
        if cached is not None:
            return cached
        if self.conn is None:
            self._known_zones_cache = frozenset()
            return self._known_zones_cache
        try:
            rows = self.conn.execute(
                'SELECT DISTINCT source FROM chunks WHERE source IS NOT NULL'
            ).fetchall()
            self._known_zones_cache = frozenset(
                str(r['source']).lower() for r in rows if r and r['source']
            )
        except DB_ERRORS + (AttributeError, TypeError):
            # AttributeError / TypeError: callers (or unit tests) may
            # plug a non-DB-API object into `self.conn`. The zone
            # vocabulary trigger is the only adaptive feature that
            # depends on this query; failing inert keeps existing
            # retrieval paths working unchanged.
            self._known_zones_cache = frozenset()
        return self._known_zones_cache

    def _maybe_adaptive_expand(
        self,
        results: 'SearchResults',
        *,
        kind: str,
        query_text: str,
        query_embedding,
        source_filter,
        original_top_k: int,
        already_expanded: bool,
        expand_if_weak: bool,
        threshold: float | None = None,
        hybrid_kwargs: dict | None = None,
        facet_rowids: set[int] | None = None,
        workspace_rowids: set[int] | None = None,
        local_workspace_ids: tuple[str, ...] | None = None,
        foreign_floor: float | None = None,
    ) -> 'SearchResults':
        """Evaluate `AdaptiveTopKPolicy` and re-run with an expanded top_k.

        Single-hop only: if the policy fires, the underlying search is
        re-invoked exactly once with the next Fibonacci-ladder value;
        the recursive call sets `_already_expanded=True` so a second
        hop is impossible.

        Results from the expanded call replace the original; the
        returned `SearchResults` carries `expansion_metadata` describing
        which triggers fired and the original / expanded `top_k`
        values. When the policy does not fire (or env opt-out is set,
        or this call is already the expanded one) the results pass
        through with `expansion_metadata=None`.
        """
        if already_expanded:
            return results
        policy = _ADAPTIVE_TOPK_POLICY
        if not policy.enabled():
            return results
        known = self._known_zones()
        decision = policy.next_top_k(
            current_top_k=int(original_top_k),
            results=list(results),
            query=query_text or "",
            expand_if_weak=expand_if_weak,
            known_zones=known,
        )
        if not decision.expanded:
            return results
        if decision.top_k <= int(original_top_k):
            # Ladder cap reached — emitting the metadata without re-running
            # keeps callers honest about the policy state.
            results.expansion_metadata = _build_expansion_metadata(
                triggers=decision.triggers,
                original_top_k=original_top_k,
                expanded_top_k=decision.top_k,
            )
            return results
        metadata = _build_expansion_metadata(
            triggers=decision.triggers,
            original_top_k=original_top_k,
            expanded_top_k=decision.top_k,
        )
        if kind == "search":
            expanded = self.search(
                query_embedding,
                source_filter=source_filter,
                threshold=threshold if threshold is not None else 0.35,
                max_results=decision.top_k,
                query_text=query_text,
                expand_if_weak=False,  # one-shot: don't re-trigger explicit override
                _already_expanded=True,
            )
        else:
            kwargs = dict(hybrid_kwargs or {})
            # An explicit candidate-row restriction must survive expansion
            # exactly like the source filter does, or the wider re-run can
            # return rows outside the facet router's admitted set.
            expanded = self.hybrid_search(
                query_text,
                query_embedding,
                source_filter=source_filter,
                top_k=decision.top_k,
                expand_if_weak=False,
                _already_expanded=True,
                facet_rowids=facet_rowids,
                workspace_rowids=workspace_rowids,
                local_workspace_ids=local_workspace_ids,
                foreign_floor=foreign_floor,
                **kwargs,
            )
        if not isinstance(expanded, SearchResults):
            expanded = SearchResults(expanded)
        expanded.expansion_metadata = metadata
        return expanded


_FTS_MAX_TERMS = 32  # cap to keep the FTS5 query bounded (DoS guard).


def _clean_query_fragment(text: str) -> str:
    cleaned = ' '.join(text.strip().split())
    cleaned = cleaned.strip(' \t\r\n?.!,;:')
    if not cleaned:
        return ''
    return cleaned[0].upper() + cleaned[1:]


def _query_variant_key(text: str) -> str:
    return _clean_query_fragment(text).lower()


def _append_unique_variant(out: list[str], seen: set[str], text: str) -> None:
    cleaned = _clean_query_fragment(text)
    if not cleaned:
        return
    key = _query_variant_key(cleaned)
    if key in seen:
        return
    out.append(cleaned)
    seen.add(key)


def query_variants(query_text: str, max_variants: int = _QUERY_VARIANT_MAX) -> list[str]:
    """Return the original query plus conservative multi-hop subqueries.

    This is intentionally heuristic, not a semantic parser. It only splits on
    clear question boundaries (`?`, `;`) or an `and <WH-word>` boundary when
    the fragment already contains multiple WH anchors. Plain conjoined nouns
    ("retries and idempotency") stay intact to avoid broad over-splitting.
    """
    original = ' '.join((query_text or '').strip().split())
    if not original:
        return []

    max_variants = max(1, int(max_variants))
    variants = [original]
    seen = {_query_variant_key(original)}

    import re as _re
    wh_re = _re.compile(r'\b(?:' + '|'.join(_WH_WORDS) + r')\b', _re.I)

    fragments = [
        _clean_query_fragment(part)
        for part in _re.split(r'[?;]+', original)
        if _clean_query_fragment(part)
    ]
    if len(fragments) <= 1:
        fragments = [_clean_query_fragment(original)]

    for fragment in fragments:
        if len(variants) >= max_variants:
            break
        if len(wh_re.findall(fragment)) < 2:
            if len(fragments) > 1:
                _append_unique_variant(variants, seen, fragment)
            continue
        for part in _re.split(
            r'\s+\band\s+(?=(?:' + '|'.join(_WH_WORDS) + r')\b)',
            fragment,
            flags=_re.I,
        ):
            if len(variants) >= max_variants:
                break
            _append_unique_variant(variants, seen, part)

    return variants[:max_variants]


def _normalize_query_variant_pairs(
    query_text,
    query_embedding,
    variants,
):
    if variants is None:
        variants = [(query_text, query_embedding)]

    out = []
    seen: set[str] = set()
    for text, embedding in variants:
        cleaned = ' '.join((text or '').strip().split())
        if not cleaned:
            continue
        key = _query_variant_key(cleaned)
        if key in seen:
            continue
        out.append((cleaned, embedding))
        seen.add(key)
    if not out:
        out.append((query_text, query_embedding))
    return out[:_QUERY_VARIANT_MAX]


def _fts_query(text: str) -> str:
    """Sanitize a free-text query for FTS5 MATCH.

    A naïve "strip non-word, concatenate" pass makes `ADR-007` look like
    `adr007` to FTS5 — and FTS5's tokenizer indexes `ADR` / `007` as
    separate tokens, so the rewritten query never matches. Split on
    non-word boundaries and keeps each fragment as a separate OR term.

    FTS5 has special syntax (AND/OR/NEAR/quotes/punctuation). Tokenize
    on whitespace AND non-word boundaries, keep parts of length ≥ 2,
    OR-join the result. Empty input returns a no-op match-nothing query.
    """
    import re as _re
    safe: list[str] = []
    for ws_tok in _re.split(r'\s+', text.strip()):
        for sub in _re.split(r'[^\w]+', ws_tok):
            if sub and len(sub) >= 2:
                # Quote every token so prose words that are also FTS5
                # operators (AND, OR, NOT, NEAR) remain literal terms.
                safe.append(f'"{sub}"')
    if not safe:
        return '""'
    if len(safe) > _FTS_MAX_TERMS:
        safe = safe[:_FTS_MAX_TERMS]
    return ' OR '.join(safe)
