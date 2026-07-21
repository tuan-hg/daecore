"""
Daecore searcher — hybrid retrieval over SQLite (sqlite-vec + FTS5).

Two search modes:
  * `search(query_embedding, ...)`  — dense cosine via sqlite-vec, threshold filter,
    legacy compatibility for `recall_risks` / `recall_decisions`.
  * `hybrid_search(query_text, query_embedding, ...)` — FTS5 BM25 + sqlite-vec
    dense + RRF fusion + optional cross-encoder rerank.

Result shape (preserved across the JSON→SQLite migration):
    {text, source, date, type, title, source_path, section_path, score}

`text` aliases `chunks.content` so existing eval/server callers don't have
to change.
"""
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import sqlite_vec

from daecore import envconf, storage
from daecore.observability import profile_io as _profile_io
from daecore.retrieval import oci_ranker
from daecore.retrieval.adaptive_topk import AdaptiveTopKPolicy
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
    print(line, file=sys.stderr)

RRF_K_DEFAULT = 60  # Cormack 2009 — do not tune down without evidence.

# Corpus lifecycle states excluded by default on facet recall (recall-leaning:
# NULL/unstamped chunks stay in). Explicit lifecycle= filters override.
_TERMINAL_LIFECYCLE_STATES = ('superseded', 'refuted', 'deprecated', 'archived')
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


_QUERY_VARIANT_MAX = 4
_SQLITE_VEC_KNN_LIMIT = 4096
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


def _fetchall_or_degrade(searcher, sql: str, params=()):
    """Execute a chunks-table read, containing a schema-shape fault — a column
    the reader SELECTs that a partial or older index lacks — as an EMPTY result
    plus a loud notice, rather than letting the `OperationalError` take recall
    down (canon C4: reconcilable drift never raises-and-stays-down). Only 'no
    such column' faults are contained; those are always a schema-shape
    mismatch, never a logic bug — a real query typo on a HEALTHY index surfaces
    as an empty result the healthy-path tests catch. Any other OperationalError
    propagates.

    Gated on the error SIGNATURE, never on the drift verdict: a current-version
    index missing a column reads healthy to the classifier (see the
    partial-schema branch) yet still faults here, so a drift-gated catch would
    miss exactly that case. Module-level so duck-typed scoping callers
    (`_rowids_for_workspace` et al., whose only `self` surface is `conn` + the
    caches) are covered by construction."""
    try:
        return searcher.conn.execute(sql, params).fetchall()
    except DB_OPERATIONAL_ERRORS as e:
        if 'no such column' not in str(e).lower():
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
        self._reranker_init_attempted = False
        self._reranker_failed_at: float | None = None
        self._drift: storage.DriftReport | None = None
        self._announce_drift = announce_drift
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

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _load(self):
        self._drift = None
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
        self._drift = report
        if report.degraded and self._announce_drift:
            # Loud like the reranker fallback — a degrade must never be silent.
            print(f"daecore: index degraded — {report.message}", file=sys.stderr)

    def reload(self):
        """Re-open after an out-of-process reindex."""
        self.close()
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
        rows = _fetchall_or_degrade(self,
            'SELECT rowid, id, source, source_path, section_path, content, '
            'date, type, title, content_type, lifecycle_state, authority, '
            'facet_confidence, action_vector, corpus_date FROM chunks ORDER BY rowid'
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
                'lifecycle_state': r['lifecycle_state'],
                'authority': r['authority'],
                'facet_confidence': r['facet_confidence'],
                'action_vector': r['action_vector'],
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
            self._reranker_failed_at = None
        except Exception as e:
            # Log once instead of swallowing silently. Without the log,
            # a failed reranker init is invisible — fusion-only recall
            # measurably degrades but the failure mode is subtle.
            import sys as _sys
            print(
                f"daecore: reranker init failed ({type(e).__name__}: {e}); "
                f"falling back to fusion-only retrieval (will retry in "
                f"{int(self._RERANKER_RETRY_SECONDS)}s)",
                file=_sys.stderr,
            )
            self._reranker = None
            self._reranker_failed_at = _time.monotonic()

    # ------------------------------------------------------------------
    # Retrieval primitives — return ordered lists of chunk rowids
    # ------------------------------------------------------------------

    def _dense_retrieve(self, query_embedding, top_n):
        """Returns [(rowid, similarity), ...] sorted by descending similarity."""
        if self.conn is None or top_n <= 0:
            return []
        if self._drift is not None and not self._drift.dense_usable:
            return []  # dense suppressed by a drift verdict (wrong-shape/mismatched vectors)
        top_n = min(int(top_n), _SQLITE_VEC_KNN_LIMIT)
        blob = sqlite_vec.serialize_float32(list(query_embedding))
        rows = self.conn.execute(
            'SELECT rowid, distance FROM vec_chunks '
            'WHERE embedding MATCH ? AND k = ? AND distance < 3.4028235e38 '
            'ORDER BY distance',
            (blob, top_n),
        ).fetchall()
        # sqlite-vec emits NULL cosine distance for a zero vector and accepts
        # only range constraints on the KNN distance column. The finite
        # float32 upper bound excludes NULL/NaN without imposing a zero lower
        # bound that could discard a near-identical hit rounded just negative.
        # The Python check remains defensive for extension-version drift.
        # Cosine distance is mathematically in [0, 2], but float32 arithmetic
        # can round an exact or near-exact match just below zero. Preserve that
        # best hit and clamp only the reported similarity to its valid range.
        return [
            (int(r['rowid']), max(-1.0, min(1.0, 1.0 - float(r['distance']))))
            for r in rows
            if r['distance'] is not None
        ]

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

    def _rerank(self, query_text, candidate_rowids, top_k=None):
        # Honor DAECORE_DISABLE_RERANKER to skip the rerank step at query
        # time without rebuilding. The rerank model isn't part of the
        # index signature (rerank is purely a reordering of fused
        # candidates), so toggling this is safe across runs.
        if envconf.get('DAECORE_DISABLE_RERANKER'):
            return candidate_rowids
        self._init_reranker()
        if self._reranker is None or not candidate_rowids:
            return candidate_rowids
        # Query-shape gate. The cross-encoder is question-fit; on keyword
        # input it slightly hurts coverage (paired covers_all@10
        # F−E = −3.40pp on n=265). Modes via DAECORE_RERANK_KEYWORD_MODE:
        #   skip  — return fused order unchanged on keyword shape
        #   cap   — apply DAECORE_RERANK_KEYWORD_CAP (default 10) instead
        #           of the question-shape cap (default 20)
        #   off   — disable the gate entirely (legacy behavior)
        # Default is `cap` because skip throws away the rerank lane's
        # +0.24pp keyword MRR@10 lift; tightening the cap preserves the
        # rerank ordering on the highest-confidence candidates while
        # limiting how far the cross-encoder can disrupt fused order.
        keyword_mode = envconf.get('DAECORE_RERANK_KEYWORD_MODE').lower()
        shape = _classify_query_shape(query_text)
        if shape == 'keyword' and keyword_mode == 'skip':
            return candidate_rowids
        # Rerank *score depth* — how many fused candidates the cross-encoder
        # scores. Cost is linear in this count, so score a bounded head and
        # leave the tail in fused order (appended untouched below) instead of
        # dropping it. The depth must EXCEED the caller's cut `top_k`: scoring
        # only `top_k` candidates reorders them but can never promote a
        # rank-(k+1) candidate into the top-k, so hit@k stays tautological with
        # fusion. Question shape scores `_oci_window(top_k)` = max(2*top_k, 50)
        # so the window always exceeds the cut, floored at the evaluated 50.
        # Keyword shape keeps the tight, deliberate keyword cap (the
        # cross-encoder hurts keyword coverage, so limit how far it disrupts
        # fusion). DAECORE_RERANK_CAP > 0 forces a fixed depth (eval / escape
        # hatch); 0 (default) selects the K-relative depth.
        if shape == 'keyword' and keyword_mode == 'cap':
            cap = envconf.get('DAECORE_RERANK_KEYWORD_CAP')
            if not isinstance(cap, int) or cap < 0:
                cap = 0
        else:
            env_cap = envconf.get('DAECORE_RERANK_CAP')
            if isinstance(env_cap, int) and env_cap > 0:
                cap = env_cap
            else:
                cap = self._oci_window(top_k)
        if cap and len(candidate_rowids) > cap:
            head = candidate_rowids[:cap]
            tail = candidate_rowids[cap:]
        else:
            head = list(candidate_rowids)
            tail = []
        rows = self._fetch_rows(head)
        passages = [r['content'] for r in rows]
        # An empty `passages` means `_fetch_rows` filtered everything
        # out (legacy rowids that no longer exist). Skip rerank entirely
        # rather than letting `zip(rowids, [])` truncate to `[]` and
        # silently drop the input.
        if not passages:
            return candidate_rowids
        try:
            scores = list(self._reranker.rerank(query_text, passages))
        except Exception as e:
            import sys as _sys
            print(
                f"daecore: reranker failed mid-rerank ({type(e).__name__}: {e}); "
                f"returning fusion-order candidates",
                file=_sys.stderr,
            )
            return candidate_rowids
        # Defensive: if reranker returned the wrong count, fall back to avoid
        # silently dropping candidates by zip-truncation.
        if len(scores) != len(passages):
            return candidate_rowids
        # _fetch_rows may have filtered some rowids; pair scores with the
        # rowids that actually had content.
        kept_rowids = [int(r['rowid']) for r in rows]
        paired = sorted(
            zip(kept_rowids, scores, strict=True),
            key=lambda x: x[1], reverse=True,
        )
        rerank_order = [i for i, _ in paired]

        # Cross-encoder ranking replaces the fused order for the head it
        # scored. Head candidates whose content _fetch_rows filtered trail the
        # scored order; then the untouched tail (fused order, never dropped) so
        # @k beyond the score depth keeps fusion recall and the result is never
        # silently truncated to the cap.
        ranked = list(rerank_order)
        for rid in head:
            if rid not in kept_rowids:
                ranked.append(rid)
        ranked.extend(tail)
        return ranked

    # ------------------------------------------------------------------
    # Graph 1-hop expansion (experimental, off by default)
    # ------------------------------------------------------------------

    GRAPH_DST_MAX_CHUNKS = 20      # skip destinations with >N chunks (too coarse)
    GRAPH_PER_DST_LIMIT = 2        # cap per-destination chunks (avoid one ADR
                                   # consuming the whole budget)

    def _graph_expand(self, candidate_rowids, max_new=8):
        """Expand candidate pool by 1-hop neighbors via chunk_references.

        Strategy:
          1. From the input rowids, look up their chunk ids.
          2. Find all (dst_source_path, confidence) edges they emit.
          3. For each destination path:
               - Skip if the path has > GRAPH_DST_MAX_CHUNKS chunks
                 (e.g., `lessons.md` is too bullet-level; "see lessons.md"
                 doesn't identify a single lesson).
               - Pull at most GRAPH_PER_DST_LIMIT new chunks (cap so one
                 ADR's many sections don't consume the full budget).
          4. Order destinations by descending edge confidence.
          5. Cap total additions to `max_new`.

        Returns the original list with up to `max_new` new rowids appended.
        Original rowids preserved in order — the reranker re-sorts the
        full union later.
        """
        if self.conn is None or not candidate_rowids or max_new <= 0:
            return candidate_rowids

        existing = set(int(r) for r in candidate_rowids)
        placeholders = ','.join('?' * len(existing))
        rows = self.conn.execute(
            f"SELECT rowid, id FROM chunks WHERE rowid IN ({placeholders})",
            tuple(existing),
        ).fetchall()
        chunk_ids = [r['id'] for r in rows]
        if not chunk_ids:
            return candidate_rowids

        cid_placeholders = ','.join('?' * len(chunk_ids))
        edge_rows = self.conn.execute(
            f"SELECT dst_source_path, MAX(confidence) AS conf "
            f"FROM chunk_references "
            f"WHERE src_chunk_id IN ({cid_placeholders}) "
            f"GROUP BY dst_source_path",
            tuple(chunk_ids),
        ).fetchall()
        if not edge_rows:
            return candidate_rowids

        edges = sorted(edge_rows, key=lambda r: -r['conf'])
        dst_paths = [er['dst_source_path'] for er in edges]

        # Batch the per-destination count + rowid lookups into two
        # bounded queries to remove the N+1 pattern. SQLite caps `IN`
        # parameters at SQLITE_MAX_VARIABLE_NUMBER; the edge fan-out is
        # already capped by chunk_references row count + the configured
        # per-query candidate ceiling, so a single IN-clause is safe.
        dst_placeholders = ','.join('?' * len(dst_paths))
        count_rows = _fetchall_or_degrade(self,
            f"SELECT source_path, COUNT(*) AS n FROM chunks "
            f"WHERE source_path IN ({dst_placeholders}) GROUP BY source_path",
            tuple(dst_paths),
        )
        n_by_path = {row['source_path']: int(row['n']) for row in count_rows}

        eligible_paths = [
            p for p in dst_paths
            if 0 < n_by_path.get(p, 0) <= self.GRAPH_DST_MAX_CHUNKS
        ]
        rowids_by_path: dict[str, list[int]] = {p: [] for p in eligible_paths}
        if eligible_paths:
            elig_placeholders = ','.join('?' * len(eligible_paths))
            row_rows = _fetchall_or_degrade(self,
                f"SELECT rowid, source_path FROM chunks "
                f"WHERE source_path IN ({elig_placeholders}) ORDER BY rowid",
                tuple(eligible_paths),
            )
            for r in row_rows:
                rowids_by_path[r['source_path']].append(int(r['rowid']))

        new_rowids: list[int] = []
        for dst_path in dst_paths:  # preserve edge-confidence order
            if len(new_rowids) >= max_new:
                break
            if dst_path not in rowids_by_path:
                continue
            per_dst_added = 0
            for rid in rowids_by_path[dst_path]:
                if per_dst_added >= self.GRAPH_PER_DST_LIMIT:
                    break
                if rid in existing or rid in new_rowids:
                    continue
                new_rowids.append(rid)
                per_dst_added += 1
                if len(new_rowids) >= max_new:
                    break

        return list(candidate_rowids) + new_rowids

    # ------------------------------------------------------------------
    # Result formatting
    # ------------------------------------------------------------------

    def _chunks_has_workspace_id(self) -> bool:
        """Whether the `chunks` table carries the `workspace_id` column.

        Added in the 13.1 ALTER. A pre-13.1 in-place index lacks it; SELECTing
        the absent column raises (the `_row_get` try/except only saves an
        already-fetched row, not the SELECT itself), so the column is included
        in `_fetch_rows` only when present. Cached like `_chunks_has_mc`.
        """
        has_ws = getattr(self, '_chunks_has_ws', None)
        if has_ws is None:
            try:
                cols = {r[1] for r in self.conn.execute('PRAGMA table_info(chunks)')}
                has_ws = 'workspace_id' in cols
            except Exception:
                has_ws = False
            self._chunks_has_ws = has_ws
        return has_ws

    def _fetch_rows(self, rowids):
        """Fetch chunk rows in the requested order. Preserves rowid order."""
        if not rowids or self.conn is None:
            return []
        placeholders = ','.join('?' * len(rowids))
        ws_col = ', workspace_id' if self._chunks_has_workspace_id() else ''
        rows = _fetchall_or_degrade(self,
            f'SELECT rowid, id, source, source_path, section_path, content, '
            f'date, type, title, metadata, content_type, content_types, lifecycle_state, '
            f'authority, facet_confidence, action_vector, facet_posteriors, '
            f'memory_class, memory_id, zone, valid_at, invalid_at, corpus_date'
            f'{ws_col} '
            f'FROM chunks WHERE rowid IN ({placeholders})',
            tuple(int(r) for r in rowids),
        )
        by_rowid = {int(r['rowid']): r for r in rows}
        return [by_rowid[int(r)] for r in rowids if int(r) in by_rowid]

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
        from daecore.storage import decode_content_types, decode_posteriors
        return {
            'chunk_id': row['id'],         # exposes chunk id for UI graph join
            'text': row['content'],
            'content': row['content'],
            'source': row['source'],
            'source_path': row['source_path'],
            'section_path': row['section_path'],
            'date': row['date'],
            'type': row['type'],
            'title': row['title'],
            'content_type': self._row_get(row, 'content_type'),
            'content_types': decode_content_types(self._row_get(row, 'content_types')),
            'lifecycle_state': self._row_get(row, 'lifecycle_state'),
            'authority': self._row_get(row, 'authority'),
            'epistemic_class': self._resolve_epistemic_class(row),
            'facet_confidence': self._row_get(row, 'facet_confidence'),
            'action_vector': self._row_get(row, 'action_vector'),
            'facet_posteriors': decode_posteriors(self._row_get(row, 'facet_posteriors')),
            'memory_class': self._row_get(row, 'memory_class') or 'corpus',
            'memory_id': self._row_get(row, 'memory_id'),
            'workspace_id': self._row_get(row, 'workspace_id'),
            'zone': self._row_get(row, 'zone'),
            'valid_at': self._row_get(row, 'valid_at'),
            'invalid_at': self._row_get(row, 'invalid_at'),
            'corpus_date': self._row_get(row, 'corpus_date'),
            'score': round(float(score), 4) if score is not None else None,
        }

    def _resolve_epistemic_class(self, row):
        """The provenance epistemic tier for one row. Memory-class rows persist
        the fine-grained class inside the `metadata` JSON at projection; corpus
        rows carry none and derive it from `authority` via the single bridge
        (None/canonical -> canonical, else -> imported). Unstamped memory (no
        stored class, no authority) stays null."""
        import json

        from daecore.memory.coordinates import epistemic_class_for_authority
        meta = self._row_get(row, 'metadata')
        if meta:
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except (ValueError, TypeError):
                    meta = None
            if isinstance(meta, dict):
                stored = meta.get('epistemic_class')
                if stored:
                    return stored
        authority = self._row_get(row, 'authority')
        if authority:
            return epistemic_class_for_authority(authority)
        memory_class = self._row_get(row, 'memory_class') or 'corpus'
        return epistemic_class_for_authority(None) if memory_class == 'corpus' else None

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
        would collide with the narrow-pool ``_search_source`` tool names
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
        """Working-window depth shared by rerank scoring and OCI promotion:
        always wider than the caller's cut `top_k` so the cross-encoder and the
        coordinate ranker can lift a candidate into the visible window, floored
        at 50 (the evaluated operating point). `top_k` None (direct _rerank
        callers) falls back to the floor."""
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
          * 'null'    — corpus workspace_id is NULL (legacy / single-repo):
                        admitted, floor-exempt, but not boosted.
          * 'foreign' — any other workspace_id; must clear the foreign floor.

        Old indexes without ``memory_class`` contain corpus only, so a missing
        value safely follows the corpus path. Current written/imported/derived
        rows return ``global_memory`` before workspace_id is inspected.
        """
        memory_class = self._row_get(row, 'memory_class')
        if memory_class is not None and memory_class != 'corpus':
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
        rows_by_id = {int(r['rowid']): r for r in self._fetch_rows(list(rowids))}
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
            if klass == 'foreign' and resolved_floor is not None:
                score = dense_score_by_rowid.get(rid)
                # Foreign rows MUST clear the dense floor to be admitted. A
                # foreign BM25-only hit (no dense score) cannot clear it and is
                # dropped — the floor is a dense-relevance gate, and an
                # unmeasured foreign row gets no benefit of the doubt.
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
        for index, row in enumerate(rows):
            score = dense_score_by_rowid.get(int(row['rowid']))
            if _cut(row, score):
                continue
            result = self._to_result(row, score=score)
            if oci_layers is not None:
                result['oci'] = oci_layers[index]
            results.append(result)
            if len(results) >= top_k:
                return results
        # Tail beyond the OCI window: incoming (fused) order, no coordinate
        # promotion. Only fetched when the ranked head underfills top_k after
        # the dense-threshold filter (oci_limit >= 2*top_k makes this rare).
        for row in self._fetch_rows(tail_ids):
            score = dense_score_by_rowid.get(int(row['rowid']))
            if _cut(row, score):
                continue
            results.append(self._to_result(row, score=score))
            if len(results) >= top_k:
                break
        return results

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
        if self.chunk_count == 0:
            return SearchResults()

        # Pre-compute the allowed rowid set so the post-filter is a
        # cheap membership check instead of a per-row source compare.
        allowed_rowids = (
            self._rowids_for_source(source_filter) if source_filter else None
        )

        # Pool sizing:
        #   - No source filter: oversample 5x or 50, whichever larger.
        #   - With source filter: pool = full corpus to avoid missing
        #     in-source matches that other sources displaced from a
        #     too-small window.
        if allowed_rowids is None:
            pool_size = max(max_results * 5, 50)
        else:
            pool_size = self.chunk_count
        pool = self._dense_retrieve(query_embedding, top_n=pool_size)
        if not pool:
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

        kept_rowids = []
        scores_by_rowid = {}
        for rowid, sim in pool:
            if sim < threshold:
                continue
            if allowed_rowids is not None and rowid not in allowed_rowids:
                continue
            kept_rowids.append(rowid)
            scores_by_rowid[rowid] = sim
            if len(kept_rowids) >= max_results:
                # Enough survivors were found; no need to keep
                # walking the pool.
                break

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
        results = [self._to_result(r, score=scores_by_rowid[int(r['rowid'])]) for r in rows]
        results.sort(key=lambda r: r['score'], reverse=True)
        return self._maybe_adaptive_expand(
            SearchResults(results[:max_results]),
            kind="search",
            query_text=query_text,
            query_embedding=query_embedding,
            source_filter=source_filter,
            original_top_k=max_results,
            already_expanded=_already_expanded,
            expand_if_weak=expand_if_weak,
            threshold=threshold,
        )

    def hybrid_search(self, query_text, query_embedding,
                      source_filter=None, top_k=5, top_n=20,
                      rrf_k=RRF_K_DEFAULT, dense_threshold=None,
                      fusion='rrf', alpha=0.6,
                      graph_expand_max=0,
                      query_variants=None,
                      expand_if_weak: bool = False,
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

        ``graph_expand_max`` (experimental — off by default)

        1-hop expansion via `chunk_references`. Internal eval has shown
        small *negative* deltas on both clean and adversarial golden
        sets, so the path is plumbed but not enabled by default. Tables
        and code are retained for future graph-aware features (e.g.,
        diversity reranking); should not be re-enabled without a fresh
        eval that beats the configured baseline on your corpus.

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
        retrieval_top_n = top_n if allowed_rowids is None else max(top_n, self.chunk_count)

        variants = _normalize_query_variant_pairs(
            query_text,
            query_embedding,
            query_variants,
        )

        variant_rankings: list[list[int]] = []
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

            dense_pairs = self._filter_pairs_by_allowed(dense_pairs, allowed_rowids)
            bm25_pairs = self._filter_pairs_by_allowed(bm25_pairs, allowed_rowids)
            if allowed_rowids is not None:
                dense_pairs = dense_pairs[:top_n]
                bm25_pairs = bm25_pairs[:top_n]

            t = time.perf_counter()
            if fusion == 'tm2c2':
                variant_fused = self._tm2c2_fuse(dense_pairs, bm25_pairs, alpha=alpha)
            else:
                dense_hits = [r for r, _ in dense_pairs]
                bm25_hits = [r for r, _ in bm25_pairs]
                variant_fused = self._rrf_fuse([bm25_hits, dense_hits], k=rrf_k)
            fusion_dt += (time.perf_counter() - t) * 1000
            if variant_fused:
                variant_rankings.append(variant_fused)

        _profile_recall('search_dense', dense_dt)
        _profile_recall('search_bm25', bm25_dt)
        _profile_recall('search_fusion', fusion_dt)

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
                    'graph_expand_max': graph_expand_max,
                    'query_variants': query_variants,
                    'oci_context': oci_context,
                    'oci_config': oci_config,
                },
            )

        fused = (
            variant_rankings[0]
            if len(variant_rankings) == 1
            else self._rrf_fuse(variant_rankings, k=rrf_k)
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
                    'graph_expand_max': graph_expand_max,
                    'query_variants': query_variants,
                    'oci_context': oci_context,
                    'oci_config': oci_config,
                },
            )

        if graph_expand_max > 0:
            fused = self._graph_expand(fused, max_new=graph_expand_max)
            fused = self._filter_rowids(fused, allowed_rowids)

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
                    'graph_expand_max': graph_expand_max,
                    'query_variants': query_variants,
                    'oci_context': oci_context,
                    'oci_config': oci_config,
                },
            )

        reranked = self._apply_rerank_path(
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
                    'graph_expand_max': graph_expand_max,
                    'query_variants': query_variants,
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
            oci_limit=self._oci_window(top_k),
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
                'graph_expand_max': graph_expand_max,
                'query_variants': query_variants,
                'oci_context': oci_context,
                'oci_config': oci_config,
            },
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
        if not (
            bool(envconf.get('DAECORE_PARAPHRASE_ROUTE'))
            and primary_bm25_pairs
            and primary_dense_pairs
            and primary_bm25_pairs[0][1] > _PARAPHRASE_BM25_WEAK_THRESHOLD
            and primary_dense_pairs[0][1] > self._paraphrase_dense_min
        ):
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
            oci_limit=self._oci_window(top_k),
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
        # Mode 'replace' runs the cross-encoder over a score-depth window WIDER
        # than the cut (see _rerank) so it can promote a rank-(k+1) candidate
        # into the top-k instead of only reordering the cut — the earlier
        # cap==K design left hit@k tautological with fusion. The reranked head
        # then feeds _build_results with oci_limit = the same window, so the
        # coordinate ranker conditions exactly the cross-encoder-vetted head.
        # Anything other than 'replace' (incl. unset) keeps the cheap fused
        # order. The weighted-RRF 'merge' mode was removed: paired eval showed
        # it strictly dominated by 'replace' on adversarial paraphrase.
        rerank_mode = envconf.get('DAECORE_RERANK_MODE').lower()
        if rerank_mode != 'replace':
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
        top_dense = sorted(
            (dense_score_by_rowid.get(r, 0.0) for r in fused[:3]),
            reverse=True,
        )
        if top_dense and all(s < self._early_exit_threshold for s in top_dense):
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
            oci_limit=self._oci_window(top_k),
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

        Non-corpus rows are exempt because workspace selection is a corpus axis:

          * `memory_class != 'corpus'` — memory rows (written/imported/derived).
            Memory stays installation-global even when stamped with an origin
            workspace_id, so it is exempted by class. In contrast, a corpus row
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
        # The `memory_class != 'corpus'` exemption only applies when the column
        # exists. An index in-place-migrated to 13.1 (the workspace_id ALTER, no
        # re-embed) predates `memory_class`; such an index also predates memory
        # projection, so it carries no memory rows to exempt — dropping the
        # disjunct is correct, and scoped recall must not crash referencing an
        # absent column (the live rebuild path brings the schema current).
        # Inlined (not a helper method) so the predicate's only `self` surface is
        # `conn` + the two caches — the contract the migration test duck-types.
        has_mc = getattr(self, '_chunks_has_mc', None)
        if has_mc is None:
            try:
                cols = {r[1] for r in self.conn.execute('PRAGMA table_info(chunks)')}
                has_mc = 'memory_class' in cols
            except Exception:
                has_mc = False
            self._chunks_has_mc = has_mc
        mc = " OR memory_class != 'corpus'" if has_mc else ""
        if key:
            placeholders = ','.join('?' for _ in key)
            sql = (
                f'SELECT rowid FROM chunks WHERE workspace_id IN ({placeholders})'
                f"{mc}"
            )
            params = list(key)
        else:
            sql = f"SELECT rowid FROM chunks WHERE 0{mc}"
            params = []
        rows = _fetchall_or_degrade(self, sql, params)
        result = {int(r['rowid']) for r in rows}
        self._workspace_rowids_cache[key] = result
        return result

    def _rowids_for_facets(
        self,
        content_types,
        lifecycle=None,
        authority=None,
        memory_classes=None,
        include_derived=False,
    ) -> set[int]:
        """Return rowids for chunks matching the given facet filters.

        Filters are combined with AND, each applied only when present:
        content_types set-membership, lifecycle_state=?, authority=?,
        memory_class IN (?,..). At least one filter must be given — with none,
        the result is the empty set (a facet tool with no filter is a
        misconfiguration, never "the whole corpus").

        content_types matches by SET-MEMBERSHIP over the stored multi-label
        column: a chunk stamped {rule, design} matches both a rule filter and
        a design filter. The legacy single-label `content_type` column is the
        derived primary and is NOT consulted here.

        When `lifecycle` is not given, a recall-leaning default applies:
        terminal-state chunks (superseded/refuted/deprecated/archived) are
        excluded and unstamped (NULL) chunks are kept — stale guidance must
        not compete with live guidance at rank parity. An explicit
        `lifecycle=` value overrides the default entirely (including asking
        for a terminal state on purpose).

        Results are cached per (content_types_tuple, lifecycle, authority,
        memory_classes_tuple) key. Cache is invalidated alongside
        _rowids_cache in invalidate_caches() and close().
        """
        cache_key = (
            tuple(content_types or ()), lifecycle, authority,
            tuple(memory_classes or ()), include_derived,
        )
        cached = self._facet_rowids_cache.get(cache_key)
        if cached is not None:
            return cached
        no_filter = (
            not content_types
            and lifecycle is None
            and authority is None
            and not memory_classes
        )
        if no_filter or self.conn is None:
            self._facet_rowids_cache[cache_key] = set()
            return set()
        conditions: list[str] = []
        params: list = []
        if content_types:
            placeholders = ','.join('?' for _ in content_types)
            conditions.append(
                'EXISTS (SELECT 1 FROM json_each(chunks.content_types) AS ct '
                f'WHERE ct.value IN ({placeholders}))'
            )
            params.extend(content_types)
        if memory_classes:
            placeholders = ','.join('?' for _ in memory_classes)
            conditions.append(f'memory_class IN ({placeholders})')
            params.extend(memory_classes)
        elif not include_derived:
            # Derived memories are shelf-class: out of the main pool by
            # default (echo-loop defense), admitted only by an explicit class
            # filter or include_derived=True.
            conditions.append("memory_class <> 'derived'")
        if lifecycle is not None:
            conditions.append('lifecycle_state = ?')
            params.append(lifecycle)
        else:
            placeholders = ','.join('?' for _ in _TERMINAL_LIFECYCLE_STATES)
            conditions.append(
                f'(lifecycle_state IS NULL OR lifecycle_state NOT IN ({placeholders}))'
            )
            params.extend(_TERMINAL_LIFECYCLE_STATES)
        if authority is not None:
            if authority == 'canonical':
                # An unstamped (NULL) chunk is treated as canonical by the
                # epistemic bridge (memory.coordinates.epistemic_class_for_authority:
                # None -> canonical), so the default no-roots corpus — where every
                # authority is NULL — must still match a canonical filter.
                conditions.append('(authority = ? OR authority IS NULL)')
                params.append(authority)
            else:
                conditions.append('authority = ?')
                params.append(authority)
        sql = 'SELECT rowid FROM chunks WHERE ' + ' AND '.join(conditions)
        rows = _fetchall_or_degrade(self, sql, params)
        result = {int(r['rowid']) for r in rows}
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
            # The facet restriction (content_type/lifecycle/authority) must
            # survive the expansion exactly like the source filter does, or
            # the wider re-run returns unfiltered and leaks non-facet chunks
            # (e.g. NULL content_type) into a facet tool's results.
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
