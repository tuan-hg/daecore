"""Stage 2 — Infer: proactive retrieval over both durable-memory surfaces.

Retrieves candidate memories from canonical corpus and generated-memory
records, normalizes them into SalienceCandidates, and ranks them with the
coordinate-bias scorer against the situation. The pedigree floor and the other
attention gates run later (gate.py); infer only retrieves + ranks. The firing
hot path never invokes the mini-model.

Retrieval is reached through a ``RetrievalBackend`` port. Direct tests inject
fakes; the retained adapter below documents the former in-process wiring.
"""
from __future__ import annotations

from typing import Protocol

from daecore.memory.schema import MemoryRecord
from daecore.salience.candidate import SalienceCandidate
from daecore.salience.coordinate_bias import (
    QueryContext,
    SpatialBiasConfig,
    apply_coordinate_bias,
)
from daecore.salience.situation import SituationVector
from daecore.time_utils import utc_now


class RetrievalBackend(Protocol):
    """The retrieval surface infer needs, injected by the engine.

    ``corpus_workspace_unresolved`` is deliberately NOT declared here: it is a
    ``DaemonRetrievalBackend``-only audit signal (see below), read by the
    engine via ``getattr`` so a test/eval fake without it is simply never
    reported as unresolved rather than needing every double updated.
    """

    def memory_items(
        self, query: str, *, limit: int, cwd: str | None = None,
    ) -> list[dict]:
        """Lifecycle-gated generated-memory items (retrieve_memory_context shape).

        ``cwd`` is retained for backend protocol compatibility. Store-owned
        memory is installation-global, so it is not a membership input.
        """
        ...

    def load_record(self, memory_id: str) -> MemoryRecord | None:
        """Full record for a memory_id (carries the coordinate fields the items omit)."""
        ...

    def corpus_hits(
        self, query: str, *, limit: int, cwd: str | None = None,
    ) -> list[dict]:
        """Canonical-corpus search hits (the structured form, not the MCP string).

        ``cwd`` is the request's own working directory — the only evidence the
        corpus channel scopes by. None resolves to no workspace and an empty
        channel, never to a wider one.
        """
        ...


def _query_context(
    situation: SituationVector,
    *,
    now,
) -> QueryContext:
    return QueryContext(
        zone=situation.zone,
        code_anchors=tuple(situation.code_anchors),
        now=now,
        causal_anchor_ids=tuple(situation.recent_recall_ids),
    )


def infer_candidates(
    situation: SituationVector,
    backend: RetrievalBackend,
    *,
    coeffs: SpatialBiasConfig | None = None,
    mem_limit: int = 10,
    corpus_limit: int = 10,
) -> list[SalienceCandidate]:
    """Retrieve + normalize both surfaces, then coordinate-bias-rank them.

    Returns candidates ordered by the coordinate-bias rank, descending.
    Each candidate keeps its **raw** relevance ``score`` (the retrieval score),
    not the min-max-normalized ranking value — the normalization is a
    within-set ordering device and would otherwise inflate a lone or
    equal-score hit to 1.0, corrupting the gate's relevance threshold. Ordering
    and relevance are thus kept separate. An empty prompt or no results yields
    an empty list. Floor/threshold/cooldown/budget gating is the gate's job.
    """
    query = (situation.prompt or '').strip()
    if not query:
        return []

    now = utc_now()
    candidates: list[SalienceCandidate] = []

    # Generated-memory surface (lifecycle-gated). Items omit code_anchors/valid_at,
    # so hydrate the full record for the coordinate axes. Memory is
    # installation-global; cwd is provenance only.
    for item in backend.memory_items(query, limit=mem_limit, cwd=situation.cwd):
        memory_id = item.get('memory_id')
        if not memory_id:
            continue
        record = backend.load_record(memory_id)
        if record is None:
            continue
        # Degradation identity: a lexically-scored item is availability
        # behavior for explicit reactive recall only — its score is a
        # different quantity from the healthy hybrid score and contributes NO
        # candidate to the proactive surface (it could never be thresholded
        # honestly). Items without a label (test doubles) pass through.
        if item.get('score_kind') == 'lexical_overlap':
            continue
        base = item.get('score') or 0.0
        candidates.append(SalienceCandidate.from_record(
            record,
            score=float(base),
            score_kind=item.get('score_kind'),
            now=now,
        ))

    # Canonical-corpus surface (reflex-faithful).
    for hit in backend.corpus_hits(query, limit=corpus_limit, cwd=situation.cwd):
        candidates.append(SalienceCandidate.from_corpus_hit(hit))

    if not candidates:
        return []

    # Coordinate bias drives the ORDER; each candidate retains its raw score
    # so downstream gating thresholds see calibrated relevance, not the min-max
    # ranking artifact (a lone/equal-score hit would otherwise normalize to 1.0).
    ranked = apply_coordinate_bias(
        [(candidate, candidate.score) for candidate in candidates],
        _query_context(situation, now=now),
        coeffs,
    )
    return [candidate for candidate, _rank_score in ranked]


class DaemonRetrievalBackend:
    """Retained adapter for in-process corpus and generated-memory retrieval.

    No production path constructs it. Imports stay deferred so importing the
    unshipped package does not pull the server package.
    """

    def __init__(
        self,
        config,
        *,
        dense_threshold: float = 0.20,
        store=None,
        searcher_provider=None,
        embed_provider=None,
    ):
        self._config = config
        self._dense_threshold = dense_threshold
        # An injected store lets a caller share one MemoryStore instead of
        # opening a second connection to the same encrypted database.
        self._store = store
        # Injected searcher/embedding providers let the memory channel run the
        # same rank-preserving hybrid
        # contract as reactive recall. Left None (tests, cold paths) the
        # channel degrades to the lexical fallback — explicitly labeled, and
        # `memory_pipeline_degraded` reports it rather than silently
        # changing score meaning.
        self._searcher_provider = searcher_provider
        self._embed_provider = embed_provider
        self._memory_degraded: bool = True
        self._memory_degradation_reason: str | None = 'searcher_unavailable'

    def _get_store(self):
        if self._store is None:
            from daecore.memory.store import MemoryStore
            self._store = MemoryStore(self._config)
        return self._store

    def memory_items(
        self, query: str, *, limit: int, cwd: str | None = None,
    ) -> list[dict]:
        from daecore.retrieval.context_composer import retrieve_memory_context
        searcher = embedding = None
        if self._searcher_provider is not None and self._embed_provider is not None:
            try:
                searcher = self._searcher_provider()
                embedding = self._embed_provider(query)
            except Exception:  # noqa: BLE001 — degrade explicitly, never break firing
                searcher, embedding = None, None
        # Salience inference is consideration, not acknowledged delivery, so
        # retrieval writes no event and earns no lifecycle credit. Dormant
        # records stay reactive-recall surfaces only: opt out explicitly here
        # so they never enter proactive ranking or monitoring (reactive
        # searchability never implies proactive eligibility).
        result = retrieve_memory_context(
            self._get_store(), query, limit=limit,
            searcher=searcher, query_embedding=embedding,
            include_dormant=False,
        )
        self._memory_degraded = bool(result.get('degraded', True))
        self._memory_degradation_reason = result.get('degradation_reason')
        return result.get('items', [])

    def memory_pipeline_degraded(self) -> bool:
        """Whether the last `memory_items` call ran the lexical fallback
        instead of the shared hybrid path (score meaning changed)."""
        return self._memory_degraded

    def load_record(self, memory_id: str) -> MemoryRecord | None:
        return self._get_store().get(memory_id)

    def corpus_hits(
        self, query: str, *, limit: int, cwd: str | None = None,
    ) -> list[dict]:
        import daecore.server as _s
        embedding = _s._embed(query)
        return _s._search_corpus(
            query,
            embedding,
            top_k=limit,
            top_n=max(limit * 4, 20),
            dense_threshold=self._dense_threshold,
            cwd=cwd,
        )

    def corpus_workspace_unresolved(self, cwd: str | None = None) -> bool:
        """Whether `corpus_hits` resolved the corpus channel to `unresolved`.

        Evaluated with the SAME request cwd `corpus_hits` scoped by, so the
        answer describes what that call actually resolved against. When the
        request carried no usable directory the corpus channel is fail-closed
        to empty — the same `corpus_workspace_unresolved` condition the
        interactive recall tools annotate (`server/tools/recall.py`). Without
        this check that emptiness is indistinguishable from "no relevant
        hits", so a caller cannot tell salience fired on generated memory only
        because the corpus channel was filtered to nothing. Reads the CURRENT
        config singleton (not the config captured at construction) so the
        reported state matches exactly what `corpus_hits` resolved against.
        """
        import daecore.server as _s
        selection = _s._resolve_workspace_ids(_s._get_config(), None, cwd=cwd)
        return selection.state == 'unresolved'


__all__ = ['DaemonRetrievalBackend', 'RetrievalBackend', 'infer_candidates']
