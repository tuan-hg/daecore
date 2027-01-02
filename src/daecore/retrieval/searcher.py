"""
Evidence search over encrypted exact-text entries.

Two search modes:
  * `search(query_embedding, ...)` — exact dense cosine with a threshold filter,
    for callers that explicitly request the dense-only lane.
  * `hybrid_search(query_text, query_embedding, ...)` — native BM25 and one
    bounded dense block pass for all forms, RRF fusion, then optional reranking.

Result shape:
    {text, source, type, title, source_path, section_path, score}

`text` is the public result-field name for `chunks.content`.
"""

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import Any

from daecore import envconf, file_probe
from daecore.observability import profile_io as _profile_io
from daecore.relay_support.diagnostics import stderr_note
from daecore.retrieval.channel_fusion import (
    LANE_DEPTH,
    RERANK_MAX,
    FusedSearchResults,
)
from daecore.retrieval.reranking import (
    PARTIAL_RERANK_CANDIDATES,
    RERANK_TIME_LIMITED,
    RerankDegradation,
    RerankerLifetime,
    rerank_requested,
)
from daecore.retrieval.resource_budget import INDEX_PAGE_CACHE_KIB
from daecore.retrieval.selection import ChunkSelection
from daecore.stage_timings import stage
from daecore.storage.database import DB_ERRORS, DB_OPERATIONAL_ERRORS
from daecore.storage.index import connections, errors, metadata, model_policy, profiles


class SearchResults(list):
    """Ranked exact texts with their qualification and memory-read status."""

    __slots__ = ("calibration_binding", "memory_degradation", "rerank_degradation", "ranking_read",
                 "memory_observations", "stages")

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.calibration_binding = None
        self.memory_degradation = None
        self.rerank_degradation = None
        # (scored, candidates) when a slow device reranked only part of the head; None when it read it whole.
        self.ranking_read = None
        self.memory_observations = {}
        # Content-free stage evidence for the recall packet and health windows.
        self.stages = {}


class RetrievalStateChanged(RuntimeError):
    """Data, access, or reader ownership changed while retrieval was in flight."""


class RetrievalDataChanged(RetrievalStateChanged):
    """Withdrawn evidence invalidated a snapshot that can be read again."""


@dataclass(eq=False)
class _DenseCacheOwner:
    retired: bool = False
    # Set by the preload once it decides row residency; until then queries
    # take the per-row path instead of probing blocks that cannot exist.
    rows_resident: bool = False
    # The resident sign-code bytes the preload measured, charged beside the
    # rows whenever a query re-checks the fit against the grown block count.
    resident_codes_bytes: int = 0
    capacity: dict = field(default_factory=dict)


def _profile_recall(stage: str, dt_ms: float | None = None) -> None:
    """Per-call recall profile — recall path, not warmup.

    Stderr emission is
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
    stderr_note(line)

RRF_K_DEFAULT = 60  # Cormack 2009 — do not tune down without evidence.
# The fill of the later seats weighs agreement between the lanes over a high
# place in one. Every constant from 150 to 300 filled them equally well.
FILL_RRF_K = 200
# How far down a form's meaning order a text's rank is read; the keyword
# lane's counterpart is lexical.RANK_DEPTH.
DENSE_RANK_DEPTH = 200

_QUERY_VARIANT_MAX = 3


def _known_revision(canonical_revision) -> int | None:
    """The memory revision a cached list may be kept under; 0 when no memory is read, None when it is unknown."""
    return canonical_revision if type(canonical_revision) is int and canonical_revision >= 0 else None


_WH_WORDS = ("what", "why", "how", "where", "when", "who", "which")


def _degrade_note(searcher, detail: str) -> None:
    """Announce a `no such column` fault ONCE per searcher, loudly, naming the fix.

    Opening refuses every non-current layout, so this fault means the index
    changed underneath an open searcher. Canon C4: drift degrades LOUDLY, it
    never goes silently empty.

    Module-level (takes the searcher) so duck-typed callers — which supply only
    `conn` + the rowid caches — route through it without needing the method on
    their surface; `getattr`/`setattr` for the once-flag work on any object,
    real searcher or test namespace alike."""
    if getattr(searcher, '_schema_shape_noted', False):
        return
    searcher._schema_shape_noted = True
    stderr_note(
        f"daecore: index degraded — a query hit a missing column ({detail}); "
        f"serving partial/empty results. Run `daecore refresh` to rebuild.",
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


def embedding_compatibility_evidence() -> profiles.EmbeddingCompatibilityEvidence:
    """The active execution profile's embedding identity, for the drift check."""
    from daecore.inference.profile import COMPATIBILITY_CONTRACTS, ModelRole, active_profile

    profile = active_profile().profile
    corpus = profile.placement(ModelRole.CORPUS_EMBEDDING)
    return profiles.EmbeddingCompatibilityEvidence(
        contract_id=profile.embedding_compatibility.contract_id,
        corpus_provider=corpus.provider,
        corpus_realization=corpus.realization,
        query_realization=profile.placement(ModelRole.QUERY_EMBEDDING).realization,
        approved_query_realizations={
            contract_id: frozenset(contract.approved_query_realizations)
            for contract_id, contract in COMPATIBILITY_CONTRACTS.items()
        },
    )


def index_fault(
    conn: sqlite3.Connection,
    embedder_model: str | None,
    *,
    compatibility: profiles.EmbeddingCompatibilityEvidence | None = None,
) -> str | None:
    """Why this generation cannot serve both search lanes under the installed models, or None.

    The searcher refuses such a generation and Doctor reports it, both from
    this one check. ``compatibility`` defaults to the active execution profile.
    """
    model = embedder_model or model_policy.EMBED_MODEL
    report = profiles.check_version_drift(
        conn,
        embed_dim=model_policy.infer_embed_dim(model),
        embedder_model=model,
        compatibility=compatibility or embedding_compatibility_evidence(),
    )
    return None if report.is_ok else report.message


def fusion_policy() -> dict:
    """Which nominated texts are reranked, as one value the relevance mappings and the candidate cache both bind."""
    from daecore.retrieval.lexical import RANK_DEPTH

    return {
        'first_stage_depth': LANE_DEPTH, 'rrf_k': RRF_K_DEFAULT, 'rerank_depth': RERANK_MAX,
        'fill': {'after': PARTIAL_RERANK_CANDIDATES, 'rrf_k': FILL_RRF_K, 'lexical_ranks': RANK_DEPTH,
                 'dense_ranks': DENSE_RANK_DEPTH, 'ties': 'fused-order'},
    }


def ranking_pipeline(embedder_model: str) -> dict:
    """The ranking policy a relevance mapping is fitted under, apart from the reranker's own contract.

    Computed without a model, so an update can tell whether a mapping proof
    still applies.
    """
    from daecore.inference.model.registry import embed_model_fingerprint
    from daecore.retrieval.dense import ranking_policy
    from daecore.retrieval.lexical import ranking_policy as lexical_policy

    return {
        'embedder': embed_model_fingerprint(embedder_model),
        'text_identity': 'exact-utf8', 'lexical': lexical_policy(),
        'eligibility': 'current-canonical-before-limit',
        'dense': ranking_policy(), **fusion_policy(),
        'query_forms': {'limit': _QUERY_VARIANT_MAX, 'split': 'whole-shared-question'},
    }


def calibration_binding(reranker, embedder_model: str):
    """Bind qualification to the unchanged ranking policy and the realization that produced the scores.

    None for a reranker without its three serving identities.
    """
    from daecore.retrieval.prefix_selection import CalibrationBinding

    model_sha = getattr(reranker, 'model_manifest_sha256', None)
    runtime_sha = getattr(reranker, 'serving_realization_sha256', None)
    contract_sha = getattr(reranker, 'ranking_contract_sha256', None)
    if model_sha and runtime_sha and contract_sha:
        policy = {'reranker_contract': contract_sha, **ranking_pipeline(embedder_model)}
        return CalibrationBinding(
            model_sha, runtime_sha,
            hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        )
    return None


def require_relevance_mapping(reranker, embedder_model: str) -> None:
    """Refuse a reranker whose scores no packaged relevance mapping reads.

    Setup and update check the session they probed with the binding search
    computes, so no installation counts a realization ready without the
    mapping fitted to it.
    """
    from daecore.retrieval.prefix_selection import registered_calibration

    if registered_calibration(calibration_binding(reranker, embedder_model)) is None:
        raise RuntimeError(f'no packaged relevance mapping reads the {getattr(reranker, "realization", None)} '
                           'reranker, so search could not estimate how relevant its results are')


class SemanticSearcher:
    """Hybrid retrieval over a Daecore SQLite index."""

    # A class-level default so a searcher built without __init__ (test
    # doubles via __new__) still reads safely.
    _on_fault = None

    @property
    def conn(self):
        local = self.__dict__.get('_query_connections')
        active = getattr(local, 'connection', None) if local is not None else None
        return active if active is not None else self.__dict__.get('_base_connection')

    @conn.setter
    def conn(self, connection):
        self._base_connection = connection
        self._dense_cache_owner = _DenseCacheOwner()
        from daecore.storage.database import ReadPool

        if connection is not None and self.__dict__.get('_query_readers') is None:
            self._query_readers = ReadPool(self._open_query_reader)
        if '_query_connections' not in self.__dict__:
            self._query_connections = threading.local()

    @property
    def result_rows(self):
        """The text and provenance reader for this thread's active snapshot."""
        from daecore.retrieval.result_rows import SearchResultRows

        return SearchResultRows(self.conn)

    def exact_membership(self, query):
        """Native candidate membership inside this reader's current snapshot."""
        from daecore.retrieval.lexical import match_parameter, matching_query

        blocks = matching_query(lambda: self.conn, query, owner=self._reading_owner)
        return None if blocks is None else match_parameter(blocks)

    def documents_holding(self, query) -> tuple[str, tuple, bool] | None:
        """The condition on a file whose whole text can hold ``query`` (see ``lexical.documents_holding``)."""
        from daecore.retrieval.lexical import documents_holding

        return documents_holding(lambda: self.conn, query, owner=self._reading_owner)

    @property
    def _reading_owner(self):
        return getattr(self._query_connections, 'dense_owner', None)

    def _open_query_reader(self):
        connection = connections.open_db_readonly(self.resolved_db_path, allow_wal=True)
        try:
            # Eligibility masks have their own cache. Keep page caches bounded
            # across every concurrent reader and its canonical attachment.
            connection.execute(f'PRAGMA cache_size=-{INDEX_PAGE_CACHE_KIB}')
            from daecore.storage.index.payloads import payloads

            payloads(connection).pause()
            return connection
        except BaseException:
            connection.close()
            raise

    @contextmanager
    def _query_reader(self, *, wait: bool = True):
        """Lease one reader generation and clear thread ownership on every exit.

        With ``wait`` false, a pool whose readers are all lent out raises
        ReadPoolBusy instead of waiting.
        """
        from daecore.storage.database import ReadPoolRetired
        from daecore.storage.index.payloads import payloads

        readers = self.__dict__.get('_query_readers')
        if self.__dict__.get('_closed', False):
            raise RetrievalStateChanged('the searcher closed or is reloading')
        if readers is None:
            raise FileNotFoundError('the search index has not been built')
        try:
            with readers.acquire(wait=wait) as connection, payloads(connection).lease():
                try:
                    yield readers, connection
                finally:
                    self._query_connections.connection = None
                    self._query_connections.dense_owner = None
        except ReadPoolRetired as exc:
            if self._closed or readers is not self._query_readers:
                raise RetrievalStateChanged('the reader generation retired during acquisition') from exc
            raise

    @contextmanager
    def _reader_transaction(self, connection):
        """Own rollback and detach while the query still owns its pooled connection."""
        connection.execute('BEGIN')
        self._query_connections.connection = connection
        self._query_connections.dense_owner = self._dense_cache_owner
        try:
            yield
        finally:
            connection.rollback()
            # An attachment shares this transaction: detach only after SQLite
            # releases the read snapshot, before the pool receives the handle.
            if any(row[1] == 'canonical_memory' for row in connection.execute('PRAGMA database_list')):
                connection.execute('DETACH DATABASE canonical_memory')

    @contextmanager
    def exact_snapshot(self):
        """One read snapshot of this generation for exact reads that need no search revision.

        It borrows a pooled reader, which skips opening the encrypted index
        again, and never waits for one: searches keep the readers they need.
        A thread already inside a query snapshot shares that one, so its
        reader stays bound to the query. Raises ReadPoolBusy when every
        reader is lent out, and RetrievalStateChanged when this searcher
        closed or reloaded before a reader was lent.
        """
        if getattr(self._query_connections, 'connection', None) is not None:
            yield self.conn
            return
        with self._query_reader(wait=False) as (_readers, connection), self._reader_transaction(connection):
            yield connection

    @contextmanager
    def read_snapshot(self, *, workspace_ids=None, include_memory=True, include_vectors=True, frozen=False):
        """Use one SQLite snapshot per query without serializing native inference.

        Nested exact reads keep their scoped revision within the outer snapshot.
        Frozen owners retain it across calls and own their later withdrawal and
        access checks. Ordinary readers reject evidence withdrawn during use.
        Damage a read finds goes to this searcher's ``on_fault``, once, from
        the innermost reader: an enclosing one never claims a nested fault.
        """
        try:
            with self._read_snapshot(workspace_ids=workspace_ids, include_memory=include_memory,
                                     include_vectors=include_vectors, frozen=frozen) as revision:
                yield revision
        except (errors.SchemaMismatchError, errors.EmbedderMismatchError) as exc:
            if getattr(exc, 'index_reader', None) is None:
                exc.index_reader = self
                if self._on_fault is not None:
                    self._on_fault(str(exc))
            raise

    @contextmanager
    def _read_snapshot(self, *, workspace_ids, include_memory, include_vectors, frozen):
        from daecore.storage.index.search_atoms import search_revision, withdrawal_revision

        if getattr(self._query_connections, 'connection', None) is not None:
            yield search_revision(self.conn, workspace_ids=workspace_ids, include_memory=include_memory,
                                  include_vectors=include_vectors)
            return
        from daecore.memory.canonical.errors import MemoryQueryChanged
        from daecore.storage.database import ReadPoolRetired

        changed = None
        with self._query_reader() as (readers, connection):
            with self._reader_transaction(connection):
                try:
                    revision_scope = dict(workspace_ids=workspace_ids, include_memory=include_memory,
                                          include_vectors=include_vectors)
                    before = search_revision(connection, **revision_scope)
                    withdrawals = withdrawal_revision(connection, workspace_ids=workspace_ids,
                                                       include_memory=include_memory)
                    yield before
                except (MemoryQueryChanged, RetrievalStateChanged, ReadPoolRetired) as exc:
                    # Changed policy invalidates this result, but successful
                    # cleanup still returns the usable handle to its pool.
                    changed = exc
            after_withdrawals = withdrawal_revision(connection, workspace_ids=workspace_ids,
                                                     include_memory=include_memory)
        # Additions and vector updates belong to the next request's revision;
        # withdrawals must stop old evidence escaping this one. Canonical-memory
        # and access changes retain their separate cross-database checks.
        if changed is not None:
            raise changed
        if not frozen and readers is not self.__dict__.get('_query_readers'):
            raise RetrievalStateChanged('the search index closed or reloaded during retrieval')
        if not frozen and withdrawals != after_withdrawals:
            raise RetrievalDataChanged('searchable evidence was withdrawn during retrieval')

    def __init__(
        self,
        db_path,
        embedder_model: str | None = None,
        reranker_model: str | None = None,
        generation: int | None = None,
        *,
        reranker: RerankerLifetime | None = None,
        compatibility: profiles.EmbeddingCompatibilityEvidence | None = None,
        on_fault: Callable[[str], None] | None = None,
    ):
        # Explicit `embedder_model` / `reranker_model` thread the
        # `Config.*` values through. `None` falls back to the env-time
        # `model_policy.EMBED_MODEL` / `model_policy.RERANKER_MODEL` for callers
        # that construct a searcher without a resolved Config. `compatibility`
        # replaces the active profile's embedding identity only for an offline
        # evaluation whose receipt vouches for another pairing; serving never
        # passes it. Serving passes `on_fault` to learn of damage reads find.
        self.db_path = str(db_path)
        self.resolved_db_path = str(db_path)
        self.generation = generation
        self.index_config_hash: str | None = None
        self._embedder_model = embedder_model
        self._compatibility = compatibility
        self._on_fault = on_fault
        self._owns_reranker = reranker is None
        self.reranker = RerankerLifetime(reranker_model) if reranker is None else reranker
        self.conn: sqlite3.Connection | None = None
        self._load()

    def _effective_embedder_model(self) -> str:
        return self._embedder_model or model_policy.EMBED_MODEL

    def capacity(self):
        """Report the memory allowance and use owned by this reader."""
        from daecore.retrieval.capacity import capacity_snapshot

        return capacity_snapshot(self._dense_cache_owner)

    def preload_search_state(self, *, should_stop=None, pace_seconds=0.0):
        """Warm this reader's share of the search cache before the first query.

        Blocks load in short batches, each under its own read snapshot, so
        the pass never holds one WAL snapshot open for its whole duration, and
        every entry takes the query path's key at the revision it was read.
        The pass ends early when this searcher reloads or closes. Returns
        content-free counts, or None when the generation records no vectors.
        """
        if self.conn is None:
            return None
        import time
        from contextlib import contextmanager

        from daecore.retrieval import lexical, search_preload

        should_stop = should_stop or (lambda: False)

        def pace():
            if pace_seconds > 0:
                time.sleep(pace_seconds)

        @contextmanager
        def snapshot():
            with self.read_snapshot():
                yield self.conn

        with self.read_snapshot():
            local = self._query_connections
            owner = local.dense_owner
            lexical._reader(lambda: local.connection, owner)
            dimension = int(metadata.get_meta(self.conn, 'embedder_dim') or 0)
            if dimension <= 0:
                return None
        return search_preload.preload(snapshot, owner, dimension, should_stop=should_stop, on_batch=pace)


    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _load(self):
        self._closed = True
        self.index_config_hash = None
        # The embedding-compatibility contract stamped on the generation this
        # searcher serves, read once at open; the drift check below requires it.
        self.embedding_contract = None
        # Resolve a logical index path to its installed generation before the
        # existence gate: the bare path may not exist under a pointer layout,
        # and bailing here would leave conn=None silently for a valid index.
        from daecore.storage.index.pointer import resolve_index_path
        p = resolve_index_path(Path(self.db_path))
        self.resolved_db_path = str(p)
        if not file_probe.path_exists(p):
            self.conn = None
            self._closed = False
            return
        # Open the path resolved above, not the logical base again. A pointer
        # flip between those two operations must not relabel one searcher's
        # connection as a different generation.
        try:
            self.conn = connections.open_db_readonly(p, allow_wal=True)
            from daecore.storage.database import READ_PAGE_CACHE_KIB

            self.conn.execute(f'PRAGMA cache_size=-{READ_PAGE_CACHE_KIB}')
            # A generation serves only with both lanes usable under the
            # installed models; anything less refuses it whole.
            fault = index_fault(self.conn, self._embedder_model, compatibility=self._compatibility)
            if fault is not None:
                raise errors.SchemaMismatchError(fault)
            self.embedding_contract = metadata.get_meta(self.conn, 'embed_compat_contract')
            try:
                self.index_config_hash = metadata.get_meta(self.conn, 'config_hash')
            except DB_ERRORS:
                # Ranking can serve without this optional observation; never
                # borrow a hash from whichever generation is current later.
                pass
            if self.conn.payloads is not None:
                self.conn.payloads.pause()
        except BaseException:
            self.index_config_hash = self.embedding_contract = None
            self._close_readers()
            raise
        self._closed = False

    def reload(self):
        """Re-open after an out-of-process reindex."""
        self._close_readers()
        # A rebuild changes the corpus size the ceiling is judged against, so
        # the prior verdict says nothing about the new generation.
        self._load()

    def close(self):
        """Retire readers and an owned reranker; borrowed residency survives."""
        try:
            self._close_readers()
        finally:
            if self._owns_reranker:
                self.reranker.close()

    def _close_readers(self):
        """Retire readers; active snapshots keep ownership until their calls end."""
        self._closed = True
        owner = self._dense_cache_owner
        owner.retired = True
        from daecore.retrieval.candidate_cache import ACTIVITY_BODIES, FIRST_STAGE
        from daecore.retrieval.search_cache import DENSE_CACHE

        DENSE_CACHE.discard(owner)
        FIRST_STAGE.discard(owner)
        ACTIVITY_BODIES.discard(owner)
        connection = self.__dict__.get('_base_connection')
        self._base_connection = None
        readers = self.__dict__.get('_query_readers')
        self._query_readers = None
        try:
            if readers is not None:
                readers.close()
        finally:
            if connection is not None:
                connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    @property
    def chunk_count(self) -> int:
        if self.conn is None:
            return 0
        return profiles.get_chunk_count(self.conn)

    @property
    def chunks(self):
        """Read and hydrate chunk dicts from the current snapshot on each access."""
        if self.conn is None:
            return []
        with self.read_snapshot():
            rows = _fetchall_or_degrade(
                self,
                'SELECT rowid, * FROM chunks ORDER BY rowid',
            )
            from daecore.storage.index.payloads import hydrate_text_rows

            rows = hydrate_text_rows(self.conn, rows)
        return [
            {
                'rowid': r['rowid'],
                'id': r['id'],
                'source': r['source'],
                'source_path': r['source_path'],
                'section_path': r['section_path'],
                'text': r['content'],
                'content': r['content'],
                'type': r['type'],
                'title': r['title'],
                'origin': r['origin'],
                'origin_subtype': r['origin_subtype'],
                'corpus_state': r['corpus_state'],
                # Per-document temporal stamp (NULL until ingest resolves one).
                'corpus_date': r['corpus_date'],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Retrieval primitives — return ordered lists of chunk rowids
    # ------------------------------------------------------------------

    def probe_memory_neighbors(self, content: str, embedder, *, limit: int, on_embedding=None) -> list[tuple[str, float]]:
        """Find the closest projected owned memories using raw dense similarity.

        Returns up to ``limit`` ``(memory_id, cosine)`` pairs, nearest first.
        Corpus rows cannot crowd a memory out of this ranking. The caller owns
        the already-resident embedder; empty memory membership skips inference.
        Canonical eligibility is rechecked by the memory writer before use.
        """
        selection = ChunkSelection.memory() & ChunkSelection("c.memory_id GLOB 'mem_*'")
        with self.read_snapshot(workspace_ids=()):
            if not selection.exists(self.conn):
                return []
            with stage('query_embedding'):
                embedding = next(iter(embedder.embed([content], input_role='passage')))
            if on_embedding is not None:
                on_embedding(embedding)
            dense = self._dense_retrieve(embedding, top_n=limit, selection=selection)
            if not dense:
                raise RuntimeError('projected memories have no usable similarity vectors')
            rows = self.result_rows.fetch([int(rowid) for rowid, _cosine in dense], selection=selection)
            return [(memory_id, float(cosine)) for (_rowid, cosine), row in zip(dense, rows, strict=True)
                    if (memory_id := row['memory_id'])]

    def _dense_retrieve(self, query_embedding, top_n, *, selection=None):
        return self._dense_retrieve_many([query_embedding], top_n, selection=selection)[0]

    @stage('search')
    def _dense_retrieve_many(self, query_embeddings, top_n, *, selection=None, stats=None, canonical_revision=0,
                             observe_capacity=True):
        """One eligible block read serves all query forms, including inspection."""
        if self.conn is None or top_n <= 0:
            return [[] for _ in query_embeddings]
        from daecore.retrieval.dense import retrieve

        selected = selection if selection is not None else ChunkSelection()
        with self.read_snapshot():
            return retrieve(self.conn, self._query_connections.dense_owner, query_embeddings, int(top_n), selected,
                            stats=stats, canonical_revision=_known_revision(canonical_revision),
                            observe_capacity=observe_capacity)

    def _lexical_retrieve_many(self, queries, *, selection, canonical_revision=0, stats=None, watched=()):
        """Share keyword posting reads across all forms inside the query snapshot."""
        from daecore.retrieval.lexical import retrieve

        with self.read_snapshot():
            local = self._query_connections
            return retrieve(lambda: local.connection, local.dense_owner, queries, selection,
                            canonical_revision=_known_revision(canonical_revision), stats=stats, watched=watched)

    @staticmethod
    def _rrf_scores(rankings, k=RRF_K_DEFAULT):
        scores = {}
        for ranking in rankings:
            seen = set()
            for atom_id, rank in ranking:
                if atom_id in seen:
                    continue
                seen.add(atom_id)
                scores[atom_id] = scores.get(atom_id, 0.0) + 1.0 / (k + rank)
        return dict(sorted(scores.items(), key=lambda pair: -pair[1]))


    def _score_passages(self, query_text, atom_ids, *, texts, reranker, stats=None):
        """One complete score vector, or this call's explicit degradation."""
        if not atom_ids:
            return {}, None
        from daecore.inference.execution import inference_wait
        from daecore.inference.roles.lora_reranker import RerankStopped
        from daecore.inference.sequence_budget import QueryWindowExceeded, RerankQueryOverflow
        from daecore.retrieval.candidate_cache import RERANK_SCORES

        score_stats = stats if stats is not None else {}
        try:
            # Reranking waits its turn on a busy model queue, as the query
            # embedding does; only the request's cutoff makes it skip.
            with inference_wait('required'):
                scores = RERANK_SCORES.scores(
                    reranker, query_text, [(texts[atom][0].hex(), texts[atom][1]) for atom in atom_ids],
                    stats=score_stats,
                )
        except RerankStopped:
            raise  # The caller decides what a stopped pass leaves it.
        except RerankQueryOverflow as exc:
            # Recall answers the whole question or refuses it. The registered
            # overflow action belongs to the ranking contract and stays as
            # qualified; it only decides how the reranker stops.
            _profile_recall('search_rerank_query_overflow')
            raise QueryWindowExceeded(model='reranker', tokens=exc.actual_tokens, limit=exc.limit) from exc
        except Exception as exc:  # noqa: BLE001 - model failure keeps fusion order
            return None, self.reranker.failed(reranker, exc)
        if not score_stats.get('cached_pairs'):
            self.reranker.succeeded(reranker)
        return dict(zip(atom_ids, scores, strict=True)), None

    def _score_within_time(self, query_text, fusion, *, texts, reranker, stats):
        """Score the whole head when it can finish in the request's time, else only its first-pass top
        `PARTIAL_RERANK_CANDIDATES`; when neither can, nothing, and fusion order serves.

        Returns the scores by candidate, for the whole head or that top, or None with the degradation that
        kept them out. A pass that stops partway keeps what it scored, and the top's other rows are priced at
        the pace that pass showed.
        """
        from daecore.inference.roles.lora_reranker import RerankStopped, stop_unless_finishing

        try:
            with stop_unless_finishing():
                return self._score_passages(query_text, fusion, texts=texts, reranker=reranker, stats=stats)
        except RerankStopped as stop:
            done = {atom: score for atom, score in zip(fusion, stop.scores, strict=True) if score is not None}
            pace = stop.pace
        top = fusion[:PARTIAL_RERANK_CANDIDATES]
        if len(top) < len(fusion):
            missing = [atom for atom in top if atom not in done]
            try:
                with stop_unless_finishing(pace):
                    scores, degradation = self._score_passages(
                        query_text, missing, texts=texts, reranker=reranker, stats=stats,
                    )
            except RerankStopped:
                pass
            else:
                if scores is None:
                    return None, degradation
                if not missing:
                    # The stopped pass scored the whole top itself: that was this session's work.
                    self.reranker.succeeded(reranker)
                return {**{atom: done[atom] for atom in top if atom in done}, **scores}, None
        return None, RerankDegradation(
            code=RERANK_TIME_LIMITED, reason='the candidates could not be reranked in the time the call had left',
            provider=str(getattr(reranker, 'provider', 'GPU')),
        )



    @staticmethod
    def _canonical_memory_selection(selection, consent):
        """Apply canonical eligibility before either lane limits its candidates."""
        from daecore.memory.policy import canonical_selection_sql

        eligible, parameters = canonical_selection_sql(
            consent, current=True, database='canonical_memory',
        )
        return selection & ChunkSelection(
            'c.memory_id IS NULL OR EXISTS ('
            'SELECT 1 FROM canonical_memory.record_queries r '
            'WHERE r.id=c.memory_id AND (' + eligible + ') '
            'AND r.content_sha256=(SELECT lower(hex(a.text_sha256_bytes)) '
            'FROM chunk_search_atoms reference JOIN search_atoms a '
            'INDEXED BY search_atom_hash_lookup ON a.atom_id=reference.atom_id '
            'WHERE reference.chunk_id=c.id))', parameters,
        )

    def _ranked_corpus_copy(self, row, selected):
        """Retain a file occurrence of the same ranked text, with its existing score."""
        corpus_selection = selected & ChunkSelection.corpus()
        atom = self.conn.execute(
            'SELECT atom_id FROM search_atoms WHERE text_sha256_bytes=? AND '
            + corpus_selection.atom_predicate('search_atoms.atom_id'),
            (bytes.fromhex(row['search_text_id']), *corpus_selection.parameters),
        ).fetchone()
        corpus_rows = self.result_rows.fetch(
            [atom[0]], selection=corpus_selection,
        ) if atom is not None else []
        if corpus_rows:
            return {**row, **self.result_rows.to_result(corpus_rows[0], score=row['score'])}
        return None

    @staticmethod
    def _eligible_ranked_memory(row, memory_reader, consent):
        """Observe a current canonical record that still matches the ranked text."""
        from daecore.memory.canonical.errors import MemoryStoreIntegrityError, MemoryStoreReadError
        from daecore.memory.policy import memory_context_filter_reason

        try:
            observation = memory_reader.observe_record(row['memory_id'])
            record = observation.record if observation is not None else None
        except MemoryStoreIntegrityError:
            record = None
        except DB_ERRORS as exc:
            raise MemoryStoreReadError('a canonical memory could not be read') from exc
        if record is None or record.content != row['text']:
            return None
        if memory_context_filter_reason(record, consent=consent) is not None:
            return None
        return observation

    def _validate_ranked_memories(self, result, memory_reader, consent, selected):
        """Validate exact records after scoring without admitting another ranked text."""
        from daecore.memory.policy import record_is_consented
        from daecore.memory.read_facts import MemoryRead

        # Support, the count of missing code references included, is read once for the whole reply after ranking.
        memory_read = MemoryRead(memory_reader,
                                 admit=lambda record, consent=consent: record_is_consented(record, consent))
        readable = []
        memory_fault = False
        for row in result:
            memory_id = row.get('memory_id')
            if memory_id is None:
                readable.append(row)
                continue
            observation = self._eligible_ranked_memory(row, memory_reader, consent)
            if observation is None:
                memory_fault = True
                # Invalid memory cannot erase a valid corpus occurrence of this
                # exact text. No new text enters the candidate set.
                fallback = self._ranked_corpus_copy(row, selected)
                if fallback is not None:
                    readable.append(fallback)
                continue
            result.memory_observations[memory_id] = observation
            row['memory_facts'] = memory_read.facts(observation, location=True)
            readable.append(row)
        result[:] = readable
        if memory_fault:
            result.memory_degradation = 'memory_record_unreadable'

    def _rank_texts(self, query_text, query_embedding, *, selection, query_variants=None,
                   memory_database=None, rerank=True):
        from daecore.memory.canonical.errors import (
            MemoryQueryChanged,
            MemoryStoreIntegrityError,
            MemoryStoreReadError,
        )
        from daecore.memory.consent import consent_state
        from daecore.storage.database import EncryptedDbUnavailable, ReadPoolRetired

        # An enclosing query owns its retry, including disclosure and hydration.
        attempts = 1 if getattr(self._query_connections, 'connection', None) is not None else 2
        for attempt in range(attempts):
            try:
                memory_snapshot = (
                    memory_database.query_snapshot() if memory_database is not None
                    else nullcontext(None)
                )
                with self.read_snapshot(), ExitStack() as snapshots:
                    try:
                        memory_reader = snapshots.enter_context(memory_snapshot)
                        if memory_reader is not None:
                            memory_reader.attach_query_snapshot(self.conn)
                    except (MemoryStoreIntegrityError, EncryptedDbUnavailable, *DB_ERRORS) as exc:
                        raise MemoryStoreReadError('the canonical memory snapshot could not be opened') from exc
                    selected = selection
                    consent = consent_state() if memory_reader is not None else None
                    if memory_reader is not None:
                        selected = self._canonical_memory_selection(selection, consent)
                    result = self._rank_snapshot(
                        query_text, query_embedding, selection=selected, query_variants=query_variants,
                        rerank=rerank,
                        canonical_revision=(getattr(memory_reader, 'snapshot_revision', None)
                                            if memory_reader is not None else 0),
                    )
                    if memory_reader is not None:
                        self._validate_ranked_memories(result, memory_reader, consent, selected)
                    if memory_reader is not None and consent_state() != consent:
                        raise RetrievalStateChanged('memory source consent changed during retrieval')
                return result
            except (RetrievalStateChanged, MemoryQueryChanged, ReadPoolRetired):
                if attempt + 1 == attempts:
                    raise

    def _first_stage(self, variants, *, selection, canonical_revision=0):
        """Dense and lexical lanes per form, fused once into the reranker's candidates.

        The first `PARTIAL_RERANK_CANDIDATES` follow the lanes' nominations, where a text outside a lane's
        LANE_DEPTH earns nothing from it. The rest go to the nominees both lanes rank best once their places
        below that depth count too.
        """
        from daecore.retrieval.lexical import nominations

        rankings = []
        ranks = []
        dense_scores = {}
        stages = {'query_forms': len(variants)}
        started = time.perf_counter()
        dense_stats = {}
        dense_forms = self._dense_retrieve_many([embedding for _, embedding in variants], DENSE_RANK_DEPTH,
                                                selection=selection, stats=dense_stats, canonical_revision=canonical_revision,
                                                observe_capacity=False)
        stages['dense_ms'] = (time.perf_counter() - started) * 1000
        stages.update(population=dense_stats.get('population'), eligible_texts=dense_stats.get('eligible_texts'),
                      head=dense_stats.get('head'))
        _profile_recall('search_dense', stages['dense_ms'])
        started = time.perf_counter()
        lexical_stats = {}
        watched = tuple(dict.fromkeys(atom for form in dense_forms for atom, _ in form[:LANE_DEPTH]))
        lexical_forms = self._lexical_retrieve_many([text for text, _ in variants], selection=selection,
                                                     canonical_revision=canonical_revision, stats=lexical_stats,
                                                     watched=watched)
        # The native reader competes for the same cache as vector codes and
        # rows. Count shared masks once and record one combined observation.
        if 'codes_epoch' in dense_stats:
            from daecore.retrieval.capacity import observe_working_set

            working = (dense_stats['working_set_bytes'] - dense_stats['mask_bytes']
                       + max(dense_stats['mask_bytes'], lexical_stats.get('mask_bytes', 0))
                       + lexical_stats.get('reader_bytes', 0))
            observe_working_set(self._query_connections.dense_owner, working, dense_stats['codes_epoch'])
            stages['working_set_bytes'] = working
            stages['lexical_peak_bytes'] = lexical_stats.get('peak_reader_bytes', 0)
        stages['lexical_ms'] = (time.perf_counter() - started) * 1000
        _profile_recall('search_bm25', stages['lexical_ms'])
        for lexical, dense in zip(lexical_forms, dense_forms, strict=True):
            dense_ranks = [(atom, rank) for rank, (atom, _) in enumerate(dense, 1)]
            rankings.extend(([(atom, rank) for atom, _, rank in nominations(lexical, watched)],
                             dense_ranks[:LANE_DEPTH]))
            ranks.extend(([(atom, rank) for atom, _, rank in lexical], dense_ranks))
            for atom_id, score in dense[:LANE_DEPTH]:
                dense_scores[atom_id] = max(score, dense_scores.get(atom_id, score))
        fusion_scores = self._rrf_scores(rankings)
        order = list(fusion_scores)
        fill = self._rrf_scores(ranks, FILL_RRF_K)
        # Equal fill scores keep the fused order, so the pool never depends on storage order.
        fusion = order[:PARTIAL_RERANK_CANDIDATES] + sorted(
            order[PARTIAL_RERANK_CANDIDATES:], key=lambda atom: -fill[atom],
        )[:RERANK_MAX - PARTIAL_RERANK_CANDIDATES]
        return (fusion, {atom: fusion_scores[atom] for atom in fusion},
                {atom: dense_scores[atom] for atom in fusion if atom in dense_scores}, stages)

    @stage('search')
    def _cached_first_stage(self, variants, selection, canonical_revision):
        """Reuse exact eligible candidates while reporting only work done by this call."""
        owner = getattr(self._query_connections, 'dense_owner', None)
        watermark = selection.revision(self.conn)
        # Zero means no canonical reader. An attached reader with an unknown
        # revision must recompute eligibility and candidates on every request.
        if owner is None or watermark is None or _known_revision(canonical_revision) is None:
            fusion, fusion_scores, dense_scores, stages = self._first_stage(
                variants, selection=selection, canonical_revision=canonical_revision)
        else:
            from daecore.retrieval.candidate_cache import (
                FIRST_STAGE,
                first_stage_key,
                first_stage_size,
            )
            from daecore.storage.index.lexical import read_state

            computed = []

            def load():
                computed.append(True)
                return self._first_stage(variants, selection=selection, canonical_revision=canonical_revision)

            fusion, fusion_scores, dense_scores, stages = FIRST_STAGE.get(
                first_stage_key(owner, variants, selection, watermark=watermark,
                                lexical_revision=read_state(self.conn)[0],
                                canonical_revision=canonical_revision,
                                profile=fusion_policy()),
                load, first_stage_size,
            )
            # A served entry carries the timings of the call that computed it;
            # a hit did no first-stage work, so its stage times are absent and
            # health percentiles only ever see compute that happened.
            if not computed:
                stages = {name: value for name, value in stages.items() if not name.endswith('_ms')}
            stages = {**stages, 'first_stage_cached': not computed}
        return fusion, fusion_scores, dense_scores, stages

    @stage('reranking')
    def _rerank_head(self, query_text, fusion, stages, *, rerank):
        """Score the complete head once and retain session and degradation accounting.

        While the configured route cannot serve, an approved fallback scores the
        same complete head instead, when the request has time left for it.
        """
        texts = None
        scores = None
        reranker = None
        degradation = None
        if not (rerank and fusion and rerank_requested()):
            return scores, texts, reranker, degradation
        from daecore.inference.failures import TEMPORARY_ACCELERATOR_CODES
        from daecore.observability.rolling import SPEED_LIMITED_RERANKS, record_rerank_attempt

        started = time.perf_counter()
        pair_stats = {}
        with self.reranker.session() as (reranker, degradation):
            if reranker is not None:
                texts = self.result_rows.read_texts(fusion)
                scores, degradation = self._score_within_time(
                    query_text, fusion, texts=texts, reranker=reranker, stats=pair_stats,
                )
        if scores is None and degradation is not None and degradation.route_unavailable:
            texts = texts if texts is not None else self.result_rows.read_texts(fusion)
            with self.reranker.fallback_session(query_text) as fallback:
                if fallback is not None:
                    fallback_scores, _failure = self._score_within_time(
                        query_text, fusion, texts=texts, reranker=fallback, stats=pair_stats,
                    )
                    if fallback_scores is not None:
                        # A complete ranking supersedes this request's failure only.
                        scores, reranker, degradation = fallback_scores, fallback, None
        if reranker is not None:
            stages['rerank_ms'] = (time.perf_counter() - started) * 1000
            stages['reranked'] = len(scores) if scores else 0
            stages['cached_pairs'] = int(pair_stats.get('cached_pairs', 0))
            _profile_recall('search_rerank', stages['rerank_ms'])
            if scores:
                outcome = ('partial' if len(scores) < len(fusion) else
                           'cached' if stages['cached_pairs'] else 'served')
            else:
                outcome = str(getattr(degradation, 'code', 'rerank-failed'))
            record_rerank_attempt(outcome, stages['rerank_ms'],
                                  provider_fault=outcome not in {*TEMPORARY_ACCELERATOR_CODES, *SPEED_LIMITED_RERANKS})
        elif degradation is not None:
            # A failed load or open circuit still deprived this
            # request of ranking; it cannot disappear from health.
            stages.update(rerank_ms=(time.perf_counter() - started) * 1000, reranked=0, cached_pairs=0)
            record_rerank_attempt(str(degradation.code), stages['rerank_ms'],
                                  provider_fault=degradation.code not in {*TEMPORARY_ACCELERATOR_CODES,
                                                                          *SPEED_LIMITED_RERANKS})
        return scores, texts, reranker, degradation

    def _calibration_binding(self, reranker):
        return calibration_binding(reranker, self._effective_embedder_model())

    def _rank_snapshot(self, query_text, query_embedding, *, selection, query_variants=None, rerank=True,
                       canonical_revision=0):
        """One fixed fusion order and one complete reranker pass."""
        if not selection.exists(self.conn):
            return SearchResults()
        variants = _normalize_query_variant_pairs(query_text, query_embedding, query_variants)
        fusion, fusion_scores, dense_scores, stages = self._cached_first_stage(
            variants, selection, canonical_revision,
        )
        from daecore.retrieval.capacity import STRATEGY_ID

        stages = {**stages, 'dense_strategy': STRATEGY_ID, 'candidates': len(fusion)}
        fusion_ranks = {atom_id: rank for rank, atom_id in enumerate(fusion)}
        scores, texts, reranker, degradation = self._rerank_head(
            query_text, fusion, stages, rerank=rerank,
        )
        # A partial read ranks only the candidates it scored; the rest are never shown.
        ranked = sorted((atom for atom in fusion if atom in scores), key=lambda atom_id: -scores[atom_id]) \
            if scores else fusion
        results = SearchResults()
        results.rerank_degradation = degradation
        results.ranking_read = (len(scores), len(fusion)) if scores and len(scores) < len(fusion) else None
        results.stages = stages
        if scores:
            results.calibration_binding = self._calibration_binding(reranker)
        for rank, row in enumerate(self.result_rows.fetch(ranked, selection=selection, texts=texts)):
            atom_id = int(row['rowid'])
            result = self.result_rows.to_result(row, score=scores[atom_id] if scores else fusion_scores[atom_id])
            result['score_kind'] = 'rerank' if scores else 'rrf'
            result['dense_score'] = dense_scores.get(atom_id)
            result['hybrid_rank'] = fusion_ranks[atom_id]
            if scores:
                result['fused_rank'] = rank
                result['rerank_score'] = float(scores[atom_id])
            results.append(result)
        return results

    def hybrid_search(self, query_text, query_embedding, *, selection=None, top_k=50,
                      query_variants=None, memory_database=None, rerank=True):
        """Rank eligible texts; only evaluation disables reranking for its ablation."""
        selected = selection if selection is not None else ChunkSelection()
        result = self._rank_texts(
            query_text, query_embedding, selection=selected, query_variants=query_variants,
            memory_database=memory_database, rerank=rerank,
        )
        del result[top_k:]
        return result

    def fused_channel_search(self, query_text, query_embedding, *, channels,
                             query_variants=None, memory_database=None):
        """Retrieve once from the eligible union; channel labels never allocate slots."""
        selected = ChunkSelection.none()
        for channel in channels:
            selected |= channel.selection
        results = self._rank_texts(
            query_text, query_embedding, selection=selected, query_variants=query_variants,
            memory_database=memory_database,
        )
        out = FusedSearchResults({channel.name: [] for channel in channels})
        out.calibration_binding = results.calibration_binding
        out.memory_degradation = results.memory_degradation
        out.rerank_degradation = results.rerank_degradation
        out.ranking_read = results.ranking_read
        out.memory_observations = results.memory_observations
        out.stages = results.stages
        for result in results:
            name = 'memory' if result.get('memory_id') else 'corpus'
            out[name].append(result)
        return out

    @stage('search')
    def search(self, query_embedding, source_filter=None, max_results=50, threshold=None):
        """Dense-only inspection; reactive recall uses the complete ranking pipeline."""
        selected = ChunkSelection.source(source_filter) if source_filter else ChunkSelection()
        with self.read_snapshot():
            dense = self._dense_retrieve(query_embedding, max_results, selection=selected)
            scores = {atom_id: score for atom_id, score in dense if threshold is None or score >= threshold}
            return SearchResults([
                self.result_rows.to_result(row, score=scores[int(row['rowid'])])
                for row in self.result_rows.fetch(list(scores), selection=selected)
            ])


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

    # A bare question word ("When", "why") borrows its subject from an adjacent
    # clause, so it never becomes a search of its own. A bare question after a
    # `?` or `;` leaves its clause uncertain: keep the whole query. A bare word
    # from an "and <question word>" split keeps just its own question whole.
    def bare(part: str) -> bool:
        return wh_re.fullmatch(_clean_query_fragment(part)) is not None

    if len(fragments) > 1 and any(bare(fragment) for fragment in fragments):
        return [original]

    for fragment in fragments:
        parts = [fragment]
        if len(wh_re.findall(fragment)) >= 2:
            split = _re.split(r'\s+\band\s+(?=(?:' + '|'.join(_WH_WORDS) + r')\b)', fragment, flags=_re.I)
            if not any(bare(part) for part in split):
                parts = split
        for part in parts:
            if len(variants) >= max_variants:
                break
            _append_unique_variant(variants, seen, part)

    return variants[:max_variants]


@stage('query_embedding')
def query_variant_pairs(
    model,
    query_text: str,
    *,
    cache=None,
) -> list[tuple[str, Any]]:
    """Encode the original query and its subqueries in one role-aware batch."""
    variants = query_variants(query_text)
    if not variants:
        return []
    embedded = cache.embed(model, variants) if cache is not None else model.embed(variants, input_role='query')
    return list(zip(variants, embedded, strict=True))


def _normalize_query_variant_pairs(
    query_text,
    query_embedding,
    variants,
):
    out = []
    seen: set[str] = set()
    for text, embedding in chain(((query_text, query_embedding),), variants or ()):
        cleaned = ' '.join((text or '').strip().split())
        if not cleaned:
            continue
        key = _query_variant_key(cleaned)
        if key in seen:
            continue
        out.append((cleaned, embedding))
        seen.add(key)
        if len(out) == _QUERY_VARIANT_MAX:
            break
    if not out:
        out.append((query_text, query_embedding))
    return out
