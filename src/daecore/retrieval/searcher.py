"""
Evidence search over encrypted exact-text entries.

Two search modes:
  * `search(query_embedding, ...)` — exact dense cosine with a threshold filter,
    for callers that explicitly request the dense-only lane.
  * `hybrid_search(query_text, query_embedding, ...)` — native BM25 and one
    bounded dense block pass for all forms, RRF fusion, then optional reranking.

Result shape:
    {text, source, date, type, title, source_path, section_path, score}

`text` is the public result-field name for `chunks.content`.
"""
import hashlib
import json
import math
import sqlite3
import sys
import threading
import time
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import Any

from daecore import envconf
from daecore.memory.records.coordinates import governance
from daecore.observability import profile_io as _profile_io
from daecore.retrieval.channel_fusion import (
    RERANK_MAX,
    FusedSearchResults,
)
from daecore.retrieval.resource_budget import INDEX_PAGE_CACHE_KIB
from daecore.retrieval.selection import ChunkSelection
from daecore.storage.database import DB_ERRORS, DB_OPERATIONAL_ERRORS
from daecore.storage.index import connections, errors, metadata, model_policy, profiles
from daecore.storage.index.chunk_projection import decode_content_types, decode_posteriors
from daecore.storage.index.schema import drop_digest_storage


class SearchResults(list):
    """Ranked exact texts with their qualification and memory-read status."""

    __slots__ = ("calibration_binding", "memory_degradation", "rerank_degradation", "memory_records", "stages")

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.calibration_binding = None
        self.memory_degradation = None
        self.rerank_degradation = None
        self.memory_records = {}
        # Content-free stage evidence for the recall packet and health windows.
        self.stages = {}


class RetrievalStateChanged(RuntimeError):
    """Canonical projection changed repeatedly while retrieval was in flight."""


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


def _reranking_unserved() -> bool:
    """Whether the active execution profile registers no rerank realization.

    An unreadable profile reads as served: the searcher then looks cold to
    the warm-admission gate, which refuses once and starts the background
    warm whose `prepare_reranker` owns the profile's own error path.
    """
    try:
        from daecore.inference.profile import ModelRole, placement

        return not placement(ModelRole.RERANKING).served
    except Exception:  # noqa: BLE001 - the init path reports the profile fault
        return False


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
    from daecore.term import emit_line
    emit_line(line, stream=sys.stderr)

RRF_K_DEFAULT = 60  # Cormack 2009 — do not tune down without evidence.
_RERANK_MODES = frozenset({'replace', 'off'})

# Release reranker identity comes from model_policy.RERANKER_MODEL. Imported lazily
# inside the searcher to keep module imports cheap.

_QUERY_VARIANT_MAX = 3


_WH_WORDS = ("what", "why", "how", "where", "when", "who", "which")


def resolve_rerank_mode() -> str:
    """Return the one validated query-time reranker posture."""
    mode = str(envconf.get('DAECORE_RERANK_MODE')).strip().lower()
    if mode not in _RERANK_MODES:
        raise ValueError(
            'DAECORE_RERANK_MODE must be `replace` or `off`; '
            f'got {mode!r}'
        )
    return mode



@dataclass(frozen=True)
class RerankDegradation:
    """A recall that served fusion order because the reranker is degraded.

    Distinct from the designed fusion-only posture (a profile with no rerank
    realization is not degraded — it is the registered serving behavior):
    this records a realization that SHOULD serve but failed, with the shared
    circuit breaker's live state. Exposed as `rerank_degradation` so the
    response, health, and Doctor can mark the degradation instead of leaving
    it to a stderr line.
    """

    code: str  # generic reranker state or a specific accelerator cause
    reason: str

    @property
    def message(self) -> str:
        from daecore.inference.execution import accelerator_message

        cause = accelerator_message(self.code)
        if cause is not None:
            return f'{cause} Results keep hybrid fusion order.'
        return (
            f'{self.code}: reranking is degraded ({self.reason}); results '
            'keep hybrid fusion order.'
        )


def _is_finite_distance(value) -> bool:
    """Reject absent or non-finite native model scores before ordering."""
    if value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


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


class SemanticSearcher:
    """Hybrid retrieval over a Daecore SQLite index."""

    # Retry pacing after a reranker failure belongs to the ONE shared
    # circuit-breaker policy (`daecore.inference.profile`): bounded
    # cooldown between attempts, latched suspect after repeated consecutive
    # failures — never a caller-specific constant, and never a permanent
    # silent disable after one transient blip.

    # Class-level defaults so a searcher built without __init__ (test doubles
    # via __new__) still answers safely.
    _fusion_only_noted = False
    _rerank_degradation: RerankDegradation | None = None

    _announce_drift = True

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

    def exact_membership(self, query):
        """Native candidate membership inside this reader's current snapshot."""
        from daecore.retrieval.lexical import match_parameter, matching_query

        local = self._query_connections
        blocks = matching_query(lambda: self.conn, query, owner=getattr(local, 'dense_owner', None))
        return None if blocks is None else match_parameter(blocks)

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
    def read_snapshot(self, *, workspace_ids=None, include_memory=True, include_vectors=True):
        """Use one SQLite snapshot per query without serializing native inference.

        A query owns its read connection. Concurrent requests cannot commit or
        roll back each other's transactions on the shared searcher, and an
        outbox writer cannot change candidate text halfway through reranking.
        """
        if getattr(self._query_connections, 'connection', None) is not None:
            yield
            return
        from daecore._exclusive_lock import LockHeldError
        from daecore.memory.canonical.errors import MemoryQueryChanged
        from daecore.storage.database import ReadPoolUnavailable
        from daecore.storage.index.search_atoms import search_revision, withdrawal_revision

        readers = self.__dict__.get('_query_readers')
        if self.__dict__.get('_closed', False):
            raise RetrievalStateChanged('the searcher closed or is reloading')
        if readers is None:
            raise FileNotFoundError('the search index has not been built')
        changed = None
        try:
            from daecore.storage.index.payloads import payloads

            with readers.acquire() as connection, payloads(connection).lease():
                try:
                    connection.execute('BEGIN')
                    self._query_connections.connection = connection
                    self._query_connections.dense_owner = self._dense_cache_owner
                    try:
                        revision_scope = dict(workspace_ids=workspace_ids, include_memory=include_memory,
                                              include_vectors=include_vectors)
                        before = search_revision(connection, **revision_scope)
                        withdrawals = withdrawal_revision(connection, workspace_ids=workspace_ids,
                                                           include_memory=include_memory)
                        yield before
                    except (MemoryQueryChanged, RetrievalStateChanged, ReadPoolUnavailable) as exc:
                        # A canonical-store or policy change invalidates the
                        # result, not this handle after successful cleanup.
                        changed = exc
                    finally:
                        connection.rollback()
                        # An attachment shares the outer transaction and cannot
                        # be detached while SQLite still holds its read snapshot.
                        if any(row[1] == 'canonical_memory' for row in connection.execute('PRAGMA database_list')):
                            connection.execute('DETACH DATABASE canonical_memory')
                    after_withdrawals = withdrawal_revision(connection, workspace_ids=workspace_ids,
                                                             include_memory=include_memory)
                finally:
                    self._query_connections.connection = None
                    self._query_connections.dense_owner = None
        except (ReadPoolUnavailable, LockHeldError) as exc:
            if self._closed or readers is not self._query_readers:
                raise RetrievalStateChanged('the reader generation retired during acquisition') from exc
            if isinstance(exc, LockHeldError):
                raise ReadPoolUnavailable('shared retrieval cleanup is finishing; retry the request') from exc
            raise
        # SQLite already gave this call one consistent WAL snapshot. Later
        # additions and vector updates belong to the next request, whose cache
        # key observes their revision. Withdrawals must still stop an old
        # result from escaping. Canonical-memory and access changes retain
        # their separate cross-database checks.
        if changed is not None:
            raise changed
        if withdrawals != after_withdrawals:
            raise RetrievalStateChanged('searchable evidence was withdrawn during retrieval')
        if readers is not self.__dict__.get('_query_readers'):
            raise RetrievalStateChanged('the search index closed or reloaded during retrieval')



    def __init__(
        self,
        db_path,
        embedder_model: str | None = None,
        reranker_model: str | None = None,
        announce_drift: bool = True,
        generation: int | None = None,
    ):
        # Explicit `embedder_model` / `reranker_model` thread the
        # `Config.*` values through. `None` falls back to the env-time
        # `model_policy.EMBED_MODEL` / `model_policy.RERANKER_MODEL` for callers
        # that construct a searcher without a resolved Config.
        self.db_path = str(db_path)
        self.resolved_db_path = str(db_path)
        self.generation = generation
        self.index_config_hash: str | None = None
        self._embedder_model = embedder_model
        self._reranker_model = reranker_model
        self.conn: sqlite3.Connection | None = None
        self._reranker = None
        self._reranker_lock = threading.RLock()
        self._reranker_warm_lock = threading.Lock()
        self._reranker_active = 0
        # True only after one successful inference, not merely session
        # construction. Vulkan can defer substantial graph/provider work to
        # the first run, so object residency alone is not a truthful warmth
        # signal.
        self._reranker_warmed = False
        self._reranker_init_attempted = False
        self._reranker_failed_at: float | None = None
        # True when the active execution profile registers no rerank
        # realization: fusion order is then the served behavior, not a cold
        # or failed reranker. Read from the profile authority at construction
        # so a searcher republished after an index swap carries the answer
        # before `prepare_reranker` has run on it; that method refreshes it.
        # The answer cannot go stale inside one process: the activation
        # transaction stops the daemon before the profile record moves, so
        # no serving process outlives a profile change.
        self._reranker_unserved = _reranking_unserved()
        self._fusion_only_noted = False
        self._rerank_degradation: RerankDegradation | None = None
        self._drift: profiles.DriftReport | None = None
        self._announce_drift = announce_drift
        self._load()

    def _effective_embedder_model(self) -> str:
        return self._embedder_model or model_policy.EMBED_MODEL

    def _effective_reranker_model(self) -> str:
        return self._reranker_model or model_policy.RERANKER_MODEL

    @property
    def drift_report(self):
        """Read-path drift verdict from the last load (None if unloaded)."""
        return self._drift

    @property
    def rerank_degradation(self) -> RerankDegradation | None:
        """The live rerank degradation, or None when reranking is healthy or
        fusion-only is the profile's designed posture. Sticky while the shared
        breaker holds failures; cleared by the next successful rerank."""
        return self._rerank_degradation

    @property
    def reranker_status(self) -> str:
        """Observe warm, cold, fallback, or off without waiting for model work."""
        if self._reranker_failed_at is not None:
            return 'fallback'
        if self._reranker_warmed:
            return 'warm'
        if self._reranker_unserved or not self._rerank_requested():
            return 'off'
        return 'cold'

    def capacity(self):
        """Report the memory allowance and use owned by this reader."""
        from daecore.retrieval.dense import capacity_snapshot

        return capacity_snapshot(self._dense_cache_owner)

    def preload_search_state(self, *, should_stop=None, pace_seconds=0.0):
        """Warm this reader's share of the search cache before the first query.

        Blocks load in short batches, each under its own read snapshot, so
        the pass never holds one WAL snapshot open for its whole duration, and
        every entry takes the query path's key at the revision it was read.
        The pass ends early when this searcher reloads or closes. Returns
        content-free counts, or None when the dense lane is unusable.
        """
        if self.conn is None:
            return None
        import time
        from contextlib import contextmanager

        from daecore.retrieval import dense, lexical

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
            if self._drift is None or self._drift.bm25_usable:
                lexical._reader(lambda: local.connection, owner)
            if self._drift is not None and not self._drift.dense_usable:
                return None
            dimension = int(metadata.get_meta(self.conn, 'embedder_dim') or 0)
            if dimension <= 0:
                return None
        return dense.preload(snapshot, owner, dimension, should_stop=should_stop, on_batch=pace)


    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _load(self):
        self._closed = False
        self._drift = None
        # Resolve a logical index path to its installed generation before the
        # existence gate: the bare path may not exist under a pointer layout,
        # and bailing here would leave conn=None silently for a valid index.
        from daecore.storage.index.pointer import resolve_index_path
        p = resolve_index_path(Path(self.db_path))
        self.resolved_db_path = str(p)
        if not p.exists():
            self.conn = None
            self.index_config_hash = None
            return
        # Open the path resolved above, not the logical base again. A pointer
        # flip between those two operations must not relabel one searcher's
        # connection as a different generation.
        self.conn = connections.open_db_readonly(p, allow_wal=True)
        from daecore.storage.database import READ_PAGE_CACHE_KIB

        self.conn.execute(f'PRAGMA cache_size=-{READ_PAGE_CACHE_KIB}')
        # Read-only drift classification (never mutates — an earlier version
        # called the destructive `init_schema` here, so a plain `daecore search`
        # against an older index could silently DROP populated tables). Only a
        # truly unreadable index (no chunks table) refuses construction; every
        # other drift degrades to the surviving lane(s) rather than blacking out
        # retrieval a working lane could still answer. The dim + model come from
        # the configured embedder so the check matches the table.
        report = profiles.check_version_drift(
            self.conn,
            embed_dim=model_policy.infer_embed_dim(self._effective_embedder_model()),
            embedder_model=self._effective_embedder_model(),
            compatibility=embedding_compatibility_evidence(),
        )
        if report.refuse:
            self.conn.close()
            self.conn = None
            raise errors.SchemaMismatchError(report.message)
        try:
            self.index_config_hash = metadata.get_meta(self.conn, 'config_hash')
        except DB_ERRORS:
            # Ranking can still serve from a structurally valid index. The
            # response leaves this optional observation empty rather than
            # borrowing a hash from whichever generation is current later.
            self.index_config_hash = None
        self._drift = report
        if self.conn.payloads is not None:
            self.conn.payloads.pause()
        if report.degraded and self._announce_drift:
            # Loud like the reranker fallback — a degrade must never be silent.
            from daecore.term import emit_line
            emit_line(f"daecore: index degraded — {report.message}", stream=sys.stderr)

    def reload(self):
        """Re-open after an out-of-process reindex."""
        self.close()
        # A rebuild changes the corpus size the ceiling is judged against, so
        # the prior verdict says nothing about the new generation.
        self._load()

    def close(self):
        """Retire readers; active snapshots keep ownership until their calls end."""
        self._closed = True
        owner = self._dense_cache_owner
        owner.retired = True
        from daecore.retrieval.candidate_cache import ACTIVITY_BODIES, FIRST_STAGE
        from daecore.retrieval.dense import DENSE_CACHE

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
        """List of chunk dicts (eval harness consumer). Lazy: read once."""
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
                'date': r['date'],
                'type': r['type'],
                'title': r['title'],
                # Facet columns (NULL until the classifier populates them).
                'content_type': r['content_type'],
                'facet_confidence': r['facet_confidence'],
                'origin': r['origin'],
                'origin_subtype': r['origin_subtype'],
                'corpus_state': r['corpus_state'],
                # Per-document temporal stamp (NULL until ingest resolves one).
                'corpus_date': r['corpus_date'],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Reranker (lazy)
    # ------------------------------------------------------------------

    def prepare_reranker(self, *, cache_wait: bool = False):
        from daecore.inference.execution import request_lock

        with request_lock(self._reranker_lock, provider='GPU', availability_wait=False):
            # Retired sessions remain resident until their last in-flight call
            # returns. Loading a replacement sooner can double device memory.
            if self._reranker is None and self._reranker_active:
                return
            self._init_reranker_locked(cache_wait=cache_wait)

    def _init_reranker_locked(self, *, cache_wait: bool):
        # Retry pacing and suspect latching live in the shared breaker; this
        # method only distinguishes the DESIGNED fusion-only posture (the
        # active profile registers no rerank realization) from a degraded one.
        import time as _time

        from daecore.inference.profile import (
            ModelRole,
            breaker_snapshot,
            note_failure,
            placement,
            should_attempt,
        )
        if self._reranker_init_attempted:
            if self._reranker is not None:
                return
            if self._reranker_unserved:
                return
            if not should_attempt(ModelRole.RERANKING):
                return
            # Breaker allows a fresh attempt — fall through and retry.
        self._reranker_init_attempted = True
        rerank_placement = placement(ModelRole.RERANKING)
        self._reranker_unserved = not rerank_placement.served
        if not rerank_placement.served:
            # The registered serving behavior, not a failure: no breaker
            # accounting, no retry churn, no degradation record.
            if not self._fusion_only_noted:
                self._fusion_only_noted = True
                import sys as _sys
                detail = rerank_placement.detail
                print(
                    f"daecore: reranking is not served by the active "
                    f"execution profile ({detail}); serving fusion order",
                    file=_sys.stderr,
                )
            self._reranker = None
            self._reranker_warmed = False
            self._reranker_failed_at = None
            return
        if not should_attempt(ModelRole.RERANKING):
            snapshot = breaker_snapshot(ModelRole.RERANKING)
            self._reranker = None
            self._reranker_warmed = False
            self._reranker_failed_at = _time.monotonic()
            self._rerank_degradation = RerankDegradation(
                code='gpu_cooling' if snapshot.temporary else 'rerank-suspended',
                reason=snapshot.last_failure_reason or snapshot.state,
            )
            return
        try:
            # Use fully-qualified `daecore.*` imports. Bare `from indexer
            # import ...` works in editable / source-tree mode (cwd is on
            # sys.path) but silently fails under `pip install daecore`
            # — the `ModuleNotFoundError` would be swallowed by the
            # broad `except` below, leaving rerank invisibly disabled.
            from daecore.inference.providers import rerank_providers
            from daecore.inference.roles.lora_reranker import make_reranker
            self._reranker = make_reranker(
                providers=rerank_providers(),
                model_id=self._effective_reranker_model(),
                wait=False,
                cache_wait=cache_wait,
            )
            self._reranker_warmed = False
            self._reranker_failed_at = None
        except Exception as e:  # noqa: BLE001 untriaged
            # Log once instead of swallowing silently. Without the log,
            # a failed reranker init is invisible — fusion-only recall
            # measurably degrades but the failure mode is subtle.
            import sys as _sys
            reason = f'{type(e).__name__}: {e}'
            snapshot = note_failure(ModelRole.RERANKING, e)
            from daecore.inference.execution import accelerator_failure

            fault = accelerator_failure(e)
            if getattr(e, 'degradation_code', None) == (
                'reranker-provider-unavailable'
            ):
                print(
                    f"daecore: reranker skipped ({e}); serving fusion-only "
                    f"retrieval (breaker {snapshot.state})",
                    file=_sys.stderr,
                )
            else:
                print(
                    f"daecore: reranker init failed ({reason}); "
                    f"falling back to fusion-only retrieval "
                    f"(breaker {snapshot.state})",
                    file=_sys.stderr,
                )
            self._reranker = None
            self._reranker_warmed = False
            self._reranker_failed_at = _time.monotonic()
            self._rerank_degradation = RerankDegradation(
                code=fault.code if fault else 'rerank-failed', reason=reason,
            )

    @contextmanager
    def _reranker_session(self):
        """Retain one session for a call without locking native inference."""
        from daecore.inference.execution import AcceleratorError, request_lock
        from daecore.inference.profile import ModelRole, breaker_snapshot, should_attempt

        session = None
        try:
            with request_lock(self._reranker_lock, provider='GPU', availability_wait=False):
                self.prepare_reranker()
                session = self._reranker
                if session is not None and not should_attempt(ModelRole.RERANKING):
                    session = None
                    snapshot = breaker_snapshot(ModelRole.RERANKING)
                    self._rerank_degradation = RerankDegradation(
                        code='gpu_cooling' if snapshot.temporary else 'rerank-suspended',
                        reason=snapshot.last_failure_reason or snapshot.state,
                    )
                degradation = self._rerank_degradation if session is None else None
                if session is not None:
                    self._reranker_active += 1
        except AcceleratorError as exc:
            degradation = RerankDegradation(code=exc.code, reason=str(exc))
        try:
            yield session, degradation
        finally:
            if session is not None:
                with self._reranker_lock:
                    self._reranker_active -= 1

    def _reranker_failed(self, session, reason: str | BaseException, *, context: str | None = None) -> RerankDegradation:
        """Count a failed session once, even when several active calls fail."""
        from daecore.inference.execution import accelerator_failure
        from daecore.inference.profile import ModelRole, note_failure
        from daecore.inference.sessions.accelerator_worker import needs_session_rebuild

        fault = accelerator_failure(reason) if isinstance(reason, BaseException) else None
        detail = f'{type(reason).__name__}: {reason}' if isinstance(reason, BaseException) else reason
        if context:
            detail = f'{context}: {detail}'
        degradation = RerankDegradation(code=fault.code if fault else 'rerank-failed', reason=detail)
        with self._reranker_lock:
            if self._reranker is session:
                note_failure(ModelRole.RERANKING, reason, context=context)
                self._reranker_warmed = False
                if (fault is None or not fault.temporary
                        or needs_session_rebuild(fault, getattr(session, '_provider', None))):
                    self._reranker = None
                    self._reranker_warmed = False
                self._reranker_failed_at = time.monotonic()
                self._rerank_degradation = degradation
                print(
                    f'daecore: reranker failed ({detail}); returning fusion-order candidates',
                    file=sys.stderr,
                )
        return degradation

    def _reranker_succeeded(self, session) -> bool:
        from daecore.inference.profile import ModelRole, note_success

        with self._reranker_lock:
            # A late success cannot resurrect a session retired by another call.
            if self._reranker is session:
                note_success(ModelRole.RERANKING)
                self._reranker_warmed = True
                self._reranker_failed_at = None
                self._rerank_degradation = None
                return True
            return False

    def warm_reranker(self) -> bool:
        """Warm once without holding the status lock during native execution."""
        from daecore.inference.execution import request_lock

        with (request_lock(self._reranker_warm_lock, provider='GPU', availability_wait=False),
              self._reranker_session() as (session, _degradation)):
            if session is None:
                return False
            if self._reranker_warmed:
                return True
            try:
                batch_size = int(getattr(session, 'batch_size', 16))
                warmup_inputs = getattr(session, 'warmup_inputs', None)
                if callable(warmup_inputs):
                    query, passages = warmup_inputs(batch_size=batch_size)
                else:
                    query = 'warmup retrieval query'
                    passages = ['Warmup context passage for local retrieval inference.'] * batch_size
                scores = list(session.rerank(query, passages, batch_size=batch_size))
                if len(scores) != len(passages) or any(not _is_finite_distance(score) for score in scores):
                    raise ValueError('warmup probe returned invalid scores')
            except Exception as exc:  # noqa: BLE001 - model faults preserve fusion retrieval
                self._reranker_failed(session, exc, context='warmup probe failed')
                return False
            return self._reranker_succeeded(session)

    # ------------------------------------------------------------------
    # Retrieval primitives — return ordered lists of chunk rowids
    # ------------------------------------------------------------------

    def probe_memory_duplicate(self, content: str, embedder, *, on_embedding=None) -> tuple[str, float] | None:
        """Find the closest projected owned memory using raw dense similarity.

        Corpus rows cannot crowd a memory out of this ranking. The caller owns
        the already-resident embedder; empty memory membership skips inference.
        Canonical eligibility is rechecked by the memory writer before reuse.
        """
        selection = ChunkSelection.memory() & ChunkSelection("c.memory_id GLOB 'mem_*'")
        with self.read_snapshot(workspace_ids=()):
            if not selection.exists(self.conn):
                return None
            if self._drift is not None and not self._drift.dense_usable:
                raise RuntimeError('similarity vectors do not match the active model')
            embedding = next(iter(embedder.embed([content], input_role='passage')))
            if on_embedding is not None:
                on_embedding(embedding)
            dense = self._dense_retrieve(embedding, top_n=1, selection=selection)
            if not dense:
                raise RuntimeError('projected memories have no usable similarity vectors')
            rowid, cosine = dense[0]
            rows = self._fetch_rows([int(rowid)], selection=selection)
            memory_id = self._row_get(rows[0], 'memory_id') if rows else None
            return (memory_id, float(cosine)) if memory_id else None

    def _dense_retrieve(self, query_embedding, top_n, *, selection=None):
        return self._dense_retrieve_many([query_embedding], top_n, selection=selection)[0]

    def _dense_retrieve_many(self, query_embeddings, top_n, *, selection=None, stats=None, canonical_revision=0,
                             observe_capacity=True):
        """One eligible block read serves all query forms, including inspection."""
        if self.conn is None or top_n <= 0 or self._drift is not None and not self._drift.dense_usable:
            return [[] for _ in query_embeddings]
        from daecore.retrieval.dense import retrieve

        selected = selection if selection is not None else ChunkSelection()
        with self.read_snapshot():
            revision = ((selected.revision(self.conn, include_vectors=False), canonical_revision)
                        if type(canonical_revision) is int and canonical_revision >= 0 else None)
            return retrieve(self.conn, self._query_connections.dense_owner, query_embeddings, int(top_n), selected,
                            stats=stats, eligibility_revision=revision, observe_capacity=observe_capacity)

    def _lexical_retrieve_many(self, queries, *, selection, canonical_revision=0, stats=None, watched=()):
        """Share keyword posting reads across all forms inside the query snapshot."""
        if self._drift is not None and not self._drift.bm25_usable:
            return [[] for _ in queries]
        from daecore.retrieval.lexical import retrieve

        with self.read_snapshot():
            local = self._query_connections
            revision = ((selection.revision(self.conn, include_vectors=False), canonical_revision)
                        if type(canonical_revision) is int and canonical_revision >= 0 else None)
            return retrieve(lambda: local.connection, local.dense_owner, queries, selection,
                            eligibility_revision=revision, stats=stats, watched=watched)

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

    @staticmethod
    def _rerank_requested() -> bool:
        return resolve_rerank_mode() == 'replace'

    def _score_passages(self, query_text, atom_ids, *, reranker, stats=None):
        """One complete score vector, or this call's explicit degradation."""
        if not atom_ids:
            return {}, None
        placeholders = ','.join('?' for _ in atom_ids)
        rows = self.conn.execute(
            'SELECT atom_id, text_sha256_bytes FROM search_atoms INDEXED BY search_atom_hash_lookup '
            f'WHERE atom_id IN ({placeholders})',
            tuple(atom_ids),
        ).fetchall()
        from daecore.storage.index.payloads import read_text_payloads

        texts = read_text_payloads(self.conn, (row[1] for row in rows))
        by_id = {int(row[0]): (row[1].hex(), text) for row, text in zip(rows, texts, strict=True)}
        if len(by_id) != len(atom_ids):
            raise RuntimeError('ranked search text is missing from its query snapshot')
        passages = [by_id[atom_id][1] for atom_id in atom_ids]
        from daecore.inference.sequence_budget import RerankQueryOverflow
        from daecore.retrieval.candidate_cache import RERANK_SCORES

        score_stats = stats if stats is not None else {}
        try:
            scores = RERANK_SCORES.scores(reranker, query_text, [by_id[atom_id] for atom_id in atom_ids], stats=score_stats)
        except RerankQueryOverflow as exc:
            if exc.action != 'bypass':
                raise
            _profile_recall('search_rerank_query_overflow')
            degradation = RerankDegradation(
                code='rerank-query-overflow',
                reason=f'query has {exc.actual_tokens} content tokens; limit {exc.limit}',
            )
            print(
                f'daecore: reranker bypassed because the query has '
                f'{exc.actual_tokens} content tokens (limit {exc.limit}); '
                'returning fusion-order candidates', file=sys.stderr,
            )
            return None, degradation
        except Exception as exc:  # noqa: BLE001 - model failure keeps fusion order
            return None, self._reranker_failed(reranker, exc)
        if len(scores) != len(passages) or any(not _is_finite_distance(score) for score in scores):
            return None, self._reranker_failed(reranker, 'rerank returned an invalid score vector')
        if not score_stats.get('cached_pairs'):
            self._reranker_succeeded(reranker)
        return dict(zip(atom_ids, scores, strict=True)), None

    def _fetch_rows(self, atom_ids, *, selection=None):
        """Hydrate a bounded provenance page per selected text, in ranked order.

        All occurrences remain in the encrypted catalog. The packet names the
        complete count and exact text identity when its provenance page is short.
        Eligibility applies to every exposed reference, not just a representative.
        """
        if not atom_ids or self.conn is None:
            return []
        selected = selection if selection is not None else ChunkSelection()
        from daecore.storage.index.payloads import read_text_payloads

        placeholders = ','.join('?' for _ in atom_ids)
        atoms = self.conn.execute(
            'SELECT atom_id,text_sha256_bytes FROM search_atoms INDEXED BY search_atom_hash_lookup '
            f'WHERE atom_id IN ({placeholders})',
            tuple(int(atom) for atom in atom_ids),
        ).fetchall()
        texts = read_text_payloads(self.conn, (row[1] for row in atoms))
        text_by_atom = {int(row[0]): text for row, text in zip(atoms, texts, strict=True)}
        digest_by_atom = {int(row[0]): row[1] for row in atoms}
        if len(text_by_atom) != len(set(atom_ids)):
            raise RuntimeError('ranked search text is missing from its query snapshot')
        result = []
        for atom_id in atom_ids:
            references = self.conn.execute(
                'SELECT c.id, c.memory_id FROM search_occurrences c '
                f'WHERE c.atom_id=? AND ({selected.sql}) '
                "ORDER BY CASE WHEN c.memory_id GLOB 'mem_*' THEN 0 "
                'WHEN c.memory_id IS NOT NULL THEN 1 ELSE 2 END, c.id LIMIT 8',
                (int(atom_id), *selected.parameters),
            ).fetchall()
            if not references:
                raise RuntimeError('ranked search text has no eligible canonical occurrence')
            if references[0]['memory_id'] is not None and not any(row['memory_id'] is None for row in references):
                corpus_reference = self.conn.execute(
                    'SELECT c.id, c.memory_id FROM search_occurrences c '
                    f'WHERE c.atom_id=? AND c.memory_id IS NULL AND ({selected.sql}) '
                    'ORDER BY c.id LIMIT 1', (int(atom_id), *selected.parameters),
                ).fetchone()
                if corpus_reference is not None:
                    # Presentation of one shared text retains both authorities.
                    # This changes references only, never candidates or rank.
                    references = [*references[:7], corpus_reference]
            # Select the bounded reference page before reading wide payloads.
            # A common passage may have millions of occurrences; only this
            # page needs its full canonical provenance and facet data decoded.
            ids = [row['id'] for row in references]
            placeholders = ','.join('?' for _ in ids)
            by_id = {row['id']: row for row in self.conn.execute(
                'SELECT c.rowid AS chunk_rowid, c.* FROM chunks c '
                f'WHERE c.id IN ({placeholders}) AND ({selected.sql})',
                (*ids, *selected.parameters),
            )}
            if len(by_id) != len(ids):
                raise RuntimeError('ranked search text has no eligible canonical occurrence')
            rows = [by_id[chunk_id] for chunk_id in ids]
            digest = digest_by_atom[int(atom_id)]
            if any(row['content_ref_bytes'] != digest for row in rows):
                raise RuntimeError('ranked search text differs from its canonical occurrence')
            count = int(self.conn.execute(
                'SELECT count(*) FROM search_occurrences c '
                f'WHERE c.atom_id=? AND ({selected.sql})', (int(atom_id), *selected.parameters),
            ).fetchone()[0])
            representative = drop_digest_storage(dict(rows[0]))
            representative.pop('content_ref')
            representative['text_sha256'] = digest.hex()
            representative['content'] = text_by_atom[int(atom_id)]
            representative['rowid'] = int(atom_id)
            representative['provenance_count'] = count
            representative['provenance'] = [
                {key: row[key] for key in (
                    'id', 'memory_id', 'workspace_id', 'source', 'source_path', 'section_path',
                    'qrel_target_id', 'atom_identity', 'content_revision_id',
                    'revision_occurrence_id', 'correction_revision_identity',
                )}
                for row in rows
            ]
            result.append(representative)
        return result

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
        # Minimal synthetic rows (and pre-facet callers) omit the origin
        # column entirely — degrade governance to None like any other
        # nullable facet instead of raising out of the whole search. Chunk
        # rows are never revalidated on read, so a malformed origin degrades
        # the same way: one malformed row must not take down every recall.
        try:
            row_governance = governance(origin).value if origin is not None else None
        except ValueError:
            row_governance = None
        return {
            'chunk_id': row['id'],
            'search_text_id': self._row_get(row, 'text_sha256'),
            'provenance': self._row_get(row, 'provenance') or [],
            'provenance_count': self._row_get(row, 'provenance_count') or 1,
            'text': row['content'],
            'content': row['content'],
            # The leading title and heading frame the parser prepended, which
            # recall shows as metadata rather than inside the excerpt.
            'header_length': self._row_get(row, 'header_length') or 0,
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
            # The scores' producing identity: presentation reads a label only
            # from the classifier this installation runs.
            "classifier_version": self._row_get(row, "classifier_version"),
            "tau_version": self._row_get(row, "tau_version"),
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
            "correction_revision_identity": self._row_get(row, "correction_revision_identity"),
            "workspace_id": self._row_get(row, "workspace_id"),
            "origin": origin,
            "origin_subtype": origin_subtype,
            "governance": row_governance,
            "corpus_state": self._row_get(row, "corpus_state"),
            "invalid_at": self._row_get(row, "invalid_at"),
            "corpus_date": self._row_get(row, "corpus_date"),
            "score": float(score) if score is not None else None,
        }

    def _rank_texts(self, query_text, query_embedding, *, selection, query_variants=None,
                   memory_backend=None, rerank=True):
        from daecore.memory.canonical.errors import (
            MemoryQueryChanged,
            MemoryStoreIntegrityError,
            MemoryStoreReadError,
        )
        from daecore.memory.consent import consent_state
        from daecore.memory.policy import memory_context_filter_reason
        from daecore.storage.database import EncryptedDbUnavailable, ReadPoolUnavailable

        # An enclosing query owns its retry, including disclosure and hydration.
        attempts = 1 if getattr(self._query_connections, 'connection', None) is not None else 2
        for attempt in range(attempts):
            try:
                memory_snapshot = (
                    memory_backend.query_snapshot() if memory_backend is not None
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
                    memory_fault = False
                    if memory_reader is not None:
                        from daecore.memory.policy import canonical_selection_sql

                        eligible, parameters = canonical_selection_sql(
                            consent, current=True, database='canonical_memory',
                        )
                        selected &= ChunkSelection(
                            'c.memory_id IS NULL OR EXISTS ('
                            'SELECT 1 FROM canonical_memory.record_queries r '
                            'WHERE r.id=c.memory_id AND (' + eligible + ') '
                            'AND r.content_sha256=(SELECT lower(hex(a.text_sha256_bytes)) '
                            'FROM chunk_search_atoms reference JOIN search_atoms a '
                            'INDEXED BY search_atom_hash_lookup ON a.atom_id=reference.atom_id '
                            'WHERE reference.chunk_id=c.id))', parameters,
                        )
                    result = self._rank_snapshot(
                        query_text, query_embedding, selection=selected, query_variants=query_variants,
                        rerank=rerank,
                        canonical_revision=(getattr(memory_reader, 'snapshot_revision', None)
                                            if memory_reader is not None else 0),
                    )
                    if memory_reader is not None:
                        readable = []
                        for row in result:
                            memory_id = row.get('memory_id')
                            if memory_id is not None:
                                try:
                                    record = memory_reader.get_record(memory_id)
                                except MemoryStoreIntegrityError:
                                    record = None
                                except DB_ERRORS as exc:
                                    raise MemoryStoreReadError('a canonical memory could not be read') from exc
                                if (
                                    record is None or record.content != row['text']
                                    or memory_context_filter_reason(record, consent=consent) is not None
                                ):
                                    memory_fault = True
                                    # A bad memory payload cannot erase a
                                    # valid file occurrence of this SAME
                                    # ranked text. Keep its score and rank;
                                    # no new text enters the candidate set.
                                    corpus_selection = selected & ChunkSelection.corpus()
                                    atom = self.conn.execute(
                                        'SELECT atom_id FROM search_atoms WHERE text_sha256_bytes=? AND '
                                        + corpus_selection.atom_predicate('search_atoms.atom_id'),
                                        (bytes.fromhex(row['search_text_id']), *corpus_selection.parameters),
                                    ).fetchone()
                                    corpus_rows = self._fetch_rows(
                                        [atom[0]], selection=corpus_selection,
                                    ) if atom is not None else []
                                    if corpus_rows:
                                        readable.append({
                                            **row, **self._to_result(corpus_rows[0], score=row['score']),
                                        })
                                    continue
                                result.memory_records[memory_id] = record
                            readable.append(row)
                        result[:] = readable
                    if memory_fault:
                        result.memory_degradation = 'memory_record_unreadable'
                    if memory_reader is not None and consent_state() != consent:
                        raise RetrievalStateChanged('memory source consent changed during retrieval')
                return result
            except (RetrievalStateChanged, MemoryQueryChanged, ReadPoolUnavailable):
                if attempt + 1 == attempts:
                    raise

    def _first_stage(self, variants, *, selection, canonical_revision=0):
        """Dense and lexical lanes per form, fused once into the fixed head."""
        rankings = []
        dense_scores = {}
        stages = {'query_forms': len(variants)}
        started = time.perf_counter()
        dense_stats = {}
        dense_forms = self._dense_retrieve_many([embedding for _, embedding in variants], RERANK_MAX,
                                                selection=selection, stats=dense_stats, canonical_revision=canonical_revision,
                                                observe_capacity=False)
        stages['dense_ms'] = (time.perf_counter() - started) * 1000
        stages.update(population=dense_stats.get('population'), eligible_texts=dense_stats.get('eligible_texts'),
                      head=dense_stats.get('head'))
        _profile_recall('search_dense', stages['dense_ms'])
        started = time.perf_counter()
        lexical_stats = {}
        watched = tuple(dict.fromkeys(atom for form in dense_forms for atom, _ in form))
        lexical_forms = self._lexical_retrieve_many([text for text, _ in variants], selection=selection,
                                                     canonical_revision=canonical_revision, stats=lexical_stats,
                                                     watched=watched)
        # The native reader competes for the same cache as vector codes and
        # rows. Count shared masks once and record one combined observation.
        if 'codes_epoch' in dense_stats:
            from daecore.retrieval.dense import _observe_working_set

            working = (dense_stats['working_set_bytes'] - dense_stats['mask_bytes']
                       + max(dense_stats['mask_bytes'], lexical_stats.get('mask_bytes', 0))
                       + lexical_stats.get('reader_bytes', 0))
            _observe_working_set(self._query_connections.dense_owner, working, dense_stats['codes_epoch'])
            stages['working_set_bytes'] = working
            stages['lexical_peak_bytes'] = lexical_stats.get('peak_reader_bytes', 0)
        stages['lexical_ms'] = (time.perf_counter() - started) * 1000
        _profile_recall('search_bm25', stages['lexical_ms'])
        for lexical, dense in zip(lexical_forms, dense_forms, strict=True):
            rankings.extend(([(atom, rank) for atom, _, rank in lexical],
                             [(atom, rank) for rank, (atom, _) in enumerate(dense, 1)]))
            for atom_id, score in dense:
                dense_scores[atom_id] = max(score, dense_scores.get(atom_id, score))
        fusion_scores = self._rrf_scores(rankings)
        fusion = list(fusion_scores)[:RERANK_MAX]
        return (fusion, {atom: fusion_scores[atom] for atom in fusion},
                {atom: dense_scores[atom] for atom in fusion if atom in dense_scores}, stages)

    def _rank_snapshot(self, query_text, query_embedding, *, selection, query_variants=None, rerank=True,
                       canonical_revision=0):
        """One fixed top-50 fusion order and one complete reranker pass."""
        if not selection.exists(self.conn):
            return SearchResults()
        variants = _normalize_query_variant_pairs(query_text, query_embedding, query_variants)
        owner = getattr(self._query_connections, 'dense_owner', None)
        watermark = selection.revision(self.conn)
        # Zero means no canonical reader. An attached reader with an unknown
        # revision must recompute eligibility and candidates on every request.
        if (owner is None or watermark is None
                or self._drift is not None and not self._drift.bm25_usable
                or type(canonical_revision) is not int or canonical_revision < 0):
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
                                profile={'depth': RERANK_MAX, 'rrf_k': RRF_K_DEFAULT}),
                load, first_stage_size,
            )
            # A served entry carries the timings of the call that computed it;
            # a hit did no first-stage work, so its stage times are absent and
            # health percentiles only ever see compute that happened.
            if not computed:
                stages = {name: value for name, value in stages.items() if not name.endswith('_ms')}
            stages = {**stages, 'first_stage_cached': not computed}
        from daecore.retrieval.capacity import STRATEGY_ID

        stages = {**stages, 'dense_strategy': STRATEGY_ID, 'candidates': len(fusion)}
        fusion_ranks = {atom_id: rank for rank, atom_id in enumerate(fusion)}
        scores = None
        reranker = None
        degradation = None
        if rerank and fusion and self._rerank_requested():
            from daecore.inference.execution import TEMPORARY_ACCELERATOR_CODES
            from daecore.observability.rolling import record_rerank_attempt

            started = time.perf_counter()
            with self._reranker_session() as (reranker, degradation):
                if reranker is not None:
                    pair_stats = {}
                    scores, degradation = self._score_passages(query_text, fusion, reranker=reranker, stats=pair_stats)
                    stages['rerank_ms'] = (time.perf_counter() - started) * 1000
                    stages['reranked'] = len(fusion)
                    stages['cached_pairs'] = int(pair_stats.get('cached_pairs', 0))
                    _profile_recall('search_rerank', stages['rerank_ms'])
                    if scores:
                        outcome = 'cached' if stages['cached_pairs'] else 'served'
                    else:
                        outcome = str(getattr(degradation, 'code', 'rerank-failed'))
                    record_rerank_attempt(outcome, stages['rerank_ms'],
                                          provider_fault=outcome not in TEMPORARY_ACCELERATOR_CODES)
                elif degradation is not None:
                    # A failed load or open circuit still deprived this
                    # request of ranking; it cannot disappear from health.
                    stages.update(rerank_ms=(time.perf_counter() - started) * 1000, reranked=0, cached_pairs=0)
                    record_rerank_attempt(str(degradation.code), stages['rerank_ms'],
                                          provider_fault=degradation.code not in TEMPORARY_ACCELERATOR_CODES)
        ranked = sorted(fusion, key=lambda atom_id: -scores[atom_id]) if scores else fusion
        results = SearchResults()
        results.rerank_degradation = degradation
        results.stages = stages
        if scores:
            from daecore.inference.model.registry import embed_model_fingerprint
            from daecore.retrieval.prefix_selection import CalibrationBinding

            model_sha = getattr(reranker, 'model_manifest_sha256', None)
            runtime_sha = getattr(reranker, 'serving_realization_sha256', None)
            contract_sha = getattr(reranker, 'ranking_contract_sha256', None)
            if model_sha and runtime_sha and contract_sha:
                from daecore.retrieval.dense import ranking_policy
                from daecore.retrieval.lexical import ranking_policy as lexical_policy

                policy = {
                    'reranker_contract': contract_sha,
                    'embedder': embed_model_fingerprint(self._effective_embedder_model()),
                    'text_identity': 'exact-utf8', 'lexical': lexical_policy(),
                    'eligibility': 'current-canonical-before-limit',
                    'dense': ranking_policy(),
                    'first_stage_depth': RERANK_MAX, 'rrf_k': RRF_K_DEFAULT,
                    'query_forms': _QUERY_VARIANT_MAX,
                }
                results.calibration_binding = CalibrationBinding(
                    model_sha, runtime_sha,
                    hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
                )
        for rank, row in enumerate(self._fetch_rows(ranked, selection=selection)):
            atom_id = int(row['rowid'])
            result = self._to_result(row, score=scores[atom_id] if scores else fusion_scores[atom_id])
            result['score_kind'] = 'rerank' if scores else 'rrf'
            result['dense_score'] = dense_scores.get(atom_id)
            result['hybrid_rank'] = fusion_ranks[atom_id]
            if scores:
                result['fused_rank'] = rank
                result['rerank_score'] = float(scores[atom_id])
            results.append(result)
        return results

    def hybrid_search(self, query_text, query_embedding, *, selection=None, top_k=50,
                      query_variants=None, memory_backend=None, rerank=True):
        """Rank eligible texts; only evaluation disables reranking for its ablation."""
        selected = selection if selection is not None else ChunkSelection()
        result = self._rank_texts(
            query_text, query_embedding, selection=selected, query_variants=query_variants,
            memory_backend=memory_backend, rerank=rerank,
        )
        del result[top_k:]
        return result

    def fused_channel_search(self, query_text, query_embedding, *, channels,
                             query_variants=None, memory_backend=None):
        """Retrieve once from the eligible union; channel labels never allocate slots."""
        selected = ChunkSelection.none()
        for channel in channels:
            selected |= channel.selection
        results = self._rank_texts(
            query_text, query_embedding, selection=selected, query_variants=query_variants,
            memory_backend=memory_backend,
        )
        out = FusedSearchResults({channel.name: [] for channel in channels})
        out.calibration_binding = results.calibration_binding
        out.memory_degradation = results.memory_degradation
        out.rerank_degradation = results.rerank_degradation
        out.memory_records = results.memory_records
        out.stages = results.stages
        for result in results:
            name = 'memory' if result.get('memory_id') else 'corpus'
            out[name].append(result)
        return out

    def search(self, query_embedding, source_filter=None, max_results=50, threshold=None):
        """Dense-only inspection; reactive recall uses the complete ranking pipeline."""
        selected = ChunkSelection.source(source_filter) if source_filter else ChunkSelection()
        with self.read_snapshot():
            dense = self._dense_retrieve(query_embedding, max_results, selection=selected)
            scores = {atom_id: score for atom_id, score in dense if threshold is None or score >= threshold}
            return SearchResults([
                self._to_result(row, score=scores[int(row['rowid'])])
                for row in self._fetch_rows(list(scores), selection=selected)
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
