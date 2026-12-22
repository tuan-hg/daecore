"""Resumable, windowed construction of one unserved index generation."""
from __future__ import annotations

import json
import sys
import time
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path

from daecore import exception_text, file_probe, term
from daecore.config import Config
from daecore.memory.canonical.erasure_ledger import ErasureAuthorityError
from daecore.retrieval import embedders
from daecore.retrieval.build import residency as build_residency
from daecore.retrieval.build import results, state
from daecore.retrieval.build.contract import BuildSemanticContract
from daecore.retrieval.build.identity import stamp_index_identity
from daecore.retrieval.build.memory import (
    MemoryProjectionCleanupError,
    MemoryProjectionMetrics,
    clear_projected_memory_rows,
    project_memory_records,
)
from daecore.retrieval.build.metrics import (
    LAST_CANDIDATE_BUILD_METRICS_META,
    BuildMetrics,
)
from daecore.retrieval.build.state import (
    finalize_build_state,
)
from daecore.retrieval.build.workspace_progress import report_memory_search
from daecore.storage.index import connections as _connections
from daecore.storage.index import (
    errors,
    metadata,
)


def _open_serving_cache(path: Path, *, metadata_only: bool = False):
    """Read committed serving metadata without admitting its format for writes."""
    try:
        return _connections.open_db_readonly(path, allow_wal=True, metadata_only=metadata_only)
    except errors.SchemaMismatchError:
        if metadata_only:
            raise
        # Reusable payloads are optional build inputs. Keep metadata for the
        # source-loss checks even when those payloads need rebuilding.
        return _connections.open_db_readonly(path, allow_wal=True, metadata_only=True)


def serving_vectors_compatible(serving, contract: BuildSemanticContract, *, for_reuse: bool = False) -> bool:
    """Check the model and vector storage. Only a whole-index copy needs the scope-specific codes."""
    if serving is None:
        return False
    from daecore.storage.index.search_atoms import chunk_vector_relation

    try:
        chunk_vector_relation(serving, for_reuse=True)
    except errors.SchemaMismatchError:
        return False
    from daecore.storage.index.chunk_projection import vector_schema_matches

    if not vector_schema_matches(serving, contract.embedder_dim, for_reuse=for_reuse):
        return False
    return (
        metadata.get_meta(serving, "embedder_model") == contract.embedder_model
        and metadata.get_meta(serving, "embedder_dim") == str(contract.embedder_dim)
        and metadata.get_meta(serving, "embedder_max_seq")
        == str(contract.embedder_max_seq)
        and metadata.get_meta(serving, "embedding_semantic_sha256")
        == contract.embedding_sha256
    )


def _erasure_admitted_batches(root_config: Config, store, batches):
    """Drop records the permanent erasure authority fences from projection.

    A projection built from an intact canonical store never sees a refusal —
    completed erasures already deleted their rows — so this seam exists for
    the state it must make impossible: a canonical store replaced or replayed
    around the ordinary admission gates must still fail to republish erased
    memory through the index. An unreadable or rolled-back ledger fails the
    build rather than serving markers as absent.
    """
    from daecore.memory.canonical.erasure_ledger import (
        daecore_home_for,
        erasure_admission,
    )

    snapshot = erasure_admission(
        daecore_home_for(root_config),
        generation_floor=store.database.erasure_generation_floor(),
        key_config=root_config,
    )
    for batch in batches:
        if snapshot.marker_count == 0:
            yield batch
            continue
        yield list(snapshot.filter_records(batch).admitted)


def _project_memories(
    conn,
    *,
    serving,
    root_config: Config,
    contract: BuildSemanticContract,
    embedder,
    now_epoch: int,
    reuse_inference_artifacts: bool,
) -> MemoryProjectionMetrics:
    from daecore.memory.citation_upkeep import workspace_roots
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError

    cache_source = (
        serving
        if reuse_inference_artifacts
        and serving_vectors_compatible(serving, contract, for_reuse=True)
        else None
    )
    store = None
    try:
        # Projection is an observer of canonical memory, never its creator.
        # A fresh installation with no owned memory contributes an empty
        # projection and must not create store.enc as a side effect of refresh.
        store = MemoryStore(root_config, create=False)
        started = time.monotonic()
        with term.Progress("Indexing memories", None, tally="indexed", heading=("Memory search", None),
                           settle=False, stream=sys.stderr) as progress:
            projected = project_memory_records(
                conn,
                serving=cache_source, citation_roots=workspace_roots(store=store),
                # `include_inactive=True` hands the projector EVERY record; `_projectable`,
                # one layer down, admits current records whose source is consented.
                record_batches=_erasure_admitted_batches(
                    root_config,
                    store,
                    store.iter_record_batches(
                        include_inactive=True, batch_size=256,
                    ),
                ),
                embedder=embedder,
                embedder_factory=lambda: embedders.make_embedder(
                    providers=embedders.embedder_providers(),
                    model_id=contract.embedder_model,
                ),
                embed_batch_size=embedders.EMBED_BATCH_SIZE,
                now_epoch=now_epoch,
                files=store.database,
                on_progress=lambda counts: progress.update(counts.projected),
            )
        report_memory_search(projected.projected, time.monotonic() - started, stream=sys.stderr)
        return projected
    except StoreNotProvisionedError:
        clear_projected_memory_rows(conn)
        return MemoryProjectionMetrics(projected=0, reused=0, embedded=0)
    except MemoryProjectionCleanupError:
        # Publishing an older projection is less safe than omitting memory
        # rows. If cleanup itself failed, the candidate must not advance.
        raise
    except ErasureAuthorityError:
        # The erasure-admission gate refusing is the tamper signal it exists
        # to raise (rolled-back ledger, unreadable erasure state). Degrading
        # to a memory-less publish would hide exactly that signal and report
        # a successful refresh over a store that cannot prove its erasures —
        # the build must fail instead.
        raise
    except Exception as exc:  # noqa: BLE001 - fail-soft only after stale rows clear
        clear_projected_memory_rows(conn)
        term.step(
            "warn",
            "Memory projection skipped",
            detail=(
                f"{exc}; memory recall uses lexical fallback until the next refresh"
            ),
            stream=sys.stderr,
        )
        return MemoryProjectionMetrics(
            projected=0,
            reused=0,
            embedded=0,
            degraded=True,
            error_type=exception_text.type_name(exc),
        )
    finally:
        # Close the projection's store handle; a leaked SQLCipher connection
        # keeps store.enc open, which on Windows blocks later file operations.
        if store is not None:
            store.close()


@dataclass(frozen=True)
class CandidateRun:
    """What the phases of one candidate build share once its databases are open."""

    root_config: Config
    workspace_count: int
    contract: BuildSemanticContract
    metrics: BuildMetrics
    conn: object
    serving: object | None
    watermark: metadata.IndexWatermark
    reuse_inference_artifacts: bool


    def finish(self, *, embedder, count, seconds, scoped, checkpoint, corpus_proof, decision, reader_rules,
               close_projections, window):
        """Finish memory projection, verify the sealed documents and return the recorded build results."""
        checkpoint()
        memory = None if scoped else _project_candidate_memories(self, embedder)
        close_projections()
        if window is not None:
            with self.metrics.measure('memory'):
                memory = _reconcile_writes(self, window, memory, embedder)
                window.discard(self.serving, self.root_config.index_path, self.conn)
        checkpoint()
        embedded = _Embedded(embedder, count, seconds)
        if corpus_proof is not None and state.corpus_payload_sha256(self.conn) != corpus_proof:
            raise state.BuildStateIntegrityError("the candidate's documents changed after its proof read them")
        _seal_candidate(self, memory=memory, embedded=embedded, decision=decision, reader_rules=reader_rules)
        term.step('ok', 'Corpus checked', detail=f'{term.count(count, "passage text")} embedded', stream=sys.stderr)
        return _candidate_result(self, memory=memory, embedded=embedded)


def _reconcile_writes(run, window, memory, embedder):
    """Replay only identities acknowledged by the serving worker before sealing.

    Never copy the old index's text, vectors or consent decisions into the new
    generation. A cold build may be replacing its model. A failed reconciliation
    leaves the old pointer and the unsealed candidate available for recovery.
    """
    from contextlib import closing
    from dataclasses import replace
    from itertools import batched, chain

    from daecore.memory.index_projection import project_selected, remove_record
    from daecore.memory.projection_readback import (
        verify_projection_absent,
        verify_selected_projection,
    )
    from daecore.memory.store import MemoryStore
    from daecore.retrieval.build.memory import _projectable

    target = run.conn
    fork = state.read_ledger_handoff(target).fork
    final_revision = metadata.get_meta(run.serving, 'search_revision')
    changes = window.changes(run.serving, fork['search_revision'], final_revision)
    first = next(changes, None)
    if first is None:
        return memory
    if memory.degraded:
        raise MemoryProjectionCleanupError('a degraded rebuild cannot replace live memory updates')

    from daecore.memory.citation_upkeep import workspace_roots
    from daecore.memory.consent import consent_state

    embedded = 0

    def count_embedding(done, _total):
        nonlocal embedded
        embedded += done
        run.metrics.memory_vectors_embedded += done

    def check(records):
        if records:
            verify_selected_projection(target, records, dimensions=run.contract.embedder_dim, citation_roots=roots)

    with closing(MemoryStore(run.root_config, create=False)) as store:
        roots = workspace_roots(store=store)
        consent = consent_state()
        try:
            for part in batched(chain([first], changes), 64):
                ids = list(dict.fromkeys(part))
                records = [r for key in ids if (r := store.get(key)) is not None]
                admitted, = _erasure_admitted_batches(run.root_config, store, [records])
                live = _projectable(admitted, consent=consent)
                missing = set(ids) - {r.id for r in live}
                target.execute('BEGIN')
                for key in missing:
                    remove_record(target, key)
                if missing:
                    verify_projection_absent(target, missing)
                # The live drainer embeds one save at a time. Preserve that shape for
                # late arrivals. Earlier saves can reuse the candidate's own vectors.
                for record in live:
                    project_selected(target, [record], embedder=embedder, citation_roots=roots,
                                     on_embed=count_embedding)
                # The index commit prepares lexical entries before checking coverage.
                target.commit(before_publish=lambda records=live: check(records))
            state.record_projection_revision(target, fork, final_revision)
            projected = target.execute('SELECT COUNT(*) FROM chunks WHERE memory_id IS NOT NULL').fetchone()[0]
            target.commit()
        except BaseException:
            target.rollback()
            raise
    return replace(memory, projected=projected, embedded=memory.embedded + embedded)


def open_serving(
    serving_path: Path | None,
    *,
    reuse_inference_artifacts: bool,
    connections: ExitStack,
) -> tuple[object | None, bool]:
    """Open the serving generation if there is one, and say whether its payloads stay reusable."""
    if serving_path is None or not file_probe.path_exists(serving_path):
        return None, reuse_inference_artifacts
    serving = _open_serving_cache(serving_path, metadata_only=not reuse_inference_artifacts)
    if serving is None:
        return None, reuse_inference_artifacts
    connections.callback(serving.close)
    if reuse_inference_artifacts and serving.payloads is None:
        term.step('warn', 'Stored retrieval payloads cannot be reused; rebuilding from sources and canonical memory', stream=sys.stderr)
        return serving, False
    return serving, reuse_inference_artifacts


def serving_can_seed(serving, serving_path: Path, target_encryption_key: bytes | None) -> bool:
    """Whether a copy of the serving generation can start this candidate."""
    from daecore.storage.index.document_schema import document_schema_faults
    from daecore.storage.index.lexical import require_coverage
    from daecore.storage.index.payloads import retention_schema_faults
    from daecore.storage.index.schema import current_layout_fault

    if current_layout_fault(serving):
        return False
    required = {'vec_chunks', 'lexical_pages', 'search_atoms'}
    tables = {row[0] for row in serving.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if (
        not required <= tables or 'build_manifest' in tables
        or retention_schema_faults(serving) or document_schema_faults(serving)
    ):
        return False
    try:
        require_coverage(serving)
    except errors.SchemaMismatchError:
        return False
    if target_encryption_key is None:
        return True
    from daecore.storage.index.key import key_for_open

    return target_encryption_key == key_for_open(logical_base=serving_path, resolved_path=serving_path)


def open_candidate(
    candidate_path: Path,
    serving,
    serving_path: Path | None,
    *,
    may_seed: bool,
    target_encryption_key: bytes | None,
    connections: ExitStack,
) -> tuple[object, bool]:
    """Open the candidate, first copying the serving generation when it can start one."""
    seeded = (
        may_seed and not file_probe.path_exists(candidate_path) and serving is not None
        and serving_can_seed(serving, serving_path, target_encryption_key)
    )
    if seeded:
        _connections.snapshot_index_copy(serving_path, candidate_path)
    return connections.enter_context(
        closing(_connections.open_db(candidate_path, encryption_key=target_encryption_key)),
    ), seeded


@dataclass(frozen=True)
class _Embedded:
    """The corpus embedding pass: its embedder, which later phases reuse, and what it did."""

    embedder: object
    count: int
    seconds: float

    @property
    def ms_per_chunk(self) -> float | None:
        return self.seconds * 1000 / self.count if self.count else None


def _project_candidate_memories(run: CandidateRun, embedder) -> MemoryProjectionMetrics:
    from daecore.testing.crashpoints import crashpoint

    crashpoint("build-corpus-complete")
    with run.metrics.measure("memory"):
        memory = _project_memories(
            run.conn,
            serving=run.serving,
            root_config=run.root_config,
            contract=run.contract,
            embedder=embedder,
            now_epoch=run.watermark.epoch,
            reuse_inference_artifacts=run.reuse_inference_artifacts,
        )
    crashpoint("build-memory-projection-committed")
    run.metrics.memory_vectors_reused += memory.reused
    run.metrics.memory_vectors_embedded += memory.embedded
    return memory


def _compact_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _stamp_candidate(
    run: CandidateRun,
    *,
    memory: MemoryProjectionMetrics | None,
    embedded: _Embedded,
    decision,
    reader_rules: bool = True,
) -> None:
    """Stamp what serving, later builds and the operator read from this generation's metadata.

    ``reader_rules`` is false for a build that reads only the files that changed: it leaves the reader rules
    stamp as it was, since that stamp names the rules every file not read since still carries.
    """
    conn, contract, root_config = run.conn, run.contract, run.root_config
    freshness_signature = (
        root_config.registry_signature if root_config.is_global else root_config.index_signature()
    )
    if not freshness_signature:
        raise ValueError("build config has no serving freshness signature")
    stamp_index_identity(
        conn,
        root_config,
        embedder_model=contract.embedder_model,
        embedder_dim=contract.embedder_dim,
        watermark=run.watermark,
        config_hash=freshness_signature,
    )
    for key, value in contract.serving_meta().items():
        if reader_rules or key != "reader_contract_version":
            metadata.set_meta(conn, key, value)
    if memory is not None:
        metadata.set_meta(conn, "memory_projection_status", _compact_json({
            "error_type": memory.error_type,
            "projected": memory.projected,
            "status": "degraded" if memory.degraded else "complete",
        }))
    build_residency.record_ingest_perf(
        conn,
        build_residency._ingest_perf_sig(contract.embedder_model),
        embed_ms=embedded.ms_per_chunk,
        embed_n=embedded.count,
    )
    metadata.set_meta(conn, LAST_CANDIDATE_BUILD_METRICS_META, _compact_json(run.metrics.persistent_dict()))
    if decision is not None:
        metadata.set_meta(conn, "residency_decision", _compact_json(decision.to_payload()))


def _seal_candidate(
    run: CandidateRun,
    *,
    memory: MemoryProjectionMetrics | None,
    embedded: _Embedded,
    decision,
    reader_rules: bool = True,
) -> None:
    from daecore.testing.crashpoints import crashpoint

    with run.metrics.measure("write"):
        _stamp_candidate(run, memory=memory, embedded=embedded, decision=decision, reader_rules=reader_rules)
        finalize_build_state(run.conn)
        run.conn.commit()
        crashpoint("build-finalized")
        run.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _candidate_result(run: CandidateRun, *, memory: MemoryProjectionMetrics | None, embedded: _Embedded) -> dict:
    metrics = run.metrics
    return results.build_result(
        run.conn, workspaces=run.workspace_count, memory=memory, embedded=embedded.count,
        cached=metrics.vectors_reused_candidate + metrics.vectors_reused_serving, skipped=0, metrics=metrics.as_dict(),
        # Per-chunk throughput this build actually measured — the residency
        # profile writer compares it against the pre-build baseline without
        # re-opening the committed (possibly encrypted) target.
        ingest_perf_last={
            "embed_ms": embedded.ms_per_chunk,
            "embed_n": embedded.count,
        },
    )
