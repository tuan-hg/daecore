"""Resumable, windowed construction of one unserved index generation."""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from daecore import storage
from daecore.config import Config
from daecore.inference import residency
from daecore.inference.accelerator import probe_memory_snapshot
from daecore.retrieval.build.candidate import CandidateCompatibility
from daecore.retrieval.build.contract import BuildSemanticContract, SourceRevision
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
from daecore.retrieval.build.rows import (
    begin_row_staging,
    finalize_row_staging,
    stage_chunk_batch,
    stage_ingestion_entry_batch,
)
from daecore.retrieval.build.source import (
    iter_workspace_chunk_windows,
)
from daecore.retrieval.build.state import (
    WalCheckpointCadence,
    finalize_build_state,
    initialize_build_state,
    rebase_source_revision,
    restore_finalized_build_state,
)
from daecore.retrieval.build.vectors import (
    embed_missing_vectors,
    reuse_serving_vectors,
)
from daecore.retrieval.projection import (
    CorpusProjector,
    read_previous_source_revisions,
)
from daecore.storage.schema import PROJECTION_VERSION
from daecore.term import Progress

FACET_WINDOW_GROUPS = 480
_INGESTION_ENTRY_BATCH = 512


@dataclass(frozen=True)
class PreparedWorkspace:
    entry: object
    config: Config
    classifier: object | None
    include_auto: bool


def _open_serving_cache(path: Path):
    """Open the mutable serving generation with live-WAL visibility.

    ``open_db_readonly`` is an evidence boundary that intentionally refuses a
    non-empty WAL.  A serving generation can legitimately have committed WAL
    frames while the daemon holds it open, so warm-cache reads use the normal
    WAL-aware connection and keep this module's use strictly read-only.
    """
    return storage.open_db(path)


def _facet_cache_for_window(
    candidate,
    serving,
    chunks: list[dict],
    workspace_id: str,
    contract: BuildSemanticContract,
    *,
    reuse_inference_artifacts: bool,
) -> dict:
    if not reuse_inference_artifacts or not chunks:
        return {}
    from daecore.inference.comprehension_classifier import FacetStamps
    from daecore.retrieval import indexer as ix

    ids = [
        storage.chunk_id(
            group[0].get("content") or "",
            group[0].get("source_path") or "",
            group[0].get("section_path"),
            workspace_id=workspace_id,
        )
        for group in ix.group_logical_sections(chunks)
    ]
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    parent_hashes = [
        str(group[0].get("passage_content_hash") or "")
        for group in ix.group_logical_sections(chunks)
    ]
    parent_hashes = [value for value in parent_hashes if value]
    parent_placeholders = ",".join("?" for _ in parent_hashes)
    out = {}
    # The serving generation supplies ordinary warm-cache hits. Candidate
    # rows are read second and win: they are the newest durable inference work
    # after an interrupted build.
    for source in (serving, candidate):
        if source is None:
            continue
        if source is serving and (
            storage.get_meta(source, "facet_semantic_sha256")
            != contract.facet_sha256
        ):
            continue
        try:
            rows = source.execute(
                "SELECT id, content_types, facet_posteriors, classifier_version, "
                "tau_version FROM chunks WHERE classifier_version IS NOT NULL "
                f"AND id IN ({placeholders})",
                ids,
            ).fetchall()
        except Exception:
            continue
        fitting_rows = ()
        parent_rows = ()
        if parent_hashes:
            try:
                fitting_rows = source.execute(
                    "SELECT id, content_types, facet_posteriors, classifier_version, "
                    "tau_version, content, source_path, section_path, workspace_id "
                    "FROM chunks WHERE classifier_version IS NOT NULL "
                    "AND workspace_id = ? AND passage_count = 1 "
                    f"AND parent_content_hash IN ({parent_placeholders})",
                    (workspace_id, *parent_hashes),
                ).fetchall()
                parent_rows = source.execute(
                    "SELECT id, content_types, facet_posteriors, classifier_version, "
                    "tau_version, content, source_path, section_path, workspace_id "
                    "FROM chunk_parents WHERE classifier_version IS NOT NULL "
                    "AND workspace_id = ? "
                    f"AND parent_content_hash IN ({parent_placeholders})",
                    (workspace_id, *parent_hashes),
                ).fetchall()
            except Exception:
                # Pre-parent generations can still supply ordinary chunk hits.
                fitting_rows = ()
                parent_rows = ()
        for row in rows:
            out[str(row[0])] = FacetStamps(
                content_types=tuple(storage.decode_content_types(row[1])),
                posteriors=storage.decode_posteriors(row[2]),
                classifier_version=row[3],
                tau_version=row[4],
            )
        for row in (*fitting_rows, *parent_rows):
            key = storage.chunk_id(
                row[5],
                row[6] or "",
                row[7],
                workspace_id=row[8],
            )
            out[key] = FacetStamps(
                content_types=tuple(storage.decode_content_types(row[1])),
                posteriors=storage.decode_posteriors(row[2]),
                classifier_version=row[3],
                tau_version=row[4],
            )
    return out


def _boundary_pressure(snapshot) -> dict:
    """Note whether the embedder working set still fits at the classify->embed
    boundary under a refreshed reading. Advisory only: the build proceeds no
    matter what (mid-build never escalates), so this is persisted as evidence,
    never acted on."""
    free = snapshot.vram_free_mb
    note: dict = {
        "reprobe_vram_free_mb": free,
        "reprobe_vram_source": snapshot.vram_source,
    }
    if free is None:
        note["embedder_fits"] = None
        note["pressure"] = False
        return note
    vram_reserve, _ram_reserve = residency.resolve_reserves(snapshot)
    fits = (free - vram_reserve) >= residency.EMBEDDER_WORKING_MB
    note["embedder_fits"] = bool(fits)
    note["pressure"] = not fits
    return note


def _serving_vectors_compatible(serving, contract: BuildSemanticContract) -> bool:
    if serving is None:
        return False
    return (
        storage.get_meta(serving, "embedder_model") == contract.embedder_model
        and storage.get_meta(serving, "embedder_dim") == str(contract.embedder_dim)
        and storage.get_meta(serving, "embedder_max_seq")
        == str(contract.embedder_max_seq)
        and storage.get_meta(serving, "embedding_semantic_sha256")
        == contract.embedding_sha256
    )


def _carry_classifier_anchor(conn, serving) -> None:
    """Carry the served generation's classifier anchor into the new one.

    ``classifier_version`` records the classifier the STORED DATA was stamped
    with. Only ``memory reclassify --all`` moves it, and it writes the index
    and the store together so the reconcile registry can compare them.

    A build publishes a fresh database, so without this the anchor is simply
    absent from every new generation: the index side reads ``None``, the store
    side still holds its value, and `_resolve_classifier_fingerprint`'s
    split-brain rule collapses the mismatch to ``None`` — which can never equal
    the package version. Every refresh then demands a full store-wide restamp
    that nothing actually needs, and running that restamp only re-anchors the
    CURRENT generation, so the next refresh asks again.

    Carrying it forward is deliberate, and writing the LIVE bundle version here
    would be wrong: that would assert the data had been restamped by this build,
    silencing the detector exactly when a genuine classifier change means a
    restamp is due. A build re-stamps corpus facets but never rewrites stored
    memory records, so the anchor must keep moving only with `reclassify --all`.

    Absent on the serving side (first build, or a generation published before
    this carry-forward existed) leaves it absent — that reads as drift, which
    is the safe direction: it asks for a reconcile rather than claiming one.
    """
    if serving is None:
        return
    try:
        anchor = storage.get_meta(serving, 'classifier_version')
    except Exception:  # noqa: BLE001 — a probe failure must not fail the build
        return
    if anchor:
        storage.set_meta(conn, 'classifier_version', anchor)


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
    from daecore.memory import MemoryStore
    from daecore.retrieval import indexer as ix

    cache_source = (
        serving
        if reuse_inference_artifacts
        and _serving_vectors_compatible(serving, contract)
        else None
    )
    store = None
    try:
        store = MemoryStore(root_config)
        return project_memory_records(
            conn,
            serving=cache_source,
            # `include_inactive=True` hands the projector EVERY record and lets
            # `_projectable` decide — it admits exactly `is_current and not
            # scanner_flagged`, which is the index's membership contract.
            # The reader's default drops DORMANT records, and dormancy is an
            # attention state, not a liveness one: recall exposes dormant rows
            # through `include_dormant=True`, so filtering them out here left
            # that flag pointing at rows the index no longer carried. Retired
            # revisions are still excluded — by `_projectable`, one layer down.
            record_batches=store.iter_record_batches(
                include_inactive=True, batch_size=256,
            ),
            embedder=embedder,
            embedder_factory=lambda: ix.make_embedder(
                providers=ix._embedder_providers(),
                model_id=contract.embedder_model,
            ),
            embed_batch_size=ix.EMBED_BATCH_SIZE,
            now_epoch=now_epoch,
        )
    except MemoryProjectionCleanupError:
        # Publishing an older projection is less safe than omitting memory
        # rows. If cleanup itself failed, the candidate must not advance.
        raise
    except Exception as exc:  # noqa: BLE001 - fail-soft only after stale rows clear
        clear_projected_memory_rows(conn)
        print(
            f"  memory-record projection skipped ({exc}); memory recall "
            f"degrades to the lexical fallback until the next refresh",
            file=sys.stderr,
        )
        return MemoryProjectionMetrics(
            projected=0,
            reused=0,
            embedded=0,
            degraded=True,
            error_type=type(exc).__name__,
        )
    finally:
        # Close the projection's store handle; a leaked SQLCipher connection
        # keeps store.enc open, which on Windows blocks later file operations.
        if store is not None:
            store.close()


def run_candidate_pipeline(
    root_config: Config,
    *,
    workspaces: tuple[PreparedWorkspace, ...],
    candidate_path: Path,
    serving_path: Path | None,
    contract: BuildSemanticContract,
    source_revision: SourceRevision,
    compatibility: CandidateCompatibility | None,
    finalized_candidate: bool = False,
    finalize: bool = True,
    target_encryption_key: bytes | None,
    embedder=None,
    classifier=None,
    metrics: BuildMetrics | None = None,
    decision=None,
    geometry,
    reuse_inference_artifacts: bool = True,
) -> dict:
    """Build or resume one candidate without publishing its generation.

    `finalize` (default True) seals the compact completion receipt and drops the
    private checkpoint tables before returning. Callers that must still
    reconcile the candidate against current sources pass False and finalize
    once that work is done — see the note at the call site below.

    `decision` is the build's `ResidencyDecision`. It never reorders stages; it
    only shapes model-session lifetimes. Under SEQUENTIAL the classifier session
    is released after the last classify window and before the dense embedder
    session is created (with a memory re-probe between). The caller has already
    released the separate CPU admission session before entering this function.
    The release below guarantees no prematurely materialized dense session
    overlaps classification; the lease creates the dense session only at the
    classify-to-embed boundary.
    CORESIDENT keeps the classifier/dense behavior. The decision (plus any
    mid-build pressure noted at the classify->embed boundary) is persisted as the
    `residency_decision` meta on the finalized candidate.

    When ``reuse_inference_artifacts`` is false, the caller must supply a fresh
    candidate. Structural reads from the serving generation remain available
    for source-loss guards and stable projection identity, but classifier
    stamps and corpus or memory vectors are recomputed."""
    from daecore.retrieval import indexer as ix

    if not reuse_inference_artifacts and (
        compatibility is not None or finalized_candidate
    ):
        raise ValueError(
            "inference reuse cannot be disabled for an adopted candidate"
        )
    metrics = metrics or BuildMetrics()
    sequential = decision is not None and decision.mode in {
        residency.ResidencyMode.SEQUENTIAL,
        residency.ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER,
    }
    residency_pressure: dict = {}
    serving = None
    if serving_path is not None and serving_path.exists():
        serving = _open_serving_cache(serving_path)
    previous_counts = ix._read_source_counts(serving) if serving is not None else {}
    started_epoch = int(time.time())
    started_micro = time.time()
    conn = storage.open_db(candidate_path, encryption_key=target_encryption_key)
    build_progress = Progress("  building candidate", len(workspaces) + 3)
    build_progress.__enter__()
    try:
        checkpoint_cadence = WalCheckpointCadence()
        governor = ix._IngestRamGovernor(
            ix.EMBED_BATCH_SIZE,
            note_fn=build_progress.set_note,
        )
        with metrics.measure("write"):
            storage.init_schema(conn, embed_dim=contract.embedder_dim)
            if finalized_candidate:
                restore_finalized_build_state(
                    conn,
                    contract=contract,
                    source_revision=source_revision,
                    source_rebase=(
                        compatibility is CandidateCompatibility.SOURCE_REBASE
                    ),
                )
            elif compatibility is None:
                from daecore.testing.crashpoints import crashpoint

                crashpoint("build-pre-manifest")
                initialize_build_state(
                    conn,
                    contract=contract,
                    source_revision=source_revision,
                    build_id=uuid4().hex,
                    started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                )
            elif compatibility is CandidateCompatibility.SOURCE_REBASE:
                rebase_source_revision(conn, source_revision)
                conn.commit()

        per_workspace: list[tuple[str, int]] = []
        embedded_classifications = 0
        classify_seconds = 0.0
        # SEQUENTIAL defensively drops any live dense session before classify.
        # The build caller already released the distinct CPU admission session.
        if sequential:
            _release_embedder = getattr(embedder, "release", None)
            if _release_embedder is not None:
                _release_embedder()
        with metrics.measure("write"):
            rows_need_staging = begin_row_staging(conn)
        if rows_need_staging:
            from datetime import UTC, datetime

            projection_time = datetime.fromtimestamp(
                started_micro,
                tz=UTC,
            ).isoformat().replace("+00:00", "Z")
            projector = CorpusProjector(
                projection_version=PROJECTION_VERSION,
                observed_at=projection_time,
                served_from=projection_time,
                previous_revisions=(
                    read_previous_source_revisions(serving)
                    if serving is not None
                    else None
                ),
            )
            for workspace_index, prepared in enumerate(workspaces):
                entry = prepared.entry
                pcfg = prepared.config
                workspace_count = 0
                storage.begin_ingestion_report(
                    conn,
                    **ix._ingestion_report_header(pcfg),
                )
                storage.upsert_ingestion_entries(
                    conn,
                    ix._ingestion_report_seed_entries(pcfg),
                )
                conn.commit()
                pending_ingestion_entries = []

                def _record_parse(
                    source,
                    path,
                    outcome,
                    chunks,
                    _pending=pending_ingestion_entries,
                    _config=pcfg,
                ):
                    _pending.extend(
                        ix._ingestion_entries_for_parse(
                            _config,
                            source,
                            path,
                            outcome,
                            chunks,
                        )
                    )
                    if len(_pending) >= _INGESTION_ENTRY_BATCH:
                        # A long run of zero-chunk outcomes does not yield a
                        # chunk window, so bound its evidence buffer here. The
                        # candidate remains unserved until final verification.
                        stage_ingestion_entry_batch(
                            conn,
                            tuple(_pending),
                            checkpoint_cadence=checkpoint_cadence,
                        )
                        _pending.clear()

                windows = iter(
                    iter_workspace_chunk_windows(
                        pcfg,
                        include_auto=prepared.include_auto,
                        enrich=True,
                        max_groups=FACET_WINDOW_GROUPS,
                        projector=projector,
                        geometry=geometry,
                        on_parsed=_record_parse,
                    )
                )
                while True:
                    with metrics.measure("parse"):
                        try:
                            window = next(windows)
                        except StopIteration:
                            break
                    for chunk in window:
                        chunk["workspace_id"] = entry.workspace_id
                    with metrics.measure("classify"):
                        facet_cache = _facet_cache_for_window(
                            conn,
                            serving,
                            window,
                            str(entry.workspace_id),
                            contract,
                            reuse_inference_artifacts=reuse_inference_artifacts,
                        )
                        plan = ix._plan_facets(
                            pcfg,
                            window,
                            classifier=prepared.classifier,
                            facet_cache=facet_cache,
                            workspace_id=entry.workspace_id,
                        )
                        if plan is not None:
                            reused_facets = len(plan["clf_stamps"])
                            classification_count = len(plan["clf_idx"])
                            classify_started = time.perf_counter()
                            ix._run_classify(
                                prepared.classifier,
                                [plan],
                                progress=build_progress,
                                progress_base=workspace_index,
                                progress_span=1,
                                governor=governor,
                            )
                            classify_seconds += time.perf_counter() - classify_started
                            embedded_classifications += classification_count
                            metrics.facets_reused += reused_facets
                            metrics.classifications += classification_count
                            ix._stamp_chunks_from_plan(plan)
                    projection = geometry.project(window)
                    workspace_count += len(projection.passages)
                    with metrics.measure("write"):
                        stage_chunk_batch(
                            conn,
                            projection.passages,
                            now_epoch=started_epoch,
                            checkpoint_cadence=checkpoint_cadence,
                            ingestion_entries=tuple(pending_ingestion_entries),
                            overflow_parents=projection.overflow_parents,
                        )
                        pending_ingestion_entries.clear()
                if pending_ingestion_entries:
                    with metrics.measure("write"):
                        stage_ingestion_entry_batch(
                            conn,
                            tuple(pending_ingestion_entries),
                            checkpoint_cadence=checkpoint_cadence,
                        )
                    pending_ingestion_entries.clear()
                with metrics.measure("write"):
                    storage.finalize_ingestion_report(conn, entry.workspace_id)
                    conn.commit()
                per_workspace.append((entry.workspace_id, workspace_count))
                build_progress.update(workspace_index + 1)
        else:
            for prepared in workspaces:
                storage.verify_ingestion_report(
                    conn,
                    prepared.entry.workspace_id,
                )
            per_workspace = [
                (
                    str(prepared.entry.workspace_id),
                    int(
                        conn.execute(
                            "SELECT COUNT(*) FROM chunks "
                            "WHERE memory_id IS NULL AND workspace_id = ?",
                            (prepared.entry.workspace_id,),
                        ).fetchone()[0]
                    ),
                )
                for prepared in workspaces
            ]
            build_progress.update(len(workspaces))

        workspace_counts = dict(per_workspace)
        for prepared in workspaces:
            entry = prepared.entry
            ix._guard_declared_source_data_loss(
                prepared.config,
                previous_counts.get(entry.workspace_id, {}),
                workspace_id=entry.workspace_id,
                allow_empty=bool(ix.envconf.get("DAECORE_ALLOW_EMPTY_REBUILD")),
                other_chunk_count=workspace_counts.get(entry.workspace_id, 0),
            )
        if rows_need_staging:
            with metrics.measure("write"):
                finalize_row_staging(conn)

        metrics.vectors_reused_candidate = int(
            conn.execute(
                "SELECT COUNT(*) FROM chunks "
                "JOIN vec_chunks ON vec_chunks.rowid = chunks.rowid "
                "WHERE chunks.memory_id IS NULL"
            ).fetchone()[0]
        )
        serving_reuse = None
        if (
            reuse_inference_artifacts
            and _serving_vectors_compatible(serving, contract)
        ):
            with metrics.measure("write"):
                serving_reuse = reuse_serving_vectors(
                    conn,
                    serving,
                    checkpoint_cadence=checkpoint_cadence,
                )
            metrics.vectors_reused_serving += serving_reuse.reused
            metrics.bytes_copied += serving_reuse.bytes_copied
        missing = int(
            conn.execute(
                "SELECT COUNT(*) FROM chunks "
                "LEFT JOIN vec_chunks ON vec_chunks.rowid = chunks.rowid "
                "WHERE chunks.memory_id IS NULL AND vec_chunks.rowid IS NULL"
            ).fetchone()[0]
        )
        # Classify->embed boundary. SEQUENTIAL: the last classify window has run,
        # so release every workspace's classifier session (each workspace holds
        # its own instance) BEFORE the embedder session is created, and re-probe
        # between so the embedder loads against a fresh reading. Mid-build never
        # escalates — the admission decision was the arbiter and there is no safe
        # place to abort here — so a tight refreshed snapshot is recorded as
        # pressure and the build proceeds.
        if sequential:
            for prepared in workspaces:
                _release_clf = getattr(prepared.classifier, "release", None)
                if _release_clf is not None:
                    _release_clf()
            refreshed = probe_memory_snapshot(refresh=True)
            residency_pressure = _boundary_pressure(refreshed)
        embed_seconds = 0.0
        if missing and embedder is None:
            embedder = ix.make_embedder(
                providers=ix._embedder_providers(),
                model_id=contract.embedder_model,
            )
        metrics.mark_embed_started()
        embed_started = time.perf_counter()
        with metrics.measure("embed"):
            vector_metrics = embed_missing_vectors(
                conn,
                embedder,
                batch_size=ix.EMBED_BATCH_SIZE,
                checkpoint_cadence=checkpoint_cadence,
                governor=governor,
            )
        embed_seconds = time.perf_counter() - embed_started
        metrics.vectors_embedded += vector_metrics.embedded
        if (
            metrics.candidate_adopted
            and compatibility is CandidateCompatibility.EXACT
            and vector_metrics.embedded
        ):
            metrics.repeated_work_upper_bound_items = min(
                ix.EMBED_BATCH_SIZE,
                metrics.vectors_reused_candidate + vector_metrics.embedded,
            )
        build_progress.update(len(workspaces) + 1)

        from daecore.testing.crashpoints import crashpoint

        crashpoint("build-corpus-complete")
        build_progress.update(len(workspaces) + 2)
        with metrics.measure("memory"):
            memory_metrics = _project_memories(
                conn,
                serving=serving,
                root_config=root_config,
                contract=contract,
                embedder=embedder,
                now_epoch=started_epoch,
                reuse_inference_artifacts=reuse_inference_artifacts,
            )
        crashpoint("build-memory-projection-committed")
        metrics.memory_vectors_reused += memory_metrics.reused
        metrics.memory_vectors_embedded += memory_metrics.embedded
        memory_rows = memory_metrics.projected
        build_progress.update(len(workspaces) + 3)

        from daecore.config.schema import _effective_embedder_max_seq
        from daecore.inference.model_registry import embed_model_fingerprint

        with metrics.measure("write"):
            storage.set_meta(conn, "embedder_model", contract.embedder_model)
            storage.set_meta(
                conn,
                "embedder_fingerprint",
                embed_model_fingerprint(contract.embedder_model),
            )
            storage.set_meta(conn, "embedder_dim", str(contract.embedder_dim))
            storage.set_meta(
                conn,
                "embedder_max_seq",
                str(_effective_embedder_max_seq(contract.embedder_model)),
            )
            storage.set_meta(conn, "indexed_at", str(started_epoch))
            storage.set_meta(conn, "indexed_at_micro", repr(started_micro))
            storage.set_meta(conn, "rebuild_nonce", uuid4().hex)
            freshness_signature = (
                root_config.registry_signature
                if root_config.is_global
                else root_config.index_signature()
            )
            if not freshness_signature:
                raise ValueError("build config has no serving freshness signature")
            storage.set_meta(conn, "config_hash", freshness_signature)
            storage.set_meta(
                conn,
                "embedding_semantic_sha256",
                contract.embedding_sha256,
            )
            storage.set_meta(
                conn,
                "chunking_contract_version",
                str(contract.chunking_contract_version),
            )
            from daecore.chunking import GEOMETRY_VERSION

            storage.set_meta(conn, "geometry_version", GEOMETRY_VERSION)
            storage.set_meta(
                conn,
                "passage_counter_sha256",
                contract.passage_counter_sha256,
            )
            storage.set_meta(
                conn,
                "passage_total_tokens",
                str(contract.passage_total_tokens),
            )
            storage.set_meta(conn, "facet_semantic_sha256", contract.facet_sha256)
            _carry_classifier_anchor(conn, serving)
            storage.set_meta(
                conn,
                "memory_projection_status",
                json.dumps(
                    {
                        "error_type": memory_metrics.error_type,
                        "projected": memory_metrics.projected,
                        "status": (
                            "degraded" if memory_metrics.degraded else "complete"
                        ),
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            )
            embed_ms_per_chunk = (
                (embed_seconds * 1000 / vector_metrics.embedded)
                if vector_metrics.embedded
                else None
            )
            classify_ms_per_chunk = (
                (classify_seconds * 1000 / embedded_classifications)
                if embedded_classifications
                else None
            )
            ix._record_ingest_perf(
                conn,
                ix._ingest_perf_sig(contract.embedder_model, classifier),
                embed_ms=embed_ms_per_chunk,
                embed_n=vector_metrics.embedded,
                classify_ms=classify_ms_per_chunk,
                classify_n=embedded_classifications,
            )
            storage.set_meta(
                conn,
                LAST_CANDIDATE_BUILD_METRICS_META,
                json.dumps(
                    metrics.persistent_dict(),
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            )
            if decision is not None:
                payload = decision.to_payload()
                if residency_pressure:
                    payload = {**payload, "mid_build": residency_pressure}
                storage.set_meta(
                    conn,
                    "residency_decision",
                    json.dumps(payload, sort_keys=True, separators=(",", ":")),
                )
            for prepared in workspaces:
                entry = prepared.entry
                pcfg = prepared.config
                toml_present = (Path(entry.root_path) / "daecore.toml").exists()
                ix._persist_workspace_discovery_metadata(
                    conn,
                    workspace_id=entry.workspace_id,
                    config=pcfg,
                    toml_present=toml_present,
                )
            # Finalization is the point of no return for the checkpoint tables:
            # it drops `build_sources`/`build_manifest`/`build_stages` and seals
            # a receipt over the corpus rows as they stand. A caller that still
            # has to reconcile the candidate against current sources defers it,
            # because that work needs the sealed source revision to compare
            # against and will move the very rows the receipt would hash.
            if finalize:
                finalize_build_state(conn)
            conn.commit()
            crashpoint("build-finalized")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        result = {
            "chunk_count": storage.get_chunk_count(conn),
            "workspaces": len(per_workspace),
            "memory_rows": memory_rows,
            "memory_projection_degraded": memory_metrics.degraded,
            "memory_projection_error_type": memory_metrics.error_type,
            "embedded": vector_metrics.embedded,
            "cached": (
                metrics.vectors_reused_candidate
                + metrics.vectors_reused_serving
            ),
            "skipped": 0,
            "metrics": metrics.as_dict(),
            # Per-chunk throughput this build actually measured — the residency
            # profile writer compares it against the pre-build baseline without
            # re-opening the committed (possibly encrypted) target.
            "ingest_perf_last": {
                "embed_ms": embed_ms_per_chunk,
                "embed_n": vector_metrics.embedded,
                "classify_ms": classify_ms_per_chunk,
                "classify_n": embedded_classifications,
            },
        }
        if embedder is not None:
            del embedder
        return result
    finally:
        build_progress.__exit__(*sys.exc_info())
        if serving is not None:
            serving.close()
        conn.close()


__all__ = ["PreparedWorkspace", "run_candidate_pipeline"]
