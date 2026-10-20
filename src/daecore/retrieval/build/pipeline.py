"""Resumable, windowed construction of one unserved index generation."""
from __future__ import annotations

import json
import sys
import time
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from daecore import exception_text, term
from daecore.config import Config
from daecore.inference import residency
from daecore.memory.canonical.erasure_ledger import ErasureAuthorityError
from daecore.retrieval.build.cancellation import defer_first_sigint
from daecore.retrieval.build.candidate import CandidateCompatibility
from daecore.retrieval.build.contract import BuildSemanticContract, SourceRevision
from daecore.retrieval.build.facets import (
    classify_missing_facets,
    prepare_missing_facets,
)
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
    count_planned_source_files,
    iter_workspace_chunk_windows,
    plan_workspace_source_files,
)
from daecore.retrieval.build.state import (
    WalCheckpointCadence,
    finalize_build_state,
    initialize_build_state,
    rebase_source_revision,
    restore_finalized_build_state,
)
from daecore.retrieval.build.vectors import (
    BuildCancelled,
    embed_missing_vectors,
    reuse_serving_vectors,
)
from daecore.retrieval.projection import (
    CorpusProjector,
    read_previous_source_revisions,
)
from daecore.storage.index import chunk_projection, errors, ingestion_reports, metadata, profiles
from daecore.storage.index import connections as _connections
from daecore.storage.index.generations import (
    manual_build_priority_requested_by_other,
)
from daecore.storage.index.schema import PROJECTION_VERSION
from daecore.term import Progress, task

# Cooperative cancellation is observed roughly per source file / per batch;
# the fence probe behind it is a file read (plus a process probe while the
# fence is up). Rate-limit the probe — a manual refresh waits seconds at its
# lease-retry loop, so sub-second staleness here changes nothing.
_PRIORITY_PROBE_INTERVAL_SEC = 0.25


def _compose_preemption(sigint_requested, *, yield_to_manual_priority: bool):
    """Extend a SIGINT cancellation predicate with manual-priority preemption.

    ``defer_first_sigint`` only observes Ctrl-C, and only on the main thread —
    a daemon's automatic build gets an always-false predicate and could not
    yield to anything. A live manual refresh's priority fence is the second
    cancellation source: observing it at the same durable batch boundaries
    turns "index busy, retry later" into "the automatic build steps aside".

    Only builds that opt in observe the fence. Operator-initiated builds
    (refresh, absorb, the MCP refresh tool) pass False: one operator command
    silently cancelling another would render as an interrupt the operator
    never sent — they serialize honestly on the generation lease instead.
    The prioritized refresh itself loses nothing by not probing: the fence
    ignores its own process anyway.

    A positive observation latches. Once the fence is seen, the build yields
    at its next durable boundary regardless of later fence state — un-latching
    would let a fence released mid-boundary revive a build the manual run
    already assumed was stopping.
    """
    if not yield_to_manual_priority:
        return sigint_requested

    state = {"next_probe_at": 0.0, "preempted": False}

    def _cancel_requested() -> bool:
        if sigint_requested() or state["preempted"]:
            return True
        now = time.monotonic()
        if now < state["next_probe_at"]:
            return False
        state["next_probe_at"] = now + _PRIORITY_PROBE_INTERVAL_SEC
        state["preempted"] = manual_build_priority_requested_by_other()
        return state["preempted"]

    return _cancel_requested

FACET_WINDOW_GROUPS = 480
_INGESTION_ENTRY_BATCH = 512


@dataclass(frozen=True)
class PreparedWorkspace:
    entry: object
    config: Config
    classifier: object | None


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


def _boundary_pressure(memory) -> dict:
    """Advisory boundary receipt; final admission belongs to the executor."""
    device = memory.device if memory.embedder_target != 'cpu' else None
    capacity = device or memory.host
    legs = [(memory.host, memory.host_embedder)]
    if device is not None:
        legs.append((device, memory.device_embedder))
    checks = [leg.available_bytes >= need.working
              if leg.known and need.working is not None else None for leg, need in legs]
    fits = False if False in checks else None if None in checks else True
    return {'available_bytes': capacity.available_bytes, 'external_now_bytes': capacity.external_now_bytes,
            'external_peak_bytes': capacity.external_peak_bytes, 'attribution': capacity.attribution,
            'host_available_bytes': memory.host.available_bytes, 'host_embedder_fits': checks[0],
            'embedder_fits': fits, 'pressure': fits is not True}


def _serving_vectors_compatible(serving, contract: BuildSemanticContract) -> bool:
    if serving is None:
        return False
    from daecore.storage.index.search_atoms import chunk_vector_relation

    try:
        chunk_vector_relation(serving, for_reuse=True)
    except errors.SchemaMismatchError:
        return False
    from daecore.storage.index.chunk_projection import vector_schema_matches

    if not vector_schema_matches(serving, contract.embedder_dim):
        return False
    return (
        metadata.get_meta(serving, "embedder_model") == contract.embedder_model
        and metadata.get_meta(serving, "embedder_dim") == str(contract.embedder_dim)
        and metadata.get_meta(serving, "embedder_max_seq")
        == str(contract.embedder_max_seq)
        and metadata.get_meta(serving, "embedding_semantic_sha256")
        == contract.embedding_sha256
    )


def _carry_classifier_anchor(conn, serving) -> None:
    """Carry the served generation's classifier anchor into the new one.

    ``classifier_version`` records the classifier the STORED DATA was stamped
    with. Only ``memory reclassify`` moves it, and it writes the index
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
    memory records, so the anchor must keep moving only with `memory reclassify`.

    Absent on the serving side (first build, or a generation published before
    this carry-forward existed) leaves it absent — that reads as drift, which
    is the safe direction: it asks for a reconcile rather than claiming one.
    """
    if serving is None:
        return
    try:
        anchor = metadata.get_meta(serving, 'classifier_version')
    except Exception:  # noqa: BLE001 — a probe failure must not fail the build
        return
    if anchor:
        metadata.set_meta(conn, 'classifier_version', anchor)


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
        generation_floor=store.backend.erasure_generation_floor(),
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
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.retrieval import embedders

    cache_source = (
        serving
        if reuse_inference_artifacts
        and _serving_vectors_compatible(serving, contract)
        else None
    )
    store = None
    try:
        # Projection is an observer of canonical memory, never its creator.
        # A fresh installation with no owned memory contributes an empty
        # projection and must not create store.enc as a side effect of refresh.
        store = MemoryStore(root_config, create=False)
        with task("Updating memory search", stream=sys.stderr) as progress:
            return project_memory_records(
                conn,
                serving=cache_source,
                # `include_inactive=True` hands the projector EVERY record and lets
                # `_projectable` admit current records whose source is consented.
                # The reader's default drops DORMANT records, and dormancy is an
                # attention state, not a liveness one: recall exposes dormant rows
                # through `include_dormant=True`, so filtering them out here left
                # that flag pointing at rows the index no longer carried. Retired
                # revisions are still excluded — by `_projectable`, one layer down.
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
                on_progress=lambda counts: progress.set_note(
                    f'{counts.projected:,} processed · {counts.embedded:,} embedded'
                    f' · {counts.reused:,} reused'
                ),
            )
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
    yield_to_manual_priority: bool = False,
) -> dict:
    """Build or resume one candidate without publishing its generation.

    ``yield_to_manual_priority`` marks this build as automatic background
    work that steps aside for a live manual refresh's priority fence (see
    ``_compose_preemption``). Operator-initiated builds keep the default:
    they serialize on the generation lease instead of being cancelled.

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
    from daecore import envconf
    from daecore.retrieval import embedders, ingest_governor, workspace_resolution
    from daecore.retrieval.build import discovery, facets
    from daecore.retrieval.build import ingest as build_ingest
    from daecore.retrieval.build import residency as build_residency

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
    connections = ExitStack()
    candidate_activity = None
    candidate_activity_open = False
    source_progress = None
    source_cancel_guard = None
    reuse_activity = None
    reuse_activity_open = False
    try:
        if serving_path is not None and serving_path.exists():
            serving = _open_serving_cache(serving_path, metadata_only=not reuse_inference_artifacts)
            if serving is not None:
                connections.callback(serving.close)
                if reuse_inference_artifacts and serving.payloads is None:
                    reuse_inference_artifacts = False
                    term.step('warn', 'Stored retrieval payloads cannot be reused; rebuilding from sources and canonical memory', stream=sys.stderr)
        previous_counts = discovery._read_source_counts(serving) if serving is not None else {}
        started_epoch = int(time.time())
        started_micro = time.time()
        from daecore.schema_versions import INDEX_SCHEMA_VERSION

        seeded = bool(
            reuse_inference_artifacts and compatibility is None and not finalized_candidate
            and not candidate_path.exists() and serving is not None
            and metadata.get_meta(serving, 'schema_version') == str(INDEX_SCHEMA_VERSION)
        )
        if seeded:
            from daecore.storage.index.document_state import document_schema_faults
            from daecore.storage.index.lexical import require_coverage
            from daecore.storage.index.payloads import retention_schema_faults

            required = {'vec_chunks', 'lexical_pages', 'search_atoms', 'chunk_parents'}
            tables = {row[0] for row in serving.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            seeded = (
                required <= tables and 'build_manifest' not in tables
                and not retention_schema_faults(serving) and not document_schema_faults(serving)
            )
            if seeded:
                try:
                    require_coverage(serving)
                except errors.SchemaMismatchError:
                    seeded = False
        if seeded:
            if target_encryption_key is not None:
                from daecore.storage.index.key import key_for_open

                seeded = target_encryption_key == key_for_open(logical_base=serving_path, resolved_path=serving_path)
        if seeded:
            _connections.snapshot_index_copy(serving_path, candidate_path)
        conn = connections.enter_context(closing(_connections.open_db(candidate_path, encryption_key=target_encryption_key)))
        candidate_activity = task("Opening candidate", stream=sys.stderr)
        note_sink = {"write": candidate_activity.set_note}
        candidate_activity.__enter__()
        candidate_activity_open = True
        checkpoint_cadence = WalCheckpointCadence()
        governor = ingest_governor.IngestRamGovernor(
            embedders.EMBED_BATCH_SIZE,
            note_fn=lambda text: note_sink["write"](text),
        )
        with metrics.measure("write"):
            if seeded:
                # Metadata and native segments are reusable independently of
                # inference. Never retain stamps under a changed model contract.
                if not _serving_vectors_compatible(serving, contract):
                    chunk_projection.recreate_vec_chunks(conn, embed_dim=contract.embedder_dim)
                from daecore.storage.index.schema import FACET_STAMP_COLUMNS

                # A full source walk must reconsider frontmatter and other
                # deterministic stamps too. The existing facet stage reuses
                # qualified model outputs after applying that current metadata.
                clear = ','.join(f'{name}=NULL' for name in FACET_STAMP_COLUMNS)
                conn.execute(f'UPDATE chunks SET {clear} WHERE memory_id IS NULL')
                conn.execute(f'UPDATE chunk_parents SET {clear}')
                # A document is kept only while its input is unchanged under the
                # same resolver contract, so a changed contract recomputes all.
                if metadata.get_meta(conn, 'resolver_contract_version') != str(
                    contract.resolver_contract_version
                ):
                    from daecore.storage.index.citation_reading import clear_citation_statuses
                    from daecore.storage.index.document_writers import delete_document_by_id

                    # Memory projection judges every citation again after the
                    # walk; judging each against a half-emptied index is waste.
                    clear_citation_statuses(conn)
                    for (document,) in conn.execute('SELECT id FROM documents').fetchall():
                        delete_document_by_id(conn, str(document))
                conn.commit()
            chunk_projection.init_schema(conn, embed_dim=contract.embedder_dim)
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
        # SEQUENTIAL defensively drops any live dense session before classify.
        # The build caller already released the distinct CPU admission session.
        if sequential:
            _release_embedder = getattr(embedder, "release", None)
            if _release_embedder is not None:
                _release_embedder()
        with metrics.measure("write"):
            rows_need_staging = begin_row_staging(conn)
        source_plans = {}
        source_done = 0

        def cancel_requested() -> bool:
            return False

        if rows_need_staging:
            from datetime import UTC, datetime

            source_plans = {
                str(prepared.entry.workspace_id): plan_workspace_source_files(
                    prepared.config
                )
                for prepared in workspaces
            }
            source_total = sum(
                count_planned_source_files(
                    prepared.config,
                    source_plan=source_plans[str(prepared.entry.workspace_id)],
                )
                for prepared in workspaces
            )
            candidate_activity.stop(detail=f"{term.count(source_total, 'source file')} planned")
            candidate_activity_open = False
            source_progress = Progress(
                "Preparing source files",
                source_total,
                stream=sys.stderr,
                # Units are files, and per-file cost spans orders of magnitude
                # (a short config vs a large source tree), so a file-count rate
                # cannot project a finish. Show honest position, not a number
                # that would be wrong the moment the file mix changes.
                show_eta=False,
            )
            source_progress.__enter__()
            # One note line, two writers: the per-file path and the RAM
            # governor's throttle notice share it. Compose instead of letting
            # them clobber each other — a governor clear ('') must restore
            # the current file path, never blank the note (the blank frame
            # between two paths is what reads as flicker).
            _note_state = {"file": "", "governor": ""}

            def _compose_note() -> None:
                source_progress.set_note(
                    _note_state["governor"] or _note_state["file"]
                )

            def _set_file_note(text: str) -> None:
                _note_state["file"] = text or ""
                _compose_note()

            def _set_governor_note(text: str) -> None:
                _note_state["governor"] = (text or "").strip()
                _compose_note()

            note_sink["write"] = _set_governor_note
            source_cancel_guard = defer_first_sigint()
            cancel_requested = _compose_preemption(
                source_cancel_guard.__enter__(),
                yield_to_manual_priority=yield_to_manual_priority,
            )

            projection_time = datetime.fromtimestamp(
                started_micro,
                tz=UTC,
            ).isoformat().replace("+00:00", "Z")
            projector = CorpusProjector(
                projection_version=PROJECTION_VERSION,
                updated_at=projection_time,
                previous_revisions=(
                    read_previous_source_revisions(serving)
                    if serving is not None
                    else None
                ),
            )
            for prepared in workspaces:
                entry = prepared.entry
                pcfg = prepared.config
                workspace_source_plan = source_plans[str(entry.workspace_id)]
                workspace_count = 0
                ingestion_reports.begin_ingestion_report(
                    conn,
                    **build_ingest.ingestion_report_header(pcfg),
                )
                ingestion_reports.upsert_ingestion_entries(
                    conn,
                    build_ingest.ingestion_report_seed_entries(pcfg),
                )
                conn.commit()
                pending_ingestion_entries = []
                pending_documents = []

                def _record_projected(
                    _source,
                    path,
                    outcome,
                    chunks,
                    _pending=pending_documents,
                    _workspace_id=str(entry.workspace_id),
                ):
                    from daecore.retrieval.document_projection import document_for_file

                    document = document_for_file(
                        workspace_id=_workspace_id,
                        outcome=outcome,
                        projected_chunks=chunks,
                    )
                    if document is not None:
                        _pending.append(document)

                def _record_started(
                    _source,
                    path,
                    _config=pcfg,
                ):
                    try:
                        display_path = Path(path).relative_to(
                            Path(_config.repo_root)
                        ).as_posix()
                    except (TypeError, ValueError):
                        display_path = str(path).replace("\\", "/")
                    _set_file_note(display_path)

                def _record_parse(
                    source,
                    path,
                    outcome,
                    chunks,
                    _pending=pending_ingestion_entries,
                    _config=pcfg,
                ):
                    _pending.extend(
                        build_ingest.ingestion_entries_for_parse(
                            _config,
                            source,
                            path,
                            outcome,
                            chunks,
                        )
                    )
                    if len(_pending) >= _INGESTION_ENTRY_BATCH or cancel_requested():
                        # A long run of zero-chunk outcomes does not yield a
                        # chunk window, so bound its evidence buffer here. The
                        # candidate remains unserved until final verification.
                        stage_ingestion_entry_batch(
                            conn,
                            tuple(_pending),
                            checkpoint_cadence=checkpoint_cadence,
                        )
                        _pending.clear()
                    if cancel_requested():
                        raise BuildCancelled(
                            "build cancelled after a durable source batch; "
                            "candidate remains resumable"
                        )

                def _record_completed(_source, _path, _outcome, _chunks):
                    nonlocal source_done
                    source_done += 1
                    source_progress.update(source_done)
                    if cancel_requested():
                        raise BuildCancelled(
                            "build cancelled after a durable source batch; "
                            "candidate remains resumable"
                        )

                windows = iter(
                    iter_workspace_chunk_windows(
                        pcfg,
                        max_groups=FACET_WINDOW_GROUPS,
                        projector=projector,
                        geometry=geometry,
                        source_plan=workspace_source_plan,
                        on_started=_record_started,
                        on_parsed=_record_parse,
                        on_projected=_record_projected,
                        on_completed=_record_completed,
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
                    # Classification deliberately does NOT run here: the walk
                    # stage stages rows with every facet column NULL, and the
                    # facet pass after row-staging finalization stamps them
                    # (warm/deterministic first, then one batched model pass
                    # under the "ingesting sources" bar).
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
                            documents=tuple(pending_documents),
                        )
                        pending_ingestion_entries.clear()
                        pending_documents.clear()
                    if cancel_requested():
                        raise BuildCancelled(
                            "build cancelled after a durable source batch; "
                            "candidate remains resumable"
                        )
                if pending_documents:
                    raise RuntimeError(
                        "a projected source document was never staged with its passages"
                    )
                if pending_ingestion_entries:
                    with metrics.measure("write"):
                        stage_ingestion_entry_batch(
                            conn,
                            tuple(pending_ingestion_entries),
                            checkpoint_cadence=checkpoint_cadence,
                        )
                    pending_ingestion_entries.clear()
                if cancel_requested():
                    raise BuildCancelled(
                        "build cancelled after a durable source batch; "
                        "candidate remains resumable"
                    )
                with metrics.measure("write"):
                    ingestion_reports.finalize_ingestion_report(conn, entry.workspace_id)
                    conn.commit()
                per_workspace.append((entry.workspace_id, workspace_count))
        else:
            candidate_activity.stop(detail="durable source rows already prepared")
            candidate_activity_open = False
            for prepared in workspaces:
                ingestion_reports.verify_ingestion_report(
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

        if source_cancel_guard is not None:
            source_cancel_guard.__exit__(None, None, None)
            source_cancel_guard = None
        if source_progress is not None:
            source_progress.__exit__(None, None, None)
            source_progress = None
            # Leave a durable receipt for the whole intake stage (walk +
            # admission + parse + staging) before the next bar replaces the
            # line — the operator needs the totals to outlive the animation.
            staged_rows = sum(count for _ws, count in per_workspace)
            flagged_total = sum(
                len(
                    getattr(
                        getattr(prepared.config, "admission_report", None),
                        "unsure",
                        (),
                    )
                    or ()
                )
                for prepared in workspaces
            )
            term.step(
                "ok",
                "Sources detected",
                detail=(
                    f"{term.count(source_total, 'file')} across "
                    f"{term.count(len(workspaces), 'workspace')}; "
                    f"{term.count(staged_rows, 'chunk')} staged"
                    + (
                        f"; {flagged_total} admission-flagged for review"
                        if flagged_total
                        else ""
                    )
                ),
                stream=sys.stderr,
            )

        reuse_activity = task(
            "Matching reusable vectors and facet stamps", stream=sys.stderr,
        )
        reuse_activity.__enter__()
        reuse_activity_open = True

        workspace_counts = dict(per_workspace)
        for prepared in workspaces:
            entry = prepared.entry
            discovery._guard_declared_source_data_loss(
                prepared.config,
                previous_counts.get(entry.workspace_id, {}),
                workspace_id=entry.workspace_id,
                allow_empty=bool(envconf.get("DAECORE_ALLOW_EMPTY_REBUILD")),
                other_chunk_count=workspace_counts.get(entry.workspace_id, 0),
            )
        if rows_need_staging:
            with metrics.measure("write"):
                finalize_row_staging(conn)

        metrics.vectors_reused_candidate = int(
            conn.execute(
                "SELECT COUNT(*) FROM vec_chunks v WHERE EXISTS ("
                "SELECT 1 FROM chunk_search_atoms r WHERE r.atom_id=v.rowid "
                "AND r.memory_id IS NULL)"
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
            metrics.bytes_reused += serving_reuse.bytes_reused
        # Model work is per distinct text; coverage receipts remain per chunk.
        # Count and estimate pending work in one pass without expanding copies.
        missing = embed_units = 0
        for (length,) in conn.execute(
            "SELECT a.content_length FROM search_atoms a "
            "LEFT JOIN vec_chunks v ON v.rowid=a.atom_id WHERE v.rowid IS NULL "
            "AND EXISTS (SELECT 1 FROM chunk_search_atoms r "
            "WHERE r.atom_id=a.atom_id AND r.memory_id IS NULL)"
        ):
            missing += 1
            embed_units += build_residency._estimate_embed_progress_units_from_len(
                int(length or 0), contract.embedder_model,
            )
        # Facet sweep 1: stamp everything that needs no model forward
        # (deterministic facets, serving warm-cache hits, ineligible defaults)
        # so the classify segment's total below counts only real model work.
        with defer_first_sigint() as cancel_requested:
            cancel_requested = _compose_preemption(
                cancel_requested,
                yield_to_manual_priority=yield_to_manual_priority,
            )
            with metrics.measure("classify"):
                facet_prepare = prepare_missing_facets(
                    conn,
                    serving,
                    root_config=root_config,
                    workspaces=workspaces,
                    contract=contract,
                    classifier=classifier,
                    reuse_inference_artifacts=reuse_inference_artifacts,
                    checkpoint_cadence=checkpoint_cadence,
                    cancel_requested=cancel_requested,
                )
        metrics.facets_reused += facet_prepare.reused
        classify_units = build_residency.estimate_classify_progress_units(
            facet_prepare.model_sections
        )
        reuse_activity.stop(
            detail=(
                f"{term.count(sum(workspace_counts.values()), 'corpus chunk')} · "
                f"{term.count(metrics.vectors_reused_candidate + metrics.vectors_reused_serving, 'vector')} reused · "
                f"{term.count(facet_prepare.reused, 'facet stamp')} reused · "
                f"{term.count(facet_prepare.model_sections, 'section')} to classify · "
                f"{missing:,} to embed"
            )
        )
        reuse_activity_open = False
        embed_seconds = 0.0
        classify_seconds = 0.0
        embedded_classifications = 0
        ingest_total = classify_units + embed_units
        with Progress(
            "Ingesting sources",
            ingest_total,
            stream=sys.stderr,
        ) as ingest_progress:
            note_sink["write"] = ingest_progress.set_note

            def _run_batch_classify(plan: dict) -> None:
                nonlocal classify_seconds, embedded_classifications
                batch_sections = len(plan["clf_idx"])
                if not batch_sections:
                    return
                base = build_residency.estimate_classify_progress_units(
                    embedded_classifications
                )
                span = build_residency.estimate_classify_progress_units(
                    embedded_classifications + batch_sections
                ) - base
                classify_started = time.perf_counter()
                facets._run_classify(
                    classifier,
                    [plan],
                    progress=ingest_progress,
                    progress_base=base,
                    progress_span=span,
                    governor=governor,
                )
                classify_seconds += time.perf_counter() - classify_started
                embedded_classifications += batch_sections
                metrics.classifications += batch_sections

            with defer_first_sigint() as cancel_requested:
                cancel_requested = _compose_preemption(
                    cancel_requested,
                    yield_to_manual_priority=yield_to_manual_priority,
                )
                with metrics.measure("classify"):
                    classify_missing_facets(
                        conn,
                        root_config=root_config,
                        workspaces=workspaces,
                        contract=contract,
                        classifier=classifier,
                        checkpoint_cadence=checkpoint_cadence,
                        run_classify=_run_batch_classify,
                        cancel_requested=cancel_requested,
                    )
            ingest_progress.update(classify_units)
            # Classify->embed boundary. SEQUENTIAL: the classify pass has run,
            # so release the classifier session BEFORE the embedder session is
            # created, and re-probe between so the embedder loads against a
            # fresh reading. Mid-build never escalates — the admission decision
            # was the arbiter and there is no safe place to abort here — so a
            # tight refreshed snapshot is recorded as pressure and the build
            # proceeds.
            if sequential:
                released: set[int] = set()
                for candidate_clf in (
                    classifier,
                    *(prepared.classifier for prepared in workspaces),
                ):
                    if candidate_clf is None or id(candidate_clf) in released:
                        continue
                    released.add(id(candidate_clf))
                    _release_clf = getattr(candidate_clf, "release", None)
                    if _release_clf is not None:
                        _release_clf()
                refreshed = build_residency.capture_build_memory(contract.embedder_model)
                residency_pressure = _boundary_pressure(refreshed)
            if missing and embedder is None:
                embedder = embedders.make_embedder(
                    providers=embedders.embedder_providers(),
                    model_id=contract.embedder_model,
                )
            # One bar spans two different kinds of work at two different rates.
            # The classify-era estimate cannot describe the embed tail, and the
            # model load just above belongs to neither — so the ETA re-measures
            # from here rather than counting down a spent classify projection.
            ingest_progress.rebaseline_eta()
            metrics.mark_embed_started()
            embed_started = time.perf_counter()

            def _embed_progress(done: int, total: int) -> None:
                if not total:
                    ingest_progress.update(classify_units + embed_units)
                    return
                ingest_progress.update(
                    classify_units
                    + min(embed_units, round(done * embed_units / total))
                )

            with defer_first_sigint() as cancel_requested:
                cancel_requested = _compose_preemption(
                    cancel_requested,
                    yield_to_manual_priority=yield_to_manual_priority,
                )
                with metrics.measure("embed"):
                    vector_metrics = embed_missing_vectors(
                        conn,
                        embedder,
                        batch_size=embedders.EMBED_BATCH_SIZE,
                        checkpoint_cadence=checkpoint_cadence,
                        governor=governor,
                        on_progress=_embed_progress,
                        cancel_requested=cancel_requested,
                    )
            ingest_progress.update(ingest_total)
        embed_seconds = time.perf_counter() - embed_started
        metrics.vectors_embedded += vector_metrics.embedded
        if (
            metrics.candidate_adopted
            and compatibility is CandidateCompatibility.EXACT
            and vector_metrics.embedded
        ):
            metrics.repeated_work_upper_bound_items = min(
                embedders.EMBED_BATCH_SIZE,
                metrics.vectors_reused_candidate + vector_metrics.embedded,
            )

        from daecore.testing.crashpoints import crashpoint

        crashpoint("build-corpus-complete")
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

        from daecore.config import effective_embedder_max_seq
        from daecore.inference.model.registry import embed_model_fingerprint

        with metrics.measure("write"):
            metadata.set_meta(conn, "embedder_model", contract.embedder_model)
            metadata.set_meta(
                conn,
                "embedder_fingerprint",
                embed_model_fingerprint(contract.embedder_model),
            )
            metadata.set_meta(conn, "embedder_dim", str(contract.embedder_dim))
            metadata.set_meta(
                conn,
                "embedder_max_seq",
                str(effective_embedder_max_seq(contract.embedder_model)),
            )
            metadata.set_meta(conn, "indexed_at", str(started_epoch))
            metadata.set_meta(conn, "indexed_at_micro", repr(started_micro))
            metadata.set_meta(conn, "rebuild_nonce", uuid4().hex)
            freshness_signature = (
                root_config.registry_signature
                if root_config.is_global
                else root_config.index_signature()
            )
            if not freshness_signature:
                raise ValueError("build config has no serving freshness signature")
            metadata.set_meta(conn, "config_hash", freshness_signature)
            authority_geometry_hash = getattr(
                root_config, 'authority_geometry_hash', None,
            )
            if authority_geometry_hash:
                from daecore.config import AUTHORITY_GEOMETRY_HASH_META

                metadata.set_meta(
                    conn,
                    AUTHORITY_GEOMETRY_HASH_META,
                    authority_geometry_hash,
                )
            metadata.set_meta(
                conn,
                "embedding_semantic_sha256",
                contract.embedding_sha256,
            )
            metadata.set_meta(
                conn,
                "embed_compat_contract",
                contract.embed_compat_contract,
            )
            metadata.set_meta(
                conn,
                "corpus_embed_provider",
                contract.corpus_embed_provider,
            )
            metadata.set_meta(
                conn,
                "corpus_embed_realization",
                contract.corpus_embed_realization,
            )
            metadata.set_meta(
                conn,
                "query_embed_realization",
                contract.query_embed_realization,
            )
            metadata.set_meta(
                conn,
                "execution_profile",
                contract.execution_profile,
            )
            metadata.set_meta(
                conn,
                "chunking_contract_version",
                str(contract.chunking_contract_version),
            )
            # Only a whole build stamps the parser rules. Scoped builds and
            # per-file updates leave other files as they were, so the stamp
            # names the rules every file not parsed since still carries.
            metadata.set_meta(
                conn,
                "parser_contract_version",
                str(contract.parser_contract_version),
            )
            from daecore.chunking.contract import GEOMETRY_VERSION

            metadata.set_meta(conn, "geometry_version", GEOMETRY_VERSION)
            metadata.set_meta(
                conn,
                "passage_counter_sha256",
                contract.passage_counter_sha256,
            )
            metadata.set_meta(
                conn,
                "passage_total_tokens",
                str(contract.passage_total_tokens),
            )
            metadata.set_meta(
                conn,
                "resolver_contract_version",
                str(contract.resolver_contract_version),
            )
            metadata.set_meta(conn, "facet_semantic_sha256", contract.facet_sha256)
            _carry_classifier_anchor(conn, serving)
            metadata.set_meta(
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
            build_residency.record_ingest_perf(
                conn,
                build_residency._ingest_perf_sig(contract.embedder_model, classifier),
                embed_ms=embed_ms_per_chunk,
                embed_n=vector_metrics.embedded,
                classify_ms=classify_ms_per_chunk,
                classify_n=embedded_classifications,
            )
            metadata.set_meta(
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
                metadata.set_meta(
                    conn,
                    "residency_decision",
                    json.dumps(payload, sort_keys=True, separators=(",", ":")),
                )
            for prepared in workspaces:
                entry = prepared.entry
                pcfg = prepared.config
                workspace_resolution.persist_workspace_source_metadata(
                    conn,
                    workspace_id=entry.workspace_id,
                    config=pcfg,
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
            "chunk_count": profiles.get_chunk_count(conn),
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
        return result
    finally:
        try:
            exc_info = sys.exc_info()
            if source_cancel_guard is not None:
                source_cancel_guard.__exit__(*exc_info)
            if source_progress is not None:
                source_progress.__exit__(*exc_info)
            if reuse_activity_open:
                reuse_activity.__exit__(*exc_info)
            if candidate_activity_open:
                candidate_activity.__exit__(*exc_info)
        finally:
            connections.close()


__all__ = ["PreparedWorkspace", "run_candidate_pipeline"]
