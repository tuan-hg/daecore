"""Resumable, windowed construction of one unserved index generation."""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from daecore import envconf, exception_text, file_probe, term
from daecore.config import Config
from daecore.memory.canonical.erasure_ledger import ErasureAuthorityError
from daecore.retrieval import embedders, ingest_governor, workspace_resolution
from daecore.retrieval.build import discovery, ledger_rows
from daecore.retrieval.build import ingestion_report as build_report
from daecore.retrieval.build import residency as build_residency
from daecore.retrieval.build.cancellation import defer_first_sigint
from daecore.retrieval.build.candidate import CandidateCompatibility
from daecore.retrieval.build.contract import BuildSemanticContract, SourceRevision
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
from daecore.retrieval.build.rows import (
    begin_row_staging,
    finalize_row_staging,
    stage_chunk_batch,
    stage_ingestion_entry_batch,
)
from daecore.retrieval.build.source import (
    count_planned_source_files,
    iter_workspace_chunk_windows,
    normalize_source_path,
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
from daecore.retrieval.corpus_date import GitState
from daecore.retrieval.document_projection import CorpusPass
from daecore.storage.index import (
    chunk_projection,
    errors,
    file_ledger,
    ingestion_reports,
    metadata,
    profiles,
)
from daecore.storage.index import connections as _connections
from daecore.storage.index.generations import (
    manual_build_priority_requested_by_other,
)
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

ROW_WINDOW_GROUPS = 480
_INGESTION_ENTRY_BATCH = 512


@dataclass(frozen=True)
class PreparedWorkspace:
    entry: object
    config: Config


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


def _serving_vectors_compatible(serving, contract: BuildSemanticContract, *, for_reuse: bool = False) -> bool:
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
        and _serving_vectors_compatible(serving, contract, for_reuse=True)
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
                serving=cache_source, citation_roots=workspace_roots(store=store),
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
                files=store.database,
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


@dataclass(frozen=True)
class _CandidateRun:
    """What the phases of one candidate build share once its databases are open."""

    root_config: Config
    workspaces: tuple[PreparedWorkspace, ...]
    contract: BuildSemanticContract
    geometry: object
    metrics: BuildMetrics
    git_state: GitState
    conn: object
    serving: object | None
    watermark: metadata.IndexWatermark
    reuse_inference_artifacts: bool
    yield_to_manual_priority: bool
    checkpoint_cadence: WalCheckpointCadence = field(default_factory=WalCheckpointCadence)

    def cancellation(self, sigint_requested) -> Callable[[], bool]:
        return _compose_preemption(sigint_requested, yield_to_manual_priority=self.yield_to_manual_priority)


def _open_serving(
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


def _serving_can_seed(serving, serving_path: Path, target_encryption_key: bytes | None) -> bool:
    """Whether a copy of the serving generation can start this candidate."""
    from daecore.schema_versions import INDEX_SCHEMA_VERSION
    from daecore.storage.index.document_schema import document_schema_faults
    from daecore.storage.index.lexical import require_coverage
    from daecore.storage.index.payloads import retention_schema_faults

    if metadata.get_meta(serving, 'schema_version') != str(INDEX_SCHEMA_VERSION):
        return False
    required = {'vec_chunks', 'lexical_pages', 'search_atoms', 'chunk_parents'}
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


def _open_candidate(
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
        and _serving_can_seed(serving, serving_path, target_encryption_key)
    )
    if seeded:
        _connections.snapshot_index_copy(serving_path, candidate_path)
    return connections.enter_context(
        closing(_connections.open_db(candidate_path, encryption_key=target_encryption_key)),
    ), seeded


def _reset_seeded_candidate(run: _CandidateRun) -> None:
    """Drop what a copy of the serving generation cannot keep under this build's contract."""
    conn, contract = run.conn, run.contract
    # Metadata and native segments are reusable independently of
    # embedding inference.
    if not _serving_vectors_compatible(run.serving, contract):
        chunk_projection.recreate_vec_chunks(conn, embed_dim=contract.embedder_dim)
    # A document is kept only while its input is unchanged under the
    # same resolver contract, so a changed contract recomputes all.
    if metadata.get_meta(conn, 'resolver_contract_version') != str(contract.resolver_contract_version):
        from daecore.storage.index.citation_reading import clear_citation_statuses
        from daecore.storage.index.document_writers import delete_document_by_id

        # Memory projection judges every citation again after the
        # walk; judging each against a half-emptied index is waste.
        clear_citation_statuses(conn)
        for (document,) in conn.execute('SELECT id FROM documents').fetchall():
            delete_document_by_id(conn, str(document))
    conn.commit()


def _prepare_candidate(
    run: _CandidateRun,
    *,
    seeded: bool,
    source_revision: SourceRevision,
    compatibility: CandidateCompatibility | None,
    finalized_candidate: bool,
) -> None:
    """Bring the candidate's schema and resumable build state up to this build's contract."""
    conn, contract = run.conn, run.contract
    with run.metrics.measure("write"):
        if seeded:
            _reset_seeded_candidate(run)
        chunk_projection.init_schema(conn, embed_dim=contract.embedder_dim)
        if finalized_candidate:
            restore_finalized_build_state(
                conn,
                contract=contract,
                source_revision=source_revision,
                source_rebase=compatibility is CandidateCompatibility.SOURCE_REBASE,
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


@dataclass(frozen=True)
class _SourcePlan:
    """Each workspace's frozen file list, by workspace id, and how many files they hold."""

    by_workspace: dict[str, object]
    total: int


def _plan_sources(workspaces: tuple[PreparedWorkspace, ...]) -> _SourcePlan:
    by_workspace = {
        str(prepared.entry.workspace_id): plan_workspace_source_files(prepared.config)
        for prepared in workspaces
    }
    total = sum(
        count_planned_source_files(prepared.config, source_plan=by_workspace[str(prepared.entry.workspace_id)])
        for prepared in workspaces
    )
    return _SourcePlan(by_workspace, total)


def _display_path(path, repo_root) -> str:
    try:
        return Path(path).relative_to(Path(repo_root)).as_posix()
    except (TypeError, ValueError):
        return str(path).replace("\\", "/")


@dataclass
class _SourceIntake:
    """The walk over every planned file, which all of a build's workspaces share."""

    run: _CandidateRun
    corpus: CorpusPass
    progress: Progress
    cancel_requested: Callable[[], bool]
    files_done: int = 0

    def stop_if_cancelled(self) -> None:
        if self.cancel_requested():
            raise BuildCancelled("build cancelled after a durable source batch; candidate remains resumable")

    def stage_workspace(self, prepared: PreparedWorkspace, source_plan) -> int:
        """Walk one workspace into durable rows and finish its report; return the passages staged."""
        run, conn = self.run, self.run.conn
        build_report.open_ingestion_report(conn, prepared.config)
        file_ledger.write_workspace(conn, ledger_rows.workspace_row(prepared.config))
        # Discovery's refusals are never parsed, so their rows start the walk.
        file_ledger.write_files(conn, ledger_rows.refusal_rows(prepared.config))
        conn.commit()
        repo_root = prepared.config.repo_root
        walk = _WorkspaceWalk(self, prepared, Counter(
            normalize_source_path(path, repo_root) for _source, paths in source_plan for path in paths
        ))
        # A suspended walk keeps its frozen input plan active for this whole
        # context, so a stop between windows must end it here, not whenever
        # its frame happens to be collected.
        with closing(
            iter_workspace_chunk_windows(
                prepared.config,
                max_groups=ROW_WINDOW_GROUPS,
                projector=self.corpus.projector,
                geometry=run.geometry,
                git_state=run.git_state,
                source_plan=source_plan,
                on_started=walk.started,
                on_parsed=walk.parsed,
                on_projected=walk.projected,
                on_last_window=walk.last_window,
                on_completed=walk.completed,
            )
        ) as windows:
            while True:
                with run.metrics.measure("parse"):
                    try:
                        window = next(windows)
                    except StopIteration:
                        break
                walk.stage(window)
        if walk.documents:
            raise RuntimeError("a projected source document was never staged with its passages")
        if walk.entries or walk.ledger:
            with run.metrics.measure("write"):
                walk.flush_entries()
        self.stop_if_cancelled()
        with run.metrics.measure("write"):
            ingestion_reports.finalize_ingestion_report(conn, prepared.entry.workspace_id)
            conn.commit()
        return walk.passages


@dataclass
class _WorkspaceWalk:
    """One workspace's walk callbacks, and the evidence waiting for its next durable write.

    A file gets one ledger row, keyed as its passages are and under the first
    declaration that selects it, after its last occurrence in the plan: with
    the window that holds its last passages, or with the next evidence batch
    when that occurrence stores none. The row counts every occurrence's
    passages.
    """

    intake: _SourceIntake
    prepared: PreparedWorkspace
    occurrences: Counter
    entries: list = field(default_factory=list)
    documents: list = field(default_factory=list)
    ledger: list = field(default_factory=list)
    passages: int = 0
    owners: dict = field(default_factory=dict)
    stored: dict = field(default_factory=dict)
    current: str | None = None
    finishing: bool = False

    def started(self, _source, path) -> None:
        self.intake.progress.set_note(_display_path(path, self.prepared.config.repo_root))

    def parsed(self, source, path, outcome, chunks) -> None:
        self.entries.extend(
            build_report.ingestion_entries_for_parse(self.prepared.config, source, path, outcome, chunks)
        )
        self.current, self.finishing = normalize_source_path(path, self.prepared.config.repo_root), False
        self.owners.setdefault(self.current, (source, outcome))
        self.stored.setdefault(self.current, set())
        if len(self.entries) >= _INGESTION_ENTRY_BATCH or self.intake.cancel_requested():
            # A long run of zero-chunk outcomes does not yield a chunk window,
            # so bound its evidence buffer here. The candidate remains unserved
            # until final verification.
            self.flush_entries()
        self.intake.stop_if_cancelled()

    def projected(self, _source, _path, outcome, chunks) -> None:
        document = self.intake.corpus.document(
            workspace_id=str(self.prepared.entry.workspace_id), outcome=outcome, chunks=chunks,
        )
        if document is not None:
            self.documents.append(document)

    def last_window(self, _source, _path, _outcome, _chunks) -> None:
        self.finishing = True

    def finish_occurrence(self) -> None:
        """Count down the current occurrence; after a file's last, queue its row."""
        source_path, self.current = self.current, None
        self.occurrences[source_path] -= 1
        if self.occurrences[source_path] == 0:
            source, outcome = self.owners.pop(source_path)
            self.ledger.append(ledger_rows.file_row(
                self.prepared.config, source, source_path, outcome, len(self.stored.pop(source_path)),
            ))

    def completed(self, _source, _path, _outcome, _chunks) -> None:
        # An occurrence whose text left no window stores no passages; it ends here.
        if self.current is not None:
            self.finish_occurrence()
        self.intake.files_done += 1
        self.intake.progress.update(self.intake.files_done)
        self.intake.stop_if_cancelled()

    def stage(self, window) -> None:
        """Commit one window of passages with the evidence waiting for it."""
        run = self.intake.run
        for chunk in window:
            chunk["workspace_id"] = self.prepared.entry.workspace_id
        projection = run.geometry.project(window)
        self.passages += len(projection.passages)
        self.stored[self.current].update(chunk_projection.resolve_chunk_id(chunk) for chunk in projection.passages)
        if self.finishing:
            self.finish_occurrence()
        with run.metrics.measure("write"):
            stage_chunk_batch(
                run.conn,
                projection.passages,
                now_epoch=run.watermark.epoch,
                checkpoint_cadence=run.checkpoint_cadence,
                ingestion_entries=tuple(self.entries),
                overflow_parents=projection.overflow_parents,
                documents=tuple(self.documents),
                ledger_rows=tuple(self.ledger),
            )
            self.entries.clear()
            self.documents.clear()
            self.ledger.clear()
        self.intake.stop_if_cancelled()

    def flush_entries(self) -> None:
        run = self.intake.run
        stage_ingestion_entry_batch(run.conn, tuple(self.entries), checkpoint_cadence=run.checkpoint_cadence,
                                    ledger_rows=tuple(self.ledger))
        self.entries.clear()
        self.ledger.clear()


def _stage_sources(run: _CandidateRun, plan: _SourcePlan) -> list[tuple[str, int]]:
    """Walk every planned file into durable rows, then leave a receipt for the whole stage."""
    # Units are files, and per-file cost spans orders of magnitude (a short
    # config vs a large source tree), so a file-count rate cannot project a
    # finish. Show honest position, not a number that would be wrong the
    # moment the file mix changes.
    with Progress(
        "Preparing source files", plan.total, stream=sys.stderr, show_eta=False,
    ) as progress, defer_first_sigint() as sigint_requested:
        intake = _SourceIntake(
            run,
            CorpusPass.opened(run.serving, at=run.watermark.micro),
            progress,
            run.cancellation(sigint_requested),
        )
        per_workspace = [
            (
                prepared.entry.workspace_id,
                intake.stage_workspace(prepared, plan.by_workspace[str(prepared.entry.workspace_id)]),
            )
            for prepared in run.workspaces
        ]
    _report_sources_detected(run.workspaces, plan, sum(count for _workspace, count in per_workspace))
    return per_workspace


def _take_in_sources(
    run: _CandidateRun,
    *,
    seeded: bool,
    source_revision: SourceRevision,
    compatibility: CandidateCompatibility | None,
    finalized_candidate: bool,
) -> tuple[bool, dict[str, int]]:
    """Prepare the candidate and bring in its sources; say whether rows were staged, and each workspace's count."""
    with task("Opening candidate", stream=sys.stderr) as opening:
        _prepare_candidate(
            run,
            seeded=seeded,
            source_revision=source_revision,
            compatibility=compatibility,
            finalized_candidate=finalized_candidate,
        )
        with run.metrics.measure("write"):
            rows_need_staging = begin_row_staging(run.conn)
        plan = _plan_sources(run.workspaces) if rows_need_staging else None
        opening.stop(detail=(
            f"{term.count(plan.total, 'source file')} planned"
            if plan is not None else "durable source rows already prepared"
        ))
    return rows_need_staging, dict(_stage_sources(run, plan) if plan is not None else _verify_prepared_sources(run))


def _report_sources_detected(workspaces: tuple[PreparedWorkspace, ...], plan: _SourcePlan, staged_rows: int) -> None:
    """Leave the intake totals (walk, parse, staging) to outlive the animation."""
    term.step(
        "ok",
        "Sources detected",
        detail=(
            f"{term.count(plan.total, 'file')} across "
            f"{term.count(len(workspaces), 'workspace')}; "
            f"{term.count(staged_rows, 'chunk')} staged"
        ),
        stream=sys.stderr,
    )


def _verify_prepared_sources(run: _CandidateRun) -> list[tuple[str, int]]:
    """Check the reports of rows an earlier run already staged, and count those rows."""
    conn = run.conn
    for prepared in run.workspaces:
        ingestion_reports.verify_ingestion_report(conn, prepared.entry.workspace_id)
    return [
        (
            str(prepared.entry.workspace_id),
            int(
                conn.execute(
                    "SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL AND workspace_id = ?",
                    (prepared.entry.workspace_id,),
                ).fetchone()[0]
            ),
        )
        for prepared in run.workspaces
    ]


def _guard_source_loss(run: _CandidateRun, previous_counts: dict, workspace_counts: dict[str, int]) -> None:
    for prepared in run.workspaces:
        entry = prepared.entry
        discovery._guard_declared_source_data_loss(
            prepared.config,
            previous_counts.get(entry.workspace_id, {}),
            workspace_id=entry.workspace_id,
            allow_empty=bool(envconf.get("DAECORE_ALLOW_EMPTY_REBUILD")),
            other_chunk_count=workspace_counts.get(entry.workspace_id, 0),
        )


@dataclass(frozen=True)
class _EmbedWork:
    """What vector reuse left: the distinct texts to embed and their estimated progress units."""

    texts: int
    units: int


def _match_reusable_vectors(run: _CandidateRun) -> _EmbedWork:
    """Count the candidate's own vectors, copy the serving generation's, and size what remains."""
    conn, metrics = run.conn, run.metrics
    metrics.vectors_reused_candidate = int(
        conn.execute(
            "SELECT COUNT(*) FROM vec_chunks v WHERE EXISTS ("
            "SELECT 1 FROM chunk_search_atoms r WHERE r.atom_id=v.rowid "
            "AND r.memory_id IS NULL)"
        ).fetchone()[0]
    )
    if run.reuse_inference_artifacts and _serving_vectors_compatible(run.serving, run.contract, for_reuse=True):
        with metrics.measure("write"):
            serving_reuse = reuse_serving_vectors(conn, run.serving, checkpoint_cadence=run.checkpoint_cadence)
        metrics.vectors_reused_serving += serving_reuse.reused
        metrics.bytes_reused += serving_reuse.bytes_reused
    # Model work is per distinct text; coverage receipts remain per chunk.
    # Count and estimate pending work in one pass without expanding copies.
    texts = units = 0
    for (length,) in conn.execute(
        "SELECT a.content_length FROM search_atoms a "
        "LEFT JOIN vec_chunks v ON v.rowid=a.atom_id WHERE v.rowid IS NULL "
        "AND EXISTS (SELECT 1 FROM chunk_search_atoms r "
        "WHERE r.atom_id=a.atom_id AND r.memory_id IS NULL)"
    ):
        texts += 1
        units += build_residency._estimate_embed_progress_units_from_len(
            int(length or 0), run.contract.embedder_model,
        )
    return _EmbedWork(texts, units)


def _settle_rows(
    run: _CandidateRun,
    *,
    rows_staged: bool,
    previous_counts: dict,
    workspace_counts: dict[str, int],
) -> _EmbedWork:
    """Refuse a declared source's silent loss, seal the staged rows, and size the embedding left."""
    metrics = run.metrics
    with task("Matching reusable vectors", stream=sys.stderr) as matching:
        _guard_source_loss(run, previous_counts, workspace_counts)
        if rows_staged:
            with metrics.measure("write"):
                finalize_row_staging(run.conn)
        work = _match_reusable_vectors(run)
        matching.stop(detail=(
            f"{term.count(sum(workspace_counts.values()), 'corpus chunk')} · "
            f"{term.count(metrics.vectors_reused_candidate + metrics.vectors_reused_serving, 'vector')} reused · "
            f"{work.texts:,} to embed"
        ))
    return work


@dataclass(frozen=True)
class _Embedded:
    """The corpus embedding pass: its embedder, which later phases reuse, and what it did."""

    embedder: object
    count: int
    seconds: float

    @property
    def ms_per_chunk(self) -> float | None:
        return self.seconds * 1000 / self.count if self.count else None


def _embed_missing(
    run: _CandidateRun,
    work: _EmbedWork,
    *,
    embedder,
    compatibility: CandidateCompatibility | None,
) -> _Embedded:
    """Embed what reuse left; the caller's lease loads its model only when there is work for it."""
    contract, metrics = run.contract, run.metrics
    with Progress("Embedding texts", work.texts, work_total=work.units, stream=sys.stderr) as progress:
        progress.rebaseline_eta()
        metrics.mark_embed_started()
        embed_started = time.perf_counter()
        completed_units = 0

        def on_progress(done: int, total: int, lengths) -> None:
            nonlocal completed_units
            completed_units += sum(
                build_residency._estimate_embed_progress_units_from_len(length, contract.embedder_model)
                for length in lengths
            )
            progress.update(done, work_done=completed_units)

        with defer_first_sigint() as sigint_requested:
            cancel_requested = run.cancellation(sigint_requested)
            with metrics.measure("embed"):
                vector_metrics = embed_missing_vectors(
                    run.conn,
                    embedder,
                    batch_size=embedders.EMBED_BATCH_SIZE,
                    checkpoint_cadence=run.checkpoint_cadence,
                    governor=ingest_governor.IngestRamGovernor(embedders.EMBED_BATCH_SIZE, note_fn=progress.set_note),
                    on_progress=on_progress,
                    cancel_requested=cancel_requested,
                )
        progress.update(work.texts, work_done=work.units)
    embed_seconds = time.perf_counter() - embed_started
    metrics.vectors_embedded += vector_metrics.embedded
    if metrics.candidate_adopted and compatibility is CandidateCompatibility.EXACT and vector_metrics.embedded:
        metrics.repeated_work_upper_bound_items = min(
            embedders.EMBED_BATCH_SIZE,
            metrics.vectors_reused_candidate + vector_metrics.embedded,
        )
    return _Embedded(embedder, vector_metrics.embedded, embed_seconds)


def _project_candidate_memories(run: _CandidateRun, embedder) -> MemoryProjectionMetrics:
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
    run: _CandidateRun,
    *,
    memory: MemoryProjectionMetrics,
    embedded: _Embedded,
    decision,
    parser_rules: bool = True,
) -> None:
    """Stamp what serving, later builds and the operator read from this generation's metadata.

    ``parser_rules`` is false for a build that reads only the files that changed: it leaves the parser rules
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
        if parser_rules or key != "parser_contract_version":
            metadata.set_meta(conn, key, value)
    metadata.set_meta(
        conn,
        "memory_projection_status",
        _compact_json({
            "error_type": memory.error_type,
            "projected": memory.projected,
            "status": "degraded" if memory.degraded else "complete",
        }),
    )
    build_residency.record_ingest_perf(
        conn,
        build_residency._ingest_perf_sig(contract.embedder_model),
        embed_ms=embedded.ms_per_chunk,
        embed_n=embedded.count,
    )
    metadata.set_meta(conn, LAST_CANDIDATE_BUILD_METRICS_META, _compact_json(run.metrics.persistent_dict()))
    if decision is not None:
        metadata.set_meta(conn, "residency_decision", _compact_json(decision.to_payload()))
    for prepared in run.workspaces:
        workspace_resolution.persist_workspace_source_metadata(
            conn,
            workspace_id=prepared.entry.workspace_id,
            config=prepared.config,
        )


def _seal_candidate(
    run: _CandidateRun,
    *,
    finalize: bool,
    memory: MemoryProjectionMetrics,
    embedded: _Embedded,
    decision,
    parser_rules: bool = True,
) -> None:
    from daecore.testing.crashpoints import crashpoint

    with run.metrics.measure("write"):
        _stamp_candidate(run, memory=memory, embedded=embedded, decision=decision, parser_rules=parser_rules)
        # Finalization is the point of no return for the checkpoint tables:
        # it drops `build_sources`/`build_manifest`/`build_stages` and seals
        # a receipt over the corpus rows as they stand. A caller that still
        # has to reconcile the candidate against current sources defers it,
        # because that work needs the sealed source revision to compare
        # against and will move the very rows the receipt would hash.
        if finalize:
            finalize_build_state(run.conn)
        run.conn.commit()
        crashpoint("build-finalized")
        run.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _candidate_result(run: _CandidateRun, *, memory: MemoryProjectionMetrics, embedded: _Embedded) -> dict:
    metrics = run.metrics
    return {
        "chunk_count": profiles.get_chunk_count(run.conn),
        "workspace_chunks": profiles.get_workspace_chunk_counts(run.conn),
        "workspaces": len(run.workspaces),
        "memory_rows": memory.projected,
        "memory_projection_degraded": memory.degraded,
        "memory_projection_error_type": memory.error_type,
        "embedded": embedded.count,
        "cached": metrics.vectors_reused_candidate + metrics.vectors_reused_serving,
        "skipped": 0,
        "metrics": metrics.as_dict(),
        # Per-chunk throughput this build actually measured — the residency
        # profile writer compares it against the pre-build baseline without
        # re-opening the committed (possibly encrypted) target.
        "ingest_perf_last": {
            "embed_ms": embedded.ms_per_chunk,
            "embed_n": embedded.count,
        },
    }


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
    embedder,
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

    `decision` records the embedder residency admission for this build.

    When ``reuse_inference_artifacts`` is false, the caller must supply a fresh
    candidate. Structural reads from the serving generation remain available
    for source-loss guards and stable projection identity, but corpus and
    memory vectors are recomputed."""
    if not reuse_inference_artifacts and (compatibility is not None or finalized_candidate):
        raise ValueError("inference reuse cannot be disabled for an adopted candidate")
    metrics = metrics or BuildMetrics()
    with ExitStack() as connections:
        git_state = connections.enter_context(closing(GitState()))
        serving, reuse_inference_artifacts = _open_serving(
            serving_path, reuse_inference_artifacts=reuse_inference_artifacts, connections=connections,
        )
        previous_counts = discovery._read_source_counts(serving) if serving is not None else {}
        watermark = metadata.IndexWatermark.now()
        conn, seeded = _open_candidate(
            candidate_path,
            serving,
            serving_path,
            may_seed=reuse_inference_artifacts and compatibility is None and not finalized_candidate,
            target_encryption_key=target_encryption_key,
            connections=connections,
        )
        run = _CandidateRun(
            root_config=root_config,
            workspaces=workspaces,
            contract=contract,
            geometry=geometry,
            metrics=metrics,
            git_state=git_state,
            conn=conn,
            serving=serving,
            watermark=watermark,
            reuse_inference_artifacts=reuse_inference_artifacts,
            yield_to_manual_priority=yield_to_manual_priority,
        )
        rows_staged, workspace_counts = _take_in_sources(
            run,
            seeded=seeded,
            source_revision=source_revision,
            compatibility=compatibility,
            finalized_candidate=finalized_candidate,
        )
        work = _settle_rows(
            run, rows_staged=rows_staged, previous_counts=previous_counts, workspace_counts=workspace_counts,
        )
        embedded = _embed_missing(run, work, embedder=embedder, compatibility=compatibility)
        memory = _project_candidate_memories(run, embedded.embedder)
        _seal_candidate(run, finalize=finalize, memory=memory, embedded=embedded, decision=decision)
        return _candidate_result(run, memory=memory, embedded=embedded)


__all__ = ["PreparedWorkspace", "run_candidate_pipeline"]
