"""Rebuilding one workspace's rows into the index."""
from __future__ import annotations

import dataclasses
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from daecore import envconf, file_probe
from daecore.config import Config
from daecore.documents.identity import normalize_path
from daecore.retrieval import embedders, freshness, ingest_governor, workspace_resolution
from daecore.retrieval.build import discovery, global_build, ledger_rows, precommit
from daecore.retrieval.build import ingest as build_ingest
from daecore.retrieval.build import ingestion_report as build_report
from daecore.retrieval.build import publication as build_publication
from daecore.retrieval.build import residency as build_residency
from daecore.retrieval.build import source as build_source
from daecore.retrieval.build.identity import stamp_index_identity
from daecore.retrieval.document_projection import CorpusPass
from daecore.storage.index import (
    chunk_projection,
    connections,
    file_ledger,
    ingestion_reports,
    metadata,
    model_policy,
    profiles,
    search_atoms,
    vector_encoding,
)
from daecore.term import Progress
from daecore.term import count as _term_count
from daecore.term import task as _term_task


@dataclass
class _ParsedFiles:
    """What the scoped walk records for each file, before its target generation exists."""

    config: Config
    entries: list = field(default_factory=list)
    outcomes: dict[tuple[str, str], object] = field(default_factory=dict)
    files: list = field(default_factory=list)

    def record(self, source, path, outcome, chunks) -> None:
        self.entries.extend(build_report.ingestion_entries_for_parse(self.config, source, path, outcome, chunks))
        self.files.append((source, path, outcome))
        if chunks:
            self.outcomes.setdefault((source.name, normalize_path(str(chunks[0].get('source_path') or ''))), outcome)


@dataclass(frozen=True)
class _ScopedBuild:
    """One scoped rebuild: the workspace, what its parse saw, and the identity it is indexed under."""

    config: Config
    workspace: Config
    chunks: list[dict]
    parsed: _ParsedFiles
    geometry: object
    embedder_model: str
    embedder_dim: int
    allow_empty: bool
    watermark: metadata.IndexWatermark

    @property
    def workspace_id(self) -> str:
        return self.workspace.workspace_id


@dataclass(frozen=True)
class _Passages:
    """The workspace's passages, each once, with the vectors they have and those embedded for them."""

    chunks: list[dict]
    ids: list[str]
    overflow_parents: list[dict]
    cached: dict[str, bytes]
    embedded: dict[str, bytes] = field(default_factory=dict)

    def uncached(self) -> list[int]:
        return [index for index, chunk_id in enumerate(self.ids) if chunk_id not in self.cached]

    def vector(self, chunk_id: str) -> bytes:
        return self.cached.get(chunk_id) or self.embedded[chunk_id]


def build_workspace_index(
    config: Config,
    registry,
    workspace_id: str,
    *,
    workspace_config_override: Config | None = None,
    workspace_config_overrides: dict[str, Config | None] | None = None,
    yield_to_manual_priority: bool = False,
) -> dict:
    """Incrementally (re)index ONLY `workspace_id` into the shared global index,
    surgically replacing that workspace's rows in one transaction and leaving
    every OTHER workspace + the memory store untouched. `daecore add <dir>`
    uses this so adding/updating one repo is O(that repo), not O(all registered
    workspaces) -- no re-walk / re-admit / re-embed of the others.

    Falls back to the trusted full `build_global_index` whenever a scoped update
    is not provably safe: the index is absent or empty (nothing to merge into),
    or the on-disk embedder differs from the configured one (every stored
    vector would be a stale / dim-mismatched cache miss). An index holding only
    memory still takes the scoped path for its first workspace; document writes
    judge memory citations again in the same transaction. The full path stays
    byte-unchanged.

    Embeddings are computed BEFORE the write transaction (ONNX inference is slow);
    the delete+insert+meta then commit atomically, so a mid-embed failure leaves
    the live index untouched and a tx error rolls back cleanly.

    The surgical replacement runs against a fresh GENERATION copy of the
    serving index (``VACUUM INTO`` — consistent under a concurrent WAL
    writer), installed by atomic pointer flip only after the transaction
    commits and the artifact passes quick_check. The serving generation is
    never written, so a live daemon's own index writers cannot interleave
    with this out-of-process build.
    """
    from daecore.storage.index import generations as gens

    # Intentionally NOT residency-gated: a scoped/delta update is BuildClass.DELTA,
    # which never escalates to the offline path (it degrades to the least
    # restrictive non-offline mode instead), so there is nothing for a gate to
    # decide here. The full-build fallback below re-enters `build_global_index`,
    # which gates as FULL/COLD.
    src_path = Path(config.index_path)
    serving, _pointer_repair_required = global_build.resolve_rebuild_source(src_path)
    entry = next(
        (e for e in registry.workspaces if e.workspace_id == workspace_id), None,
    )
    if entry is not None and entry.disabled:
        raise ValueError(
            f"workspace {entry.display_name!r} is disabled and cannot be "
            f"rebuilt — enable it with `daecore enable {entry.display_name}` "
            "first"
        )
    if workspace_config_overrides is None:
        workspace_config_overrides = (
            {workspace_id: workspace_config_override}
            if workspace_config_override is not None else None
        )
    elif workspace_config_override is None:
        workspace_config_override = workspace_config_overrides.get(workspace_id)
    if (workspace_config_overrides is not None and workspace_id in workspace_config_overrides
            and workspace_config_overrides[workspace_id] is None):
        return {'mode': 'workspace', 'skipped': [workspace_id],
                'publication_incomplete': 'workspace-unavailable-at-approval'}
    if workspace_refresh_requires_global(config, registry, workspace_id):
        return global_build.build_global_index(
            config, registry,
            workspace_config_overrides=workspace_config_overrides,
            yield_to_manual_priority=yield_to_manual_priority,
        )

    config = discovery._pin_build_authority_revision(config, registry)
    effective_embedder = config.embedder_model
    effective_dim = model_policy.infer_embed_dim(effective_embedder)

    if config.authority_geometry_hash is not None:
        from daecore.workspace.availability import prepare_refresh

        registry, unavailable = prepare_refresh(registry, {workspace_id})
        entry = registry.get(workspace_id)
        if entry is None:
            raise ValueError('workspace is no longer registered')
        if unavailable:
            return {'mode': 'workspace', 'skipped': [workspace_id],
                    'unavailable_workspaces': unavailable,
                    'publication_incomplete': 'workspace-unavailable'}

    pcfg = workspace_config_override or workspace_resolution.resolve_workspace_config(
        entry, embedder_model=effective_embedder, freeze_inputs=True,
    )
    if pcfg is None:
        return global_build.build_global_index(config, registry,
                                  yield_to_manual_priority=yield_to_manual_priority)
    if pcfg.workspace_id != workspace_id:
        pcfg = dataclasses.replace(pcfg, workspace_id=workspace_id)
    # Lets an operator force a populated→empty scoped wipe past the fail-closed
    # guards when the rows are replaced.
    allow_empty = bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'))
    watermark = metadata.IndexWatermark.now()
    with gens.generation_lease(src_path):
        build, target = _prepare_scoped_build(
            config, pcfg, serving=serving, src_path=src_path,
            embedder_dim=effective_dim, allow_empty=allow_empty, watermark=watermark,
        )
        result, published = _publish_scoped_build(build, target, src_path=src_path, registry=registry)
        if not published:
            return result
        gens.prune_generations(src_path)
        build_publication._clear_corpus_watcher_pause(scope=workspace_id)
        if config.authority_geometry_hash is not None:
            from daecore.workspace.availability import mark_caught_up

            if not mark_caught_up(entry):
                result.setdefault('unavailable_workspaces', {})[workspace_id] = (
                    'availability changed after publication; catch-up remains pending'
                )
        return result


def _prepare_scoped_build(
    config: Config,
    workspace: Config,
    *,
    serving: Path,
    src_path: Path,
    embedder_dim: int,
    allow_empty: bool,
    watermark: metadata.IndexWatermark,
) -> tuple[_ScopedBuild, Path]:
    """Parse the workspace and copy the serving generation; a failure releases the frozen snapshot."""
    from daecore.retrieval.build.identity import passage_geometry_for_config
    from daecore.storage.index import generations as gens

    try:
        parsed = _ParsedFiles(workspace)
        raw = build_ingest.collect_chunks(workspace, on_parsed=parsed.record)
        for chunk in raw:
            chunk['workspace_id'] = workspace.workspace_id
        geometry = passage_geometry_for_config(config)
        raw = geometry.canonicalize(raw)

        gens.refuse_next_generation_candidate(src_path)
        target = gens.begin_generation(src_path)
        connections.snapshot_index_copy(serving, target)
    except BaseException:
        discovery.release_discovery_content_snapshot(workspace)
        raise
    build = _ScopedBuild(
        config, workspace, raw, parsed, geometry,
        embedder_model=config.embedder_model, embedder_dim=embedder_dim,
        allow_empty=allow_empty, watermark=watermark,
    )
    return build, target


def _publish_scoped_build(build: _ScopedBuild, target: Path, *, src_path: Path, registry) -> tuple[dict, bool]:
    """Write the rows into ``target`` and flip the pointer; return the result and whether it now serves."""
    from daecore.storage.index import generations as gens

    workspace = build.workspace
    try:
        result = _build_workspace_rows_into(build, target)
        freshness._report_publication_drift(freshness.publication_drift_notes(
            workspace,
            inventory=discovery._workspace_discovery_eligible(workspace),
        ))
        revision = precommit.ConfigRevision.from_configs(build.config, registry, [workspace])
        config_withheld = precommit.check(target, revision)
        if config_withheld is not None:
            # Withheld exactly like a pre-flip interruption: the candidate
            # stays reusable, the enclosing finally releases the snapshot,
            # and the next build resolves the advanced configuration
            # revision. The prior generation keeps serving.
            result['publication_incomplete'] = config_withheld
            return result, False
        gens.commit_generation(src_path, target)  # quick_check + atomic pointer flip
        return result, True
    except BaseException as exc:
        # Same boundary as the full build: a failure at or after the
        # pointer replacement may leave the pointer naming this generation,
        # and discarding it would destroy the index being served.
        if not gens.generation_may_be_referenced(exc):
            global_build.discard_generation(target)
        raise
    finally:
        discovery.release_discovery_content_snapshot(workspace)


def workspace_refresh_requires_global(config: Config, registry, workspace_id: str) -> bool:
    """Read-only projection of the scoped builder's full-rebuild fallbacks."""
    entry = next(
        (item for item in registry.workspaces if item.workspace_id == workspace_id),
        None,
    )
    serving, pointer_repair_required = global_build.resolve_rebuild_source(config.index_path)
    if pointer_repair_required:
        return True
    if entry is None or not file_probe.path_exists(serving):
        return True
    # One read-only connection answers every check below.
    try:
        probe = connections.open_db_readonly(serving, allow_wal=True, require_current_schema=True, metadata_only=True)
    except Exception:  # noqa: BLE001 - uncertainty requires the safe full path
        return True
    try:
        if probe.execute('SELECT 1 FROM chunks LIMIT 1').fetchone() is None:
            return True
        indexed_model = metadata.get_meta(probe, 'embedder_model')
        if indexed_model and indexed_model != config.embedder_model:
            return True
        from daecore.retrieval.build.identity import (
            embedding_semantic_sha256_for_config,
            passage_geometry_for_config,
            resolve_staged_embedder_bundle,
        )

        expected_embedding_semantics = embedding_semantic_sha256_for_config(config)
        staged_bundle = resolve_staged_embedder_bundle(config.embedder_model)
        if staged_bundle is None:
            return True
        expected_geometry = passage_geometry_for_config(
            config,
            embedder_bundle_path=staged_bundle,
        )
        if metadata.get_meta(probe, 'embedding_semantic_sha256') != expected_embedding_semantics:
            return True
        expected_geometry_meta = freshness.build_contract_meta_values(expected_geometry)
        if probe.execute('SELECT 1 FROM chunks WHERE memory_id IS NULL LIMIT 1').fetchone() is None:
            # An index of memory alone has no passages to cut; the first
            # workspace's scoped build stamps their geometry.
            del expected_geometry_meta['passage_counter_sha256']
            del expected_geometry_meta['passage_total_tokens']
        return any(
            metadata.get_meta(probe, key) != value
            for key, value in expected_geometry_meta.items()
        )
    except Exception:  # noqa: BLE001 - uncertainty requires the safe full path
        return True
    finally:
        probe.close()


def _build_workspace_rows_into(build: _ScopedBuild, target: Path) -> dict:
    """The scoped delete+insert body, run against an uninstalled generation."""
    conn = connections.open_db(str(target))
    try:
        chunk_projection.init_schema(conn, embed_dim=build.embedder_dim)
        build_source.prepare_corpus_chunks(build.workspace, build.chunks)
        documents = _project_workspace_corpus(conn, build)
        projection = build.geometry.project(build.chunks)
        chunks, ids = _dedupe_passages(projection, build.workspace_id)
        # A passage whose exact text the index already holds keeps that text's vector, read now: the write deletes
        # the workspace's rows first, and with them any text nothing else holds.
        held = search_atoms.vectors_for_texts(conn, (chunk['content'] for chunk in chunks)) if (
            freshness.stored_vectors_comparable(conn, embedder_model=build.embedder_model,
                                                embed_dim=build.embedder_dim)) else {}
        passages = _Passages(chunks, ids, projection.overflow_parents, {
            chunk_id: held[chunk['content']] for chunk, chunk_id in zip(chunks, ids, strict=True)
            if chunk['content'] in held})
        needs = passages.uncached()
        embed_progress_units = {
            index: build_residency.estimate_embed_progress_units(
                passages.chunks[index].get('content') or '', build.embedder_model,
            )
            for index in needs
        }
        embedder = _load_ingest_embedder(build.embedder_model) if needs else None
        with Progress(
            'Embedding texts', len(needs), work_total=sum(embed_progress_units.values()), stream=sys.stderr,
        ) as ingest:
            # One governor owns embedding batch size and progress notes.
            governor = ingest_governor.IngestRamGovernor(embedders.EMBED_BATCH_SIZE, note_fn=ingest.set_note)
            embed_seconds = _embed_missing_vectors(embedder, governor, ingest, passages, needs, embed_progress_units)
            _commit_workspace_rows(conn, build, passages, documents, embedded=len(needs), embed_seconds=embed_seconds)
        return {
            'chunk_count': profiles.get_chunk_count(conn),
            'workspace_chunks': profiles.get_workspace_chunk_counts(conn),
            'workspace': build.workspace_id,
            'embedded': len(needs),
            'cached': len(passages.ids) - len(needs),
            'scoped': True,
        }
    finally:
        conn.close()


def _project_workspace_corpus(conn, build: _ScopedBuild) -> dict:
    """Project the workspace's parsed chunks as corpus rows; return each projected file's document by path."""
    from daecore.retrieval.projection import project_sources

    corpus = CorpusPass.opened(conn, at=build.watermark.micro)
    for chunk in build.chunks:
        chunk['workspace_id'] = build.workspace_id
    project_sources(corpus.projector, build.chunks, build.workspace.sources)
    files: dict[tuple[str, str], list[dict]] = {}
    for chunk in build.chunks:
        files.setdefault(
            (str(chunk.get('source') or ''), normalize_path(str(chunk.get('source_path') or ''))),
            [],
        ).append(chunk)
    documents = {}
    for (source_name, source_path), file_chunks in files.items():
        if source_path in documents:
            continue  # the first source occurrence of a file owns its document
        document = corpus.document(
            workspace_id=build.workspace_id,
            outcome=build.parsed.outcomes.get((source_name, source_path)),
            chunks=file_chunks,
        )
        if document is not None:
            documents[source_path] = document
    return documents


def _dedupe_passages(projection, workspace_id: str) -> tuple[list[dict], list[str]]:
    """The projection's passages with repeated chunk ids dropped, first occurrence kept, and their ids."""
    seen: set[str] = set()
    chunks: list[dict] = []
    ids: list[str] = []
    for chunk in projection.passages:
        chunk_id_value = chunk_projection.resolve_chunk_id(
            chunk,
            workspace_id=workspace_id,
        )
        if chunk_id_value in seen:
            continue
        seen.add(chunk_id_value)
        chunks.append(chunk)
        ids.append(chunk_id_value)
    return chunks, ids


def _load_ingest_embedder(effective_embedder: str):
    """Load the embedder under one progress line."""
    with _term_task('Loading embedder', stream=sys.stderr) as progress:
        embedder = embedders.make_embedder(
            providers=embedders.embedder_providers(), model_id=effective_embedder,
        )
        progress.stop(detail=effective_embedder)
    return embedder


def _embed_missing_vectors(
    embedder, governor, ingest, passages: _Passages, needs: list[int], embed_progress_units: dict[int, int],
) -> float:
    """Embed the passages without a cached vector; return the seconds it took."""
    if not needs:
        return 0.0
    # Longest-first for homogeneous adaptive batches; order-free (results
    # keyed by chunk id). Mirrors the global build.
    needs.sort(key=lambda index: len(passages.chunks[index].get('content') or ''), reverse=True)
    done_embed_units = 0
    position = 0
    started = time.perf_counter()
    while position < len(needs):
        batch_size = governor.before_batch()
        window = needs[position:position + batch_size]
        texts = [passages.chunks[index]['content'] for index in window]
        for offset, embedding in enumerate(embedder.embed(texts, batch_size=batch_size, parallel=None)):
            passages.embedded[passages.ids[window[offset]]] = vector_encoding.pack_embedding(embedding)
            done_embed_units += embed_progress_units.get(window[offset], 1)
            ingest.update(position + offset + 1, work_done=done_embed_units)
        position += len(window)
    return time.perf_counter() - started


def _commit_workspace_rows(
    conn, build: _ScopedBuild, passages: _Passages, documents: dict, *, embedded: int, embed_seconds: float,
) -> None:
    """Replace the workspace's rows, report and stamps in one transaction, or change nothing."""
    cur = conn.cursor()
    cur.execute('BEGIN')
    try:
        entries = build_report.open_ingestion_report(conn, build.workspace, entries=build.parsed.entries)
        _replace_workspace_ledger(conn, build, passages)
        withdrawn_corpus_result_ids = _replace_workspace_rows(
            conn, cur, build, passages, documents, left_out=any(entry.needs_attention for entry in entries),
        )
        _stamp_workspace_index(conn, build)
        build_residency.record_ingest_perf(
            conn, build_residency._ingest_perf_sig(build.embedder_model),
            embed_ms=(embed_seconds * 1000 / embedded) if embedded else None,
            embed_n=embedded,
        )
        workspace_resolution.persist_workspace_source_metadata(
            conn,
            workspace_id=build.workspace_id,
            config=build.workspace,
        )

        ingestion_reports.finalize_ingestion_report(conn, build.workspace_id)

        from daecore.memory.projection_outbox import (
            enqueue_query_result_withdrawals,
        )

        enqueue_query_result_withdrawals(
            conn,
            withdrawn_corpus_result_ids,
        )

        # Census revalidation runs once, at the caller's pre-flip
        # boundary: the target generation is invisible until the
        # pointer flip, so committing this tx first is harmless.
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def _replace_workspace_ledger(conn, build: _ScopedBuild, passages: _Passages) -> None:
    """Replace the workspace's ledger rows with what this build stores, inside its transaction.

    Each file gets one row, keyed as its passages are and under the first declaration that selects it,
    counting the passages of every declaration.
    """
    stored: dict[str, set] = {}
    for chunk, passage_id in zip(passages.chunks, passages.ids, strict=True):
        stored.setdefault(normalize_path(str(chunk.get('source_path') or '')), set()).add(passage_id)
    owners: dict[str, tuple] = {}
    for source, path, outcome in build.parsed.files:
        owners.setdefault(build_source.normalize_source_path(path, build.workspace.repo_root), (source, outcome))
    rows = ledger_rows.refusal_rows(build.workspace) + [
        ledger_rows.file_row(build.workspace, source, source_path, outcome, len(stored.get(source_path, ())))
        for source_path, (source, outcome) in owners.items()
    ]
    file_ledger.clear_workspace(conn, build.workspace_id)
    file_ledger.write_workspace(conn, ledger_rows.workspace_row(build.workspace))
    file_ledger.write_files(conn, rows)


def _replace_workspace_rows(
    conn, cur, build: _ScopedBuild, passages: _Passages, documents: dict, *, left_out: bool,
) -> list[str]:
    """Replace the workspace's corpus rows, overflow parents and documents inside the open transaction; return
    the ids of the corpus results withdrawn. ``left_out`` says this build recorded files it could not use.

    CORPUS rows only. Memory records are projected into `chunks`
    carrying their ORIGIN workspace_id (memory/index_projection.py),
    so an unscoped `WHERE workspace_id = ?` would also delete the
    target workspace's origin-memory rows — and the scoped path does
    NOT re-project memory (the full refresh / outbox hook own that),
    which would silently drop them from the index. `memory_id IS NULL`
    is the corpus/memory discriminator (storage chunks schema).
    """
    workspace_id = build.workspace_id
    old = cur.execute(
        'SELECT id, source FROM chunks '
        'WHERE workspace_id = ? AND memory_id IS NULL',
        (workspace_id,),
    ).fetchall()
    withdrawn_corpus_result_ids = sorted(
        {str(row['id']) for row in old} - set(passages.ids)
    )
    # Per-source prior counts (corpus rows about to be replaced),
    # keyed by the stored source NAME — the granularity the
    # data-loss guard below compares against current file matches.
    prev_counts: dict[str, int] = {}
    for r in old:
        prev_counts[r['source']] = prev_counts.get(r['source'], 0) + 1
    # Fail-closed PER-SOURCE data-loss guard (finer-grained than the
    # empty-result guard below). A declared source over non-markdown
    # content can silently collapse to zero matches while the
    # discovery lane keeps the WORKSPACE non-empty, so the
    # empty-result guard's total-zero check never fires and
    # this source's rows would be deleted below with no trace. Refuse
    # (unless DAECORE_ALLOW_EMPTY_REBUILD) BEFORE any delete; raising
    # here is caught by the caller's except → conn.rollback().
    discovery._guard_declared_source_data_loss(
        build.workspace, prev_counts, workspace_id=workspace_id,
        allow_empty=build.allow_empty, other_chunk_count=len(passages.chunks),
    )
    # Fail-closed empty-result guard. A registered workspace
    # whose source path/glob now resolves to zero files yields
    # no passages WITHOUT an exception (expand_paths returns empty).
    # Committing the delete below would silently wipe this
    # workspace's corpus. Keyed off `old` so it is workspace-scoped:
    # refuse only populated→empty; a legitimately-new empty
    # workspace (old empty) still indexes to 0. Mirrors the global
    # core's whole-index guard. Roll the (empty) tx back and
    # raise before any delete. Files this build saw and recorded as
    # unusable, such as a document over its own limit, are not that
    # case: their earlier copies go so the index matches the files.
    if not passages.chunks and old and not build.allow_empty and not left_out:
        conn.rollback()
        raise discovery.EmptyRebuildError(
            f"scoped re-index of workspace '{workspace_id}' produced "
            f"0 chunks but it currently has {_term_count(len(old), 'indexed corpus row')} "
            "— refusing to wipe it. Check the workspace root "
            "for a moved/empty source or a glob that now matches "
            "nothing. Set DAECORE_ALLOW_EMPTY_REBUILD=1 to force."
        )
    # One statement; the delete triggers still run for each row.
    cur.execute(
        'DELETE FROM chunks WHERE workspace_id = ? AND memory_id IS NULL',
        (workspace_id,),
    )

    cur.execute(
        "DELETE FROM chunk_parents WHERE workspace_id = ?",
        (workspace_id,),
    )
    for parent in passages.overflow_parents:
        chunk_projection.stage_chunk_parent(
            conn,
            chunk=parent,
            now_epoch=build.watermark.epoch,
        )

    for chunk, chunk_id in zip(passages.chunks, passages.ids, strict=True):
        chunk_projection.insert_chunk(
            conn, chunk=chunk, embedding=passages.vector(chunk_id), now_epoch=build.watermark.epoch,
        )
    from daecore.storage.index.document_writers import replace_workspace_documents

    replace_workspace_documents(conn, workspace_id, documents.values())
    return withdrawn_corpus_result_ids


def _stamp_workspace_index(conn, build: _ScopedBuild) -> None:
    """Stamp the index meta a scoped rebuild owns: its identity, and every build contract a per-file update must share."""
    stamp_index_identity(
        conn,
        build.config,
        embedder_model=build.embedder_model,
        embedder_dim=build.embedder_dim,
        watermark=build.watermark,
        config_hash=build.config.registry_signature or '',
    )
    for key, value in freshness.build_contract_meta_values(build.geometry).items():
        metadata.set_meta(conn, key, value)
