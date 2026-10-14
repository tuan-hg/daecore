"""Rebuilding one workspace's rows into the index."""
from __future__ import annotations

import dataclasses
import sys
import time
from pathlib import Path

from daecore import envconf
from daecore.config import Config
from daecore.retrieval import embedders, freshness, ingest_governor, workspace_resolution
from daecore.retrieval.build import discovery, facets, global_build
from daecore.retrieval.build import ingest as build_ingest
from daecore.retrieval.build import publication as build_publication
from daecore.retrieval.build import residency as build_residency
from daecore.storage.index import (
    chunk_projection,
    connections,
    ingestion_reports,
    metadata,
    model_policy,
    profiles,
    vector_encoding,
)
from daecore.term import Progress
from daecore.term import count as _term_count
from daecore.term import task as _term_task


def build_workspace_index(
    config: Config,
    registry,
    workspace_id: str,
    *,
    workspace_config_override: Config | None = None,
    workspace_config_overrides: dict[str, Config | None] | None = None,
    expected_source_preimages: tuple[tuple[Path, str], ...] | None = None,
    yield_to_manual_priority: bool = False,
) -> dict:
    """Incrementally (re)index ONLY `workspace_id` into the shared global index,
    surgically replacing that workspace's rows in one transaction and leaving
    every OTHER workspace + the memory store untouched. `daecore add <dir>`
    uses this so adding/updating one repo is O(that repo), not O(all registered
    workspaces) -- no re-walk / re-admit / re-embed of the others.

    Falls back to the trusted full `build_global_index` whenever a scoped update
    is not provably safe: the index file is absent (nothing to merge into), the
    target is the only registered workspace (scoped == full), or the on-disk
    embedder differs from the configured one (every stored vector would be a
    stale / dim-mismatched cache miss). The full path stays byte-unchanged.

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
    source_preimages = (
        {workspace_id: expected_source_preimages}
        if expected_source_preimages is not None else None
    )
    if workspace_refresh_requires_global(config, registry, workspace_id):
        if workspace_config_overrides is None and source_preimages is None:
            return global_build.build_global_index(
                config, registry,
                yield_to_manual_priority=yield_to_manual_priority,
            )
        return global_build.build_global_index(
            config, registry,
            workspace_config_overrides=workspace_config_overrides,
            workspace_source_preimages=source_preimages,
            yield_to_manual_priority=yield_to_manual_priority,
        )

    config = discovery._pin_build_authority_revision(config, registry)
    effective_embedder = config.embedder_model
    effective_dim = model_policy.infer_embed_dim(effective_embedder)
    probe = connections.open_db(str(serving))
    try:
        idx_model = metadata.get_meta(probe, 'embedder_model')
    finally:
        probe.close()
    if idx_model and idx_model != effective_embedder:
        # Whole index is stale under a new embedder — only a full rebuild is correct.
        if workspace_config_overrides is None and source_preimages is None:
            return global_build.build_global_index(
                config, registry,
                yield_to_manual_priority=yield_to_manual_priority,
            )
        return global_build.build_global_index(
            config, registry,
            workspace_config_overrides=workspace_config_overrides,
            workspace_source_preimages=source_preimages,
            yield_to_manual_priority=yield_to_manual_priority,
        )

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
        entry, embedder_model=effective_embedder, embed_for_admission=True,
    )
    if pcfg is None:
        return global_build.build_global_index(config, registry,
                                  yield_to_manual_priority=yield_to_manual_priority)
    if pcfg.workspace_id != workspace_id:
        pcfg = dataclasses.replace(pcfg, workspace_id=workspace_id)
    # Same opt-out the global core reads (~2582): lets an operator force a
    # populated→empty scoped wipe past the fail-closed empty-result guard below.
    allow_empty = bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'))
    # Watermark before the sources are read — see the global core.
    build_started_epoch = int(time.time())
    build_started_micro = time.time()
    with gens.generation_lease(src_path):
        try:
            discovery.validate_source_preimages(expected_source_preimages, root=pcfg.repo_root)
            ingestion_entries = []
            parse_outcomes: dict[tuple[str, str], object] = {}

            def _record_parse(source, path, outcome, chunks):
                ingestion_entries.extend(
                    build_ingest.ingestion_entries_for_parse(
                        pcfg,
                        source,
                        path,
                        outcome,
                        chunks,
                    )
                )
                if chunks:
                    from daecore.documents.identity import normalize_path

                    parse_outcomes.setdefault(
                        (source.name, normalize_path(str(chunks[0].get('source_path') or ''))),
                        outcome,
                    )

            raw = build_ingest.collect_chunks(pcfg, on_parsed=_record_parse)
            for c in raw:
                c['workspace_id'] = workspace_id
            from daecore.retrieval.build.identity import passage_geometry_for_config

            geometry = passage_geometry_for_config(config)
            raw = geometry.canonicalize(raw)

            gens.refuse_next_generation_candidate(src_path)
            target = gens.begin_generation(src_path)
            connections.snapshot_index_copy(serving, target)
        except BaseException:
            pcfg = discovery.release_discovery_content_snapshot(pcfg)
            raise

        try:
            result = _build_workspace_rows_into(
                config, target, pcfg, raw,
                workspace_id=workspace_id, entry=entry,
                effective_embedder=effective_embedder, effective_dim=effective_dim,
                allow_empty=allow_empty,
                ingestion_entries=ingestion_entries,
                parse_outcomes=parse_outcomes,
                geometry=geometry,
                started_epoch=build_started_epoch,
                started_micro=build_started_micro,
            )
            discovery.validate_source_preimages(expected_source_preimages, root=pcfg.repo_root)
            freshness._report_publication_drift(freshness.publication_drift_notes(
                pcfg,
                inventory=discovery._workspace_discovery_eligible(pcfg),
            ))
            config_withheld = discovery.config_revision_gate(
                [pcfg], root_config=config, registry=registry,
            )
            if config_withheld is not None:
                # Withheld exactly like a pre-flip interruption: the candidate
                # stays reusable, the enclosing finally releases the snapshot,
                # and the next build resolves the advanced configuration
                # revision. The prior generation keeps serving.
                result['publication_incomplete'] = config_withheld
                return result
            gens.commit_generation(src_path, target)  # quick_check + atomic pointer flip
        except BaseException as exc:
            # Same boundary as the full build: a failure at or after the
            # pointer replacement may leave the pointer naming this generation,
            # and discarding it would destroy the index being served.
            if not gens.generation_may_be_referenced(exc):
                global_build.discard_generation(target)
            raise
        finally:
            pcfg = discovery.release_discovery_content_snapshot(pcfg)
        gens.prune_generations(src_path)
        build_publication._clear_corpus_watcher_pause(scope=workspace_id)
        if config.authority_geometry_hash is not None:
            from daecore.workspace.availability import mark_caught_up

            if not mark_caught_up(entry):
                result.setdefault('unavailable_workspaces', {})[workspace_id] = (
                    'availability changed after publication; catch-up remains pending'
                )
        return result


def workspace_refresh_requires_global(config: Config, registry, workspace_id: str) -> bool:
    """Read-only projection of the scoped builder's full-rebuild fallbacks."""
    entry = next(
        (item for item in registry.workspaces if item.workspace_id == workspace_id),
        None,
    )
    serving, pointer_repair_required = global_build.resolve_rebuild_source(config.index_path)
    if pointer_repair_required:
        return True
    enabled_count = len(registry.enabled_workspaces())
    if (
        entry is None
        # Disabled workspaces are not build members, so a single ENABLED
        # workspace is the degenerate whole-index case.
        or enabled_count <= 1
        or not serving.exists()
        or not global_build.existing_index_is_populated(str(serving))
    ):
        return True
    try:
        probe = connections.open_db(str(serving))
        try:
            indexed_model = metadata.get_meta(probe, 'embedder_model')
            indexed_embedding_semantics = metadata.get_meta(
                probe,
                'embedding_semantic_sha256',
            )
        finally:
            probe.close()
    except Exception:  # noqa: BLE001 - uncertainty requires the safe full path
        return True
    if indexed_model and indexed_model != config.embedder_model:
        return True
    try:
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
    except Exception:  # noqa: BLE001 - uncertainty requires the safe full path
        return True
    if indexed_embedding_semantics != expected_embedding_semantics:
        return True
    expected_geometry_meta = freshness._build_contract_meta_values(expected_geometry)
    try:
        probe = connections.open_db(str(serving))
        try:
            return any(
                metadata.get_meta(probe, key) != value
                for key, value in expected_geometry_meta.items()
            )
        finally:
            probe.close()
    except Exception:  # noqa: BLE001 - uncertainty requires the safe full path
        return True


def _build_workspace_rows_into(
    config: Config, target: Path, pcfg, raw: list[dict], *,
    workspace_id: str, entry, effective_embedder: str, effective_dim: int,
    allow_empty: bool,
    ingestion_entries=(),
    parse_outcomes=None,
    geometry,
    started_epoch: int | None = None, started_micro: float | None = None,
) -> dict:
    """The scoped delete+insert body, run against an uninstalled generation.

    ``started_*`` carry the caller's pre-source-read watermark; see the global
    core for why the stamp must predate the read rather than the commit.
    ``parse_outcomes`` maps each parsed file, by source name and path, to its
    parse outcome, so each projected file gets its document.
    """
    conn = connections.open_db(str(target))
    try:
        chunk_projection.init_schema(conn, embed_dim=effective_dim)
        documents = _project_workspace_corpus(
            conn,
            pcfg,
            raw,
            workspace_id=workspace_id,
            parse_outcomes=parse_outcomes,
            started_micro=started_micro,
        )
        cache = freshness._read_existing_embeddings(
            conn, embedder_model=effective_embedder, embed_dim=effective_dim,
        )
        facet_cache = freshness.read_existing_facets(conn)
        ws_classifier = facets._load_ingest_classifier(pcfg)
        plan = facets._plan_facets(
            pcfg, raw, classifier=ws_classifier,
            facet_cache=facet_cache, workspace_id=workspace_id,
        )
        plans = [plan] if plan is not None else []

        initial_projection = geometry.project(raw)
        ded_chunks, ded_ids = _dedupe_passages(initial_projection, workspace_id)

        needs = [i for i, cid in enumerate(ded_ids) if cid not in cache]
        clf_total = sum(len(p['clf_idx']) for p in plans)
        embed_progress_units = {
            i: build_residency.estimate_embed_progress_units(
                ded_chunks[i].get('content') or '', effective_embedder,
            )
            for i in needs
        }
        embed_progress_total = sum(embed_progress_units.values())
        classify_progress_total = build_residency.estimate_classify_progress_units(clf_total)
        new_emb: dict[str, bytes] = {}
        embedder = None
        ingest_total = embed_progress_total + classify_progress_total
        with Progress(
            'Ingesting sources', ingest_total, stream=sys.stderr,
        ) as ingest:
            if ingest_total > 0:
                embedder = _load_ingest_models(
                    embed=bool(needs),
                    classify=bool(clf_total),
                    ws_classifier=ws_classifier,
                    effective_embedder=effective_embedder,
                )

            gov = ingest_governor.IngestRamGovernor(embedders.EMBED_BATCH_SIZE, note_fn=ingest.set_note)
            # Classify first, then embed — the same sequential segment order
            # the global candidate pipeline renders under "ingesting sources".
            t_classify = time.perf_counter()
            facets._run_classify(
                ws_classifier, plans, progress=ingest,
                progress_base=0,
                progress_span=classify_progress_total, governor=gov,
            )
            perf_classify_s = time.perf_counter() - t_classify
            for p in plans:
                facets._stamp_chunks_from_plan(p)
            final_projection = geometry.project(raw)
            final_chunks, final_ids = _dedupe_passages(final_projection, workspace_id)
            if final_ids != ded_ids:
                raise AssertionError("facet stamping changed passage identity")
            ded_chunks = final_chunks
            overflow_parents = final_projection.overflow_parents

            perf_embed_s = _embed_missing_vectors(
                embedder,
                gov,
                ingest,
                needs=needs,
                ded_chunks=ded_chunks,
                ded_ids=ded_ids,
                new_emb=new_emb,
                embed_progress_units=embed_progress_units,
                classify_progress_total=classify_progress_total,
            )

            now_epoch = (
                int(time.time()) if started_epoch is None else started_epoch
            )
            watermark_micro = (
                time.time() if started_micro is None else started_micro
            )
            cur = conn.cursor()
            cur.execute('BEGIN')
            try:
                ingestion_reports.begin_ingestion_report(
                    conn,
                    **build_ingest.ingestion_report_header(pcfg),
                )
                ingestion_reports.upsert_ingestion_entries(
                    conn,
                    tuple(build_ingest.ingestion_report_seed_entries(pcfg))
                    + tuple(ingestion_entries),
                )
                withdrawn_corpus_result_ids = _replace_workspace_rows(
                    conn,
                    cur,
                    pcfg,
                    workspace_id=workspace_id,
                    ded_chunks=ded_chunks,
                    ded_ids=ded_ids,
                    cache=cache,
                    new_emb=new_emb,
                    overflow_parents=overflow_parents,
                    documents=documents,
                    allow_empty=allow_empty,
                    now_epoch=now_epoch,
                )
                _write_workspace_index_meta(
                    conn,
                    config,
                    effective_embedder=effective_embedder,
                    effective_dim=effective_dim,
                    now_epoch=now_epoch,
                    watermark_micro=watermark_micro,
                    geometry=geometry,
                )
                build_residency.record_ingest_perf(
                    conn, build_residency._ingest_perf_sig(effective_embedder, ws_classifier),
                    embed_ms=(perf_embed_s * 1000 / len(needs)) if needs else None,
                    embed_n=len(needs),
                    classify_ms=(
                        (perf_classify_s * 1000 / clf_total) if clf_total else None
                    ),
                    classify_n=clf_total,
                )
                workspace_resolution.persist_workspace_source_metadata(
                    conn,
                    workspace_id=workspace_id,
                    config=pcfg,
                )

                ingestion_reports.finalize_ingestion_report(conn, workspace_id)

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

            if embedder is not None:
                del embedder
        return {
            'chunk_count': profiles.get_chunk_count(conn),
            'workspace': workspace_id,
            'embedded': len(needs),
            'cached': len(ded_ids) - len(needs),
            'scoped': True,
        }
    finally:
        conn.close()


def _project_workspace_corpus(
    conn,
    pcfg,
    raw: list[dict],
    *,
    workspace_id: str,
    parse_outcomes,
    started_micro: float | None,
) -> dict:
    """Project the workspace's parsed chunks as corpus rows; return each projected file's document by path."""
    from datetime import UTC, datetime

    from daecore.retrieval.projection import (
        CorpusProjector,
        project_sources,
        read_previous_source_revisions,
    )
    from daecore.storage.index.schema import PROJECTION_VERSION

    projection_epoch = time.time() if started_micro is None else started_micro
    projection_time = datetime.fromtimestamp(
        projection_epoch,
        tz=UTC,
    ).isoformat().replace('+00:00', 'Z')
    for chunk in raw:
        chunk['workspace_id'] = workspace_id
    project_sources(
        CorpusProjector(
            projection_version=PROJECTION_VERSION,
            updated_at=projection_time,
            previous_revisions=read_previous_source_revisions(conn),
        ),
        raw,
        pcfg.sources,
        archive=pcfg.archive,
    )
    from daecore.documents.identity import normalize_path
    from daecore.retrieval.document_projection import document_for_file

    files: dict[tuple[str, str], list[dict]] = {}
    for chunk in raw:
        files.setdefault(
            (str(chunk.get('source') or ''), normalize_path(str(chunk.get('source_path') or ''))),
            [],
        ).append(chunk)
    documents = {}
    for (source_name, source_path), file_chunks in files.items():
        if source_path in documents:
            continue  # the first source occurrence of a file owns its document
        document = document_for_file(
            workspace_id=workspace_id,
            outcome=(parse_outcomes or {}).get((source_name, source_path)),
            projected_chunks=file_chunks,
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


def _load_ingest_models(*, embed: bool, classify: bool, ws_classifier, effective_embedder: str):
    """Load the models the ingest needs under one progress line; return the embedder, or None."""
    embedder = None
    with _term_task('Loading models', stream=sys.stderr) as _t:
        detail = []
        if embed:
            embedder = embedders.make_embedder(
                providers=embedders.embedder_providers(), model_id=effective_embedder,
            )
            detail.append(effective_embedder)
        if classify and ws_classifier is not None:
            _force = getattr(ws_classifier, '_load', None)
            if callable(_force):
                _force()
            _cv = getattr(ws_classifier, 'version', None)
            detail.append(str(_cv) if _cv else 'comprehension')
        _t.stop(detail=' + '.join(detail) if detail else None)
    return embedder


def _embed_missing_vectors(
    embedder,
    gov,
    ingest,
    *,
    needs: list[int],
    ded_chunks: list[dict],
    ded_ids: list[str],
    new_emb: dict[str, bytes],
    embed_progress_units: dict[int, int],
    classify_progress_total: int,
) -> float:
    """Embed the passages without a cached vector into ``new_emb``; return the seconds it took."""
    perf_embed_s = 0.0
    if needs:
        # Longest-first for homogeneous adaptive batches; order-free
        # (results keyed by chunk id). Mirrors the global core.
        needs.sort(
            key=lambda j: len(ded_chunks[j].get('content') or ''),
            reverse=True,
        )
        done_embed_units = 0
        pos = 0
        # Same shared bar, same boundary as the global build: the
        # classify segment's rate does not describe the embed segment.
        ingest.rebaseline_eta()
        t_embed = time.perf_counter()
        while pos < len(needs):
            bs = gov.before_batch()
            window = needs[pos:pos + bs]
            wtexts = [ded_chunks[j]['content'] for j in window]
            for off, emb in enumerate(
                embedder.embed(wtexts, batch_size=bs, parallel=None)
            ):
                new_emb[ded_ids[window[off]]] = vector_encoding.pack_embedding(emb)
                done_embed_units += embed_progress_units.get(window[off], 1)
                ingest.update(classify_progress_total + done_embed_units)
            pos += len(window)
        perf_embed_s = time.perf_counter() - t_embed
    return perf_embed_s


def _replace_workspace_rows(
    conn,
    cur,
    pcfg,
    *,
    workspace_id: str,
    ded_chunks: list[dict],
    ded_ids: list[str],
    cache: dict,
    new_emb: dict[str, bytes],
    overflow_parents: list[dict],
    documents: dict,
    allow_empty: bool,
    now_epoch: int,
) -> list[str]:
    """Replace the workspace's corpus rows, overflow parents and documents inside the open transaction; return
    the ids of the corpus results withdrawn.

    CORPUS rows only. Memory records are projected into `chunks`
    carrying their ORIGIN workspace_id (memory/index_projection.py),
    so an unscoped `WHERE workspace_id = ?` would also delete the
    target workspace's origin-memory rows — and the scoped path does
    NOT re-project memory (the full refresh / outbox hook own that),
    which would silently drop them from the index. `memory_id IS NULL`
    is the corpus/memory discriminator (storage chunks schema).
    """
    old = cur.execute(
        'SELECT id, rowid, source FROM chunks '
        'WHERE workspace_id = ? AND memory_id IS NULL',
        (workspace_id,),
    ).fetchall()
    withdrawn_corpus_result_ids = sorted(
        {str(row['id']) for row in old} - set(ded_ids)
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
        pcfg, prev_counts, workspace_id=workspace_id,
        allow_empty=allow_empty, other_chunk_count=len(ded_chunks),
    )
    # Fail-closed empty-result guard. A registered workspace
    # whose source path/glob now resolves to zero files yields
    # ded_chunks=[] WITHOUT an exception (expand_paths returns empty).
    # Committing the delete below would silently wipe this
    # workspace's corpus. Keyed off `old` so it is workspace-scoped:
    # refuse only populated→empty; a legitimately-new empty
    # workspace (old empty) still indexes to 0. Mirrors the global
    # core's whole-index guard. Roll the (empty) tx back and
    # raise before any delete.
    if not ded_chunks and old and not allow_empty:
        conn.rollback()
        raise discovery.EmptyRebuildError(
            f"scoped re-index of workspace '{workspace_id}' produced "
            f"0 chunks but it currently has {_term_count(len(old), 'indexed corpus row')} "
            "— refusing to wipe it. Check the workspace root "
            "for a moved/empty source or a glob that now matches "
            "nothing. Set DAECORE_ALLOW_EMPTY_REBUILD=1 to force."
        )
    for r in old:
        cur.execute('DELETE FROM chunks WHERE id = ?', (r['id'],))

    cur.execute(
        "DELETE FROM chunk_parents WHERE workspace_id = ?",
        (workspace_id,),
    )
    for parent in overflow_parents:
        chunk_projection.stage_chunk_parent(
            conn,
            chunk=parent,
            now_epoch=now_epoch,
        )

    for c, cid in zip(ded_chunks, ded_ids, strict=True):
        emb = cache.get(cid) or new_emb[cid]
        chunk_projection.insert_chunk(
            conn, chunk=c, embedding=emb, now_epoch=now_epoch,
        )
    from daecore.storage.index.document_writers import replace_workspace_documents

    replace_workspace_documents(conn, workspace_id, documents.values())
    return withdrawn_corpus_result_ids


def _write_workspace_index_meta(
    conn,
    config: Config,
    *,
    effective_embedder: str,
    effective_dim: int,
    now_epoch: int,
    watermark_micro: float,
    geometry,
) -> None:
    """Stamp the index meta a scoped rebuild owns: the embedder identity, the freshness watermark, the config
    and authority hashes, and the chunking, passage and resolver contracts."""
    from uuid import uuid4 as _uuid4

    from daecore.chunking.contract import CHUNKING_CONTRACT_VERSION, GEOMETRY_VERSION
    from daecore.config import effective_embedder_max_seq

    metadata.set_meta(conn, 'embedder_model', effective_embedder)
    from daecore.inference.model.registry import embed_model_fingerprint
    metadata.set_meta(
        conn,
        'embedder_fingerprint',
        embed_model_fingerprint(effective_embedder),
    )
    metadata.set_meta(conn, 'embedder_dim', str(effective_dim))
    metadata.set_meta(
        conn, 'embedder_max_seq',
        str(effective_embedder_max_seq(effective_embedder)),
    )
    metadata.set_meta(conn, 'indexed_at', str(now_epoch))
    metadata.set_meta(conn, 'indexed_at_micro', repr(watermark_micro))
    metadata.set_meta(conn, 'rebuild_nonce', _uuid4().hex)
    metadata.set_meta(conn, 'config_hash', config.registry_signature or '')
    authority_geometry_hash = getattr(
        config, 'authority_geometry_hash', None,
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
        "chunking_contract_version",
        str(CHUNKING_CONTRACT_VERSION),
    )
    metadata.set_meta(conn, "geometry_version", GEOMETRY_VERSION)
    metadata.set_meta(
        conn,
        "passage_counter_sha256",
        geometry.counter.identity,
    )
    metadata.set_meta(
        conn,
        "passage_total_tokens",
        str(geometry.max_total_tokens),
    )
    from daecore.documents.text import RESOLVER_CONTRACT_VERSION

    metadata.set_meta(
        conn,
        "resolver_contract_version",
        str(RESOLVER_CONTRACT_VERSION),
    )
