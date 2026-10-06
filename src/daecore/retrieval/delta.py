"""Single-file updates the watcher applies to the published index."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

from daecore.config import Config
from daecore.parsers import expand_paths
from daecore.retrieval import embedders, freshness
from daecore.retrieval.build import discovery, facets
from daecore.retrieval.build import ingest as build_ingest
from daecore.retrieval.build import source as build_source
from daecore.retrieval.workspace_resolution import (
    _sources_from_admission_report,
    _workspace_manifest_payload,
    _ws_source_manifest_key,
)
from daecore.storage.index import (
    chunk_projection,
    connections,
    errors,
    ingestion_reports,
    metadata,
    profiles,
    vector_encoding,
)
from daecore.term import task as _term_task


def _embed_delta_texts(texts, *, document_embedder, model_id):
    """Embed one file's inserted chunks in bounded, device-yielding batches.

    A caller-provided resident session (the daemon watcher's) removes the
    per-file cold load; without one a dedicated session is constructed and
    released, the reconcile/CLI posture. The managed encoder owns resource
    planning and releases the device gate between native batches. This outer
    window bounds the file's input/output buffering, not GPU ownership.

    Resident-session outcomes feed the shared circuit breaker: a failure
    retires the residency (the daemon getter refuses to hand the session out
    again until the breaker allows a retry), a success closes it. A
    :class:`~daecore.inference.profile.ResidencyRefused` from a lazy
    resident handle passes through un-recounted — its owner already fed the
    breaker, and a cooldown deferral must not masquerade as a fresh failure.
    """
    if not texts:
        # Deletions, renames, and unchanged-content events embed nothing:
        # they must not resolve a resident session or touch the breaker.
        return []
    providers = embedders.embedder_providers()
    owned = None
    model = document_embedder
    if model is None:
        # Spin on stderr so the wait is legible. On a non-TTY stream this
        # degrades to a single `label …` line then the result.
        with _term_task('loading embedder', stream=sys.stderr) as _t:
            owned = embedders.make_embedder(providers=providers, model_id=model_id)
            _t.stop(detail=model_id)
        model = owned
    from daecore.inference.profile import ResidencyRefused

    out = []
    try:
        for start in range(0, len(texts), embedders.EMBED_BATCH_SIZE):
            batch = texts[start:start + embedders.EMBED_BATCH_SIZE]
            out.extend(model.embed(batch, batch_size=embedders.EMBED_BATCH_SIZE, parallel=None))
    except ResidencyRefused:
        raise
    except Exception as exc:
        if owned is None:
            from daecore.inference.profile import ModelRole, note_failure

            note_failure(
                ModelRole.CORPUS_EMBEDDING,
                exc,
            )
        raise
    else:
        if owned is None and texts:
            from daecore.inference.profile import ModelRole, note_success

            note_success(ModelRole.CORPUS_EMBEDDING)
    finally:
        if owned is not None:
            del owned
    return out


def matching_source(
    config: Config, abs_path: Path
) -> tuple[object, str] | None:
    """Find the first `[[sources]]` block matching `abs_path` (post-exclude).

    Returns `(source_config, normalized_source_path)` or None if no
    source matches OR every match is excluded by `exclude_globs`.

    First-match semantics: when multiple sources' globs cover the same
    file, the one declared first in its authority workspace stanza wins. Documented
    in README; `daecore doctor` warns on overlap. A full refresh walks all
    sources and dedupes via chunk_id, preserving today's
    behavior on the periodic-rebuild path.
    """
    abs_path = abs_path.resolve()
    for source in config.sources:
        for resolved in expand_paths(
            source.path,
            source.path_glob,
            source.glob,
            source.recursive,
            config.repo_root,
            exclude_globs=source.exclude_globs,
        ):
            try:
                if resolved.resolve() == abs_path:
                    return source, build_source.normalize_source_path(abs_path, config.repo_root)
            except OSError:
                continue
    return None


def delta_update_for_file(
    config: Config,
    abs_path: Path,
    *,
    bump_watermark: bool = True,
    refresh_discovered_admission: bool = False,
    document_embedder=None,
    resident_classifier: bool = False,
) -> dict:
    """Apply a chunk-level diff for a single source file.

    Returns: `{action, source_path, inserted, deleted, unchanged, chunk_count}`
    where `action ∈ {'created', 'modified', 'deleted', 'no_match', 'no_chunks'}`.

    Semantics:
      - File missing on disk → DELETE all chunks where source_path matches.
      - File present + no chunks in DB → CREATE (insert all parsed chunks).
      - File present + chunks in DB → MODIFY (set diff by chunk_id).

    Atomicity: all DELETE/INSERT/meta updates run in a single SQLite
    transaction. On error, rollback leaves the index unchanged.

    `bump_watermark` (default True): advance the index-wide freshness
    meta (`indexed_at`/`indexed_at_micro`/`rebuild_nonce`) in this file's
    own transaction. The single-file watcher path needs per-file freshness,
    so it keeps the default. A batch planner sets it False and bumps once at
    the end so a mid-batch failure leaves the OLD watermark, letting a retry
    re-discover every still-modified file (the chunk/facet writes
    still commit per file regardless — only the watermark is deferred).

    `refresh_discovered_admission` is reserved for publication convergence,
    which supplies a config carrying a freshly approved receipt for this path.
    Ordinary watcher calls keep the default and therefore cannot inherit a
    stale admission decision.

    `document_embedder`: an already-resident corpus-embedding session (the
    daemon's watcher passes its singleton so each changed file stops paying a
    cold model load). None constructs and releases a dedicated session, the
    reconcile/CLI posture.

    `resident_classifier`: only a live watcher opts into the serving model's
    lifetime. Build reconciliation and one-shot callers keep their own session.

    Caller responsibility:
      - Hold `_rebuild_lock` to serialize against full rebuilds.
      - Result-cache invalidation is the caller's concern (see
        ``server.corpus_mutation.CorpusMutation.apply_delta_event``).
    """
    abs_path = Path(abs_path)
    repo_root = Path(config.repo_root)
    file_exists = abs_path.exists() and abs_path.is_file()

    # Workspace scoping (global multi-workspace index). `config.workspace_id` is
    # set by `resolve_workspace_config` for the workspace this file belongs to;
    # it namespaces every `chunk_projection.chunk_id` and tags inserted chunks so two
    # absorbed repos with an identical file at the same relative path keep
    # distinct rows in the shared index. None (single-repo) reproduces the
    # original 3-arg id + an unscoped SELECT/DELETE byte-for-byte.
    workspace_id = getattr(config, 'workspace_id', None)

    # Normalize path even when the file is gone — the DELETE path
    # still needs to know what `source_path` to target.
    source_path_str = build_source.normalize_source_path(abs_path, repo_root)

    parsed_chunks: list[dict] = []
    parser_evidence_chunks: list[dict] = []
    canonical_chunks: list[dict] = []
    overflow_parents: list[dict] = []
    geometry = None
    parse_outcome = None
    source = None
    readmission_entries = []
    admission_allows_projection = True
    if file_exists:
        if refresh_discovered_admission:
            readmission_entries, admission_allows_projection = _readmission_evidence(
                config, source_path_str,
            )
        if admission_allows_projection:
            match = matching_source(config, abs_path)
            if match is None:
                return {
                    'action': 'no_match',
                    'source_path': source_path_str,
                    'inserted': 0, 'deleted': 0, 'unchanged': 0,
                    'chunk_count': 0,
                }
            source, source_path_str = match
            if refresh_discovered_admission and source.origin != "discovered":
                raise ValueError(
                    "only discovery-owned sources carry refreshed admission evidence"
                )

    file_is_projected = file_exists and admission_allows_projection
    if file_is_projected:
        parse_outcome, parser_evidence_chunks, geometry, canonical_chunks = _parse_for_projection(
            config, source, abs_path, repo_root,
        )

    effective_embedder = config.embedder_model

    # Resolve to the installed generation before the existence gate: under a
    # pointer layout the bare index_path does not exist, and bailing here
    # would silently kill every watcher delta until the next full refresh.
    from daecore.storage.index.pointer import resolve_index_path

    db_path = str(resolve_index_path(Path(config.index_path)))
    if not Path(db_path).exists():
        # No index yet — nothing to delta against. Caller should run a
        # full build_index first.
        return {
            'action': 'no_index',
            'source_path': source_path_str,
            'inserted': 0, 'deleted': 0, 'unchanged': 0,
            'chunk_count': 0,
            'parse_outcome': (
                parse_outcome.to_dict() if parse_outcome is not None else None
            ),
        }

    conn = connections.open_db(db_path)
    try:
        if geometry is None:
            from daecore.retrieval.build.identity import passage_geometry_for_config

            geometry = passage_geometry_for_config(config)
        _check_index_contracts(conn, geometry)
        rows, parent_rows = _existing_rows(conn, source_path_str, workspace_id)
        if not file_exists and not refresh_discovered_admission:
            _refuse_unadmitted_discovered_deletion(conn, workspace_id, source_path_str)
        existing_ids = {r['id']: r['rowid'] for r in rows}
        existing_id_set = set(existing_ids)
        existing_parent_ids = {str(row["id"]) for row in parent_rows}
        # The previous projection's parser entry tells a real edit from an
        # mtime-only touch through its input hash: True when the bytes hash
        # to what the previous projection parsed, False for changed bytes or
        # a first projection with no previous entry, None when the file is
        # not projected. The flag feeds the cold-start replay telemetry and
        # changes no projection decision.
        content_unchanged: bool | None = None
        if file_is_projected:
            content_unchanged = _content_unchanged(
                conn, workspace_id, source, source_path_str, parse_outcome,
            )
        # Search/filter-visible projection fields used to decide whether the
        # live searcher's cached rowid sets need invalidation.
        old_facets = {
            r['id']: (
                r['content_type'], r['origin'], r['origin_subtype'], r['corpus_state'],
            )
            for r in rows
        }

        document = None
        if file_is_projected and canonical_chunks:
            parsed_chunks, overflow_parents, document = _project_file(
                config,
                conn,
                source,
                canonical_chunks,
                geometry=geometry,
                workspace_id=workspace_id,
                source_path_str=source_path_str,
                parse_outcome=parse_outcome,
                resident_classifier=resident_classifier,
            )

        new_ids = [
            chunk_projection.resolve_chunk_id(chunk, workspace_id=workspace_id)
            for chunk in parsed_chunks
        ]
        new_id_set = set(new_ids)
        new_parent_ids = {
            str(parent.get("id") or parent.get("parent_id") or "") for parent in overflow_parents
        }
        if "" in new_parent_ids:
            raise ValueError("overflow parent requires a stable parent id")
        to_delete = existing_id_set - new_id_set
        to_insert = [
            c for c, cid in zip(parsed_chunks, new_ids, strict=True)
            if cid not in existing_id_set
        ]
        unchanged = existing_id_set & new_id_set

        # Embed inserts BEFORE the transaction. ONNX inference can take
        # 100ms+ per chunk; doing it inside the transaction would hold
        # SQLite write locks longer than necessary.
        new_embeddings = _embed_inserts(
            to_insert,
            workspace_id=workspace_id,
            document_embedder=document_embedder,
            model_id=effective_embedder,
        )

        # Single transaction: apply all deletes + inserts atomically.
        cur = conn.cursor()
        cur.execute('BEGIN')
        try:
            report_workspace_id = str(workspace_id or '')
            previous_report = _record_ingestion_evidence(
                conn,
                config,
                source,
                abs_path,
                source_path_str=source_path_str,
                report_workspace_id=report_workspace_id,
                file_exists=file_exists,
                file_is_projected=file_is_projected,
                refresh_discovered_admission=refresh_discovered_admission,
                readmission_entries=readmission_entries,
                parse_outcome=parse_outcome,
                parser_evidence_chunks=parser_evidence_chunks,
            )
            now_epoch = _apply_chunk_diff(
                conn,
                cur,
                to_delete=to_delete,
                to_insert=to_insert,
                new_embeddings=new_embeddings,
                stale_parent_ids=existing_parent_ids - new_parent_ids,
                overflow_parents=overflow_parents,
                document=document,
                workspace_id=workspace_id,
                source_path_str=source_path_str,
            )
            facets_restamped = _restamp_unchanged_chunks(
                conn,
                parsed_chunks=parsed_chunks,
                unchanged_ids=unchanged,
                old_facets=old_facets,
                workspace_id=workspace_id,
                now_epoch=now_epoch,
            )
            _write_delta_meta(
                conn,
                config,
                report_workspace_id=report_workspace_id,
                now_epoch=now_epoch,
                bump_watermark=bump_watermark,
                refresh_discovered_admission=refresh_discovered_admission,
            )
            ingestion_reports.finalize_ingestion_report(
                conn,
                report_workspace_id,
                changed_paths=(source_path_str,),
                previous_report_sha256=previous_report.report_sha256,
            )
            from daecore.memory.projection_outbox import (
                enqueue_query_result_withdrawals,
            )

            # The corpus row deletion and its durable handoff to the memory
            # owner are one index transaction.  The worker removes delivered
            # links later, so store contention cannot turn a committed file
            # update into a failed watcher event.
            enqueue_query_result_withdrawals(conn, to_delete)
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        # Determine action label for the SSE event consumer.
        if not file_exists:
            action = 'deleted'
        elif not file_is_projected:
            action = 'no_chunks'
        elif not existing_id_set:
            action = 'created'
        elif to_insert or to_delete:
            action = 'modified'
        else:
            action = 'no_chunks'  # no-op (e.g., file touched but content unchanged)

        # `inserted_ids` / `deleted_ids` let the SSE consumer animate the
        # affected chunks without refetching and diffing the whole index.
        inserted_ids = [
            chunk_projection.resolve_chunk_id(c, workspace_id=workspace_id)
            for c in to_insert
        ]
        deleted_ids = list(to_delete)

        result = {
            'action': action,
            'source_path': source_path_str,
            'inserted': len(to_insert),
            'deleted': len(to_delete),
            'unchanged': len(unchanged),
            'chunk_count': profiles.get_chunk_count(conn),
            'inserted_ids': inserted_ids,
            'deleted_ids': deleted_ids,
            'parse_outcome': (
                parse_outcome.to_dict() if parse_outcome is not None else None
            ),
            # True when an unchanged chunk's facet-filter columns moved on a
            # zero-insert edit (for example, a frontmatter state flip) — the
            # watcher uses it to invalidate the searcher's facet-rowid cache,
            # which inserted/deleted counts alone would miss.
            'facets_restamped': facets_restamped,
            # True when this occurrence's bytes hash to what the previous
            # projection parsed, so the replay did no useful work; False for
            # changed bytes or a first projection; None when the file was
            # not projected.
            'content_unchanged': content_unchanged,
        }
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001 untriaged
            pass
    return result


def _readmission_evidence(config: Config, source_path_str: str) -> tuple[list, bool]:
    """The one fresh admission or walker entry publication convergence carries for this path, and whether it
    admits the file."""
    readmission_entries = [
        entry
        for entry in build_ingest._ingestion_report_seed_entries(config)
        if entry.source_path == source_path_str
        and entry.entry_kind in {"admission", "walker"}
    ]
    if len(readmission_entries) != 1:
        raise discovery.DiscoveryInputsChangedError(
            f"changed discovery-owned file {source_path_str!r} has no "
            "unique admission or walker evidence; retry the build"
        )
    evidence = readmission_entries[0]
    admission_allows_projection = (
        evidence.entry_kind == "admission"
        and evidence.verdict == "admit"
    )
    return readmission_entries, admission_allows_projection


def _parse_for_projection(config: Config, source, abs_path: Path, repo_root: Path):
    """Parse the file and canonicalize its chunks under the passage geometry.

    Returns the parse outcome, the parser's chunks as ingestion evidence, the geometry, and the canonical
    chunks. Only projected canonical rows may reach storage: a canonicalizer is allowed to remove parser output
    (for example scalar hygiene).
    """
    parsed_chunks, parse_outcome = build_source._parse_source_path(
        source, abs_path, repo_root,
    )
    parser_evidence_chunks = [dict(chunk) for chunk in parsed_chunks]
    from daecore.retrieval.build.identity import passage_geometry_for_config

    geometry = passage_geometry_for_config(config)
    canonical_chunks = geometry.canonicalize(parsed_chunks)
    return parse_outcome, parser_evidence_chunks, geometry, canonical_chunks


def _check_index_contracts(conn, geometry) -> None:
    """Refuse a delta into an index whose passage geometry, document rules or embedding identity differ."""
    mismatched_contracts = freshness._build_contract_meta_mismatches(conn, geometry)
    if mismatched_contracts:
        raise errors.PassageGeometryMismatchError(
            "index passage geometry or document rules do not match this "
            f"runtime ({mismatched_contracts}); run `daecore refresh --all`"
        )
    compat_fault = freshness.embed_compat_mismatch(conn)
    if compat_fault:
        raise errors.EmbeddingCompatibilityMismatchError(compat_fault)


def _existing_rows(conn, source_path_str: str, workspace_id):
    """The file's corpus rows and overflow parents in the index.

    Scope the existing-row lookup by workspace when this is a global-index
    delta. A bare `WHERE source_path = ?` would match a SIBLING workspace's
    same-relative-path rows. The `AND workspace_id = ?` clause is added ONLY
    when workspace_id is set — for single-repo (None) the legacy rows carry
    `workspace_id IS NULL`, and `= NULL` matches nothing, so the unscoped
    form is kept byte-identical (avoids the NULL-comparison trap).
    """
    if workspace_id:
        rows = conn.execute(
            "SELECT id, rowid, content_type, origin, origin_subtype, "
            "corpus_state FROM chunks WHERE memory_id IS NULL "
            "AND source_path = ? AND workspace_id = ?",
            (source_path_str, workspace_id),
        ).fetchall()
        parent_rows = conn.execute(
            "SELECT id FROM chunk_parents WHERE source_path = ? AND workspace_id = ?",
            (source_path_str, workspace_id),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT id, rowid, content_type, origin, origin_subtype, "
            "corpus_state FROM chunks WHERE memory_id IS NULL "
            "AND source_path = ?",
            (source_path_str,),
        ).fetchall()
        parent_rows = conn.execute(
            "SELECT id FROM chunk_parents WHERE source_path = ?",
            (source_path_str,),
        ).fetchall()
    return rows, parent_rows


def _refuse_unadmitted_discovered_deletion(conn, workspace_id, source_path_str: str) -> None:
    """A discovery-owned file may leave the index only with fresh admission evidence."""
    discovered_admission = conn.execute(
        "SELECT 1 FROM ingestion_report_entries "
        "WHERE workspace_id = ? AND entry_kind = 'admission' "
        "AND source_path = ? AND origin = 'discovered' "
        "AND verdict = 'admit' LIMIT 1",
        (str(workspace_id or ''), source_path_str),
    ).fetchone()
    if discovered_admission is not None:
        raise ingestion_reports.IngestionReportIntegrityError(
            "a discovery-owned deletion requires fresh admission "
            "evidence; run a full refresh"
        )


def _content_unchanged(conn, workspace_id, source, source_path_str: str, parse_outcome) -> bool:
    """Whether the file's bytes hash to what the previous projection parsed."""
    previous_entry = conn.execute(
        "SELECT input_content_sha256 FROM ingestion_report_entries "
        "WHERE workspace_id = ? AND entry_kind = 'parser' "
        "AND source_name = ? AND source_path = ?",
        (str(workspace_id or ''), source.name, source_path_str),
    ).fetchone()
    previous_hash = (
        previous_entry['input_content_sha256']
        if previous_entry is not None else None
    )
    return bool(
        previous_hash is not None
        and parse_outcome is not None
        and parse_outcome.input_content_hash == previous_hash
    )


def _project_file(
    config: Config,
    conn,
    source,
    canonical_chunks: list[dict],
    *,
    geometry,
    workspace_id,
    source_path_str: str,
    parse_outcome,
    resident_classifier: bool,
):
    """Stamp facets, project the canonical chunks, and cut passages; return the passages, the overflow parents
    and the file's document.

    Facets belong to canonical semantic units. Residual model-window
    children inherit that one stamp; classifying children independently
    would make a source's label depend on the passage cut points.
    """
    # Sections whose content survived the edit keep their stored
    # stamps (the classifier is keyed by content, and the cache is
    # invalidated by classifier identity); only new sections reach
    # the model, and the lazily loaded classifier never loads when
    # every section hits.
    facets.classify_and_stamp_facets(
        config,
        canonical_chunks,
        classifier=facets._load_ingest_classifier(config, resident=resident_classifier),
        facet_cache=freshness.read_existing_facets(
            conn,
            workspace_id=str(workspace_id or '') or None,
            source_path=source_path_str,
        ),
        workspace_id=workspace_id,
    )
    resolved_workspace_id = str(workspace_id or "")
    if not resolved_workspace_id:
        raise ValueError("incremental corpus projection requires a workspace id")
    for chunk in canonical_chunks:
        chunk["workspace_id"] = resolved_workspace_id
    from datetime import UTC, datetime

    from daecore.retrieval.projection import (
        CorpusProjector,
        read_previous_source_revisions,
    )
    from daecore.storage.index.schema import PROJECTION_VERSION

    projection_time = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    CorpusProjector(
        projection_version=PROJECTION_VERSION,
        updated_at=projection_time,
        previous_revisions=read_previous_source_revisions(conn),
    ).project_source(canonical_chunks, source, archive=config.archive)
    if geometry is None:
        raise AssertionError("projected source has no passage geometry")
    projection = geometry.project(canonical_chunks)
    passages = projection.passages
    overflow_parents = projection.overflow_parents
    from daecore.retrieval.document_projection import document_for_file

    document = document_for_file(
        workspace_id=resolved_workspace_id,
        outcome=parse_outcome,
        projected_chunks=canonical_chunks,
    )
    return passages, overflow_parents, document


def _embed_inserts(to_insert: list[dict], *, workspace_id, document_embedder, model_id) -> dict[str, bytes]:
    """Packed vectors for the chunks the delta inserts, by chunk id."""
    new_embeddings: dict[str, bytes] = {}
    if to_insert:
        texts = [c['content'] for c in to_insert]
        insert_ids = [
            chunk_projection.resolve_chunk_id(c, workspace_id=workspace_id)
            for c in to_insert
        ]
        # strict: ids and embeddings derive from the same to_insert list; a
        # short embed batch must raise, not mispair vectors against ids.
        for cid, emb in zip(
            insert_ids,
            _embed_delta_texts(
                texts,
                document_embedder=document_embedder,
                model_id=model_id,
            ),
            strict=True,
        ):
            new_embeddings[cid] = vector_encoding.pack_embedding(emb)
    return new_embeddings


def _record_ingestion_evidence(
    conn,
    config: Config,
    source,
    abs_path: Path,
    *,
    source_path_str: str,
    report_workspace_id: str,
    file_exists: bool,
    file_is_projected: bool,
    refresh_discovered_admission: bool,
    readmission_entries: list,
    parse_outcome,
    parser_evidence_chunks: list[dict],
):
    """Bring the workspace's ingestion report up to this file inside the delta's transaction; return the
    report summary it verified first."""
    previous_report = ingestion_reports.verify_ingestion_report_summary(
        conn,
        report_workspace_id,
    )
    if refresh_discovered_admission:
        ingestion_reports.refresh_ingestion_report_header(
            conn,
            previous_report_sha256=previous_report.report_sha256,
            **build_ingest._ingestion_report_header(config),
        )
    if file_is_projected:
        ingestion_reports.upsert_ingestion_entries(
            conn,
            [
                *readmission_entries,
                *build_ingest._ingestion_entries_for_parse(
                    config,
                    source,
                    abs_path,
                    parse_outcome,
                    parser_evidence_chunks,
                ),
            ],
        )
    elif file_exists and refresh_discovered_admission:
        # A present discovery-owned file can cease to be admissible.
        # Persist its fresh reject/walker evidence, remove the prior
        # parser/admit relationship, and project it as zero chunks.
        ingestion_reports.upsert_ingestion_entries(conn, readmission_entries)
        ingestion_reports.delete_ingestion_entries_for_path(
            conn,
            workspace_id=report_workspace_id,
            source_path=source_path_str,
            admitted_only=True,
        )
    else:
        ingestion_reports.delete_ingestion_entries_for_path(
            conn,
            workspace_id=report_workspace_id,
            source_path=source_path_str,
            admitted_only=not refresh_discovered_admission,
        )
    return previous_report


def _apply_chunk_diff(
    conn,
    cur,
    *,
    to_delete,
    to_insert: list[dict],
    new_embeddings: dict[str, bytes],
    stale_parent_ids,
    overflow_parents: list[dict],
    document,
    workspace_id,
    source_path_str: str,
) -> int:
    """Delete, stage and insert the file's rows and move its document; return the epoch they were stamped with."""
    for chunk_id_val in to_delete:
        cur.execute('DELETE FROM chunks WHERE id = ?', (chunk_id_val,))

    now_epoch = int(time.time())
    for parent_id in stale_parent_ids:
        cur.execute(
            "DELETE FROM chunk_parents WHERE id = ?",
            (parent_id,),
        )
    for parent in overflow_parents:
        chunk_projection.stage_chunk_parent(
            conn,
            chunk=parent,
            now_epoch=now_epoch,
        )
    for chunk in to_insert:
        cid = chunk_projection.resolve_chunk_id(chunk, workspace_id=workspace_id)
        emb = new_embeddings[cid]
        chunk_projection.insert_chunk(
            conn, chunk=chunk, embedding=emb, now_epoch=now_epoch,
        )
    from daecore.storage.index import document_writers

    # The file's document moves with its passages: rewritten when its
    # bytes changed, removed when the file no longer projects any.
    if document is not None:
        document_writers.write_document(conn, document)
    else:
        document_writers.delete_document(
            conn, str(workspace_id or ''), source_path_str,
        )
    return now_epoch


def _restamp_unchanged_chunks(
    conn,
    *,
    parsed_chunks: list[dict],
    unchanged_ids,
    old_facets: dict,
    workspace_id,
    now_epoch: int,
) -> bool:
    """Persist the facets and corpus date of chunks that survived the edit; return whether a facet-filter
    column flipped.

    Their content (and embedding) is identical, so they were not re-inserted —
    but a frontmatter transition may have moved their deterministic facets /
    corpus_date. The stamped values live on the matching parsed-chunk objects
    (mutated in place by classify_and_stamp_facets); persisting them lets a
    frontmatter-only edit auto-repair instead of leaving stale metadata until a
    full rebuild. Done inside the delta's transaction, before the freshness
    watermarks bump, so the index is never marked fresh while stale.
    """
    facets_restamped = False
    if unchanged_ids:
        stamped_by_id = {
            chunk_projection.resolve_chunk_id(c, workspace_id=workspace_id): c
            for c in parsed_chunks
        }
        for cid in unchanged_ids:
            c = stamped_by_id.get(cid)
            if c is None:
                continue
            chunk_projection.refresh_chunk_projection(
                conn,
                cid,
                chunk=c,
                now_epoch=now_epoch,
            )
            # Signal a cache invalidation only when a facet-FILTER
            # column actually flipped. A corpus_date-only move is
            # served fresh by the generation-bound result cache and must not
            # force a vocab-cache reread on every no-op file touch.
            new_facets = (
                c.get('content_type'),
                c.get('origin'),
                c.get('origin_subtype'),
                c.get('corpus_state'),
            )
            if old_facets.get(cid) != new_facets:
                facets_restamped = True
    return facets_restamped


def _write_delta_meta(
    conn,
    config: Config,
    *,
    report_workspace_id: str,
    now_epoch: int,
    bump_watermark: bool,
    refresh_discovered_admission: bool,
) -> None:
    """Bump the freshness watermarks, and record the refreshed source manifest and discovery inventory.

    Bump freshness watermarks so `index_is_stale` doesn't
    flag the index for rebuild on next process start. Preserve
    `config_hash` — only changes when the config itself does.
    Deferred (bump_watermark=False) for batch callers: bumping
    here per file would mark the index fresh PAST a later file's
    mtime, so if that file then fails the restart sweep skips it
    while the index looks current. The chunk/facet writes
    still commit per file — only the watermark waits for the whole
    batch to succeed.
    """
    if bump_watermark:
        from uuid import uuid4 as _uuid4
        metadata.set_meta(conn, 'indexed_at', str(now_epoch))
        metadata.set_meta(conn, 'indexed_at_micro', repr(time.time()))
        metadata.set_meta(conn, 'rebuild_nonce', _uuid4().hex)
    if refresh_discovered_admission:
        metadata.set_meta(
            conn,
            _ws_source_manifest_key(report_workspace_id),
            json.dumps(_workspace_manifest_payload(
                config.sources,
                config.admission_report,
            )),
        )
        metadata.set_meta(
            conn,
            discovery.ws_discovery_inventory_key(report_workspace_id),
            json.dumps(
                discovery._frozen_discovery_inventory(config),
                sort_keys=True,
                separators=(',', ':'),
            ),
        )


def unchanged_source_projection(config: Config, abs_path: Path) -> dict | None:
    """The no-op delta result for a file the index already projected, else None.

    The watcher asks this before re-admission and the delta. A file whose bytes
    hash to the input the parser entries of its owning source recorded changes
    no projection: a policy change rebuilds the whole workspace and never
    arrives as a single file event. The owning source is resolved exactly as
    the delta resolves it, so a file another `[[sources]]` block now owns is
    re-projected under that block, and an index whose embedding identity no
    longer matches the active profile is left to the delta, whose refusal
    pauses the watcher. The result carries the same fields as
    `delta_update_for_file` so the caller records the replay exactly as a
    delta; ``unchanged`` counts the file's live chunks and ``chunk_count`` the
    index total. None means changed, new, deleted, re-owned, unreadable, or
    unknown — every case the delta must see — so a failed read here costs one
    delta, never a missed edit.
    """
    abs_path = Path(abs_path)
    if not abs_path.is_file():
        return None
    try:
        match = matching_source(config, abs_path)
    except OSError:
        return None
    if match is None:
        return None
    source, source_path = match
    digest = _file_sha256_for_delta(abs_path)
    if digest is None:
        return None
    from daecore.storage.index.pointer import resolve_index_path

    workspace_id = str(getattr(config, 'workspace_id', None) or '')
    try:
        db_path = resolve_index_path(Path(config.index_path))
        if not db_path.exists():
            return None
        conn = connections.open_db_readonly(str(db_path), allow_wal=True)
    except Exception:  # noqa: BLE001 - an unreadable index is the delta's to report
        return None
    try:
        if freshness.embed_compat_mismatch(conn):
            return None
        rows = conn.execute(
            "SELECT input_content_sha256 FROM ingestion_report_entries "
            "WHERE workspace_id = ? AND entry_kind = 'parser' "
            "AND source_name = ? AND source_path = ?",
            (workspace_id, source.name, source_path),
        ).fetchall()
        if not rows or any(row[0] != digest for row in rows):
            return None
        if workspace_id:
            unchanged = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL "
                "AND source_path = ? AND workspace_id = ?",
                (source_path, workspace_id),
            ).fetchone()[0]
        else:
            unchanged = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL "
                "AND source_path = ?",
                (source_path,),
            ).fetchone()[0]
        chunk_count = profiles.get_chunk_count(conn)
    except Exception:  # noqa: BLE001 - fall through to the delta
        return None
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001 untriaged
            pass
    return {
        'action': 'no_chunks',
        'source_path': source_path,
        'inserted': 0,
        'deleted': 0,
        'unchanged': int(unchanged),
        'chunk_count': int(chunk_count),
        'inserted_ids': [],
        'deleted_ids': [],
        'parse_outcome': None,
        'facets_restamped': False,
        'content_unchanged': True,
    }


def delta_update_discovered_file(
    config: Config,
    abs_path: Path,
    *,
    bump_watermark: bool = True,
    document_embedder=None,
    resident_classifier: bool = False,
) -> tuple[dict, Config]:
    """Re-admit and apply one convention-discovered filesystem event.

    The returned config carries the patched admission receipt and synthesized
    source set. Callers that process later events must retain it; otherwise a
    newly admitted directory would disappear from their routing state.
    """

    if getattr(config, "admission_report", None) is None:
        raise ValueError("single-file discovery admission requires a receipt")
    sources = tuple(config.sources)
    declared_sources = tuple(
        source for source in sources if source.origin != "discovered"
    )
    discovered_subtypes = {
        source.origin_subtype
        for source in sources
        if source.origin == "discovered" and source.origin_subtype is not None
    }
    if len(discovered_subtypes) == 1:
        subtype = next(iter(discovered_subtypes))
    else:
        subtype = "cascade" if declared_sources else "convention"
    abs_path = Path(abs_path)
    source_path = build_source.normalize_source_path(abs_path, Path(config.repo_root))
    updated = build_ingest._reconcile_discovered_admission(
        config,
        source_path,
        present=abs_path.is_file(),
    )
    updated = dataclasses.replace(
        updated,
        sources=declared_sources + _sources_from_admission_report(
            Path(updated.repo_root),
            updated.admission_report,
            subtype=subtype,
            reserved_names=tuple(source.name for source in declared_sources),
        ),
    )
    result = delta_update_for_file(
        updated,
        abs_path,
        bump_watermark=bump_watermark,
        refresh_discovered_admission=True,
        document_embedder=document_embedder,
        resident_classifier=resident_classifier,
    )
    return result, updated


def _bump_index_watermark(config: Config) -> None:
    """Advance the index-wide freshness meta in its own transaction.

    Called once at the END of a batched incremental refresh, after every
    changed AND deleted file applied successfully. Splitting the watermark
    out of the per-file deltas (which run with `bump_watermark=False`) keeps
    the freshness marker behind the OLD value for the whole batch — so a
    mid-batch failure leaves a watermark that still predates every modified
    file, and the next refresh re-discovers and re-applies them. Re-applying
    an already-committed delta is idempotent (content-derived chunk_id), so
    the retry converges on the same index a full rebuild would produce.
    """
    from daecore.storage.index.pointer import resolve_index_path
    db_path = str(resolve_index_path(Path(config.index_path)))
    if not Path(db_path).exists():
        # Index vanished between the deltas and the bump — do not recreate an
        # empty file just to stamp a watermark; the caller already handles a
        # disappeared index by falling back to a full rebuild. Resolve the
        # pointer first: under the generational layout the bare index.db is
        # retired, so a raw gate here would always early-return and the
        # freshness watermark would never advance.
        return
    conn = connections.open_db(db_path)
    try:
        from uuid import uuid4 as _uuid4
        now_epoch = int(time.time())
        cur = conn.cursor()
        cur.execute('BEGIN')
        try:
            metadata.set_meta(conn, 'indexed_at', str(now_epoch))
            metadata.set_meta(conn, 'indexed_at_micro', repr(time.time()))
            metadata.set_meta(conn, 'rebuild_nonce', _uuid4().hex)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001 untriaged
            pass


def _file_sha256_for_delta(path: Path) -> str | None:
    """Raw-bytes digest for the delta sandwich, or ``None`` when unreadable."""

    digest = hashlib.sha256()
    try:
        with open(path, 'rb') as handle:
            while block := handle.read(1024 * 1024):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()
