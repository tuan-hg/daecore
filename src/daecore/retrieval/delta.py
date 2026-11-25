"""Single-file updates the watcher applies to the published index."""
from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

from daecore import file_probe
from daecore.config import Config
from daecore.inference import profile as execution_profile
from daecore.retrieval import embedders, freshness, workspace_resolution
from daecore.retrieval.build import discovery, ledger_rows
from daecore.retrieval.build import ingest as build_ingest
from daecore.retrieval.build import ingestion_report as build_report
from daecore.retrieval.build import source as build_source
from daecore.stage_timings import stage
from daecore.storage.database import DB_ERRORS
from daecore.storage.index import (
    chunk_projection,
    connections,
    errors,
    file_ledger,
    ingestion_reports,
    metadata,
    profiles,
    vector_encoding,
)
from daecore.storage.index.search_atoms import exact_text_sha256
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
            from daecore.inference.role_health import ROLE_HEALTH

            note_failure(
                ModelRole.CORPUS_EMBEDDING,
                exc,
            )
            ROLE_HEALTH.failed(ModelRole.CORPUS_EMBEDDING, exc, provider=providers[0])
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
    source takes the file.

    First-match semantics: when multiple sources take the same file, the
    one declared first in its authority workspace stanza wins. Documented
    in README; `daecore doctor` warns on overlap. A full refresh walks all
    sources and dedupes via chunk_id, preserving today's
    behavior on the periodic-rebuild path.
    """
    with stage('lookup'):
        abs_path = abs_path.resolve()
        for source in config.sources:
            for resolved in discovery.paths_for_source(config, source):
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
    so it keeps the default. Publication's reconciliation passes False: its
    build stamped the watermark before reading any source, and advancing it
    per file would claim currency for sources that pass never read. The
    chunk writes still commit per file either way.

    `refresh_discovered_admission` is reserved for publication convergence,
    which supplies a config carrying a freshly approved receipt for this path.
    Ordinary watcher calls keep the default and therefore cannot inherit a
    stale admission decision.

    `document_embedder`: an already-resident corpus-embedding session (the
    daemon's watcher passes its singleton so each changed file stops paying a
    cold model load). None constructs and releases a dedicated session, the
    reconcile/CLI posture.

    Caller responsibility:
      - Hold `_rebuild_lock` to serialize against full rebuilds.
      - Result-cache invalidation is the caller's concern (see
        ``server.corpus_mutation.CorpusMutation.apply_delta_event``).
    """
    # Workspace scoping (global multi-workspace index). `config.workspace_id` is
    # set by `resolve_workspace_config` for the workspace this file belongs to;
    # it namespaces every `chunk_projection.chunk_id` and tags inserted chunks so two
    # absorbed repos with an identical file at the same relative path keep
    # distinct rows in the shared index. Without it a lookup by path would
    # reach every workspace's rows, so the update refuses first.
    workspace_id = getattr(config, 'workspace_id', None)
    if not workspace_id:
        raise ValueError("incremental corpus updates require a workspace id")
    abs_path = Path(abs_path)
    repo_root = Path(config.repo_root)
    file_exists = file_probe.path_exists(abs_path) and file_probe.path_is_file(abs_path)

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
            try:
                match = matching_source(config, abs_path)
            except discovery.DiscoveryInputsChangedError as exc:
                raise ingestion_reports.IngestionReportIntegrityError(str(exc)) from exc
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
    if not file_probe.path_exists(Path(db_path)):
        # No index yet — nothing to delta against. Caller should run a
        # full build first.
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
        document = None
        if file_is_projected and canonical_chunks:
            parsed_chunks, overflow_parents, document = _project_file(
                config,
                conn,
                source,
                canonical_chunks,
                geometry=geometry,
                workspace_id=workspace_id,
                parse_outcome=parse_outcome,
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
        # A vector belongs to an exact text, so a kept passage whose text
        # changed needs its new text's vector too: a passage's identity
        # leaves out part of the text its parse gives it.
        stored_text = {r['id']: r['content_ref'] for r in rows}
        retexted = [
            c for c, cid in zip(parsed_chunks, new_ids, strict=True)
            if cid in unchanged and exact_text_sha256(c['content']) != stored_text[cid]
        ]

        # Embed inserts BEFORE the transaction. ONNX inference can take
        # 100ms+ per chunk; doing it inside the transaction would hold
        # SQLite write locks longer than necessary.
        with stage('embedding'):
            new_embeddings = _embed_inserts(
                to_insert + retexted,
                workspace_id=workspace_id,
                document_embedder=document_embedder,
                model_id=effective_embedder,
            )

        # Single transaction: apply all deletes + inserts atomically.
        cur = conn.cursor()
        with stage('write'):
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
                    passage_count=len(new_id_set),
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
                _refresh_unchanged_chunks(
                    conn,
                    parsed_chunks=parsed_chunks,
                    unchanged_ids=unchanged,
                    new_embeddings=new_embeddings,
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
            # True when this occurrence's bytes hash to what the previous
            # projection parsed, so the replay did no useful work; False for
            # changed bytes or a first projection; None when the file was
            # not projected.
            'content_unchanged': content_unchanged,
        }
    finally:
        try:
            conn.close()
        except DB_ERRORS:
            pass
    return result


def _readmission_evidence(config: Config, source_path_str: str) -> tuple[list, bool]:
    """The one fresh admission or walker entry publication convergence carries for this path, and whether it
    admits the file."""
    readmission_entries = [
        entry
        for entry in build_report.ingestion_report_seed_entries(config)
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
    parsed_chunks, parse_outcome = build_source.parse_source_path(
        source, abs_path, repo_root,
    )
    parser_evidence_chunks = [dict(chunk) for chunk in parsed_chunks]
    from daecore.retrieval.build.identity import passage_geometry_for_config

    geometry = passage_geometry_for_config(config)
    with stage('packing'):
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
    compat_fault = execution_profile.embed_compat_mismatch(conn)
    if compat_fault:
        raise errors.EmbeddingCompatibilityMismatchError(compat_fault)


def _existing_rows(conn, source_path_str: str, workspace_id):
    """The file's corpus rows and overflow parents in this workspace.

    A bare `WHERE source_path = ?` would match a sibling workspace's
    same-relative-path rows.
    """
    rows = conn.execute(
        "SELECT id, rowid, content_ref FROM chunks WHERE memory_id IS NULL "
        "AND source_path = ? AND workspace_id = ?",
        (source_path_str, workspace_id),
    ).fetchall()
    parent_rows = conn.execute(
        "SELECT id FROM chunk_parents WHERE source_path = ? AND workspace_id = ?",
        (source_path_str, workspace_id),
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
    parse_outcome,
):
    """Prepare canonical inputs and dates, then project and cut passages."""
    build_source.prepare_corpus_chunks(config, canonical_chunks)
    resolved_workspace_id = str(workspace_id)
    for chunk in canonical_chunks:
        chunk["workspace_id"] = resolved_workspace_id
    from daecore.retrieval.document_projection import CorpusPass

    # Reads what the index holds for every file, not only this one, so its cost
    # grows with the index: counted as lookup, beside finding the file's owner.
    with stage('lookup'):
        corpus = CorpusPass.opened(conn, at=time.time())
    corpus.projector.project_source(canonical_chunks, source)
    if geometry is None:
        raise AssertionError("projected source has no passage geometry")
    with stage('packing'):
        projection = geometry.project(canonical_chunks)
    passages = projection.passages
    overflow_parents = projection.overflow_parents
    document = corpus.document(workspace_id=resolved_workspace_id, outcome=parse_outcome, chunks=canonical_chunks)
    return passages, overflow_parents, document


def _embed_inserts(to_insert: list[dict], *, workspace_id, document_embedder, model_id) -> dict[str, bytes]:
    """Packed vectors for the chunks the delta inserts or whose exact text changed, by chunk id."""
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
    passage_count: int,
):
    """Bring the workspace's ingestion report and the file's ledger row up to this file inside the delta's
    transaction; return the report summary it verified first."""
    previous_report = ingestion_reports.verify_ingestion_report_summary(
        conn,
        report_workspace_id,
    )
    if refresh_discovered_admission:
        ingestion_reports.refresh_ingestion_report_header(
            conn,
            previous_report_sha256=previous_report.report_sha256,
            **build_report.ingestion_report_header(config),
        )
        if file_exists:
            # Discovery's fresh decision is the file's whole record: an earlier
            # exclusion, refusal or parse of it goes before the new rows land.
            ingestion_reports.delete_ingestion_entries_for_path(
                conn,
                workspace_id=report_workspace_id,
                source_path=source_path_str,
            )
    if file_is_projected:
        ingestion_reports.upsert_ingestion_entries(
            conn,
            [
                *readmission_entries,
                *build_report.ingestion_entries_for_parse(
                    config,
                    source,
                    abs_path,
                    parse_outcome,
                    parser_evidence_chunks,
                ),
            ],
        )
        # Keyed as this update finds and replaces the file's passages.
        file_ledger.write_files(conn, [ledger_rows.file_row(
            config, source, source_path_str, parse_outcome, passage_count,
        )])
    elif file_exists and refresh_discovered_admission:
        # A present discovery-owned file can cease to be admissible: it keeps
        # its fresh reject or walker evidence and projects as zero chunks.
        ingestion_reports.upsert_ingestion_entries(conn, readmission_entries)
        # A refused file keeps a row; one the walk leaves out is not eligible and has none.
        refusal = ledger_rows.refusal_row(config, source_path_str)
        if refusal is None:
            file_ledger.delete_file(conn, report_workspace_id, source_path_str)
        else:
            file_ledger.write_files(conn, [refusal])
    else:
        ingestion_reports.delete_ingestion_entries_for_path(
            conn,
            workspace_id=report_workspace_id,
            source_path=source_path_str,
            admitted_only=not refresh_discovered_admission,
        )
        file_ledger.delete_file(conn, report_workspace_id, source_path_str)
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


def _refresh_unchanged_chunks(
    conn,
    *,
    parsed_chunks: list[dict],
    unchanged_ids,
    new_embeddings: dict[str, bytes],
    workspace_id,
    now_epoch: int,
) -> None:
    """Refresh dates, input digests and source metadata of the passages that keep their identity.

    An edited fragment changes the input of its entire logical group,
    including passages whose own content and identity did not change. A
    kept passage keeps its vector unless its exact text changed; then
    ``new_embeddings`` holds its new text's vector. All refreshed fields
    commit in the same transaction as the delta.
    """
    projected = {
        chunk_projection.resolve_chunk_id(chunk, workspace_id=workspace_id): chunk
        for chunk in parsed_chunks
    }
    for chunk_id in unchanged_ids:
        chunk_projection.refresh_chunk_projection(
            conn, chunk_id, chunk=projected[chunk_id], now_epoch=now_epoch,
            embedding=new_embeddings.get(chunk_id),
        )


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
    Skipped (bump_watermark=False) when the caller's build already
    stamped the watermark, as publication's reconciliation does.
    """
    if bump_watermark:
        metadata.IndexWatermark(now_epoch, time.time()).stamp(conn)
    if refresh_discovered_admission:
        metadata.set_meta(
            conn,
            workspace_resolution.ws_source_manifest_key(report_workspace_id),
            json.dumps(workspace_resolution.workspace_manifest_payload(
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
    delta, never a missed edit. A discovered file the discovery rules no longer
    take is None before anything reads it: the receipt that admitted it may
    predate an ignore rule that names it.
    """
    abs_path = Path(abs_path)
    try:
        if not file_probe.path_is_file(abs_path):
            return None
        match = matching_source(config, abs_path)
    except OSError:
        return None
    if match is None:
        return None
    source, source_path = match
    if source.origin == 'discovered':
        from daecore.eligibility import discovery_check

        if not discovery_check(Path(config.repo_root), getattr(config, 'ignore_patterns', ()))(abs_path):
            return None
    digest = _file_sha256_for_delta(abs_path, root=config.repo_root)
    if digest is None:
        return None
    from daecore.storage.index.pointer import resolve_index_path

    workspace_id = str(getattr(config, 'workspace_id', None) or '')
    try:
        db_path = resolve_index_path(Path(config.index_path))
        if not file_probe.path_exists(db_path):
            return None
        conn = connections.open_db_readonly(str(db_path), allow_wal=True, require_current_schema=True)
    except Exception:  # noqa: BLE001 - an unreadable index is the delta's to report
        return None
    try:
        if execution_profile.embed_compat_mismatch(conn):
            return None
        rows = conn.execute(
            "SELECT input_content_sha256, parser_disposition FROM ingestion_report_entries "
            "WHERE workspace_id = ? AND entry_kind = 'parser' "
            "AND source_name = ? AND source_path = ?",
            (workspace_id, source.name, source_path),
        ).fetchall()
        if not rows or any(row[0] != digest or row[1] not in {'parsed', 'empty'} for row in rows):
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
        except DB_ERRORS:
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
        'content_unchanged': True,
    }


def delta_update_discovered_file(
    config: Config,
    abs_path: Path,
    *,
    bump_watermark: bool = True,
    document_embedder=None,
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
    with stage('admission'):
        updated = build_ingest.reconcile_discovered_admission(
            config,
            source_path,
            present=file_probe.path_is_file(abs_path),
        )
    updated = dataclasses.replace(
        updated,
        sources=declared_sources + workspace_resolution.sources_from_admission_report(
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
    )
    return result, updated


def _file_sha256_for_delta(path: Path, *, root: Path | None = None) -> str | None:
    """Raw-bytes digest for the delta sandwich, or ``None`` when unreadable."""

    try:
        from daecore.source_capture import capture_source

        return capture_source(path, root=root).sha256
    except OSError:
        return None
