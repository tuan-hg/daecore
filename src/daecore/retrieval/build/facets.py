"""Bounded post-staging facet classification for one unserved candidate.

Stage order in the candidate pipeline is rows -> facets -> embed. The walk
stage stages chunk rows with every facet column NULL; this module then runs
two bounded sweeps over the candidate:

1. `prepare_missing_facets` stamps everything that needs no model forward —
   deterministic facets, warm-cache hits against the serving generation, and
   the observation default for classifier-ineligible sections — and counts
   the sections that do need the model.
2. `classify_missing_facets` runs the batched model pass over exactly those
   sections and stamps them (passages under an overflow parent inherit the
   parent's stamp inside the same batch transaction).

`content_type IS NULL` marks a row the pass has not processed: every
processed row receives at least the observation default, so the work set is
recomputed from the candidate itself and a resumed pass re-plans only
unprocessed rows. Batches extend only to complete logical sections so their
`(part N/M)` fragments and an overflow parent's passages are never
split across batches. Each batch commits durably and is a cooperative
cancellation boundary.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass

from daecore import storage
from daecore.retrieval.build.contract import BuildSemanticContract
from daecore.retrieval.build.state import (
    BuildStateIntegrityError,
    WalCheckpointCadence,
    complete_stage,
    corpus_membership,
    read_stage,
    verify_stage_membership,
)
from daecore.retrieval.build.vectors import BuildCancelled
from daecore.storage.schema import FACET_PROVENANCE_KEYS, FACET_STAMP_COLUMNS, digest_bytes

# A batch can exceed this target only to finish one logical section.
FACET_BATCH_ROW_BUDGET = 480
_FACET_ORDER_TABLE = "build_missing_facet_order"

_ROW_COLUMNS = (
    "id, source, source_path, section_path, content_ref, metadata, "
    "workspace_id, parent_id, passage_content_hash, parent_content_hash, "
    "passage_count"
)


def _passage_digest(value: str) -> bytes | None:
    """The stored form of one passage hash; a value that is not one matches no row, as before."""
    try:
        return digest_bytes("passage_content_hash", value)
    except ValueError:
        return None


@dataclass
class FacetPassPlan:
    """Sweep-1 receipt: what was stamped without the model, what remains."""

    reused: int = 0            # warm-cache stamped sections
    deterministic: int = 0     # deterministic/default stamped sections
    model_sections: int = 0    # sections that need the model (sweep-2 work)


def facet_cache_for_window(
    serving,
    chunks: list[dict],
    workspace_id: str,
    contract: BuildSemanticContract,
    *,
    reuse_inference_artifacts: bool,
) -> dict:
    """Prior facet stamps reusable for `chunks`, keyed by stored chunk id.

    The serving generation supplies warm-cache hits, gated on the exact facet
    contract. The candidate needs no lane of its own: deferred staging
    preserves an existing row's stamp on upsert (`storage.chunk_projection`),
    so a resumed build's own durable inference work never re-enters the work
    set. Exact chunk-id lookup is primary; parent/passage content-hash lookups
    keep a geometry migration warm, re-keyed by full content/path/section
    identity so a digest collision cannot stamp the wrong chunk.
    """
    if not reuse_inference_artifacts or not chunks:
        return {}
    from daecore.schema_versions import INDEX_SCHEMA_VERSION

    if serving is None or storage.get_meta(serving, 'schema_version') != str(INDEX_SCHEMA_VERSION):
        return {}
    from daecore.inference.classifier import FacetStamps
    from daecore.retrieval import indexer as ix

    groups = ix.group_logical_sections(chunks)
    ids = [
        storage.chunk_id(
            group[0].get("content") or "",
            group[0].get("source_path") or "",
            group[0].get("section_path"),
            workspace_id=workspace_id,
        )
        for group in groups
    ]
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    parent_hashes = [
        str(group[0].get("passage_content_hash") or "")
        for group in groups
    ]
    parent_hashes = [digest for digest in map(_passage_digest, parent_hashes) if digest is not None]
    parent_placeholders = ",".join("?" for _ in parent_hashes)
    out = {}
    for source in (serving,):
        if source is None:
            continue
        if (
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
        except Exception:  # noqa: BLE001 untriaged
            continue
        fitting_rows = ()
        parent_rows = ()
        if parent_hashes:
            try:
                fitting_rows = source.execute(
                    "SELECT id, content_types, facet_posteriors, classifier_version, "
                    "tau_version, content_ref, source_path, section_path, workspace_id "
                    "FROM chunks WHERE classifier_version IS NOT NULL "
                    "AND workspace_id = ? AND passage_count = 1 "
                    f"AND parent_content_hash_bytes IN ({parent_placeholders})",
                    (workspace_id, *parent_hashes),
                ).fetchall()
                parent_rows = source.execute(
                    "SELECT id, content_types, facet_posteriors, classifier_version, "
                    "tau_version, content_ref, source_path, section_path, workspace_id "
                    "FROM chunk_parents WHERE classifier_version IS NOT NULL "
                    "AND workspace_id = ? "
                    f"AND parent_content_hash_bytes IN ({parent_placeholders})",
                    (workspace_id, *parent_hashes),
                ).fetchall()
            except Exception:  # noqa: BLE001 untriaged
                fitting_rows = parent_rows = ()
        for row in rows:
            out[str(row[0])] = FacetStamps(
                content_types=tuple(storage.decode_content_types(row[1])),
                posteriors=storage.decode_posteriors(row[2]),
                classifier_version=row[3],
                tau_version=row[4],
            )
        from daecore.storage.index_payloads import read_texts

        content_rows = (*fitting_rows, *parent_rows)
        texts = read_texts(source, (row[5] for row in content_rows))
        for row, text in zip(content_rows, texts, strict=True):
            key = storage.chunk_id(
                text,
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


def count_unprocessed_rows(conn: sqlite3.Connection) -> int:
    total = 0
    for table in ("chunks", "chunk_parents"):
        predicate = "memory_id IS NULL AND " if table == "chunks" else ""
        total += int(
            conn.execute(
                f"SELECT COUNT(*) FROM {table} "
                f"WHERE {predicate}content_type IS NULL"
            ).fetchone()[0]
        )
    return total


def _row_dict(table: str, row) -> dict:
    meta = None
    if row["metadata"]:
        try:
            meta = json.loads(row["metadata"])
        except ValueError:
            meta = None
    return {
        "id": row["id"],
        "source": row["source"],
        "source_path": row["source_path"],
        "section_path": row["section_path"],
        "content": row["content"],
        "metadata": meta,
        "workspace_id": row["workspace_id"],
        "row_table": table,
        "parent_id": row["parent_id"] if table == "chunks" else None,
        "passage_content_hash": row["passage_content_hash"],
        "parent_content_hash": row["parent_content_hash"],
        "passage_count": row["passage_count"],
    }


def _fetch_facet_rows(conn, headers) -> list[dict]:
    """Hydrate only this window; even a large section uses bounded SQL lists."""
    from daecore.storage.index_payloads import hydrate_text_rows

    rows: list[dict] = []
    for table in ("chunks", "chunk_parents"):
        ids = [row["row_id"] for row in headers if row["row_table"] == table]
        for offset in range(0, len(ids), FACET_BATCH_ROW_BUDGET):
            window = ids[offset:offset + FACET_BATCH_ROW_BUDGET]
            placeholders = ",".join("?" for _ in window)
            fetched = conn.execute(
                f"SELECT {_ROW_COLUMNS} FROM {table} "
                f"WHERE id IN ({placeholders}) ORDER BY id", window,
            ).fetchall()
            if len(fetched) != len(window):
                raise BuildStateIntegrityError("facet work order lost a staged row")
            rows.extend(_row_dict(table, r) for r in hydrate_text_rows(conn, fetched))
    return rows


def _prepare_facet_order(conn) -> None:
    """Snapshot pending identities without loading their passage text.

    A TEMP order survives batch commits without keeping a SELECT open, which
    would prevent WAL checkpoints. It is connection-local, never published.
    Sweep 1 deliberately leaves model work NULL: freezing identities once
    prevents those deferred rows from being visited repeatedly.
    """
    from daecore.retrieval.indexer import logical_section_key

    def group_key(workspace, path, section, identity):
        # File locality keeps per-window frontmatter/date caches useful even
        # for standalone records, whose logical key intentionally omits a path.
        return json.dumps((workspace, path, logical_section_key(path, section, identity)))

    if conn.in_transaction:
        raise BuildStateIntegrityError("facet planning requires a committed candidate")
    conn.execute(f"CREATE TEMP TABLE {_FACET_ORDER_TABLE} ("
                 "sequence INTEGER PRIMARY KEY, row_table TEXT NOT NULL, "
                 "row_id TEXT NOT NULL, group_key TEXT NOT NULL)")
    conn.create_function("daecore_facet_group", 4, group_key, deterministic=True)
    try:
        conn.execute(
            f"INSERT INTO {_FACET_ORDER_TABLE} (row_table, row_id, group_key) "
            "SELECT 'chunks', c.id, daecore_facet_group(c.workspace_id, "
            "CASE WHEN p.id IS NULL THEN c.source_path ELSE p.source_path END, "
            "CASE WHEN p.id IS NULL THEN c.section_path ELSE p.section_path END, "
            "COALESCE(p.id, c.id)) FROM chunks c "
            "LEFT JOIN chunk_parents p ON p.id=c.parent_id "
            "WHERE c.memory_id IS NULL AND c.content_type IS NULL UNION ALL "
            "SELECT 'chunk_parents', id, "
            "daecore_facet_group(workspace_id, source_path, section_path, id) "
            "FROM chunk_parents WHERE content_type IS NULL ORDER BY 3, 1, 2"
        )
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.create_function("daecore_facet_group", 4, None)


def _iter_unprocessed_batches(conn: sqlite3.Connection):
    """Bound hydrated rows by the target plus the largest logical section.

    Related fragments and parents with their children remain in one durable
    transaction. Independent records in the same file no longer extend it.
    Closed metadata pages allow each yielded batch to commit and checkpoint.
    """
    try:
        _prepare_facet_order(conn)
        after = 0
        batch = []
        while True:
            page = conn.execute(
                f"SELECT sequence, row_table, row_id, group_key FROM {_FACET_ORDER_TABLE} "
                "WHERE sequence > ? ORDER BY sequence LIMIT ?",
                (after, FACET_BATCH_ROW_BUDGET),
            ).fetchall()
            if not page:
                break
            for row in page:
                if (len(batch) >= FACET_BATCH_ROW_BUDGET
                        and row["group_key"] != batch[-1]["group_key"]):
                    yield _fetch_facet_rows(conn, batch)
                    batch = []
                batch.append(row)
            after = page[-1]["sequence"]
        if batch:
            yield _fetch_facet_rows(conn, batch)
    finally:
        conn.execute(f"DROP TABLE IF EXISTS temp.{_FACET_ORDER_TABLE}")


def _partition_rows(
    rows: list[dict],
) -> tuple[list[dict], list[dict], list[dict], list[dict], dict]:
    """Split one batch into parents, direct rows, and passage rows.

    Facets belong to canonical semantic units: overflow parents and
    standalone passages classify on their own content; passages under a
    parent inherit the parent's stamp — classifying a slice independently
    would make a source's label depend on the passage cut points. A passage
    whose parent is in this batch inherits from the parent's freshly planned
    stamp; an `orphan` passage (its parent row already stamped and therefore
    not in the work set) inherits from the stored parent columns instead —
    it must never be classified on its own slice content.
    """
    parents = [r for r in rows if r.get("row_table") == "chunk_parents"]
    parent_by_id = {r["id"]: r for r in parents}
    direct: list[dict] = []
    inheriting: list[dict] = []
    orphans: list[dict] = []
    for r in rows:
        if r.get("row_table") == "chunk_parents":
            continue
        parent_id = r.get("parent_id")
        if parent_id in parent_by_id:
            inheriting.append(r)
        elif parent_id is not None and parent_id != r.get("id"):
            orphans.append(r)
        else:
            # Standalone rows self-parent at projection time, so a missing or
            # self-referencing parent_id marks a row that owns its own stamp.
            direct.append(r)
    return parents, direct, inheriting, orphans, parent_by_id


def _hydrate_stamped_parent(conn: sqlite3.Connection, parent_id: str) -> dict | None:
    row = conn.execute(
        "SELECT id, content_type, content_types, facet_confidence, corpus_date, "
        "facet_posteriors, classifier_version, tau_version, "
        "json_extract(metadata, '$.declared_types') AS declared_types, "
        "json_extract(metadata, '$.declared_by') AS declared_by "
        "FROM chunk_parents WHERE id = ? AND content_type IS NOT NULL",
        (parent_id,),
    ).fetchone()
    if row is None:
        return None
    return {
        "content_type": row["content_type"],
        "content_types": storage.decode_content_types(row["content_types"]),
        "facet_confidence": row["facet_confidence"],
        "corpus_date": row["corpus_date"],
        "facet_posteriors": storage.decode_posteriors(row["facet_posteriors"]),
        "classifier_version": row["classifier_version"],
        "tau_version": row["tau_version"],
        "declared_types": storage.decode_content_types(row["declared_types"]) or None,
        "declared_by": row["declared_by"],
    }


def _stamp_row(
    conn: sqlite3.Connection,
    row: dict,
    *,
    table: str,
    now_epoch: int,
) -> None:
    storage.update_chunk_classifier_stamp(
        conn, row["id"],
        content_type=row.get("content_type"),
        content_types=row.get("content_types"),
        facet_confidence=row.get("facet_confidence"),
        corpus_date=row.get("corpus_date"),
        facet_posteriors=row.get("facet_posteriors"),
        classifier_version=row.get("classifier_version"),
        tau_version=row.get("tau_version"),
        now_epoch=now_epoch,
        table=table,
        declaration=(row.get("declared_types"), row.get("declared_by")),
    )


def _reduced_plan(plan: dict, keep: list[int]) -> dict:
    """Project a `_plan_facets` result onto the `keep` group indices."""
    index_of = {gi: new_i for new_i, gi in enumerate(keep)}
    return {
        "groups": [plan["groups"][gi] for gi in keep],
        "det": [plan["det"][gi] for gi in keep],
        "corpus_dates": [plan["corpus_dates"][gi] for gi in keep],
        "clf_idx": [index_of[gi] for gi in plan["clf_idx"] if gi in index_of],
        "clf_stamps": {
            index_of[gi]: stamp
            for gi, stamp in plan["clf_stamps"].items()
            if gi in index_of
        },
    }


def _group_row_ids(plan: dict, indices) -> set[int]:
    out: set[int] = set()
    for gi in indices:
        for chunk in plan["groups"][gi]:
            out.add(id(chunk))
    return out


def _config_for(workspaces, workspace_id, root_config):
    """Resolve the ingest-time config owning a batch's workspace rows.

    `workspace_id` None is the single-core/legacy lane and correctly uses the
    root config. A NON-None id that matches no prepared workspace would
    silently classify under the wrong sources and repo root (wrong
    eligibility, wrong frontmatter resolution) — in a candidate build every
    attributed row comes from a prepared workspace, so that state is
    corruption and must refuse.
    """
    if workspace_id is None:
        return root_config
    for prepared in workspaces:
        if str(prepared.entry.workspace_id) == str(workspace_id):
            return prepared.config
    if workspaces:
        raise BuildStateIntegrityError(
            f"corpus rows carry workspace {workspace_id!r} but no prepared "
            "workspace owns it"
        )
    return root_config


def _process_batch(
    conn: sqlite3.Connection,
    rows: list[dict],
    *,
    serving,
    root_config,
    workspaces,
    contract: BuildSemanticContract,
    classifier,
    reuse_inference_artifacts: bool,
    checkpoint_cadence: WalCheckpointCadence,
    defer_model_sections: bool,
    run_classify,
    now_epoch: int,
) -> tuple[int, int, int]:
    """Plan/stamp one section-preserving batch in a durable transaction.

    With `defer_model_sections`, sections that need the model (and passages
    inheriting from a model-pending parent) are left entirely NULL for the
    later classify sweep; everything else stamps now. Returns
    (reused, deterministic, model_sections): warm-cache stamps, sections
    stamped without cache or model, and sections needing the model —
    deferred when `defer_model_sections`, classified here otherwise.
    """
    from daecore.retrieval import indexer as ix

    reused = deterministic = model_sections = 0
    by_workspace: dict[str | None, list[dict]] = {}
    for row in rows:
        by_workspace.setdefault(row.get("workspace_id"), []).append(row)

    conn.execute("BEGIN")
    try:
        for ws_id, group_rows in by_workspace.items():
            cfg = _config_for(workspaces, ws_id, root_config)
            parents, direct, inheriting, orphans, parent_by_id = (
                _partition_rows(group_rows)
            )
            planned_rows = parents + direct
            # A batch can be orphan-only (every unprocessed row is a passage
            # whose parent already carries a stamp): there is nothing to plan,
            # but the orphan loop below must still run or those rows would
            # stay unprocessed until the seal guard failed the build.
            plan = None
            if planned_rows:
                cache = facet_cache_for_window(
                    serving,
                    planned_rows,
                    str(ws_id) if ws_id is not None else "",
                    contract,
                    reuse_inference_artifacts=reuse_inference_artifacts,
                )
                plan = ix._plan_facets(
                    cfg,
                    planned_rows,
                    classifier=classifier,
                    facet_cache=cache,
                    workspace_id=ws_id,
                )
            deferred_row_ids: set[int] = set()
            if plan is not None:
                model_indices = set(plan["clf_idx"])
                cache_hits = len(plan["clf_stamps"])
                if defer_model_sections:
                    keep = [
                        gi for gi in range(len(plan["groups"]))
                        if gi not in model_indices
                    ]
                    deferred_row_ids = _group_row_ids(plan, model_indices)
                else:
                    if run_classify is not None and model_indices:
                        run_classify(plan)
                    keep = list(range(len(plan["groups"])))
                # `cache_hits` is fixed at plan time: in the classify sweep
                # `run_classify` scatters model results into `clf_stamps`, and
                # counting those as reuse would misreport model work.
                model_sections += len(model_indices)
                reused += cache_hits
                deterministic += (
                    len(keep)
                    - cache_hits
                    - (0 if defer_model_sections else len(model_indices))
                )
                ix._stamp_chunks_from_plan(_reduced_plan(plan, keep))
            deferred_parent_ids = {
                r["id"] for r in parents if id(r) in deferred_row_ids
            }
            for row in parents:
                if id(row) in deferred_row_ids:
                    continue
                _stamp_row(conn, row, table="chunk_parents", now_epoch=now_epoch)
            for row in direct:
                if id(row) in deferred_row_ids:
                    continue
                _stamp_row(conn, row, table="chunks", now_epoch=now_epoch)
            for row in inheriting:
                parent = parent_by_id[row["parent_id"]]
                if parent["id"] in deferred_parent_ids:
                    # Parent classification is deferred to the model sweep:
                    # the child stays NULL and inherits there.
                    continue
                if parent.get("content_type") is None:
                    raise BuildStateIntegrityError(
                        "facet plan left an in-batch parent unstamped: "
                        f"{parent['id']}"
                    )
                for field in (*FACET_STAMP_COLUMNS, *FACET_PROVENANCE_KEYS):
                    row[field] = parent.get(field)
                _stamp_row(conn, row, table="chunks", now_epoch=now_epoch)
            for row in orphans:
                source = _hydrate_stamped_parent(conn, row["parent_id"])
                if source is None:
                    # The parent is neither in this section batch (it would
                    # be NULL and fetched) nor stamped in the candidate — the
                    # row cannot be given a canonical facet.
                    raise BuildStateIntegrityError(
                        "passage row references a parent that is neither "
                        f"unprocessed nor stamped: {row['parent_id']}"
                    )
                for field in (*FACET_STAMP_COLUMNS, *FACET_PROVENANCE_KEYS):
                    row[field] = source.get(field)
                _stamp_row(conn, row, table="chunks", now_epoch=now_epoch)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    from daecore.testing.crashpoints import crashpoint

    crashpoint("build-facet-batch-committed")
    checkpoint_cadence.after_batch(conn)
    return reused, deterministic, model_sections


def prepare_missing_facets(
    conn: sqlite3.Connection,
    serving,
    *,
    root_config,
    workspaces,
    contract: BuildSemanticContract,
    classifier,
    reuse_inference_artifacts: bool,
    checkpoint_cadence: WalCheckpointCadence,
    cancel_requested=lambda: False,
) -> FacetPassPlan:
    """Sweep 1: stamp every section that needs no model forward; count the rest."""
    result = FacetPassPlan()
    if read_stage(conn, "facets") is not None:
        verify_stage_membership(
            conn,
            stage="facets",
            actual_item_ids=corpus_membership(conn),
            ordered_unique=True,
        )
        return result
    now_epoch = int(time.time())
    with closing(_iter_unprocessed_batches(conn)) as batches:
        for rows in batches:
            reused, deterministic, model_sections = _process_batch(
                conn,
                rows,
                serving=serving,
                root_config=root_config,
                workspaces=workspaces,
                contract=contract,
                classifier=classifier,
                reuse_inference_artifacts=reuse_inference_artifacts,
                checkpoint_cadence=checkpoint_cadence,
                defer_model_sections=True,
                run_classify=None,
                now_epoch=now_epoch,
            )
            result.reused += reused
            result.deterministic += deterministic
            result.model_sections += model_sections
            if cancel_requested():
                raise BuildCancelled(
                    "build cancelled after a durable facet batch; "
                    "candidate remains resumable"
                )
    return result


def classify_missing_facets(
    conn: sqlite3.Connection,
    *,
    root_config,
    workspaces,
    contract: BuildSemanticContract,
    classifier,
    checkpoint_cadence: WalCheckpointCadence,
    run_classify,
    cancel_requested=lambda: False,
) -> int:
    """Sweep 2: the batched model pass over exactly the deferred sections.

    `run_classify(plan)` is supplied by the caller so progress mapping and
    governor pacing stay pipeline-owned. Returns the count of model-classified
    sections and seals the `facets` stage — refusing to seal while any corpus
    row remains unprocessed, so a work-set bug surfaces here (at its cause)
    rather than as a finalize failure on an adopted candidate.
    """
    classified = 0
    if read_stage(conn, "facets") is not None:
        return classified
    now_epoch = int(time.time())
    with closing(_iter_unprocessed_batches(conn)) as batches:
        for rows in batches:
            _reused, _deterministic, model = _process_batch(
                conn,
                rows,
                serving=None,
                root_config=root_config,
                workspaces=workspaces,
                contract=contract,
                classifier=classifier,
                # Sweep 1 already stamped every no-model section; anything still
                # NULL is model work, so nothing defers here.
                reuse_inference_artifacts=False,
                checkpoint_cadence=checkpoint_cadence,
                defer_model_sections=False,
                run_classify=run_classify,
                now_epoch=now_epoch,
            )
            classified += model
            if cancel_requested():
                raise BuildCancelled(
                    "build cancelled after a durable facet batch; "
                    "candidate remains resumable"
                )
    remaining = count_unprocessed_rows(conn)
    if remaining:
        raise BuildStateIntegrityError(
            f"facet pass left {remaining} corpus row(s) unprocessed; "
            "refusing to seal the facets stage"
        )
    complete_stage(
        conn,
        stage="facets",
        item_ids=corpus_membership(conn),
        completed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        ordered_unique=True,
    )
    conn.commit()
    return classified
