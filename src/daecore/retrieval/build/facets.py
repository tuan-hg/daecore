"""Bounded post-staging facet classification for one unserved candidate.

Stage order in the candidate pipeline is rows -> facets -> embed. The walk
stage stages chunk rows with every facet column NULL; this module then runs
two bounded sweeps over the candidate:

1. `prepare_missing_facets` stamps everything that needs no model forward —
   deterministic facets, warm-cache hits against the serving generation, and
   the observation default for sections no classifier stamps — and counts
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
import sys
import time
from contextlib import closing, nullcontext
from dataclasses import dataclass

from daecore.config import Config
from daecore.retrieval.build import ingest as build_ingest
from daecore.retrieval.build import source as build_source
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
from daecore.retrieval.corpus_date import GitState
from daecore.retrieval.recall_policy import FACET_SOURCE_CONTENT_TYPE as _FACET_SOURCE_CONTENT_TYPE
from daecore.storage.database import DB_ERRORS
from daecore.storage.index import chunk_projection, metadata
from daecore.storage.index.schema import (
    CORPUS_DATE_BASIS_KEY,
    FACET_PROVENANCE_KEYS,
    FACET_STAMP_COLUMNS,
    digest_bytes,
)
from daecore.term import Progress
from daecore.term import count as _term_count
from daecore.term import task as _term_task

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
    preserves an existing row's stamp on upsert (`storage.index.chunk_projection`),
    so a resumed build's own durable inference work never re-enters the work
    set. Exact chunk-id lookup is primary; parent/passage content-hash lookups
    keep a geometry migration warm, re-keyed by full content/path/section
    identity so a digest collision cannot stamp the wrong chunk.
    """
    if not reuse_inference_artifacts or not chunks:
        return {}
    from daecore.storage.index.search_atoms import inference_reuse_compatible

    if serving is None or not inference_reuse_compatible(serving):
        return {}
    from daecore.inference.roles.classifier import FacetStamps
    from daecore.retrieval.build import source as build_source_module

    groups = build_source_module.group_logical_sections(chunks)
    ids = [
        chunk_projection.chunk_id(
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
            metadata.get_meta(source, "facet_semantic_sha256")
            != contract.facet_sha256
        ):
            continue
        try:
            rows = source.execute(
                "SELECT id, content_types, facet_posteriors, classifier_version, "
                "tau_version, section_path, json_extract(metadata, '$.classification_group') "
                "FROM chunks WHERE classifier_version IS NOT NULL "
                f"AND id IN ({placeholders})",
                ids,
            ).fetchall()
        except DB_ERRORS:  # an unreadable source index is not reused
            continue
        fitting_rows = ()
        parent_rows = ()
        if parent_hashes:
            try:
                fitting_rows = source.execute(
                    "SELECT id, content_types, facet_posteriors, classifier_version, "
                    "tau_version, content_ref, source_path, section_path, workspace_id, "
                    "json_extract(metadata, '$.classification_group') "
                    "FROM chunks WHERE classifier_version IS NOT NULL "
                    "AND workspace_id = ? AND passage_count = 1 "
                    f"AND parent_content_hash_bytes IN ({parent_placeholders})",
                    (workspace_id, *parent_hashes),
                ).fetchall()
                parent_rows = source.execute(
                    "SELECT id, content_types, facet_posteriors, classifier_version, "
                    "tau_version, content_ref, source_path, section_path, workspace_id, "
                    "json_extract(metadata, '$.classification_group') "
                    "FROM chunk_parents WHERE classifier_version IS NOT NULL "
                    "AND workspace_id = ? "
                    f"AND parent_content_hash_bytes IN ({parent_placeholders})",
                    (workspace_id, *parent_hashes),
                ).fetchall()
            except DB_ERRORS:
                fitting_rows = parent_rows = ()
        for row in rows:
            out[build_source.facet_cache_key(str(row[0]), row[5], row[6])] = FacetStamps(
                content_types=tuple(chunk_projection.decode_content_types(row[1])),
                posteriors=chunk_projection.decode_posteriors(row[2]),
                classifier_version=row[3],
                tau_version=row[4],
            )
        from daecore.storage.index.payloads import read_texts

        content_rows = (*fitting_rows, *parent_rows)
        texts = read_texts(source, (row[5] for row in content_rows))
        for row, text in zip(content_rows, texts, strict=True):
            key = chunk_projection.chunk_id(
                text,
                row[6] or "",
                row[7],
                workspace_id=row[8],
            )
            out[build_source.facet_cache_key(key, row[7], row[9])] = FacetStamps(
                content_types=tuple(chunk_projection.decode_content_types(row[1])),
                posteriors=chunk_projection.decode_posteriors(row[2]),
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
    from daecore.storage.index.payloads import hydrate_text_rows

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
    from daecore.retrieval.build.source import logical_section_key

    def group_key(workspace, path, section, identity, group_id):
        # File locality keeps per-window frontmatter/date caches useful even
        # for standalone records, whose logical key intentionally omits a path.
        return json.dumps((workspace, path, logical_section_key(path, section, identity, group_id)))

    if conn.in_transaction:
        raise BuildStateIntegrityError("facet planning requires a committed candidate")
    conn.execute(f"CREATE TEMP TABLE {_FACET_ORDER_TABLE} ("
                 "sequence INTEGER PRIMARY KEY, row_table TEXT NOT NULL, "
                 "row_id TEXT NOT NULL, group_key TEXT NOT NULL)")
    conn.create_function("daecore_facet_group", 5, group_key, deterministic=True)
    try:
        conn.execute(
            f"INSERT INTO {_FACET_ORDER_TABLE} (row_table, row_id, group_key) "
            "SELECT 'chunks', c.id, daecore_facet_group(c.workspace_id, "
            "CASE WHEN p.id IS NULL THEN c.source_path ELSE p.source_path END, "
            "CASE WHEN p.id IS NULL THEN c.section_path ELSE p.section_path END, "
            "COALESCE(p.id, c.id), json_extract(CASE WHEN p.id IS NULL THEN c.metadata "
            "ELSE p.metadata END, '$.classification_group')) FROM chunks c "
            "LEFT JOIN chunk_parents p ON p.id=c.parent_id "
            "WHERE c.memory_id IS NULL AND c.content_type IS NULL UNION ALL "
            "SELECT 'chunk_parents', id, "
            "daecore_facet_group(workspace_id, source_path, section_path, id, "
            "json_extract(metadata, '$.classification_group')) "
            "FROM chunk_parents WHERE content_type IS NULL ORDER BY 3, 1, 2"
        )
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.create_function("daecore_facet_group", 5, None)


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
        "json_extract(metadata, '$.declared_by') AS declared_by, "
        f"json_extract(metadata, '$.{CORPUS_DATE_BASIS_KEY}') AS corpus_date_basis "
        "FROM chunk_parents WHERE id = ? AND content_type IS NOT NULL",
        (parent_id,),
    ).fetchone()
    if row is None:
        return None
    return {
        "content_type": row["content_type"],
        "content_types": chunk_projection.decode_content_types(row["content_types"]),
        "facet_confidence": row["facet_confidence"],
        "corpus_date": row["corpus_date"],
        "facet_posteriors": chunk_projection.decode_posteriors(row["facet_posteriors"]),
        "classifier_version": row["classifier_version"],
        "tau_version": row["tau_version"],
        "declared_types": chunk_projection.decode_content_types(row["declared_types"]) or None,
        "declared_by": row["declared_by"],
        CORPUS_DATE_BASIS_KEY: row["corpus_date_basis"],
    }


def _stamp_row(
    conn: sqlite3.Connection,
    row: dict,
    *,
    table: str,
    now_epoch: int,
) -> None:
    chunk_projection.update_chunk_classifier_stamp(
        conn, row["id"],
        content_type=row.get("content_type"),
        content_types=row.get("content_types"),
        facet_confidence=row.get("facet_confidence"),
        corpus_date=row.get("corpus_date"),
        corpus_date_basis=row.get(CORPUS_DATE_BASIS_KEY),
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

    Every corpus row belongs to a workspace. A row naming none, or an id that
    matches no prepared workspace, would classify under the wrong sources and
    repo root (wrong eligibility, wrong frontmatter resolution); in a
    candidate build every attributed row comes from a prepared workspace, so
    either state is corruption and must refuse.
    """
    if workspace_id is None:
        raise BuildStateIntegrityError("corpus rows carry no workspace")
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
    git_state: GitState,
) -> tuple[int, int, int]:
    """Plan/stamp one section-preserving batch in a durable transaction.

    With `defer_model_sections`, sections that need the model (and passages
    inheriting from a model-pending parent) are left entirely NULL for the
    later classify sweep; everything else stamps now. Returns
    (reused, deterministic, model_sections): warm-cache stamps, sections
    stamped without cache or model, and sections needing the model —
    deferred when `defer_model_sections`, classified here otherwise.
    """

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
                plan = _plan_facets(
                    cfg,
                    planned_rows,
                    classifier=classifier,
                    facet_cache=cache,
                    workspace_id=ws_id,
                    git_state=git_state,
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
                _stamp_chunks_from_plan(_reduced_plan(plan, keep))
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
                for field in (*FACET_STAMP_COLUMNS, *FACET_PROVENANCE_KEYS, CORPUS_DATE_BASIS_KEY):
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
                for field in (*FACET_STAMP_COLUMNS, *FACET_PROVENANCE_KEYS, CORPUS_DATE_BASIS_KEY):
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
    # One working-tree read per repository for the whole sweep.
    with closing(GitState()) as git_state, closing(_iter_unprocessed_batches(conn)) as batches:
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
                git_state=git_state,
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
    with closing(GitState()) as git_state, closing(_iter_unprocessed_batches(conn)) as batches:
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
                git_state=git_state,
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
            f"facet pass left {_term_count(remaining, 'corpus row')} unprocessed; "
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


def _section_text(group: list[dict]) -> str:
    """Reassembled text of one logical section (fragments joined in part
    order — `group_logical_sections` already sorted them). An identical
    repeated record shares the group and contributes its fragments once."""
    fragments = dict.fromkeys((c.get('section_path'), c.get('content') or '') for c in group)
    return "\n\n".join(content for _section, content in fragments)


def _load_ingest_classifier(config: Config, *, providers=None, resident=False):
    """The classifier for this ingest pass, or None.

    Defers to the serving module's `available()` check: a workspace with no
    model bundle pays only the cheap directory probe and gets None
    (deterministic/NULL stamping). Returns None early when there is no source.

    `providers` pins the classifier's ONNX execution providers; the build passes
    the CPU list under sequential-cpu-classifier residency so the classifier
    yields the accelerator to the embedder. None keeps the active profile's
    bulk-classification placement.

    Only live watchers request `resident` reuse. Index builds keep a separate
    classifier whose session they release between stages.
    """
    if not config.sources:
        return None
    from daecore.inference.roles import classifier as cc
    return cc.load_default(providers=providers, resident=resident)


def _plan_facets(
    config: Config,
    chunks: list[dict],
    *,
    classifier=None,
    facet_cache: dict | None = None,
    workspace_id: str | None = None,
    git_state: GitState | None = None,
) -> dict | None:
    """Plan the ingest classify pass over `chunks` WITHOUT touching the GPU.

    Resolves the deterministic facets and the warm-cache hits, returning a plan
    dict (`groups` / `det` / `corpus_dates` / `clf_idx` / `clf_stamps` /
    `discovered_source_names`) the caller feeds to `_run_classify` (the one
    batched model pass) and then to `_stamp_chunks_from_plan`. The split lets
    the global core size ONE progress bar up front: `len(plan['clf_idx'])` is
    the GPU work this workspace adds. Returns None for an empty chunk list
    (nothing to stamp).

    Labels are the classifier's. A declared type -- a frontmatter ``type``
    naming a current facet, else a source named for one -- is kept as
    provenance and never stands in for classification. Every section of a
    configured source goes to `clf_idx` (the classifier, run
    later), declared or not; a warm `facet_cache` hit reuses a well-formed
    prior stamp verbatim (keyed by the workspace-scoped chunk id and, for a
    split record, its complete input identity). A section no classifier stamps keeps
    the unclassified ``observation`` residual with NULL
    posteriors/versions/confidence, whatever it declares.

    Source admission provenance is already resolved on each ``SourceConfig``;
    the plan carries that immutable mapping to the stamping boundary.
    ``git_state`` holds the caller's repository reads; without one, this plan
    reads each repository once for itself.
    """
    if not chunks:
        return None
    from daecore.retrieval import facet_classifier as _fc

    groups = build_source.group_logical_sections(chunks)

    # Every configured source's chunks are CLASSIFIER-stamped. A declaration
    # is recorded for every source; it gates nothing.
    source_names = {s.name for s in config.sources}
    from daecore.retrieval.corpus_date import resolve_corpus_date

    fm_cache: dict = {}
    date_cache: dict = {}
    det = []
    # (date, basis) per section: where each document's date came from.
    corpus_dates: list[tuple[str | None, str | None]] = []
    with closing(GitState()) if git_state is None else nullcontext(git_state) as dates:
        for group in groups:
            first = group[0]
            sp = first.get('source_path')
            doc_fm, doc_head = build_ingest.doc_frontmatter(config, sp, fm_cache)
            resolved = _fc.resolve_deterministic_facets(doc_fm)
            if resolved.content_type is None:
                # An operator's source named for a facet (`decisions`) declares it
                # for the file's sections when the file itself declares nothing.
                facet_ct = _FACET_SOURCE_CONTENT_TYPE.get(first.get('source'))
                if facet_ct is not None:
                    resolved = _fc.DeterministicFacets(content_type=facet_ct, source='source_name')
            det.append(resolved)
            # Resolve from the file HEAD (not the parsed section body) so the
            # frontmatter + in-body marker tiers see real markers; the git tier is
            # fail-soft. Cached per source_path because a document spans many
            # sections: without the cache an undated multi-section doc would shell
            # out to git (rev-parse + log) once per section instead of once.
            # Stamped onto every chunk of the group below.
            if sp in date_cache:
                corpus_dates.append(date_cache[sp])
            else:
                dated = resolve_corpus_date(
                    sp, doc_head, doc_fm, repo_root=config.repo_root, git_state=dates,
                )
                date_cache[sp] = dated
                corpus_dates.append(dated)

    # Batch the classifier over every section that needs it — one model pass
    # per facet for the whole file/corpus instead of one per section. A
    # warm-rebuild cache (`facet_cache`, keyed by chunk_id) reuses a prior
    # stamp verbatim for an unchanged section. Split-record identity binds every
    # fragment, so changing a later part cannot reuse the first part's old stamp.
    # Model and threshold versions are checked after the cache reader has gated
    # the generation's facet contract.
    clf_idx: list[int] = []
    clf_stamps: dict[int, object] = {}
    if classifier is not None and source_names:
        cache = facet_cache or {}
        cur_ver = getattr(classifier, 'version', None)
        cur_tau = getattr(classifier, 'tau_version', None)
        for i, group in enumerate(groups):
            if group[0].get('source') not in source_names:
                continue
            first = group[0]
            # Workspace-aware key: in the global index the stored chunk id is
            # workspace-scoped (chunk_projection.chunk_id prepends workspace_id), and
            # read_existing_facets keys the cache by that STORED id. A bare
            # 3-arg key would never hit the global cache (silent dead cache).
            # The single core passes workspace_id=None → falsy → unchanged
            # 3-arg key, byte-identical to the stored single-repo id.
            cid = chunk_projection.chunk_id(
                first.get('content') or '',
                first.get('source_path') or '',
                first.get('section_path'),
                workspace_id=workspace_id,
            )
            cache_key = build_source.facet_cache_key(
                cid, first.get('section_path'), (first.get('metadata') or {}).get('classification_group'),
            )
            hit = cache.get(cache_key)
            if (hit is not None
                    and getattr(hit, 'classifier_version', None) == cur_ver
                    and getattr(hit, 'tau_version', None) == cur_tau
                    and _well_formed_stamp(hit, getattr(classifier, 'tau', None))):
                clf_stamps[i] = hit          # warm-cache hit: skip the GPU
            else:
                clf_idx.append(i)
    return {
        'groups': groups,
        'det': det,
        'corpus_dates': corpus_dates,
        'clf_idx': clf_idx,
        'clf_stamps': clf_stamps,
    }


def _run_classify(
    classifier,
    plans: list[dict],
    *,
    progress=None,
    progress_base: int = 0,
    governor=None,
    show_progress: bool = True,
) -> None:
    """Run the classifier over every plan's pending sections in
    ONE batched pass and scatter the stamps back into each plan's `clf_stamps`.

    `plans` is a list of `_plan_facets` results (one per workspace) — the
    classifier is a global singleton, so all workspaces' pending sections
    classify together in a single model pass. With `progress` given, advance
    that shared section counter after complete results are available; otherwise
    own a private section counter (the single-doc delta path). A caller already
    showing an indeterminate preparation phase can set ``show_progress=False``
    to avoid manufacturing a percentage across dynamic parse windows. No-op
    when nothing needs classifying or `classifier` is None.
    """
    if classifier is None:
        return
    texts: list[str] = []
    scatter: list[tuple[dict, int]] = []
    for plan in plans:
        for gi in plan['clf_idx']:
            texts.append(_section_text(plan['groups'][gi]))
            scatter.append((plan, gi))
    if not texts:
        return

    if progress is None and show_progress:
        # Delta path: surface the classifier identity and own the bar. version
        # is the artifact id (dir name + weights-hash prefix); ASCII, cp1252-safe.
        _clf_ver = getattr(classifier, 'version', None)
        with _term_task('loading classifier', stream=sys.stderr) as _ct:
            _ct.stop(detail=str(_clf_ver) if _clf_ver else 'comprehension')
    # Completed forward passes estimate the share of sections done. The count
    # reaches its total only after every section's results are stored.
    _bar: list[Progress] = []

    def _on_progress(done: int, total: int) -> None:
        # Pace-only throttle between the classifier's (facet x batch) forward
        # passes when RAM is tight (no batch resize -> identical facet stamps).
        if governor is not None:
            governor.pace()
        estimate = min(len(texts) - 1, len(texts) * done // total) if total else 0
        if progress is not None:
            progress.update(progress_base + estimate)
            return
        if show_progress and not _bar:
            # Enter the renderer so it can borrow an enclosing lifecycle rail.
            # Constructing Progress without entering it bypasses that ownership
            # handshake and makes every bounded classify window emit a separate
            # captured progress record.
            owned = Progress('Classifying source sections', len(texts))
            owned.__enter__()
            _bar.append(owned)
        if _bar:
            _bar[0].update(estimate)

    try:
        results = classifier.classify_batch(texts, on_progress=_on_progress)
        # A short result list is a failed operation, never completed progress.
        for (plan, gi), res in zip(scatter, results, strict=True):
            plan['clf_stamps'][gi] = res
        if progress is not None:
            progress.update(progress_base + len(texts))
        if _bar:
            _bar[0].update(len(texts))
    except BaseException:
        # A failed classify pass must render the bar as failed, not green — the
        # direct close() (no context manager here) needs the status. The shared
        # bar is the caller's to close.
        if _bar:
            import sys as _sys

            _bar[0].__exit__(*_sys.exc_info())
        raise
    else:
        if _bar:
            _bar[0].close()


def _well_formed_stamp(stamp, facets) -> bool:
    """Whether a cached classifier stamp can be reused as it stands: labels
    and a finite probability for every facet the live classifier scores. A
    damaged stamp is classified again rather than carried forward."""
    import math

    labels = tuple(getattr(stamp, 'content_types', None) or ())
    posteriors = getattr(stamp, 'posteriors', None)
    if not labels or not isinstance(posteriors, dict) or not posteriors:
        return False
    if any(isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value)
           or not 0 <= value <= 1 for value in posteriors.values()):
        return False
    return not facets or (set(posteriors) == set(facets)
                          and set(labels) <= {*facets, 'observation'})


def _stamp_chunks_from_plan(plan: dict) -> None:
    """Write the resolved facet columns onto the plan's chunk dicts in place —
    any classifier stamps scattered by `_run_classify`, else the unclassified
    residual — and record each section's declared type as provenance. No GPU
    work; safe to call whether or not the classify pass ran.
    """
    from daecore.memory.records.coordinates import (
        ContentType,
        derive_facet_confidence,
        primary_content_type,
    )
    groups = plan['groups']
    det = plan['det']
    corpus_dates = plan['corpus_dates']
    clf_stamps = plan['clf_stamps']
    for i, (group, d, (corpus_date, date_basis)) in enumerate(
        zip(groups, det, corpus_dates, strict=True)
    ):
        content_type = ContentType.OBSERVATION.value
        content_types: list[str] | None = [content_type]
        facet_confidence = None
        facet_posteriors = None
        classifier_version = None
        tau_version = None
        stamps = clf_stamps.get(i)
        if stamps is not None:
            content_types = list(stamps.content_types)
            content_type = primary_content_type(content_types)
            facet_posteriors = stamps.posteriors
            classifier_version = stamps.classifier_version
            tau_version = stamps.tau_version
            facet_confidence = derive_facet_confidence(
                content_types,
                facet_posteriors,
                classifier_version,
                tau_version,
            )
        for c in group:
            c['content_type'] = content_type
            c['content_types'] = list(content_types) if content_types else None
            c['facet_confidence'] = facet_confidence
            c['facet_posteriors'] = dict(facet_posteriors) if facet_posteriors else None
            c['classifier_version'] = classifier_version
            c['tau_version'] = tau_version
            c['corpus_date'] = corpus_date
            # Where the date came from travels with it; every row writer
            # stores it as an optional metadata key beside the date.
            c[CORPUS_DATE_BASIS_KEY] = date_basis
            # Provenance, stored beside the labels by every row writer.
            c['declared_types'] = [d.content_type] if d.content_type is not None else None
            c['declared_by'] = d.source if d.content_type is not None else None


def classify_and_stamp_facets(
    config: Config,
    chunks: list[dict],
    *,
    classifier=None,
    facet_cache: dict | None = None,
    workspace_id: str | None = None,
) -> None:
    """Plan, classify, and stamp `chunks` in place — the single-doc delta path's
    self-contained classify pass (own `ingesting (classify)` bar). The global
    rebuild drives the three steps directly so it can share one `ingesting` bar
    across embed + classify + memory; this wrapper keeps the delta caller's
    contract unchanged.

    Admission provenance is part of the resolved source config, so the delta
    and full-build paths stamp the same coordinates without a side channel.
    """
    plan = _plan_facets(
        config, chunks, classifier=classifier,
        facet_cache=facet_cache, workspace_id=workspace_id,
    )
    if plan is None:
        return
    _run_classify(classifier, [plan])
    _stamp_chunks_from_plan(plan)
