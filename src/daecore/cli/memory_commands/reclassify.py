"""The reclassify command: scope resolution, restamping, and the locked run."""
from __future__ import annotations

import json
import sys
import uuid
from datetime import UTC

from daecore import term
from daecore.cli import exit_codes


def _corpus_reclassify_scope(
    config, *, all_ws: bool, workspace_id: str | None,
) -> tuple[list[dict], int]:
    """Corpus chunk AND overflow-parent rows in scope for `reclassify`,
    reconstructed into the ingest-time chunk-dict shape
    `_classify_and_stamp_facets` expects (id + source + source_path +
    section_path + content + metadata + workspace_id). Each dict also carries
    `row_table` ('chunks' or 'chunk_parents') and, for passages, `parent_id`:
    facets belong to canonical semantic units, so overflow passages inherit
    their parent's stamp instead of being classified on slice content (see the
    ingest-time invariant in `retrieval/indexer.py`). A bare run is the
    cwd-resolved corpus workspace; `--all` is every ENABLED corpus workspace,
    including legacy NULL-`workspace_id` rows. A disabled workspace's rows
    may persist in the serving index until the next refresh, but reclassify
    treats them as out of scope — resolving that workspace's classification
    config could require a root the operator turned off (or unplugged).
    Generated memory is installation-global and is therefore not narrowed by
    this helper.

    Fail-soft: no index yet, an uninitialized index file, or any read error
    reads as zero rows -- reclassify must stay usable for a memory-only
    workspace that has never run `daecore refresh`.
    """
    from daecore import storage
    from daecore.storage.index_generations import index_exists

    if not index_exists(config.index_path):
        return [], 0
    columns = (
        "id, source, source_path, section_path, content, "
        "metadata, workspace_id, parent_id"
    )
    conn = storage.open_db(config.index_path)
    try:
        try:
            rows: list[tuple[str, object]] = []
            out_of_scope = 0
            for table in ("chunks", "chunk_parents"):
                if all_ws:
                    fetched = conn.execute(
                        f"SELECT {columns} FROM {table} WHERE memory_id IS NULL"
                    ).fetchall()
                else:
                    fetched = conn.execute(
                        f"SELECT {columns} FROM {table} "
                        "WHERE memory_id IS NULL AND workspace_id = ?",
                        (workspace_id,),
                    ).fetchall()
                    # Counted per table, so the total is ROWS (searchable
                    # chunks AND overflow parents) in other workspaces —
                    # rendered with the matching "row(s)" label below.
                    total = conn.execute(
                        f"SELECT COUNT(*) AS n FROM {table} "
                        "WHERE memory_id IS NULL"
                    ).fetchone()
                    out_of_scope += (total['n'] if total else 0) - len(fetched)
                rows.extend((table, row) for row in fetched)
        except Exception:
            return [], 0
    finally:
        conn.close()

    disabled_ids: set[str] = set()
    if all_ws:
        try:
            from daecore.workspace.registry import load_registry

            disabled_ids = {
                e.workspace_id for e in load_registry().disabled_workspaces()
            }
        except Exception:  # noqa: BLE001 - an unreadable registry narrows nothing
            disabled_ids = set()

    chunks: list[dict] = []
    for table, r in rows:
        if r['workspace_id'] is not None and str(r['workspace_id']) in disabled_ids:
            out_of_scope += 1
            continue
        meta = None
        if r['metadata']:
            try:
                meta = json.loads(r['metadata'])
            except ValueError:
                meta = None
        chunks.append({
            'id': r['id'],
            'source': r['source'],
            'source_path': r['source_path'],
            'section_path': r['section_path'],
            'content': r['content'],
            'metadata': meta,
            'workspace_id': r['workspace_id'],
            'row_table': table,
            'parent_id': r['parent_id'] if table == 'chunks' else None,
        })
    return chunks, max(0, out_of_scope)


def _resolve_corpus_reclassify_configs(config, corpus_rows: list[dict]) -> dict[str, object]:
    """Resolve the ingest-time config for every attributed corpus workspace.

    A global restamp may share one classifier artifact, but source overrides
    and classifier eligibility belong to each registered workspace.  Missing
    registry/config state is therefore a hard preflight failure: silently
    judging those rows with the invoking workspace's config would publish a
    false global classifier anchor.
    """
    workspace_ids = sorted({
        str(row['workspace_id'])
        for row in corpus_rows
        if row.get('workspace_id') is not None
    })
    if not workspace_ids:
        return {}

    from daecore.retrieval.workspace_resolution import _resolve_workspace_config
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    entries = {entry.workspace_id: entry for entry in registry.workspaces}
    missing = [workspace_id for workspace_id in workspace_ids if workspace_id not in entries]
    if missing:
        raise ValueError(
            'corpus rows reference unregistered workspace(s): '
            + ', '.join(missing)
        )

    resolved: dict[str, object] = {}
    for workspace_id in workspace_ids:
        workspace_config = _resolve_workspace_config(
            entries[workspace_id],
            embedder_model=config.embedder_model,
            manifest_index_path=config.index_path,
            scope_label='all workspaces',
            persistent_admission_cache=False,
        )
        if workspace_config is None:
            raise ValueError(
                f'workspace {workspace_id!r} has no resolvable classification config'
            )
        resolved[workspace_id] = workspace_config
    return resolved


def _restamp_corpus_chunks(
    config,
    corpus_rows: list[dict],
    *,
    classifier,
    on_progress=None,
    workspace_configs: dict[str, object] | None = None,
) -> int:
    """Re-run the classifier over `corpus_rows` (see `_corpus_reclassify_scope`,
    which yields both `chunks` and `chunk_parents` rows) and write the resolved
    facets back via `storage.update_chunk_classifier_stamp` --
    NO re-embed (`vec_chunks`/`chunks_fts` are untouched). Reuses the SAME
    ingest-time planner (`_classify_and_stamp_facets`) so a deterministically
    stamped row (frontmatter/override/source-name) is left alone exactly as
    ingest would leave it; only classifier-eligible sections move, and an
    unchanged section under the SAME classifier is a warm-cache hit (no GPU
    work) via `_read_existing_facets` -- the same version-keyed invalidation
    ingest relies on, so a genuine classifier update still forces a
    re-classify. Grouped by `workspace_id` because the facet-cache key
    (`storage.chunk_id`) folds it in -- an `--all` batch spanning several
    absorbed workspaces must classify each group under its OWN id space or
    the warm-cache lookup silently misses for every row.

    Returns the number of rows re-stamped (progress-reportable, not
    necessarily the number whose stamps actually changed). When
    `workspace_configs` is supplied, every attributed group must have an
    explicit ingest-time config; unattributed legacy rows use the invoking
    config because no workspace policy can be inferred for them.
    """
    import time

    from daecore import storage
    from daecore.retrieval.indexer import _classify_and_stamp_facets, _read_existing_facets
    from daecore.storage.schema import FACET_STAMP_COLUMNS as stamp_fields
    conn = storage.open_db(config.index_path)
    try:
        facet_cache = _read_existing_facets(conn)
        by_workspace: dict[str | None, list[dict]] = {}
        for row in corpus_rows:
            by_workspace.setdefault(row.get('workspace_id'), []).append(row)

        now_epoch = int(time.time())
        done = 0

        def _stamp(row: dict, *, table: str) -> None:
            nonlocal done
            storage.update_chunk_classifier_stamp(
                conn, row['id'],
                content_type=row.get('content_type'),
                content_types=row.get('content_types'),
                facet_confidence=row.get('facet_confidence'),
                corpus_date=row.get('corpus_date'),
                facet_posteriors=row.get('facet_posteriors'),
                classifier_version=row.get('classifier_version'),
                tau_version=row.get('tau_version'),
                zone=row.get('zone'),
                now_epoch=now_epoch,
                table=table,
            )
            done += 1
            if on_progress is not None:
                on_progress(done)

        for ws_id, group in by_workspace.items():
            if workspace_configs is not None and ws_id is not None:
                try:
                    classification_config = workspace_configs[ws_id]
                except KeyError as exc:
                    raise ValueError(
                        f'no classification config resolved for workspace {ws_id!r}'
                    ) from exc
            else:
                classification_config = config
            # Facets belong to canonical semantic units: classify overflow
            # parents and standalone passages on their own content, and let
            # passages under a parent inherit the parent's stamp — classifying
            # a slice independently would make a source's label depend on the
            # passage cut points, the exact drift ingest avoids.
            parents = [r for r in group if r.get('row_table') == 'chunk_parents']
            parent_by_id = {r['id']: r for r in parents}
            inheriting = [
                r for r in group
                if r.get('row_table') != 'chunk_parents'
                and r.get('parent_id') in parent_by_id
            ]
            inheriting_ids = {id(r) for r in inheriting}
            # A passage whose parent row is missing from scope (legacy data)
            # falls back to direct classification rather than staying stale.
            direct = [
                r for r in group
                if r.get('row_table') != 'chunk_parents'
                and id(r) not in inheriting_ids
            ]
            _classify_and_stamp_facets(
                classification_config, parents + direct, classifier=classifier,
                facet_cache=facet_cache, workspace_id=ws_id,
            )
            for row in parents:
                _stamp(row, table='chunk_parents')
            for row in direct:
                _stamp(row, table='chunks')
            for row in inheriting:
                parent = parent_by_id[row['parent_id']]
                for field in stamp_fields:
                    row[field] = parent.get(field)
                _stamp(row, table='chunks')
        conn.commit()
    finally:
        conn.close()
    return done


def _anchor_classifier_version(config, store) -> None:
    """Write the classifier-version anchors after successful reclassification.

    Index-side write is skipped when no index exists yet (nothing to anchor);
    store-side always runs (a MemoryStore always has a memory_dir once
    constructed). The two storage surfaces cannot share one transaction, so an
    interrupt can leave them split. Callers catch that interrupt and require a
    safe ``reclassify --all`` rerun instead of printing a success summary.

    The anchored value is ALWAYS the packaged bundle's version constant, never
    the live artifact tag: the reconcile registry's classifier rule is a pure
    package-level comparison (`stored != _classifier_package_fp()` fires the
    rule), so anchoring the derived `<dir>@<sha8>` tag can never satisfy it —
    a populated store would re-plan `reclassify --all` on every `daecore
    update` forever, minting a fresh store backup each time. Per-record
    artifact provenance is not lost: every re-stamped record carries the live
    classifier's own tag in its `classifier_version` field.

    Only called for an `--all` run (see call sites): the anchor is a single
    GLOBAL key, and this reconcile registry's classifier rule always runs
    `reclassify --all` (a scoped reconcile would leave other workspaces
    stale -- see the spec's Non-goals). Anchoring off a bare/scoped run would
    let the registry believe the WHOLE shared index is current while other
    workspaces' rows still carry the old classifier's stamps.
    """
    from daecore import storage
    from daecore.inference import classifier as cc
    from daecore.memory.facet_restamp import write_store_meta
    from daecore.storage.index_generations import index_exists

    version = cc.CLASSIFIER_BUNDLE.classifier_version
    if index_exists(config.index_path):
        conn = storage.open_db(config.index_path)
        try:
            storage.set_meta(conn, 'classifier_version', version)
            conn.commit()
        finally:
            conn.close()
    write_store_meta(store, 'classifier_version', version)


def _reclassify_retry_command(*, all_workspaces: bool) -> str:
    return (
        'daecore memory reclassify --all'
        if all_workspaces
        else 'daecore memory reclassify'
    )


def _render_reclassify_anchor_io_failure(
    exc: OSError,
    *,
    backup_note: str,
    empty_state: bool,
) -> int:
    data_note = (
        'data reclassification committed (empty populations)'
        if empty_state
        else 'data reclassification committed'
    )
    term.step(
        'fail',
        'classifier anchor update failed',
        detail=(
            f'{exc}; {data_note}; the classifier anchors may be split and are '
            f'still owed; {backup_note}'
        ),
        stream=sys.stderr,
    )
    term.fix_hint(
        _reclassify_retry_command(all_workspaces=True),
        stream=sys.stderr,
    )
    return exit_codes.FAILED


def _report_reclassify_interrupted(
    *, flow, finish_flow: bool, detail: str,
) -> int:
    """Render one interruption receipt at the lifecycle owner boundary."""
    if flow is None:
        term.aborted(detail, stream=sys.stderr)
    elif finish_flow:
        flow.finish('interrupted', detail=detail)
    else:
        # A composed parent owns the final verdict, but it still needs the
        # stage-accurate recovery receipt from this child operation.
        flow.stage('interrupted', 'Reclassification cancelled', detail=detail)
    return exit_codes.INTERRUPTED


def cmd_reclassify(args, *, config_override=None, flow=None) -> int:
    """Serialize reclassification across memory records, corpus facets, and backup."""
    import daecore.cli.memory_commands as _pkg
    from daecore.daemon.filelock import acquire_held_lock

    all_ws = getattr(args, 'all_workspaces', False)
    dry_run = bool(getattr(args, 'dry_run', False))
    scoped_workspace = None
    if not all_ws:
        from daecore.cli.retrieval_commands import _refresh_workspace_root
        from daecore.workspace.registry import load_registry_cached

        scoped_root = _refresh_workspace_root(args)
        try:
            scoped_workspace = load_registry_cached().workspace_for_path(scoped_root)
        except (OSError, ValueError) as exc:
            term.step(
                'fail', 'workspace registry unreadable', detail=str(exc),
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        if scoped_workspace is None:
            term.step(
                'fail', 'not inside a registered workspace',
                detail=(
                    f'{scoped_root} — corpus reclassification scopes to the '
                    'containing workspace. Run it from a registered '
                    'workspace, or pass --all to reclassify every workspace.'
                ),
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        if scoped_workspace.disabled:
            term.state_notice(
                'Workspace is disabled',
                detail=(
                    f'{scoped_workspace.display_name} is excluded from '
                    'corpus reclassification'
                ),
                action_label='enable',
                action=f'daecore enable {scoped_workspace.display_name}',
                stream=sys.stderr,
            )
            return exit_codes.DISABLED

    def _run(flow=None, *, finish_flow: bool = True, fence=None) -> int:
        config = config_override if config_override is not None else _pkg._load_config(args)
        store = _pkg._memory_store(args, config)
        lock_path = store.memory_dir / 'reclassify.lock'
        if flow is not None:
            flow.stage(
                'preflight',
                'Acquiring reclassification lock',
                detail=str(lock_path),
            )
        lock = acquire_held_lock(lock_path)
        if lock is None:
            term.step(
                'fail', 'memory reclassification busy', detail=str(lock_path),
                stream=sys.stderr,
            )
            retry = _reclassify_retry_command(all_workspaces=all_ws)
            term.fix_hint(retry, stream=sys.stderr)
            return exit_codes.FAILED
        with lock:
            return _pkg._cmd_reclassify_locked(
                args,
                config_override=config,
                store_override=store,
                flow=flow,
                finish_flow=finish_flow,
                fence=fence,
                scoped_workspace=scoped_workspace,
            )

    if dry_run:
        return _run()
    config = config_override if config_override is not None else _pkg._load_config(args)
    from daecore.daemon.maintenance.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.manifest import MaintenancePhase
    from daecore.operations.runtime import domain_operation_scope

    operation_type = 'daecore.cli.memory.reclassify.apply'
    journal_id = uuid.uuid4().hex

    def _run_fenced(active_flow, *, finish_flow: bool) -> int:
        with domain_operation_scope(operation_type) as operation:
            fence = enter_offline_maintenance(
                config,
                operation_context=operation,
                operation_journal_kind='classifier-restamp-v1',
                operation_journal_id=journal_id,
            )
            with fence:
                try:
                    rc = _run(
                        active_flow,
                        finish_flow=finish_flow,
                        fence=fence,
                    )
                except BaseException as exc:
                    if fence.manifest.phase in {
                        MaintenancePhase.FENCED,
                        MaintenancePhase.ROLLBACK,
                    }:
                        fence.verify_frozen_and_reopen(evidence={
                            'schema_version': 1,
                            'operation_type': operation_type,
                            'journal_id': journal_id,
                            'outcome': (
                                'preflight-refused'
                                if fence.manifest.phase is MaintenancePhase.FENCED
                                else 'rolled-back'
                            ),
                            'error_type': type(exc).__name__,
                        })
                    elif fence.manifest.phase is MaintenancePhase.CUTOVER:
                        # Both mutation owners roll back their open
                        # transaction on BaseException. A failure may follow a
                        # completed memory commit and precede corpus/anchor
                        # publication, but that current state is servable and
                        # the idempotent rerun converges it. Prove and reopen
                        # it instead of stranding the installation behind the
                        # maintenance fence.
                        fence.verify_current_and_reopen(evidence={
                            'schema_version': 1,
                            'operation_type': operation_type,
                            'journal_id': journal_id,
                            'outcome': 'restamp-publication-owed',
                            'error_type': type(exc).__name__,
                        })
                    raise
                if rc == exit_codes.OK:
                    evidence = {
                        'schema_version': 1,
                        'operation_type': operation_type,
                        'journal_id': journal_id,
                        'outcome': 'classifier-restamp-complete',
                        'all_workspaces': bool(all_ws),
                    }
                    if fence.manifest.phase is MaintenancePhase.FENCED:
                        fence.verify_frozen_and_reopen(evidence=evidence)
                    else:
                        fence.verify_current_and_reopen(evidence=evidence)
                elif fence.manifest.phase is MaintenancePhase.FENCED:
                    fence.verify_frozen_and_reopen(evidence={
                        'schema_version': 1,
                        'operation_type': operation_type,
                        'journal_id': journal_id,
                        'outcome': 'preflight-refused',
                        'return_code': rc,
                    })
                else:
                    # A clean non-OK return after cutover reports incomplete
                    # work, not an unknown store state. The owned-memory
                    # re-stamp commits as one store transaction, so no record
                    # is half-written; what can remain outstanding is corpus
                    # facet rows or the later classifier anchor, and a rerun
                    # publishes them. Reopen under that identity instead of
                    # arming recovery and fencing the whole installation
                    # behind exit 1.
                    fence.verify_current_and_reopen(evidence={
                        'schema_version': 1,
                        'operation_type': operation_type,
                        'journal_id': journal_id,
                        'outcome': 'restamp-publication-owed',
                        'return_code': rc,
                    })
                return rc

    try:
        if flow is not None:
            return _run_fenced(flow, finish_flow=False)
        with term.lifecycle('Memory reclassification', stream=sys.stdout) as flow:
            flow.stage(
                'resolved',
                'Resolving reclassification request',
                detail='all workspaces' if all_ws else 'current workspace',
            )
            rc = _run_fenced(flow, finish_flow=True)
            if not flow.finished:
                status = (
                    'complete'
                    if rc == exit_codes.OK
                    else 'interrupted'
                    if rc == exit_codes.INTERRUPTED
                    else 'failed'
                )
                flow.finish(
                    status,
                    detail='reclassification did not reach a verified receipt',
                )
            return rc
    except Exception as exc:  # noqa: BLE001 -- CLI boundary
        term.step(
            'fail',
            'memory reclassification refused',
            detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore status', stream=sys.stderr)
        return exit_codes.FAILED


def _cmd_reclassify_locked(
    args, *, config_override=None, store_override=None, flow=None,
    finish_flow: bool = True, fence=None, scoped_workspace=None,
) -> int:
    """Re-stamp memory records AND corpus chunks in scope through the
    classifier, then (on an `--all` run) anchor the classifier
    version so `daecore update`'s reconcile registry can detect a future
    classifier swap (the self-reconciling reconcile registry).

    Classify-only backfill, now a full re-stamp: every in-scope record/chunk
    is re-classified, not just the restamp-pending ones, so a classifier or
    embedder update can be rolled onto memory the same way an embedder swap
    rolls onto the indexed corpus. The classifier is the sole source of
    routing facets; a record's declared types are preserved as
    ``declared_types`` provenance. Lifecycle state is untouched: tier mode,
    deadlines, and attention are orthogonal to semantic facets, which is what
    makes an explicit tier pin restamp-safe. ``refresh`` re-projects memory AND corpus but never
    re-classifies either, so this is the dedicated path for both populations
    -- and, unlike ``refresh``, it never re-embeds (facet columns only).

    Every run re-stamps every generated-memory record because that store is an
    installation-global layer; ``workspace_id`` is provenance, not membership.
    Corpus remains workspace-isolated: a bare run re-stamps the current
    cwd-resolved corpus workspace, while ``--all`` / ``--global`` widens only
    the corpus side to every workspace, including unattributed rows. The
    command is single-writer, backup-first (the memory store; corpus facet
    columns are a plain idempotent UPDATE with no separate backup), and
    idempotent in effect. ``--dry-run`` performs no classifier, corpus, or
    anchor write; the ordinary store read may still isolate malformed bytes
    under the record-hold integrity contract.
    """
    import time
    from datetime import datetime

    import daecore.cli.memory_commands as _pkg
    from daecore import term
    from daecore.inference import classifier as cc
    from daecore.memory.facet_restamp import (
        backup_store,
        needs_facet_restamp,
        restamp_records,
    )
    from daecore.paths import home
    from daecore.storage.index_generations import index_exists

    all_ws = getattr(args, 'all_workspaces', False)
    # `config_override` (the daemon convergence pass) pins reclassification to
    # the exact config the pass planned against; both the store and the corpus
    # side must read it, so resolve once and thread it into `_memory_store`.
    config = config_override if config_override is not None else _pkg._load_config(args)
    store = store_override if store_override is not None else _pkg._memory_store(args, config)
    cutover_started = False

    def begin_authoritative_restamp() -> None:
        nonlocal cutover_started
        if fence is None or cutover_started:
            return
        fence.mark_cutover()
        from daecore.operations.contract import Authority, Effect

        for authority, effect in (
            (Authority.CANONICAL_STORE, Effect.REPLACE),
            (Authority.INDEX_GENERATION, Effect.REPLACE),
            (Authority.RECOVERY_ARTIFACT, Effect.MUTATE),
        ):
            fence.operation_context.require(authority, effect)
        cutover_started = True

    # Reading can isolate malformed bytes into a durable record hold. That is
    # a protective mutation, so the maintenance manifest must cross cutover
    # before the scan rather than later before the classifier write. A scan or
    # preflight failure can then verify and reopen the actual current state
    # instead of falsely demanding the pre-hold frozen identity.
    begin_authoritative_restamp()
    records = store.list_records(include_inactive=True)

    # Store-owned memory is installation-global. Reclassification must never
    # interpret provenance workspace_id as a membership boundary, or a bare
    # classifier promotion would silently strand foreign/unattributed records
    # on the old artifact. `--all` widens only the corpus side below.
    memory_records = list(records)
    if all_ws:
        scope_label = 'global memory; all corpus workspaces'
        scope_workspace_id = None
    else:
        if scoped_workspace is None:
            raise ValueError('scoped reclassification has no registered workspace')
        scope_label = f'global memory; corpus {scoped_workspace.display_name}'
        scope_workspace_id = scoped_workspace.workspace_id

    corpus_rows, corpus_out_of_scope = _pkg._corpus_reclassify_scope(
        config, all_ws=all_ws, workspace_id=scope_workspace_id,
    )

    if flow is not None:
        flow.stage(
            'resolved',
            'Resolving reclassification scope',
            detail=(
                f'{len(memory_records)} global memory record(s); '
                f'{len(corpus_rows)} corpus row(s)'
            ),
        )
    else:
        term.header('Memory reclassification', scope_label, stream=sys.stdout)
    term.step('info', 'store', detail=str(store.memory_dir), stream=sys.stdout)
    stale = sum(1 for r in memory_records if needs_facet_restamp(r))
    term.step(
        'info', 'memory',
        detail=(
            f'{len(memory_records)} installation-global record(s), '
            f'{stale} restamp-pending'
        ),
        stream=sys.stdout,
    )
    term.step(
        'info', 'corpus scope',
        detail=(
            f'{len(corpus_rows)} row(s) in scope' if index_exists(config.index_path)
            else 'no index yet -- corpus skipped, run `daecore refresh` first'
        ),
        stream=sys.stdout,
    )
    if corpus_out_of_scope:
        term.step(
            'info', 'corpus out of scope',
            detail=f'{corpus_out_of_scope} row(s) in other workspaces '
                   '-- use --all to reclassify the whole corpus',
            stream=sys.stdout,
        )

    if not memory_records and not corpus_rows:
        if all_ws:
            # Vacuously current: an empty store+corpus trivially matches any
            # classifier version. Anchor now so the reconcile registry does
            # not re-plan `reclassify --all` forever on an empty/new project.
            try:
                begin_authoritative_restamp()
                if flow is not None:
                    flow.stage(
                        'apply',
                        'Anchoring empty classifier state',
                        detail='vacuously current store and corpus',
                    )
                _pkg._anchor_classifier_version(config, store)
            except KeyboardInterrupt:
                return _report_reclassify_interrupted(
                    flow=flow,
                    finish_flow=finish_flow,
                    detail=(
                        'empty-state classifier anchor update interrupted; '
                        'classifier anchors may be split; safe to re-run '
                        '`daecore memory reclassify --all`'
                    ),
                )
            except OSError as exc:
                return _render_reclassify_anchor_io_failure(
                    exc,
                    backup_note='backup skipped because no memory records were in scope',
                    empty_state=True,
                )
        if flow is not None:
            flow.stage('verify', 'Verifying classifier anchors', detail='nothing in scope')
            if finish_flow:
                flow.finish('complete', detail='nothing to reclassify')
        else:
            term.summary('nothing to reclassify', ok=True, stream=sys.stdout)
        return exit_codes.OK

    if getattr(args, 'dry_run', False):
        # Compact preview: a single per-facet breakdown line, not a
        # record-by-record dump -- the same step/summary primitives the other
        # verbs use.
        from daecore.memory.inventory import count_content_type_memberships

        by_facet = count_content_type_memberships(memory_records)
        if by_facet:
            term.step(
                'info', 'by facet',
                detail=', '.join(f'{k}={v}' for k, v in by_facet.most_common()),
                stream=sys.stdout,
            )
        term.summary(
            f'{len(memory_records)} record(s) and {len(corpus_rows)} corpus row(s) would be '
            f're-stamped ({stale} restamp-pending) -- dry-run, no classifier '
            'or anchor changes',
            ok=True, stream=sys.stdout,
        )
        return exit_codes.OK

    workspace_configs = None
    if corpus_rows:
        if flow is not None:
            flow.stage(
                'preflight',
                'Resolving per-workspace classification policies',
                detail='reusing each in-scope corpus workspace ingest contract',
            )
        try:
            workspace_configs = _pkg._resolve_corpus_reclassify_configs(config, corpus_rows)
        except (OSError, ValueError) as exc:
            term.step(
                'fail',
                'corpus workspace policy resolution failed',
                detail=f'{exc}; no records changed',
                stream=sys.stderr,
            )
            term.fix_hint('daecore refresh --all', stream=sys.stderr)
            return exit_codes.FAILED

    if flow is not None:
        flow.stage(
            'preflight',
            'Loading classifier',
            detail='classify-only; embeddings unchanged',
        )
    try:
        with term.task('Loading classifier', stream=sys.stdout) as t:
            classifier = cc.load_default()
            if classifier is None:
                t.stop('fail', detail='unavailable')
                term.fix_hint('daecore models prepare', stream=sys.stdout)
                if flow is not None and finish_flow:
                    flow.finish('failed', detail='classifier unavailable; nothing changed')
                else:
                    term.summary(
                        'classifier unavailable -- no records changed',
                        ok=False, stream=sys.stdout,
                    )
                return exit_codes.FAILED
            t.stop(detail=getattr(classifier, 'version', None) or 'ready')
    except KeyboardInterrupt:
        return _report_reclassify_interrupted(
            flow=flow,
            finish_flow=finish_flow,
            detail='classifier load interrupted; no backup created and no records changed',
        )

    stamp = datetime.now(tz=UTC).strftime('%Y%m%dT%H%M%SZ')
    backup_dir = home() / 'backups' / f'reclassify-{stamp}'
    if memory_records:
        if flow is not None:
            flow.stage(
                'apply',
                'Creating rollback backup',
                detail=str(backup_dir),
            )
        try:
            with term.task('Backing up store', stream=sys.stdout) as t:
                backup_store(store, backup_dir)
                t.stop(detail=str(backup_dir))
        except KeyboardInterrupt:
            return _report_reclassify_interrupted(
                flow=flow,
                finish_flow=finish_flow,
                detail=(
                    f'backup creation interrupted at {backup_dir}; '
                    'no reclassification started; inspect partial backup before retry'
                ),
            )
        except OSError as exc:
            term.step(
                'fail',
                'backup creation failed',
                detail=(
                    f'{exc}; no reclassification started; inspect partial backup '
                    f'at {backup_dir}'
                ),
                stream=sys.stderr,
            )
            term.fix_hint(
                _reclassify_retry_command(all_workspaces=all_ws),
                stream=sys.stderr,
            )
            return exit_codes.FAILED
    else:
        # Nothing in the memory store is about to move this run (corpus-only
        # work) -- `backup_store` refuses to "succeed" over zero data files
        # (a migration must never believe it has a backup it does not), so
        # skip it rather than let a corpus-only reclassify fail on a store
        # that legitimately has no records yet.
        term.step(
            'skip',
            'Store backup',
            detail='no memory records in scope',
            stream=sys.stdout,
        )
    backup_summary = (
        str(backup_dir)
        if memory_records
        else 'skipped — no installation-global memory records'
    )

    t0 = time.perf_counter()
    # The ONLY writes to this stream between open and close are
    # bar.update()/bar.set_note() -- a raw print here would inject a newline
    # mid-bar, freezing the in-place redraw and leaving a duplicate bar-shaped
    # line behind once the animation thread resumes.
    if flow is not None:
        flow.stage(
            'apply',
            'Re-stamping memory and corpus facets',
            detail=f'{len(memory_records) + len(corpus_rows)} item(s)',
        )
    restamped = 0
    try:
        begin_authoritative_restamp()
        if memory_records:
            with term.Progress('Reclassifying memory', len(memory_records)) as bar:
                # Batched: one classifier pass over all contents + one store write,
                # not a per-record classify()+full-store-rewrite (the O(N^2) path).
                restamped = restamp_records(
                    store, memory_records, classifier=classifier, on_progress=bar.update,
                )
        if corpus_rows:
            with term.Progress('Reclassifying corpus', len(corpus_rows)) as bar:
                _restamp_corpus_chunks(
                    config,
                    corpus_rows,
                    classifier=classifier,
                    on_progress=bar.update,
                    workspace_configs=workspace_configs,
                )
    except KeyboardInterrupt:
        # The owned-memory re-stamp is one store transaction and the corpus
        # pass is another: an interrupt leaves each population wholly
        # re-stamped or wholly unchanged, never a half-written record.
        state_note = (
            'memory and corpus re-stamps are each all-or-nothing; '
            f'backup retained at {backup_dir}; safe to re-run'
            if memory_records
            else 'corpus transaction rolls back; safe to re-run'
        )
        return _report_reclassify_interrupted(
            flow=flow,
            finish_flow=finish_flow,
            detail=state_note,
        )
    elapsed = time.perf_counter() - t0

    if all_ws:
        if flow is not None:
            flow.stage(
                'verify',
                'Publishing classifier anchors',
                detail='store and corpus convergence',
            )
        try:
            _pkg._anchor_classifier_version(config, store)
        except KeyboardInterrupt:
            backup_note = (
                f'backup retained at {backup_dir}'
                if memory_records
                else 'backup skipped because no memory records were in scope'
            )
            return _report_reclassify_interrupted(
                flow=flow,
                finish_flow=finish_flow,
                detail=(
                    'data reclassification committed, but classifier anchor '
                    'publication interrupted; the anchors may be split and '
                    f'are still owed; {backup_note}; '
                    'safe to re-run `daecore memory reclassify --all`'
                ),
            )
        except OSError as exc:
            backup_note = (
                f'backup retained at {backup_dir}'
                if memory_records
                else 'backup skipped because no memory records were in scope'
            )
            return _render_reclassify_anchor_io_failure(
                exc,
                backup_note=backup_note,
                empty_state=False,
            )

    # Report the atomic store result rather than assuming the preflight count.
    detail = (
        f'reclassified {restamped} record(s), {len(corpus_rows)} corpus row(s); '
        f'backup: {backup_summary}'
    )
    if flow is not None:
        if not all_ws:
            flow.stage(
                'verify',
                'Verifying reclassification receipt',
                detail=f'completed in {term._fmt_secs(elapsed)}',
            )
        if finish_flow:
            flow.finish('complete', detail=detail)
    else:
        term.summary(
            detail,
            elapsed=term._fmt_secs(elapsed), ok=True, stream=sys.stdout,
        )
    return exit_codes.OK
