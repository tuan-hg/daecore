"""Memory-owned classifier-transition coordinator."""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import UTC
from enum import IntEnum

from daecore import term


class ClassifierTransitionStatus(IntEnum):
    """Domain outcome mapped to process exit codes by the CLI adapter."""

    COMPLETED = 0
    FAILED = 1
    INTERRUPTED = 130


@dataclass(frozen=True)
class ClassifierTransitionPlan:
    """One classifier transition already owed by installed state."""

    current_version: str | None
    target_version: str
    journal_id: str
    reason: str = 'version_transition'
    memory_stamp_debt: int = 0


def classifier_transition_payload(
    plan: ClassifierTransitionPlan,
    *,
    disposition: str,
    transition_state: str,
    dry_run: bool,
    resumable: bool,
    **details,
) -> dict:
    """One discriminated machine result shared by preview and execution."""
    return {
        'disposition': disposition,
        'transition_state': transition_state,
        'journal_id': plan.journal_id,
        'current_version': plan.current_version,
        'target_version': plan.target_version,
        'reason': plan.reason,
        'memory_stamp_debt': plan.memory_stamp_debt,
        'dry_run': dry_run,
        'resumable': resumable,
        **details,
    }


def owed_classifier_transition(config) -> ClassifierTransitionPlan | None:
    """Return the classifier obligation detected by the reconcile authority."""
    from daecore.reconcile import (
        RECONCILE_RULES,
        eligible_rules,
        package_fingerprints,
        plan_reconciliations,
        stored_fingerprints_for,
    )

    classifier_rule = next(rule for rule in RECONCILE_RULES if rule.name == 'classifier')
    rules = eligible_rules(config, (classifier_rule,))
    stored = stored_fingerprints_for(config)
    packaged = package_fingerprints(rules, config)
    version_owed = classifier_rule in plan_reconciliations(
        stored, packaged, rules=rules,
    )
    memory_stamp_debt = 0 if version_owed else _memory_stamp_debt(config)
    if not version_owed and not memory_stamp_debt:
        return None
    current = stored.get(classifier_rule.meta_key)
    target = packaged[classifier_rule.meta_key]
    if target is None:
        raise ValueError('the packaged classifier has no durable version')
    reason = 'version_transition' if version_owed else 'memory_stamp_debt'
    # Anchors can be split by interruption after either commit. They are
    # observations, not the identity of the obligation recovery must finish.
    journal_material = f'{target}:{reason}'
    journal_id = 'classifier-' + hashlib.sha256(
        journal_material.encode('utf-8')
    ).hexdigest()[:16]
    return ClassifierTransitionPlan(
        current,
        target,
        journal_id,
        reason=reason,
        memory_stamp_debt=memory_stamp_debt,
    )


def _memory_stamp_debt(config) -> int:
    """Count readable records that lack a complete classifier stamp.

    This is a read-only recovery gate for stores written while the classifier
    was unavailable before incomplete writes began invalidating the global
    anchor atomically. Malformed unheld payloads count as debt because the
    apply path must isolate them before it can publish convergence.
    """
    from daecore.memory.facet_restamp import needs_facet_restamp
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError

    try:
        store = MemoryStore(config, create=False, recovery_ro=True)
    except StoreNotProvisionedError:
        return 0
    try:
        preview = store.backend.preview_record_population()
        return preview.records_requiring_hold + sum(
            1 for record in preview.records if needs_facet_restamp(record)
        )
    finally:
        store.close()


def preview_classifier_transition(config, plan: ClassifierTransitionPlan) -> dict:
    """Read the complete owed scope without locks, models, or mutation."""
    from daecore.memory.canonical.backend import RecordPopulationPreview
    from daecore.memory.facet_restamp import needs_facet_restamp

    store = existing_transition_store(config, recovery_ro=True)
    try:
        population = store.backend.preview_record_population() if store is not None else RecordPopulationPreview((), 0, 0)
    finally:
        if store is not None:
            store.close()
    corpus_rows, _ = _corpus_reclassify_scope(config)
    if corpus_rows:
        _resolve_corpus_reclassify_configs(config, corpus_rows)
    return classifier_transition_payload(
        plan,
        disposition='previewed',
        transition_state='owed',
        dry_run=True,
        resumable=True,
        memory_records=len(population.records),
        restamp_pending=sum(
            1 for record in population.records if needs_facet_restamp(record)
        ),
        held_records=population.held_count,
        records_requiring_hold=population.records_requiring_hold,
        corpus_rows=len(corpus_rows),
    )


def existing_transition_store(config, *, recovery_ro: bool = False):
    """A corpus-only transition never creates a phantom memory authority."""
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError

    try:
        return MemoryStore(config, create=False, recovery_ro=recovery_ro)
    except StoreNotProvisionedError:
        return None


def _corpus_reclassify_scope(config) -> tuple[list[dict], int]:
    """Corpus chunk AND overflow-parent rows in scope for `reclassify`,
    reconstructed into the ingest-time chunk-dict shape
    `classify_and_stamp_facets` expects (id + source + source_path +
    section_path + content + metadata + workspace_id). Each dict also carries
    `row_table` ('chunks' or 'chunk_parents') and, for passages, `parent_id`:
    facets belong to canonical semantic units, so overflow passages inherit
    their parent's stamp instead of being classified on slice content (see the
    ingest-time invariant in `retrieval/build/facets.py`). The coordinator owns
    every enabled corpus workspace. Corpus rows without a workspace identity
    are outside the current index contract and refuse the transition.
    Disabled workspace rows may persist in the serving index until the next
    refresh and remain out of scope. A row naming an unregistered workspace is
    retained in scope so policy resolution refuses before any write; silently
    skipping it would publish a false converged anchor.
    Generated memory is installation-global and is therefore not narrowed by
    this helper.

    A genuinely absent index is an empty corpus scope. Once an index exists,
    schema or read failures are hard preflight failures: treating a populated
    unreadable index as empty would publish a false global anchor.
    """
    from daecore.storage.index import connections
    from daecore.storage.index.generations import index_exists

    if not index_exists(config.index_path):
        return [], 0
    columns = (
        "id, source, source_path, section_path, content_ref, "
        "metadata, workspace_id, parent_id"
    )
    conn = connections.open_db_readonly(config.index_path, allow_wal=True)
    try:
        rows: list[tuple[str, object]] = []
        out_of_scope = 0
        for table in ("chunks", "chunk_parents"):
            fetched = conn.execute(
                f"SELECT {columns} FROM {table} WHERE memory_id IS NULL"
            ).fetchall()
            from daecore.storage.index.payloads import hydrate_text_rows

            rows.extend((table, row) for row in hydrate_text_rows(conn, fetched))
    finally:
        conn.close()

    parent_rows = {
        str(row['id']): row
        for table, row in rows
        if table == 'chunk_parents'
    }
    for table, row in rows:
        row_id = str(row['id'])
        workspace_id = str(row['workspace_id'] or '').strip()
        if not workspace_id:
            raise ValueError(
                f'corpus row {row_id!r} has no workspace identity; '
                'run `daecore refresh --all` before reclassification'
            )
        if table != 'chunks' or row['parent_id'] is None:
            continue
        parent_id = str(row['parent_id'])
        # A fitting semantic unit is its own parent identity and has no
        # separate chunk_parents row. Only overflow passages point elsewhere.
        if parent_id == row_id:
            continue
        parent = parent_rows.get(parent_id)
        if parent is None:
            raise ValueError(
                f'corpus row {row_id!r} names missing parent {parent_id!r}; '
                'run `daecore refresh --all` before reclassification'
            )
        if str(parent['workspace_id'] or '').strip() != workspace_id:
            raise ValueError(
                f'corpus row {row_id!r} and parent {parent_id!r} belong to '
                'different workspaces; run `daecore refresh --all` before '
                'reclassification'
            )

    disabled_ids: set[str] = set()
    try:
        from daecore.workspace.registry import load_registry

        registry = load_registry()
        disabled_ids = {entry.workspace_id for entry in registry.disabled_workspaces()}
    except Exception:  # noqa: BLE001 - an unreadable registry narrows nothing
        disabled_ids = set()

    chunks: list[dict] = []
    for table, r in rows:
        if r['workspace_id'] is not None:
            workspace_id = str(r['workspace_id'])
            if workspace_id in disabled_ids:
                out_of_scope += 1
                continue
        meta = None
        if r['metadata']:
            try:
                meta = json.loads(r['metadata'])
            except ValueError as exc:
                raise ValueError(
                    f"corpus row {str(r['id'])!r} has malformed metadata; "
                    'run `daecore refresh --all` before reclassification'
                ) from exc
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
    workspace_ids = sorted({str(row['workspace_id']) for row in corpus_rows})
    if not workspace_ids:
        return {}

    from daecore.retrieval.workspace_resolution import resolve_workspace_config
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
        workspace_config = resolve_workspace_config(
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
    facets back via `chunk_projection.update_chunk_classifier_stamp` --
    No re-embedding or keyword reindexing. Reuses the same
    ingest-time planner (`classify_and_stamp_facets`), so every section of a
    classifier-eligible source moves exactly as ingest would move it, whatever
    its source declares (the declaration recorded at ingest stays in the row's
    metadata), and an unchanged section under the SAME classifier is a
    warm-cache hit (no GPU work) via `read_existing_facets` -- the same
    version-keyed invalidation ingest relies on, so a genuine classifier
    update still forces a re-classify. Grouped by `workspace_id` because the facet-cache key
    (`chunk_projection.chunk_id`) folds it in -- a global batch spanning several
    absorbed workspaces must classify each group under its OWN id space or
    the warm-cache lookup silently misses for every row.

    Returns the number of rows re-stamped (progress-reportable, not
    necessarily the number whose stamps actually changed). When
    Every group must have an explicit ingest-time configuration. The scope
    reader rejects unattributed rows before this mutation path is reached.
    """
    import time

    from daecore.retrieval.build.facets import classify_and_stamp_facets
    from daecore.retrieval.freshness import read_existing_facets
    from daecore.storage.index import chunk_projection, connections
    from daecore.storage.index.schema import CORPUS_DATE_BASIS_KEY
    from daecore.storage.index.schema import FACET_STAMP_COLUMNS as stamp_fields
    conn = connections.open_db(config.index_path)
    try:
        facet_cache = read_existing_facets(conn)
        by_workspace: dict[str | None, list[dict]] = {}
        for row in corpus_rows:
            by_workspace.setdefault(row.get('workspace_id'), []).append(row)

        now_epoch = int(time.time())
        done = 0

        def _stamp(row: dict, *, table: str) -> None:
            nonlocal done
            chunk_projection.update_chunk_classifier_stamp(
                conn, row['id'],
                content_type=row.get('content_type'),
                content_types=row.get('content_types'),
                facet_confidence=row.get('facet_confidence'),
                corpus_date=row.get('corpus_date'),
                corpus_date_basis=row.get(CORPUS_DATE_BASIS_KEY),
                facet_posteriors=row.get('facet_posteriors'),
                classifier_version=row.get('classifier_version'),
                tau_version=row.get('tau_version'),
                now_epoch=now_epoch,
                table=table,
            )
            done += 1
            if on_progress is not None:
                on_progress(done)

        for ws_id, group in by_workspace.items():
            if ws_id is None or workspace_configs is None:
                raise ValueError('corpus reclassification requires workspace policy')
            try:
                classification_config = workspace_configs[ws_id]
            except KeyError as exc:
                raise ValueError(
                    f'no classification config resolved for workspace {ws_id!r}'
                ) from exc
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
                and r.get('parent_id') is not None
                and r.get('parent_id') != r.get('id')
            ]
            missing_parent_ids = sorted({
                str(row['parent_id'])
                for row in inheriting
                if row.get('parent_id') not in parent_by_id
            })
            if missing_parent_ids:
                raise ValueError(
                    'corpus passages name missing parent row(s): '
                    + ', '.join(missing_parent_ids)
                )
            direct = [
                r for r in group
                if r.get('row_table') != 'chunk_parents'
                and (
                    r.get('parent_id') is None
                    or r.get('parent_id') == r.get('id')
                )
            ]
            classify_and_stamp_facets(
                classification_config, parents + direct, classifier=classifier,
                facet_cache=facet_cache, workspace_id=ws_id,
            )
            for row in parents:
                _stamp(row, table='chunk_parents')
            for row in direct:
                _stamp(row, table='chunks')
            for row in inheriting:
                parent = parent_by_id[row['parent_id']]
                for field in (*stamp_fields, CORPUS_DATE_BASIS_KEY):
                    row[field] = parent.get(field)
                _stamp(row, table='chunks')
        conn.commit()
    finally:
        conn.close()
    return done


def _anchor_classifier_version(config, store) -> None:
    """Write the classifier-version anchors after successful reclassification.

    Index-side write is skipped when no index exists yet (nothing to anchor);
    store-side runs only for an existing memory authority. The two storage
    surfaces cannot share one transaction, so an
    interrupt can leave them split. Callers catch that interrupt and require a
    safe ``memory reclassify`` rerun instead of printing a success summary.

    The anchored value is ALWAYS the packaged bundle's version constant, never
    the live artifact tag: the reconcile registry's classifier rule is a pure
    package-level comparison (`stored != _classifier_package_fp()` fires the
    rule), so anchoring the derived `<dir>@<sha8>` tag can never satisfy it —
    a populated store would re-plan `memory reclassify` on every `daecore
    update` forever, minting a fresh store backup each time. Per-record
    artifact provenance is not lost: every re-stamped record carries the live
    classifier's own tag in its `classifier_version` field.

    The anchor is a single global key, so the coordinator always seals and
    re-stamps the installation-wide memory and corpus scope before publishing
    it. There is no scoped classifier workflow.
    """
    from daecore.inference.roles import classifier_artifacts
    from daecore.memory.facet_restamp import write_store_meta
    from daecore.storage.index import connections, metadata
    from daecore.storage.index.generations import index_exists
    from daecore.testing.crashpoints import crashpoint

    version = classifier_artifacts.CLASSIFIER_BUNDLE.classifier_version
    if index_exists(config.index_path):
        conn = connections.open_db(config.index_path)
        try:
            metadata.set_meta(conn, 'classifier_version', version)
            conn.commit()
        finally:
            conn.close()
        crashpoint('classifier-index-anchored')
    if store is not None:
        write_store_meta(store, 'classifier_version', version)
        crashpoint('classifier-store-anchored')


def _reclassify_retry_command() -> str:
    return 'daecore memory reclassify'


def _render_reclassify_anchor_io_failure(
    exc: OSError,
    *,
    backup_note: str,
    empty_state: bool,
) -> ClassifierTransitionStatus:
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
        _reclassify_retry_command(),
        stream=sys.stderr,
    )
    return ClassifierTransitionStatus.FAILED


def _report_reclassify_interrupted(
    *, flow, detail: str,
) -> ClassifierTransitionStatus:
    """Render one interruption receipt at the lifecycle owner boundary."""
    flow.finish('interrupted', detail=detail)
    return ClassifierTransitionStatus.INTERRUPTED


def execute_classifier_transition(
    config,
    transition: ClassifierTransitionPlan,
    *,
    flow,
    stream,
    operation_type: str = 'daecore.cli.memory.reclassify.apply',
    fence=None,
) -> ClassifierTransitionStatus:
    """Execute one already-owed transition under its recovery fence.

    The memory owner controls the global scope, lock, backup, cutover, and
    recovery evidence. A containing update can supply its active fence; the
    same owned work then returns without reopening that caller's transaction.
    """
    from daecore.daemon.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.held_lock import acquire_held_lock
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.operations.runtime import domain_operation_scope
    from daecore.storage.index.generations import (
        GenerationLeaseHeldError,
        generation_lease,
    )

    def _run(*, fence) -> ClassifierTransitionStatus:
        store = existing_transition_store(config)
        try:
            lock_path = resolve_memory_store_location(config).store_dir / 'reclassify.lock'
            flow.stage(
                'preflight',
                'Acquiring reclassification lock',
                detail=str(lock_path),
            )
            lock = acquire_held_lock(lock_path)
            if lock is None:
                term.step(
                    'fail',
                    'memory reclassification busy',
                    detail=str(lock_path),
                    stream=sys.stderr,
                )
                term.fix_hint('daecore memory reclassify', stream=sys.stderr)
                return ClassifierTransitionStatus.FAILED
            with lock:
                try:
                    with generation_lease(config.index_path):
                        return _execute_classifier_transition_locked(
                            config=config,
                            store=store,
                            expected_transition=transition,
                            flow=flow,
                            fence=fence,
                            stream=stream,
                        )
                except GenerationLeaseHeldError as exc:
                    term.step(
                        'fail',
                        'index generation busy',
                        detail=str(exc),
                        stream=sys.stderr,
                    )
                    term.fix_hint('daecore memory reclassify', stream=sys.stderr)
                    return ClassifierTransitionStatus.FAILED
        finally:
            if store is not None:
                store.close()

    if fence is not None:
        from daecore.operations.context import current_operation_context

        if current_operation_context() is not fence.operation_context or not fence.operation_context.offline_ready:
            raise RuntimeError('classifier transition requires its active containing fence')
        return _run(fence=fence)

    journal_id = transition.journal_id
    with domain_operation_scope(operation_type) as operation:
        fence = enter_offline_maintenance(
            config,
            operation_context=operation,
            operation_journal_kind='classifier-restamp-v1',
            operation_journal_id=journal_id,
        )
        with fence:
            try:
                result = _run(fence=fence)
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
                    fence.verify_current_and_reopen(evidence={
                        'schema_version': 1,
                        'operation_type': operation_type,
                        'journal_id': journal_id,
                        'outcome': 'restamp-publication-owed',
                        'error_type': type(exc).__name__,
                    })
                raise

            if result == ClassifierTransitionStatus.COMPLETED:
                evidence = {
                    'schema_version': 1,
                    'operation_type': operation_type,
                    'journal_id': journal_id,
                    'outcome': 'classifier-restamp-complete',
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
                    'return_code': int(result),
                })
            else:
                fence.verify_current_and_reopen(evidence={
                    'schema_version': 1,
                    'operation_type': operation_type,
                    'journal_id': journal_id,
                    'outcome': 'restamp-publication-owed',
                    'return_code': int(result),
                })
            return result


def _execute_classifier_transition_locked(
    *, config, store, expected_transition, flow, fence, stream,
) -> ClassifierTransitionStatus:
    """Re-stamp installation-wide memory and corpus through the classifier,
    then anchor the classifier
    version so `daecore update`'s reconcile registry can detect a future
    classifier swap (the self-reconciling reconcile registry).

    Classify-only backfill, now a full re-stamp: every in-scope record/chunk
    is re-classified, not just the restamp-pending ones, so a classifier or
    embedder update can be rolled onto memory the same way an embedder swap
    rolls onto the indexed corpus. The classifier is the sole source of
    routing facets; a record's declared types are preserved as
    ``declared_types`` provenance. Lifecycle state is untouched: tier mode,
    deadlines, and attention are orthogonal to semantic facets, which is what
    makes an explicit tier pin restamp-safe. ``refresh`` may classify corpus
    chunks while ingesting or rebuilding source data, but it never restamps
    durable owned-memory facets and is not the classifier-transition owner.
    This coordinator updates both durable facet populations without
    re-embedding either one.

    Every run re-stamps every generated-memory record and every enabled corpus
    workspace; ``workspace_id`` is provenance, not a caller-selected scope.
    The coordinator is single-writer and backup-first (the memory store; corpus facet
    columns are a plain idempotent UPDATE with no separate backup), and
    idempotent in effect. Preview is owned by the read-only entry path and
    never reaches this locked mutation coordinator.
    """
    from datetime import datetime

    from daecore import term
    from daecore.inference.roles import classifier as cc
    from daecore.memory.facet_restamp import (
        backup_store,
        needs_facet_restamp,
        restamp_records,
    )
    from daecore.paths import home
    from daecore.storage.index.generations import index_exists
    from daecore.testing.crashpoints import crashpoint

    cutover_started = False

    # Planning happens before the maintenance fence and the single-writer
    # lock. Another process can finish that exact obligation while this caller
    # is waiting, or a new write can change the owed scope. Re-read at the
    # mutation boundary: an already-completed retry is a cheap success, while a
    # different obligation must be planned again under its own journal id.
    current_transition = owed_classifier_transition(config)
    if current_transition is None:
        flow.stage(
            'verify',
            'Revalidating classifier obligation',
            detail='the requested transition already converged',
        )
        flow.finish(
            'complete',
            detail='classifier state became current before cutover; nothing changed',
        )
        return ClassifierTransitionStatus.COMPLETED
    if current_transition != expected_transition:
        detail = (
            'classifier state changed before cutover; no data changed; '
            f'expected {expected_transition.journal_id}, '
            f'current {current_transition.journal_id}'
        )
        term.step(
            'fail',
            'classifier obligation changed',
            detail=detail,
            stream=sys.stderr,
        )
        term.fix_hint(_reclassify_retry_command(), stream=sys.stderr)
        flow.finish('failed', detail=detail)
        return ClassifierTransitionStatus.FAILED

    def begin_authoritative_restamp() -> None:
        nonlocal cutover_started
        if cutover_started:
            return
        from daecore.daemon.maintenance.records import MaintenancePhase

        if fence.manifest.phase is MaintenancePhase.FENCED:
            fence.mark_cutover()
        elif fence.manifest.phase is not MaintenancePhase.CUTOVER:
            raise RuntimeError(
                "classifier transition recovery is not at the cutover boundary"
            )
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
    records = store.list_records(include_inactive=True) if store is not None else []

    # Store-owned memory is installation-global. Reclassification must never
    # interpret provenance workspace_id as a membership boundary.
    memory_records = list(records)
    corpus_rows, corpus_out_of_scope = _corpus_reclassify_scope(config)

    flow.stage(
        'resolved',
        'Resolving reclassification scope',
        detail=(
            f'{len(memory_records)} global memory record(s); '
            f'{len(corpus_rows)} corpus row(s)'
        ),
    )
    term.step('info', 'store', detail=str(store.memory_dir) if store is not None else 'not provisioned', stream=stream)
    stale = sum(1 for r in memory_records if needs_facet_restamp(r))
    term.step(
        'info', 'memory',
        detail=(
            f'{len(memory_records)} installation-global record(s), '
            f'{stale} restamp-pending'
        ),
        stream=stream,
    )
    term.step(
        'info', 'corpus scope',
        detail=(
            f'{len(corpus_rows)} row(s) in scope' if index_exists(config.index_path)
            else 'no index yet -- corpus skipped, run `daecore refresh` first'
        ),
        stream=stream,
    )
    if corpus_out_of_scope:
        term.step(
            'info', 'disabled corpus excluded',
            detail=f'{corpus_out_of_scope} row(s) belong to disabled workspaces',
            stream=stream,
        )

    if not memory_records and not corpus_rows:
        # Vacuously current: an empty store+corpus trivially matches any
        # classifier version. Anchor now so the reconcile registry does not
        # re-plan the transition forever on an empty/new project.
        try:
            begin_authoritative_restamp()
            flow.stage(
                'apply',
                'Anchoring empty classifier state',
                detail='vacuously current store and corpus',
            )
            _anchor_classifier_version(config, store)
        except KeyboardInterrupt:
            return _report_reclassify_interrupted(
                flow=flow,
                detail=(
                    'empty-state classifier anchor update interrupted; '
                    'classifier anchors may be split; safe to re-run '
                    '`daecore memory reclassify`'
                ),
            )
        except OSError as exc:
            return _render_reclassify_anchor_io_failure(
                exc,
                backup_note='backup skipped because no memory records were in scope',
                empty_state=True,
            )
        flow.stage(
            'verify',
            'Verifying classifier anchors',
            detail='nothing in scope',
        )
        flow.finish('complete', detail='nothing to reclassify')
        return ClassifierTransitionStatus.COMPLETED

    workspace_configs = None
    if corpus_rows:
        flow.stage(
            'preflight',
            'Resolving per-workspace classification policies',
            detail='reusing each in-scope corpus workspace ingest contract',
        )
        try:
            workspace_configs = _resolve_corpus_reclassify_configs(config, corpus_rows)
        except (OSError, ValueError) as exc:
            term.step(
                'fail',
                'corpus workspace policy resolution failed',
                detail=(
                    f'{exc}; no facet stamps changed; malformed records '
                    'discovered during scope validation remain held'
                ),
                stream=sys.stderr,
            )
            term.fix_hint('daecore refresh --all', stream=sys.stderr)
            return ClassifierTransitionStatus.FAILED

    flow.stage(
        'preflight',
        'Loading classifier',
        detail='classify-only; embeddings unchanged',
    )
    try:
        with term.task('Loading classifier', stream=stream) as t:
            classifier = cc.load_default()
            if classifier is None:
                t.stop('fail', detail='unavailable')
                term.fix_hint('daecore models prepare', stream=stream)
                flow.finish(
                    'failed',
                    detail=(
                        'classifier unavailable; no facet stamps changed; '
                        'malformed records discovered during scope validation '
                        'remain held'
                    ),
                )
                return ClassifierTransitionStatus.FAILED
            t.stop(detail=getattr(classifier, 'version', None) or 'ready')
    except KeyboardInterrupt:
        return _report_reclassify_interrupted(
            flow=flow,
            detail=(
                'classifier load interrupted; no backup created and no facet '
                'stamps changed; malformed records discovered during scope '
                'validation remain held'
            ),
        )

    stamp = datetime.now(tz=UTC).strftime('%Y%m%dT%H%M%SZ')
    backup_dir = home() / 'backups' / f'reclassify-{stamp}'
    if memory_records:
        flow.stage(
            'apply',
            'Creating rollback backup',
            detail=str(backup_dir),
        )
        try:
            with term.task('Backing up store', stream=stream) as t:
                backup_store(store, backup_dir)
                t.stop(detail=str(backup_dir))
        except KeyboardInterrupt:
            return _report_reclassify_interrupted(
                flow=flow,
                detail=(
                    f'backup creation interrupted at {backup_dir}; '
                    'no facet stamps changed; malformed records discovered '
                    'during scope validation remain held; unfinished backup '
                    'files are scheduled for cleanup'
                ),
            )
        except OSError as exc:
            term.step(
                'fail',
                'backup creation failed',
                detail=(
                    f'{exc}; no facet stamps changed; malformed records '
                    'discovered during scope validation remain held; unfinished '
                    'backup files are scheduled for cleanup'
                ),
                stream=sys.stderr,
            )
            term.fix_hint(
                _reclassify_retry_command(),
                stream=sys.stderr,
            )
            return ClassifierTransitionStatus.FAILED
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
            stream=stream,
        )
    backup_summary = (
        str(backup_dir)
        if memory_records
        else 'skipped — no installation-global memory records'
    )

    # The ONLY writes to this stream between open and close are
    # bar.update()/bar.set_note() -- a raw print here would inject a newline
    # mid-bar, freezing the in-place redraw and leaving a duplicate bar-shaped
    # line behind once the animation thread resumes.
    flow.stage(
        'apply',
        'Re-stamping memory and corpus facets',
        detail=f'{len(memory_records) + len(corpus_rows)} item(s)',
    )
    restamped = 0
    try:
        begin_authoritative_restamp()
        if memory_records:
            with term.Progress(
                'Reclassifying memory', len(memory_records),
                stream=stream,
            ) as bar:
                # Batched: one classifier pass over all contents + one store write,
                # not a per-record classify()+full-store-rewrite (the O(N^2) path).
                restamped = restamp_records(
                    store, memory_records, classifier=classifier, on_progress=bar.update,
                )
            crashpoint('classifier-memory-restamped')
        if corpus_rows:
            with term.Progress(
                'Reclassifying corpus', len(corpus_rows),
                stream=stream,
            ) as bar:
                _restamp_corpus_chunks(
                    config,
                    corpus_rows,
                    classifier=classifier,
                    on_progress=bar.update,
                    workspace_configs=workspace_configs,
                )
            crashpoint('classifier-corpus-restamped')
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
            detail=state_note,
        )

    flow.stage(
        'verify',
        'Publishing classifier anchors',
        detail='store and corpus convergence',
    )
    try:
        _anchor_classifier_version(config, store)
    except KeyboardInterrupt:
        backup_note = (
            f'backup retained at {backup_dir}'
            if memory_records
            else 'backup skipped because no memory records were in scope'
        )
        return _report_reclassify_interrupted(
            flow=flow,
            detail=(
                'data reclassification committed, but classifier anchor '
                'publication interrupted; the anchors may be split and '
                f'are still owed; {backup_note}; '
                'safe to re-run `daecore memory reclassify`'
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
    flow.finish('complete', detail=detail)
    return ClassifierTransitionStatus.COMPLETED


class RecoveryFlow:
    """Silent flow adapter for the package-owned recovery coordinator."""

    def stage(self, *_args, **_kwargs) -> None:
        return None

    def finish(self, *_args, **_kwargs) -> None:
        return None


def recover_classifier_transition(config, journal_id: str, *, fence) -> None:
    """Finish the exact classifier obligation named by an adopted journal."""
    import io

    transition = owed_classifier_transition(config)
    if transition is None:
        return
    if transition.journal_id != journal_id:
        raise RuntimeError(
            "classifier recovery journal does not match the current obligation"
        )
    status = execute_classifier_transition(
        config, transition, flow=RecoveryFlow(), fence=fence, stream=io.StringIO(),
    )
    if status is not ClassifierTransitionStatus.COMPLETED:
        raise RuntimeError("classifier recovery did not complete")
    if owed_classifier_transition(config) is not None:
        raise RuntimeError("classifier recovery left an outstanding obligation")


__all__ = [
    'ClassifierTransitionPlan',
    'ClassifierTransitionStatus',
    'RecoveryFlow',
    'classifier_transition_payload',
    'execute_classifier_transition',
    'existing_transition_store',
    'owed_classifier_transition',
    'preview_classifier_transition',
    'recover_classifier_transition',
]
