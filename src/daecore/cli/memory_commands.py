"""Generated-memory CLI commands."""
from __future__ import annotations

import json
import sys
import textwrap
import uuid
from datetime import UTC
from pathlib import Path

from daecore import envconf, term
from daecore.cli import data, exit_codes, machine
from daecore.cli.common import _load_config
from daecore.cli.retrieval_commands import _query_variant_pairs


def cmd_maintain(args):
    """Agent-facing maintenance report with safe generated artifacts."""
    from daecore.agentic import (
        maintenance_report,
        render_maintenance_markdown,
        write_safe_artifacts,
    )

    config = _load_config(args)
    report = maintenance_report(
        config,
        query_limit=args.query_limit,
        candidate_stale_days=args.candidate_stale_days,
        candidate_min_keep_confidence=args.candidate_min_keep_confidence,
        candidate_hygiene_limit=args.candidate_hygiene_limit,
    )
    artifact_result = None
    if args.apply_safe:
        from daecore.daemon.filelock import acquire_held_lock

        lock_path = config.repo_root / '.daecore' / 'maintenance' / 'apply.lock'
        lock = acquire_held_lock(lock_path)
        if lock is None:
            term.step(
                'fail', 'maintenance artifact writer busy',
                detail=str(lock_path), stream=sys.stderr,
            )
            term.fix_hint(
                'daecore memory maintain --apply-safe', stream=sys.stderr,
            )
            return exit_codes.FAILED
        try:
            with lock:
                artifact_result = write_safe_artifacts(
                    config,
                    report,
                    candidate_limit=args.candidate_limit,
                )
        except KeyboardInterrupt:
            term.aborted(
                'derived artifact outcome is unknown; inspect maintenance '
                'artifacts before retry',
                stream=sys.stderr,
            )
            return exit_codes.INTERRUPTED
        except OSError as exc:
            term.step(
                'fail',
                'maintenance artifact write failed',
                detail=f'{exc}; artifact outcome may be partial',
                stream=sys.stderr,
            )
            term.fix_hint(
                'daecore memory maintain --apply-safe', stream=sys.stderr,
            )
            return exit_codes.FAILED
    clean_report = {k: v for k, v in report.items() if not k.startswith('_')}
    if artifact_result is not None:
        clean_report['safe_artifacts'] = artifact_result
    if args.format == 'json':
        data.emit_json(clean_report)
    else:
        lines = [render_maintenance_markdown(report)]
        if artifact_result is not None:
            lines.append("## Safe artifacts")
            for path in artifact_result['written']:
                lines.append(f"- {path}")
        data.emit('\n'.join(lines))
    has_error = any(i.get('severity') == 'error' for i in report.get('issues', []))
    return exit_codes.FAILED if has_error and args.fail_on_error else exit_codes.OK


def _memory_store(args, config=None):
    from daecore.memory import MemoryStore

    return MemoryStore(config if config is not None else _load_config(args))


def _record_json(record) -> dict:
    return record.to_dict()


def _render_atomic_write_interrupt(
    exc: data.AtomicWriteInterrupted,
    path: Path,
    *,
    noun: str,
) -> int:
    cleanup = (
        'temporary output removed'
        if exc.cleanup_complete
        else 'temporary output may remain'
    )
    if exc.publication_state == 'not_published':
        term.aborted(
            f'prior output preserved at {path}; {cleanup}',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    if exc.publication_state == 'published':
        detail = f'{noun} published before interruption; {cleanup}'
    else:
        detail = f'publication state unknown for {path}; {cleanup}'
    term.aborted(detail, stream=sys.stderr)
    term.fix_hint(f'inspect {path} before retrying', stream=sys.stderr)
    return exit_codes.INTERRUPTED


def _write_explicit_output(path: Path, text: str, *, verb: str) -> int:
    """Write one caller-selected output without exposing a torn destination."""
    try:
        data.write_text_atomic(path, text)
    except data.AtomicWriteInterrupted as exc:
        return _render_atomic_write_interrupt(exc, path, noun='output')
    except KeyboardInterrupt:
        term.aborted(
            f'output write interrupted at {path}; publication state unknown',
            stream=sys.stderr,
        )
        term.fix_hint(f'inspect {path} before retrying', stream=sys.stderr)
        return exit_codes.INTERRUPTED
    except data.AtomicPublishBusyError as exc:
        term.step(
            'fail', 'output publication busy', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint(f'daecore memory {verb} --help', stream=sys.stderr)
        return exit_codes.FAILED
    except data.AtomicPublishCleanupError as exc:
        term.step(
            'fail', 'output published but temporary-file cleanup failed',
            detail=str(exc), stream=sys.stderr,
        )
        term.fix_hint(f'inspect {path} before retrying', stream=sys.stderr)
        return exit_codes.FAILED
    except data.DirectorySyncError as exc:
        term.step(
            'fail', 'output published but directory sync failed', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint(f'inspect {path} before retrying', stream=sys.stderr)
        return exit_codes.FAILED
    except OSError as exc:
        term.step(
            'fail', 'output could not be written', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint(f'daecore memory {verb} --help', stream=sys.stderr)
        return exit_codes.FAILED
    term.header(f'daecore memory {verb}', stream=sys.stdout)
    term.summary(f'wrote {path}', stream=sys.stdout)
    return exit_codes.OK


def _load_golden_cases(path: Path, loader) -> tuple[list[dict] | None, int]:
    try:
        return loader(path), exit_codes.OK
    except (OSError, ValueError) as exc:
        term.step(
            'fail', 'memory golden set missing or invalid', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore memory bootstrap-golden', stream=sys.stderr)
        return None, exit_codes.FAILED


def _load_context_bundle(path: Path) -> tuple[object | None, int]:
    try:
        return json.loads(path.read_text(encoding='utf-8')), exit_codes.OK
    except (OSError, ValueError) as exc:
        term.step(
            'fail', 'context bundle missing or invalid', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore memory capture-context', stream=sys.stderr)
        return None, exit_codes.FAILED


def _render_store_busy(exc: BaseException, retry_command: str) -> int:
    term.step('fail', 'memory store busy', detail=str(exc), stream=sys.stderr)
    term.fix_hint(retry_command, stream=sys.stderr)
    return exit_codes.FAILED


def _render_store_io_failure(exc: OSError, retry_command: str) -> int:
    term.step(
        'fail',
        'memory store I/O failed',
        detail=f'{exc}; write outcome may be partial',
        stream=sys.stderr,
    )
    term.fix_hint(retry_command, stream=sys.stderr)
    return exit_codes.FAILED


def _render_write_refused(exc: ValueError, retry_command: str) -> int:
    """Render a declared write-policy refusal (e.g. the content ceiling).

    A refusal is an expected outcome, so it must not reach the dispatch
    boundary's crash frame, which is reserved for defects.
    """
    term.step(
        'fail',
        'memory write refused',
        detail=f'{exc}; nothing was written',
        stream=sys.stderr,
    )
    term.fix_hint(retry_command, stream=sys.stderr)
    return exit_codes.FAILED


def _render_store_preview_io_failure(exc: OSError, retry_command: str) -> int:
    term.step(
        'fail',
        'memory preview I/O failed',
        detail=f'{exc}; preview requested no state changes',
        stream=sys.stderr,
    )
    term.fix_hint(retry_command, stream=sys.stderr)
    return exit_codes.FAILED


def cmd_remember(args):
    """Write or reinforce a generated Daecore memory record."""
    from daecore.memory import MemoryStoreLockTimeout, MemoryTier

    try:
        store = _memory_store(args)
        record = store.remember(
            args.content,
            tier=MemoryTier(args.tier),
            producer_kind='agent_write',
            producer_id=args.source,
        )
    except KeyboardInterrupt:
        term.aborted(
            'write outcome is unknown; inspect memory search before retry',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(exc, 'daecore remember <content>')
    except ValueError as exc:
        return _render_write_refused(exc, 'daecore remember <content>')
    except OSError as exc:
        return _render_store_io_failure(exc, 'daecore remember <content>')
    if args.format == 'json':
        data.emit_json(_record_json(record))
    else:
        term.header('daecore remember', stream=sys.stdout)
        term.summary(
            f"remembered {record.id} [{record.tier.value}] strength={record.strength:.3f}",
            stream=sys.stdout,
        )
    return exit_codes.OK


def _corpus_reclassify_scope(
    config, *, all_ws: bool, workspace_id: str | None,
) -> tuple[list[dict], int]:
    """Corpus chunk rows in scope for `reclassify`, reconstructed into the
    ingest-time chunk-dict shape `_classify_and_stamp_facets` expects (id +
    source + source_path + section_path + content + metadata + workspace_id).
    A bare run is the cwd-resolved corpus workspace; `--all` is every corpus
    workspace, including legacy NULL-`workspace_id` rows. Generated memory is
    installation-global and is therefore not narrowed by this helper.

    Fail-soft: no index yet, an uninitialized index file, or any read error
    reads as zero rows -- reclassify must stay usable for a memory-only
    workspace that has never run `daecore refresh`.
    """
    from daecore import storage
    from daecore.storage.index_generations import index_exists

    if not index_exists(config.index_path):
        return [], 0
    conn = storage.open_db(config.index_path)
    try:
        try:
            if all_ws:
                rows = conn.execute(
                    "SELECT id, source, source_path, section_path, content, "
                    "metadata, workspace_id FROM chunks WHERE memory_id IS NULL"
                ).fetchall()
                out_of_scope = 0
            else:
                rows = conn.execute(
                    "SELECT id, source, source_path, section_path, content, "
                    "metadata, workspace_id FROM chunks "
                    "WHERE memory_id IS NULL AND workspace_id = ?",
                    (workspace_id,),
                ).fetchall()
                total = conn.execute(
                    "SELECT COUNT(*) AS n FROM chunks WHERE memory_id IS NULL"
                ).fetchone()
                out_of_scope = (total['n'] if total else 0) - len(rows)
        except Exception:
            return [], 0
    finally:
        conn.close()

    chunks: list[dict] = []
    for r in rows:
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
    """Re-run the classifier over `corpus_rows` (see `_corpus_reclassify_scope`)
    and write the resolved facets back via
    `storage.update_chunk_classifier_stamp` --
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

    conn = storage.open_db(config.index_path)
    try:
        facet_cache = _read_existing_facets(conn)
        by_workspace: dict[str | None, list[dict]] = {}
        for row in corpus_rows:
            by_workspace.setdefault(row.get('workspace_id'), []).append(row)

        now_epoch = int(time.time())
        done = 0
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
            _classify_and_stamp_facets(
                classification_config, group, classifier=classifier,
                facet_cache=facet_cache, workspace_id=ws_id,
            )
            for row in group:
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
                )
                done += 1
                if on_progress is not None:
                    on_progress(done)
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
    from daecore.inference import comprehension_classifier as cc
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
        'data reclassification completed (empty populations)'
        if empty_state
        else 'data reclassification completed'
    )
    term.step(
        'fail',
        'classifier anchor update failed',
        detail=(
            f'{exc}; {data_note}; classifier anchors may be split; {backup_note}'
        ),
        stream=sys.stderr,
    )
    term.fix_hint(
        _reclassify_retry_command(all_workspaces=True),
        stream=sys.stderr,
    )
    return exit_codes.FAILED


def cmd_reclassify(args, *, config_override=None, flow=None) -> int:
    """Serialize reclassification across memory records, corpus facets, and backup."""
    from daecore.daemon.filelock import acquire_held_lock

    all_ws = getattr(args, 'all_workspaces', False)
    dry_run = bool(getattr(args, 'dry_run', False))

    def _run(flow=None, *, finish_flow: bool = True, fence=None) -> int:
        config = config_override if config_override is not None else _load_config(args)
        store = _memory_store(args, config)
        lock_path = store.memory_dir / 'reclassify.lock'
        if flow is not None:
            flow.stage(
                'preflight',
                'Acquire reclassification lock',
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
            return _cmd_reclassify_locked(
                args,
                config_override=config,
                store_override=store,
                flow=flow,
                finish_flow=finish_flow,
                fence=fence,
            )

    if dry_run:
        return _run()
    config = config_override if config_override is not None else _load_config(args)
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
                    # work, not an unknown store state: the restamp is
                    # idempotent per record, so a partially restamped store is
                    # a valid current state and a rerun completes it. Reopen
                    # under that identity instead of arming recovery and
                    # fencing the whole installation behind exit 1.
                    fence.verify_current_and_reopen(evidence={
                        'schema_version': 1,
                        'operation_type': operation_type,
                        'journal_id': journal_id,
                        'outcome': 'partial-restamp',
                        'return_code': rc,
                    })
                return rc

    try:
        if flow is not None:
            return _run_fenced(flow, finish_flow=False)
        with term.lifecycle('daecore memory reclassify', stream=sys.stdout) as flow:
            flow.stage(
                'resolved',
                'Resolve reclassification request',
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
    finish_flow: bool = True, fence=None,
) -> int:
    """Re-stamp memory records AND corpus chunks in scope through the
    comprehension classifier, then (on an `--all` run) anchor the classifier
    version so `daecore update`'s reconcile registry can detect a future
    classifier swap (the self-reconciling reconcile registry).

    Classify-only backfill, now a full re-stamp: every in-scope record/chunk
    is re-classified, not just the restamp-pending ones, so a classifier or
    embedder update can be rolled onto memory the same way an embedder swap
    rolls onto the indexed corpus. The classifier is the sole source of
    routing facets; a record's declared types are preserved as
    ``declared_types`` provenance, and tier/decay are recomputed from the new
    posteriors. ``refresh`` re-projects memory AND corpus but never
    re-classifies either, so this is the dedicated path for both populations
    -- and, unlike ``refresh``, it never re-embeds (facet columns only).

    Every run re-stamps every generated-memory record because that store is an
    installation-global layer; ``workspace_id`` is provenance, not membership.
    Corpus remains workspace-isolated: a bare run re-stamps the current
    cwd-resolved corpus workspace, while ``--all`` / ``--global`` widens only
    the corpus side to every workspace, including unattributed rows. The
    command is single-writer, backup-first (the memory store; corpus facet
    columns are a plain idempotent UPDATE with no separate backup), and
    idempotent in effect. ``--dry-run`` reports both populations and exits
    without mutating anything.
    """
    import time
    from datetime import datetime

    from daecore import term
    from daecore.inference import comprehension_classifier as cc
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
    config = config_override if config_override is not None else _load_config(args)
    store = store_override if store_override is not None else _memory_store(args, config)
    records = store.list_records(include_inactive=True)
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

    # Store-owned memory is installation-global. Reclassification must never
    # interpret provenance workspace_id as a membership boundary, or a bare
    # classifier promotion would silently strand foreign/unattributed records
    # on the old artifact. `--all` widens only the corpus side below.
    memory_records = list(records)
    if all_ws:
        scope_label = 'global memory; all corpus workspaces'
        scope_workspace_id = None
    else:
        from daecore.cli.retrieval_commands import _refresh_workspace_root
        from daecore.workspace.identity import identify_workspace
        ident = identify_workspace(_refresh_workspace_root(args))
        scope_label = f'global memory; corpus {ident.display_name}'
        scope_workspace_id = ident.workspace_id

    corpus_rows, corpus_out_of_scope = _corpus_reclassify_scope(
        config, all_ws=all_ws, workspace_id=scope_workspace_id,
    )

    if flow is not None:
        flow.stage(
            'resolved',
            'Resolve reclassification scope',
            detail=(
                f'{len(memory_records)} global memory record(s); '
                f'{len(corpus_rows)} corpus chunk(s)'
            ),
        )
    else:
        term.header('daecore memory reclassify', scope_label, stream=sys.stdout)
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
            f'{len(corpus_rows)} chunk(s) in scope' if index_exists(config.index_path)
            else 'no index yet -- corpus skipped, run `daecore refresh` first'
        ),
        stream=sys.stdout,
    )
    if corpus_out_of_scope:
        term.step(
            'info', 'corpus out of scope',
            detail=f'{corpus_out_of_scope} chunk(s) in other workspaces '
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
                        'Anchor empty classifier state',
                        detail='vacuously current store and corpus',
                    )
                _anchor_classifier_version(config, store)
            except KeyboardInterrupt:
                term.aborted(
                    'empty-state classifier anchor update interrupted; '
                    'classifier anchors may be split; safe to re-run '
                    '`daecore memory reclassify --all`',
                    stream=sys.stderr,
                )
                return exit_codes.INTERRUPTED
            except OSError as exc:
                return _render_reclassify_anchor_io_failure(
                    exc,
                    backup_note='backup skipped because no memory records were in scope',
                    empty_state=True,
                )
        if flow is not None:
            flow.stage('verify', 'Verify classifier anchors', detail='nothing in scope')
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
            f'{len(memory_records)} record(s) and {len(corpus_rows)} corpus chunk(s) would be '
            f're-stamped ({stale} restamp-pending) -- dry-run, nothing mutated',
            ok=True, stream=sys.stdout,
        )
        return exit_codes.OK

    workspace_configs = None
    if all_ws and corpus_rows:
        if flow is not None:
            flow.stage(
                'preflight',
                'Resolve per-workspace classification policies',
                detail='reuse each corpus workspace ingest contract',
            )
        try:
            workspace_configs = _resolve_corpus_reclassify_configs(config, corpus_rows)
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
            'Load comprehension classifier',
            detail='classify-only; embeddings unchanged',
        )
    try:
        with term.task('load classifier', stream=sys.stdout) as t:
            classifier = cc.load_default()
            if classifier is None:
                t.stop('fail', detail='unavailable')
                term.step(
                    'info', 'classifier override',
                    detail='set DAECORE_COMPREHENSION_CLASSIFIER_DIR',
                    stream=sys.stdout,
                )
                term.fix_hint('daecore runtime warm', stream=sys.stdout)
                if flow is not None and finish_flow:
                    flow.finish('failed', detail='classifier unavailable; nothing changed')
                else:
                    term.summary(
                        'comprehension classifier unavailable -- no records changed',
                        ok=False, stream=sys.stdout,
                    )
                return exit_codes.FAILED
            t.stop(detail=getattr(classifier, 'version', None) or 'ready')
    except KeyboardInterrupt:
        term.aborted(
            'classifier load interrupted; no backup created and no records changed',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED

    stamp = datetime.now(tz=UTC).strftime('%Y%m%dT%H%M%SZ')
    backup_dir = home() / 'backups' / f'reclassify-{stamp}'
    if memory_records:
        if flow is not None:
            flow.stage(
                'apply',
                'Create rollback backup',
                detail=str(backup_dir),
            )
        try:
            with term.task('backup store', stream=sys.stdout) as t:
                backup_store(store, backup_dir)
                t.stop(detail=str(backup_dir))
        except KeyboardInterrupt:
            term.aborted(
                f'backup creation interrupted at {backup_dir}; '
                'no reclassification started; inspect partial backup before retry',
                stream=sys.stderr,
            )
            return exit_codes.INTERRUPTED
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
        term.step('skip', 'backup store', detail='no memory records in scope', stream=sys.stdout)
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
            'Re-stamp memory and corpus facets',
            detail=f'{len(memory_records) + len(corpus_rows)} item(s)',
        )
    try:
        begin_authoritative_restamp()
        if memory_records:
            with term.Progress('reclassify', len(memory_records)) as bar:
                # Batched: one classifier pass over all contents + one store write,
                # not a per-record classify()+full-store-rewrite (the O(N^2) path).
                restamp_records(
                    store, memory_records, classifier=classifier, on_progress=bar.update,
                )
        if corpus_rows:
            with term.Progress('reclassify (corpus)', len(corpus_rows)) as bar:
                _restamp_corpus_chunks(
                    config,
                    corpus_rows,
                    classifier=classifier,
                    on_progress=bar.update,
                    workspace_configs=workspace_configs,
                )
    except KeyboardInterrupt:
        state_note = (
            f'backup retained at {backup_dir}; safe to re-run'
            if memory_records
            else 'corpus transaction rolls back; safe to re-run'
        )
        term.aborted(state_note, stream=sys.stderr)
        return exit_codes.INTERRUPTED
    elapsed = time.perf_counter() - t0

    if all_ws:
        if flow is not None:
            flow.stage(
                'verify',
                'Publish classifier anchors',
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
            term.aborted(
                'data reclassification completed, but classifier anchor update '
                f'interrupted; classifier anchors may be split; {backup_note}; '
                'safe to re-run `daecore memory reclassify --all`',
                stream=sys.stderr,
            )
            return exit_codes.INTERRUPTED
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

    detail = (
        f'reclassified {len(memory_records)} record(s), {len(corpus_rows)} corpus chunk(s); '
        f'backup: {backup_summary}'
    )
    if flow is not None:
        if not all_ws:
            flow.stage(
                'verify',
                'Verify reclassification receipt',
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


def cmd_memory_search(args):
    """Search generated Daecore memory records."""
    from daecore.memory import MemoryTier, search_memory

    store = _memory_store(args)
    tier = MemoryTier(args.tier) if args.tier else None
    hits = search_memory(
        store,
        args.query,
        tier=tier,
        limit=args.limit,
        include_dormant=bool(getattr(args, 'include_dormant', False)),
    )
    if args.format == 'json':
        data.emit_json([
            {
                'id': hit.record.id,
                'score': hit.score,
                'reasons': hit.reasons,
                'record': hit.record.to_dict(),
            }
            for hit in hits
        ])
    elif not hits:
        term.step('info', 'no generated memory matched', stream=sys.stdout)
        term.summary('no matching memories found', stream=sys.stdout)
    else:
        lines: list[str] = []
        for hit in hits:
            lines.extend([
                f"[{hit.score:.3f}] {hit.record.id} "
                f"({hit.record.tier.value}, {hit.record.attention.value})",
                f"  {hit.record.content}",
                f"  reasons: {', '.join(hit.reasons)}",
            ])
        data.emit('\n'.join(lines))
    return exit_codes.OK


def cmd_brief(args):
    """Build a read-only agent-facing memory brief."""
    from daecore.memory import MemoryStoreLockTimeout, search_memory

    try:
        store = _memory_store(args)
        hits = search_memory(
            store,
            args.query,
            limit=args.limit,
            include_dormant=bool(getattr(args, 'include_dormant', False)),
        )
    except MemoryStoreLockTimeout as exc:
        term.step('fail', 'memory store busy', detail=str(exc), stream=sys.stderr)
        term.fix_hint(f'daecore brief {args.query}', stream=sys.stderr)
        return exit_codes.FAILED
    except KeyboardInterrupt:
        term.aborted('brief interrupted before rendering', stream=sys.stderr)
        return exit_codes.INTERRUPTED
    except OSError as exc:
        # brief is read-only: an I/O failure here never leaves partial writes.
        term.step(
            'fail',
            'memory store I/O failed',
            detail=f'{exc}; brief is read-only — no state changed',
            stream=sys.stderr,
        )
        term.fix_hint(f'daecore brief {args.query}', stream=sys.stderr)
        return exit_codes.FAILED
    if args.format == 'json':
        data.emit_json([
            {
                'id': hit.record.id,
                'score': hit.score,
                'reasons': hit.reasons,
                'record': hit.record.to_dict(),
            }
            for hit in hits
        ])
    else:
        lines = [f"# Daecore memory brief: {args.query}", ""]
        if not hits:
            lines.append('No generated memory matched.')
        for hit in hits:
            lines.extend([
                f"## {hit.record.id}",
                f"- tier: `{hit.record.tier.value}`",
                f"- score: `{hit.score:.3f}`",
                f"- strength: `{hit.record.strength:.3f}`",
                f"- reasons: `{', '.join(hit.reasons)}`",
                "",
                hit.record.content,
                "",
            ])
        data.emit('\n'.join(lines))
    return exit_codes.OK


def cmd_memory_activate(args):
    """Reinforce or weaken one generated memory record."""
    from daecore.memory import MemoryEventType, MemoryStoreLockTimeout

    try:
        record = _memory_store(args).activate(
            args.id,
            MemoryEventType(args.event),
            reason=args.reason,
            coactivated_ids=args.coactivate or [],
            operator_attributed=True,
        )
    except KeyError:
        term.step(
            'fail', 'memory record not found', detail=args.id, stream=sys.stderr,
        )
        term.fix_hint('daecore memory search <query>', stream=sys.stderr)
        term.step(
            'info', 'create a record', detail='daecore remember <content>',
            stream=sys.stderr,
        )
        return exit_codes.FAILED
    except KeyboardInterrupt:
        term.aborted(
            'completed activation may remain; inspect the record before retry',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(exc, f'daecore memory activate {args.id}')
    except OSError as exc:
        return _render_store_io_failure(
            exc, f'daecore memory activate {args.id}',
        )
    data.emit_json(record.to_dict())
    return exit_codes.OK


def cmd_memory_decay(args):
    """Apply or preview adaptive memory decay."""
    from daecore.memory import MemoryStoreLockTimeout, apply_decay

    try:
        report = apply_decay(_memory_store(args), apply=args.apply)
    except KeyboardInterrupt:
        term.aborted(
            'completed attention changes may remain; preview decay before retry',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(exc, 'daecore memory decay --apply')
    except OSError as exc:
        if args.apply:
            return _render_store_io_failure(exc, 'daecore memory decay --apply')
        return _render_store_preview_io_failure(exc, 'daecore memory decay')
    data.emit_json(report)
    return exit_codes.OK


def cmd_memory_synthesize(args):
    """Create coactivation synthesis candidates from repeated memory use."""
    from daecore.memory import MemoryStoreLockTimeout, synthesize_coactivations

    try:
        records = synthesize_coactivations(
            _memory_store(args),
            threshold=args.threshold,
            apply=args.apply,
        )
    except KeyboardInterrupt:
        term.aborted(
            'completed synthesis candidate may remain; preview synthesis before retry',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(exc, 'daecore memory synthesize --apply')
    except OSError as exc:
        if args.apply:
            return _render_store_io_failure(
                exc, 'daecore memory synthesize --apply',
            )
        return _render_store_preview_io_failure(
            exc, f'daecore memory synthesize --threshold {args.threshold}',
        )
    payload = [
        r.to_dict() if hasattr(r, 'to_dict') else r
        for r in records
    ]
    data.emit_json(payload)
    return exit_codes.OK


def cmd_memory_budget(args):
    """Report generated-memory working caps, bytes, and dormancy candidates."""
    from daecore.memory import memory_budget_report

    report = memory_budget_report(_memory_store(args))
    if args.format == 'json':
        data.emit_json(report)
        return exit_codes.OK
    lines = [
        '# Memory budget',
        f"- total_records: {report['total_records']}",
        f"- working_records: {report['working_records']}",
        f"- total_edges: {report['total_edges']}",
        f"- total_bytes: {report['total_bytes']}",
    ]
    for tier, detail in report['tiers'].items():
        lines.append(
            f"- {tier}: working={detail['working_count']}/{detail['working_cap']} "
            f"over={detail['over_working_cap']} "
            f"(evictable={detail['evictable_over_working_cap']} "
            f"protected={detail['protected_over_working_cap']}) "
            f"bytes={detail['bytes']}"
        )
    data.emit('\n'.join(lines))
    return exit_codes.OK


def cmd_memory_graph(args):
    """Report durable generated-memory coactivation edges and clusters."""
    from daecore.memory import memory_graph_report

    report = memory_graph_report(_memory_store(args))
    if args.format == 'json':
        data.emit_json(report)
        return exit_codes.OK
    lines = ['# Memory graph', f"- edge_count: {report['edge_count']}"]
    if not report['clusters']:
        lines.append('- No coactivation clusters found.')
    for cluster in report['clusters']:
        lines.append(
            f"- cluster size={cluster['size']} records={', '.join(cluster['record_ids'])}"
        )
    data.emit('\n'.join(lines))
    return exit_codes.OK


def cmd_memory_map(args):
    """Report a generated-memory inventory, or list records matching filters.

    No filters/flags renders the current coordinate dashboard; any of
    --type/--tier/--attention/--workspace/--flagged/--all switches to a
    filtered record listing. Does not duplicate `memory budget` (size/cap),
    `memory graph` (coactivation), or `report stats` (index health) — see
    daecore.memory.inventory's module docstring.
    """
    from daecore.memory.inventory import filter_memory_records, memory_inventory_report
    from daecore.observability.query_log import summarize_retrieval_activity

    config = _load_config(args)
    store = _memory_store(args)
    filters_requested = bool(
        args.type or args.tier or args.attention or args.workspace
        or args.flagged or args.all
    )

    if not filters_requested:
        def _build_dashboard_report():
            report = memory_inventory_report(
                store,
                index_path=config.index_path,
            )
            report['retrieval_activity'] = summarize_retrieval_activity()
            return report

        ok, report = machine.guard_json_call(
            _build_dashboard_report,
            enabled=args.json,
            schema_version=1,
        )
        if not ok:
            return exit_codes.FAILED
        if args.json:
            machine.emit_success(report, schema_version=1)
        else:
            _render_memory_inventory(report, stream=sys.stdout)
        return exit_codes.OK

    def _build_listing():
        records = store.list_records(include_inactive=True)
        limit = None if args.all else args.limit
        rows = filter_memory_records(
            records,
            content_type=args.type,
            tier=args.tier,
            attention=args.attention,
            workspace=args.workspace,
            flagged=args.flagged,
            limit=limit,
        )
        return {
            'filters': {
                'type': args.type,
                'tier': args.tier,
                'attention': args.attention,
                'workspace': args.workspace,
                'flagged': args.flagged,
                'limit': limit,
            },
            'count': len(rows),
            'records': rows,
        }

    ok, listing = machine.guard_json_call(_build_listing, enabled=args.json, schema_version=1)
    if not ok:
        return exit_codes.FAILED
    if args.json:
        machine.emit_success(listing, schema_version=1)
    else:
        _render_memory_listing(listing, stream=sys.stdout)
    return exit_codes.OK


def _join_counts(counts: dict, *, residual: str | None = None) -> str:
    """Render a bucket Counter as ``key N · key N``, busiest bucket first.

    ``residual`` (e.g. 'other', '(global)') is pinned last regardless of its
    count — it is a catch-all, not a taxonomy member, and reads better as
    the trailing case.
    """
    if not counts:
        return '(none)'
    items = [(k, v) for k, v in counts.items() if k != residual]
    items.sort(key=lambda kv: kv[1], reverse=True)
    if residual is not None and residual in counts:
        items.append((residual, counts[residual]))
    return ' · '.join(f'{k} {v:,}' for k, v in items)


def _human_bytes(size) -> str:
    if size is None:
        return '(unavailable)'
    value = float(size)
    for unit in ('B', 'KB', 'MB'):
        if value < 1024:
            return f'{int(value)} {unit}' if unit == 'B' else f'{value:.1f} {unit}'
        value /= 1024
    return f'{value:.1f} GB'


def _counted(count: int, singular: str, plural: str | None = None) -> str:
    noun = singular if count == 1 else (plural or singular + 's')
    return f'{count:,} {noun}'


def _inventory_bar(count: int, top: int, width: int, *, fill: str, thin: str) -> str:
    """A proportional bar of ``count/top`` of ``width`` cells. A nonzero bucket
    that rounds below one cell renders a single thin mark so it stays visible."""
    if top <= 0 or width <= 0:
        return ''
    cells = int(round(count / top * width))
    if cells <= 0:
        return thin if count > 0 else ''
    return fill * min(cells, width)


def _wrap_join(value: str, sep: str, width: int) -> list[str]:
    """Wrap a ``sep``-joined value to ``width`` columns, keeping each item whole."""
    lines: list[str] = []
    cur = ''
    for item in value.split(sep):
        candidate = item if not cur else cur + sep + item
        if len(candidate) <= width or not cur:
            cur = candidate
        else:
            lines.append(cur)
            cur = item
    if cur:
        lines.append(cur)
    return lines or ['']


def _inventory_evidence_rows(report, *, arrow: str) -> list[tuple[str, str, str]]:
    """Lifecycle / annotation / usage / projection rows for the inventory.

    Each row is omitted when it carries no signal, so a young store stays as
    short as it is informative — except `Projection`, which reports even at
    zero because the number that matters there is the MISMATCH, and a silent
    row would restore exactly the blind spot this telemetry exists to close.
    Blocks are tolerant of an older report shape (`.get`) so a stale cached
    payload renders instead of raising.
    """
    rows: list[tuple[str, str, str]] = []
    life = report.get('lifecycle') or {}
    ann = report.get('annotations') or {}
    usage = report.get('usage') or {}
    proj = report.get('projection') or {}

    if any(life.values()):
        correction_results = int(
            life.get(
                'current_correction_results',
                life.get('current_corrections', 0),
            ) or 0
        )
        linked_revisions = int(
            life.get(
                'retired_with_successor',
                life.get('retired_by_correction', 0),
            ) or 0
        )
        rows.append((
            ' ', 'Lifecycle',
            f"{_counted(int(life.get('retired_revisions', 0) or 0), 'retired revision')} total · "
            f"{linked_revisions:,} linked to replacements · "
            f"{_counted(correction_results, 'current record with correction provenance', 'current records with correction provenance')}",
        ))
    if ann.get('annotated_records') or ann.get('by_class'):
        by_class = ann.get('by_class') or {}
        detail = ' · '.join(
            f'{name} {count}' for name, count in
            sorted(by_class.items(), key=lambda kv: -kv[1])
        ) or 'none classified'
        rows.append((
            ' ', 'Annotated',
            f"{ann.get('annotated_records', 0)} records · {detail} · "
            f"{ann.get('unannotated_current', 0)} untested",
        ))
    current_usage = usage.get('current')
    retained_usage = usage.get('retained')
    if isinstance(current_usage, dict) and isinstance(retained_usage, dict):
        rows.append((
            ' ', 'Usage',
            f"{int(current_usage.get('recall_count_total') or 0):,} on current records · "
            f"{int(retained_usage.get('recall_count_total') or 0):,} across retained history · "
            f"{int(current_usage.get('recalled_records') or 0):,} current records reached · "
            f"{int(current_usage.get('inert_records') or 0):,} inert",
        ))
    elif any(value for value in usage.values() if not isinstance(value, dict)):
        # Old reports expose record reach only; label it as such rather than
        # implying that it is a count of recall-tool events.
        rows.append((
            ' ', 'Usage',
            f"{usage.get('recalled', 0)} current records recalled · "
            f"{usage.get('successfully_used', 0)} used · "
            f"{usage.get('validated', 0)} validated · "
            f"{usage.get('conflicted', 0)} conflicted · "
            f"{usage.get('inert', 0)} inert",
        ))
    if proj:
        indexed = proj.get('indexed_rows')
        missing = proj.get('missing_from_index')
        extra = proj.get('extra_in_index')
        if indexed is None:
            value = f"{proj.get('projectable_records', 0)} projectable · index unavailable"
        elif missing or extra:
            # Either direction means the served projection and store disagree.
            mismatch = ' · '.join([
                *([f'{missing} MISSING'] if missing else []),
                *([f'{extra} EXTRA'] if extra else []),
            ])
            value = (
                f"{proj.get('projectable_records', 0)} projectable · "
                f"{indexed} indexed · {mismatch}"
                f"   {arrow} daecore refresh"
            )
        else:
            value = f"{proj.get('projectable_records', 0)} projectable · {indexed} indexed"
        rows.append((' ', 'Projection', value))
    return rows


def _current_inventory_view(report: dict) -> dict:
    """Return the additive current-record view, with old-report fallback."""

    current = report.get('current')
    if isinstance(current, dict):
        return current
    return {
        'by_type': report.get('by_type') or {},
        'by_tier': report.get('by_tier') or {},
        'by_attention': report.get('by_attention') or {},
        'by_origin': report.get('by_origin') or {},
        'by_governance': report.get('by_governance') or {},
        'by_workspace': report.get('by_workspace') or {},
        'safety': report.get('safety') or {},
        'temporal': report.get('temporal') or {},
    }


def _wrap_inventory_value(value: str, *, width: int, separator: str) -> list[str]:
    """Wrap a separator-delimited value without splitting ordinary items."""

    width = max(1, width)
    lines: list[str] = []
    current = ''
    for item in value.split(separator):
        candidate = item if not current else current + separator + item
        if len(candidate) <= width:
            current = candidate
            continue
        if current:
            lines.append(current)
            current = ''
        if len(item) <= width:
            current = item
            continue
        wrapped = textwrap.wrap(
            item,
            width=width,
            break_long_words=True,
            break_on_hyphens=False,
        ) or ['']
        lines.extend(wrapped[:-1])
        current = wrapped[-1]
    if current:
        lines.append(current)
    return lines or ['']


def _append_inventory_row(
    out: list[str],
    label: str,
    value: str,
    *,
    stream,
    width: int,
    label_width: int,
    separator: str,
    mark: str = ' ',
    mark_styles: tuple[str, ...] = (),
) -> None:
    """Append one responsive, aligned dashboard row."""

    has_mark = bool(mark.strip() or mark_styles)
    raw_prefix = (
        f'  {mark} {label.ljust(label_width)}  '
        if has_mark
        else f'  {label.ljust(label_width)}  '
    )
    value_width = max(1, width - len(raw_prefix))
    longest_item = max(
        (len(item) for item in value.split(separator)),
        default=0,
    )
    vertical = value_width < 16 or longest_item > value_width
    styled_mark = (
        term.style(mark, *mark_styles, stream=stream)
        if mark_styles
        else mark
    )
    if vertical:
        out.append(
            (f'  {styled_mark} ' if has_mark else '  ')
            + term.style(label, 'dim', stream=stream)
        )
        indent = '    '
        chunks = _wrap_inventory_value(
            value,
            width=max(1, width - len(indent)),
            separator=separator,
        )
        out.extend(indent + chunk for chunk in chunks)
        return

    styled_prefix = (
        (f'  {styled_mark} ' if has_mark else '  ')
        + term.style(label.ljust(label_width), 'dim', stream=stream)
        + '  '
    )
    chunks = _wrap_inventory_value(
        value,
        width=value_width,
        separator=separator,
    )
    out.append(styled_prefix + chunks[0])
    continuation = ' ' * len(raw_prefix)
    out.extend(continuation + chunk for chunk in chunks[1:])


def _human_inventory_counts(
    counts: dict,
    *,
    separator: str,
    residual: str | None = None,
) -> str:
    value = _join_counts(counts, residual=residual)
    return (
        value
        .replace('(unattributed)', 'unattributed')
        .replace(' · ', separator)
    )


def _inventory_health_rows(
    report: dict,
    current: dict,
    *,
    arrow: str,
    separator: str,
) -> list[tuple[str, str, str]]:
    """Status, label, and value rows for current operational health."""

    rows: list[tuple[str, str, str]] = []
    projection = report.get('projection') or {}
    projectable = int(projection.get('projectable_records') or 0)
    indexed = projection.get('indexed_rows')
    missing = int(projection.get('missing_from_index') or 0)
    extra = int(projection.get('extra_in_index') or 0)
    if indexed is None:
        rows.append((
            'warn',
            'Projection',
            f'{projectable:,} projectable{separator}index unavailable',
        ))
    elif missing or extra:
        mismatch = [
            *([f'{missing:,} missing'] if missing else []),
            *([f'{extra:,} extra'] if extra else []),
            f'{arrow} daecore refresh',
        ]
        rows.append((
            'warn',
            'Projection',
            separator.join([
                f'{int(indexed):,} / {projectable:,} indexed',
                *mismatch,
            ]),
        ))
    else:
        rows.append((
            'ok',
            'Projection',
            f'{int(indexed):,} / {projectable:,} indexed',
        ))

    safety = current.get('safety') or {}
    flagged = int(safety.get('flagged') or 0)
    unavailable = int(safety.get('unavailable') or 0)
    if flagged or unavailable:
        details = [
            *([f'{flagged:,} flagged'] if flagged else []),
            *([f'{unavailable:,} scans unavailable'] if unavailable else []),
        ]
        if flagged:
            details.append(f'{arrow} daecore memory map --flagged')
        rows.append(('warn', 'Safety', separator.join(details)))
    else:
        rows.append(('ok', 'Safety', 'no scanner flags'))

    pending = int(safety.get('classification_pending') or 0)
    if pending:
        rows.append((
            'warn',
            'Classification',
            separator.join([
                f'{pending:,} restamp pending',
                f'{arrow} daecore memory reclassify',
            ]),
        ))
    else:
        rows.append(('ok', 'Classification', 'ready'))

    truncated = int(safety.get('legacy_content_truncated') or 0)
    if truncated:
        rows.append((
            'warn',
            'Legacy content',
            separator.join([
                f'{truncated:,} truncated',
                'no recovery source',
            ]),
        ))
    return rows


def _render_memory_inventory(report, *, stream) -> None:
    totals = report['totals']
    storage = report['storage']
    current = _current_inventory_view(report)
    temporal = current.get('temporal') or {}
    uni = term.use_unicode(stream)
    fill = '▮' if uni else '#'
    thin = '▏' if uni else ':'
    arrow = term.arrow(stream)
    separator = ' · ' if uni else ' | '
    section_separator = ' · ' if uni else ' / '
    width = max(24, min(term.term_width(stream), 80))
    current_count = int(totals.get('current_records') or 0)
    working_count = int(totals.get('working_records') or 0)
    total_count = int(totals.get('total_records') or 0)
    retired_count = max(0, total_count - current_count)

    summary = [f'{current_count:,} current']
    if working_count != current_count:
        summary.append(f'{working_count:,} working')
    summary.append(f'{retired_count:,} retired')
    summary_text = separator.join(summary)
    title_text = 'Memory map'
    if len(title_text) + 3 + len(summary_text) <= width:
        title_line = (
            term.style(title_text, 'bold', stream=stream)
            + ' ' * (width - len(title_text) - len(summary_text))
            + term.style(summary_text, 'dim', stream=stream)
        )
        out = ['', title_line]
    else:
        out = [
            '',
            term.style(title_text, 'bold', stream=stream),
            '  ' + term.style(summary_text, 'dim', stream=stream),
        ]

    out.extend(['', '  ' + term.style('HEALTH', 'bold', stream=stream)])
    status_glyphs = {
        'ok': (term.glyph('✓', stream), ('green',)),
        'warn': (term.glyph('▲', stream), ('yellow',)),
    }
    health_rows = _inventory_health_rows(
        report,
        current,
        arrow=arrow,
        separator=separator,
    )
    health_label_width = max(len(label) for _kind, label, _value in health_rows)
    for kind, label, value in health_rows:
        mark, styles = status_glyphs[kind]
        _append_inventory_row(
            out,
            label,
            value,
            stream=stream,
            width=width,
            label_width=health_label_width,
            separator=separator,
            mark=mark,
            mark_styles=styles,
        )

    out.extend([
        '',
        '  ' + term.style(
            f'COMPOSITION{section_separator}CURRENT',
            'bold',
            stream=stream,
        ),
        '  ' + term.style('Attention', 'dim', stream=stream),
    ])
    attention = current.get('by_attention') or {}
    attention_order = ['candidate', 'established', 'dormant']
    attention_items = [
        (name, int(attention[name]))
        for name in attention_order
        if attention.get(name)
    ]
    attention_items.extend(sorted(
        (
            (str(name), int(count))
            for name, count in attention.items()
            if name not in attention_order and count
        ),
        key=lambda item: item[1],
        reverse=True,
    ))
    if attention_items:
        name_width = max(len(name) for name, _count in attention_items)
        count_width = max(len(f'{count:,}') for _name, count in attention_items)
        fixed_width = 4 + name_width + 2 + 2 + count_width + 2 + 4
        bar_width = max(4, min(12, width - fixed_width))
        bar_styles = {
            'candidate': ('cyan',),
            'established': ('green',),
            'dormant': ('dim',),
        }
        attention_top = max(count for _name, count in attention_items)
        for name, count in attention_items:
            bar = _inventory_bar(
                count,
                attention_top,
                bar_width,
                fill=fill,
                thin=thin,
            ).ljust(bar_width)
            percent = round(count / current_count * 100) if current_count else 0
            out.append(
                '    ' + name.ljust(name_width) + '  '
                + term.style(
                    bar,
                    *bar_styles.get(name, ('cyan',)),
                    stream=stream,
                )
                + '  ' + f'{count:,}'.rjust(count_width)
                + '  ' + f'{percent:>3}%'
            )
    else:
        out.append('    ' + term.style('(none)', 'dim', stream=stream))

    composition_rows = [
        (
            'Facets',
            separator.join([
                _human_inventory_counts(
                    current.get('by_type') or {},
                    separator=separator,
                ),
                'multi-label; counts may overlap',
            ]),
        ),
        (
            'Workspaces',
            _human_inventory_counts(
                current.get('by_workspace') or {},
                separator=separator,
                residual='(unattributed)',
            ),
        ),
        (
            'Ownership',
            _human_inventory_counts(
                current.get('by_governance') or {},
                separator=separator,
            ),
        ),
        (
            'Retention',
            _human_inventory_counts(
                current.get('by_tier') or {},
                separator=separator,
            ),
        ),
    ]
    composition_label_width = max(len(label) for label, _value in composition_rows)
    for label, value in composition_rows:
        _append_inventory_row(
            out,
            label,
            value,
            stream=stream,
            width=width,
            label_width=composition_label_width,
            separator=separator,
        )

    retrieval = report.get('retrieval_activity') or {}
    out.extend([
        '',
        '  ' + term.style('RECENT RETRIEVAL', 'bold', stream=stream),
    ])
    if not retrieval.get('available'):
        collection_note = (
            'collection disabled'
            if retrieval.get('collection_enabled') is False
            else 'no retained query log'
        )
        _append_inventory_row(
            out,
            'Window',
            collection_note,
            stream=stream,
            width=width,
            label_width=len('Generated memory'),
            separator=separator,
        )
    else:
        retrieval_days = int(retrieval.get('window_days') or 0)
        retrieval_calls = int(retrieval.get('calls') or 0)
        oldest_retrieval = str(retrieval.get('oldest_ts') or '')[:10]
        newest_retrieval = str(retrieval.get('newest_ts') or '')[:10]
        date_span = (
            f'{oldest_retrieval} to {newest_retrieval}'
            if oldest_retrieval and newest_retrieval
            else 'no dated calls'
        )
        memory_retrieval = retrieval.get('generated_memory') or {}
        complete_calls = int(
            retrieval.get('complete_disposition_calls') or 0
        )
        legacy_calls = int(retrieval.get('legacy_incomplete_calls') or 0)
        retrieval_rows = [
            (
                'Window',
                separator.join([
                    f'last {retrieval_days:,}d',
                    _counted(retrieval_calls, 'call'),
                    date_span,
                ]),
            ),
            (
                'Generated memory',
                separator.join([
                    f"{int(memory_retrieval.get('delivered_rows') or 0):,} "
                    'delivered memory rows',
                    f"{int(memory_retrieval.get('distinct_delivered_records') or 0):,} "
                    'distinct records',
                    f"{int(memory_retrieval.get('calls_with_delivered_rows') or 0):,} calls",
                ]),
            ),
            (
                'Dispositions',
                separator.join([
                    f"{int(memory_retrieval.get('computed_only_rows') or 0):,} "
                    'computed-only',
                    f"{int(memory_retrieval.get('legacy_unlabeled_rows') or 0):,} "
                    'legacy unlabeled',
                ]),
            ),
            (
                'Coverage',
                separator.join([
                    f'{complete_calls:,} / {retrieval_calls:,} calls log all delivered channels',
                    f'{legacy_calls:,} legacy calls may omit federated memory',
                ]),
            ),
        ]
        if retrieval.get('collection_enabled') is False:
            retrieval_rows.append((
                'Collection',
                'disabled now; retained history shown',
            ))
        invalid_rows = int(retrieval.get('invalid_rows') or 0)
        undated_calls = int(retrieval.get('undated_calls') or 0)
        if invalid_rows or undated_calls:
            retrieval_rows.append((
                'Telemetry health',
                separator.join([
                    *([f'{invalid_rows:,} malformed rows'] if invalid_rows else []),
                    *([f'{undated_calls:,} undated calls'] if undated_calls else []),
                    f'{arrow} daecore verify events',
                ]),
            ))
        channel_health = retrieval.get('channel_health') or {}
        memory_attempts = int(
            channel_health.get('memory_attempted_calls') or 0
        )
        corpus_attempts = int(
            channel_health.get('corpus_attempted_calls') or 0
        )
        if memory_attempts or corpus_attempts:
            health_parts = []
            if memory_attempts:
                health_parts.append(
                    f"{int(channel_health.get('memory_degraded_calls') or 0):,} / "
                    f'{memory_attempts:,} memory attempts degraded'
                )
            if corpus_attempts:
                health_parts.append(
                    f"{int(channel_health.get('corpus_degraded_calls') or 0):,} / "
                    f'{corpus_attempts:,} corpus attempts degraded'
                )
            retrieval_rows.append((
                'Channel health',
                separator.join(health_parts),
            ))
        retrieval_label_width = max(
            len(label) for label, _value in retrieval_rows
        )
        for label, value in retrieval_rows:
            _append_inventory_row(
                out,
                label,
                value,
                stream=stream,
                width=width,
                label_width=retrieval_label_width,
                separator=separator,
            )

    out.extend([
        '',
        '  ' + term.style(
            'ACTIVITY & HISTORY',
            'bold',
            stream=stream,
        ),
    ])
    usage = report.get('usage') or {}
    lifecycle = report.get('lifecycle') or {}
    current_usage = usage.get('current') or {}
    retained_usage = usage.get('retained') or {}
    has_explicit_usage_scopes = (
        isinstance(current_usage, dict)
        and bool(current_usage)
        and isinstance(retained_usage, dict)
        and bool(retained_usage)
    )
    newest = (temporal.get('newest_created_at') or '')[:10] or '(none)'
    correction_results = int(
        lifecycle.get(
            'current_correction_results',
            lifecycle.get('current_corrections', 0),
        ) or 0
    )
    linked_revisions = int(
        lifecycle.get(
            'retired_with_successor',
            lifecycle.get('retired_by_correction', 0),
        ) or 0
    )
    activity_rows: list[tuple[str, str]] = []
    if has_explicit_usage_scopes:
        retained_records = int(
            retained_usage.get('records')
            or totals.get('total_records')
            or 0
        )
        activity_rows.extend([
            (
                'Scope',
                'legacy generated-memory reinforcement counters; not recall calls',
            ),
            (
                'Recall counters',
                separator.join([
                    f"{int(current_usage.get('recall_count_total') or 0):,} on current records",
                    f"{int(retained_usage.get('recall_count_total') or 0):,} across retained history",
                ]),
            ),
            (
                'Counter reach',
                separator.join([
                    f"{int(current_usage.get('recalled_records') or 0):,} / "
                    f"{current_count:,} current",
                    f"{int(retained_usage.get('recalled_records') or 0):,} / "
                    f"{retained_records:,} retained",
                ]),
            ),
            (
                'Feedback',
                separator.join([
                    f"{int(retained_usage.get('successful_use_count_total') or 0):,} used",
                    f"{int(retained_usage.get('validated_use_count_total') or 0):,} validated",
                    f"{int(retained_usage.get('conflict_count_total') or 0):,} conflicts",
                    'retained counters',
                ]),
            ),
        ])
    elif any(value for value in usage.values() if not isinstance(value, dict)):
        activity_rows.append((
            'Record reach',
            separator.join([
                f"{int(usage.get('recalled') or 0):,} recalled",
                f"{int(usage.get('successfully_used') or 0):,} used",
                f"{int(usage.get('validated') or 0):,} validated",
                f"{int(usage.get('conflicted') or 0):,} conflicted",
            ]),
        ))
    activity_rows.extend([
        (
            'Revisions',
            separator.join([
                f"{int(lifecycle.get('retired_revisions') or retired_count):,} retired total",
                f"{linked_revisions:,} linked to replacements",
                _counted(
                    correction_results,
                    'current record with correction provenance',
                    'current records with correction provenance',
                ),
            ]),
        ),
        (
            'Recent',
            separator.join([
                f"{int(temporal.get('created_last_7d') or 0):,} created in 7d",
                f'latest {newest}',
            ]),
        ),
        ('Storage', _human_bytes(storage.get('bytes'))),
    ])
    activity_label_width = max(len(label) for label, _value in activity_rows)
    for label, value in activity_rows:
        _append_inventory_row(
            out,
            label,
            value,
            stream=stream,
            width=width,
            label_width=activity_label_width,
            separator=separator,
        )

    out.append('')
    _append_inventory_row(
        out,
        'Filter records',
        'daecore memory map --type trap --limit 20',
        stream=stream,
        width=width,
        label_width=len('Filter records'),
        separator=separator,
    )
    term.block('\n'.join(out), stream=stream)


def _render_memory_listing(listing, *, stream) -> None:
    records = listing['records']
    if not records:
        term.step('info', 'no memory records match the given filters', stream=stream)
        return
    rows = []
    for row in records:
        flag_note = '  [flagged]' if row['flagged'] else ''
        detail = (
            f"{', '.join(row['content_types'])} · "
            f"{row['tier']} · {row['attention']} · "
            f"{'current' if row['current'] else 'historical'} · "
            f"{row['workspace']} · {row['created_at']}{flag_note} "
            f"{term.arrow(stream)} {row['summary']}"
        )
        rows.append(('warn' if row['flagged'] else 'info', row['id'], detail))
    term.report(rows, stream=stream)
    term.block(f"\n  {listing['count']} record(s)", stream=stream)


def cmd_memory_clear_flag(args):
    """Clear a false-positive content-safety scanner flag on one record.

    Operator-only, one record at a time -- no bulk ``--all``: an override of
    a safety gate should never be a blanket sweep. The store's atomic
    predicate-patch performs the mutation and appends the RESTAMPED audit
    event in one locked call. A record that does not exist and a record that
    exists but was never flagged are indistinguishable from the match
    predicate's zero-match result, so both report the same designed failure.
    """
    from daecore.memory import MemoryStoreLockTimeout
    from daecore.memory.schema import MemoryEventType, utc_now

    try:
        store = _memory_store(args)
        result = store.patch_matching_under_lock(
            match=lambda r: r.id == args.memory_id and (
                getattr(r, 'metadata', None) or {}
            ).get('scanner_flagged') is True,
            patch=lambda r: (
                r.metadata.pop('scanner_flagged', None),
                r.metadata.pop('scanner_matched_patterns', None),
            ),
            apply=True,
            event_type=MemoryEventType.RESTAMPED,
            reason='operator cleared scanner flag',
            now=utc_now(),
        )
    except KeyboardInterrupt:
        term.aborted(
            'completed flag-clear may remain; inspect the record before retry',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(exc, f'daecore memory clear-flag {args.memory_id}')
    except OSError as exc:
        return _render_store_io_failure(
            exc, f'daecore memory clear-flag {args.memory_id}',
        )

    if result['matched'] == 0:
        if args.json:
            machine.emit_error(
                'memory record not found or not flagged',
                schema_version=1,
                memory_id=args.memory_id,
            )
        else:
            term.step(
                'fail', 'memory record not found or not flagged',
                detail=args.memory_id, stream=sys.stderr,
            )
            term.fix_hint('daecore memory map --flagged', stream=sys.stderr)
        return exit_codes.FAILED

    if args.json:
        machine.emit_success(
            {'memory_id': args.memory_id, 'cleared': True}, schema_version=1,
        )
    else:
        term.header('daecore memory clear-flag', stream=sys.stdout)
        term.step(
            'info', 'record already visible to direct-read surfaces',
            detail='daecore refresh --all also restores index-backed recall',
            stream=sys.stdout,
        )
        term.summary(f'cleared scanner flag on {args.memory_id}', stream=sys.stdout)
    return exit_codes.OK


def cmd_memory_compact(args):
    """Plan or apply safe generated-memory compaction."""
    from daecore.memory import MemoryStoreLockTimeout, memory_compaction_plan

    try:
        plan = memory_compaction_plan(_memory_store(args), apply=args.apply)
    except KeyboardInterrupt:
        term.aborted(
            'completed dormancy changes may remain; preview compaction before retry',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(exc, 'daecore memory compact --apply')
    except OSError as exc:
        if args.apply:
            return _render_store_io_failure(exc, 'daecore memory compact --apply')
        return _render_store_preview_io_failure(
            exc, f'daecore memory compact --format {args.format}',
        )
    if args.format == 'json':
        data.emit_json(plan)
        return exit_codes.OK
    data.emit('\n'.join([
        '# Memory compaction',
        f"- applied: {plan['applied']}",
        f"- synthesis_candidates: {len(plan['synthesis_candidates'])}",
        f"- dormancy_candidates: {len(plan['dormancy_candidates'])}",
        f"- dormant_ids: {len(plan['dormant_ids'])}",
    ]))
    return exit_codes.OK


def cmd_memory_sync_native(args):
    """Synchronize consented Claude/Codex native-memory files."""
    from daecore.memory import MemoryStoreLockTimeout
    from daecore.memory.native_import import sync_native_memory_sources

    config = _load_config(args)

    def _sync():
        # Existing consent is installation-level, so one run reconciles every
        # opted-in source. The importer separately scopes --confirm-detected's
        # NEW Claude consent to config.repo_root.
        return sync_native_memory_sources(
            config,
            confirm_detected=args.confirm_detected,
        )

    def _render_lock_busy(exc: MemoryStoreLockTimeout) -> int:
        # Designed failure: another holder owns the store lock. Completed
        # imports remain valid; re-running converges.
        term.step(
            'fail',
            'memory store busy',
            detail=f'MemoryStoreLockTimeout: {exc}',
            stream=sys.stderr,
        )
        term.fix_hint('daecore memory sync-native', stream=sys.stderr)
        return exit_codes.FAILED

    if args.format == 'json':
        try:
            report = _sync()
        except MemoryStoreLockTimeout as exc:
            return _render_lock_busy(exc)
        except KeyboardInterrupt:
            term.aborted(
                'completed imports remain valid; synchronization is safe to re-run',
                stream=sys.stderr,
            )
            return exit_codes.INTERRUPTED
        payload = {
            'sources_detected': report.sources_detected,
            'sources_selected': report.sources_selected,
            'files_seen': report.files_seen,
            'records_imported': report.records_imported,
            'records_updated': report.records_updated,
            'records_withdrawn': report.records_withdrawn,
            'records_pending_removal': report.records_pending_removal,
            'transient_unavailable_sources': report.transient_unavailable_sources,
            'skipped_unchanged': report.skipped_unchanged,
            'skipped_tombstoned': report.skipped_tombstoned,
            'skipped_oversize': report.skipped_oversize,
            'scanner_flagged': report.scanner_flagged,
            'scanner_unavailable': report.scanner_unavailable,
            'errors': list(report.errors),
        }
        data.emit_json(payload)
        return exit_codes.OK if not report.errors else exit_codes.FAILED

    with term.lifecycle('daecore memory sync-native', stream=sys.stdout) as flow:
        flow.stage(
            'resolved',
            'Resolve native-memory sources',
            detail='explicitly consented Claude and Codex files',
        )
        flow.stage(
            'apply',
            'Synchronize native memory',
            detail='scan + import + fail-open reconciliation',
        )
        try:
            report = _sync()
        except MemoryStoreLockTimeout as exc:
            flow.finish('failed', detail='memory store lock is held')
            return _render_lock_busy(exc)
        except KeyboardInterrupt:
            term.aborted(
                'completed imports remain valid; synchronization is safe to re-run',
                stream=sys.stderr,
            )
            flow.finish('interrupted', detail='completed imports remain valid')
            return exit_codes.INTERRUPTED
        flow.stage(
            'verify',
            'Verify synchronization receipt',
            detail=f'{report.files_seen} file(s) scanned',
        )
        term.step(
            'info', 'sources',
            detail=f'{report.sources_selected}/{report.sources_detected} selected',
            stream=sys.stdout,
        )
        term.step('info', 'files seen', detail=str(report.files_seen), stream=sys.stdout)
        records_detail = (
            f"{report.records_imported} imported, "
            f"{report.records_updated} updated, "
            f"{report.records_withdrawn} withdrawn, "
            f"{report.records_pending_removal} awaiting confirmation, "
            f"{report.skipped_unchanged} unchanged"
        )
        term.step('info', 'records', detail=records_detail, stream=sys.stdout)
        if report.transient_unavailable_sources:
            term.step(
                'warn',
                'source availability',
                detail=(
                    f'{report.transient_unavailable_sources} unavailable; '
                    'records retained for re-check'
                ),
                stream=sys.stdout,
            )
        if report.skipped_tombstoned:
            term.step(
                'info', 'tombstoned skips',
                detail=str(report.skipped_tombstoned), stream=sys.stdout,
            )
        if report.skipped_oversize:
            term.step(
                'warn', 'refused chunks',
                detail=(
                    f'{report.skipped_oversize} too large for one memory record; '
                    'split the source file'
                ),
                stream=sys.stdout,
            )
        if report.scanner_flagged or report.scanner_unavailable:
            scanner_detail = (
                f"{report.scanner_flagged} flagged, "
                f"{report.scanner_unavailable} admitted unscanned"
            )
            term.step('warn', 'scanner', detail=scanner_detail, stream=sys.stdout)
        if report.errors:
            term.step(
                'fail', 'native memory sync failed',
                detail='; '.join(str(error) for error in report.errors),
                stream=sys.stderr,
            )
            term.fix_hint('daecore memory sync-native', stream=sys.stderr)
            flow.finish(
                'failed',
                detail='one or more native sources remain out of sync',
            )
            return exit_codes.FAILED
        completion = 'native memories synchronized'
        if report.skipped_oversize:
            completion += (
                f'; {report.skipped_oversize} chunk(s) refused as too large'
            )
        flow.finish('complete', detail=completion)
        return exit_codes.OK


def cmd_memory_eval(args):
    """Evaluate generated-memory retrieval against a JSONL golden set."""
    from daecore.eval.memory import evaluate_memory_cases, load_memory_golden_set

    cases, input_code = _load_golden_cases(Path(args.golden), load_memory_golden_set)
    if cases is None:
        return input_code
    context_only = [
        case.get('id') or case.get('query')
        for case in cases
        if not (
            case.get('expected_ids')
            or case.get('expected_contains')
            or case.get('forbidden_ids')
            or case.get('forbidden_contains')
        )
    ]
    if context_only:
        term.step(
            'fail', 'context-composition cases are not supported',
            detail=', '.join(map(str, context_only)), stream=sys.stderr,
        )
        term.fix_hint('daecore memory eval-context', stream=sys.stderr)
        return exit_codes.FAILED
    gates = {
        'min_recall_at_k': args.min_recall_at_k,
        'max_forbidden_hit_rate': args.max_forbidden_hit_rate,
        'max_stale_hit_rate': args.max_stale_hit_rate,
        'max_overload_hit_rate': args.max_overload_hit_rate,
        'max_candidate_hit_rate': args.max_candidate_hit_rate,
    }
    result = evaluate_memory_cases(_memory_store(args), cases, gates=gates)
    data.emit_json(result)
    return exit_codes.OK if result.get('passed') else exit_codes.FAILED


def cmd_memory_eval_context(args):
    """Evaluate saved brief JSON bundles against context cases."""
    from daecore.eval.context import evaluate_context_bundle_cases
    from daecore.eval.memory import load_memory_golden_set

    cases, input_code = _load_golden_cases(Path(args.golden), load_memory_golden_set)
    if cases is None:
        return input_code
    payload, input_code = _load_context_bundle(Path(args.bundle))
    if payload is None:
        return input_code
    if isinstance(payload, dict) and 'sections' in payload:
        case_id = args.case_id or (cases[0]['id'] if cases else payload.get('query'))
        bundles: dict[str, dict] | list[dict] = {str(case_id): payload}
    elif isinstance(payload, dict) and 'bundles' in payload:
        bundles = payload['bundles']
    elif isinstance(payload, list):
        bundles = payload
    else:
        bundles = payload
    result = evaluate_context_bundle_cases(cases, bundles)
    data.emit_json(result)
    return exit_codes.OK if result.get('passed') else exit_codes.FAILED


def cmd_memory_capture_context(args):
    """Capture live brief-equivalent bundles for context eval."""
    from daecore import storage
    from daecore.eval.context import capture_context_bundles_for_cases
    from daecore.eval.memory import load_memory_golden_set
    from daecore.retrieval import capture_context_source_results
    from daecore.retrieval.indexer import (
        _index_is_stale,
        build_index,
        make_embedder,
        query_path_providers,
    )
    from daecore.retrieval.searcher import SemanticSearcher
    from daecore.storage.index_generations import index_exists

    config = _load_config(args)
    if not index_exists(config.index_path):
        term.precondition('no index', 'refresh', stream=sys.stderr)
        return exit_codes.FAILED
    if _index_is_stale(config):
        if bool(envconf.get('DAECORE_AUTO_REFRESH_ON_STALE')):
            term.step(
                'info', 'index is stale; auto-refreshing',
                detail='DAECORE_AUTO_REFRESH_ON_STALE=1', stream=sys.stderr,
            )
            from daecore.inference.residency import ResidencyEscalationRequired

            try:
                build_index(config)
            except ResidencyEscalationRequired as exc:
                from daecore.cli.retrieval_commands import (
                    _refuse_live_residency_escalation,
                )

                return _refuse_live_residency_escalation(exc)
        else:
            term.step(
                'warn', 'index is stale',
                detail='captured context metrics may not reflect current sources',
                stream=sys.stderr,
            )
            term.fix_hint('daecore refresh', stream=sys.stderr)
    cases, input_code = _load_golden_cases(Path(args.golden), load_memory_golden_set)
    if cases is None:
        return input_code
    try:
        searcher = SemanticSearcher(
            str(config.index_path),
            embedder_model=config.embedder_model,
            reranker_model=config.reranker_model,
        )
    except storage.SchemaMismatchError as e:
        term.step('warn', 'index schema mismatch', detail=str(e), stream=sys.stderr)
        term.fix_hint('daecore refresh', stream=sys.stderr)
        return exit_codes.DRIFT
    try:
        model = make_embedder(
            providers=query_path_providers(),
            model_id=config.embedder_model,
        )

        def corpus_retriever(query: str):
            q_emb = list(model.embed([storage.EMBED_QUERY_PREFIX + query]))[0]
            query_variants = _query_variant_pairs(model, query, q_emb)
            results: list[dict] = []
            for source in config.sources:
                results.extend(capture_context_source_results(
                    searcher,
                    config,
                    source,
                    query,
                    q_emb,
                    max_per_source=args.max_per_source,
                    threshold=args.threshold,
                    query_variants=query_variants,
                ))
            return results

        def memory_query_embedder(query: str):
            return list(model.embed([storage.EMBED_QUERY_PREFIX + query]))[0]

        payload = capture_context_bundles_for_cases(
            cases,
            corpus_retriever=corpus_retriever,
            memory_store=_memory_store(args, config),
            max_corpus=args.max_per_source * max(1, len(config.sources)),
            max_memory=args.max_memory,
            include_candidates=args.include_candidates,
            memory_searcher=searcher,
            memory_query_embedder=memory_query_embedder,
        )
    finally:
        searcher.close()
    text = json.dumps(payload, indent=2, sort_keys=True) + '\n'
    if args.output:
        output = Path(args.output)
        output_code = _write_explicit_output(output, text, verb='capture-context')
        if output_code != exit_codes.OK:
            return output_code
    else:
        data.emit(text, end='')
    return exit_codes.OK


def cmd_memory_bootstrap_golden(args):
    """Derive a starter generated-memory golden set from the local memory store."""
    from daecore.eval.memory import build_memory_golden_cases

    config = _load_config(args)
    output = Path(args.output) if args.output else config.repo_root / 'eval' / 'memory_golden.jsonl'
    cases = build_memory_golden_cases(_memory_store(args), target_per_type=args.target_per_type)
    if not cases:
        term.precondition('no generated-memory records', 'remember', stream=sys.stderr)
        return exit_codes.FAILED
    text = ''.join(json.dumps(case, sort_keys=True) + '\n' for case in cases)
    try:
        data.write_text_atomic(output, text, overwrite=args.force)
    except data.AtomicWriteInterrupted as exc:
        return _render_atomic_write_interrupt(exc, output, noun='golden set')
    except KeyboardInterrupt:
        term.aborted(
            f'golden set write interrupted at {output}; publication state unknown',
            stream=sys.stderr,
        )
        term.fix_hint(f'inspect {output} before retrying', stream=sys.stderr)
        return exit_codes.INTERRUPTED
    except FileExistsError as e:
        term.step('fail', 'golden set already exists', detail=str(e), stream=sys.stderr)
        term.fix_hint(
            f'daecore memory bootstrap-golden --output {output} --force',
            stream=sys.stderr,
        )
        return exit_codes.FAILED
    except data.AtomicPublishBusyError as exc:
        term.step(
            'fail', 'golden set publication busy', detail=str(exc),
            stream=sys.stderr,
        )
        force_flag = ' --force' if args.force else ''
        term.fix_hint(
            f'daecore memory bootstrap-golden --output {output}{force_flag}',
            stream=sys.stderr,
        )
        return exit_codes.FAILED
    except data.AtomicPublishCleanupError as exc:
        term.step(
            'fail', 'golden set published but temporary-file cleanup failed',
            detail=str(exc), stream=sys.stderr,
        )
        term.fix_hint(f'inspect {output} before retrying', stream=sys.stderr)
        return exit_codes.FAILED
    except data.DirectorySyncError as exc:
        term.step(
            'fail', 'golden set published but directory sync failed', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint(f'inspect {output} before retrying', stream=sys.stderr)
        return exit_codes.FAILED
    except OSError as exc:
        term.step(
            'fail', 'golden set could not be written', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore memory bootstrap-golden --help', stream=sys.stderr)
        return exit_codes.FAILED
    if args.format == 'json':
        data.emit_json({'output': str(output), 'case_count': len(cases), 'cases': cases})
    else:
        term.header('daecore memory bootstrap-golden', stream=sys.stdout)
        term.summary(f'wrote {len(cases)} case(s) to {output}', stream=sys.stdout)
    return exit_codes.OK


def cmd_memory_baseline(args):
    """Run and optionally save a generated-memory pre-training baseline report."""
    from daecore.eval.memory import build_memory_eval_baseline, load_memory_golden_set

    golden_path = Path(args.golden)
    cases, input_code = _load_golden_cases(golden_path, load_memory_golden_set)
    if cases is None:
        return input_code
    gates = {
        'min_recall_at_k': args.min_recall_at_k,
        'max_forbidden_hit_rate': args.max_forbidden_hit_rate,
        'max_stale_hit_rate': args.max_stale_hit_rate,
        'max_overload_hit_rate': args.max_overload_hit_rate,
        'max_candidate_hit_rate': args.max_candidate_hit_rate,
    }
    baseline = build_memory_eval_baseline(
        _memory_store(args),
        cases,
        golden_path=golden_path,
        gates=gates,
        min_training_examples=args.min_training_examples,
    )
    text = json.dumps(baseline, indent=2, sort_keys=True) + '\n'
    if args.output:
        output = Path(args.output)
        output_code = _write_explicit_output(output, text, verb='baseline')
        if output_code != exit_codes.OK:
            return output_code
    else:
        data.emit(text, end='')
    return exit_codes.FAILED if args.strict and not baseline['eval']['passed'] else exit_codes.OK


def cmd_memory_export_training(args):
    """Export memory lifecycle signals for later retriever/reranker tuning."""
    from daecore.memory import build_training_dataset, build_training_examples

    store = _memory_store(args)
    if args.dataset:
        dataset = build_training_dataset(
            store,
            split_seed=args.split_seed,
            validation_fraction=args.validation_fraction,
            holdout_fraction=args.holdout_fraction,
        )
        text = json.dumps(dataset, indent=2, sort_keys=True) + '\n'
    else:
        examples = build_training_examples(store)
        text = ''.join(json.dumps(example, sort_keys=True) + '\n' for example in examples)
    if args.output:
        output = Path(args.output)
        output_code = _write_explicit_output(output, text, verb='export-training')
        if output_code != exit_codes.OK:
            return output_code
    else:
        data.emit(text, end='')
    return exit_codes.OK


def cmd_memory(args):
    return args.memory_func(args)


def cmd_correction_revert(args):
    """Undo a supersession at any time — operator parity for
    the agent-facing revert_correction MCP tool. Restores the target from
    its revert snapshot; cycles back an authored replacement. Idempotent."""
    from daecore.memory import MemoryStoreLockTimeout
    from daecore.memory.correction import CorrectionError, revert_correction

    try:
        result = revert_correction(
            _memory_store(args),
            args.correction_id,
            runtime='operator',
            reason=args.reason,
        )
    except KeyboardInterrupt:
        term.aborted(
            'completed revert may remain; inspect correction state before retry',
            stream=sys.stderr,
        )
        return exit_codes.INTERRUPTED
    except MemoryStoreLockTimeout as exc:
        return _render_store_busy(
            exc, f'daecore memory revert-correction {args.correction_id}',
        )
    except CorrectionError as exc:
        term.step(
            'fail', 'correction could not be reverted', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore memory revert-correction --help', stream=sys.stderr)
        return exit_codes.FAILED
    except OSError as exc:
        return _render_store_io_failure(
            exc, f'daecore memory revert-correction {args.correction_id}',
        )
    data.emit_json(result)
    # The operator CLI has no daemon embedder, so it cannot re-embed the restored
    # record inline the way the agent-facing MCP revert does. Lexical recall works
    # immediately; dense/hybrid recall of the reverted record returns after a reindex.
    term.step(
        'info', 'lexical recall restored',
        detail='refresh restores semantic recall of the reverted record',
        stream=sys.stderr,
    )
    term.fix_hint('daecore refresh', stream=sys.stderr)
    return exit_codes.OK
