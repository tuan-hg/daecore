"""Generated-memory CLI commands."""
from __future__ import annotations

import json
import sys
from datetime import UTC
from pathlib import Path

from daecore import envconf
from daecore.cli import exit_codes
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
        artifact_result = write_safe_artifacts(
            config,
            report,
            candidate_limit=args.candidate_limit,
        )
    clean_report = {k: v for k, v in report.items() if not k.startswith('_')}
    if artifact_result is not None:
        clean_report['safe_artifacts'] = artifact_result
    if args.format == 'json':
        print(json.dumps(clean_report, indent=2, sort_keys=True))
    else:
        print(render_maintenance_markdown(report))
        if artifact_result is not None:
            print("## Safe artifacts")
            for path in artifact_result['written']:
                print(f"- {path}")
    has_error = any(i.get('severity') == 'error' for i in report.get('issues', []))
    return exit_codes.USAGE if has_error and args.fail_on_error else exit_codes.OK


def _memory_store(args, config=None):
    from daecore.memory import MemoryStore

    return MemoryStore(config if config is not None else _load_config(args))


def _record_json(record) -> dict:
    return record.to_dict()


def cmd_remember(args):
    """Write or reinforce a generated Daecore memory record."""
    from daecore.memory import MemoryTier

    store = _memory_store(args)
    record = store.remember(
        args.content,
        tier=MemoryTier(args.tier),
        source=args.source,
        scope=args.scope,
    )
    if args.format == 'json':
        print(json.dumps(_record_json(record), indent=2, sort_keys=True))
    else:
        print(f"remembered {record.id} [{record.tier.value}] strength={record.strength:.3f}")
    return exit_codes.OK


def _corpus_reclassify_scope(
    config, *, all_ws: bool, workspace_id: str | None,
) -> tuple[list[dict], int]:
    """Corpus chunk rows in scope for `reclassify`, reconstructed into the
    ingest-time chunk-dict shape `_classify_and_stamp_facets` expects (id +
    source + source_path + section_path + content + metadata + workspace_id).
    Mirrors the memory scope: a bare run is the cwd-resolved workspace;
    `--all` is every workspace, including legacy NULL-`workspace_id` rows --
    unreachable any other way, same rationale as the memory side's
    unattributed rows.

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
                    "metadata, workspace_id FROM chunks WHERE memory_class = 'corpus'"
                ).fetchall()
                out_of_scope = 0
            else:
                rows = conn.execute(
                    "SELECT id, source, source_path, section_path, content, "
                    "metadata, workspace_id FROM chunks "
                    "WHERE memory_class = 'corpus' AND workspace_id = ?",
                    (workspace_id,),
                ).fetchall()
                total = conn.execute(
                    "SELECT COUNT(*) AS n FROM chunks WHERE memory_class = 'corpus'"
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


def _restamp_corpus_chunks(config, corpus_rows: list[dict], *, classifier, on_progress=None) -> int:
    """Re-run the classifier over `corpus_rows` (see `_corpus_reclassify_scope`)
    and write the resolved facets back via `storage.update_chunk_facets` --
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
    necessarily the number whose stamps actually changed).

    # TODO(reconcile): `--all` classifies every workspace's rows under ONE
    # cwd-loaded `config` (its `[[sources]]` / `[[overrides]]` /
    # embedding_eligible gate), not each absorbed workspace's own
    # daecore.toml the way `_build_global_index_core` resolves a per-workspace
    # Config at ingest. A multi-workspace absorb setup where workspaces
    # disagree on classifier eligibility or overrides will judge every
    # workspace's rows by the CURRENT (cwd) workspace's config here. Closing
    # this needs the same per-workspace `_resolve_workspace_config`
    # resolution `_build_global_index_core` does; left as a scoped, flagged
    # gap rather than a guess on the update-reconcile critical path.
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
            _classify_and_stamp_facets(
                config, group, classifier=classifier,
                facet_cache=facet_cache, workspace_id=ws_id,
            )
            for row in group:
                storage.update_chunk_facets(
                    conn, row['id'],
                    content_type=row.get('content_type'),
                    content_types=row.get('content_types'),
                    lifecycle_state=row.get('lifecycle_state'),
                    authority=row.get('authority'),
                    facet_confidence=row.get('facet_confidence'),
                    action_vector=row.get('action_vector'),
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
    """Write the classifier_version anchor on SUCCESS only (part of the
    self-reconciling reconcile registry): a
    failed reclassify (a mid-loop exception propagates out of `cmd_reclassify`
    uncaught, same as the pre-existing memory restamp loop) never reaches this
    call, so the OLD anchor survives and the next `daecore update` /
    `reclassify --all` re-attempts. Index-side write is skipped when no index
    exists yet (nothing to anchor); store-side always runs (a MemoryStore
    always has a memory_dir once constructed).

    Only called for an `--all` run (see call sites): the anchor is a single
    GLOBAL key, and this reconcile registry's classifier rule always runs
    `reclassify --all` (a scoped reconcile would leave other workspaces
    stale -- see the spec's Non-goals). Anchoring off a bare/scoped run would
    let the registry believe the WHOLE shared index is current while other
    workspaces' rows still carry the old classifier's stamps.
    """
    from daecore import storage
    from daecore.inference import comprehension_classifier as cc
    from daecore.memory.migrations.content_migration import write_store_meta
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


def cmd_reclassify(args, *, config_override=None) -> int:
    """Re-stamp memory records AND corpus chunks in scope through the
    comprehension classifier, then (on an `--all` run) anchor the classifier
    version so `daecore update`'s reconcile registry can detect a future
    classifier swap (the self-reconciling reconcile registry).

    Classify-only backfill, now a full re-stamp: every in-scope record/chunk
    is re-classified, not just the posterior-less ones, so a classifier or
    embedder update can be rolled onto memory the same way an embedder swap
    rolls onto the indexed corpus. The classifier is the sole source of
    routing facets; a record's declared types are preserved as
    ``declared_types`` provenance, and tier/decay are recomputed from the new
    posteriors. ``refresh`` re-projects memory AND corpus but never
    re-classifies either, so this is the dedicated path for both populations
    -- and, unlike ``refresh``, it never re-embeds (facet columns only).

    Scope mirrors ``refresh``: a bare run re-stamps only the records/chunks
    attributed to the current (cwd-resolved) workspace; ``--all`` /
    ``--global`` re-stamps every workspace, including unattributed
    (``workspace_id=None``) records/chunks. Single-writer, backup-first (the
    memory store; corpus facet columns are a plain idempotent UPDATE with no
    separate backup), and idempotent in effect -- re-stamping the same
    content with the same classifier reproduces the same stamps. ``--dry-run``
    reports the in-scope population and exits without mutating anything.
    """
    import time
    from datetime import datetime

    from daecore import term
    from daecore.inference import comprehension_classifier as cc
    from daecore.memory.migrations.content_migration import (
        backup_store,
        needs_migration,
        restamp_records,
    )
    from daecore.paths import home
    from daecore.storage.index_generations import index_exists

    all_ws = getattr(args, 'all_workspaces', False)
    # `config_override` (the daemon convergence pass) pins reclassification to
    # the exact config the pass planned against; both the store and the corpus
    # side must read it, so resolve once and thread it into `_memory_store`.
    config = config_override if config_override is not None else _load_config(args)
    store = _memory_store(args, config)
    records = store.list_records(include_inactive=True)

    # Scope by the record's origin workspace_id (mirrors `refresh`'s cwd
    # workspace resolution). reclassify is store maintenance — re-stamping
    # rows that already exist — NOT corpus intake, so it carries no `absorb`
    # registry gate: an unattributed (workspace_id=None) row is reachable only
    # via --all, never by a scoped run (no cwd resolves to None).
    if all_ws:
        scope_label = 'all workspaces'
        in_scope = list(records)
        out_of_scope = 0
        scope_workspace_id = None
    else:
        from daecore.cli.retrieval_commands import _refresh_workspace_root
        from daecore.workspace.identity import identify_workspace
        ident = identify_workspace(_refresh_workspace_root(args))
        scope_label = ident.display_name
        in_scope = [r for r in records if r.workspace_id == ident.workspace_id]
        out_of_scope = len(records) - len(in_scope)
        scope_workspace_id = ident.workspace_id

    corpus_rows, corpus_out_of_scope = _corpus_reclassify_scope(
        config, all_ws=all_ws, workspace_id=scope_workspace_id,
    )

    term.header('daecore memory reclassify', scope_label, stream=sys.stdout)
    term.step('info', 'store', detail=str(store.memory_dir), stream=sys.stdout)
    stale = sum(1 for r in in_scope if needs_migration(r))
    term.step(
        'info', 'scope',
        detail=f'{len(in_scope)} record(s) in scope, {stale} posterior-less',
        stream=sys.stdout,
    )
    # A scoped "0 in scope" must NEVER read as a global all-clear: point the
    # operator at --all when records exist in other/unattributed workspaces.
    if out_of_scope:
        term.step(
            'info', 'out of scope',
            detail=f'{out_of_scope} record(s) in other/unattributed workspaces '
                   '-- use --all to reclassify the whole store',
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

    if not in_scope and not corpus_rows:
        term.summary('nothing to reclassify', ok=True, stream=sys.stdout)
        if all_ws:
            # Vacuously current: an empty store+corpus trivially matches any
            # classifier version. Anchor now so the reconcile registry does
            # not re-plan `reclassify --all` forever on an empty/new project.
            _anchor_classifier_version(config, store)
        return exit_codes.OK

    if getattr(args, 'dry_run', False):
        # Compact preview: a single per-type breakdown line, not a
        # record-by-record dump -- the same step/summary primitives the other
        # verbs use.
        from collections import Counter
        by_type = Counter(r.content_type or '(unstamped)' for r in in_scope)
        if by_type:
            term.step(
                'info', 'by type',
                detail=', '.join(f'{k}={v}' for k, v in by_type.most_common()),
                stream=sys.stdout,
            )
        term.summary(
            f'{len(in_scope)} record(s) and {len(corpus_rows)} corpus chunk(s) would be '
            f're-stamped ({stale} posterior-less) -- dry-run, nothing mutated',
            ok=True, stream=sys.stdout,
        )
        return exit_codes.OK

    with term.task('load classifier', stream=sys.stdout) as t:
        classifier = cc.load_default()
        if classifier is None:
            t.stop('fail', detail='unavailable')
            term.summary(
                'comprehension classifier unavailable -- stage it first '
                '(`daecore runtime warm`) or set DAECORE_COMPREHENSION_CLASSIFIER_DIR',
                ok=False, stream=sys.stdout,
            )
            return exit_codes.FAILED
        t.stop(detail=getattr(classifier, 'version', None) or 'ready')

    stamp = datetime.now(tz=UTC).strftime('%Y%m%dT%H%M%SZ')
    backup_dir = home() / 'backups' / f'reclassify-{stamp}'
    if in_scope:
        with term.task('backup store', stream=sys.stdout) as t:
            backup_store(store, backup_dir)
            t.stop(detail=str(backup_dir))
    else:
        # Nothing in the memory store is about to move this run (corpus-only
        # scope) -- `backup_store` refuses to "succeed" over zero data files
        # (a migration must never believe it has a backup it does not), so
        # skip it rather than let a corpus-only reclassify fail on a store
        # that legitimately has no records yet.
        term.step('skip', 'backup store', detail='no memory records in scope', stream=sys.stdout)

    t0 = time.perf_counter()
    # The ONLY writes to this stream between open and close are
    # bar.update()/bar.set_note() -- a raw print here would inject a newline
    # mid-bar, freezing the in-place redraw and leaving a duplicate bar-shaped
    # line behind once the animation thread resumes.
    if in_scope:
        with term.Progress('reclassify', len(in_scope)) as bar:
            # Batched: one classifier pass over all contents + one store write,
            # not a per-record classify()+full-store-rewrite (the O(N^2) path).
            restamp_records(store, in_scope, classifier=classifier, on_progress=bar.update)
    if corpus_rows:
        with term.Progress('reclassify (corpus)', len(corpus_rows)) as bar:
            _restamp_corpus_chunks(
                config, corpus_rows, classifier=classifier, on_progress=bar.update,
            )
    elapsed = time.perf_counter() - t0

    if all_ws:
        _anchor_classifier_version(config, store)

    term.summary(
        f'reclassified {len(in_scope)} record(s), {len(corpus_rows)} corpus chunk(s) '
        f'(backup: {backup_dir})',
        elapsed=term._fmt_secs(elapsed), ok=True, stream=sys.stdout,
    )
    return exit_codes.OK


def cmd_memory_search(args):
    """Search generated Daecore memory records."""
    from daecore.memory import MemoryTier, search_memory

    store = _memory_store(args)
    tier = MemoryTier(args.tier) if args.tier else None
    hits = search_memory(store, args.query, tier=tier, limit=args.limit)
    if args.format == 'json':
        print(json.dumps([
            {
                'id': hit.record.id,
                'score': hit.score,
                'reasons': hit.reasons,
                'record': hit.record.to_dict(),
            }
            for hit in hits
        ], indent=2, sort_keys=True))
    else:
        for hit in hits:
            print(f"[{hit.score:.3f}] {hit.record.id} ({hit.record.tier.value}, {hit.record.state.value})")
            print(f"  {hit.record.content}")
            print(f"  reasons: {', '.join(hit.reasons)}")
    return exit_codes.OK


def cmd_brief(args):
    """Build an agent-facing memory brief and reinforce included memories."""
    from daecore.memory import MemoryEventType, search_memory

    store = _memory_store(args)
    hits = search_memory(store, args.query, limit=args.limit)
    ids = [hit.record.id for hit in hits]
    for hit in hits:
        store.activate(
            hit.record.id,
            MemoryEventType.BRIEF,
            reason='included in daecore brief',
            coactivated_ids=[i for i in ids if i != hit.record.id],
        )
    if args.format == 'json':
        print(json.dumps([
            {
                'id': hit.record.id,
                'score': hit.score,
                'reasons': hit.reasons,
                'record': hit.record.to_dict(),
            }
            for hit in hits
        ], indent=2, sort_keys=True))
    else:
        print(f"# Daecore memory brief: {args.query}\n")
        if not hits:
            print('No generated memory matched.')
        for hit in hits:
            print(f"## {hit.record.id}")
            print(f"- tier: `{hit.record.tier.value}`")
            print(f"- score: `{hit.score:.3f}`")
            print(f"- strength: `{hit.record.strength:.3f}`")
            print(f"- reasons: `{', '.join(hit.reasons)}`")
            print('')
            print(hit.record.content)
            print('')
    return exit_codes.OK


def cmd_memory_activate(args):
    """Reinforce or weaken one generated memory record."""
    from daecore.memory import MemoryEventType

    record = _memory_store(args).activate(
        args.id,
        MemoryEventType(args.event),
        reason=args.reason,
        coactivated_ids=args.coactivate or [],
    )
    print(json.dumps(record.to_dict(), indent=2, sort_keys=True))
    return exit_codes.OK


def cmd_memory_decay(args):
    """Apply or preview adaptive memory decay."""
    from daecore.memory import apply_decay

    report = apply_decay(_memory_store(args), apply=args.apply)
    print(json.dumps(report, indent=2, sort_keys=True))
    return exit_codes.OK


def cmd_memory_resolve(args):
    """Resolve generated-memory conflicts automatically."""
    from daecore.memory import resolve_conflicts

    decisions = resolve_conflicts(_memory_store(args), apply=args.apply)
    print(json.dumps([d.to_dict() for d in decisions], indent=2, sort_keys=True))
    return exit_codes.OK


def cmd_memory_conflicts(args):
    """Emit generated-memory conflict packets for agent reasoning."""
    from daecore.memory import build_conflict_packets

    packets = build_conflict_packets(_memory_store(args))
    if args.format == 'json':
        print(json.dumps(packets, indent=2, sort_keys=True))
        return exit_codes.OK
    if not packets:
        print('No generated-memory conflicts found.')
        return exit_codes.OK
    for packet in packets:
        print(f"## {packet['conflict_id']}")
        print(f"- suggested_action: {packet['suggested_action']}")
        print(f"- suggested_winner_id: {packet['suggested_winner_id']}")
        print(f"- suggested_loser_id: {packet['suggested_loser_id']}")
        print(f"- confidence: {packet['suggested_confidence']:.3f}")
        print('- records:')
        for record in packet['records']:
            print(f"  - {record['id']} [{record['tier']}/{record['state']}]: {record['content']}")
        print('')
    return exit_codes.OK


def cmd_memory_apply_resolution(args):
    """Apply a primary-agent conflict-resolution decision JSON file."""
    from daecore.memory import apply_agent_resolution

    decision = json.loads(Path(args.decision).read_text(encoding='utf-8'))
    result = apply_agent_resolution(
        _memory_store(args),
        decision,
        min_confidence=args.min_confidence,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return exit_codes.OK


def cmd_memory_synthesize(args):
    """Create coactivation synthesis candidates from repeated memory use."""
    from daecore.memory import synthesize_coactivations

    records = synthesize_coactivations(
        _memory_store(args),
        threshold=args.threshold,
        apply=args.apply,
    )
    payload = [
        r.to_dict() if hasattr(r, 'to_dict') else r
        for r in records
    ]
    print(json.dumps(payload, indent=2, sort_keys=True))
    return exit_codes.OK


def cmd_memory_budget(args):
    """Report generated-memory active caps, bytes, and archive candidates."""
    from daecore.memory import memory_budget_report

    report = memory_budget_report(_memory_store(args))
    if args.format == 'json':
        print(json.dumps(report, indent=2, sort_keys=True))
        return exit_codes.OK
    print('# Memory budget')
    print(f"- total_records: {report['total_records']}")
    print(f"- active_records: {report['active_records']}")
    print(f"- total_edges: {report['total_edges']}")
    print(f"- total_bytes: {report['total_bytes']}")
    for tier, detail in report['tiers'].items():
        print(
            f"- {tier}: active={detail['active_count']}/{detail['active_cap']} "
            f"over={detail['over_active_cap']} bytes={detail['bytes']}"
        )
    return exit_codes.OK


def cmd_memory_graph(args):
    """Report durable generated-memory coactivation edges and clusters."""
    from daecore.memory import memory_graph_report

    report = memory_graph_report(_memory_store(args))
    if args.format == 'json':
        print(json.dumps(report, indent=2, sort_keys=True))
        return exit_codes.OK
    print('# Memory graph')
    print(f"- edge_count: {report['edge_count']}")
    for cluster in report['clusters']:
        print(f"- cluster size={cluster['size']} records={', '.join(cluster['record_ids'])}")
    return exit_codes.OK


def cmd_memory_compact(args):
    """Plan or apply safe generated-memory compaction."""
    from daecore.memory import memory_compaction_plan

    plan = memory_compaction_plan(_memory_store(args), apply=args.apply)
    if args.format == 'json':
        print(json.dumps(plan, indent=2, sort_keys=True))
        return exit_codes.OK
    print('# Memory compaction')
    print(f"- applied: {plan['applied']}")
    print(f"- synthesis_candidates: {len(plan['synthesis_candidates'])}")
    print(f"- archive_candidates: {len(plan['archive_candidates'])}")
    print(f"- archived_ids: {len(plan['archived_ids'])}")
    return exit_codes.OK


def cmd_memory_sync_native(args):
    """Synchronize consented Claude/Codex native-memory files."""
    from daecore.memory.native_import import sync_native_memory_sources

    config = _load_config(args)
    report = sync_native_memory_sources(
        config,
        project_root=config.repo_root,
        confirm_detected=args.confirm_detected,
    )
    payload = {
        'sources_detected': report.sources_detected,
        'sources_selected': report.sources_selected,
        'files_seen': report.files_seen,
        'records_imported': report.records_imported,
        'records_updated': report.records_updated,
        'records_archived': report.records_archived,
        'records_pruned': report.records_pruned,
        'skipped_unchanged': report.skipped_unchanged,
        'skipped_tombstoned': report.skipped_tombstoned,
        'scanner_flagged': report.scanner_flagged,
        'scanner_unavailable': report.scanner_unavailable,
        'errors': list(report.errors),
    }
    if args.format == 'json':
        print(json.dumps(payload, indent=2, sort_keys=True))
        return exit_codes.OK if not report.errors else exit_codes.FAILED
    print('# Native memory sync')
    print(f"- sources: {report.sources_selected}/{report.sources_detected} selected")
    print(f"- files_seen: {report.files_seen}")
    print(
        f"- records: {report.records_imported} imported, "
        f"{report.records_updated} updated, "
        f"{report.records_archived} archived, "
        f"{report.records_pruned} pruned, "
        f"{report.skipped_unchanged} unchanged"
    )
    if report.skipped_tombstoned:
        print(f"- tombstoned_skips: {report.skipped_tombstoned}")
    if report.scanner_flagged or report.scanner_unavailable:
        print(
            f"- scanner: {report.scanner_flagged} flagged, "
            f"{report.scanner_unavailable} admitted unscanned"
        )
    if report.errors:
        print(f"- errors: {len(report.errors)}", file=sys.stderr)
        for error in report.errors:
            print(f"  - {error}", file=sys.stderr)
        return exit_codes.FAILED
    return exit_codes.OK


def cmd_memory_eval(args):
    """Evaluate generated-memory retrieval against a JSONL golden set."""
    from daecore.eval.memory import evaluate_memory_cases, load_memory_golden_set

    cases = load_memory_golden_set(Path(args.golden))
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
        print(
            "ERROR: daecore memory eval only accepts generated-memory "
            "expected/forbidden cases. Use `daecore memory eval-context` "
            f"for context-composition cases: {', '.join(map(str, context_only))}",
            file=sys.stderr,
        )
        return exit_codes.FAILED
    gates = {
        'min_recall_at_k': args.min_recall_at_k,
        'max_forbidden_hit_rate': args.max_forbidden_hit_rate,
        'max_stale_hit_rate': args.max_stale_hit_rate,
        'max_overload_hit_rate': args.max_overload_hit_rate,
        'max_candidate_hit_rate': args.max_candidate_hit_rate,
    }
    result = evaluate_memory_cases(_memory_store(args), cases, gates=gates)
    print(json.dumps(result, indent=2, sort_keys=True))
    return exit_codes.OK if result.get('passed') else exit_codes.FAILED


def cmd_memory_eval_context(args):
    """Evaluate saved brief JSON bundles against context cases."""
    from daecore.eval.context import evaluate_context_bundle_cases
    from daecore.eval.memory import load_memory_golden_set

    cases = load_memory_golden_set(Path(args.golden))
    payload = json.loads(Path(args.bundle).read_text(encoding='utf-8'))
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
    print(json.dumps(result, indent=2, sort_keys=True))
    return exit_codes.OK if result.get('passed') else exit_codes.FAILED


def cmd_memory_capture_context(args):
    """Capture live brief-equivalent bundles for context eval."""
    from daecore import storage
    from daecore.eval.context import capture_context_bundles_for_cases
    from daecore.eval.memory import load_memory_golden_set
    from daecore.memory import MemoryStore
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
        print("ERROR: no index. Run `daecore refresh` first.", file=sys.stderr)
        return exit_codes.FAILED
    if _index_is_stale(config):
        if bool(envconf.get('DAECORE_AUTO_REFRESH_ON_STALE')):
            print(
                "daecore memory capture-context: index is stale; auto-refreshing "
                "(DAECORE_AUTO_REFRESH_ON_STALE=1).",
                file=sys.stderr,
            )
            build_index(config)
        else:
            print(
                "WARNING: index is stale; captured context metrics may not reflect current sources. "
                "Run `daecore refresh` first, or set DAECORE_AUTO_REFRESH_ON_STALE=1.",
                file=sys.stderr,
            )
    cases = load_memory_golden_set(Path(args.golden))
    try:
        searcher = SemanticSearcher(
            str(config.index_path),
            embedder_model=config.embedder_model,
            reranker_model=config.reranker_model,
        )
    except storage.SchemaMismatchError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return exit_codes.FAILED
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

        payload = capture_context_bundles_for_cases(
            cases,
            corpus_retriever=corpus_retriever,
            memory_store=MemoryStore(config),
            max_corpus=args.max_per_source * max(1, len(config.sources)),
            max_memory=args.max_memory,
            include_candidates=args.include_candidates,
        )
    finally:
        searcher.close()
    text = json.dumps(payload, indent=2, sort_keys=True) + '\n'
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding='utf-8')
        print(f'daecore memory capture-context: wrote {output}')
    else:
        print(text, end='')
    return exit_codes.OK


def cmd_memory_bootstrap_golden(args):
    """Derive a starter generated-memory golden set from the local memory store."""
    from daecore.eval.memory import build_memory_golden_cases, write_memory_golden_set

    config = _load_config(args)
    output = Path(args.output) if args.output else config.repo_root / 'eval' / 'memory_golden.jsonl'
    cases = build_memory_golden_cases(_memory_store(args), target_per_type=args.target_per_type)
    if not cases:
        print('ERROR: no generated-memory records available for memory golden-set bootstrap', file=sys.stderr)
        return exit_codes.FAILED
    try:
        write_memory_golden_set(output, cases, overwrite=args.force)
    except FileExistsError as e:
        print(f'ERROR: {e}. Re-run with --force to overwrite.', file=sys.stderr)
        return exit_codes.FAILED
    if args.format == 'json':
        print(json.dumps({'output': str(output), 'case_count': len(cases), 'cases': cases}, indent=2, sort_keys=True))
    else:
        print(f'daecore memory bootstrap-golden: wrote {len(cases)} case(s) to {output}')
    return exit_codes.OK


def cmd_memory_baseline(args):
    """Run and optionally save a generated-memory pre-training baseline report."""
    from daecore.eval.memory import build_memory_eval_baseline, load_memory_golden_set

    golden_path = Path(args.golden)
    cases = load_memory_golden_set(golden_path)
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
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding='utf-8')
        print(f'daecore memory baseline: wrote {output}')
    else:
        print(text, end='')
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
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding='utf-8')
    else:
        print(text, end='')
    return exit_codes.OK


def cmd_memory(args):
    return args.memory_func(args)


def cmd_correction_revert(args):
    """Undo a supersession at any time — operator parity for
    the agent-facing revert_correction MCP tool. Restores the target from
    its revert snapshot; cycles back an authored replacement. Idempotent."""
    from daecore.memory.correction import CorrectionError, revert_correction

    try:
        result = revert_correction(
            _memory_store(args),
            args.correction_id,
            runtime='operator',
            reason=args.reason,
        )
    except CorrectionError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return exit_codes.FAILED
    print(json.dumps(result, indent=2, sort_keys=True))
    # The operator CLI has no daemon embedder, so it cannot re-embed the restored
    # record inline the way the agent-facing MCP revert does. Lexical recall works
    # immediately; dense/hybrid recall of the reverted record returns after a reindex.
    print('Note: run `daecore refresh` to restore semantic recall of the reverted record.',
          file=sys.stderr)
    return exit_codes.OK
