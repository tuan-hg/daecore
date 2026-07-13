"""Retrieval, indexing, warmup, and explain CLI commands."""
from __future__ import annotations

import json
import sys
import time
from datetime import UTC
from pathlib import Path

from daecore import envconf, term
from daecore.cli import exit_codes
from daecore.cli.common import _load_config
from daecore.term import format_duration_ms_with_seconds


def _query_variant_pairs(model, query_text: str, query_embedding) -> list[tuple[str, object]]:
    from daecore.retrieval import query_variant_pairs

    return query_variant_pairs(model, query_text, query_embedding)


# Snippet window + sentence-boundary truncation. 500 chars gives the
# user enough context to judge relevance without dumping a wall of text
# per hit. Cutting at a sentence boundary near the limit keeps the tail
# readable instead of slicing mid-word.
_SNIPPET_WINDOW = 500
_SNIPPET_BOUNDARY_LOOKBACK = 120  # search this far back from cap for a boundary


def _format_duration_ms(raw: str | float | None) -> str:
    return format_duration_ms_with_seconds(raw, placeholder='?')


def _truncate_at_sentence_boundary(text: str, max_chars: int = _SNIPPET_WINDOW) -> str:
    text = (text or '').strip()
    if len(text) <= max_chars:
        return text
    head = text[:max_chars]
    # Prefer a paragraph break, then sentence-ending punctuation, then a space.
    cut_window = head[max(0, max_chars - _SNIPPET_BOUNDARY_LOOKBACK):]
    offset = max_chars - len(cut_window)
    for boundary in ('\n\n', '. ', '! ', '? ', '\n'):
        idx = cut_window.rfind(boundary)
        if idx >= 0:
            return (head[:offset + idx + len(boundary)]).rstrip() + ' …'
    # Fallback: last whitespace before the cap.
    idx = head.rfind(' ')
    if idx > 0:
        return head[:idx].rstrip() + ' …'
    return head + '…'


def _format_search_hit(r: dict) -> str:
    """Render one CLI search result with a date + score + section header.

    Shows both `title` and `section_path` when they're distinct so the
    user can locate the chunk inside the file. Snippet uses sentence-
    boundary truncation at 500 chars.
    """
    score = r.get('score')
    score_str = f"{score:.3f}" if isinstance(score, int | float) else "bm25  "
    date = r.get('date') or '          '  # 10-char placeholder so columns align
    source = r.get('source', '?')
    title = r.get('title') or ''
    section = r.get('section_path') or ''
    if title and section and title != section:
        label = f"{title} -- {section}"
    else:
        label = title or section or '?'
    snippet = _truncate_at_sentence_boundary(r.get('text') or '')
    return (
        f"\n[{score_str}] {date} ({source}) {label}\n"
        f"  {r.get('source_path', '?')}\n"
        f"  {snippet}"
    )

def _refresh_workspace_root(args) -> Path:
    """Resolve the workspace root `refresh` acts on, mirroring `load_config`'s
    repo-root resolution exactly: the `--config` file's parent if given, else
    `$DAECORE_CONFIG`'s parent, else cwd. Tracking all three branches keeps the
    intake gate validating the SAME workspace `load_config` will index — an
    operator with `DAECORE_CONFIG` exported outside cwd must not have the gate
    check cwd while the build targets the env-pointed workspace."""
    cfg_arg = getattr(args, 'config', None) or envconf.get('DAECORE_CONFIG')
    if cfg_arg:
        return Path(cfg_arg).expanduser().resolve().parent
    return Path.cwd().resolve()


def _print_no_workspace_registered(*, stream) -> None:
    """Print the empty-registry hint shared by the bare and --rebuild-global
    refresh paths. ASCII-only (cp1252-safe)."""
    print(
        "No workspace registered. Run `daecore absorb <path>` "
        "(or `daecore install`) first.",
        file=stream,
    )


def _require_registered_workspace(args) -> bool:
    """Intake gate for `refresh`: refuse an unregistered workspace and point the
    operator at `absorb`.

    A workspace daecore has never absorbed is not silently intaken into the
    shared global memory — nor built into a throwaway per-repo index — just
    because `refresh` ran in it. `absorb` is the deliberate, trust-gated intake
    verb (its confirm panel is the trust gate); `refresh` only re-indexes what
    has already been intaken. Returns False (after printing guidance) to abort.
    """
    from daecore.workspace.identity import identify_workspace
    from daecore.workspace.registry import load_registry

    root = _refresh_workspace_root(args)
    ident = identify_workspace(root)
    reg = load_registry()
    if reg is None or not reg.workspaces:
        # No registered workspace at all. `refresh` re-indexes what `absorb` (or
        # the confirm-gated `install`) has deliberately intaken; it does NOT
        # silently absorb the current directory. Refuse and point the operator
        # at the intake verb rather than building a throwaway per-repo index.
        _print_no_workspace_registered(stream=sys.stderr)
        return False
    if reg.get(ident.workspace_id) is not None:
        return True

    term.panel(
        'workspace not registered',
        [
            ('workspace', ident.display_name),
            ('workspace_id', ident.workspace_id),
            ('root', str(root)),
        ],
        stream=sys.stderr,
    )
    print(
        "\nThis workspace has not been intaken into your daecore.\n"
        "  Run `daecore absorb` here first to register it and build the shared\n"
        "  global index; `daecore refresh` then re-indexes it on demand.\n",
        file=sys.stderr,
    )
    return False


def cmd_refresh(args, *, config_override=None):
    from daecore import term
    from daecore.inference.accelerator import accelerator_notice
    # `--rebuild-global` and `--reembed-only` are maintenance ops on the resolved
    # (global) index used by update/import/install/embedder-swap: they rebuild or
    # re-vector EXISTING rows and intake nothing, so they skip the per-workspace
    # cwd gate ("rebuild the index", not "intake this directory") and require only
    # a NON-EMPTY registry — there is nothing to rebuild before any workspace has
    # been absorbed. A bare `refresh` additionally requires the cwd workspace to
    # be registered (it is the per-workspace re-index path). reembed-only must NOT
    # be cwd-gated: an embedder swap is naturally run from ~ or any directory.
    if getattr(args, 'rebuild_global', False) or bool(getattr(args, 'reembed_only', False)):
        from daecore.workspace.registry import load_registry
        reg = load_registry()
        if reg is None or not reg.workspaces:
            _print_no_workspace_registered(stream=sys.stderr)
            return exit_codes.FAILED
    else:
        if not _require_registered_workspace(args):
            return exit_codes.FAILED
    # `config_override` (the daemon convergence pass) pins this rebuild to the
    # exact config the pass planned against; the operator path passes None and
    # resolves from `args` as before.
    config = config_override if config_override is not None else _load_config(args)
    reembed_only = bool(getattr(args, 'reembed_only', False))
    refresh_all = bool(getattr(args, 'rebuild_global', False))
    # Default `refresh` re-indexes ONLY the current (cwd-resolved) workspace;
    # `--all` / `--global` rebuilds every registered workspace. Resolve the cwd
    # workspace up front so the header can name it and the dispatch can target it.
    scoped_ident = None
    if not reembed_only and not refresh_all:
        from daecore.workspace.identity import identify_workspace
        scoped_ident = identify_workspace(_refresh_workspace_root(args))
    sub = (
        'reembed' if reembed_only
        else 'all workspaces' if refresh_all
        else scoped_ident.display_name
    )
    term.header('daecore refresh', sub, stream=sys.stdout)
    term.step('info', 'index', detail=str(config.index_path), stream=sys.stdout)
    notice = accelerator_notice()
    if notice:
        term.step('info', 'accelerator', detail=notice, stream=sys.stdout)
    t0 = time.perf_counter()
    if reembed_only:
        # Embedder-swap fast path: re-vector the existing chunks in place,
        # skipping the parser + classifier. Re-embeds every chunk row regardless
        # of workspace.
        from daecore.retrieval.indexer import reembed_index
        result = reembed_index(config)
    elif refresh_all:
        # `--all` / `--global`: rebuild the full shared index across EVERY
        # registered workspace through the sole build core. The deliberate
        # heavyweight rebuild; the lightweight per-chunk delta is owned by the
        # live file-watcher (server._apply_delta_event), not a refresh mode.
        from daecore.retrieval.indexer import build_global_index
        from daecore.workspace.registry import load_registry
        result = build_global_index(config, load_registry())
    else:
        # Bare `refresh`: re-index ONLY the current workspace via the scoped
        # per-workspace build path (empty-guarded + atomic). The intake gate
        # above guaranteed this cwd workspace is registered.
        from daecore.retrieval.indexer import build_workspace_index
        from daecore.workspace.registry import load_registry
        result = build_workspace_index(config, load_registry(), scoped_ident.workspace_id)
    elapsed = time.perf_counter() - t0
    chunk_count = result.get('chunk_count', 0)
    mode = result.get('mode', 'full')
    detail = f"mode={mode}"
    term.step(
        'ok', 'chunks',
        detail=(
            f"{chunk_count} (cached={result.get('cached', 0)}, "
            f"embedded={result.get('embedded', 0)}) [{detail}]"
        ),
        stream=sys.stdout,
    )
    # Posterior-less memory records are NOT fixed by refresh: it re-projects
    # memory records but never re-classifies them (only corpus is classified
    # here). Surface the count so the operator runs the classify-only backfill.
    # Advisory — a failure here must never fail the refresh.
    try:
        from daecore.memory import MemoryStore
        from daecore.memory.migrations.content_migration import needs_migration

        stale_memory = sum(
            1 for r in MemoryStore(config).list_records(include_inactive=True)
            if needs_migration(r)
        )
        if stale_memory:
            print(
                f"\n  [!] {stale_memory} memory record(s) need reclassify "
                "(posterior-less; refresh does not re-classify memory).\n"
                "      run: daecore memory reclassify"
            )
    except Exception:  # noqa: BLE001 — the reclassify hint is advisory
        pass
    # Indexed zero chunks usually means a stale path or wrong glob.
    # Surfacing the per-source paths the indexer actually expanded helps
    # the user spot a typo without hunting through daecore.toml.
    if chunk_count == 0:
        print(
            "\n  (no chunks indexed -- common causes:)\n"
            "    - source path doesn't exist or is empty\n"
            "    - `glob` pattern excludes every file (try `glob = \"*.md\"` for a directory walk)\n"
            "    - `recursive = false` skips nested files\n"
            "  configured sources:",
            file=sys.stderr,
        )
        for s in config.sources:
            target = s.path or s.path_glob or '?'
            print(
                f"    [[sources]] name={s.name!r} path={target!r} "
                f"glob={s.glob!r} recursive={s.recursive}",
                file=sys.stderr,
            )
    term.summary(
        f"indexed {chunk_count} chunks",
        elapsed=term._fmt_secs(elapsed),
        ok=chunk_count > 0,
        stream=sys.stdout,
    )
    # Artifact-hygiene sweep: every temp/backup file is reusable or
    # auto-pruned. Best-effort — a sweep failure must never
    # fail a refresh that already succeeded. Honors DAECORE_ARTIFACT_PRUNE_DISABLED
    # (the same kill-switch as the daemon scheduler task) so the documented
    # off-switch covers this common CLI path too, not only the scheduler.
    try:
        from daecore import envconf
        if not envconf.get('DAECORE_ARTIFACT_PRUNE_DISABLED'):
            from daecore.paths import home as _home
            from daecore.storage.janitor import execute_prune, plan_prune
            _report = execute_prune(plan_prune(_home()))
            if _report['deleted']:
                term.step(
                    'info', 'prune',
                    detail=(
                        f"reclaimed {_report['bytes_reclaimed']:,} B across "
                        f"{_report['deleted']} superseded artifact(s)"
                    ),
                    stream=sys.stdout,
                )
    except Exception:  # noqa: BLE001 — hygiene is advisory on this path
        pass
    # A running daemon keeps serving the generation (and the embedder) it
    # opened at boot until it reopens; generation-aware daemons reopen on
    # their next request, older runtimes never do, and an embedder swap
    # (--reembed-only) always needs a model reload. Bounce the daemon after
    # a successful refresh so every runtime serves the fresh index
    # immediately — restart is graceful (drain + spawn) and connected hosts
    # reattach through their relay on the next tool call.
    if chunk_count > 0:
        alive = False
        try:
            from daecore.doctor.live_status import build_snapshot as _build_snap
            alive = bool(_build_snap().get('alive'))
        except Exception:  # noqa: BLE001 — liveness probe is best-effort
            pass
        if alive:
            try:
                from daecore.cli.restart_commands import cmd_restart
                cmd_restart(args)
            except Exception as e:  # noqa: BLE001 — refresh already succeeded
                term.step(
                    'warn', 'daemon',
                    detail=(
                        f"automatic restart failed ({e}) -- the daemon is "
                        "serving the previous index; run `daecore restart`"
                    ),
                    stream=sys.stdout,
                )
    return exit_codes.OK


def cmd_search(args):
    from daecore import storage
    from daecore.retrieval.indexer import (
        _index_is_stale,
        build_index,
        make_embedder,
        query_path_providers,
    )
    from daecore.retrieval.searcher import SemanticSearcher

    config = _load_config(args)
    db_path = config.index_path
    if not db_path.exists():
        print("ERROR: no index. Run `daecore refresh` first.", file=sys.stderr)
        return exit_codes.FAILED

    # Staleness check: source mtimes or config-hash drift since the last
    # build. Without this the CLI happily searches an out-of-date or
    # cross-config index. The MCP server has the same check; keeping
    # CLI in parity prevents the two surfaces from diverging silently.
    if _index_is_stale(config):
        if bool(envconf.get('DAECORE_AUTO_REFRESH_ON_STALE')):
            print(
                "daecore: index is stale; auto-refreshing "
                "(DAECORE_AUTO_REFRESH_ON_STALE=1).",
                file=sys.stderr,
            )
            build_index(config)
        else:
            print(
                "WARNING: index is stale (sources changed or config "
                "drifted since last build). Search results may be "
                "out-of-date or wrong. Run `daecore refresh` to rebuild, "
                "or set DAECORE_AUTO_REFRESH_ON_STALE=1 to auto-refresh "
                "on every CLI search.",
                file=sys.stderr,
            )

    try:
        searcher = SemanticSearcher(
            str(db_path),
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
        q_emb = list(model.embed([storage.EMBED_QUERY_PREFIX + args.query]))[0]

        if args.pipeline == 'dense':
            results = searcher.search(
                q_emb, source_filter=args.source, threshold=args.threshold,
                max_results=args.top_k,
            )
        else:
            results = searcher.hybrid_search(
                args.query, q_emb, source_filter=args.source,
                top_k=args.top_k, top_n=max(args.top_k * 4, 20),
                dense_threshold=args.threshold,
                fusion=config.fusion.mode, alpha=config.fusion.alpha,
                query_variants=_query_variant_pairs(model, args.query, q_emb),
            )

        if not results:
            # The default 0.30 threshold is the most common reason a
            # query returns nothing; suggest the relaxation up front so
            # the user doesn't have to read the help to diagnose.
            print("(no matches above threshold)")
            print(
                "  hint: try `--threshold 0.20` to relax the cut, "
                "or `--pipeline dense` to skip the BM25-fusion floor"
            )
            return exit_codes.OK

        for r in results:
            print(_format_search_hit(r))
        return exit_codes.OK
    finally:
        searcher.close()


def cmd_stats(args):
    from daecore import storage
    from daecore.retrieval.indexer import LAST_INDEX_DURATION_MS_META
    from daecore.retrieval.strategy import describe_strategy, select_index_strategy

    config = _load_config(args)
    db_path = config.index_path
    if not db_path.exists():
        print("ERROR: no index. Run `daecore refresh` first.", file=sys.stderr)
        return exit_codes.FAILED

    conn = storage.open_db(str(db_path))
    try:
        n = storage.get_chunk_count(conn)
        model = storage.get_meta(conn, 'embedder_model')
        dim = storage.get_meta(conn, 'embedder_dim')
        schema_version = storage.get_meta(conn, 'schema_version')
        indexed_at = storage.get_meta(conn, 'indexed_at')
        last_index_duration_ms = storage.get_meta(conn, LAST_INDEX_DURATION_MS_META)

        # Show the resolved (config-or-env) reranker, not just the env
        # default — otherwise a daecore.toml override won't be visible here.
        meta_rows = [
            ('chunks', f"{n}"),
            ('embedder', f"{model} (dim={dim})"),
            ('reranker', config.reranker_model),
            ('schema', schema_version),
        ]
        if indexed_at:
            ago = time.time() - float(indexed_at)
            human = (
                f"{int(ago)}s ago" if ago < 60 else
                f"{int(ago/60)}m ago" if ago < 3600 else
                f"{int(ago/3600)}h ago" if ago < 86400 else
                f"{int(ago/86400)}d ago"
            )
            meta_rows.append(('indexed', human))
        meta_rows.append(('last index', _format_duration_ms(last_index_duration_ms)))

        term.header("daecore report stats", str(db_path), stream=sys.stdout)
        term.panel("index", meta_rows, stream=sys.stdout)

        rows = conn.execute(
            "SELECT source, COUNT(*) as n FROM chunks GROUP BY source ORDER BY n DESC"
        ).fetchall()
        if rows:
            term.header("by source", stream=sys.stdout)
            for r in rows:
                term.step('info', r['source'], detail=f"{r['n']}", stream=sys.stdout)

        # Zero chunks but the index file exists — the user ran refresh
        # but every source resolved to an empty set. Same hint as
        # cmd_refresh, surfaced here for users who hit `stats` first.
        if n == 0:
            term.step(
                'skip', "0 chunks indexed",
                detail="`[[sources]]` paths probably match nothing; "
                       "run `daecore refresh` to see resolved paths and globs",
                stream=sys.stdout,
            )

        strategy = select_index_strategy(n)
        term.header("strategy", str(strategy), stream=sys.stdout)
        term.step('info', describe_strategy(strategy), stream=sys.stdout)
        return exit_codes.OK
    finally:
        conn.close()


def cmd_warm(args):
    # Pre-download the resolved (config-or-env) models, not the env-time
    # defaults — otherwise users with a TOML LoRA config would download
    # bge-base unnecessarily and never download their LoRA.
    from daecore import storage, term
    from daecore.inference.comprehension_classifier import (
        CLASSIFIER_BUNDLE,
        _classifier_bundle_dir,
        _classifier_staged_ok,
    )
    from daecore.inference.warm import (
        models_already_warm,
        record_warm,
        warm_classifier,
        warm_embedder,
        warm_reranker,
    )
    config = _load_config(args)
    embedder = config.embedder_model
    reranker = config.reranker_model
    term.header('daecore runtime warm', 'pre-download model bundles', stream=sys.stdout)
    # `cmd_setup` runs the same allow-list check that `make_embedder` /
    # `make_reranker` enforce at runtime. Without it, a user with
    # `DAECORE_EMBED_MODEL=evil/typosquat` would download a malicious
    # model at setup time before the runtime guard had a chance to fire.
    try:
        storage._check_model_allowed(
            embedder, storage.ALLOWED_EMBEDDER_MODELS, 'embedder',
        )
        storage._check_model_allowed(
            reranker, storage.ALLOWED_RERANKER_MODELS, 'reranker',
        )
    except ValueError as e:
        term.step('fail', 'model not allowed', detail=str(e), stream=sys.stdout)
        print(f"ERROR: {e}", file=sys.stderr)
        return exit_codes.FAILED
    def _classifier_staged() -> bool:
        try:
            return _classifier_staged_ok(_classifier_bundle_dir(), CLASSIFIER_BUNDLE)
        except Exception:  # noqa: BLE001 — an unresolvable bundle dir means "not staged"
            return False

    # Skip the cold load entirely only when ALL bundles are present. The
    # classifier is part of "warm" now (the doctor remediation points users
    # here), so its staged state gates the skip alongside the embedder/reranker
    # cache — the configured model id is the version key, so a model change
    # re-warms.
    emb_rer_warm = models_already_warm(embedder, reranker)
    clf_staged = _classifier_staged()
    if emb_rer_warm and clf_staged:
        term.step('skip', 'embedder', detail=f'{embedder} (cached)', stream=sys.stdout)
        term.step('skip', 'reranker', detail=f'{reranker} (cached)', stream=sys.stdout)
        term.step('skip', 'classifier',
                  detail='comprehension-classifier (cached)', stream=sys.stdout)
        term.summary('models already warm -- nothing to download', stream=sys.stdout)
        return exit_codes.OK
    t0 = time.perf_counter()
    # A cold first warm downloads the model bundle over the network and then
    # cold-loads it — seconds to minutes with nothing to show. Spin a live
    # indicator so the wait never reads as a hang; term.task renders the
    # ✓/✗ result line itself (no separate term.step needed).
    if emb_rer_warm:
        term.step('skip', 'embedder', detail=f'{embedder} (cached)', stream=sys.stdout)
        term.step('skip', 'reranker', detail=f'{reranker} (cached)', stream=sys.stdout)
    else:
        try:
            with term.task('embedder', stream=sys.stdout) as t:
                warm_embedder(embedder)
                t.stop(detail=str(embedder))
        except Exception as e:
            # term.task already rendered the ✗ line on the raised exception;
            # surface the actionable error detail on stderr.
            print(f"  embedder download failed: {e}", file=sys.stderr)
            return exit_codes.FAILED
        try:
            with term.task('reranker', stream=sys.stdout) as t:
                warm_reranker(reranker)
                t.stop(detail=str(reranker))
        except Exception as e:
            print(f"  reranker download failed: {e}", file=sys.stderr)
            return exit_codes.FAILED
        record_warm(embedder, reranker)
    # The classifier stages even when embedder/reranker were already cached, and
    # it is fail-soft (degrades to deterministic stamping) — a staging failure is
    # a visible WARN, never a hard warm failure.
    if clf_staged:
        term.step('skip', 'classifier',
                  detail='comprehension-classifier (cached)', stream=sys.stdout)
    else:
        with term.task('classifier', stream=sys.stdout) as t:
            warm_classifier(config)
            if _classifier_staged():
                t.stop(detail='comprehension-classifier')
            else:
                t.stop('fail', detail='staging failed (facet stamping degraded)')
                print("  classifier staging failed -- facet stamping will be "
                      "degraded until `daecore runtime warm` succeeds with network access",
                      file=sys.stderr)
    term.summary('models cached -- first query will be fast',
                 elapsed=term._fmt_secs(time.perf_counter() - t0), stream=sys.stdout)
    return exit_codes.OK

def cmd_explain(args):
    """Explain why Daecore retrieved each result for a query."""
    from daecore.agentic import explain_query, render_explain_markdown
    from daecore.cli.explain_commands import cmd_explain_memory
    from daecore.memory import MemoryStore

    config = _load_config(args)
    if str(args.query).startswith('mem_') and MemoryStore(config).get(args.query) is not None:
        return cmd_explain_memory(args)
    try:
        report = explain_query(
            config,
            args.query,
            source=args.source,
            top_k=args.top_k,
            threshold=args.threshold,
            pipeline=args.pipeline,
        )
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return exit_codes.FAILED
    if args.format == 'json':
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_explain_markdown(report))
    return 0 if not report.get('error') else 1


def cmd_oci_report(args):
    """Render the coordinate-ranking counterfactual report from the query log."""
    from datetime import datetime, timedelta

    from daecore.observability.oci_report import (
        analyze_entries,
        join_engagement,
        render_engagement,
        render_report,
    )
    from daecore.observability.query_log import read_entries

    days = max(1, int(getattr(args, 'days', 7) or 7))
    since = datetime.now(UTC) - timedelta(days=days)
    entries, _total = read_entries(since=since)
    tool = getattr(args, 'tool', None)
    if tool:
        entries = [e for e in entries if e.get('tool') == tool]
    stats = analyze_entries(entries)
    label = f"last {days}d" + (f", tool={tool}" if tool else "")
    out = render_report(stats, window_label=label)

    if stats['with_layers']:
        config = _load_config(args)

        def _content_for(chunk_ids):
            # Fail-soft: the engagement section is an enhancement to the
            # report, never a dependency — a missing or schema-stale index
            # must not discard the already-computed stats above.
            try:
                from daecore.storage.index_generations import index_exists
                if not index_exists(config.index_path):
                    return {}
                from daecore import storage
                conn = storage.open_db(str(config.index_path))
                try:
                    ids = list(chunk_ids)
                    found: dict[str, str] = {}
                    for start in range(0, len(ids), 500):
                        batch = ids[start:start + 500]
                        placeholders = ','.join('?' * len(batch))
                        for row in conn.execute(
                            f'SELECT id, content FROM chunks WHERE id IN ({placeholders})',
                            batch,
                        ):
                            found[row['id']] = row['content'] or ''
                    return found
                finally:
                    conn.close()
            except Exception:  # noqa: BLE001
                return {}

        engagement = join_engagement(entries, _content_for)
        out += "\n" + "\n".join(render_engagement(engagement))

    print(out)
    return exit_codes.OK


def cmd_routing_report(args):
    """Render the routing / adoption report from the query log."""
    from datetime import datetime, timedelta

    from daecore.observability.query_log import read_entries
    from daecore.observability.routing_report import (
        build_routing_report,
        render_routing_report,
    )

    days = max(0, int(getattr(args, 'days', 0) or 0))
    since = None
    label = 'all logged'
    if days > 0:
        since = datetime.now(UTC) - timedelta(days=days)
        label = f'last {days}d'
    entries, _total = read_entries(since=since)
    print(render_routing_report(build_routing_report(entries), window_label=label))
    return exit_codes.OK


def cmd_observability_reset(args):
    """Clear the query log (telemetry reset). Wraps query_log.truncate()."""
    from daecore.observability.query_log import log_path, truncate

    path = log_path()
    if truncate():
        print(f'daecore: query log cleared ({path})')
        return exit_codes.OK
    # truncate() already printed the OSError detail to stderr.
    print(f'daecore: failed to clear query log ({path})', file=sys.stderr)
    return exit_codes.FAILED
