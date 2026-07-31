"""Stats, explain, OCI, routing, and observability-reset reports."""
from __future__ import annotations

import sys
import time
from datetime import UTC

from daecore import term
from daecore.cli import data, exit_codes
from daecore.term import format_duration_ms_with_seconds


def _format_duration_ms(raw: str | float | None) -> str:
    return format_duration_ms_with_seconds(raw, placeholder='?')


def cmd_stats(args):
    import daecore.cli.retrieval_commands as _pkg
    from daecore import storage
    from daecore.retrieval.strategy import (
        assess_index_scale,
        describe_strategy,
        select_index_strategy,
    )

    config = _pkg._load_config(args)
    profile = storage.read_index_profile(config.index_path)
    db_path = profile.resolved_index_path
    if not profile.exists:
        term.step('fail', 'no index', stream=sys.stderr)
        term.fix_hint('daecore refresh', stream=sys.stderr)
        term.summary('stats report failed', ok=False, stream=sys.stderr)
        return exit_codes.FAILED

    n = profile.chunk_count
    model = profile.embedder_model
    dim = profile.embedder_dim
    schema_version = profile.schema_version
    config_hash = profile.index_config_hash
    indexed_at = profile.indexed_at
    last_index_duration_ms = profile.last_index_duration_ms

    # Show the resolved (config-or-env) reranker, not just the env
    # default — otherwise a daecore.toml override won't be visible here.
    meta_rows = [
        ('generation', str(profile.generation) if profile.generation is not None else 'legacy'),
        ('chunks', f"{n}"),
        ('embedder', f"{model} (dim={dim})"),
        ('index config hash', config_hash or '(unstamped)'),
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

    if profile.source_counts:
        term.header("by source", stream=sys.stdout)
        for source, count in sorted(
            profile.source_counts.items(), key=lambda item: (-item[1], item[0])
        ):
            term.step('info', source, detail=f"{count}", stream=sys.stdout)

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
    scale = assess_index_scale(n)
    if scale.notice is not None:
        term.step('warn', 'scale evidence required', detail=scale.notice, stream=sys.stdout)
    term.summary('index statistics ready', stream=sys.stdout)
    return exit_codes.OK


def cmd_explain(args):
    """Explain why Daecore retrieved each result for a query."""
    import daecore.cli.retrieval_commands as _pkg
    from daecore.agentic import explain_query, render_explain_markdown
    from daecore.cli.explain_commands import cmd_explain_memory
    from daecore.memory import MemoryStore

    config = _pkg._load_config(args)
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
        term.step('fail', 'query cannot be explained', detail=str(e), stream=sys.stderr)
        term.fix_hint('daecore report explain --help', stream=sys.stderr)
        return exit_codes.FAILED
    if args.format != 'json' and report.get('error') == 'index_missing':
        term.step('fail', 'no index', stream=sys.stderr)
        term.fix_hint('daecore refresh', stream=sys.stderr)
        return exit_codes.FAILED
    if args.format != 'json' and report.get('error') == 'index_schema_mismatch':
        term.step(
            'warn', 'index schema mismatch', detail=report.get('detail'),
            stream=sys.stderr,
        )
        term.fix_hint('daecore refresh', stream=sys.stderr)
        return exit_codes.DRIFT
    if args.format == 'json':
        data.emit_json(report)
        if report.get('error') == 'index_schema_mismatch':
            return exit_codes.DRIFT
    else:
        data.emit(render_explain_markdown(report))
    return 0 if not report.get('error') else 1


def cmd_oci_report(args):
    """Render the coordinate-ranking counterfactual report from the query log."""
    from datetime import datetime, timedelta

    import daecore.cli.retrieval_commands as _pkg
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
        config = _pkg._load_config(args)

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

    data.emit(out)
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
    data.emit(render_routing_report(build_routing_report(entries), window_label=label))
    return exit_codes.OK


def cmd_observability_reset(args):
    """Clear the query log (telemetry reset). Wraps query_log.truncate()."""
    from daecore.observability.query_log import log_path, truncate

    path = log_path()
    if truncate():
        term.summary(f'query log cleared ({path})', stream=sys.stdout)
        return exit_codes.OK
    # truncate() already printed the OSError detail to stderr.
    term.step('fail', 'query log could not be cleared', detail=str(path), stream=sys.stderr)
    term.fix_hint('daecore doctor', stream=sys.stderr)
    term.summary('query log reset failed', ok=False, stream=sys.stderr)
    return exit_codes.FAILED
