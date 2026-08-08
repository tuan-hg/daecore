"""Stats, ingestion, explain, OCI, routing, and observability reports."""
from __future__ import annotations

import sys
import time
from dataclasses import asdict
from datetime import UTC

from daecore import term
from daecore.cli import data, exit_codes
from daecore.term import format_duration_ms_with_seconds

_INGESTION_JSON_SCHEMA = 1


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

    # The stored schema is annotated against what THIS code expects — a bare
    # stored value forced the reader to cross-reference doctor to learn the
    # index predates the installed release.
    required_schema = str(storage.SCHEMA_VERSION)
    schema_row = str(schema_version) if schema_version is not None else '(unstamped)'
    schema_stale = (
        schema_version is not None and str(schema_version) != required_schema
    )
    if schema_stale:
        schema_row = f'{schema_version} (expected {required_schema})'

    # Show the resolved (config-or-env) reranker, not just the env
    # default — otherwise a daecore.toml override won't be visible here.
    meta_rows = [
        ('generation', str(profile.generation) if profile.generation is not None else 'legacy'),
        ('chunks', f"{n}"),
        ('embedder', f"{model} (dim={dim})"),
        ('index config hash', config_hash or '(unstamped)'),
        ('reranker', config.reranker_model),
        ('schema', schema_row),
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
    # The duration row names its unit ("build time") and is omitted when the
    # meta was never stamped — a bare `last index ?` next to `indexed 1d ago`
    # read as an unknown date.
    if last_index_duration_ms is not None:
        meta_rows.append(('build time', _format_duration_ms(last_index_duration_ms)))

    term.header("Index statistics", str(db_path), stream=sys.stdout)
    term.panel("index", meta_rows, stream=sys.stdout)
    if schema_stale:
        term.step(
            'warn',
            'index migration required',
            detail='run `daecore refresh --all`',
            stream=sys.stdout,
        )

    if profile.source_counts:
        term.header("by source", stream=sys.stdout)
        ranked = sorted(
            profile.source_counts.items(), key=lambda item: (-item[1], item[0])
        )
        # Cap the interactive listing: discovery-cascade workspaces carry
        # hundreds of sources and the full wall drowns the panel above it.
        shown = ranked if getattr(args, 'verbose', False) else ranked[:20]
        for source, count in shown:
            term.step('info', source, detail=f"{count}", stream=sys.stdout)
        omitted = len(ranked) - len(shown)
        if omitted > 0:
            term.step(
                'info',
                f'… +{omitted} more source(s)',
                detail='`daecore report stats --verbose` lists all',
                stream=sys.stdout,
            )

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


def _read_ingestion_payload(config, *, workspace: str | None, source_path: str | None):
    """Read and verify one current-generation report snapshot."""

    from daecore import storage

    profile = storage.read_index_profile(config.index_path)
    if not profile.exists:
        raise FileNotFoundError("no index; run `daecore refresh`")
    conn = storage.open_db(str(profile.resolved_index_path))
    try:
        if workspace is None and source_path is not None:
            workspace_ids = storage.read_ingestion_report_workspace_ids_for_path(
                conn,
                source_path,
            )
            summaries = []
            for workspace_id in workspace_ids:
                summaries.extend(storage.read_ingestion_report_summaries(
                    conn,
                    workspace_id=workspace_id,
                    verify=True,
                ))
        else:
            summaries = storage.read_ingestion_report_summaries(
                conn,
                workspace_id=workspace,
                verify=True,
            )
        if not summaries:
            if workspace is not None:
                raise ValueError(f"workspace {workspace!r} has no ingestion report")
            raise ValueError(f"path {source_path!r} has no ingestion evidence")
        entries = []
        if workspace is not None or source_path is not None:
            for summary in summaries:
                entries.extend(
                    storage.read_ingestion_report_entries(
                        conn,
                        workspace_id=summary.workspace_id,
                        source_path=source_path,
                    )
                )
    finally:
        conn.close()
    return {
        "generation": profile.generation,
        "index_path": str(profile.resolved_index_path),
        "summaries": [asdict(summary) for summary in summaries],
        "entries": [asdict(entry) for entry in entries],
    }


def cmd_ingestion_report(args) -> int:
    """Show the stored discovery, admission, and parser explanation."""

    import daecore.cli.retrieval_commands as _pkg
    from daecore.cli import machine

    machine_mode = bool(getattr(args, "json", False))
    try:
        config = _pkg._load_config(args)
        payload = _read_ingestion_payload(
            config,
            workspace=getattr(args, "workspace", None),
            source_path=getattr(args, "path", None),
        )
    except FileNotFoundError as exc:
        if machine_mode:
            machine.emit_error(
                str(exc),
                schema_version=_INGESTION_JSON_SCHEMA,
                code="index_missing",
            )
        else:
            term.step("fail", "no index", detail=str(exc), stream=sys.stderr)
            term.fix_hint("daecore refresh", stream=sys.stderr)
        return exit_codes.FAILED
    except ValueError as exc:
        if machine_mode:
            machine.emit_error(
                str(exc),
                schema_version=_INGESTION_JSON_SCHEMA,
                code="report_missing",
            )
        else:
            term.step(
                "fail",
                "ingestion report not found",
                detail=str(exc),
                stream=sys.stderr,
            )
        return exit_codes.FAILED
    except Exception as exc:  # noqa: BLE001 - preserve the machine envelope
        if machine_mode:
            machine.emit_error(str(exc), schema_version=_INGESTION_JSON_SCHEMA)
        else:
            term.step(
                "fail",
                "ingestion report could not be verified",
                detail=str(exc),
                stream=sys.stderr,
            )
            term.fix_hint("daecore doctor", stream=sys.stderr)
        return exit_codes.FAILED

    if machine_mode:
        machine.emit_success(payload, schema_version=_INGESTION_JSON_SCHEMA)
        return exit_codes.OK

    subtitle = (
        f"generation {payload['generation']}"
        if payload["generation"] is not None
        else "legacy index"
    )
    term.header("Ingestion report", subtitle, stream=sys.stdout)
    for summary in payload["summaries"]:
        term.panel(
            summary["workspace_id"],
            [
                ("admission candidates", str(summary["admission_candidates"])),
                ("admitted files", str(summary["admitted_files"])),
                ("rejected files", str(summary["rejected_files"])),
                ("flagged files", str(summary["flagged_files"])),
                ("walker exclusions", str(summary["walker_excluded"])),
                ("parser files", str(summary["parser_files"])),
                ("zero-chunk files", str(summary["zero_chunk_files"])),
                ("emitted chunks", str(summary["emitted_chunks"])),
                ("report hash", summary["report_sha256"] or "(incomplete)"),
            ],
            stream=sys.stdout,
        )
    if payload["entries"]:
        term.header("file evidence", stream=sys.stdout)
        for entry in payload["entries"]:
            label = f"{entry['entry_kind']} {entry['source_path']}"
            detail = f"{entry.get('stage') or entry.get('parser_disposition') or '-'}: "
            detail += entry["reason"]
            term.step("info", label, detail=detail, stream=sys.stdout)
    term.summary("ingestion report verified", stream=sys.stdout)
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
