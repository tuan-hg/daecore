"""Stats, ingestion, explain, and telemetry reports."""
from __future__ import annotations

import sys
import time
from dataclasses import asdict
from datetime import UTC

from daecore import term
from daecore.cli import data, exit_codes
from daecore.term import format_duration_ms_with_seconds

_INGESTION_JSON_SCHEMA = 2
_INGESTION_ANOMALY_LIMIT = 50


def _format_duration_ms(raw: str | float | None) -> str:
    return format_duration_ms_with_seconds(raw, placeholder='?')


def _daecore_version() -> str:
    # ``daecore.__version__`` already owns the installed-package/source-tree
    # fallback; importlib.metadata alone reports ``unknown`` on source runs.
    from daecore import __version__

    return __version__


def _resolve_modes() -> dict:
    """Active retrieval feature flags, normalised exactly as the searcher
    normalises them (see retrieval.searcher) so the report matches runtime."""
    from daecore import envconf
    from daecore.retrieval import oci_ranker

    oci = (envconf.get('DAECORE_OCI_RANK_MODE') or 'on').lower()
    if oci not in oci_ranker.MODES:
        oci = 'on'
    rerank_raw = (envconf.get('DAECORE_RERANK_MODE') or '').lower()
    rerank = 'replace' if rerank_raw == 'replace' else 'off'
    return {
        'oci_rank': oci,
        'facet_weight': oci_ranker.Coefficients().facet_match,
        'rerank': rerank,
        'paraphrase_route': bool(envconf.get('DAECORE_PARAPHRASE_ROUTE')),
    }


def _classifier_identity() -> str | None:
    """Which classifier bundle would load, or None if none would.

    The classifier is the third model in the stack, so it reports a model
    identity like the embedder and reranker rather than only a yes/no. The
    answer comes from the classifier module, which owns the override-vs-staged
    precedence — re-deriving that rule here would agree only by coincidence.
    """
    from daecore.inference import classifier

    return classifier.resolved_model_identity()


def _gather_capability(
    args,
    *,
    config=None,
    profile=None,
    config_error: Exception | None = None,
) -> dict:
    """The machine capability payload: version, models, modes, index facts.

    The two EXPECTED fallible legs (config load, index read) degrade into
    ``config_error`` / ``index_error`` fields on a success envelope — a
    malformed toml or an unreadable index is a reportable state, not a
    failed report.
    """
    from daecore import storage
    from daecore.cli.common import _load_config
    from daecore.inference import classifier
    from daecore.paths import home

    info: dict = {
        'version': _daecore_version(),
        'home': str(home()),
        'classifier_available': classifier.available(),
        'classifier': _classifier_identity(),
        'modes': _resolve_modes(),
        'embedder': None,
        'reranker': None,
        'index': None,
    }
    if config_error is not None:
        info['config_error'] = str(config_error)
        return info
    if config is None:
        try:
            config = _load_config(args)
        except Exception as exc:  # noqa: BLE001 — the report must work without a workspace
            info['config_error'] = str(exc)
            return info
    info['embedder'] = config.embedder_model
    info['reranker'] = config.reranker_model
    try:
        if profile is None:
            profile = storage.read_index_profile(config.index_path)
        if profile.exists:
            info['index'] = {
                'schema': profile.schema_version,
                'chunks': profile.chunk_count,
                'embedder_dim': profile.embedder_dim,
                'indexed_at': profile.indexed_at,
            }
    except Exception as exc:  # noqa: BLE001 — an unreadable index is a valid state
        info['index_error'] = str(exc)
    return info


_STATS_JSON_SCHEMA = 1


def _retrieval_rows(modes: dict, classifier_available: bool) -> list[tuple[str, str]]:
    """The retrieval-behavior panel rows: effective VALUES, not field names.

    Shared by the indexed and the zero-state legs so the two renderings of the
    same facts cannot drift — `modes` is a mapping, and iterating it yields
    keys, which is how a panel ends up printing `oci_rank, facet_weight`
    instead of the behavior an operator asked about.
    """
    oci_mode = modes['oci_rank']
    rerank_mode = modes['rerank']
    return [
        (
            'oci rank',
            f"on (facet +{modes['facet_weight']:g})" if oci_mode == 'on' else oci_mode,
        ),
        ('rerank', 'off (fused order)' if rerank_mode == 'off' else rerank_mode),
        ('paraphrase route', 'on' if modes['paraphrase_route'] else 'off'),
        ('classifier', 'available' if classifier_available else 'opt-in (unset)'),
    ]


def _render_capability_panel(facts: dict) -> None:
    """Print the install-capability facts absorbed from the retired `report info`.

    Reads the same captured facts the machine leg emits, so the two renderings
    cannot drift or repeat discovery. Every field is optional by construction
    — a degraded leg reports itself rather than aborting the panel.
    """
    term.header('Install', stream=sys.stdout)
    term.step('info', 'version', detail=str(facts.get('version') or 'unknown'),
              stream=sys.stdout)
    term.step('info', 'home', detail=str(facts.get('home') or 'unknown'),
              stream=sys.stdout)
    for label, key in (
        ('embedder', 'embedder'),
        ('reranker', 'reranker'),
        ('classifier', 'classifier'),
    ):
        value = facts.get(key)
        if value:
            term.step('info', label, detail=str(value), stream=sys.stdout)
    if not facts.get('classifier'):
        term.step('info', 'classifier', detail='not staged (opt-in)',
                  stream=sys.stdout)
    modes = facts.get('modes')
    if modes:
        term.panel(
            'retrieval',
            _retrieval_rows(modes, bool(facts.get('classifier_available'))),
            stream=sys.stdout,
        )
    if facts.get('config_error'):
        term.step('warn', 'config', detail=str(facts['config_error']),
                  stream=sys.stdout)


def cmd_stats(args):
    import daecore.cli.retrieval_commands as _pkg
    from daecore import storage
    from daecore.retrieval.strategy import (
        assess_index_scale,
        describe_strategy,
        select_index_strategy,
    )

    if getattr(args, 'json', False):
        # The machine leg keeps the degrade contract the retired `report
        # info --json` carried: expected fallible legs become fields on a
        # success envelope; an UNEXPECTED fault becomes one versioned error
        # object, never prose.
        from daecore.cli import machine
        try:
            payload = _gather_capability(args)
        except Exception as e:  # noqa: BLE001 — envelope, never a raw traceback
            machine.emit_error(str(e), schema_version=_STATS_JSON_SCHEMA)
            return exit_codes.FAILED
        machine.emit_success(payload, schema_version=_STATS_JSON_SCHEMA)
        # Envelope `ok` and the exit code answer DIFFERENT questions, the way
        # `doctor --json` already splits them: `ok: true` means the report was
        # produced (a fresh install is a valid machine state, so `index: null`
        # is a field, never an error envelope), while the exit code reports
        # whether the state described is healthy. Without this, a CI caller
        # keying on the exit code got 0 from `--json` and non-zero from the
        # human leg for byte-identical state.
        degraded = (
            payload.get('index') is None
            or 'index_error' in payload
            or 'config_error' in payload
        )
        return exit_codes.FAILED if degraded else exit_codes.OK

    try:
        config = _pkg._load_config(args)
    except Exception as exc:  # noqa: BLE001 — capability reporting must degrade
        capability = _gather_capability(args, config_error=exc)
        _render_capability_panel(capability)
        term.summary('stats report ready', stream=sys.stdout)
        return exit_codes.OK
    profile = storage.read_index_profile(config.index_path)
    capability = _gather_capability(args, config=config, profile=profile)
    db_path = profile.resolved_index_path
    if not profile.exists:
        # A fresh install is exactly when an operator needs the capability
        # facts the retired `report info` gave them — version, home, models,
        # active modes. Withholding those behind the missing index would make
        # this view unreachable on the install it is most useful for, so the
        # panel renders first and the absent index is reported as the one
        # actionable finding (still a non-zero exit: it IS actionable).
        _render_capability_panel(capability)
        # stdout is block-buffered when redirected while stderr is not, so the
        # flush keeps the panel ahead of the refusal for anyone watching both.
        sys.stdout.flush()
        term.step('fail', 'no index', detail='nothing has been indexed yet', stream=sys.stderr)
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

    # Show the authority-resolved reranker, not just the package default.
    meta_rows = [
        ('generation', str(profile.generation) if profile.generation is not None else 'legacy'),
        ('chunks', f"{n}"),
        ('embedder', f"{model} (dim={dim})"),
        ('index config hash', config_hash or '(unstamped)'),
        ('reranker', str(capability['reranker'])),
        # The classifier is the third model in the stack; it reported only a
        # yes/no in the retrieval panel below while its two siblings named
        # themselves here.
        ('classifier', capability['classifier'] or 'not staged (opt-in)'),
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

    term.header('Install', stream=sys.stdout)
    term.step('info', 'version', detail=str(capability['version']), stream=sys.stdout)
    term.step('info', 'home', detail=str(capability['home']), stream=sys.stdout)
    term.header("Index statistics", str(db_path), stream=sys.stdout)
    term.panel("index", meta_rows, stream=sys.stdout)
    if schema_stale:
        term.step(
            'warn',
            'index migration required',
            detail='run `daecore refresh --all`',
            stream=sys.stdout,
        )

    # Active retrieval behavior (absorbed from the retired `report info`):
    # the flags resolve through the same accessors the searcher uses, so the
    # panel reflects effective behavior rather than raw environment strings.
    term.panel(
        'retrieval',
        _retrieval_rows(
            capability['modes'],
            bool(capability['classifier_available']),
        ),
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
                detail='`daecore reports stats --verbose` lists all',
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


def _read_ingestion_payload(
    config,
    *,
    workspace: str | None,
    source_path: str | None,
    full: bool = False,
):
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
        entries_truncated = False
        if source_path is not None:
            for summary in summaries:
                entries.extend(
                    storage.read_ingestion_report_entries(
                        conn,
                        workspace_id=summary.workspace_id,
                        source_path=source_path,
                    )
                )
            entry_scope = "path"
            entry_limit = None
        elif full:
            for summary in summaries:
                entries.extend(storage.read_ingestion_report_entries(
                    conn,
                    workspace_id=summary.workspace_id,
                ))
            entry_scope = "all"
            entry_limit = None
        else:
            entries, entries_truncated = storage.read_ingestion_report_anomalies(
                conn,
                workspace_id=workspace,
                limit=_INGESTION_ANOMALY_LIMIT,
            )
            entry_scope = "anomalies"
            entry_limit = _INGESTION_ANOMALY_LIMIT
    finally:
        conn.close()
    return {
        "generation": profile.generation,
        "index_path": str(profile.resolved_index_path),
        "summaries": [asdict(summary) for summary in summaries],
        "entries": [asdict(entry) for entry in entries],
        "entry_scope": entry_scope,
        "entry_limit": entry_limit,
        "entries_truncated": entries_truncated,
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
            full=bool(getattr(args, "all", False)),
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
        term.header(
            "file attention" if payload["entry_scope"] == "anomalies" else "file evidence",
            stream=sys.stdout,
        )
        for entry in payload["entries"]:
            label = f"{entry['entry_kind']} {entry['source_path']}"
            detail = f"{entry.get('stage') or entry.get('parser_disposition') or '-'}: "
            detail += entry["reason"]
            term.step(
                "warn" if payload["entry_scope"] == "anomalies" else "info",
                label,
                detail=detail,
                stream=sys.stdout,
            )
        if payload["entries_truncated"]:
            term.step(
                "info",
                "more files need attention",
                detail=(
                    f"showing the first {payload['entry_limit']}; use "
                    "--all for full evidence or --path to inspect one file"
                ),
                stream=sys.stdout,
            )
    term.summary("ingestion report verified", stream=sys.stdout)
    return exit_codes.OK


def cmd_explain(args):
    """Explain why Daecore retrieved each result for a query."""
    import daecore.cli.retrieval_commands as _pkg
    from daecore.agentic import explain_query, render_explain_markdown
    from daecore.cli.explain_commands import cmd_explain_memory
    from daecore.memory.store import MemoryStore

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
        term.fix_hint('daecore reports explain --help', stream=sys.stderr)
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


def _telemetry_window(args, *, default_days: int):
    """The `reports telemetry` window and the label naming it.

    ONE meaning of `--days` across both views: a typed 0 is "no window, show
    everything logged". The views differ only in their DEFAULT — 7 days for
    `--oci`, all history for `--routing`, as the flag's help says — never in
    what a typed value means.

    That was not true before. Both views resolved the flag with `days or
    <default>`, which cannot tell "not given" from "given as 0", so an
    explicit `--days 0` reported a WEEK on the OCI view and the whole log on
    the routing view: the same flag, on the same verb, meaning opposite
    things, silently.

    Negative values never arrive here — `cmd_telemetry_report` refuses them
    before routing, so this needs no clamp and cannot invent a meaning for
    one.
    """
    from datetime import datetime, timedelta

    requested = getattr(args, 'days', None)
    days = default_days if requested is None else int(requested)
    if days == 0:
        return None, 'all logged'
    return datetime.now(UTC) - timedelta(days=days), f'last {days}d'


def _render_oci_telemetry(args):
    """Render the coordinate-ranking counterfactual report from the query log."""
    import daecore.cli.retrieval_commands as _pkg
    from daecore.observability.oci_report import (
        analyze_entries,
        join_engagement,
        render_engagement,
        render_report,
    )
    from daecore.observability.query_log import read_entries

    since, window_label = _telemetry_window(args, default_days=7)
    entries, _total = read_entries(
        since=since,
        include_archive=bool(getattr(args, 'include_archive', False)),
    )
    tool = getattr(args, 'tool', None)
    if tool:
        entries = [e for e in entries if e.get('tool') == tool]
    stats = analyze_entries(entries)
    label = window_label + (f", tool={tool}" if tool else "")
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


def _render_routing_telemetry(args):
    """Render the routing / adoption report from the query log."""
    from daecore.observability.query_log import read_entries
    from daecore.observability.routing_report import (
        build_routing_report,
        render_routing_report,
    )

    since, label = _telemetry_window(args, default_days=0)
    entries, _total = read_entries(
        since=since,
        include_archive=bool(getattr(args, 'include_archive', False)),
    )
    data.emit(render_routing_report(build_routing_report(entries), window_label=label))
    return exit_codes.OK


def _reset_telemetry(args):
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


def _telemetry_flags_outside_mode(args) -> tuple[list[str], str, str] | None:
    """The window flags the chosen `reports telemetry` mode cannot honour.

    `--days` narrows a view's window, `--tool` filters the OCI view's rows,
    and `--include-archive` widens a view into decrypted history; none has
    meaning for the log-clearing reset, and `--tool` has none for the
    routing view. Returns the offending flags, the mode they were paired
    with, and why that mode cannot honour them — or None when the combination
    is coherent.
    """
    if getattr(args, 'reset', False):
        offenders = [
            flag for flag, dest in (('--days', 'days'), ('--tool', 'tool'))
            if getattr(args, dest, None) is not None
        ]
        if getattr(args, 'include_archive', False):
            offenders.append('--include-archive')
        return (
            (offenders, 'reset', 'the reset clears the whole log; it takes no window')
            if offenders else None
        )
    if getattr(args, 'routing', False) and getattr(args, 'tool', None) is not None:
        return (['--tool'], 'routing', 'routing adoption is reported across all tools')
    return None


def cmd_telemetry_report(args):
    """`reports telemetry` — query-log tuning views and the telemetry reset.

    One verb, three modes (the parser requires exactly one): ``--oci`` for the
    coordinate-ranking counterfactuals, ``--routing`` for composer-vs-facet
    recall adoption, ``--reset`` to clear the query log. The reset mode is
    leaf-blocked while a lifecycle sentinel holds Daecore off (see
    ``parser.dispatch._disabled_blocked_leaf``) — it erases exactly the
    evidence an operator may be preserving.

    Collapsing three verbs into one moded verb puts every flag on every mode's
    command line, so the window flags are checked against the chosen mode here
    rather than silently ignored: an operator who typed `--reset --days 7`
    expecting a bounded purge learns the window did nothing, instead of
    believing it was honoured.
    """
    misapplied = _telemetry_flags_outside_mode(args)
    if misapplied:
        flags, mode, why = misapplied
        term.step(
            'fail', f'{", ".join(flags)} does not apply to --{mode}',
            detail=why, stream=sys.stderr,
        )
        term.fix_hint(f'daecore reports telemetry --{mode}', stream=sys.stderr)
        return exit_codes.USAGE
    # Checked SECOND, and phrased separately. A negative window is a bad
    # VALUE, not a flag in the wrong mode — `--days` applies perfectly well to
    # the view that was chosen. Running it after the mode check also keeps
    # `--reset --days -5` answering about `--reset`, the mode actually typed,
    # instead of naming a view the operator never asked for.
    days = getattr(args, 'days', None)
    if days is not None and int(days) < 0:
        term.step(
            'fail', f'--days cannot be negative (got {days})',
            detail='a window is a count of days; use 0 for the whole log',
            stream=sys.stderr,
        )
        return exit_codes.USAGE
    if getattr(args, 'reset', False):
        return _reset_telemetry(args)
    from daecore.observability.telemetry_seal import TelemetrySealError

    try:
        if getattr(args, 'routing', False):
            return _render_routing_telemetry(args)
        return _render_oci_telemetry(args)
    except TelemetrySealError as exc:
        term.step(
            'fail',
            'telemetry archive could not be read',
            detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore doctor --deep', stream=sys.stderr)
        return exit_codes.FAILED
