"""The memory map command and its inventory/listing rendering."""
from __future__ import annotations

import sys
import textwrap

from daecore import term
from daecore.cli import exit_codes, machine


def cmd_memory_map(args):
    """Report a generated-memory inventory, or list records matching filters.

    No filters/flags renders the current coordinate dashboard — composition,
    working-cap budget, coactivation graph, retrieval activity; any of
    --type/--tier/--attention/--workspace/--flagged/--all switches to a
    filtered record listing. The one memory-inspection verb: the budget and
    graph sections absorbed the retired `memory budget` / `memory graph`
    leaves. Index health stays with `reports stats`.
    """
    import daecore.cli.memory_commands as _pkg
    from daecore.memory import memory_budget_report, memory_graph_report
    from daecore.memory.inventory import filter_memory_records, memory_inventory_report
    from daecore.observability.query_log import summarize_retrieval_activity

    config = _pkg._load_config(args)
    store = _pkg._memory_store(args)
    filters_requested = bool(
        args.type or args.tier or args.attention or args.workspace
        or args.flagged or args.all
    )

    if not filters_requested:
        def _build_dashboard_report():
            records = store.list_records(include_inactive=True)
            edges = store.list_edges()
            report = memory_inventory_report(
                records,
                index_path=config.index_path,
                store_path=getattr(getattr(store, 'backend', None), 'store_path', None),
            )
            report['retrieval_activity'] = summarize_retrieval_activity()
            report['budget'] = memory_budget_report(records, edges)
            report['graph'] = memory_graph_report(records, edges)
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
    projection = report['projection']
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

    safety = current['safety']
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
    current = report['current']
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

    # Working-cap budget + coactivation graph (absorbed from the retired
    # `memory budget` / `memory graph` verbs).
    budget = report['budget']
    graph = report['graph']
    out.extend([
        '',
        '  ' + term.style(
            f'BUDGET{section_separator}GRAPH', 'bold', stream=stream,
        ),
    ])
    tiers = budget['tiers']
    budget_rows: list[tuple[str, str]] = [(
        'Working caps',
        separator.join(
            f"{tier} {detail['working_count']:,}/{detail['working_cap']:,}"
            for tier, detail in sorted(tiers.items())
        ),
    )]
    over = sum(int(detail['over_working_cap']) for detail in tiers.values())
    if over:
        evictable = sum(
            int(detail['evictable_over_working_cap'])
            for detail in tiers.values()
        )
        protected = sum(
            int(detail['protected_over_working_cap'])
            for detail in tiers.values()
        )
        budget_rows.append((
            'Cap pressure',
            separator.join([
                f'{over:,} over cap',
                f'{evictable:,} evictable',
                f'{protected:,} protected',
            ]),
        ))
    clusters = graph['clusters']
    cluster_note = (
        f'{len(clusters):,} clusters '
        f'(largest {max(cluster["size"] for cluster in clusters):,})'
        if clusters else 'no clusters'
    )
    budget_rows.append((
        'Coactivation',
        separator.join([
            f"{int(graph['edge_count']):,} durable edges",
            cluster_note,
        ]),
    ))
    budget_label_width = max(len(label) for label, _value in budget_rows)
    for label, value in budget_rows:
        _append_inventory_row(
            out,
            label,
            value,
            stream=stream,
            width=width,
            label_width=budget_label_width,
            separator=separator,
        )

    retrieval = report['retrieval_activity']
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
    usage = report['usage']
    lifecycle = report['lifecycle']
    current_usage = usage['current']
    retained_usage = usage['retained']
    newest = (temporal.get('newest_created_at') or '')[:10] or '(none)'
    correction_results = int(lifecycle['current_correction_results'])
    linked_revisions = int(lifecycle['retired_with_successor'])
    retained_records = int(retained_usage['records'])
    activity_rows: list[tuple[str, str]] = [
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
    ]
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
