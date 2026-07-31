"""The memory map command and its inventory/listing rendering."""
from __future__ import annotations

import sys
import textwrap

from daecore import term
from daecore.cli import exit_codes, machine


def cmd_memory_map(args):
    """Report a generated-memory inventory, or list records matching filters.

    No filters/flags renders the current coordinate dashboard; any of
    --type/--tier/--attention/--workspace/--flagged/--all switches to a
    filtered record listing. Does not duplicate `memory budget` (size/cap),
    `memory graph` (coactivation), or `report stats` (index health) — see
    daecore.memory.inventory's module docstring.
    """
    import daecore.cli.memory_commands as _pkg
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
