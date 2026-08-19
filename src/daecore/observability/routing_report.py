"""Adoption / routing report over the query log.

Summarizes HOW agents reach for evidence, broken down by `agent_runtime`.
Read-only over the existing `queries.jsonl`; no capture change.

There is one relevance recall (`recall`) plus two browse surfaces
(`recall_timeline`, `recall_history`), so routing is no longer a choice
between tools. What an agent still chooses is the `focus` it states:

  - focus_share      = recall calls with `focus_explicit` / recall calls.
                       "Declared what kind of evidence was wanted."
  - browse_share     = timeline + history / total. "Asked for chronology or
                       continuity instead of relevance."

Focus is presentation only — it never changes which evidence is returned —
so this measures declared intent, never retrieval quality.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import UTC
from typing import Any

# The single relevance recall. Everything focus-related is scoped to it.
RECALL_TOOLS = frozenset({'recall'})
# Browse surfaces: chronology and recent continuity, neither focus-bearing.
BROWSE_TOOLS = frozenset({'recall_timeline', 'recall_history'})


def _share(n: int, d: int) -> float:
    return (n / d) if d else 0.0


def build_routing_report(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate routing counts from query-log entries. One pass, no IO."""
    total = 0
    recall_calls = 0
    explicit_focus = 0
    browse = 0
    per_tool: Counter = Counter()
    per_focus: Counter = Counter()
    per_agent: dict[str, dict] = defaultdict(
        lambda: {
            'total': 0, 'recall': 0, 'explicit_focus': 0, 'browse': 0,
            'tools': Counter(),
        }
    )
    per_day: dict[str, dict] = defaultdict(lambda: {'total': 0, 'recall': 0})
    for e in entries:
        tool = e.get('tool')
        if not tool:
            continue
        is_recall = tool in RECALL_TOOLS
        is_browse = tool in BROWSE_TOOLS
        # A defaulted focus is not declared intent, so only the explicit
        # flag counts toward adoption; the resolved focus is still tallied
        # to show what the delivered packets actually looked like.
        stated = is_recall and bool(e.get('focus_explicit'))
        total += 1
        recall_calls += int(is_recall)
        explicit_focus += int(stated)
        browse += int(is_browse)
        per_tool[tool] += 1
        if is_recall:
            per_focus[str(e.get('recall_focus') or 'general')] += 1
        agent = e.get('agent_runtime') or 'unknown'
        a = per_agent[agent]
        a['total'] += 1
        a['recall'] += int(is_recall)
        a['explicit_focus'] += int(stated)
        a['browse'] += int(is_browse)
        a['tools'][tool] += 1
        day = (e.get('ts') or '')[:10]
        if day:
            per_day[day]['total'] += 1
            per_day[day]['recall'] += int(is_recall)

    return {
        'total': total,
        'recall_calls': recall_calls,
        'explicit_focus': explicit_focus,
        'browse': browse,
        'focus_share': _share(explicit_focus, recall_calls),
        'browse_share': _share(browse, total),
        'per_tool': dict(per_tool.most_common()),
        'per_focus': dict(per_focus.most_common()),
        'per_agent': {
            name: {
                'total': v['total'],
                'focus_share': _share(v['explicit_focus'], v['recall']),
                'browse_share': _share(v['browse'], v['total']),
                'top_tools': dict(v['tools'].most_common(5)),
            }
            for name, v in sorted(per_agent.items(), key=lambda kv: -kv[1]['total'])
        },
        'per_day': dict(sorted(per_day.items())),
    }


def render_routing_report(stats: dict[str, Any], *, window_label: str = '') -> str:
    total = stats['total']

    def pct(x: float, denominator: int | None = None) -> str:
        # An empty denominator has no share to report. Printing 0% for it
        # reads as a measured result — "agents never stated a focus" — when
        # the truth is that no call of that kind was logged at all.
        if denominator == 0:
            return 'n/a'
        return f'{x:.0%}'

    if total == 0:
        return 'Routing report — no logged recalls in window.'

    head = f'Routing / adoption — {window_label}'.rstrip(' —')
    recall_calls = stats['recall_calls']
    lines = [
        head,
        '',
        f'  {total} logged calls'
        + (f' over {len(stats["per_day"])} day(s)' if stats['per_day'] else ''),
        f'  stated focus       {pct(stats["focus_share"], recall_calls)} '
        f'({stats["explicit_focus"]}/{recall_calls})  — of relevance recalls',
        f'  browse share       {pct(stats["browse_share"], total)} '
        f'({stats["browse"]}/{total})  — timeline / history',
        '',
        '  by tool:',
    ]
    for tool, n in stats['per_tool'].items():
        tag = '  (recall)' if tool in RECALL_TOOLS else (
            '  (browse)' if tool in BROWSE_TOOLS else '')
        lines.append(f'    {tool:<26} {n:>5}  {pct(_share(n, total)):>4}{tag}')

    if stats['per_focus']:
        lines += ['', '  by resolved focus:']
        for focus, n in stats['per_focus'].items():
            lines.append(
                f'    {focus:<26} {n:>5}  {pct(_share(n, recall_calls)):>4}'
            )

    lines += ['', '  by agent runtime:']
    for name, a in stats['per_agent'].items():
        lines.append(
            f'    {name:<20} {a["total"]:>5} calls   focus {pct(a["focus_share"]):>4}   '
            f'browse {pct(a["browse_share"]):>4}')
    return '\n'.join(lines)


def main() -> int:
    import argparse
    from datetime import datetime, timedelta

    from daecore.observability import query_log

    ap = argparse.ArgumentParser(description='Routing/adoption report over the query log.')
    ap.add_argument('--days', type=int, default=0, help='only entries from the last N days (0 = all)')
    a = ap.parse_args()

    since = None
    label = 'all logged'
    if a.days > 0:
        since = datetime.now(UTC) - timedelta(days=a.days)
        label = f'last {a.days}d'
    entries, _ = query_log.read_entries(since=since)
    stats = build_routing_report(entries)
    print(render_routing_report(stats, window_label=label))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
