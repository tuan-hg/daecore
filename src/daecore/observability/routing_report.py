"""Adoption / routing report over the query log.

Summarizes HOW agents reach for memory: how often they call a general composer
(`brief` / `prepare_agent_context`) versus a facet-specific recall, broken down
by `agent_runtime`. A high composer share means most traffic declares no facet
intent, so the coordinate-ranking facet axis stays null on those calls — an
adoption signal, not a ranking-quality one. Read-only over the existing
`queries.jsonl`; no capture change.

Two shares are reported because they answer different questions:
  - composer_share   = brief + prepare_agent_context / total. "Reached for the
                       broad composer instead of a targeted source."
  - facet_fire_share = the five facet recalls / total. "Actually exercised the
                       facet axis" (the subset that carries a query facet, so the
                       OCI facet_match coefficient can act).
Everything else (recall_memory, recall_handoffs, recall_research, …) is a
deliberate but facet-null choice — specific routing that still leaves the axis
dark.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

# Broad composers: the agent asked for a whole orientation packet, not a source.
COMPOSER_TOOLS = frozenset({'brief', 'prepare_agent_context'})
# The facet-routed recalls (see retrieval.oci_ranker / recall._register_facet_recall_tools):
# each carries a single query facet, so a call here is the only traffic where the
# facet_match axis is non-null and the facet coefficient can reorder.
FACET_TOOLS = frozenset({
    'recall_decisions', 'recall_constraints', 'recall_mechanism',
    'recall_procedure', 'recall_risks',
})


def _share(n: int, d: int) -> float:
    return (n / d) if d else 0.0


def build_routing_report(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate routing counts from query-log entries. One pass, no IO."""
    total = 0
    composer = 0
    facet = 0
    per_tool: Counter = Counter()
    per_agent: dict[str, dict] = defaultdict(
        lambda: {'total': 0, 'composer': 0, 'facet': 0, 'tools': Counter()})
    per_day: dict[str, dict] = defaultdict(lambda: {'total': 0, 'composer': 0})

    for e in entries:
        tool = e.get('tool')
        if not tool:
            continue
        is_composer = tool in COMPOSER_TOOLS
        is_facet = tool in FACET_TOOLS
        total += 1
        composer += int(is_composer)
        facet += int(is_facet)
        per_tool[tool] += 1
        agent = e.get('agent_runtime') or 'unknown'
        a = per_agent[agent]
        a['total'] += 1
        a['composer'] += int(is_composer)
        a['facet'] += int(is_facet)
        a['tools'][tool] += 1
        day = (e.get('ts') or '')[:10]
        if day:
            per_day[day]['total'] += 1
            per_day[day]['composer'] += int(is_composer)

    return {
        'total': total,
        'composer': composer,
        'facet': facet,
        'composer_share': _share(composer, total),
        'facet_fire_share': _share(facet, total),
        'per_tool': dict(per_tool.most_common()),
        'per_agent': {
            name: {
                'total': v['total'],
                'composer_share': _share(v['composer'], v['total']),
                'facet_fire_share': _share(v['facet'], v['total']),
                'top_tools': dict(v['tools'].most_common(5)),
            }
            for name, v in sorted(per_agent.items(), key=lambda kv: -kv[1]['total'])
        },
        'per_day': dict(sorted(per_day.items())),
    }


def render_routing_report(stats: dict[str, Any], *, window_label: str = '') -> str:
    total = stats['total']
    if total == 0:
        return 'Routing report — no logged recalls in window.'

    def pct(x: float) -> str:
        return f'{x:.0%}'

    head = f'Routing / adoption — {window_label}'.rstrip(' —')
    lines = [
        head,
        '',
        f'  {total} recall calls'
        + (f' over {len(stats["per_day"])} day(s)' if stats['per_day'] else ''),
        f'  composer share     {pct(stats["composer_share"])} '
        f'({stats["composer"]}/{total})  — brief / prepare_agent_context (no facet)',
        f'  facet-fire share   {pct(stats["facet_fire_share"])} '
        f'({stats["facet"]}/{total})  — calls that exercise the facet axis',
        '',
        '  by tool:',
    ]
    for tool, n in stats['per_tool'].items():
        tag = '  (composer)' if tool in COMPOSER_TOOLS else (
            '  (facet)' if tool in FACET_TOOLS else '')
        lines.append(f'    {tool:<26} {n:>5}  {pct(_share(n, total)):>4}{tag}')

    lines += ['', '  by agent runtime:']
    for name, a in stats['per_agent'].items():
        lines.append(
            f'    {name:<20} {a["total"]:>5} calls   composer {pct(a["composer_share"]):>4}   '
            f'facet-fire {pct(a["facet_fire_share"]):>4}')
    return '\n'.join(lines)


def main() -> int:
    import argparse
    import sys
    from datetime import datetime, timedelta, timezone

    from daecore.observability import query_log

    ap = argparse.ArgumentParser(description='Routing/adoption report over the query log.')
    ap.add_argument('--days', type=int, default=0, help='only entries from the last N days (0 = all)')
    a = ap.parse_args()

    since = None
    label = 'all logged'
    if a.days > 0:
        since = datetime.now(timezone.utc) - timedelta(days=a.days)
        label = f'last {a.days}d'
    entries, _ = query_log.read_entries(since=since)
    stats = build_routing_report(entries)
    print(render_routing_report(stats, window_label=label))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
