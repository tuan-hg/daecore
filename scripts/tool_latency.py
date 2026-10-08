"""Measure MCP tool latency on one daemon, so two builds can be compared on one frozen home.

A run opens one authenticated MCP session to a daemon that is already serving, warms each case, then
times ``call_tool`` through receipt of the complete reply ``--repeat`` times. A case may follow its own
cursor for further pages: continuations are signed for one process, so they are never replayed across
runs. A failed call is recorded with its code and never timed as a sample. Compare two runs with
``compare``; percentiles are nearest-rank, so each reported value is one measured call.

    python scripts/tool_latency.py run --home <trial home> --url http://127.0.0.1:17424/mcp \\
        --cases cases.json --repeat 200 --warmup 5 --label baseline --out baseline.json
    python scripts/tool_latency.py compare baseline.json candidate.json --limit 1.25 --added-ms 10 --below-ms 50

Every case is a JSON object: ``{"name", "tool", "arguments", "pages"}`` (``pages`` defaults to 1).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from installation_verifier.receipt import distribution, percentile


def _load_cases(path: Path) -> list[dict[str, Any]]:
    cases = json.loads(path.read_text(encoding='utf-8'))
    names = [case['name'] for case in cases]
    if len(names) != len(set(names)):
        raise SystemExit('case names must be unique')
    return cases


async def _call(session, tool: str, arguments: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    started = time.perf_counter()
    result = await session.call_tool(tool, arguments)
    elapsed = (time.perf_counter() - started) * 1000.0
    text = result.content[0].text if result.content else ''
    try:
        body = json.loads(text)
    except ValueError:
        body = {}
    return elapsed, {
        'failed': bool(result.is_error), 'code': body.get('code') if isinstance(body, dict) else None,
        'bytes': len(text.encode('utf-8')), 'cursor': body.get('cursor') if isinstance(body, dict) else None,
        'items': len(body.get('items') or []) if isinstance(body, dict) else 0,
        'ids': [item.get('id') for item in body.get('items') or [] if isinstance(item, dict)][:20]
        if isinstance(body, dict) else [],
    }


async def _measure(session, case: dict[str, Any], *, repeat: int, warmup: int) -> dict[str, Any]:
    tool, arguments, pages = case['tool'], dict(case['arguments']), int(case.get('pages', 1))
    for _ in range(warmup):
        await _call(session, tool, arguments)
    per_page: list[list[float]] = [[] for _ in range(pages)]
    sizes: list[int] = []
    failures: dict[str, int] = {}
    first_ids: list[str] | None = None
    reached = [0] * pages
    for _ in range(repeat):
        page_arguments = dict(arguments)
        for page in range(pages):
            elapsed, reply = await _call(session, tool, page_arguments)
            if reply['failed']:
                failures[reply['code'] or 'error'] = failures.get(reply['code'] or 'error', 0) + 1
                break
            per_page[page].append(elapsed)
            reached[page] += 1
            sizes.append(reply['bytes'])
            if page == 0 and first_ids is None:
                first_ids = reply['ids']
            if not reply['cursor']:
                break
            page_arguments = {**arguments, 'cursor': reply['cursor']}
    return {
        'tool': tool, 'arguments': arguments, 'pages': pages,
        'latency_ms': [distribution(samples) | {'page': index + 1, 'reached': reached[index]}
                       for index, samples in enumerate(per_page)],
        'reply_bytes': {'p50': percentile([float(size) for size in sizes], 0.5),
                        'max': max(sizes) if sizes else None},
        'failures': failures, 'first_page_ids': first_ids or [],
    }


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from mcp.shared._httpx_utils import create_mcp_http_client

    from daecore.daemon.pidfile import daemon_attach_secret
    from daecore.daemon.ticket_auth import DaemonTicketAuth
    from daecore.relay_support.protocol import parse_host_port

    secret = daemon_attach_secret(Path(args.home) / 'daemon.pid')
    if not secret:
        raise SystemExit(f'the daemon serving {args.home} published no attach secret')
    auth = DaemonTicketAuth(secret, *parse_host_port(args.url))
    results: dict[str, Any] = {}
    async with (
        create_mcp_http_client(auth=auth) as http_client,
        streamable_http_client(args.url, http_client=http_client) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        for case in _load_cases(Path(args.cases)):
            results[case['name']] = await _measure(session, case, repeat=args.repeat, warmup=args.warmup)
            first = results[case['name']]['latency_ms'][0]
            print(f"{case['name']}: p50 {first['p50']} ms, p95 {first['p95']} ms, "
                  f"failures {sum(results[case['name']]['failures'].values())}", flush=True)
    return {'label': args.label, 'url': args.url, 'home': str(args.home), 'repeat': args.repeat,
            'warmup': args.warmup, 'python': sys.executable, 'cases': results}


def _verdict(old: float | None, new: float | None, *, failed: int, baseline_failed: int, new_path: bool,
             limit: float, added_ms: float, below_ms: float) -> tuple[str, str]:
    """One page's ratio cell and verdict; a verdict starting with NO fails the comparison."""
    if failed:
        return '', f'NO: {failed} failed calls'
    if new is None or (old is None and not new_path):
        return '', 'NO: unmeasured'
    if new_path:
        return 'new', 'new path'
    if baseline_failed:
        return '', f'NO: {baseline_failed} failed baseline calls'
    ratio, added = new / old, new - old
    if ratio <= limit:
        return f'{ratio:.2f}', 'yes'
    if old < below_ms and added <= added_ms:
        return f'{ratio:.2f}', f'yes, +{added:.1f} ms'
    return f'{ratio:.2f}', 'NO'


def _compare(baseline: Path, candidate: Path, limit: float, *, added_ms: float = 0.0, below_ms: float = 0.0,
             new_paths: tuple[str, ...] = ()) -> int:
    """Exit 1 unless every page of every case was measured on both sides and passes.

    A page passes when its candidate p95 is within ``limit`` times the baseline's or, where the baseline p95 is
    under ``below_ms``, adds at most ``added_ms``. A failed call or an unmeasured page fails the comparison. A
    case named in ``new_paths``, or one the baseline answered on no page, is a new path: the candidate is reported
    alone, still without failures.
    """
    before = json.loads(baseline.read_text(encoding='utf-8'))['cases']
    after = json.loads(candidate.read_text(encoding='utf-8'))['cases']
    rows = []
    for name in sorted(before.keys() | after.keys()):
        if name not in before or name not in after:
            rows.append((name, '-', '', '', '', f'NO: only in {"baseline" if name in before else "candidate"}'))
            continue
        old_pages, new_pages = before[name]['latency_ms'], after[name]['latency_ms']
        new_path = name in new_paths or (bool(old_pages) and all(page['p95'] is None for page in old_pages))
        # Every page either run expected is compared; a case with no pages at all is unmeasured.
        for index in range(max(len(old_pages), len(new_pages), 1)):
            old = None if new_path or index >= len(old_pages) else old_pages[index]['p95']
            new = new_pages[index]['p95'] if index < len(new_pages) else None
            ratio, verdict = _verdict(old, new, failed=sum(after[name].get('failures', {}).values()),
                                      baseline_failed=sum(before[name].get('failures', {}).values()),
                                      new_path=new_path, limit=limit, added_ms=added_ms, below_ms=below_ms)
            rows.append((name, index + 1, '' if old is None else old, '' if new is None else new, ratio, verdict))
    allowance = f' or +{added_ms:g} ms under {below_ms:g} ms' if added_ms else ''
    print(f'| Case | Page | p95 before (ms) | p95 after (ms) | Ratio | Within {limit:.2f}x{allowance} |')
    print('|---|---|---|---|---|---|')
    for row in rows:
        print('| ' + ' | '.join(str(cell) for cell in row) + ' |')
    return 1 if any(row[5].startswith('NO') for row in rows) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run')
    run.add_argument('--home', required=True, type=Path)
    run.add_argument('--url', required=True)
    run.add_argument('--cases', required=True, type=Path)
    run.add_argument('--repeat', type=int, default=200)
    run.add_argument('--warmup', type=int, default=5)
    run.add_argument('--label', required=True)
    run.add_argument('--out', required=True, type=Path)
    compare = commands.add_parser('compare')
    compare.add_argument('baseline', type=Path)
    compare.add_argument('candidate', type=Path)
    compare.add_argument('--limit', type=float, default=1.25)
    compare.add_argument('--added-ms', type=float, default=0.0,
                         help='a page whose baseline p95 is under --below-ms may instead add this much')
    compare.add_argument('--below-ms', type=float, default=0.0)
    compare.add_argument('--new', action='append', default=[], metavar='CASE',
                         help='a case whose baseline answers a different question; reported alone')
    args = parser.parse_args(argv)
    if args.command == 'compare':
        return _compare(args.baseline, args.candidate, args.limit, added_ms=args.added_ms,
                        below_ms=args.below_ms, new_paths=tuple(args.new))
    import anyio

    report = anyio.run(_run, args)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
