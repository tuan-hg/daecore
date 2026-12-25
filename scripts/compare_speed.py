"""Report when Daecore became slower over the last runs on ``main``.

    python scripts/compare_speed.py --repo OWNER/NAME

Every push measures the installed app on three hosted systems and keeps the numbers in a receipt.
Hosted machines differ in speed by half or more from one run to the next, so one slow run says
nothing. This compares the middle value of the newest runs with that of the runs before them, takes
out how much all of a system's measurements changed together, and reports a measurement only when it
became slower on at least two systems. A small change, or one on a single system, stays unseen.

Exit status 1 means that a measurement became slower; the lines say which and between which commits.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from statistics import median

import release_run

#: Replayed over past runs, these values gave no false report and found nine in ten of the measurements
#: that were made 1.5 times slower on purpose.
RECENT, BEFORE = 5, 20
SLOWER = 1.2
SYSTEMS = 2
#: How many runs to read for enough complete ones. A run that failed early left no receipt.
SEARCHED = 60

Run = dict[str, dict[str, float]]


def receipts(repo: str, run_id: int, token: str | None) -> Run | None:
    """Each system's middle value per measurement, or ``None`` when a system left no passing receipt."""
    wanted = {f'release-profile-receipt-{runner}': runner for runner in release_run.PROFILE_RUNNERS}
    found: Run = {}
    for artifact in release_run._pages(f'/repos/{repo}/actions/runs/{run_id}/artifacts', 'artifacts', token):
        runner = wanted.get(artifact['name'])
        if runner is None or artifact['expired']:
            continue
        with zipfile.ZipFile(io.BytesIO(release_run._fetch(artifact['archive_download_url'], token))) as archive:
            measured = json.loads(archive.read('release-receipt.json'))['measurements']
        found[runner] = {row['name']: row['p50'] for row in measured if row['p50'] is not None}
    return found if len(found) == len(wanted) else None


def history(repo: str, token: str | None) -> list[tuple[str, Run]]:
    """The newest complete runs of ``main`` with their commits, oldest first."""
    listed = release_run._pages(f'/repos/{repo}/actions/workflows/tests.yml/runs?branch=main&event=push&status=completed',
                                'workflow_runs', token)
    runs = list(islice(listed, SEARCHED))
    with ThreadPoolExecutor(8) as pool:
        read = pool.map(lambda run: receipts(repo, run['id'], token), runs)
        complete = [(run['head_sha'][:9], found) for run, found in zip(runs, read, strict=True) if found]
    return complete[:RECENT + BEFORE][::-1]


def changes(runs: list[Run]) -> dict[str, dict[str, tuple[float, float, float]]]:
    """Per measurement and system: the middle value before and now, and the change beyond the system's own."""
    found: dict[str, dict[str, tuple[float, float, float]]] = {}
    for system in release_run.PROFILE_RUNNERS:
        earlier, newest = ([run[system] for run in part] for part in (runs[:-RECENT], runs[-RECENT:]))
        middle = {}
        for name in set().union(*newest):
            old, new = ([run[name] for run in part if name in run] for part in (earlier, newest))
            # A measurement that is new, or was just removed, has nothing to compare yet.
            if len(old) > BEFORE // 2 and len(new) > RECENT // 2:
                middle[name] = median(old), median(new)
        if middle:
            machine = max(1.0, median(new / old for old, new in middle.values()))
            for name, (old, new) in middle.items():
                found.setdefault(name, {})[system] = old, new, new / old / machine
    return found


def slower(found: dict[str, dict[str, tuple[float, float, float]]]) -> list[str]:
    return sorted(name for name, systems in found.items()
                  if sum(change > SLOWER for *_, change in systems.values()) >= SYSTEMS)


def table(found: dict[str, dict[str, tuple[float, float, float]]]) -> list[str]:
    runners = list(release_run.PROFILE_RUNNERS)
    rows = ['| Milliseconds, before → now | ' + ' | '.join(name.removesuffix('-latest') for name in runners) + ' |',
            '|---' * (len(runners) + 1) + '|']
    for name, systems in sorted(found.items()):
        cells = [f'{systems[r][0]:.0f} → {systems[r][1]:.0f}' if r in systems else '' for r in runners]
        rows.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--repo', required=True)
    repo = parser.parse_args(argv).repo
    runs = history(repo, os.environ.get('GH_TOKEN'))
    if len(runs) < RECENT + BEFORE:
        lines, names = [f'Only {len(runs)} complete runs of main, and this needs {RECENT + BEFORE}: nothing was compared.'], []
    else:
        found = changes([run for _, run in runs])
        names = slower(found)
        last, first = runs[-RECENT - 1][0], runs[-RECENT][0]
        lines = [f'Slower on at least {SYSTEMS} systems: {name}. Look at what changed from {last} to {runs[-1][0]}.'
                 for name in names]
        lines += [f'{"Nothing else" if names else "Nothing"} became slower on {SYSTEMS} systems in the {RECENT} runs from '
                  f'{first} to {runs[-1][0]}, compared with the {BEFORE} before.', '', *table(found)]
    print('\n'.join(lines))
    if summary := os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(summary, 'a', encoding='utf-8') as handle:
            handle.write('\n'.join(lines) + '\n')
    return 1 if names else 0


if __name__ == '__main__':
    # A hosted Windows log is not UTF-8 by default, and the table holds an arrow.
    sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
