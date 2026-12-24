"""Report security notices for the exact Python versions that the locked lists pin.

GitHub reads ``pyproject.toml`` but none of the ``.lock`` lists, so its alerts miss most of the
packages a runtime installs. This asks the public OSV database about every pinned version. The
Rust locks are left out, because GitHub does read those.

    python scripts/check_lock_advisories.py

Exit status 1 means an update clears at least one notice; the lines say which. A notice without a
fixed release is listed and never fails, since no change here could clear it.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OSV = 'https://api.osv.dev/v1'
#: OSV refuses a larger batch.
BATCH = 1000
_PIN = re.compile(r'^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?==([^\s;\\]+)', re.MULTILINE)
_SEVERITIES = ('unrated', 'low', 'moderate', 'high', 'critical')

Pin = tuple[str, str]


@dataclass
class Notices:
    """What is known about one pinned version."""

    ids: list[str] = field(default_factory=list)
    worst: str = 'unrated'
    #: The lowest version that clears every notice with a fix, or ``None`` when none has one.
    clears: str | None = None


def locked_lists(root: Path = ROOT) -> list[Path]:
    """Every list of Python pins. ``core.lock`` names only Daecore's own core."""
    found = [*(root / 'src/daecore/_release').glob('*.lock'), *(root / '.github').glob('*.lock'),
             root / 'core/build-tools.lock']
    return sorted(path for path in found if path.name != 'core.lock')


def normalized(name: str) -> str:
    return re.sub(r'[-_.]+', '-', name).lower()


def pins(paths: Iterable[Path]) -> dict[Pin, list[str]]:
    """Each pinned version with the lists that name it. One list can pin two versions of a package."""
    found: dict[Pin, list[str]] = {}
    for path in paths:
        entries = _PIN.findall(path.read_text(encoding='utf-8'))
        if not entries:
            raise ValueError(f'{path.name} pins no package in the form this check reads')
        for name, version in entries:
            lists = found.setdefault((normalized(name), version), [])
            if path.name not in lists:
                lists.append(path.name)
    return found


def release(version: str) -> tuple[int, ...]:
    """The numbers of a version, without a pre-release or post-release ending."""
    match = re.match(r'(?:\d+!)?(\d+(?:\.\d+)*)', version)
    if match is None:
        raise ValueError(f'unreadable version: {version}')
    return tuple(int(part) for part in match[1].split('.'))


def _request(path: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f'{OSV}/{path}', data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def advisory_ids(wanted: list[Pin], ask: Callable[..., dict] = _request) -> dict[Pin, set[str]]:
    """The ids OSV holds for each version, reading every page of each answer."""
    found: dict[Pin, set[str]] = {}
    waiting = [(pin, None) for pin in wanted]
    while waiting:
        batch, waiting = waiting[:BATCH], waiting[BATCH:]
        queries = [{'package': {'ecosystem': 'PyPI', 'name': name}, 'version': version,
                    **({'page_token': page} if page else {})} for (name, version), page in batch]
        results = ask('querybatch', {'queries': queries})['results']
        if len(results) != len(batch):
            raise ValueError('OSV did not answer for every package')
        for (pin, _), result in zip(batch, results, strict=True):
            found.setdefault(pin, set()).update(item['id'] for item in result.get('vulns', []))
            if result.get('next_page_token'):
                waiting.append((pin, result['next_page_token']))
    return found


def _fixes(advisory: dict, pin: Pin) -> list[str]:
    """The later versions that fix this package, lowest first."""
    name, version = pin
    later = {event['fixed'] for affected in advisory.get('affected', [])
             if affected.get('package', {}).get('ecosystem') == 'PyPI'
             and normalized(affected['package']['name']) == name
             for span in affected.get('ranges', []) if span.get('type') == 'ECOSYSTEM'
             for event in span.get('events', [])
             if 'fixed' in event and release(event['fixed']) > release(version)}
    return sorted(later, key=release)


def summarize(pin: Pin, advisories: Iterable[dict]) -> Notices:
    """Count each problem once, although several databases can name it."""
    notices, seen = Notices(), set()
    for advisory in sorted(advisories, key=lambda item: (not item['id'].startswith('GHSA-'), item['id'])):
        names = {advisory['id'], *advisory.get('aliases', [])}
        if advisory.get('withdrawn') or names & seen:
            continue
        seen |= names
        notices.ids.append(advisory['id'])
        rated = str(advisory.get('database_specific', {}).get('severity', '')).lower()
        if rated in _SEVERITIES:
            notices.worst = max(notices.worst, rated, key=_SEVERITIES.index)
        if fixes := _fixes(advisory, pin):
            notices.clears = max(filter(None, (notices.clears, fixes[0])), key=release)
    return notices


def report(found: dict[Pin, Notices], lists: dict[Pin, list[str]]) -> tuple[list[str], list[str]]:
    """What an update clears, and what has no fixed release yet."""
    updates, waiting = [], []
    for (name, version), notices in sorted(found.items()):
        if not notices.ids:
            continue
        count = f'{len(notices.ids)} notice{"s" if len(notices.ids) > 1 else ""}, worst {notices.worst}'
        where = f'{name} {version} in {", ".join(lists[name, version])}'
        links = ' '.join(f'https://osv.dev/{item}' for item in notices.ids[:3])
        if notices.clears:
            updates.append(f'{where}: {count}. Version {notices.clears} or later clears them. {links}')
        else:
            waiting.append(f'{where}: {count}. No fixed release yet. {links}')
    return updates, waiting


def main() -> int:
    lists = pins(locked_lists())
    ids = {pin: found for pin, found in advisory_ids(sorted(lists)).items() if found}
    with ThreadPoolExecutor(8) as pool:
        named = sorted(set().union(*ids.values()))
        advisories = dict(zip(named, pool.map(lambda item: _request(f'vulns/{item}'), named), strict=True))
    found = {pin: summarize(pin, [advisories[item] for item in items]) for pin, items in ids.items()}
    updates, waiting = report(found, lists)
    lines = [f'Update: {line}' for line in updates] + [f'Waiting: {line}' for line in waiting]
    lines.append(f'{len(lists)} pinned versions checked: '
                 + (f'{len(updates)} need an update.' if updates else 'none needs an update.'))
    print('\n'.join(lines))
    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if summary:
        with open(summary, 'a', encoding='utf-8') as handle:
            handle.write('\n'.join(f'- {line}' for line in lines) + '\n')
    return 1 if updates else 0


if __name__ == '__main__':
    sys.exit(main())
