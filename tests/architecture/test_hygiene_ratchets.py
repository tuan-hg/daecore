"""Test-portfolio hygiene ratchets.

Size ratchet: an existing test file may shrink or hold its recorded physical
line count, never exceed it; a file not in the baseline (new) caps at 1,200
lines — a larger suite starts a sibling file. Shrinking is banked by
regenerating the baseline in the same change (ratchets tighten, never loosen).

Placement: every ``tests/<pkg>/`` directory maps to a ``src/daecore/<pkg>``
package, an infrastructure-tier exemption, or an explicit semantic mapping.

Scraper ban: tests must not read src implementation text (``inspect.getsource``
/ source ``read_text``) — such tests fail on any refactor move regardless of
behavior. Current offenders are allowlisted and shrink as owning slices
repoint them; new offenders fail.

Duplicate-name detector: a same-scope duplicate ``def test_*`` silently
shadows the earlier definition — it never runs. Currently clean; stays clean.
"""
from __future__ import annotations

import json
from pathlib import Path

from tests.architecture import _census

_BASELINE_PATH = Path(__file__).parent / '_baselines' / 'test_file_lines.json'
NEW_FILE_LINE_CAP = 1200

INFRASTRUCTURE_EXEMPT_DIRS = frozenset({
    '.baseline',      # recorded suite baselines
    '_helpers',       # shared cross-directory fixtures
    'architecture',   # these guards
    'core',           # cross-cutting infra behavior (smoke, quiesce proofs)
    'e2e',            # end-to-end harness tier
    'fixtures',       # data fixtures
    'indexing',       # exercises retrieval build kernel (semantic home: retrieval)
    'packaging',      # wheel/install tier
    'tools',          # repo tooling tests
})


def test_file_size_ratchet():
    baseline = json.loads(_BASELINE_PATH.read_text(encoding='utf-8'))
    current = _census.physical_line_counts()
    over = []
    for path, lines in sorted(current.items()):
        limit = baseline.get(path, NEW_FILE_LINE_CAP)
        if lines > limit:
            over.append(f'{path}: {lines} > {limit}')
    assert not over, (
        'test-file size ratchet: a file grew past its recorded baseline '
        '(split it, or bank a shrink by regenerating the baseline):\n'
        + '\n'.join(over)
    )


def test_directory_placement():
    src_packages = {
        p.name for p in _census.SRC.iterdir()
        if p.is_dir() and p.name != '__pycache__'
    }
    unmapped = sorted(
        p.name for p in (_census.REPO / 'tests').iterdir()
        if p.is_dir()
        and p.name != '__pycache__'
        and p.name not in src_packages
        and p.name not in INFRASTRUCTURE_EXEMPT_DIRS
    )
    assert not unmapped, (
        f'test directories with no src/daecore package and no exemption: {unmapped}'
    )


_SCRAPER_PATTERNS = ('inspect.getsource', 'src.find(', 'read_text().find(')

SCRAPER_ALLOWLIST = frozenset({
    'tests/cli/test_machine_contract.py',
    'tests/core/test_codex_fixes.py',
    'tests/daemon/test_lifecycle_gate.py',
    'tests/daemon/test_maintenance_quiescence_census.py',
    'tests/memory/test_action_preflight.py',
    'tests/retrieval/test_dense_thresholds.py',
    'tests/server/test_boot_wiring.py',
    'tests/server/test_server_memory_tools.py',
    'tests/workspace/test_scoped_recall.py',
})


def test_no_new_source_scraping_tests():
    flagged = set()
    for path in _census.test_files():
        if 'architecture' in path.parts:
            continue  # the guards define the patterns; they don't scrape
        text = path.read_text(encoding='utf-8', errors='replace')
        if any(pattern in text for pattern in _SCRAPER_PATTERNS):
            flagged.add(path.relative_to(_census.REPO).as_posix())
    new = sorted(flagged - SCRAPER_ALLOWLIST)
    assert not new, (
        'new source-scraping test (breaks on any refactor move — assert on '
        f'observable behavior instead): {new}'
    )


def test_no_same_scope_duplicate_test_names():
    problems = _census.duplicate_test_names_by_scope()
    assert not problems, (
        'same-scope duplicate test names (the earlier definition NEVER runs):\n'
        + '\n'.join(problems)
    )
