"""Test-portfolio hygiene ratchets.

Size guard: ordinary test modules may grow up to a 1,200-line ceiling.  The
baseline contains only inherited files already above that ceiling; those may
shrink or hold, but never grow.  This keeps genuine legacy debt moving down
without forcing healthy suites into artificial one-test sibling modules.

Placement: every ``tests/<pkg>/`` directory maps to a ``src/daecore/<pkg>``
package, an infrastructure-tier exemption, or an explicit semantic mapping.

Scraper ban: tests must not read src implementation text (``inspect.getsource``
/ source ``read_text``) — such tests fail on any refactor move regardless of
behavior. Current offenders are allowlisted and shrink as owning slices
repoint them; new offenders fail.

Duplicate guards reject shadowed names and byte-for-byte equivalent behavioral
proofs. A short deferral ledger assigns inherited duplicate bodies to the
subsystem pass that already owns their surrounding behavior.

Empty-package guard: a retired test surface cannot leave an import marker as a
false promise that tests still live there. Empty directories cannot be stored
in Git; local cache-only residue is not a repository surface.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

from tests import conftest as root_conftest
from tests.architecture import _census

_BASELINE_PATH = Path(__file__).parent / '_baselines' / 'test_file_lines.json'
TEST_FILE_LINE_CEILING = 1200

INFRASTRUCTURE_EXEMPT_DIRS = frozenset({
    '_helpers',       # shared cross-directory fixtures
    'architecture',   # these guards
    'core',           # cross-cutting infra behavior (smoke, quiesce proofs)
    'e2e',            # end-to-end harness tier
    'fixtures',       # data fixtures
    'indexing',       # exercises retrieval build kernel (semantic home: retrieval)
    'packaging',      # wheel/install tier
})


def test_file_size_ratchet():
    legacy_oversized = json.loads(_BASELINE_PATH.read_text(encoding='utf-8'))
    invalid_baseline = {
        path: limit
        for path, limit in legacy_oversized.items()
        if limit <= TEST_FILE_LINE_CEILING
    }
    assert not invalid_baseline, (
        'test-file baseline is only for inherited files above the ordinary '
        f'{TEST_FILE_LINE_CEILING}-line ceiling: {invalid_baseline}'
    )

    current = _census.physical_line_counts()
    stale_or_repaid = sorted(
        path
        for path in legacy_oversized
        if path not in current or current[path] <= TEST_FILE_LINE_CEILING
    )
    assert not stale_or_repaid, (
        'remove baseline rows when an oversized test is deleted or repays its '
        f'debt below {TEST_FILE_LINE_CEILING} lines: {stale_or_repaid}'
    )
    over = []
    for path, lines in sorted(current.items()):
        limit = legacy_oversized.get(path, TEST_FILE_LINE_CEILING)
        if lines > limit:
            over.append(f'{path}: {lines} > {limit}')
    assert not over, (
        'test-file size guard: a file crossed the ordinary ceiling or an '
        'inherited oversized file grew past its recorded limit:\n'
        + '\n'.join(over)
    )


def test_directory_placement():
    src_packages = {
        p.name for p in _census.SRC.iterdir()
        if p.is_dir() and p.name != '__pycache__'
    }
    unmapped = sorted(
        p.name for p in _census.test_surface_directories()
        if p.name != '__pycache__'
        and p.name not in src_packages
        and p.name not in INFRASTRUCTURE_EXEMPT_DIRS
    )
    assert not unmapped, (
        f'test directories with no src/daecore package and no exemption: {unmapped}'
    )


_SCRAPER_PATTERNS = ('inspect.getsource', 'src.find(', 'read_text().find(')

SCRAPER_ALLOWLIST = frozenset({
    'tests/daemon/test_maintenance_quiescence_census.py',
    'tests/memory/test_action_preflight.py',
    'tests/retrieval/test_dense_thresholds.py',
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


DUPLICATE_BODY_DEFERRALS = {
    (
        'tests/daemon/test_daemon_status_residency.py::'
        'test_fmt_model_residency_all_cold',
        'tests/daemon/test_daemon_status_residency.py::'
        'test_fmt_model_residency_does_not_count_searcher_as_a_model',
    ): 'The daemon status and residency presentation pass owns this pair.',
    (
        'tests/eval/test_classifier_workspace_structure.py::'
        'test_classifier_workspace_has_semantic_subpackages',
        'tests/eval/test_retrieval_workspace_structure.py::'
        'test_retrieval_workspace_has_semantic_subpackages',
    ): 'The active classifier and retrieval evaluation workstreams own this pair.',
    (
        'tests/eval/test_classifier_workspace_structure.py::'
        'test_retired_classifier_implementations_are_not_live',
        'tests/eval/test_retrieval_workspace_structure.py::'
        'test_retired_retrieval_implementations_are_not_live',
    ): 'The active classifier and retrieval evaluation workstreams own this pair.',
    (
        'tests/storage/test_fs_safety.py::'
        'test_linux_mount_kind_longest_prefix_match_wins',
        'tests/storage/test_fs_safety.py::'
        'test_linux_mount_kind_network_fstype_is_network',
    ): 'The filesystem-safety and backup-custody pass owns this pair.',
}


def test_no_unowned_duplicate_test_bodies():
    current = set(_census.duplicate_test_bodies())
    deferred = set(DUPLICATE_BODY_DEFERRALS)
    assert not current - deferred, (
        'duplicate executable test bodies need one behavioral owner:\n'
        + '\n'.join(' | '.join(group) for group in sorted(current - deferred))
    )
    assert not deferred - current, (
        'remove resolved duplicate-body deferrals:\n'
        + '\n'.join(' | '.join(group) for group in sorted(deferred - current))
    )


def test_sync_and_async_tests_have_distinct_body_fingerprints():
    sync_test, async_test = ast.parse(
        'def test_contract():\n    verify()\n\n'
        'async def test_contract():\n    verify()\n'
    ).body
    assert isinstance(sync_test, ast.FunctionDef)
    assert isinstance(async_test, ast.AsyncFunctionDef)
    assert (
        _census.test_body_fingerprint(sync_test)
        != _census.test_body_fingerprint(async_test)
    )


def test_no_empty_test_packages():
    empty = _census.empty_test_packages()
    assert not empty, (
        'empty test packages survive after their behavioral surface is gone: '
        f'{empty}'
    )


def test_unstable_json_notice_has_one_parser_authority():
    locations = _census.string_constant_locations(
        _census.SRC / 'cli' / 'parser',
        'JSON output is best-effort and not part of the machine contract',
    )
    assert locations == ['src/daecore/cli/parser/visibility.py']


def test_full_suite_collection_guard_accepts_equivalent_root_spellings():
    def _config(*args: str):
        return SimpleNamespace(
            args=list(args),
            rootpath=_census.REPO,
            getini=lambda name: ['tests'] if name == 'testpaths' else [],
        )

    assert root_conftest._is_full_suite_selection(_config('tests'))
    assert root_conftest._is_full_suite_selection(_config('tests/'))
    assert root_conftest._is_full_suite_selection(_config('.\\tests'))
    assert not root_conftest._is_full_suite_selection(_config('tests/cli'))
    assert not root_conftest._is_full_suite_selection(
        _config('tests/cli/test_machine_contract.py::test_json_capable'),
    )
