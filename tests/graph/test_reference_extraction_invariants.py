"""Property + unit tests for graph reference extraction.

Defect classes:
  REGISTRY SHAPE      — build_reference_registry lowercases every key, emits
    repo-relative POSIX-path values, skips files outside repo_root, and adds a
    date-stripped alias for `YYYY-MM-DD-` stems.
  EXTRACTION CLOSURE  — extract_references never emits a destination outside the
    registry, deduplicates (dst, ref_type), is deterministic, and honors the
    case-insensitive + zero-padded-numeric lookup contract.

Catastrophic backtracking is a property of the user-supplied regex compiled in
compile_patterns, not of this module, so it is intentionally not asserted here.
"""
from __future__ import annotations

import re
import sys
import tempfile
import unittest
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.graph.extract import (  # noqa: E402
    build_reference_registry,
    compile_patterns,
    extract_references,
)

_PROFILE = settings(max_examples=40, deadline=2000)

# Two capture groups, matching the documented r"\b(IDR|ADR)-(\d{3,4})\b" shape
# the zero-pad lookup path is built for.
_CODE_PATTERN = [('code', re.compile(r'\b(IDR|ADR)-(\d{1,4})\b', re.IGNORECASE))]

# Mixed case so "keys are lowercased" is a real assertion, not a tautology.
_MIXED_STEMS = st.lists(
    st.from_regex(r'[A-Za-z]{3,8}-[0-9]{3}', fullmatch=True),
    min_size=1, max_size=12, unique=True,
)


@pytest.mark.property
class ReferenceRegistryTests(unittest.TestCase):
    @_PROFILE
    @given(stems=_MIXED_STEMS)
    def test_keys_lowercase_values_relative_posix(self, stems: list[str]) -> None:
        repo = Path(tempfile.gettempdir()) / 'daecore-graph-probe'
        files = [repo / 'decisions' / f'{s}.md' for s in stems]
        registry = build_reference_registry(repo, files)
        for key, value in registry.items():
            self.assertEqual(key, key.lower())
            self.assertNotIn('\\', value)
            self.assertFalse(Path(value).is_absolute())
        for s in stems:
            self.assertIn(s.lower(), registry)
            self.assertIn(f'{s}.md'.lower(), registry)


class ReferenceRegistryUnitTests(unittest.TestCase):
    def test_date_prefixed_stem_contributes_stripped_alias(self) -> None:
        repo = Path(tempfile.gettempdir()) / 'daecore-graph-date'
        registry = build_reference_registry(repo, [repo / '2026-01-02-quarterly-review.md'])
        self.assertIn('2026-01-02-quarterly-review', registry)
        self.assertIn('quarterly-review', registry)
        self.assertIn('quarterly-review.md', registry)

    def test_files_outside_repo_root_are_skipped(self) -> None:
        repo = Path(tempfile.gettempdir()) / 'daecore-graph-repo'
        outside = Path(tempfile.gettempdir()) / 'daecore-graph-elsewhere' / 'b.md'
        registry = build_reference_registry(repo, [repo / 'a.md', outside])
        self.assertIn('a', registry)
        self.assertNotIn('b', registry)


@pytest.mark.property
class ExtractionClosureTests(unittest.TestCase):
    @_PROFILE
    @given(codes=st.lists(
        st.integers(min_value=1, max_value=9999), min_size=0, max_size=15, unique=True,
    ))
    def test_closure_dedup_determinism(self, codes: list[int]) -> None:
        registry = {f'idr-{c:03d}': f'decisions/idr-{c:03d}.md' for c in codes}
        # Reference each code twice (exercises dedup) plus one absent code.
        refs = ' '.join(f'IDR-{c}' for c in codes for _ in range(2))
        content = f'see {refs} and IDR-99999 (absent)'
        first = extract_references(content, registry, _CODE_PATTERN)
        second = extract_references(content, registry, _CODE_PATTERN)
        self.assertEqual(first, second)  # determinism
        pairs = [(dst, ref_type) for (dst, ref_type, _conf) in first]
        self.assertEqual(len(pairs), len(set(pairs)))  # dedup
        registry_values = set(registry.values())
        for dst, _ref_type, conf in first:
            self.assertIn(dst, registry_values)  # closure: nothing invented
            self.assertEqual(conf, 1.0)


class ExtractionContractTests(unittest.TestCase):
    def test_empty_content_returns_empty(self) -> None:
        self.assertEqual(
            extract_references('', {'idr-007': 'd/x.md'}, _CODE_PATTERN), [],
        )

    def test_zero_padded_numeric_variant_matches(self) -> None:
        registry = {'idr-007': 'decisions/idr-007.md'}
        out = extract_references('refs IDR-7 here', registry, _CODE_PATTERN)
        self.assertEqual(out, [('decisions/idr-007.md', 'code', 1.0)])

    def test_lookup_is_case_insensitive(self) -> None:
        registry = {'idr-007': 'decisions/idr-007.md'}
        out = extract_references('see idr-007 ok', registry, _CODE_PATTERN)
        self.assertEqual(out, [('decisions/idr-007.md', 'code', 1.0)])

    def test_compile_patterns_skips_invalid_regex(self) -> None:
        class _Pat:
            def __init__(self, type_: str, regex: str) -> None:
                self.type = type_
                self.regex = regex

        class _Cfg:
            patterns = [_Pat('code', r'\b(IDR)-(\d+)\b'), _Pat('bad', r'(unclosed')]

        compiled = compile_patterns(_Cfg())
        self.assertEqual([t for t, _p in compiled], ['code'])


if __name__ == '__main__':
    unittest.main()
