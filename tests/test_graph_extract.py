"""daecore.graph.extract — registry build + reference extraction."""
import tempfile
import unittest
from pathlib import Path

from daecore.graph import extract as graph_extract
from daecore.config import GraphConfig, GraphPattern


class RegistryTests(unittest.TestCase):
    def test_filename_and_stem_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'docs').mkdir()
            (root / 'docs' / 'idr-007-fail-open.md').write_text('x', encoding='utf-8')
            (root / 'docs' / '2026-04-26-something.md').write_text('x', encoding='utf-8')
            files = list((root / 'docs').glob('*.md'))
            registry = graph_extract.build_reference_registry(root, files)

        self.assertEqual(registry['idr-007-fail-open.md'], 'docs/idr-007-fail-open.md')
        self.assertEqual(registry['idr-007-fail-open'], 'docs/idr-007-fail-open.md')
        # date-stripped slug also indexed
        self.assertEqual(registry['something'], 'docs/2026-04-26-something.md')


class ExtractTests(unittest.TestCase):
    def _patterns(self, *triples):
        gc = GraphConfig(
            enabled=True,
            patterns=tuple(GraphPattern(type=t, regex=r) for t, r in triples),
        )
        return graph_extract.compile_patterns(gc)

    def test_code_match_with_capture_group(self):
        registry = {
            'idr-007': 'docs/idr-007-fail-open.md',
            'idr-007-fail-open': 'docs/idr-007-fail-open.md',
        }
        compiled = self._patterns(('code', r'\b(IDR|ADR)-(\d{3,4})\b'))
        refs = graph_extract.extract_references(
            'See IDR-007 and idr-007 for the same memo.',
            registry, compiled,
        )
        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0][0], 'docs/idr-007-fail-open.md')
        self.assertEqual(refs[0][1], 'code')

    def test_zero_padded_numeric_variant(self):
        # idr-7 should still resolve to idr-007.
        registry = {'idr-007': 'docs/idr-007.md'}
        compiled = self._patterns(('code', r'\b(IDR)-(\d+)\b'))
        refs = graph_extract.extract_references(
            'see IDR-7', registry, compiled,
        )
        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0][0], 'docs/idr-007.md')

    def test_dedup_across_repeated_mentions(self):
        registry = {'foo': 'docs/foo.md'}
        compiled = self._patterns(('code', r'\bfoo\b'))
        refs = graph_extract.extract_references(
            'foo foo foo', registry, compiled,
        )
        self.assertEqual(len(refs), 1)


if __name__ == '__main__':
    unittest.main()
