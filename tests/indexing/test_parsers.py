"""Built-in parser registry — bullet_lessons, bullet_errors, markdown_section, markdown_h1_h2."""
import os
import tempfile
import unittest
from pathlib import Path

from daecore import parsers
from daecore.parsers import builtin


class ParserRegistryTests(unittest.TestCase):
    def test_all_builtins_registered(self):
        names = parsers.names()
        for expected in ('bullet_lessons', 'bullet_errors', 'markdown_section', 'markdown_h1_h2'):
            self.assertIn(expected, names)

    def test_get_unknown_raises(self):
        with self.assertRaises(KeyError):
            parsers.get('definitely_not_a_real_parser')


class BulletLessonsTests(unittest.TestCase):
    def test_default_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'lessons.md'
            f.write_text(
                '## 2026-01-01\n\n'
                '- TRAP (2026-01-01): a long enough trap entry to clear the 20-char floor\n'
                '- PATTERN (2026-01-02): a long enough pattern entry to also pass the floor\n'
                '- REVIEW_PATTERN (2026-01-03): a review pattern that survives parsing\n'
                '- random bullet that is also long enough but has no recognized label hi\n',
                encoding='utf-8',
            )
            chunks = builtin.parse_bullet_lessons(f, 'lessons', {}, Path(tmp))
        types = sorted(c.get('type') for c in chunks)
        self.assertEqual(types, ['PATTERN', 'REVIEW_PATTERN', 'TRAP', 'UNKNOWN'])
        # Date prefix stripped from content.
        self.assertTrue(all(not c['content'].startswith('- ') for c in chunks))

    def test_custom_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'l.md'
            f.write_text(
                '- BUG (2026-02-01): a bug that is at least twenty characters long\n'
                '- IDEA (2026-02-02): an idea that is at least twenty characters long\n',
                encoding='utf-8',
            )
            chunks = builtin.parse_bullet_lessons(
                f, 'lessons', {'labels': ['BUG', 'IDEA']}, Path(tmp),
            )
        self.assertEqual({c['type'] for c in chunks}, {'BUG', 'IDEA'})


class BulletErrorsTests(unittest.TestCase):
    def test_one_chunk_per_bullet(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'errors.md'
            f.write_text(
                '## 2026-04-01 - Sample incident\n\n'
                '- **Issue:** The thing broke in production\n'
                '- **Root Cause:** Missing null check\n'
                '- **Fix:** Added the check and a regression test\n',
                encoding='utf-8',
            )
            chunks = builtin.parse_bullet_errors(f, 'errors', {}, Path(tmp))
        self.assertEqual(len(chunks), 3)
        labels = [c['section_path'].rsplit(' :: ', 1)[1] for c in chunks]
        self.assertEqual(labels, ['Issue', 'Root Cause', 'Fix'])
        for c in chunks:
            self.assertEqual(c['title'], 'Sample incident')
            self.assertEqual(c['date'], '2026-04-01')

    def test_em_dash_separator_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'errors.md'
            f.write_text(
                '## 2026-04-01 — Em-dash incident\n\n'
                '- **Fix:** Did the thing\n',
                encoding='utf-8',
            )
            chunks = builtin.parse_bullet_errors(f, 'errors', {}, Path(tmp))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]['title'], 'Em-dash incident')


class MarkdownSectionTests(unittest.TestCase):
    def test_h2_chunks_with_h1_title(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'guide.md'
            f.write_text(
                '# Guide Title\n\n'
                'Intro paragraph that is at least 30 chars long for sure.\n\n'
                '## First Step\n\n'
                'Detailed instructions for the first step that survive the 30-char floor.\n\n'
                '## Second Step\n\n'
                'Detailed instructions for the second step also at least 30 chars long.\n',
                encoding='utf-8',
            )
            chunks = builtin.parse_markdown_section(f, 'docs', {}, Path(tmp))
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0]['title'], 'Guide Title')
        self.assertIsNone(chunks[0].get('section_path'))
        self.assertEqual(chunks[1]['section_path'], '## First Step')

    def test_can_skip_h1_title(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'guide.md'
            f.write_text(
                '# Ignored Title\n\n'
                '## First Step\n\n'
                'Detailed instructions for the first step that survive the floor.\n',
                encoding='utf-8',
            )
            chunks = builtin.parse_markdown_section(
                f, 'docs', {'doc_title_from_first_h1': False}, Path(tmp),
            )
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]['section_path'], '## First Step')
        self.assertNotIn('title', chunks[0])


class MarkdownH1H2Tests(unittest.TestCase):
    def test_frontmatter_title_and_date(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / '2026-04-26-sample.md'
            f.write_text(
                '---\n'
                'title: Sample ADR\n'
                'date: 2026-04-26\n'
                '---\n\n'
                '# ADR Heading\n\n'
                'This preamble is long enough to survive chunking.\n\n'
                '## Context\n\n'
                'Context body that should be its own chunk.\n\n'
                '## Decision\n\n'
                'Decision body that should also be its own chunk.\n',
                encoding='utf-8',
            )
            chunks = builtin.parse_markdown_h1_h2(f, 'decisions', {}, Path(tmp))
        self.assertEqual(len(chunks), 3)  # preamble + 2 sections
        for c in chunks:
            self.assertEqual(c['title'], 'Sample ADR')
            self.assertEqual(c['date'], '2026-04-26')

    def test_date_falls_back_to_filename_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / '2026-05-05-untitled.md'
            f.write_text(
                '## Section\n\nBody body body body body body body body body body body body.\n',
                encoding='utf-8',
            )
            chunks = builtin.parse_markdown_h1_h2(f, 'decisions', {}, Path(tmp))
        self.assertEqual(chunks[0]['date'], '2026-05-05')


class ExpandPathsTests(unittest.TestCase):
    def test_path_glob(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'a').mkdir()
            (root / 'a' / 'one.md').write_text('a', encoding='utf-8')
            (root / 'a' / 'two.md').write_text('a', encoding='utf-8')
            (root / 'b.md').write_text('a', encoding='utf-8')
            paths = list(parsers.expand_paths(None, 'a/*.md', None, False, root))
        names = sorted(p.name for p in paths)
        self.assertEqual(names, ['one.md', 'two.md'])

    def test_recursive_glob(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'docs' / 'sub').mkdir(parents=True)
            (root / 'docs' / 'top.md').write_text('a', encoding='utf-8')
            (root / 'docs' / 'sub' / 'nested.md').write_text('a', encoding='utf-8')
            paths = list(parsers.expand_paths('docs', None, '*.md', True, root))
        names = sorted(p.name for p in paths)
        self.assertEqual(names, ['nested.md', 'top.md'])

    def test_exclude_globs_filters_out_matching_paths(self):
        # Catch-all source under `docs/` with two excludes: a single
        # already-covered file (logs/lessons.md) and a whole subtree
        # (drafts/**). Surviving paths must be the rest.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'docs' / 'logs').mkdir(parents=True)
            (root / 'docs' / 'drafts').mkdir(parents=True)
            (root / 'docs' / 'logs' / 'lessons.md').write_text('a', encoding='utf-8')
            (root / 'docs' / 'logs' / 'errors.md').write_text('a', encoding='utf-8')
            (root / 'docs' / 'drafts' / 'wip.md').write_text('a', encoding='utf-8')
            (root / 'docs' / 'README.md').write_text('a', encoding='utf-8')
            paths = list(parsers.expand_paths(
                'docs', None, '*.md', True, root,
                exclude_globs=('docs/logs/lessons.md', 'docs/drafts/*'),
            ))
            # On Windows, tempfile may return an 8.3 short-name path while
            # `expand_paths` resolves to long form — use realpath on both
            # sides to compare consistently.
            root_real = os.path.realpath(str(root))
            rel = sorted(
                os.path.relpath(os.path.realpath(str(p)), root_real).replace(os.sep, '/')
                for p in paths
            )
        self.assertEqual(rel, ['docs/README.md', 'docs/logs/errors.md'])

    def test_exclude_globs_empty_is_no_op(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'a.md').write_text('a', encoding='utf-8')
            (root / 'b.md').write_text('a', encoding='utf-8')
            no_filter = list(parsers.expand_paths(
                None, '*.md', None, False, root, exclude_globs=()),
            )
            none_filter = list(parsers.expand_paths(
                None, '*.md', None, False, root, exclude_globs=None,
            ))
        self.assertEqual(len(no_filter), 2)
        self.assertEqual(len(none_filter), 2)


class PathContainmentTests(unittest.TestCase):
    """Source paths can't escape `repo_root`.

    Without this fence, a malicious or careless `daecore.toml` with
    `path = "/etc"` or `path = "~/.ssh"` would expand as-is, get
    indexed, and be exposed via the MCP `recall_<source>` tools.
    `_ensure_within_repo` is the containment.
    """

    def setUp(self):
        # Make sure the escape hatch is OFF for these tests (would mask the
        # containment check).
        self._saved = os.environ.pop('DAECORE_ALLOW_OUTSIDE_REPO', None)

    def tearDown(self):
        if self._saved is not None:
            os.environ['DAECORE_ALLOW_OUTSIDE_REPO'] = self._saved

    def test_inside_repo_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'docs').mkdir()
            (root / 'docs' / 'a.md').write_text('hi', encoding='utf-8')
            paths = list(parsers.expand_paths('docs', None, '*.md', False, root))
        self.assertEqual([p.name for p in paths], ['a.md'])

    def test_outside_repo_rejected(self):
        # Two separate temp dirs so the source resolves outside repo_root.
        with tempfile.TemporaryDirectory() as repo, tempfile.TemporaryDirectory() as outside:
            outside_md = Path(outside) / 'a.md'
            outside_md.write_text('hi', encoding='utf-8')
            with self.assertRaises(ValueError) as ctx:
                list(parsers.expand_paths(
                    str(outside), None, '*.md', False, Path(repo),
                ))
        self.assertIn('outside', str(ctx.exception))

    def test_escape_hatch_allows_outside_repo(self):
        with tempfile.TemporaryDirectory() as repo, tempfile.TemporaryDirectory() as outside:
            (Path(outside) / 'a.md').write_text('hi', encoding='utf-8')
            os.environ['DAECORE_ALLOW_OUTSIDE_REPO'] = '1'
            try:
                paths = list(parsers.expand_paths(
                    str(outside), None, '*.md', False, Path(repo),
                ))
            finally:
                del os.environ['DAECORE_ALLOW_OUTSIDE_REPO']
        self.assertEqual([p.name for p in paths], ['a.md'])


class LongSectionSplitTests(unittest.TestCase):
    """Section split with overlap when bodies exceed the chunk-size cap.

    Without splitting, a single `## H2` section with a multi-thousand-line
    body produces one chunk that blows the embedder's max-token limit
    (typically 512 for bge-base). `_split_long_body` does sentence-
    boundary-preferring splits with overlap and emits `(part N/M)`
    suffixes so downstream rendering can re-assemble.
    """

    def test_long_section_splits_into_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            big = Path(tmp) / 'big.md'
            # Build a body that's deterministically over the split cap.
            paragraph = 'This is a sentence. ' * 50  # ~1000 chars
            body = '\n\n'.join([paragraph] * 10)  # ~10K chars total
            big.write_text(f'# Big Doc\n## Section A\n{body}\n', encoding='utf-8')
            chunks = builtin.parse_markdown_section(big, 'docs', {}, Path(tmp))
        # Multiple chunks, all carrying a `(part N/M)` suffix on section_path.
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertIn('(part', c.get('section_path', ''))

    def test_short_section_stays_single_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            small = Path(tmp) / 'small.md'
            small.write_text(
                '# T\n\n## A\n\nbody that is comfortably above the 30-char floor.\n',
                encoding='utf-8',
            )
            chunks = builtin.parse_markdown_section(small, 'docs', {}, Path(tmp))
        # One chunk for the H2 section. No `(part …)` suffix because the
        # body fits in a single chunk.
        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[-1]['section_path'], '## A')
        for c in chunks:
            self.assertNotIn('(part', c.get('section_path') or '')


if __name__ == '__main__':
    unittest.main()
