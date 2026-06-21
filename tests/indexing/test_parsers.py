"""Built-in parser registry — parse_dated_entries, parse_dated_incidents, parse_sections, parse_titled_sections."""
import os
import tempfile
import unittest
from pathlib import Path

from daecore import parsers
from daecore.parsers import builtin


class ParserRegistryTests(unittest.TestCase):
    def test_auto_is_registered(self):
        # Only 'auto' is a user-facing registered name post-cutover.
        # The shape-specific extractors are auto's internal dispatch targets.
        names = parsers.names()
        self.assertIn('auto', names)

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
            chunks = builtin.parse_dated_entries(f, 'lessons', {}, Path(tmp))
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
            chunks = builtin.parse_dated_entries(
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
            chunks = builtin.parse_dated_incidents(f, 'errors', {}, Path(tmp))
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
            chunks = builtin.parse_dated_incidents(f, 'errors', {}, Path(tmp))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]['title'], 'Em-dash incident')

    def test_dated_entry_with_no_title_has_bare_section_path(self):
        # `## YYYY-MM-DD -` carries a date but no title text: the bullet attaches
        # to the date with no title prefix and a bare `:: Label` section_path.
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'errors.md'
            f.write_text(
                '## 2026-04-01 -\n\n'
                '- **Fix:** a fix under a dated entry that carries no title text\n',
                encoding='utf-8',
            )
            chunks = builtin.parse_dated_incidents(f, 'errors', {}, Path(tmp))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]['date'], '2026-04-01')
        self.assertNotIn('title', chunks[0])
        self.assertEqual(chunks[0]['section_path'], '## 2026-04-01 :: Fix')


class BulletErrorsArchiveInheritanceTests(unittest.TestCase):
    """Compacted-archive shape: `## Archived YYYY-MM-DD (N entries)` group
    headers + dateless `## Entry Title` headers. Bullets under a dateless
    entry inherit the nearest preceding group-header date and the entry's own
    title — so a rolled-off archive isn't half-dropped at ingest.
    """

    ARCHIVE = (
        '## Archived 2026-05-06 (2 entries)\n\n'
        '## Dispute hardening remediation\n\n'
        '- **Issue:** something broke in the dispute flow and needed a fix\n'
        '- **Fix:** added the guard and a regression test for disputes\n\n'
        '## - Reg E dispute workflow\n\n'
        '- **Issue:** the reg e workflow had a gap we needed to close\n\n'
        '## Archived 2026-05-17 (1 entry)\n\n'
        '## 2026-05-20 - A canonically dated entry\n\n'
        '- **Fix:** this entry already carried a date header in canon form\n'
    )

    def _parse(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'errors-resolved-2026-05.md'
            f.write_text(self.ARCHIVE, encoding='utf-8')
            return builtin.parse_dated_incidents(f, 'errors_archive', {}, Path(tmp))

    def test_dateless_entries_are_captured_not_dropped(self):
        # 4 label bullets total; the old extractor captured only the 1 under
        # the canonically-dated header (current_date stayed None for the rest).
        chunks = self._parse()
        self.assertEqual(len(chunks), 4)

    def test_group_date_inherited_by_dateless_entries(self):
        chunks = self._parse()
        by_title = {c['title']: c for c in chunks}
        self.assertEqual(by_title['Dispute hardening remediation']['date'], '2026-05-06')
        self.assertEqual(by_title['Reg E dispute workflow']['date'], '2026-05-06')

    def test_dateless_entry_title_dash_stripped(self):
        # `## - Reg E dispute workflow` -> title without the leading decoration dash.
        chunks = self._parse()
        self.assertIn('Reg E dispute workflow', {c['title'] for c in chunks})

    def test_canonical_dated_entry_still_parsed(self):
        chunks = self._parse()
        by_title = {c['title']: c for c in chunks}
        self.assertEqual(by_title['A canonically dated entry']['date'], '2026-05-20')


class BulletErrorsDashFirstHeaderTests(unittest.TestCase):
    """The live errors log uses leading-decoration-dash entry headers
    (`## - YYYY-MM-DD Title`, `## — YYYY-MM-DD Title`) and dateless
    `## - Title` follow-ups. Each is a real entry: its date/title must attach
    to its own bullets, not silently fall through to the previous entry.
    """

    def _parse(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'errors-resolved.md'
            f.write_text(text, encoding='utf-8')
            return builtin.parse_dated_incidents(f, 'errors', {}, Path(tmp))

    def test_leading_dash_before_date_is_an_entry(self):
        chunks = self._parse(
            '## 2026-05-01 - First canonical entry\n\n'
            '- **Fix:** the first entry fix that is long enough to keep here\n\n'
            '## - 2026-05-06 Dash-first dated entry\n\n'
            '- **Issue:** this bullet belongs to the dash-first entry not the first\n'
        )
        by_title = {c['title']: c for c in chunks}
        self.assertIn('Dash-first dated entry', by_title)
        self.assertEqual(by_title['Dash-first dated entry']['date'], '2026-05-06')

    def test_leading_emdash_before_date_is_an_entry(self):
        chunks = self._parse(
            '## 2026-05-01 - First entry\n\n'
            '- **Fix:** the first entry fix that is long enough to keep here\n\n'
            '## — 2026-05-06 Em-dash-first entry\n\n'
            '- **Fix:** this fix belongs to the em-dash-first entry not the first\n'
        )
        by_title = {c['title']: c for c in chunks}
        self.assertIn('Em-dash-first entry', by_title)
        self.assertEqual(by_title['Em-dash-first entry']['date'], '2026-05-06')

    def test_dateless_entry_inherits_prior_entry_date(self):
        chunks = self._parse(
            '## - 2026-05-06 Dated dash entry\n\n'
            '- **Fix:** dated entry body that is long enough to be kept here\n\n'
            '## - Dateless follow-up entry\n\n'
            '- **Issue:** dateless entry body that should inherit the prior date\n'
        )
        by_title = {c['title']: c for c in chunks}
        self.assertIn('Dateless follow-up entry', by_title)
        self.assertEqual(by_title['Dateless follow-up entry']['date'], '2026-05-06')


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
            chunks = builtin.parse_sections(f, 'docs', {}, Path(tmp))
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
            chunks = builtin.parse_sections(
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
            chunks = builtin.parse_titled_sections(f, 'decisions', {}, Path(tmp))
        self.assertEqual(len(chunks), 3)  # preamble + 2 sections
        for c in chunks:
            self.assertEqual(c['title'], 'Sample ADR')
            self.assertEqual(c['date'], '2026-04-26')

    def test_toml_frontmatter_title_and_date(self):
        # TOML `+++` frontmatter: `title = ` / `date = "..."`. Filename has NO
        # date prefix, so the filename fallback can't mask a dropped frontmatter
        # date — the date must come from the TOML block itself.
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'toml-doc.md'
            f.write_text(
                '+++\n'
                'title = "TOML ADR"\n'
                'date = "2026-05-06"\n'
                '+++\n\n'
                '# ADR Heading\n\n'
                'This preamble is long enough to survive chunking.\n\n'
                '## Context\n\n'
                'Context body that should be its own chunk.\n\n'
                '## Decision\n\n'
                'Decision body that should also be its own chunk.\n',
                encoding='utf-8',
            )
            chunks = builtin.parse_titled_sections(f, 'decisions', {}, Path(tmp))
        self.assertEqual(len(chunks), 3)
        for c in chunks:
            self.assertEqual(c['title'], 'TOML ADR')
            self.assertEqual(c['date'], '2026-05-06')

    def test_date_falls_back_to_filename_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / '2026-05-05-untitled.md'
            f.write_text(
                '## Section\n\nBody body body body body body body body body body body body.\n',
                encoding='utf-8',
            )
            chunks = builtin.parse_titled_sections(f, 'decisions', {}, Path(tmp))
        self.assertEqual(chunks[0]['date'], '2026-05-05')


class UnifiedTitlePrecedenceTests(unittest.TestCase):
    """Both section extractors resolve a doc title the same way — frontmatter
    `title:` > first `# H1` > filename stem — so a dual-title file (frontmatter
    title AND a different H1) yields one consistent title regardless of which
    shape the detector picks. Removes the divergence class at the extractor,
    not the detector.
    """

    DUAL_TITLE = (
        '---\n'
        'title: Frontmatter Title\n'
        '---\n\n'
        '# H1 Heading\n\n'
        '## Section One\n\n'
        'Body content long enough to clear the thirty character section floor.\n'
    )

    def _write(self, tmp):
        f = Path(tmp) / 'dual.md'
        f.write_text(self.DUAL_TITLE, encoding='utf-8')
        return f

    def test_section_prefers_frontmatter_title_over_h1(self):
        with tempfile.TemporaryDirectory() as tmp:
            chunks = builtin.parse_sections(self._write(tmp), 'rules', {}, Path(tmp))
        self.assertTrue(chunks)
        self.assertEqual(chunks[0]['title'], 'Frontmatter Title')

    def test_section_and_h1h2_titles_agree_on_dual_title(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self._write(tmp)
            sec = builtin.parse_sections(f, 'rules', {}, Path(tmp))
            h12 = builtin.parse_titled_sections(f, 'rules', {}, Path(tmp))
        self.assertEqual(sec[0]['title'], h12[0]['title'])

    def test_section_falls_back_to_h1_without_frontmatter_title(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'plain.md'
            f.write_text(
                '# Plain H1\n\n## Section\n\nBody long enough to clear the thirty char floor here.\n',
                encoding='utf-8',
            )
            chunks = builtin.parse_sections(f, 'docs', {}, Path(tmp))
        self.assertEqual(chunks[0]['title'], 'Plain H1')

    def test_title_only_read_from_leading_frontmatter_not_body(self):
        # A `title:` line in body prose / a code fence must NOT become the doc
        # title — only a leading frontmatter block counts. Falls back to the H1.
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'doc.md'
            f.write_text(
                '# Real Heading\n\n'
                '## Example\n\n'
                'Here is a yaml snippet in prose:\n\n'
                '```\ntitle: Not The Real Title\n```\n\n'
                'More body text long enough to clear the thirty character floor.\n',
                encoding='utf-8',
            )
            chunks = builtin.parse_sections(f, 'docs', {}, Path(tmp))
        self.assertTrue(chunks)
        self.assertEqual(chunks[0]['title'], 'Real Heading')

    def test_toml_frontmatter_title_resolved(self):
        # `+++` TOML frontmatter with `title = "..."` resolves like YAML `title:`.
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'doc.md'
            f.write_text(
                '+++\ntitle = "TOML Titled Doc"\n+++\n\n'
                '# Different H1\n\n## Section\n\n'
                'Body text long enough to clear the thirty character floor here.\n',
                encoding='utf-8',
            )
            chunks = builtin.parse_sections(f, 'docs', {}, Path(tmp))
        self.assertEqual(chunks[0]['title'], 'TOML Titled Doc')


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
            chunks = builtin.parse_sections(big, 'docs', {}, Path(tmp))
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
            chunks = builtin.parse_sections(small, 'docs', {}, Path(tmp))
        # One chunk for the H2 section. No `(part …)` suffix because the
        # body fits in a single chunk.
        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[-1]['section_path'], '## A')
        for c in chunks:
            self.assertNotIn('(part', c.get('section_path') or '')


if __name__ == '__main__':
    unittest.main()
