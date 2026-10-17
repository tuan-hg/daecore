"""Built-in parser registry — parse_dated_entries, parse_dated_incidents, parse_sections, parse_titled_sections."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from daecore import parsers
from daecore.chunking import structural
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
        '## Archived 2037-08-14 (2 entries)\n'
        '\n'
        '## Shared image captions\n'
        '\n'
        '- **Issue:** A wrapping caption touched the neighbouring illustration.\n'
        '- **Fix:** Keep each caption within its own figure element.\n'
        '\n'
        '## - Theme preview navigation\n'
        '\n'
        '- **Fix:** Build contents links from the completed heading nodes.\n'
        '\n'
        '## Archived 2037-11-02 (1 entry)\n'
        '\n'
        '## 2037-11-09 - Glyph atlas rebuild\n'
        '\n'
        '- **Fix:** List the selected font glyphs beside their visible samples.\n'
    )

    def _parse(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'mossleaf-picture-notes.md'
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
        self.assertEqual(by_title['Shared image captions']['date'], '2037-08-14')
        self.assertEqual(by_title['Theme preview navigation']['date'], '2037-08-14')

    def test_dateless_entry_title_dash_stripped(self):
        # The entry title excludes its leading decoration dash.
        chunks = self._parse()
        self.assertIn('Theme preview navigation', {c['title'] for c in chunks})

    def test_canonical_dated_entry_still_parsed(self):
        chunks = self._parse()
        by_title = {c['title']: c for c in chunks}
        self.assertEqual(by_title['Glyph atlas rebuild']['date'], '2037-11-09')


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

    def test_a_frontmatter_timestamp_dates_passages_at_its_utc_instant(self):
        # Written late in the evening west of UTC: its local day would place
        # the note a day early on the timeline.
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'late.md'
            f.write_bytes(
                b'---\ntitle: Late note\ndate: 2026-09-22T23:30:00-07:00\n---\n\n'
                b'## Context\n\nContext body that should be its own chunk.\n'
            )
            chunks = builtin.parse_titled_sections(f, 'decisions', {}, Path(tmp))
        self.assertEqual({c['date'] for c in chunks}, {'2026-09-23T06:30:00Z'})

    def test_a_comment_after_a_frontmatter_timestamp_keeps_its_utc_instant(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'commented.md'
            f.write_bytes(
                b'---\ntitle: Commented note\ndate: 2026-09-22T23:30:00-07:00 # draft\n---\n\n'
                b'## Context\n\nContext body that should be its own chunk.\n'
            )
            chunks = builtin.parse_titled_sections(f, 'decisions', {}, Path(tmp))
        self.assertEqual({c['date'] for c in chunks}, {'2026-09-23T06:30:00Z'})

    def test_a_frontmatter_time_without_an_offset_keeps_its_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'local.md'
            f.write_bytes(
                b'---\ntitle: Local note\ndate: 2026-09-22T23:30:00\n---\n\n'
                b'## Context\n\nContext body that should be its own chunk.\n'
            )
            chunks = builtin.parse_titled_sections(f, 'decisions', {}, Path(tmp))
        self.assertEqual({c['date'] for c in chunks}, {'2026-09-22'})


class RecordTimeTests(unittest.TestCase):
    def test_a_record_time_is_converted_to_utc_before_its_day_is_taken(self):
        records = [
            b'{"ts": "2026-09-22T23:30:00.123456-07:00", "issue": "written late west of UTC"}',
            b'{"date": "2026-09-22", "issue": "names only its day"}',
            b'{"created_at": "2026-09-22T23:30:00", "issue": "a time with no offset"}',
        ]
        for suffix, data, parser in [
            ('jsonl', b'\n'.join(records), builtin.parse_jsonl_records_outcome),
            ('json', b'[' + b','.join(records) + b']', builtin.parse_json_document_outcome),
        ]:
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                f = Path(tmp) / ('records.' + suffix)
                f.write_bytes(data)
                chunks = parser(f, 'errors', {}, Path(tmp)).chunks
                self.assertEqual(
                    [c['date'] for c in chunks],
                    ['2026-09-23T06:30:00.123456Z', '2026-09-22', '2026-09-22'],
                )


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

    def test_exclude_glob_single_star_preserves_legacy_subtree_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'docs' / 'drafts' / 'deep').mkdir(parents=True)
            shallow = root / 'docs' / 'drafts' / 'shallow.md'
            deep = root / 'docs' / 'drafts' / 'deep' / 'nested.md'
            shallow.write_text('a', encoding='utf-8')
            deep.write_text('a', encoding='utf-8')

            paths = list(parsers.expand_paths(
                'docs', None, '*.md', True, root,
                exclude_globs=('docs/drafts/*',),
            ))

        self.assertEqual(paths, [])


class PathContainmentTests(unittest.TestCase):
    """Source paths can't escape `repo_root` or enter intrinsic trees.

    Without this fence, a malicious or careless configuration with
    `path = "/etc"` or `path = "~/.ssh"` would expand as-is, get
    indexed, and be exposed via the MCP recall tools.
    `_ensure_within_repo` is the containment; it is an intrinsic safety
    boundary with NO override — the former `DAECORE_ALLOW_OUTSIDE_REPO`
    escape hatch is retired.
    """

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

    def test_outside_repo_has_no_environment_override(self):
        # Containment is non-bypassable: the retired escape hatch must not
        # resurrect through the environment.
        with tempfile.TemporaryDirectory() as repo, tempfile.TemporaryDirectory() as outside:
            (Path(outside) / 'a.md').write_text('hi', encoding='utf-8')
            os.environ['DAECORE_ALLOW_OUTSIDE_REPO'] = '1'
            try:
                with self.assertRaises(ValueError):
                    list(parsers.expand_paths(
                        str(outside), None, '*.md', False, Path(repo),
                    ))
            finally:
                del os.environ['DAECORE_ALLOW_OUTSIDE_REPO']

    def test_source_anchor_may_not_enter_intrinsic_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / '.git').mkdir()
            (root / '.git' / 'notes.md').write_text('hi', encoding='utf-8')
            (root / '.daecore').mkdir()
            (root / '.daecore' / 'state.md').write_text('hi', encoding='utf-8')
            for anchor in ('.git', '.daecore'):
                with self.assertRaises(ValueError) as ctx:
                    list(parsers.expand_paths(anchor, None, '*.md', False, root))
                self.assertIn('never indexable', str(ctx.exception))

    def test_files_resolving_into_intrinsic_trees_are_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'docs').mkdir()
            (root / 'docs' / 'a.md').write_text('hi', encoding='utf-8')
            (root / '.git' / 'docs').mkdir(parents=True)
            (root / '.git' / 'docs' / 'b.md').write_text('hi', encoding='utf-8')
            paths = list(parsers.expand_paths(
                '.', None, '**/*.md', True, root,
            ))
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


class ChunkFenceIntegrityTests(unittest.TestCase):
    """A fenced code block must never be split across chunks: every emitted
    chunk carries a balanced (even) count of ``` fence markers, so no chunk
    begins or ends inside code. Guards against `_split_long_body`'s prose-only
    boundary walk slicing through a fence that straddles the size cap.
    """

    def test_fence_straddling_the_cut_stays_balanced(self):
        # Prose padding puts the fence open ~500 chars before the size cap so a
        # naive boundary walk cuts inside the code block. Prose with no
        # sentence/paragraph boundary in the lookback window forces the splitter
        # onto a newline INSIDE the following code fence. Cap-relative so the
        # straddle survives a change to MAX_SECTION_CHARS.
        pre = 'word ' * ((builtin.MAX_SECTION_CHARS - 500) // 5)  # no '. '/blank line to escape to
        code = '\n'.join(f'call_{i}(arg_{i})' for i in range(60))  # small fence, fits cap
        body = f'{pre}\n```python\n{code}\n```\n\ntrailing prose sentence here.'
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / 'doc.md'
            doc.write_text(f'# Doc\n\n## Section\n\n{body}\n', encoding='utf-8')
            chunks = builtin.parse_sections(doc, 'docs', {}, Path(tmp))
        self.assertGreater(len(chunks), 1, 'body should exceed the cap and split')
        for c in chunks:
            self.assertEqual(
                c['content'].count('```') % 2, 0,
                f"chunk has an unbalanced code fence: {c.get('section_path')!r}",
            )

    def test_fake_h2_inside_fence_does_not_split_the_section(self):
        # A `## heading` line inside a fenced example block must not be treated
        # as a real section boundary — doing so tears the fence in half.
        body = (
            'Intro prose before the example block.\n\n'
            '```markdown\n'
            '# Example Doc\n'
            '## Fake Heading Inside Fence\n'
            'some example content line\n'
            '## Another Fake One\n'
            'more example text here\n'
            '```\n\n'
            'Closing prose after the block.'
        )
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / 'tmpl.md'
            doc.write_text(f'# Real Title\n\n## Real Section\n\n{body}\n', encoding='utf-8')
            chunks = builtin.parse_sections(doc, 'docs', {}, Path(tmp))
        section_paths = [c.get('section_path') or '' for c in chunks]
        self.assertFalse(
            any('Fake' in sp for sp in section_paths),
            f'a fake H2 inside a code fence leaked into section_path: {section_paths}',
        )
        for c in chunks:
            self.assertEqual(
                c['content'].count('```') % 2, 0,
                f'unbalanced fence from a fake-H2 split: {c.get("section_path")!r}',
            )

    def test_oversized_fence_is_segmented_and_balanced(self):
        # A fence larger than the cap is split into bounded continuations, each
        # carrying a complete pair of its original fence markers.
        code = '\n'.join(f'const item_{i} = build(record_{i});' for i in range(300))
        body = f'Intro line before the block.\n\n```javascript\n{code}\n```\n\nOutro line.'
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / 'big.md'
            doc.write_text(f'# Doc\n\n## S\n\n{body}\n', encoding='utf-8')
            chunks = builtin.parse_sections(doc, 'docs', {}, Path(tmp))
        for c in chunks:
            self.assertLessEqual(len(c['content']), builtin.MAX_SECTION_CHARS)
            self.assertEqual(
                c['content'].count('```') % 2, 0,
                f"unbalanced fence in oversized-block chunk: {c.get('section_path')!r}",
            )

    def test_multiple_giant_atoms_do_not_rescan_the_remaining_document(self):
        body = '\nprose boundary\n'.join(
            f'```text\n{"x" * (builtin.MAX_SECTION_CHARS + 500)}\n```'
            for _ in range(4)
        )
        real_atomic_spans = structural.atomic_spans
        calls = 0

        def counted_atomic_spans(value):
            nonlocal calls
            calls += 1
            return real_atomic_spans(value)

        with mock.patch('daecore.chunking.structural.atomic_spans', side_effect=counted_atomic_spans):
            chunks = structural.split_long_body(body)

        self.assertTrue(chunks)
        self.assertEqual(calls, 1)

    def test_multiple_giant_lines_do_not_rescan_the_remaining_document(self):
        body = '\nsmall boundary\n'.join(
            'x' * (builtin.MAX_SECTION_CHARS + 500)
            for _ in range(4)
        )
        real_atomic_spans = structural.atomic_spans
        calls = 0

        def counted_atomic_spans(value):
            nonlocal calls
            calls += 1
            return real_atomic_spans(value)

        with mock.patch('daecore.chunking.structural.atomic_spans', side_effect=counted_atomic_spans):
            chunks = structural.split_long_body(body)

        self.assertTrue(chunks)
        self.assertEqual(calls, 1)


class UnterminatedFenceCapTests(unittest.TestCase):
    """An unterminated fence is bounded so later structure can recover."""

    def test_unterminated_fence_does_not_collapse_document(self):
        # No closing marker appears. The bounded fence prefix is balanced, and
        # later Markdown resumes ordinary heading detection.
        filler = 'trailing filler line after the stray fence marker. ' * 400
        body = (
            f'```python\n{filler}\n\n'
            '## Recovered Heading\n\n'
            'This intended prose must remain discoverable after malformed input.'
        )
        self.assertGreater(
            len(body), builtin.MAX_SECTION_CHARS * 3,
            'fixture must run several multiples past the cap to prove the fix',
        )
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / 'stray.md'
            doc.write_text(f'# Doc\n\n## Section\n\n{body}\n', encoding='utf-8')
            chunks = builtin.parse_sections(doc, 'docs', {}, Path(tmp))
        self.assertGreater(
            len(chunks), 1,
            'an unterminated fence must not collapse the rest of the document '
            'into a single chunk',
        )
        max_len = max(len(c['content']) for c in chunks)
        self.assertLessEqual(max_len, builtin.MAX_SECTION_CHARS)
        fence_counts = [chunk['content'].count('```') for chunk in chunks]
        self.assertIn(2, fence_counts)
        self.assertTrue(all(count in (0, 2) for count in fence_counts))
        self.assertIn(
            '## Recovered Heading',
            [chunk.get('section_path') for chunk in chunks],
        )

    def test_many_unterminated_fences_are_scanned_in_one_pass(self):
        # Four-backtick openers that three-backtick lines can never close.
        unit = '````text\n' + 'A useful sentence.\n' * 500
        body = unit * 50
        scanned = []
        real_atomic_spans = structural.atomic_spans

        def counted(value):
            scanned.append(len(value))
            return real_atomic_spans(value)

        with mock.patch('daecore.chunking.structural.atomic_spans', side_effect=counted):
            chunks = structural.split_long_body(body)

        self.assertTrue(chunks)
        # Rescanning each remainder after a recovery reads the body about 25 times.
        self.assertLess(sum(scanned), 2 * len(body))

    def test_a_fence_closes_at_a_long_enough_line_after_shorter_ones(self):
        body = 'before\n````text\ninner\n```\nstill inside\n````\nafter\n'
        spans = structural.atomic_spans(body)
        self.assertEqual([(span.kind, span.closed) for span in spans], [('fence', True)])
        self.assertEqual(body[spans[0].start:spans[0].end], '````text\ninner\n```\nstill inside\n````\n')

    def test_a_bare_opener_with_no_later_closer_is_unterminated(self):
        body = 'before\n```\n' + 'never closed\n' * 600
        spans = structural.atomic_spans(body)
        self.assertEqual([(span.kind, span.closed) for span in spans], [('fence', False)])
        self.assertEqual(spans[0].start, len('before\n'))

    def test_a_fence_after_an_unterminated_one_is_found_in_the_same_scan(self):
        # No later three-backtick line can close a four-backtick opener.
        stray = '````text\n' + 'stray line\n' * 700
        later = '```python\n## not a heading\n```\n'
        spans = structural.atomic_spans(stray + later)
        self.assertEqual([(span.kind, span.closed) for span in spans], [('fence', False), ('fence', True)])
        self.assertEqual(spans[1].start, len(stray))
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / 'stray.md'
            doc.write_text(f'# Doc\n\n## Section\n\n{stray}{later}', encoding='utf-8')
            chunks = builtin.parse_sections(doc, 'docs', {}, Path(tmp))
        self.assertNotIn('## not a heading', [chunk.get('section_path') for chunk in chunks])

    def test_recoveries_inside_one_long_line_use_memory_linear_in_its_size(self):
        import tracemalloc

        for body, recoveries in (
            # Each recovery ends at the next opener in the same line.
            (('```text' + 'x' * 5993) * 100, 100),
            # An opener indented past one section width is never read as one.
            (' ' * 600_000 + '```text\n', 0),
        ):
            tracemalloc.start()
            try:
                spans = structural.atomic_spans(body)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            self.assertEqual([span.closed for span in spans], [False] * recoveries)
            self.assertLessEqual(sum(len(span.opener) for span in spans), len(body))
            # Copying the rest of the line at each recovery holds about 50× the body.
            self.assertLess(peak, 4 * len(body))

    def test_a_recovered_fence_repeats_no_text_from_past_its_end(self):
        body = '```' + 'x' * 7000 + '\n' + 'Plain words follow the long line.\n' * 80
        parts = structural.split_long_body(body, max_chars=8000)
        self.assertEqual(sum(part.count('x') for part in parts), 7000)

    def test_short_terminated_fence_still_stays_single_chunk(self):
        # A normal, well-formed short fence remains one atomic section.
        body = (
            'Intro prose before the example.\n\n'
            '```python\n'
            'def add(a, b):\n'
            '    return a + b\n'
            '```\n\n'
            'Outro prose after the example.'
        )
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / 'short.md'
            doc.write_text(f'# Doc\n\n## Section\n\n{body}\n', encoding='utf-8')
            chunks = builtin.parse_sections(doc, 'docs', {}, Path(tmp))
        self.assertEqual(
            len(chunks), 1,
            'a short, well-formed fence must not split the section',
        )
        self.assertEqual(
            chunks[0]['content'].count('```'), 2,
            'fence markers must stay paired',
        )
        self.assertNotIn('(part', chunks[0].get('section_path') or '')


class ChunkTableIntegrityTests(unittest.TestCase):
    """A markdown table must never be cut across chunks — a chunk boundary
    inside a table strands orphan rows without their header.
    """

    def test_table_straddling_the_cut_stays_intact(self):
        # Cap-relative: table opens ~500 chars before the first cut so the cut
        # lands inside it (survives a change to MAX_SECTION_CHARS).
        pre = 'word ' * ((builtin.MAX_SECTION_CHARS - 500) // 5)
        rows = '\n'.join(f'| row {i} | value {i} | note {i} |' for i in range(60))
        table = '| A | B | C |\n| --- | --- | --- |\n' + rows
        body = f'{pre}\n{table}\n\ntrailing sentence here.'
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / 'tbl.md'
            doc.write_text(f'# Doc\n\n## S\n\n{body}\n', encoding='utf-8')
            chunks = builtin.parse_sections(doc, 'docs', {}, Path(tmp))
        self.assertGreater(len(chunks), 1, 'body should exceed the cap and split')
        owners = [c for c in chunks if '| A | B | C |' in c['content']]
        self.assertEqual(len(owners), 1, 'the table header appears in exactly one chunk')
        owner = owners[0]['content']
        for i in range(60):
            self.assertIn(
                f'| row {i} | value {i} | note {i} |', owner,
                f'table row {i} was stranded outside the table-owning chunk',
            )

    def test_span_lookup_matches_its_definition_at_every_position(self):
        body = (
            'prose\n| A | B |\n| - | - |\n| 1 | 2 |\nmore prose\n'
            'A | B\n--- | ---\none | two\n\n```text\n| not | a table |\n```\n'
            '| lead | pipe |\n| row | two |\ntail\n~~~\nunterminated fence\n'
        )
        spans = structural.atomic_spans(body)
        self.assertEqual([span.kind for span in spans], ['table', 'table', 'fence', 'table', 'fence'])
        for index in range(len(body) + 1):
            expected = next((span for span in spans if span.start <= index < span.end), None)
            self.assertIs(structural.atomic_at(index, spans), expected)

    def test_span_lookup_reads_logarithmically_many_spans(self):
        reads = 0

        class Counted(list):
            def __getitem__(self, index):
                nonlocal reads
                reads += 1
                return super().__getitem__(index)

            def __iter__(self):
                nonlocal reads
                for span in super().__iter__():
                    reads += 1
                    yield span

        spans = Counted(structural.AtomicSpan(start, start + 5, 'fence') for start in range(0, 100_000, 10))
        self.assertIs(structural.atomic_at(99_992, spans), spans[-1])
        self.assertIsNone(structural.atomic_at(99_997, spans))
        # A linear scan reads every one of the 10,000 spans.
        self.assertLess(reads, 64)

    def test_each_chunk_boundary_reads_logarithmically_many_spans(self):
        reads = 0

        class Counted(list):
            def __getitem__(self, index):
                nonlocal reads
                reads += 1
                return super().__getitem__(index)

            def __iter__(self):
                nonlocal reads
                for span in super().__iter__():
                    reads += 1
                    yield span

        body = '```text\nvalue = 1\n```\n' * 2000
        real_atomic_spans = structural.atomic_spans
        found = []

        def counted(value):
            found.append(Counted(real_atomic_spans(value)))
            return found[-1]

        with mock.patch('daecore.chunking.structural.atomic_spans', side_effect=counted):
            chunks = structural.split_long_body(body)

        self.assertGreater(len(chunks), 5)
        # One read of each span finds the oversized ones; scanning the spans
        # again at each cut would read them several times over.
        self.assertLess(reads, 2 * len(found[0]))

    def test_gfm_short_delimiters_receive_table_atomicity(self):
        for separator in ('| - | -- |', '| :-: | :-: |'):
            body = f'| A | B |\n{separator}\n| one | two |\n'
            spans = structural.atomic_spans(body)
            self.assertEqual(len(spans), 1)
            self.assertEqual(spans[0].kind, 'table')

    def test_pipe_leading_block_without_delimiter_receives_table_atomicity(self):
        body = '| command | purpose |\n| build | compile |\n| test | verify |\n'

        spans = structural.atomic_spans(body)

        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].kind, 'table')
        self.assertEqual(body[spans[0].start:spans[0].end], body)

    def test_extremely_wide_giant_row_degrades_without_aborting(self):
        wide_row = '| ' + ' | '.join([''] * 3000 + ['TAIL-SENTINEL']) + ' |'
        body = f'| A |\n| --- |\n{wide_row}\n'

        parts = structural.split_long_body(body)

        self.assertTrue(parts)
        self.assertTrue(all(len(part) <= builtin.MAX_SECTION_CHARS for part in parts))
        self.assertIn('TAIL-SENTINEL', ''.join(parts))

    def test_near_limit_table_frame_degrades_without_aborting(self):
        header = '| ' + ('H' * (builtin.MAX_SECTION_CHARS - 180)) + ' |'
        body = f'{header}\n| - |\n| ROW-SENTINEL {"x" * 500} |\n'

        parts = structural.split_long_body(body)

        self.assertTrue(parts)
        self.assertTrue(all(len(part) <= builtin.MAX_SECTION_CHARS for part in parts))
        self.assertIn('ROW-SENTINEL', ''.join(parts))


class OversizedEntrySplitTests(unittest.TestCase):
    """Bullet- and record-shaped extractors must size-split an oversized entry
    so no single chunk exceeds the cap and silently truncates at the embed
    window (the extractors emit one chunk per bullet/record and historically
    never routed through `_split_long_body`).
    """

    def test_oversized_lesson_bullet_is_split(self):
        big = 'x' * 9000  # a single bullet body far over the cap
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'lessons.md'
            f.write_text(f'## 2026-01-01\n\n- TRAP (2026-01-01): {big}\n', encoding='utf-8')
            chunks = builtin.parse_dated_entries(f, 'lessons', {}, Path(tmp))
        self.assertGreater(len(chunks), 1, 'oversized bullet should split into parts')
        for c in chunks:
            self.assertLessEqual(len(c['content']), builtin.MAX_SECTION_CHARS)

    def test_oversized_jsonl_record_is_split(self):
        big = 'y' * 9000
        rec = '{"issue": "' + big + '", "date": "2026-01-01"}'
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'records.jsonl'
            f.write_text(rec + '\n', encoding='utf-8')
            chunks = builtin.parse_jsonl_records_outcome(f, 'errors', {}, Path(tmp)).chunks
        self.assertGreater(len(chunks), 1, 'oversized record should split into parts')
        for c in chunks:
            self.assertLessEqual(len(c['content']), builtin.MAX_SECTION_CHARS)


class HierarchicalBreadcrumbTests(unittest.TestCase):
    """Long H2 sections split at H3/H4 boundaries (not arbitrary char cuts), and
    every chunk carries its full heading path (Title -> ## H2 -> ### H3 ...) both
    prepended to the embedded text and in section_path. Short sections are left
    whole — deeper splitting fires only where a section exceeds the size cap.
    """

    def test_long_h2_splits_at_h3_with_full_breadcrumb(self):
        pre = 'This section introduces the big topic in general terms. ' * 12
        alpha = 'Apples are grown in cool climates and stored cold. ' * 90
        beta = 'Bananas ripen fastest at warm tropical temperatures. ' * 90
        body = (f'{pre}\n\n### Alpha Heading\n\n{alpha}\n\n'
                f'### Beta Heading\n\n{beta}')
        self.assertGreater(len(body), builtin.MAX_SECTION_CHARS,
                           'geometry must exceed the cap to trigger deep split')
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / 'guide.md'
            doc.write_text(f'# Guide\n\n## Big Section\n\n{body}\n', encoding='utf-8')
            chunks = builtin.parse_sections(doc, 'docs', {}, Path(tmp))
        alpha_c = [c for c in chunks if 'Apples are grown' in c['content']]
        beta_c = [c for c in chunks if 'Bananas ripen' in c['content']]
        self.assertEqual(len(alpha_c), 1, 'Alpha H3 should be its own chunk')
        ac = alpha_c[0]['content']
        self.assertIn('## Big Section', ac, 'H2 breadcrumb prepended')
        self.assertIn('### Alpha Heading', ac, 'H3 breadcrumb prepended')
        self.assertNotIn('Bananas ripen', ac, 'Alpha chunk must not carry Beta body')
        self.assertIn('Alpha', alpha_c[0].get('section_path') or '')
        self.assertGreaterEqual(len(beta_c), 1)
        self.assertIn('### Beta Heading', beta_c[0]['content'])
        self.assertIn('## Big Section', beta_c[0]['content'])

    def test_short_h2_with_h3_stays_single_chunk(self):
        doc_text = (
            '# G\n\n## Small Section\n\n'
            'A short intro over the thirty character floor for sure.\n\n'
            '### Subheading\n\n'
            'A little more text under the subheading, also over thirty chars.\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / 'small.md'
            doc.write_text(doc_text, encoding='utf-8')
            chunks = builtin.parse_sections(doc, 'docs', {}, Path(tmp))
        sec = [c for c in chunks if 'Subheading' in c['content']]
        self.assertEqual(len(sec), 1, 'short section must not split at H3')
        self.assertEqual(sec[0]['section_path'], '## Small Section')
        self.assertIn('### Subheading', sec[0]['content'], 'inline H3 preserved')

    def test_deep_h4_gets_full_heading_path(self):
        big_pad = 'Top section overview spanning several sentences here. ' * 20
        mid_pad = 'Mid level discussion of the subtopic in depth here. ' * 20
        leaf_body = 'The specific detail lives in the deep leaf section here. ' * 90
        h3_body = f'{mid_pad}\n\n#### Deep Leaf\n\n{leaf_body}'
        body = f'{big_pad}\n\n### Mid Section\n\n{h3_body}'
        self.assertGreater(len(h3_body), builtin.MAX_SECTION_CHARS)
        self.assertGreater(len(body), builtin.MAX_SECTION_CHARS)
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / 'deep.md'
            doc.write_text(f'# G\n\n## Top Section\n\n{body}\n', encoding='utf-8')
            chunks = builtin.parse_sections(doc, 'docs', {}, Path(tmp))
        leaf_c = [c for c in chunks if 'specific detail lives' in c['content']]
        self.assertGreaterEqual(len(leaf_c), 1)
        lc = leaf_c[0]['content']
        self.assertIn('## Top Section', lc)
        self.assertIn('### Mid Section', lc)
        self.assertIn('#### Deep Leaf', lc)
        self.assertIn('Deep Leaf', leaf_c[0].get('section_path') or '')


if __name__ == '__main__':
    unittest.main()
