"""Tests for the `daecore init --auto` engine.

Covers:
  - walker.discover_candidates: skip rules, depth cap, oversize CHANGELOG
  - inference.infer_parser: bullet_lessons / bullet_errors / markdown_h1_h2 / fallback
  - naming.assign_names: sanitization, collision resolution policies
  - emitter.emit_toml: TOML round-trip through load_config
  - run_auto_init end-to-end on the 5 fixture repos under
    `tests/fixtures/auto_init/`
"""
from __future__ import annotations

import sys
import tempfile
import types
import unittest
from datetime import UTC, datetime
from pathlib import Path


def _stub_deps():
    """Same stub pattern test_cli.py / test_searcher.py uses — keep tests
    importable in environments without sqlite-vec / mcp."""
    if 'sqlite_vec' not in sys.modules:
        m = types.ModuleType('sqlite_vec')
        m.load = lambda _c: None
        m.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = m


_stub_deps()

from daecore.auto_init import (  # noqa: E402
    SEED_MODE_THRESHOLD,
    GroupedSource,
    run_auto_init,
)
from daecore.auto_init.emitter import emit_toml  # noqa: E402
from daecore.auto_init.inference import (  # noqa: E402
    infer_parser,
)
from daecore.auto_init.naming import (  # noqa: E402
    CollisionCancelledError,
    NamedSource,
    _ancestor_prefix,
    _sanitize,
    assign_names,
)
from daecore.auto_init.walker import (  # noqa: E402
    DEFAULT_SKIP_DIRS,
    LARGE_CHANGELOG_BYTES,
    Candidate,
    discover_candidates,
)
from daecore.config import load_config  # noqa: E402
from daecore.doctor.checks import (  # noqa: E402
    _check_source_quality as _doctor_check_source_quality,
)

FIXTURE_ROOT = Path(__file__).resolve().parents[1] / 'fixtures' / 'auto_init'
FIXED_NOW = datetime(2026, 4, 30, 12, 0, 0, tzinfo=UTC)


# ----------------------------------------------------------------------------
# Walker
# ----------------------------------------------------------------------------

class WalkerTests(unittest.TestCase):
    def _seed(self, root: Path, layout: dict[str, str]) -> None:
        for rel, body in layout.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding='utf-8')

    def test_finds_md_files_under_docs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed(root, {
                'docs/a.md': '# A',
                'docs/b.md': '# B',
                'docs/sub/c.md': '# C',
            })
            cands, _ = discover_candidates(root)
            paths = {c.rel_path for c in cands}
            self.assertEqual(paths, {'docs/a.md', 'docs/b.md', 'docs/sub/c.md'})

    def test_skips_node_modules(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed(root, {
                'docs/x.md': '# x',
                'node_modules/lodash/README.md': '# lodash',
            })
            cands, excluded = discover_candidates(root)
            paths = {c.rel_path for c in cands}
            self.assertIn('docs/x.md', paths)
            self.assertNotIn('node_modules/lodash/README.md', paths)
            self.assertTrue(any('node_modules' in e.reason for e in excluded))

    def test_skips_dot_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed(root, {
                'docs/y.md': '# y',
                '.git/HOOKS.md': 'should not appear',
            })
            cands, excluded = discover_candidates(root)
            paths = {c.rel_path for c in cands}
            self.assertNotIn('.git/HOOKS.md', paths)
            # `.git` is in DEFAULT_SKIP_DIRS — sanity-check the constant
            self.assertIn('.git', DEFAULT_SKIP_DIRS)

    def test_excludes_oversize_changelog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            big_body = 'x' * (LARGE_CHANGELOG_BYTES + 1)
            self._seed(root, {
                'CHANGELOG.md': big_body,
                'docs/notes.md': '# notes',
            })
            cands, excluded = discover_candidates(root)
            paths = {c.rel_path for c in cands}
            self.assertNotIn('CHANGELOG.md', paths)
            self.assertTrue(
                any('CHANGELOG' in e.reason for e in excluded),
                f'oversize CHANGELOG should be excluded; got {[e.reason for e in excluded]}',
            )

    def test_excludes_empty_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed(root, {
                'docs/empty.md': '',
                'docs/full.md': '# content',
            })
            cands, _ = discover_candidates(root)
            paths = {c.rel_path for c in cands}
            self.assertEqual(paths, {'docs/full.md'})

    def test_keeps_root_level_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed(root, {
                'README.md': '# r',
                'CONTRIBUTING.md': '# c',
            })
            cands, _ = discover_candidates(root)
            paths = {c.rel_path for c in cands}
            self.assertIn('README.md', paths)
            self.assertIn('CONTRIBUTING.md', paths)


# ----------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------

class InferenceTests(unittest.TestCase):
    def _make_candidate(self, tmp: Path, rel: str, body: str) -> Candidate:
        p = tmp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding='utf-8')
        return Candidate(
            path=p.resolve(),
            rel_path=rel,
            size_bytes=len(body.encode('utf-8')),
        )

    def test_bullet_lessons_high_confidence(self):
        body = '\n'.join(
            f'- TRAP (2026-04-{i:02d}): pitfall {i}'
            for i in range(1, 21)
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cand = self._make_candidate(root, 'lessons.md', body)
            result = infer_parser(cand, root)
            self.assertEqual(result.parser, 'bullet_lessons')
            self.assertEqual(result.confidence, 'high')
            self.assertIn('TRAP', result.parser_options['labels'])

    def test_bullet_lessons_medium_confidence(self):
        # 4 bullet-shaped lines out of ~20 non-empty → ~20% match → medium
        body = '\n'.join([
            '- TRAP (2026-04-01): one',
            '- TRAP (2026-04-02): two',
            '- PATTERN (2026-04-03): three',
            '- PATTERN (2026-04-04): four',
            *['some other prose text on a non-bullet line.' for _ in range(16)],
        ])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cand = self._make_candidate(root, 'mixed.md', body)
            result = infer_parser(cand, root)
            self.assertEqual(result.parser, 'bullet_lessons')
            self.assertEqual(result.confidence, 'medium')

    def test_bullet_errors_high_confidence(self):
        body = (
            '## 2026-04-12 - Stripe webhook signature mismatch\n'
            '\n'
            '- **Issue:** All Stripe webhook events 400ed.\n'
            '- **Root Cause:** Body re-serialized before HMAC verify.\n'
            '- **Fix:** Capture rawBody and verify against that.\n'
            '- **Verification:** Replayed last 24h.\n'
            '\n'
            '## 2026-04-19 - Lockup on currency conversion\n'
            '\n'
            '- **Issue:** p99 latency spiked.\n'
            '- **Root Cause:** Stuck Promise blocked downstream calls.\n'
            '- **Fix:** Bound in-flight count + timeout.\n'
            '- **Verification:** Load test sustained.\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cand = self._make_candidate(root, 'errors.md', body)
            result = infer_parser(cand, root)
            self.assertEqual(result.parser, 'bullet_errors')
            self.assertEqual(result.confidence, 'high')

    def test_markdown_h1_h2_with_frontmatter(self):
        body = (
            '---\n'
            'title: Test ADR\n'
            'date: 2026-01-15\n'
            '---\n'
            '\n'
            '# Test ADR\n'
            '\n'
            '## Context\n'
            'foo bar\n'
            '\n'
            '## Decision\n'
            'baz\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cand = self._make_candidate(root, 'adr.md', body)
            result = infer_parser(cand, root)
            self.assertEqual(result.parser, 'markdown_h1_h2')
            self.assertEqual(result.confidence, 'high')

    def test_markdown_h1_h2_without_frontmatter(self):
        body = (
            '# Title\n\n'
            '## Section A\n\nfoo\n\n'
            '## Section B\n\nbar\n\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cand = self._make_candidate(root, 'doc.md', body)
            result = infer_parser(cand, root)
            self.assertEqual(result.parser, 'markdown_h1_h2')
            self.assertEqual(result.confidence, 'high')

    def test_markdown_section_default_fallback(self):
        # Plain prose with one H2, no H1, no frontmatter, no bullets.
        body = (
            'Some intro paragraph.\n\n'
            '## Only one section\n\n'
            'with body content. Nothing else structural.\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cand = self._make_candidate(root, 'plain.md', body)
            result = infer_parser(cand, root)
            self.assertEqual(result.parser, 'markdown_section')
            self.assertEqual(result.confidence, 'low')


# ----------------------------------------------------------------------------
# Naming
# ----------------------------------------------------------------------------

class NamingTests(unittest.TestCase):
    def test_sanitize_hyphens(self):
        self.assertEqual(_sanitize('how-to'), 'how_to')

    def test_sanitize_strips_leading_digits(self):
        self.assertEqual(_sanitize('123abc'), 'abc')

    def test_sanitize_truncates(self):
        long = 'a' * 50
        self.assertLessEqual(len(_sanitize(long)), 32)

    def test_sanitize_empty_falls_back(self):
        self.assertEqual(_sanitize('!!!'), 'unnamed')

    def test_ancestor_prefix(self):
        path = '.agent/skills/audit-docs/examples/good'
        self.assertEqual(_ancestor_prefix(path, depth=1), 'examples')
        self.assertEqual(_ancestor_prefix(path, depth=2), 'audit_docs_examples')

    def _make_grouped(self, kind: str, path: str, parser: str = 'markdown_section') -> GroupedSource:
        return GroupedSource(
            kind=kind,
            path=path,
            parser=parser,
            confidence='high',
        )

    def test_no_collision_keeps_derived_name(self):
        sources = [
            self._make_grouped('single_file', 'docs/lessons.md'),
            self._make_grouped('directory_glob', 'docs/decisions'),
        ]
        named, renames, collisions = assign_names(sources, no_prompt=True)
        names = [ns.name for ns in named]
        self.assertEqual(names, ['lessons', 'decisions'])
        self.assertEqual(collisions, {})

    def test_hyphen_rename_is_recorded(self):
        sources = [self._make_grouped('directory_glob', 'docs/how-to-guides')]
        named, renames, _ = assign_names(sources, no_prompt=True)
        self.assertEqual(named[0].name, 'how_to_guides')
        self.assertIn('docs/how-to-guides', renames)

    def test_collision_no_prompt_uses_progressive_disambiguation(self):
        sources = [
            self._make_grouped('directory_glob', 'docs/decisions'),
            self._make_grouped('directory_glob', 'archive/decisions'),
        ]
        named, _, collisions = assign_names(sources, no_prompt=True)
        names = sorted(ns.name for ns in named)
        # Progressive disambiguation kicks in at depth=1 already (`docs`
        # and `archive` differ), so output should be unique by parent dir.
        self.assertEqual(names, ['archive_decisions', 'docs_decisions'])
        self.assertEqual(len(collisions), 2)

    def test_collision_walks_up_when_parent_matches(self):
        # Both have parent `examples`; disambiguation must walk up another level.
        sources = [
            self._make_grouped('directory_glob', '.agent/audit-docs/examples/good'),
            self._make_grouped('directory_glob', '.agent/audit-incident/examples/good'),
        ]
        named, _, _ = assign_names(sources, no_prompt=True)
        names = [ns.name for ns in named]
        # All unique, both contain a hint to their distinguishing ancestor
        self.assertEqual(len(set(names)), 2)
        self.assertTrue(any('audit_docs' in n for n in names))
        self.assertTrue(any('audit_incident' in n for n in names))

    def test_resolver_can_be_injected(self):
        sources = [
            self._make_grouped('directory_glob', 'docs/decisions'),
            self._make_grouped('directory_glob', 'archive/decisions'),
        ]
        # Inject a resolver that picks option 1: keep first as-is, prefix second
        named, _, collisions = assign_names(
            sources,
            no_prompt=False,
            resolver=lambda name, candidates: 1,
        )
        names = [ns.name for ns in named]
        self.assertEqual(names, ['decisions', 'archive_decisions'])

    def test_resolver_cancel_raises(self):
        sources = [
            self._make_grouped('directory_glob', 'docs/decisions'),
            self._make_grouped('directory_glob', 'archive/decisions'),
        ]
        with self.assertRaises(CollisionCancelledError):
            assign_names(
                sources,
                no_prompt=False,
                resolver=lambda name, candidates: 4,
            )


# ----------------------------------------------------------------------------
# Emitter — TOML round-trip
# ----------------------------------------------------------------------------

class EmitterRoundTripTests(unittest.TestCase):
    """The emitted TOML must parse via `daecore.config.load_config`."""

    def _write_and_load(self, named: list[NamedSource]):
        toml_text = emit_toml(named, _now=FIXED_NOW)
        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.toml', delete=False, encoding='utf-8',
        ) as f:
            f.write(toml_text)
            path = Path(f.name)
        try:
            return load_config(path), toml_text
        finally:
            path.unlink()

    def _make(self, kind: str, path: str, parser: str, **kw) -> GroupedSource:
        return GroupedSource(kind=kind, path=path, parser=parser, **kw)

    def test_single_source_round_trip(self):
        gs = self._make(
            'single_file', 'docs/lessons.md', 'bullet_lessons',
            confidence='high',
            parser_options={'labels': ['TRAP', 'PATTERN']},
            line_match_pct=62.0,
        )
        named = [NamedSource(name='lessons', source=gs)]
        config, _ = self._write_and_load(named)
        self.assertEqual(len(config.sources), 1)
        self.assertEqual(config.sources[0].name, 'lessons')
        self.assertEqual(config.sources[0].parser, 'auto')
        self.assertEqual(
            config.sources[0].parser_options.get('labels'),
            ['TRAP', 'PATTERN'],
        )

    def test_catch_all_with_excludes(self):
        gs = self._make(
            'catch_all', 'docs', 'markdown_section',
            confidence='catch-all',
            glob='*.md',
            recursive=True,
            exclude_globs=('docs/lessons.md', 'docs/decisions/*.md'),
        )
        named = [NamedSource(name='docs_general', source=gs)]
        config, toml_text = self._write_and_load(named)
        self.assertEqual(len(config.sources), 1)
        s = config.sources[0]
        self.assertEqual(s.name, 'docs_general')
        self.assertEqual(s.parser, 'auto')
        self.assertTrue(s.recursive)
        self.assertEqual(
            sorted(s.exclude_globs),
            sorted(['docs/lessons.md', 'docs/decisions/*.md']),
        )
        # And the inline rationale comment is present
        self.assertIn('auto-detected', toml_text)


# ----------------------------------------------------------------------------
# Fixture-repo end-to-end tests
# ----------------------------------------------------------------------------

class FixtureRunTests(unittest.TestCase):
    """End-to-end on the 5 fixtures committed under tests/fixtures/auto_init/.

    Asserts structural properties (parser, kind, file count, confidence)
    rather than literal TOML text — text snapshots are too brittle and
    don't survive cosmetic emitter tweaks.
    """

    def _run(self, fixture: str):
        target = FIXTURE_ROOT / fixture
        self.assertTrue(target.is_dir(), f'fixture {fixture!r} missing')
        return run_auto_init(target, preview=True, no_prompt=True)

    def test_adr_heavy_detects_h1_h2(self):
        result = self._run('adr-heavy')
        self.assertFalse(result.seed_mode_triggered)
        # All files in docs/adr/*.md → one directory_glob source
        self.assertEqual(len(result.sources), 1)
        ns = result.sources[0]
        self.assertEqual(ns.source.kind, 'directory_glob')
        self.assertEqual(ns.source.parser, 'markdown_h1_h2')
        self.assertEqual(ns.source.confidence, 'high')
        self.assertEqual(len(ns.source.files), 5)
        # Source name = directory basename
        self.assertEqual(ns.name, 'adr')

    def test_journal_style_detects_bullet_lessons(self):
        result = self._run('journal-style')
        self.assertFalse(result.seed_mode_triggered)
        self.assertEqual(len(result.sources), 1)
        ns = result.sources[0]
        self.assertEqual(ns.source.kind, 'directory_glob')
        self.assertEqual(ns.source.parser, 'bullet_lessons')
        self.assertEqual(ns.source.confidence, 'high')
        self.assertEqual(ns.name, 'journal')

    def test_monorepo_collides_then_resolves(self):
        result = self._run('monorepo')
        self.assertFalse(result.seed_mode_triggered)
        # Two `docs` directories under packages/billing and packages/catalog —
        # name collides on `docs`. With no_prompt=True, progressive
        # disambiguation kicks in.
        names = [ns.name for ns in result.sources]
        # All unique
        self.assertEqual(len(set(names)), len(names))
        # Both flavors of `docs` should be present in some disambiguated form
        joined = ' '.join(names)
        self.assertIn('billing', joined.lower())
        self.assertIn('catalog', joined.lower())

    def test_sparse_triggers_seed_mode(self):
        result = self._run('sparse')
        self.assertTrue(result.seed_mode_triggered)
        self.assertLess(len(result.candidates), SEED_MODE_THRESHOLD)
        # No sources emitted in seed-mode trigger path
        self.assertEqual(result.sources, ())
        self.assertEqual(result.toml_text, '')

    def test_mixed_fixture_emits_all_parser_kinds(self):
        result = self._run('mixed')
        self.assertFalse(result.seed_mode_triggered)
        parsers = [ns.source.parser for ns in result.sources]
        # All four parser arms exercised at least once
        self.assertIn('bullet_lessons', parsers)
        self.assertIn('bullet_errors', parsers)
        self.assertIn('markdown_h1_h2', parsers)
        # markdown_section either as a directory_glob (runbooks/) or catch-all
        self.assertIn('markdown_section', parsers)
        # The catch-all (top-level README.md) is the only catch_all kind
        kinds = [ns.source.kind for ns in result.sources]
        self.assertEqual(kinds.count('catch_all'), 1)
        # bullet_errors source has reconstitute=True
        errors_ns = next(ns for ns in result.sources if ns.source.parser == 'bullet_errors')
        self.assertTrue(errors_ns.source.reconstitute)


# ----------------------------------------------------------------------------
# Doctor extension — post-refresh source quality check
# ----------------------------------------------------------------------------

class DoctorSourceQualityTests(unittest.TestCase):
    """The Tier 1 doctor extension: flag zero-chunk / short-dominant /
    single-chunk sources after refresh.
    """

    def _build_index_with_chunks(self, chunks_per_source: dict[str, list[int]]):
        """Create a minimal sqlite index with just the `chunks` table the
        doctor check reads. Bypass `init_schema` because the full
        schema creates a `vec_chunks` virtual table that requires the
        real sqlite-vec C extension (not in the stub).

        `chunks_per_source` = `{source_name: [content_length, content_length, ...]}`
        """
        import sqlite3

        from daecore.config import SourceConfig

        tmp = tempfile.NamedTemporaryFile(suffix='.db', delete=False)
        tmp.close()
        db_path = Path(tmp.name)

        conn = sqlite3.connect(str(db_path))
        # Mirror the chunks-table shape from storage.init_schema. Only
        # the columns the doctor check selects need to exist.
        conn.execute(
            "CREATE TABLE chunks ("
            "id TEXT PRIMARY KEY, "
            "source TEXT NOT NULL, "
            "content TEXT NOT NULL, "
            "created_at INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL"
            ")"
        )
        cur = conn.cursor()
        rowid = 0
        for src_name, lengths in chunks_per_source.items():
            for length in lengths:
                rowid += 1
                cur.execute(
                    "INSERT INTO chunks (id, source, content, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (f'chunk_{rowid}', src_name, 'x' * length, 0, 0),
                )
        conn.commit()
        conn.close()

        # Stub config — only the fields the check actually reads.
        class _Stub:
            pass
        cfg = _Stub()
        cfg.index_path = str(db_path)
        cfg.sources = [
            SourceConfig(name=name) for name in chunks_per_source
        ]
        return db_path, cfg

    def test_ok_when_all_sources_healthy(self):
        db, cfg = self._build_index_with_chunks({
            'lessons': [200, 300, 400, 500, 600],
            'errors': [150, 250, 350, 450],
        })
        try:
            _finding_1 = _doctor_check_source_quality(cfg)
            _name, status, msg = _finding_1.name, _finding_1.status, _finding_1.message
            self.assertEqual(status, 'OK', f'expected OK, got {status} ({msg})')
        finally:
            db.unlink()

    def test_fail_on_zero_chunk_source(self):
        db, cfg = self._build_index_with_chunks({
            'lessons': [200, 300, 400],
            'silent_source': [],  # zero chunks — parser misfire
        })
        try:
            _finding_2 = _doctor_check_source_quality(cfg)
            _name, status, msg = _finding_2.name, _finding_2.status, _finding_2.message
            self.assertEqual(status, 'FAIL')
            self.assertIn('silent_source', msg)
        finally:
            db.unlink()

    def test_warn_on_short_dominant_source(self):
        db, cfg = self._build_index_with_chunks({
            'fragmented': [10, 20, 30, 15, 25, 12, 18, 22, 14, 28],  # all <50
        })
        try:
            _finding_3 = _doctor_check_source_quality(cfg)
            _name, status, msg = _finding_3.name, _finding_3.status, _finding_3.message
            self.assertEqual(status, 'WARN')
            self.assertIn('fragmented', msg)
            self.assertIn('short', msg)
        finally:
            db.unlink()

    def test_warn_on_single_chunk_source(self):
        db, cfg = self._build_index_with_chunks({
            'collapsed': [200],  # only one chunk — likely shape mismatch
        })
        try:
            _finding_4 = _doctor_check_source_quality(cfg)
            _name, status, msg = _finding_4.name, _finding_4.status, _finding_4.message
            self.assertEqual(status, 'WARN')
            self.assertIn('collapsed', msg)
        finally:
            db.unlink()

    def test_skip_when_no_index(self):

        class _Stub:
            pass
        cfg = _Stub()
        cfg.index_path = '/nonexistent/path/to/index.db'
        cfg.sources = []
        _finding_5 = _doctor_check_source_quality(cfg)
        _name, status, _msg = _finding_5.name, _finding_5.status, _finding_5.message
        self.assertEqual(status, 'SKIP')


# ----------------------------------------------------------------------------
# CLI handler — _run_auto_flow + cmd_init wrapper
# ----------------------------------------------------------------------------

class CliAutoFlowTests(unittest.TestCase):
    """Exercises the daecore.cli wrapper around run_auto_init.

    Engine correctness is covered by FixtureRunTests above; these tests
    pin the CLI's user-facing behavior: deprecation warning, --preview
    output rendering, --force handling, seed-mode fallback.
    """

    def _seed_fixture_repo(self, tmp: Path) -> None:
        """Write a tiny journal-style fixture under tmp/."""
        (tmp / 'journal').mkdir()
        for i in range(1, 6):
            (tmp / 'journal' / f'2026-{i:02d}.md').write_text(
                '\n'.join(
                    f'- TRAP (2026-{i:02d}-{d:02d}): pitfall {d}'
                    for d in range(1, 11)
                ),
                encoding='utf-8',
            )

    def _make_args(self, tmp: Path, **overrides):
        from argparse import Namespace
        ns = Namespace(
            dir=str(tmp),
            preview=False,
            no_prompt=True,
            force=False,
            ai=False,
            auto=True,
            template=None,
            no_golden=True,
            mode=None,
        )
        for k, v in overrides.items():
            setattr(ns, k, v)
        return ns

    def test_preview_does_not_write_file(self):
        from daecore import cli
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            self._seed_fixture_repo(tmp)
            args = self._make_args(tmp, preview=True)
            rc = cli.cmd_init(args)
            self.assertEqual(rc, 0)
            self.assertFalse((tmp / 'daecore.toml').exists())

    def test_writes_daecore_toml_on_success(self):
        from daecore import cli
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            self._seed_fixture_repo(tmp)
            args = self._make_args(tmp)
            rc = cli.cmd_init(args)
            self.assertEqual(rc, 0)
            self.assertTrue((tmp / 'daecore.toml').exists())
            content = (tmp / 'daecore.toml').read_text(encoding='utf-8')
            self.assertIn('[[sources]]', content)
            self.assertIn('parser = "auto"', content)
            self.assertIn('auto-detected', content)

    def test_existing_daecore_toml_blocks_without_force(self):
        from daecore import cli
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            self._seed_fixture_repo(tmp)
            (tmp / 'daecore.toml').write_text('# pre-existing', encoding='utf-8')
            args = self._make_args(tmp)
            rc = cli.cmd_init(args)
            self.assertEqual(rc, 1)
            # File NOT overwritten
            self.assertEqual(
                (tmp / 'daecore.toml').read_text(encoding='utf-8'),
                '# pre-existing',
            )

    def test_force_overwrites_existing_daecore_toml(self):
        from daecore import cli
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            self._seed_fixture_repo(tmp)
            (tmp / 'daecore.toml').write_text('# pre-existing', encoding='utf-8')
            args = self._make_args(tmp, force=True)
            rc = cli.cmd_init(args)
            self.assertEqual(rc, 0)
            self.assertIn(
                'auto-detected',
                (tmp / 'daecore.toml').read_text(encoding='utf-8'),
            )

    def test_ai_alias_emits_deprecation_warning(self):
        from io import StringIO

        from daecore import cli
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            self._seed_fixture_repo(tmp)
            args = self._make_args(tmp, ai=True, auto=False, preview=True)
            captured = StringIO()
            old_stderr = sys.stderr
            sys.stderr = captured
            try:
                cli.cmd_init(args)
            finally:
                sys.stderr = old_stderr
            self.assertIn('--ai` is deprecated', captured.getvalue())

    def test_sparse_repo_falls_through_to_seed_flow(self):
        from daecore import cli
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            # Only 1 markdown file — well below SEED_MODE_THRESHOLD (5).
            (tmp / 'README.md').write_text('# tiny', encoding='utf-8')
            args = self._make_args(tmp, no_prompt=True)
            # Seed flow lives in cli._run_scaffold_flow which writes
            # docs/ starter content; only verify the call returns 0
            # without crashing through the seed path.
            rc = cli.cmd_init(args)
            self.assertEqual(rc, 0)
            # Seed flow writes docs/<category>.md starters by default.
            # Either docs/ exists (seed wrote starters) or daecore.toml
            # exists (auto wrote it) — depends on whether the threshold
            # tripped. Assert at least one of the two.
            wrote_something = (
                (tmp / 'daecore.toml').exists()
                or (tmp / 'docs').exists()
            )
            self.assertTrue(wrote_something)
            if (tmp / 'daecore.toml').exists():
                content = (tmp / 'daecore.toml').read_text(encoding='utf-8')
                self.assertIn('parser = "auto"', content)


if __name__ == '__main__':
    unittest.main()
