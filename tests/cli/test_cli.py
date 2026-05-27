"""daecore.cli — helpers added in Workstream B.

Covers the pure helpers (no I/O, no MCP) so cli surface bugs surface in
unit-test runtime, not in human-driven smoke. The CLI subcommands
themselves are exercised end-to-end in cli-smoke runs; these tests pin
the helper invariants the smoke can't easily distinguish from no-op.
"""
import sys
import tempfile
import types
import unittest
from pathlib import Path


def _stub_deps():
    """Same stub pattern test_searcher.py uses — keep these tests
    importable in the dev env without sqlite-vec / mcp installed."""
    if 'sqlite_vec' not in sys.modules:
        m = types.ModuleType('sqlite_vec')
        m.load = lambda _c: None
        m.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = m


_stub_deps()
from daecore import cli  # noqa: E402
from daecore.cli.retrieval import _format_duration_ms as _format_cli_duration_ms  # noqa: E402
from daecore.config import load_config  # noqa: E402
from daecore.doctor.checks import safe_run_check as _safe_run_check  # noqa: E402
from daecore.setup.init_flows import (  # noqa: E402
    _ask_multi_select,
    _scaffold_daecore_toml_for_starters,
)


class TruncateAtSentenceBoundaryTests(unittest.TestCase):
    def test_short_text_passes_through(self):
        self.assertEqual(cli._truncate_at_sentence_boundary('hi', 100), 'hi')

    def test_strips_leading_trailing_whitespace(self):
        self.assertEqual(cli._truncate_at_sentence_boundary('  hi  ', 100), 'hi')

    def test_cuts_at_period_within_lookback(self):
        text = 'A' * 400 + '. ' + 'B' * 200
        out = cli._truncate_at_sentence_boundary(text, 500)
        self.assertTrue(out.endswith(' …'))
        # Must include the period, must not extend past it into Bs.
        self.assertIn('A. ', out)
        self.assertNotIn('B', out)

    def test_falls_back_to_whitespace_when_no_sentence_boundary(self):
        text = ('word' * 200)  # no spaces, no punctuation
        out = cli._truncate_at_sentence_boundary(text, 50)
        # No internal whitespace — falls through to hard cut + ellipsis.
        self.assertTrue(out.endswith('…'))
        self.assertLessEqual(len(out), 51 + 1)  # 50 + ellipsis

    def test_handles_none(self):
        self.assertEqual(cli._truncate_at_sentence_boundary(None, 100), '')


class CountMarkdownFilesTests(unittest.TestCase):
    """Heuristic that picks scaffold vs adopt mode in `daecore init --auto`."""

    def _seed(self, root: Path, layout: dict) -> None:
        for rel, body in layout.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding='utf-8')

    def test_empty_workspace_yields_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            count, sample = cli._count_markdown_files(Path(tmp))
            self.assertEqual(count, 0)
            self.assertEqual(sample, [])

    def test_threshold_boundary_4_vs_5(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed(root, {f'docs/agents/d{i}.md': '# x' for i in range(1, 5)})
            count, _ = cli._count_markdown_files(root)
            self.assertEqual(count, 4)
            self.assertLess(count, cli._AI_PERSONA_THRESHOLD)
            # Add the 5th — now at threshold.
            (root / 'docs' / 'agents' / 'd5.md').write_text('# x', encoding='utf-8')
            count, _ = cli._count_markdown_files(root)
            self.assertGreaterEqual(count, cli._AI_PERSONA_THRESHOLD)

    def test_uses_canonical_source_path_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed(root, {
                'README.md': '# ignored',
                'CHANGELOG.md': '# counted',
                'docs/random/readme.md': '# ignored',
                'docs/agents/logs/lessons.md': '# counted',
                'docs/adrs/0001-records.mdx': '# counted',
                '.claude/hooks/session/banner.md': '# ignored',
                '.claude/handoffs/previous.md': '# counted',
            })
            count, sample = cli._count_markdown_files(root)
            self.assertEqual(count, 4)
            self.assertIn('CHANGELOG.md', sample)
            self.assertIn('docs/agents/logs/lessons.md', sample)
            self.assertNotIn('README.md', sample)
            self.assertNotIn('docs/random/readme.md', sample)


class ScaffoldTomlGenerationTests(unittest.TestCase):
    """Scaffold-mode generates a `daecore.toml` from chosen categories.

    The generated TOML MUST round-trip through `load_config` for every
    valid category combination — hyphenated category names (`how-to`)
    must be normalized to a regex-safe `[[sources]] name`.
    """

    def _round_trip(self, categories: list[str]):
        toml_text = _scaffold_daecore_toml_for_starters(categories)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / 'daecore.toml').write_text(toml_text, encoding='utf-8')
            cfg = load_config(tmp_path / 'daecore.toml', repo_root=tmp_path)
        return toml_text, cfg

    def test_single_lessons_category(self):
        toml, cfg = self._round_trip(['lessons'])
        self.assertEqual(len(cfg.sources), 1)
        s = cfg.sources[0]
        self.assertEqual(s.name, 'lessons')
        # Universal-parser-as-design (P7 v2, 2026-05-09): scaffold leaves
        # `parser` unset so the loader default `'auto'` applies. The
        # auto-dispatcher detects the bullet-lessons shape at parse time
        # and forwards `parser_options.labels` to the bullet_lessons
        # parser — same behavior, declared at runtime instead of at
        # scaffold time.
        self.assertEqual(s.parser, 'auto')
        self.assertIn('TRAP', s.parser_options.get('labels', []))

    def test_how_to_hyphen_normalized_to_underscore(self):
        toml, cfg = self._round_trip(['how-to'])
        self.assertEqual(cfg.sources[0].name, 'how_to')
        self.assertEqual(cfg.sources[0].path, 'docs/how-to.md')

    def test_all_categories_round_trip(self):
        from daecore.templates import STARTER_CATEGORIES
        toml, cfg = self._round_trip(list(STARTER_CATEGORIES))
        self.assertEqual(len(cfg.sources), len(STARTER_CATEGORIES))


class ClassifyQuestionTypeTests(unittest.TestCase):
    def test_why_prefix_gives_decision_rationale(self):
        self.assertEqual(cli._classify_question_type('Why did we pick X?'), 'decision_rationale')

    def test_rationale_keyword_anywhere(self):
        self.assertEqual(
            cli._classify_question_type("What's the rationale for Y?"),
            'decision_rationale',
        )

    def test_how_to_prefix(self):
        self.assertEqual(cli._classify_question_type('How do I run tests?'), 'how_to')

    def test_what_is_gives_fact_lookup(self):
        self.assertEqual(cli._classify_question_type('What is the timeout?'), 'fact_lookup')

    def test_default_pattern_recognition(self):
        self.assertEqual(
            cli._classify_question_type("Our policy on retries"),
            'pattern_recognition',
        )


class MatchesSubstringTests(unittest.TestCase):
    def test_strips_leading_whitespace(self):
        self.assertEqual(cli._matches_substring_for('   hello world  '), 'hello world')

    def test_caps_at_120_chars(self):
        long = 'A' * 200
        out = cli._matches_substring_for(long)
        self.assertEqual(len(out), 120)

    def test_takes_first_paragraph_first_line(self):
        text = 'First line of para 1\nSecond line of para 1\n\nPara 2 starts here'
        self.assertEqual(cli._matches_substring_for(text), 'First line of para 1')

    def test_handles_empty(self):
        self.assertEqual(cli._matches_substring_for(''), '')
        self.assertEqual(cli._matches_substring_for(None), '')


class DurationMsFormatterTests(unittest.TestCase):
    def test_includes_milliseconds_and_two_decimal_seconds(self):
        self.assertEqual(_format_cli_duration_ms('1234.500'), '1234 ms (1.23s)')

    def test_under_one_second_still_includes_seconds(self):
        self.assertEqual(_format_cli_duration_ms(42.0), '42 ms (0.04s)')

    def test_invalid_duration_returns_placeholder(self):
        self.assertEqual(_format_cli_duration_ms('not a number'), '?')


class AskMultiSelectTests(unittest.TestCase):
    """Non-interactive paths through `_ask_multi_select` — interactive
    paths are exercised by cli smoke runs."""

    def test_no_prompt_returns_default(self):
        out = _ask_multi_select(
            'pick', ['a', 'b', 'c'],
            no_prompt=True,
            default=['a', 'c'],
        )
        self.assertEqual(out, ['a', 'c'])

    def test_no_prompt_default_is_copy(self):
        # Default list MUST not be mutated by callers.
        default = ['a']
        out = _ask_multi_select('q', ['a', 'b'], no_prompt=True, default=default)
        out.append('mutated')
        self.assertEqual(default, ['a'])


class SafeRunCheckTests(unittest.TestCase):
    """`_safe_run_check` wraps each `cmd_doctor` check so a single
    crashing check (typically a missing transitive dep — `sqlite_vec`
    is the canonical example) doesn't take down the whole report.

    Doctor's value is precisely the WARN/FAIL row a user sees when
    something is misconfigured; if the underlying check raises and
    propagates, the user sees a stack trace instead of the diagnosis.
    """

    def test_passing_check_returns_unchanged(self):
        from daecore.doctor.signals import DoctorFinding

        expected = DoctorFinding('python', 'OK', '3.12.0')

        def _ok():
            return expected
        self.assertEqual(_safe_run_check(_ok), expected)

    def test_check_that_raises_returns_fail(self):
        def _doctor_check_explosive():
            raise RuntimeError('boom')
        finding = _safe_run_check(_doctor_check_explosive)
        self.assertEqual(finding.name, 'explosive')  # `_doctor_check_` prefix stripped
        self.assertEqual(finding.status, 'FAIL')
        self.assertIn('RuntimeError', finding.message)
        self.assertIn('boom', finding.message)

    def test_import_error_in_check_does_not_propagate(self):
        # The actual production failure mode: a missing transitive
        # dep like `sqlite_vec` causing `from daecore import storage`
        # to ImportError inside a check.
        def _doctor_check_schema(_cfg):
            raise ImportError('No module named sqlite_vec')
        result = _safe_run_check(_doctor_check_schema, object())
        self.assertEqual(result.status, 'FAIL')
        self.assertIn('sqlite_vec', result.message)

    def test_check_args_are_forwarded(self):
        from daecore.doctor.signals import DoctorFinding

        def _doctor_check_with_args(a, b):
            return DoctorFinding('args', 'OK', f'{a}+{b}')
        result = _safe_run_check(_doctor_check_with_args, 1, 2)
        self.assertEqual(result, DoctorFinding('args', 'OK', '1+2'))


class QueryVariantPairsTests(unittest.TestCase):
    def test_builds_decomposed_query_variant_pairs(self):
        calls = {}

        class _FakeModel:
            def embed(self, texts):
                calls['texts'] = list(texts)
                for idx, _ in enumerate(calls['texts'], start=1):
                    yield f'variant-emb-{idx}'

        query = "What caused webhook retries and how should workers handle idempotency?"
        pairs = cli._query_variant_pairs(_FakeModel(), query, 'full-emb')

        self.assertEqual(
            pairs,
            [
                (query, 'full-emb'),
                ('What caused webhook retries', 'variant-emb-1'),
                ('How should workers handle idempotency', 'variant-emb-2'),
            ],
        )
        self.assertEqual(
            calls['texts'],
            [
                'What caused webhook retries',
                'How should workers handle idempotency',
            ],
        )


class CaptureContextSourceResultsTests(unittest.TestCase):
    def test_capture_context_source_results_reconstitutes_and_attaches_evidence(self):
        calls = {}

        class _FakeSearcher:
            def hybrid_search(self, query, q_emb, **kwargs):
                calls['query'] = query
                calls['q_emb'] = q_emb
                calls['kwargs'] = kwargs
                return [
                    {
                        'chunk_id': 'fix',
                        'text': 'Sample\n**Fix:** reran the sync',
                        'source': 'errors',
                        'source_path': 'docs/errors.md',
                        'section_path': '## 2026-05-10 - Sample :: Fix',
                        'date': '2026-05-10',
                        'title': 'Sample',
                        'score': 0.9,
                    },
                    {
                        'chunk_id': 'issue',
                        'text': 'Sample\n**Issue:** stale mirror',
                        'source': 'errors',
                        'source_path': 'docs/errors.md',
                        'section_path': '## 2026-05-10 - Sample :: Issue',
                        'date': '2026-05-10',
                        'title': 'Sample',
                        'score': 0.8,
                    },
                ]

        cfg = types.SimpleNamespace(
            fusion=types.SimpleNamespace(mode='rrf', alpha=0.6),
            index_signature=lambda: 'sig-1',
        )
        source = types.SimpleNamespace(name='errors', reconstitute=True)

        from daecore.retrieval import capture_context_source_results
        results = capture_context_source_results(
            _FakeSearcher(),
            cfg,
            source,
            'mirror sync',
            'embedding',
            max_per_source=1,
            threshold=0.2,
            query_variants=[('mirror sync', 'embedding')],
        )

        self.assertEqual(len(results), 1)
        self.assertIn('**Issue:**', results[0]['text'])
        self.assertIn('**Fix:**', results[0]['text'])
        self.assertEqual(results[0]['evidence']['retrieval_pipeline'], 'hybrid_rerank')
        self.assertEqual(results[0]['evidence']['index_signature'], 'sig-1')
        self.assertGreater(calls['kwargs']['top_k'], 1)


class UniversalParserDefaultTests(unittest.TestCase):
    """The universal parser is the design — not an opt-in mode.

    Sources that omit `parser` get the universal dispatcher. Named
    parsers stay in the registry as `auto`'s internal dispatch
    targets, never as user-facing defaults.
    """

    def _write_toml(self, body: str) -> Path:
        import os as _os
        fd, name = tempfile.mkstemp(suffix='.toml')
        _os.close(fd)
        f = Path(name)
        f.write_text(body, encoding='utf-8')
        self.addCleanup(lambda: f.unlink(missing_ok=True))
        return f

    def test_source_without_parser_field_defaults_to_auto(self):
        # Drop the parser field entirely — the loader must fill in
        # 'auto', not 'markdown_section' or any other named parser.
        toml = self._write_toml(
            'schema_version = 1\n'
            '[[sources]]\nname = "docs"\npath = "docs"\n'
        )
        cfg = load_config(toml)
        self.assertEqual(cfg.sources[0].parser, 'auto')

    def test_named_parsers_remain_registered(self):
        # The universal parser dispatches to the named parsers
        # internally on shape detection. Removing them breaks
        # universal extraction. This test pins them in the registry.
        from daecore.parsers import names as parser_names
        registered = set(parser_names())
        for required in (
            'auto',
            'markdown_section', 'markdown_h1_h2',
            'bullet_lessons', 'bullet_errors',
            'jsonl_records', 'plaintext_blocks',
        ):
            self.assertIn(required, registered)


if __name__ == '__main__':
    unittest.main()
