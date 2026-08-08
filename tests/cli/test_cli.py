"""Unit contracts for pure CLI helpers.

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
from daecore.cli.retrieval_commands import (  # noqa: E402
    _format_duration_ms as _format_cli_duration_ms,
)
from daecore.config import load_config  # noqa: E402
from daecore.doctor.checks import safe_run_check as _safe_run_check  # noqa: E402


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


class DurationMsFormatterTests(unittest.TestCase):
    def test_seconds_tier_renders_one_decimal(self):
        self.assertEqual(_format_cli_duration_ms('1234.500'), '1.2s')

    def test_sub_second_stays_in_milliseconds(self):
        self.assertEqual(_format_cli_duration_ms(42.0), '42 ms')

    def test_minutes_and_hours_break_down(self):
        # A long index build must never render as a raw second count.
        self.assertEqual(_format_cli_duration_ms(2262000.0), '37m 42s')
        self.assertEqual(_format_cli_duration_ms(3_930_000.0), '1h 05m')

    def test_invalid_duration_returns_placeholder(self):
        self.assertEqual(_format_cli_duration_ms('not a number'), '?')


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

        # _QUERY_VARIANT_MAX caps decomposition at the original + ONE
        # subquery (each variant runs a dense pass per lane — the cap is the
        # dense-time budget, not a parsing limit), so only one follow-up is
        # embedded.
        self.assertEqual(
            pairs,
            [
                (query, 'full-emb'),
                ('What caused webhook retries', 'variant-emb-1'),
            ],
        )
        self.assertEqual(
            calls['texts'],
            ['What caused webhook retries'],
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

    def test_only_auto_is_registered(self):
        # `auto` is the only registered parser. The per-shape extractors are
        # auto's internal dispatch targets, not registry entries a user selects.
        from daecore.parsers import names as parser_names
        registered = set(parser_names())
        self.assertIn('auto', registered)
        self.assertEqual(registered, {'auto'})


if __name__ == '__main__':
    unittest.main()
