"""Indexer hook for auto-induction integration.

Verifies that `build_index` runs `inducer.run_induction_pass` when
`[induce] enabled = true`, and that the freshly-emitted sidecar's rules
are applied to chunks IN MEMORY before they're persisted to the index
(so the persisted `metadata` carries the induced fields without a
second parse pass).
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from daecore import config as daecore_config
from daecore.parsers import induced_rules
from daecore.retrieval import indexer


class IndexerInductionHookTests(unittest.TestCase):
    """`_maybe_run_induction` orchestrates induce → emit sidecar → re-apply."""

    def setUp(self) -> None:
        induced_rules._clear_cache()

    # `_build_section_chunks` drops bodies <30 chars; the per-file body
    # below stays well above that floor.
    _LONG_BODY = (
        'Body content that is comfortably longer than the section parser '
        'minimum body length of thirty characters.'
    )

    def _make_repo(self, td: Path, *, n_files: int = 12) -> Path:
        """Build a minimal ADR-shape corpus + daecore.toml in `td`.

        Status / Author fields live INSIDE the Decision section so they
        survive `_build_section_chunks`' <30-char preamble filter. (A
        real ADR using `titled_sections` via filename-date routing would
        carry these as frontmatter-adjacent metadata; the test exercises
        the `sections` route as the simplest path through the indexer.)
        """
        adr_dir = td / 'adr'
        adr_dir.mkdir()
        for i in range(n_files):
            (adr_dir / f'adr-{i}.md').write_text(
                f'## Decision\n\n'
                f'Status: Active\nAuthor: alice\n\n'
                f'{self._LONG_BODY} (entry {i})\n',
                encoding='utf-8',
            )
        toml = td / 'daecore.toml'
        toml.write_text(
            'schema_version = 1\n'
            '[induce]\n'
            'enabled = true\n'
            'reinduce_on_index = true\n'
            '[[sources]]\n'
            'name = "adr"\n'
            'path = "adr"\n'
            'parser = "auto"\n',
            encoding='utf-8',
        )
        return toml

    def test_apply_only_mode_does_not_regenerate_sidecar(self):
        """`enabled=true, reinduce_on_index=false` is the apply-only mode.

        The indexer hook must NOT regenerate the sidecar even when the
        corpus is large enough to induce — the user is presumed to be
        hand-authoring rules or wants induction output frozen.
        """
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            self._make_repo(tdp)
            # Apply-only TOML.
            (tdp / 'daecore.toml').write_text(
                'schema_version = 1\n'
                '[induce]\nenabled = true\nreinduce_on_index = false\n'
                '[[sources]]\nname = "adr"\npath = "adr"\nparser = "auto"\n',
                encoding='utf-8',
            )
            cfg = daecore_config.load_config(tdp / 'daecore.toml')
            raw = indexer._collect_chunks(cfg)
            indexer._maybe_run_induction(cfg, raw)
            self.assertFalse((tdp / '.daecore' / 'induced-rules.json').exists())

    def test_induction_disabled_no_sidecar_written(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            self._make_repo(tdp)
            # Override to disabled.
            (tdp / 'daecore.toml').write_text(
                'schema_version = 1\n'
                '[induce]\nenabled = false\n'
                '[[sources]]\nname = "adr"\npath = "adr"\nparser = "auto"\n',
                encoding='utf-8',
            )
            cfg = daecore_config.load_config(tdp / 'daecore.toml')
            raw = indexer._collect_chunks(cfg)
            raw_after = indexer._maybe_run_induction(cfg, raw)
            self.assertIs(raw_after, raw)
            self.assertFalse((tdp / '.daecore' / 'induced-rules.json').exists())

    def test_induction_enabled_emits_sidecar_and_enriches_chunks(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            self._make_repo(tdp)
            cfg = daecore_config.load_config(tdp / 'daecore.toml')
            raw = indexer._collect_chunks(cfg)
            # Before induction: chunks have parser_trace but no induced fields.
            for c in raw:
                self.assertEqual(
                    c['metadata']['parser_trace']['rules_applied'], [],
                )
            indexer._maybe_run_induction(cfg, raw)
            # Sidecar exists and looks well-formed.
            sidecar = tdp / '.daecore' / 'induced-rules.json'
            self.assertTrue(sidecar.is_file())
            data = json.loads(sidecar.read_text(encoding='utf-8'))
            self.assertEqual(data['version'], 1)
            promoted_fields = {r['field'] for r in data['rules']}
            self.assertIn('status', promoted_fields)
            self.assertIn('author', promoted_fields)
            # Re-applied: at least one chunk now carries the induced field.
            self.assertTrue(any(
                c['metadata'].get('status') == 'Active' for c in raw
            ))

    def test_induction_skips_when_signature_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            self._make_repo(tdp)
            cfg = daecore_config.load_config(tdp / 'daecore.toml')
            indexer._maybe_run_induction(cfg, indexer._collect_chunks(cfg))
            sidecar = tdp / '.daecore' / 'induced-rules.json'
            mtime_before = sidecar.stat().st_mtime_ns
            # Second pass without any corpus change — drift-check should
            # short-circuit and leave the sidecar's mtime untouched.
            indexer._maybe_run_induction(cfg, indexer._collect_chunks(cfg))
            mtime_after = sidecar.stat().st_mtime_ns
            self.assertEqual(mtime_before, mtime_after)

    def test_corpus_growth_triggers_reinduction(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            self._make_repo(tdp)
            cfg = daecore_config.load_config(tdp / 'daecore.toml')
            indexer._maybe_run_induction(cfg, indexer._collect_chunks(cfg))
            sidecar = tdp / '.daecore' / 'induced-rules.json'
            before = json.loads(sidecar.read_text(encoding='utf-8'))
            sig_before = before['corpus_signature']
            # Add a new file → corpus signature changes → reinduce.
            new_file = tdp / 'adr' / 'adr-new.md'
            new_file.write_text(
                f'## Decision\n\n'
                f'Status: Draft\nAuthor: bob\n\n{self._LONG_BODY} (new entry)\n',
                encoding='utf-8',
            )
            indexer._maybe_run_induction(cfg, indexer._collect_chunks(cfg))
            after = json.loads(sidecar.read_text(encoding='utf-8'))
            self.assertNotEqual(after['corpus_signature'], sig_before)

    def test_no_parser_trace_chunks_skip_induction(self):
        # If a source uses a legacy named parser (no parser_trace on its
        # chunks), induction should be a no-op rather than crashing.
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            adr_dir = tdp / 'adr'
            adr_dir.mkdir()
            for i in range(12):
                (adr_dir / f'a-{i}.md').write_text(
                    f'# Title {i}\n\n## Section\n\nBody {i} long enough '
                    f'to clear floors easily.\n',
                    encoding='utf-8',
                )
            # FLAGGED (Rule C): parser="sections" is now ignored (forced to "auto");
            # auto always adds parser_trace. The old assertion that parser_trace is
            # absent is invalid post-cutover. The real contract being pinned is that
            # induction produces no sidecar when the corpus has no labeled spans to
            # induce from — that assertion is preserved unchanged below.
            (tdp / 'daecore.toml').write_text(
                'schema_version = 1\n'
                '[induce]\nenabled = true\n'
                '[[sources]]\nname = "adr"\npath = "adr"\n',
                encoding='utf-8',
            )
            cfg = daecore_config.load_config(tdp / 'daecore.toml')
            raw = indexer._collect_chunks(cfg)
            # auto now always stamps parser_trace; the key being present is correct.
            for c in raw:
                self.assertIn('parser_trace', c.get('metadata') or {})
            indexer._maybe_run_induction(cfg, raw)
            # No sidecar emitted — nothing to induce on (no labeled spans).
            self.assertFalse((tdp / '.daecore' / 'induced-rules.json').exists())


class IndexerClassifierHookTests(unittest.TestCase):
    """`_maybe_run_classifier` is the classifier wiring point in build_index."""

    def setUp(self) -> None:
        from daecore.parsers import span_classifier
        span_classifier._STATE = span_classifier.ClassifierState()
        induced_rules._clear_cache()

    def _make_repo(self, td: Path, *, classifier_enabled: bool,
                   classifier_bundle: str = '.daecore/lora-p5a') -> Path:
        adr_dir = td / 'adr'
        adr_dir.mkdir()
        for i in range(3):
            (adr_dir / f'note-{i}.md').write_text(
                f'## Heading\n\nLong-enough prose body that clears the 30 char floor (note {i}).\n',
                encoding='utf-8',
            )
        toml_lines = [
            'schema_version = 1',
            '[induce]',
            'enabled = false',
            '[induce.classifier]',
            f'enabled = {"true" if classifier_enabled else "false"}',
            f'bundle_path = "{classifier_bundle}"',
            '[[sources]]',
            'name = "adr"',
            'path = "adr"',
            'parser = "auto"',
        ]
        toml = td / 'daecore.toml'
        toml.write_text('\n'.join(toml_lines) + '\n', encoding='utf-8')
        return toml

    def test_classifier_disabled_is_noop(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            self._make_repo(tdp, classifier_enabled=False)
            cfg = daecore_config.load_config(tdp / 'daecore.toml')
            raw = indexer._collect_chunks(cfg)
            raw_after = indexer._maybe_run_classifier(cfg, raw)
            self.assertIs(raw_after, raw)
            for c in raw:
                self.assertNotIn(
                    'induced_spans', c.get('metadata') or {},
                )

    def test_classifier_enabled_but_bundle_missing_is_noop(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            self._make_repo(
                tdp, classifier_enabled=True,
                classifier_bundle='.daecore/does-not-exist',
            )
            cfg = daecore_config.load_config(tdp / 'daecore.toml')
            raw = indexer._collect_chunks(cfg)
            # Should not raise, should not add induced_spans.
            indexer._maybe_run_classifier(cfg, raw)
            for c in raw:
                self.assertNotIn(
                    'induced_spans', c.get('metadata') or {},
                )


class GroupChunksByShapeTests(unittest.TestCase):
    def test_groups_by_parser_trace_base_shape(self):
        chunks = [
            {'content': 'a', 'metadata': {'parser_trace': {'base_shape': 'sections'}}},
            {'content': 'b', 'metadata': {'parser_trace': {'base_shape': 'sections'}}},
            {'content': 'c', 'metadata': {'parser_trace': {'base_shape': 'dated_entries'}}},
        ]
        by_shape = indexer._group_chunks_by_shape(chunks)
        self.assertEqual(len(by_shape['sections']), 2)
        self.assertEqual(len(by_shape['dated_entries']), 1)

    def test_chunks_without_parser_trace_dropped(self):
        chunks = [
            {'content': 'x'},                    # no metadata
            {'content': 'y', 'metadata': {}},    # metadata but no parser_trace
            {'content': 'z', 'metadata': {'parser_trace': {'base_shape': 'sections'}}},
        ]
        by_shape = indexer._group_chunks_by_shape(chunks)
        self.assertEqual(len(by_shape['sections']), 1)
        self.assertNotIn('unknown', by_shape)

    def test_malformed_trace_dropped(self):
        chunks = [
            {'content': 'x', 'metadata': {'parser_trace': 'not a dict'}},
            {'content': 'y', 'metadata': {'parser_trace': {}}},
            {'content': 'z', 'metadata': {'parser_trace': {'base_shape': 42}}},
        ]
        by_shape = indexer._group_chunks_by_shape(chunks)
        self.assertEqual(by_shape, {})


if __name__ == '__main__':
    unittest.main()
