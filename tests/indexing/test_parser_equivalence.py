"""CI gate: `parser="auto"` is chunk-equivalent to each shape's gold extractor
over the committed `tests/fixtures/parser/corpus/` fixtures.

`auto` is the sole parser; "gold" is the extractor `auto` dispatches to once it
detects a fixture's shape. The gate proves detection routes each fixture to the
right extractor and enriches metadata only benignly (a superset).
"""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import pytest

from tests._helpers import equivalence_corpus as eqc

_REGISTERED_SHAPES = {
    "dated_entries", "dated_incidents", "titled_sections",
    "sections", "jsonl_records", "plaintext_blocks",
}


@pytest.mark.parametrize(('content', 'passes'), [
    ('', True),
    ('{"message": "A valid record"}\n', True),
    ('{"broken":\n', False),
    ('{"message": "A valid record"}\n{"broken":\n', False),
    ('[]\n', False),
])
def test_corpus_exit_status_requires_successful_parsing(tmp_path, content, passes):
    corpus = tmp_path / 'corpus'
    corpus.mkdir()
    (corpus / 'records.jsonl').write_text(content, encoding='utf-8')
    labels = tmp_path / 'labels.jsonl'
    labels.write_text(json.dumps({
        'file': 'corpus/records.jsonl', 'shape': 'jsonl_records',
    }) + '\n', encoding='utf-8')

    assert eqc.main(['--corpus-dir', str(corpus), '--labels', str(labels)]) == (0 if passes else 1)


def test_unreadable_auto_result_cannot_match_successful_empty_gold(tmp_path, monkeypatch):
    path = tmp_path / 'empty.jsonl'
    path.write_text('', encoding='utf-8')
    outcome = eqc.get_parser('auto')(path, 'corpus', {}, tmp_path)
    assert outcome.disposition == 'empty'
    failed = replace(outcome, disposition='unreadable', reason='input_unreadable')
    monkeypatch.setattr(eqc, 'get_parser', lambda _name: lambda *_args: failed)

    equivalent, reason = eqc.compare_auto_vs_gold(path, 'jsonl_records', 'corpus', {}, tmp_path)
    assert not equivalent
    assert reason == 'auto parse failed: unreadable (input_unreadable)'


class ParserEquivalenceCorpusTests(unittest.TestCase):
    def test_corpus_gate_green(self):
        """Every labelled fixture: auto == pinned (modulo parser_trace)."""
        for labels_path in (eqc.DEFAULT_LABELS, eqc.DEFAULT_CORPUS_DIR / "taxonomy" / "labels.taxonomy.jsonl"):
            with self.subTest(labels=labels_path.name):
                overall, rows = eqc.run_corpus(labels_path=labels_path)
                self.assertTrue(rows, "corpus has no labelled fixtures")
                for r in rows:
                    self.assertTrue(r["equiv"], f"{r['file']}: {r['diff']}")
                self.assertTrue(overall)

    def test_corpus_covers_every_shape(self):
        """Guard against the gate silently shrinking below full shape coverage."""
        labels = eqc.load_labels(eqc.DEFAULT_LABELS)
        self.assertEqual({e["shape"] for e in labels}, _REGISTERED_SHAPES)

    def test_empty_corpus_is_not_green(self):
        """A gate that evaluates nothing must NOT report success (anti-vacuous)."""
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty_labels.jsonl"
            empty.write_text("# no fixtures\n", encoding="utf-8")
            overall, rows = eqc.run_corpus(
                corpus_dir=eqc.DEFAULT_CORPUS_DIR, labels_path=empty,
            )
        self.assertEqual(rows, [])
        self.assertFalse(overall)

    def test_harness_detects_divergence(self):
        """Anti-tautology: comparing auto against the WRONG shape's extractor
        MUST report non-equivalent — proving the gate can actually fail, not
        just rubber-stamp internal consistency."""
        labels = {e["shape"]: e for e in eqc.load_labels(eqc.DEFAULT_LABELS)}
        entry = labels["dated_incidents"]
        path = eqc.DEFAULT_CORPUS_DIR.parent / entry["file"]
        equiv, diff = eqc.compare_auto_vs_gold(
            path, "dated_entries", "errors", {}, eqc.DEFAULT_CORPUS_DIR.parent
        )
        self.assertFalse(equiv)
        self.assertIsNotNone(diff)


class MetadataSupersetEquivalenceTests(unittest.TestCase):
    """Equivalence accepts `auto` ENRICHING metadata (filling a None first-class
    key) but must still catch every data-loss class: a mutated/dropped value, a
    content change, or a count change.
    """

    @staticmethod
    def _chunk(content, **meta):
        return {"content": content, **meta}

    def test_added_date_is_equivalent(self):
        gold = [self._chunk("identical body text", title="T")]
        auto = [self._chunk("identical body text", title="T", date="2026-05-27")]
        ok, diff = eqc.compare_chunk_lists(gold, auto)
        self.assertTrue(ok, diff)

    def test_mutated_value_is_not_equivalent(self):
        gold = [self._chunk("identical body text", date="2026-05-27")]
        auto = [self._chunk("identical body text", date="2026-06-01")]
        ok, _ = eqc.compare_chunk_lists(gold, auto)
        self.assertFalse(ok)

    def test_dropped_value_is_not_equivalent(self):
        gold = [self._chunk("identical body text", title="T")]
        auto = [self._chunk("identical body text")]
        ok, _ = eqc.compare_chunk_lists(gold, auto)
        self.assertFalse(ok)

    def test_content_change_is_not_equivalent(self):
        gold = [self._chunk("original body", date="2026-05-27")]
        auto = [self._chunk("changed body", date="2026-05-27")]
        ok, _ = eqc.compare_chunk_lists(gold, auto)
        self.assertFalse(ok)

    def test_count_change_is_not_equivalent(self):
        gold = [self._chunk("a body"), self._chunk("b body")]
        auto = [self._chunk("a body")]
        ok, _ = eqc.compare_chunk_lists(gold, auto)
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
