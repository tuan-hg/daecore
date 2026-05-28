"""Unit tests for the evidence-contract helpers.

Defect class: evidence-shape drift. The retrieval result -> evidence
object mapping is consumed downstream (MCP markdown, explain reports); a
missing field or an unstamped schema version breaks the provenance line
silently. These are pure functions, so unit coverage is the whole tier.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.agentic.evidence import (  # noqa: E402
    EVIDENCE_SCHEMA_VERSION,
    attach_evidence,
    content_hash,
    evidence_for_result,
    format_evidence_line,
)


class _ConfigWithSignature:
    def index_signature(self) -> str:
        return 'idx-sig-1'


def _result(**overrides) -> dict:
    base = {
        'chunk_id': 'c1',
        'source': 'lessons',
        'source_path': 'docs/lessons.md',
        'section_path': 'A > B',
        'text': 'retrieved body',
        'score': 0.123456789,
    }
    base.update(overrides)
    return base


class ContentHashTests(unittest.TestCase):
    def test_full_sha256_and_deterministic(self) -> None:
        h = content_hash('body')
        self.assertEqual(len(h), 64)
        self.assertEqual(h, content_hash('body'))

    def test_none_hashes_as_empty(self) -> None:
        self.assertEqual(content_hash(None), content_hash(''))


class EvidenceForResultTests(unittest.TestCase):
    def test_stamps_current_schema_and_rank(self) -> None:
        ev = evidence_for_result(_result(), _ConfigWithSignature(), pipeline='hybrid', rank=3)
        self.assertEqual(ev['schema_version'], EVIDENCE_SCHEMA_VERSION)
        self.assertEqual(ev['rank'], 3)
        self.assertEqual(ev['retrieval_pipeline'], 'hybrid')
        self.assertEqual(ev['index_signature'], 'idx-sig-1')

    def test_score_rounded_to_six_places(self) -> None:
        ev = evidence_for_result(_result(score=0.123456789), object(), pipeline='dense')
        self.assertEqual(ev['scores']['similarity'], 0.123457)

    def test_missing_signature_falls_back_to_none(self) -> None:
        # A config without index_signature must not raise.
        ev = evidence_for_result(_result(), object(), pipeline='dense')
        self.assertIsNone(ev['index_signature'])

    def test_source_path_falls_back_to_file_key(self) -> None:
        ev = evidence_for_result(
            _result(source_path=None, file='legacy/file.md'), object(), pipeline='dense'
        )
        self.assertEqual(ev['source_path'], 'legacy/file.md')


class AttachAndFormatTests(unittest.TestCase):
    def test_attach_assigns_one_based_rank(self) -> None:
        enriched = attach_evidence([_result(), _result(chunk_id='c2')], object(), pipeline='hybrid')
        self.assertEqual([r['evidence']['rank'] for r in enriched], [1, 2])
        # Inputs are copied, not mutated.
        self.assertNotIn('evidence', _result())

    def test_format_line_includes_core_fields(self) -> None:
        [enriched] = attach_evidence([_result()], object(), pipeline='hybrid')
        line = format_evidence_line(enriched)
        self.assertIn('chunk_id=c1', line)
        self.assertIn('pipeline=hybrid', line)

    def test_format_line_empty_when_no_evidence(self) -> None:
        self.assertEqual(format_evidence_line({'chunk_id': 'x'}), '')


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
