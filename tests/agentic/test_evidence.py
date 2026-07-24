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


class CoordinateVectorTests(unittest.TestCase):
    """Evidence contract: each result carries its visible coordinate vector so
    an agent can epistemically weigh it (attributed evidence)."""

    def _coords(self, **overrides) -> dict:
        ev = evidence_for_result(_result(**overrides), object(), pipeline='hybrid')
        return ev['coordinates']

    def test_coordinates_key_always_present(self) -> None:
        # Emitted like `scores`: always a key so the hand-maintained
        # consumer_keys contract holds even on a coordinate-thin row.
        ev = evidence_for_result(_result(), object(), pipeline='hybrid')
        self.assertIn('coordinates', ev)

    def test_coordinates_empty_when_no_axes_present(self) -> None:
        self.assertEqual(self._coords(), {})

    def test_full_vector_surfaced_from_row(self) -> None:
        coords = self._coords(
            content_types=['decision', 'trap'],
            facet_posteriors={'decision': 0.82, 'trap': 0.4, 'mechanism': 0.1},
            origin='imported',
            origin_subtype='claude',
            standing='provisional',
            governance='mirrored',
            attention='established',
            zone='api',
            valid_at='2026-01-01', invalid_at=None,
        )
        self.assertEqual(coords['content_types'], ['decision', 'trap'])
        self.assertEqual(coords['origin'], 'imported')
        self.assertEqual(coords['origin_subtype'], 'claude')
        self.assertEqual(coords['standing'], 'provisional')
        self.assertEqual(coords['governance'], 'mirrored')
        self.assertEqual(coords['attention'], 'established')
        self.assertEqual(coords['zone'], 'api')
        self.assertEqual(
            coords['valid_interval'], {'valid_at': '2026-01-01', 'invalid_at': None}
        )
        # Top posteriors, rounded, strongest first.
        self.assertEqual(list(coords['facet_posteriors'].items())[0], ('decision', 0.82))

    def test_top_posteriors_capped_at_three_strongest(self) -> None:
        coords = self._coords(
            facet_posteriors={'a': 0.9, 'b': 0.8, 'c': 0.7, 'd': 0.6, 'e': 0.5}
        )
        self.assertEqual(set(coords['facet_posteriors']), {'a', 'b', 'c'})

    def test_non_finite_posterior_is_dropped(self) -> None:
        # decode_posteriors goes through json.loads, which accepts Infinity/NaN;
        # a corrupt stored posterior must not sort to the top and render as
        # `facet=trap:inf`. Only the finite value survives.
        coords = self._coords(
            facet_posteriors={
                'trap': float('inf'), 'decision': 0.5, 'mechanism': float('nan')
            }
        )
        self.assertEqual(coords['facet_posteriors'], {'decision': 0.5})

    def test_missing_attribution_is_not_fabricated(self) -> None:
        coords = self._coords(content_types=['mechanism'])
        self.assertNotIn('origin', coords)
        self.assertNotIn('standing', coords)

    def test_superseded_by_is_not_a_coordinate(self) -> None:
        coords = self._coords(
            superseded_by='mem-next',
            valid_at='2026-01-01',
            invalid_at='2026-02-01',
        )
        self.assertNotIn('superseded_by', coords)
        self.assertEqual(
            coords['valid_interval'],
            {'valid_at': '2026-01-01', 'invalid_at': '2026-02-01'},
        )

    def test_format_line_renders_coordinates(self) -> None:
        [enriched] = attach_evidence(
            [_result(content_types=['decision'],
                     facet_posteriors={'decision': 0.82},
                     origin='declared',
                     standing='canonical',
                     corpus_state='live')],
            object(), pipeline='hybrid',
        )
        line = format_evidence_line(enriched)
        self.assertIn('content_types=decision', line)
        self.assertIn('facet=decision:0.82', line)
        self.assertIn('origin=declared', line)
        self.assertIn('standing=canonical', line)
        self.assertIn('corpus_state=live', line)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
