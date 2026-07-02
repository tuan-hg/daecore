"""Contract tests for the agentic schema-version + evidence surface.

A discriminator here is the evidence object: ``evidence_for_result``
produces it, ``render_explain_markdown`` + ``format_evidence_line`` consume
it. The renderers read most keys via ``.get()`` (so a dropped key degrades
the provenance line silently) except ``evidence['rank']``, which is a hard
index that would ``KeyError``. These tests pin that the producer keeps
emitting the superset of keys the renderers consume, plus the stamped
schema versions — dropping any consumed key fails the parity assertion
before it can degrade or crash rendering.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.agentic.evidence import (  # noqa: E402
    EVIDENCE_SCHEMA_VERSION,
    evidence_for_result,
)
from daecore.agentic.maintenance import MAINTENANCE_SCHEMA_VERSION  # noqa: E402


@pytest.mark.contract
class SchemaVersionContractTests(unittest.TestCase):
    def test_schema_versions_are_stable_ints(self) -> None:
        self.assertIsInstance(EVIDENCE_SCHEMA_VERSION, int)
        self.assertIsInstance(MAINTENANCE_SCHEMA_VERSION, int)
        self.assertGreaterEqual(EVIDENCE_SCHEMA_VERSION, 1)
        self.assertGreaterEqual(MAINTENANCE_SCHEMA_VERSION, 1)

    def test_producer_stamps_current_evidence_version(self) -> None:
        ev = evidence_for_result({'chunk_id': 'c'}, object(), pipeline='dense')
        self.assertEqual(ev['schema_version'], EVIDENCE_SCHEMA_VERSION)


@pytest.mark.contract
class EvidenceKeyParityContractTests(unittest.TestCase):
    """The producer must emit every evidence key the renderers consume."""

    def test_consumer_keys_are_a_subset_of_produced(self) -> None:
        produced = set(
            evidence_for_result(
                {'chunk_id': 'c', 'source': 's', 'source_path': 'p', 'text': 't', 'score': 0.5},
                object(),
                pipeline='hybrid',
                rank=1,
            )
        )
        # Keys read by render_explain_markdown + format_evidence_line. `rank`
        # is the only hard index (KeyError on drop); the rest degrade the
        # provenance line silently — so the gate is "producer keeps the
        # superset", not "renderer raises". This list is maintained by hand;
        # when a renderer starts consuming a new evidence key, add it here.
        consumer_keys = {
            'rank', 'source', 'source_path', 'chunk_id',
            'content_hash', 'retrieval_pipeline', 'scores', 'coordinates',
        }
        missing = consumer_keys - produced
        self.assertEqual(
            missing, set(),
            f'evidence producer dropped keys the explain/format renderers read: {missing}',
        )


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
