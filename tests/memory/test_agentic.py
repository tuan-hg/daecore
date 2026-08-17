"""daecore.agentic — evidence contracts and safe maintenance artifacts."""
from __future__ import annotations

import json
import os
import tempfile
import types
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from daecore import agentic
from daecore.agentic.evidence import EVIDENCE_SCHEMA_VERSION
from tests._config_factory import load_test_config as load_config

_TELEMETRY_TEST_KEY = b'k' * 32


def _pin_telemetry_key() -> bytes:
    from daecore.observability.telemetry_seal import configure_telemetry_key

    configure_telemetry_key(_TELEMETRY_TEST_KEY)
    return _TELEMETRY_TEST_KEY


def _sealed_rows(*rows: dict) -> str:
    from daecore.observability.telemetry_seal import seal_line

    key = _pin_telemetry_key()
    return ''.join(seal_line(json.dumps(row), key) + '\n' for row in rows)


def _open_rows(path: Path) -> list[dict]:
    from daecore.observability.telemetry_seal import open_line

    key = _pin_telemetry_key()
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        opened = open_line(line, key)
        assert opened is not None, 'sealed row must open with the pinned key'
        rows.append(json.loads(opened))
    return rows


class EvidenceContractTests(unittest.TestCase):
    def test_attach_evidence_adds_contract_without_mutating_input(self):
        cfg = types.SimpleNamespace(index_signature=lambda: 'sig-1')
        result = {
            'chunk_id': 'c1',
            'text': 'hello',
            'source': 'lessons',
            'source_path': 'docs/lessons.md',
            'section_path': '## One',
            'score': 0.75,
        }

        out = agentic.attach_evidence([result], cfg, pipeline='hybrid_rerank')

        self.assertNotIn('evidence', result)
        evidence = out[0]['evidence']
        self.assertEqual(evidence['schema_version'], EVIDENCE_SCHEMA_VERSION)
        self.assertEqual(evidence['chunk_id'], 'c1')
        self.assertEqual(evidence['index_signature'], 'sig-1')
        self.assertEqual(evidence['retrieval_pipeline'], 'hybrid_rerank')
        self.assertEqual(evidence['scores']['similarity'], 0.75)
        self.assertEqual(evidence['content_hash'], agentic.content_hash('hello'))


class MaintenanceReportTests(unittest.TestCase):
    def setUp(self):
        self._old_log = os.environ.get('DAECORE_QUERY_LOG_PATH')
        self._old_candidates = os.environ.get('DAECORE_EVAL_CANDIDATES_PATH')
        self.tmp = tempfile.TemporaryDirectory()
        os.environ['DAECORE_QUERY_LOG_PATH'] = str(Path(self.tmp.name) / 'queries.jsonl')
        os.environ['DAECORE_EVAL_CANDIDATES_PATH'] = str(Path(self.tmp.name) / 'eval_candidates.jsonl')

    def tearDown(self):
        if self._old_log is None:
            os.environ.pop('DAECORE_QUERY_LOG_PATH', None)
        else:
            os.environ['DAECORE_QUERY_LOG_PATH'] = self._old_log
        if self._old_candidates is None:
            os.environ.pop('DAECORE_EVAL_CANDIDATES_PATH', None)
        else:
            os.environ['DAECORE_EVAL_CANDIDATES_PATH'] = self._old_candidates
        self.tmp.cleanup()

    def _config(self):
        root = Path(self.tmp.name)
        (root / 'docs').mkdir()
        (root / 'docs' / 'lessons.md').write_text('# Lessons\n', encoding='utf-8')
        toml = root / 'daecore.toml'
        toml.write_text(
            'schema_version = 1\n'
            '[[sources]]\n'
            'name = "lessons"\n'
            'path = "docs/lessons.md"\n',
            encoding='utf-8',
        )
        return load_config(toml)

    def test_report_only_flags_missing_index_and_never_writes(self):
        cfg = self._config()

        report = agentic.maintenance_report(cfg)

        codes = {i['code'] for i in report['issues']}
        self.assertIn('index_missing', codes)
        self.assertIn('golden_set_missing', codes)
        self.assertFalse((cfg.repo_root / '.daecore' / 'maintenance').exists())

    def test_apply_safe_writes_generated_artifacts_only(self):
        cfg = self._config()
        report = agentic.maintenance_report(cfg)
        report['_candidate_entries'] = [{
            'question': 'What lesson applies?',
            'source_file': 'docs/lessons.md',
            'heading_path': '## Lessons',
            'matches_substring': 'Use evidence',
        }]

        result = agentic.write_safe_artifacts(cfg, report, candidate_limit=5)

        written = [Path(p) for p in result['written']]
        self.assertTrue(any(p.name.startswith('maintain-') for p in written))
        candidate_path = cfg.repo_root / 'eval' / 'golden_set.candidates.jsonl'
        self.assertTrue(candidate_path.exists())
        entry = json.loads(candidate_path.read_text(encoding='utf-8').splitlines()[0])
        self.assertEqual(entry['type'], 'usage_candidate')
        self.assertFalse((cfg.repo_root / 'docs' / 'lessons.md').read_text(encoding='utf-8') == '')

    def test_report_summarizes_eval_candidate_hygiene(self):
        cfg = self._config()
        candidate_path = Path(os.environ['DAECORE_EVAL_CANDIDATES_PATH'])
        now = datetime.now(UTC).isoformat().replace('+00:00', 'Z')
        rows = [
            {
                'id': 'ec-1',
                'state': 'candidate',
                'ts': now,
                'last_seen': now,
                'fingerprint': 'fp-1',
                'tool': 'recall_risks',
                'confidence': 0.75,
                'occurrence_count': 2,
                'signals': [{'reason': 'zero_results'}],
            },
            {
                'id': 'ec-2',
                'state': 'candidate',
                'ts': now,
                'last_seen': now,
                'fingerprint': 'fp-2',
                'tool': 'recall_constraints',
                'confidence': 0.35,
                'occurrence_count': 1,
                'signals': [{'reason': 'ambiguous_top_scores'}],
            },
        ]
        candidate_path.write_text(_sealed_rows(*rows), encoding='utf-8')

        report = agentic.maintenance_report(cfg)

        self.assertEqual(report['eval_candidates']['total_entries'], 2)
        self.assertEqual(report['eval_candidates']['by_reason']['zero_results'], 1)
        self.assertEqual(report['eval_candidates']['by_reason']['ambiguous_top_scores'], 1)
        self.assertEqual(report['eval_candidates']['high_confidence_repeated_count'], 1)

    def test_apply_safe_expires_stale_low_confidence_eval_candidates(self):
        cfg = self._config()
        candidate_path = Path(os.environ['DAECORE_EVAL_CANDIDATES_PATH'])
        old = (datetime.now(UTC) - timedelta(days=60)).isoformat().replace('+00:00', 'Z')
        candidate_path.write_text(
            _sealed_rows({
                'id': 'ec-old',
                'state': 'candidate',
                'ts': old,
                'last_seen': old,
                'fingerprint': 'fp-old',
                'tool': 'recall_constraints',
                'confidence': 0.25,
                'occurrence_count': 1,
                'signals': [{'reason': 'ambiguous_top_scores'}],
            }),
            encoding='utf-8',
        )
        report = agentic.maintenance_report(cfg, candidate_stale_days=30)

        result = agentic.write_safe_artifacts(cfg, report, candidate_limit=0)

        self.assertEqual(result['eval_candidate_hygiene']['expired'], 1)
        row = _open_rows(candidate_path)[0]
        self.assertEqual(row['state'], 'expired')
        self.assertEqual(row['hygiene']['reason'], 'stale_low_confidence')
