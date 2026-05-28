"""Unit tests for the eval-candidate hygiene file transform.

Defect class: in-place JSONL rewrite correctness. ``_apply_eval_candidate
_hygiene`` mutates candidate states (duplicate / expired) and rewrites the
file atomically; a corrupt line must survive and only ``candidate``-state
rows may transition. This is the one genuinely state-mutating helper in
the module, so it gets direct unit coverage.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.agentic.maintenance import _apply_eval_candidate_hygiene  # noqa: E402


class HygieneTests(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = Path(tempfile.mkdtemp(prefix='daecore-hygiene-'))
        self._path = self._dir / 'candidates.jsonl'

    def tearDown(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)

    def _write(self, rows: list[dict]) -> None:
        self._path.write_text(
            '\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8'
        )

    def _rows(self) -> list[dict]:
        return [json.loads(line) for line in self._path.read_text(encoding='utf-8').splitlines()]

    def test_missing_file_is_noop(self) -> None:
        result = _apply_eval_candidate_hygiene({'path': str(self._dir / 'absent.jsonl')})
        self.assertEqual(result['updated'], 0)

    def test_empty_plan_is_noop(self) -> None:
        self._write([{'id': 'x', 'state': 'candidate'}])
        result = _apply_eval_candidate_hygiene({'path': str(self._path)})
        self.assertEqual(result['updated'], 0)

    def test_marks_duplicate(self) -> None:
        self._write([{'id': 'x', 'state': 'candidate'}])
        result = _apply_eval_candidate_hygiene(
            {'path': str(self._path), 'mark_duplicate': ['x']}
        )
        self.assertEqual(result['marked_duplicate'], 1)
        self.assertEqual(self._rows()[0]['state'], 'duplicate')

    def test_marks_expired(self) -> None:
        self._write([{'id': 'y', 'state': 'candidate'}])
        result = _apply_eval_candidate_hygiene({'path': str(self._path), 'expire': ['y']})
        self.assertEqual(result['expired'], 1)
        self.assertEqual(self._rows()[0]['state'], 'expired')

    def test_non_candidate_state_is_left_untouched(self) -> None:
        self._write([{'id': 'x', 'state': 'promoted'}])
        result = _apply_eval_candidate_hygiene(
            {'path': str(self._path), 'mark_duplicate': ['x']}
        )
        self.assertEqual(result['updated'], 0)
        self.assertEqual(self._rows()[0]['state'], 'promoted')

    def test_corrupt_line_is_preserved(self) -> None:
        self._path.write_text(
            'not json at all\n' + json.dumps({'id': 'x', 'state': 'candidate'}) + '\n',
            encoding='utf-8',
        )
        _apply_eval_candidate_hygiene({'path': str(self._path), 'mark_duplicate': ['x']})
        lines = self._path.read_text(encoding='utf-8').splitlines()
        self.assertEqual(lines[0], 'not json at all')
        self.assertEqual(json.loads(lines[1])['state'], 'duplicate')


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
