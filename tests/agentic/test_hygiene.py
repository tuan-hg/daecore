"""Unit tests for the eval-candidate hygiene file transform.

Defect class: in-place sealed-line rewrite correctness. ``_apply_eval_
candidate_hygiene`` mutates candidate states (duplicate / expired) and
rewrites the file atomically; an unreadable line must survive verbatim and
only ``candidate``-state rows may transition. This is the one genuinely
state-mutating helper in the module, so it gets direct unit coverage.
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
from daecore.observability.telemetry_seal import (  # noqa: E402
    configure_telemetry_key,
    open_line,
    seal_line,
)

_TELEMETRY_TEST_KEY = b'k' * 32


class HygieneTests(unittest.TestCase):
    def setUp(self) -> None:
        configure_telemetry_key(_TELEMETRY_TEST_KEY)
        self._dir = Path(tempfile.mkdtemp(prefix='daecore-hygiene-'))
        self._path = self._dir / 'candidates.jsonl'

    def tearDown(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)

    def _write(self, rows: list[dict]) -> None:
        self._path.write_text(
            '\n'.join(
                seal_line(json.dumps(r), _TELEMETRY_TEST_KEY) for r in rows
            ) + '\n',
            encoding='utf-8',
        )

    def _rows(self) -> list[dict]:
        rows = []
        for line in self._path.read_text(encoding='utf-8').splitlines():
            opened = open_line(line, _TELEMETRY_TEST_KEY)
            assert opened is not None, 'sealed row must open with the pinned key'
            rows.append(json.loads(opened))
        return rows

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
        sealed_candidate = seal_line(
            json.dumps({'id': 'x', 'state': 'candidate'}), _TELEMETRY_TEST_KEY,
        )
        self._path.write_text(
            'not a sealed line at all\n' + sealed_candidate + '\n',
            encoding='utf-8',
        )
        _apply_eval_candidate_hygiene({'path': str(self._path), 'mark_duplicate': ['x']})
        lines = self._path.read_text(encoding='utf-8').splitlines()
        self.assertEqual(lines[0], 'not a sealed line at all')
        reopened = open_line(lines[1], _TELEMETRY_TEST_KEY)
        assert reopened is not None
        self.assertEqual(json.loads(reopened)['state'], 'duplicate')


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
