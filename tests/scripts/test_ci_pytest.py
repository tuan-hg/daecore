"""Failure evidence from the same pytest entry point used by the hosted jobs."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

RUNNER = Path(__file__).resolve().parents[2] / 'scripts/ci_pytest.py'


@pytest.mark.parametrize(('body', 'options', 'element'), [
    ('assert False', [], 'failure'),
    ('from threading import Event\n    Event().wait()', ['-o', 'faulthandler_timeout=1'], 'error'),
], ids=['assertion', 'interrupted'])
def test_a_failed_run_reports_its_test_and_keeps_a_failing_junit(tmp_path, body, options, element):
    source = tmp_path / 'test_example.py'
    source.write_text(f'def test_identifiable():\n    {body}\n', encoding='utf-8')
    report = tmp_path / 'reports' / 'example'
    run = subprocess.run(
        [sys.executable, str(RUNNER), str(report), '--confcutdir=.', '-p', 'no:cacheprovider',
         '--basetemp', str(tmp_path / 'temp'), *options, str(source)],
        cwd=tmp_path, capture_output=True, timeout=90,
    )
    assert run.returncode != 0
    log = report.with_suffix('.log').read_bytes()
    assert log == run.stdout
    assert b'test_example.py::test_identifiable' in log
    assert ElementTree.parse(report.with_suffix('.xml')).find(f'.//testcase/{element}') is not None
