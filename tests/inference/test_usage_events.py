"""ONNX Runtime records how it is used, and Daecore turns that off."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

# What the library records while Python imports it, before anything can turn it off: its version, the processors it
# can use, and the graphics card with its driver.
OF_THE_IMPORT = {'ProcessInfo', 'RegisterEpLibraryStart', 'RegisterEpLibraryEnd', 'DriverInfo'}


@pytest.mark.skipif(sys.platform != 'win32', reason='this version of ONNX Runtime records events on Windows only')
def test_a_model_worker_leaves_no_event_of_its_work_even_when_windows_starts_to_listen(identity_model, tmp_path):
    child = subprocess.run(
        [sys.executable, '-B', '-m', 'tests._helpers.usage_events', str(identity_model), str(tmp_path)],
        cwd=Path(__file__).parents[2], capture_output=True, text=True, timeout=120)
    assert child.returncode == 0, child.stderr
    recorded = json.loads(child.stdout)
    # The first event of the import, and the same work without Daecore, show that the recording hears everything.
    assert 'ProcessInfo' in recorded['worker']
    assert {'SessionCreation', 'EvaluationStart', 'RuntimePerf'} <= set(recorded['untouched'])
    assert set(recorded['worker']) <= OF_THE_IMPORT
