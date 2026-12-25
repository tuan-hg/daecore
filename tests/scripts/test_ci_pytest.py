"""Failure evidence and the one rerun from the pytest entry point the hosted jobs use."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

RUNNER = Path(__file__).resolve().parents[2] / 'scripts/ci_pytest.py'
# Fails the first time it runs in a folder and passes after that.
FIRST_RUN_FAILS = ('from pathlib import Path\n'
                   'def once(name):\n'
                   '    mark = Path(__file__).with_name(name)\n'
                   '    first = not mark.exists()\n'
                   '    mark.touch()\n'
                   '    return first\n')


def _run(tmp_path, source, *options, selection=('test_example.py',), settings=None):
    (tmp_path / 'test_example.py').write_text(source, encoding='utf-8')
    report = tmp_path / 'reports' / 'example'
    # A hosted job's summary would otherwise show this test's planted flaky test.
    env = {**{name: value for name, value in os.environ.items() if name != 'GITHUB_ACTIONS'},
           'GITHUB_STEP_SUMMARY': str(tmp_path / 'summary.md'), **(settings or {})}
    run = subprocess.run(
        [sys.executable, str(RUNNER), str(report), '--confcutdir=.', '--basetemp', str(tmp_path / 'temp'),
         *options, *selection],
        cwd=tmp_path, env=env, capture_output=True, timeout=120,
    )
    flaky = report.with_suffix('.flaky.json')
    return run, report, json.loads(flaky.read_text(encoding='utf-8')) if flaky.is_file() else None


@pytest.mark.parametrize(('body', 'options', 'element'), [
    ('assert False', [], 'failure'),
    ('from threading import Event\n    Event().wait()', ['-o', 'faulthandler_timeout=1'], 'error'),
], ids=['assertion', 'interrupted'])
def test_a_failed_run_reports_its_test_and_keeps_a_failing_junit(tmp_path, body, options, element):
    run, report, flaky = _run(tmp_path, f'def test_identifiable():\n    {body}\n', *options)
    assert run.returncode != 0 and flaky is None
    log = report.with_suffix('.log').read_bytes()
    assert run.stdout.startswith(log)
    assert b'test_example.py::test_identifiable' in log
    assert ElementTree.parse(report.with_suffix('.xml')).find(f'.//testcase/{element}') is not None
    # An interrupted run is never run again; a failed test is, once, and fails again.
    assert (report.with_name('example-rerun-1.xml').is_file(), b'Failed again alone' in run.stdout) == (
        (element == 'failure',) * 2)


@pytest.mark.parametrize(('source', 'options', 'nodeid'), [
    ('def test_once():\n    assert not once("a")\n', [], 'test_example.py::test_once'),
    ('def test_once():\n    assert not once("a")\ndef test_other():\n    pass\n',
     ['-n', '2', '--dist', 'worksteal', '--max-worker-restart=0'], 'test_example.py::test_once'),
    ('import pytest\n@pytest.mark.parametrize("word", ["a b", "c"])\ndef test_once(word):\n    assert not once(word) or word == "c"\n',
     ['-p', 'no:xdist', '-k', 'once'], 'test_example.py::test_once[a b]'),
    ('class TestGroup:\n    def test_once(self):\n        assert not once("a")\n', ['-m', 'not slow'],
     'test_example.py::TestGroup::test_once'),
    ('import pytest\n@pytest.fixture\ndef leaving():\n    yield\n    assert not once("a")\n'
     'def test_once(leaving):\n    pass\n', [], 'test_example.py::test_once'),
    # A parameter id may hold the separator of a test id, as an IPv6 address does.
    ('import pytest\n@pytest.mark.parametrize("host", ["::1"])\ndef test_once(host):\n    assert not once("a")\n',
     [], 'test_example.py::test_once[::1]'),
], ids=['plain', 'parallel', 'parameter', 'class', 'teardown', 'separator-in-parameter'])
def test_a_test_that_passes_alone_is_recorded_as_flaky_and_the_run_succeeds(tmp_path, source, options, nodeid):
    run, report, flaky = _run(tmp_path, FIRST_RUN_FAILS + source, '-o', 'markers=slow', *options,
                              settings={'GITHUB_ACTIONS': 'true'})
    assert run.returncode == 0, run.stdout.decode(errors='replace')
    [record] = flaky
    assert record['nodeid'] == nodeid and 'assert not' in record['text']
    # The run stays green, so a hosted runner shows the test as a warning and in the job's summary.
    assert f'::warning title=Flaky test::{nodeid} failed in example and passed alone.'.encode() in run.stdout
    assert f'- `{nodeid}`' in (tmp_path / 'summary.md').read_text(encoding='utf-8')
    # The first failure stays on record beside the rerun.
    first = ElementTree.parse(report.with_suffix('.xml'))
    assert len(first.findall('.//testcase/failure') + first.findall('.//testcase/error')) == 1
    again = next(ElementTree.parse(report.with_name('example-rerun-1.xml')).iter('testsuite'))
    assert (again.get('tests'), again.get('failures'), again.get('errors')) == ('1', '0', '0')
    # The rerun is one process, whatever the selection used.
    assert b' workers' not in report.with_name('example-rerun-1.log').read_bytes()


@pytest.mark.parametrize(('source', 'options'), [
    # Skipped the second time: it did not pass.
    ('import pytest\ndef test_once():\n    if not once("a"):\n        pytest.skip("gone")\n    assert False\n', []),
    # One of two fails again.
    ('def test_once():\n    assert not once("a")\ndef test_never():\n    assert False\n', []),
    # Too many failures to be chance.
    ('import pytest\n@pytest.mark.parametrize("n", range(4))\ndef test_once(n):\n    assert not once(str(n))\n', []),
    # Without pytest's record of the failed tests, nothing is known to run again.
    ('def test_once():\n    assert not once("a")\n', ['-p', 'no:cacheprovider']),
    # A module that cannot be imported is not a test that failed.
    ('import missing_module_for_this_test\ndef test_once():\n    pass\n', []),
    # The worker died, so the test queued behind it never ran.
    ('import os\ndef test_once():\n    if once("a"):\n        os._exit(1)\ndef test_queued():\n    pass\n',
     ['-n', '1', '--max-worker-restart=0']),
    # Run alone, the selection found another test, and that one passed.
    ('import pytest\nif once("collected"):\n    def test_once():\n        assert False\nelse:\n'
     '    @pytest.mark.parametrize("case", ["other"])\n    def test_once(case):\n        pass\n', []),
], ids=['skipped', 'fails-again', 'too-many', 'no-record', 'import-error', 'worker-crashed', 'other-test-passed'])
def test_a_run_stays_failed_unless_every_failure_passes_alone(tmp_path, source, options):
    run, _report, _flaky = _run(tmp_path, FIRST_RUN_FAILS + source, *options)
    assert run.returncode != 0


def test_three_failures_that_each_pass_alone_are_still_flaky(tmp_path):
    source = 'import pytest\n@pytest.mark.parametrize("n", range(3))\ndef test_once(n):\n    assert not once(str(n))\n'
    run, _report, flaky = _run(tmp_path, FIRST_RUN_FAILS + source)
    assert run.returncode == 0, run.stdout.decode(errors='replace')
    assert [record['nodeid'] for record in flaky] == [f'test_example.py::test_once[{n}]' for n in range(3)]


def test_a_failure_in_the_test_and_in_its_teardown_are_both_on_record(tmp_path):
    source = ('import pytest\n@pytest.fixture\ndef leaving():\n    yield\n    assert not once("b"), "in teardown"\n'
              'def test_once(leaving):\n    assert not once("a"), "in the test"\n')
    run, _report, flaky = _run(tmp_path, FIRST_RUN_FAILS + source)
    assert run.returncode == 0, run.stdout.decode(errors='replace')
    [record] = flaky
    assert record['text'].index('in the test') < record['text'].index('in teardown')
    # Away from a hosted runner there is no workflow to read a warning command.
    assert b'::warning' not in run.stdout


def test_a_shell_setting_cannot_change_what_runs(tmp_path):
    """The run is exactly the arguments given, as on a hosted runner, which sets no PYTEST_ADDOPTS."""
    run, report, _flaky = _run(tmp_path, 'def test_never():\n    assert False\n',
                               settings={'PYTEST_ADDOPTS': '--collect-only'})
    assert run.returncode != 0
    assert b'test_example.py::test_never FAILED' in report.with_suffix('.log').read_bytes()
