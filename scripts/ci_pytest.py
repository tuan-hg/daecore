"""Run one hosted pytest selection, keep its output and JUnit report, and run each failure once more alone.

A test that fails in the selection and then passes alone, in its own process,
is flaky: the run succeeds and ``<report>.flaky.json`` records the test with
its first failure. On a hosted runner each flaky test is also a warning on the
run and a line in the job's summary. A test that fails again fails the run. Nothing is run again
when pytest was interrupted, when a worker process crashed (the tests queued
behind it never ran), when more than ``RERUN_LIMIT`` tests failed, or when a
failure cannot be matched to a test.

``PYTEST_ADDOPTS`` is removed, so pytest runs exactly the arguments given, as
on a hosted runner.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

# More failures than this in one selection usually share a cause, such as state one test left behind.
RERUN_LIMIT = 3
# Options whose value is the next argument, in the selections this runner is given.
_VALUE_OPTIONS = frozenset({'-m', '-p', '-o', '-k', '-n', '--dist', '--basetemp'})
_PARALLEL_OPTIONS = frozenset({'-n', '--dist'})
_TEXT_LIMIT = 6000
# What pytest-xdist reports for the test a worker was running when it died.
_WORKER_CRASH = 'crashed while running'


def _pytest(report: Path, arguments: list[str]) -> int:
    xml = report.with_suffix('.xml')
    xml.unlink(missing_ok=True)
    command = [
        sys.executable, '-u', '-m', 'pytest', '-v', '--strict-config',
        '-o', 'faulthandler_timeout=1800', '-o', 'faulthandler_exit_on_timeout=true',
        f'--junitxml={xml}', *arguments,
    ]
    log = report.with_suffix('.log')
    env = {name: value for name, value in os.environ.items() if name != 'PYTEST_ADDOPTS'}
    # Follow the file until pytest exits. A child of a timed-out test can inherit stdout.
    with log.open('wb') as output, log.open('rb') as reader, subprocess.Popen(
        command, stdout=output, stderr=subprocess.STDOUT, env=env,
    ) as process:
        while True:
            finished = process.poll() is not None
            shutil.copyfileobj(reader, sys.stdout.buffer)
            sys.stdout.buffer.flush()
            if finished:
                break
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        return process.wait()


def rerun_arguments(arguments: list[str], nodeid: str, attempt: int) -> list[str]:
    """The selection's own options for one test alone: no parallel workers, no other selection."""
    kept = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        index += 1
        if argument in _VALUE_OPTIONS:
            value = arguments[index]
            index += 1
            if argument in _PARALLEL_OPTIONS:
                continue
            if argument == '--basetemp':
                value = f'{value}-rerun-{attempt}'
            kept += [argument, value]
        elif argument.startswith('--max-worker-restart'):
            continue
        elif argument.startswith('-'):
            kept.append(argument)
        # Anything else selects tests; the one test replaces it.
    return [*kept, nodeid]


def _failed_cases(xml: Path) -> list[ElementTree.Element]:
    return [case for case in ElementTree.parse(xml).iter('testcase')
            if case.find('failure') is not None or case.find('error') is not None]


def _case_key(nodeid: str) -> tuple[str, str]:
    """The JUnit class name and test name pytest writes for a test id. A parameter id may hold ``::``."""
    scoped, bracket, parameters = nodeid.partition('[')
    path, *scopes, name = scoped.split('::')
    return (('.'.join([path.removesuffix('.py').replace('\\', '/').replace('/', '.'), *scopes])),
            name + bracket + parameters)


def _detail(case: ElementTree.Element) -> ElementTree.Element:
    return case.find('failure') if case.find('failure') is not None else case.find('error')


def _first_failures(report: Path, cache: Path) -> dict[str, list[ElementTree.Element]] | None:
    """Each failed test id with its JUnit records, or None when the failures are not exactly known.

    A test that fails and then fails in teardown has two records, in that order.
    """
    try:
        recorded = json.loads((cache / 'v/cache/lastfailed').read_text(encoding='utf-8'))
        cases = _failed_cases(report.with_suffix('.xml'))
    except (OSError, ValueError, ElementTree.ParseError):
        return None
    by_key = {_case_key(nodeid): nodeid for nodeid in recorded if '::' in nodeid}
    failures = {}
    for case in cases:
        nodeid = by_key.get((case.get('classname', ''), case.get('name', '')))
        if nodeid is None:
            return None
        failures.setdefault(nodeid, []).append(case)
    return failures if len(failures) == len(recorded) else None


def _passed_alone(xml: Path, code: int, nodeid: str) -> bool:
    """Whether the rerun ran this test, and only it, and it passed."""
    if code != 0 or not xml.is_file():
        return False
    try:
        cases = list(ElementTree.parse(xml).iter('testcase'))
    except ElementTree.ParseError:
        return False
    return (len(cases) == 1 and (cases[0].get('classname', ''), cases[0].get('name', '')) == _case_key(nodeid)
            and not any(cases[0].find(outcome) is not None for outcome in ('failure', 'error', 'skipped')))


def _record(nodeid: str, cases: list[ElementTree.Element]) -> dict:
    details = [_detail(case) for case in cases]
    return {
        'nodeid': nodeid,
        'kind': details[0].tag,
        'message': ' | '.join(detail.get('message') or '' for detail in details)[:500],
        'text': '\n\n'.join(detail.text or '' for detail in details)[-_TEXT_LIMIT:],
        'seconds': sum(float(case.get('time', 0) or 0) for case in cases),
    }


def _announce(report: Path, flaky: list[dict]) -> None:
    lines = [f'{len(flaky)} flaky test(s) in {report.name}: failed in the selection, passed alone.',
             *(f'  {item["nodeid"]}' for item in flaky)]
    print('\n' + '\n'.join(lines), flush=True)
    if os.environ.get('GITHUB_ACTIONS') == 'true':
        # The job stays green, so the run's warnings are where a flaky test shows.
        # A workflow command reads %, CR and LF in its message as syntax.
        for item in flaky:
            message = item['nodeid'].replace('%', '%25').replace('\r', '%0D').replace('\n', '%0A')
            print(f'::warning title=Flaky test::{message} failed in {report.name} and passed alone.', flush=True)
    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if summary:
        with open(summary, 'a', encoding='utf-8') as output:
            output.write(f'### Flaky tests in `{report.name}`\n\n')
            output.writelines(f'- `{item["nodeid"]}`\n' for item in flaky)
            output.write('\n')


def run(report: Path, arguments: list[str]) -> int:
    report.parent.mkdir(parents=True, exist_ok=True)
    flaky_path = report.with_suffix('.flaky.json')
    flaky_path.unlink(missing_ok=True)
    cache = report.with_suffix('.cache')
    shutil.rmtree(cache, ignore_errors=True)
    xml = report.with_suffix('.xml')
    code = _pytest(report, ['-o', f'cache_dir={cache}', *arguments])
    if not xml.is_file():
        # A serial test timeout exits pytest before its session-finish hook can write XML.
        # Keep that interrupted run visible to a JUnit reader, alongside the verbose log.
        suite = ElementTree.Element('testsuite', name='pytest', tests='1', errors='1')
        case = ElementTree.SubElement(suite, 'testcase', name='pytest session')
        ElementTree.SubElement(case, 'error', message=f'pytest exited {code} before writing JUnit; see the pytest log')
        ElementTree.ElementTree(suite).write(xml, encoding='utf-8', xml_declaration=True)
        return code or 1
    if code != 1:
        # Only exit status 1 means that tests ran and some failed.
        return code
    failures = _first_failures(report, cache)
    if not failures or len(failures) > RERUN_LIMIT:
        return code
    if any(_WORKER_CRASH in (detail.get('message') or '') + (detail.text or '')
           for cases in failures.values() for detail in map(_detail, cases)):
        print('\nA worker process crashed, so some tests did not run. Nothing is run again.', flush=True)
        return code
    print(f'\nRunning {len(failures)} failed test(s) once more, each alone.', flush=True)
    flaky = []
    still_failing = []
    for attempt, (nodeid, cases) in enumerate(sorted(failures.items()), start=1):
        again = report.with_name(f'{report.name}-rerun-{attempt}')
        again_code = _pytest(again, ['-o', f'cache_dir={cache}', *rerun_arguments(arguments, nodeid, attempt)])
        if _passed_alone(again.with_suffix('.xml'), again_code, nodeid):
            flaky.append(_record(nodeid, cases))
        else:
            still_failing.append(nodeid)
    if flaky:
        flaky_path.write_text(json.dumps(flaky, indent=2) + '\n', encoding='utf-8')
        _announce(report, flaky)
    if still_failing:
        print('\nFailed again alone:\n' + '\n'.join(f'  {nodeid}' for nodeid in still_failing), flush=True)
        return code
    return 0


if __name__ == '__main__':
    raise SystemExit(run(Path(sys.argv[1]), sys.argv[2:]))
