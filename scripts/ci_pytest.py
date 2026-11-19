"""Run one hosted pytest selection and keep its console output and JUnit report."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree


def run(report: Path, arguments: list[str]) -> int:
    report.parent.mkdir(parents=True, exist_ok=True)
    xml = report.with_suffix('.xml')
    xml.unlink(missing_ok=True)
    command = [
        sys.executable, '-u', '-m', 'pytest', '-v', '--strict-config',
        '-o', 'faulthandler_timeout=1800', '-o', 'faulthandler_exit_on_timeout=true',
        f'--junitxml={xml}', *arguments,
    ]
    log = report.with_suffix('.log')
    # Follow the file until pytest exits. A child of a timed-out test can inherit stdout.
    with log.open('wb') as output, log.open('rb') as reader, subprocess.Popen(
        command, stdout=output, stderr=subprocess.STDOUT,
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
        code = process.wait()
    if xml.is_file():
        return code
    # A serial test timeout exits pytest before its session-finish hook can write XML.
    # Keep that interrupted run visible to a JUnit reader, alongside the verbose log.
    suite = ElementTree.Element('testsuite', name='pytest', tests='1', errors='1')
    case = ElementTree.SubElement(suite, 'testcase', name='pytest session')
    ElementTree.SubElement(case, 'error', message=f'pytest exited {code} before writing JUnit; see the pytest log')
    ElementTree.ElementTree(suite).write(xml, encoding='utf-8', xml_declaration=True)
    return code or 1


if __name__ == '__main__':
    raise SystemExit(run(Path(sys.argv[1]), sys.argv[2:]))
