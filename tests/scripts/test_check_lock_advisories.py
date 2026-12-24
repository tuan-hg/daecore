"""The advisory check covers every locked Python list and fails only when an update would help."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PIN = ('filelock', '4.2.9')


@pytest.fixture(scope='module')
def check():
    spec = importlib.util.spec_from_file_location('check_lock_advisories', ROOT / 'scripts/check_lock_advisories.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Its dataclass looks its own module up by name.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _advisory(name: str, *fixed: str, package: str = 'filelock', severity: str = 'LOW', **extra) -> dict:
    events = [{'introduced': '0'}, *({'fixed': version} for version in fixed)]
    return {'id': name, 'database_specific': {'severity': severity}, **extra, 'affected': [
        {'package': {'ecosystem': 'PyPI', 'name': package}, 'ranges': [{'type': 'ECOSYSTEM', 'events': events}]}]}


def test_every_python_lock_in_the_repository_is_read(check) -> None:
    """A new list that nothing scans would be the blind spot this check exists to close."""
    tracked = subprocess.run(['git', 'ls-files', '*.lock'], cwd=ROOT, check=True, capture_output=True,
                             text=True).stdout.split()
    python = {name for name in tracked if Path(name).name not in {'Cargo.lock', 'core.lock'}}
    assert {path.relative_to(ROOT).as_posix() for path in check.locked_lists()} == python
    found = check.pins(check.locked_lists())
    assert found['uv', next(version for name, version in found if name == 'uv')]
    assert any('runtime.lock' in lists for lists in found.values())


def test_a_list_in_another_form_is_refused_not_skipped(check, tmp_path) -> None:
    path = tmp_path / 'empty.lock'
    path.write_text('# moved elsewhere\n', encoding='utf-8')
    with pytest.raises(ValueError, match='empty.lock pins no package'):
        check.pins([path])


def test_one_list_can_pin_two_versions_of_a_package(check, tmp_path) -> None:
    path = tmp_path / 'tools.lock'
    path.write_text("Some_Tool[extra]==1.0 ; python_version < '3.13' \\\n    --hash=sha256:00\nsome-tool==2.0\n",
                    encoding='utf-8')
    assert check.pins([path, path]) == {('some-tool', '1.0'): ['tools.lock'], ('some-tool', '2.0'): ['tools.lock']}


def test_every_page_of_an_answer_is_read_and_a_short_answer_is_an_error(check) -> None:
    asked = []

    def ask(path, body):
        asked.append(body['queries'])
        if 'page_token' in body['queries'][0]:
            return {'results': [{'vulns': [{'id': 'GHSA-second'}]}]}
        return {'results': [{'vulns': [{'id': 'GHSA-first'}], 'next_page_token': 'more'}, {}]}

    found = check.advisory_ids([PIN, ('uv', '1.0')], ask)
    assert found == {PIN: {'GHSA-first', 'GHSA-second'}, ('uv', '1.0'): set()}
    assert asked[1] == [{'package': {'ecosystem': 'PyPI', 'name': 'filelock'}, 'version': '4.2.9', 'page_token': 'more'}]
    with pytest.raises(ValueError, match='did not answer for every package'):
        check.advisory_ids([PIN, ('uv', '1.0')], lambda path, body: {'results': [{}]})


def test_the_named_version_clears_every_notice_that_has_a_fix(check) -> None:
    notices = check.summarize(PIN, [
        _advisory('GHSA-b', '4.2.12'), _advisory('GHSA-a', '4.3.0', severity='HIGH'),
        # An older line's fix is no way forward from here.
        _advisory('GHSA-c', '3.9.1', '4.10.0', severity='MODERATE'),
    ])
    assert notices.ids == ['GHSA-a', 'GHSA-b', 'GHSA-c']
    assert (notices.worst, notices.clears) == ('high', '4.10.0')


def test_one_problem_counts_once_and_a_withdrawn_notice_does_not_count(check) -> None:
    notices = check.summarize(PIN, [
        _advisory('PYSEC-1', '9.9', aliases=['CVE-1', 'GHSA-a']), _advisory('GHSA-a', '4.3.0', aliases=['CVE-1']),
        _advisory('GHSA-gone', '5.0', withdrawn='2026-12-01T00:00:00Z'),
    ])
    assert (notices.ids, notices.clears) == (['GHSA-a'], '4.3.0')


def test_a_fix_for_another_package_in_the_same_notice_is_not_ours(check) -> None:
    notices = check.summarize(PIN, [_advisory('GHSA-a', '5.0', package='other')])
    assert notices.ids == ['GHSA-a'] and notices.clears is None


@pytest.mark.parametrize(('fixed', 'code', 'line'), [
    (['4.3.0'], 1, 'Update: filelock 4.2.9 in runtime.lock: 1 notice, worst low. Version 4.3.0 or later clears them.'),
    ([], 0, 'Waiting: filelock 4.2.9 in runtime.lock: 1 notice, worst low. No fixed release yet.'),
])
def test_only_a_notice_that_an_update_clears_fails_the_run(check, monkeypatch, tmp_path, capsys, fixed, code, line) -> None:
    summary = tmp_path / 'summary.md'
    monkeypatch.setenv('GITHUB_STEP_SUMMARY', str(summary))
    monkeypatch.setattr(check, 'pins', lambda paths: {PIN: ['runtime.lock']})
    monkeypatch.setattr(check, 'advisory_ids', lambda wanted: {PIN: {'GHSA-a'}})
    monkeypatch.setattr(check, '_request', lambda path: _advisory('GHSA-a', *fixed))
    assert check.main() == code
    printed = capsys.readouterr().out
    assert line in printed and line in summary.read_text(encoding='utf-8')
