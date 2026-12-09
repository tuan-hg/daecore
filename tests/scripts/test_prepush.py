"""The check before a push runs the preflight job's checks, then the suite, and never passes a flaky test."""
from __future__ import annotations

import importlib.util
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
# Preflight job steps that need the hosted event or prepare the hosted machine.
HOSTED_ONLY = {'Install preflight tooling', 'Install gitleaks and actionlint', 'Select the coverage tier and the compiled core',
               'Third-party dependencies resolve on every supported Python'}


@pytest.fixture
def prepush(monkeypatch):
    spec = importlib.util.spec_from_file_location('prepush', ROOT / 'scripts/prepush.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.commands, module.failing, module.missing = [], set(), set()
    module.suite = lambda reports: 0
    module.changed = ''

    def run(command, **_kwargs):
        if command[0] == 'git':
            return SimpleNamespace(returncode=0, stdout=module.changed)
        if 'preflight-tests' in command:
            return SimpleNamespace(returncode=0, stdout='tests/packaging/test_ci_policy.py\n')
        module.commands.append(command)
        if 'scripts/run_full_suite.py' in command:
            return SimpleNamespace(returncode=module.suite(Path(command[command.index('--report-dir') + 1])))
        return SimpleNamespace(returncode=int(any(word in module.failing for word in command)))

    monkeypatch.setattr(module.subprocess, 'run', run)
    monkeypatch.setattr(module.shutil, 'which', lambda name: None if name in module.missing else name)
    return module


def _suite_started(module) -> bool:
    return any('scripts/run_full_suite.py' in command for command in module.commands)


def test_every_check_of_the_preflight_job_runs_here_or_is_named_as_hosted_only(prepush, tmp_path):
    preflight = yaml.safe_load((ROOT / '.github/workflows/tests.yml').read_text(encoding='utf-8'))['jobs']['preflight']
    hosted = {step['name'] for step in preflight['steps'] if 'run' in step}
    local = [name for name, _command, _settings in prepush.preflight_steps(tmp_path)]
    assert set(local) | HOSTED_ONLY == hosted and not set(local) & HOSTED_ONLY
    assert prepush.main(['--basetemp', str(tmp_path)]) == 0
    assert len(prepush.commands) == len(local) + 1 and _suite_started(prepush)
    # The same list of dependency-policy tests the preflight job reads.
    assert (tmp_path / prepush.PREFLIGHT_LISTING).read_text(encoding='utf-8') == 'tests/packaging/test_ci_policy.py\n'


def test_the_secret_scan_is_the_hosted_one_over_the_commits_origin_holds_and_this_push_adds(prepush, tmp_path):
    """A hosted clone holds only origin's branches and tags, so ``--all`` there reads what
    ``--remotes=origin --tags HEAD`` reads here.

    Here ``--all`` would also read local branches and stashes that are never pushed.
    """
    preflight = yaml.safe_load((ROOT / '.github/workflows/tests.yml').read_text(encoding='utf-8'))['jobs']['preflight']
    (hosted,) = [shlex.split(step['run']) for step in preflight['steps'] if step.get('name') == 'No secrets in any commit']
    local = {name: command for name, command, _settings in prepush.preflight_steps(tmp_path)}['No secrets in any commit']
    expected = [f'{part.replace(" --all ", " --remotes=origin --tags ")} HEAD' if part.startswith('--log-opts=')
                else part for part in hosted]
    assert ' --all ' in ' '.join(hosted) and local == expected


@pytest.mark.parametrize(('fault', 'tool', 'step'), [
    ('fails', 'gitleaks', 'No secrets in any commit'),
    ('missing', 'gitleaks', 'No secrets in any commit'),
    # Without it actionlint skips the shell steps the hosted runner's actionlint checks.
    ('missing', 'shellcheck', 'The workflow files pass actionlint'),
])
def test_the_suite_starts_only_after_every_preflight_check_passed(prepush, tmp_path, capsys, fault, tool, step):
    (prepush.failing if fault == 'fails' else prepush.missing).add(tool)
    assert prepush.main(['--basetemp', str(tmp_path)]) == 1
    # The other preflight checks still ran, so one run shows every preflight failure.
    assert not _suite_started(prepush) and len(prepush.commands) == 5 - (fault == 'missing')
    shown = capsys.readouterr().out
    assert f'Failed: {step}. The suite was not started.' in shown
    assert (f'{tool} is not installed' in shown) == (fault == 'missing')


def test_a_tree_that_differs_from_the_commit_is_refused_before_any_check(prepush, tmp_path, capsys):
    """An untracked file a test reads, or a change not yet committed, would pass here and be absent from the push."""
    prepush.changed = '?? tests/fixtures/new.json\n'
    assert prepush.main(['--basetemp', str(tmp_path)]) == 1
    assert prepush.commands == []
    assert 'tests/fixtures/new.json' in capsys.readouterr().out


@pytest.mark.parametrize(('code', 'flaky', 'expected'), [(0, False, 0), (1, False, 1), (0, True, 3), (1, True, 1)])
def test_a_flaky_test_stops_the_check_with_its_own_status(prepush, tmp_path, capsys, code, flaky, expected):
    def suite(reports):
        reports.mkdir(parents=True)
        if flaky:
            (reports / 'main.flaky.json').write_text('[{"nodeid": "tests/a.py::test_b"}]', encoding='utf-8')
        return code

    prepush.suite = suite
    assert prepush.main(['--basetemp', str(tmp_path)]) == expected
    shown = capsys.readouterr().out
    assert ('tests/a.py::test_b (main)' in shown) == flaky
    assert ('Every check passed.' in shown) == (expected == 0)
