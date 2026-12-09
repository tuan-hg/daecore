"""Exercise CI routing against real Git merges and enforce both gate verdicts."""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import ci_policy
import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]


def _metadata(*dependencies: str) -> dict:
    return {'project': {'name': 'example', 'dependencies': list(dependencies)}}


@pytest.mark.parametrize(('before', 'after', 'expected'), [
    (_metadata('rich>=13'), _metadata('rich>=14'), {'rich'}),
    (_metadata('rich>=13'), _metadata('rich>=13'), set()),
    (_metadata('rich>=13', 'numpy>=2'), _metadata('rich>=14', 'numpy>=3'), {'rich', 'numpy'}),
    (_metadata('rich>=13'), _metadata('rich>=14', 'new-package>=1'), None),
    (_metadata('rich>=13', 'anyio>=4'), _metadata('rich>=14'), None),
    (_metadata('rich>=13'), _metadata('rich[extra]>=14'), None),
    (_metadata('rich>=13'), _metadata('rich>=14; sys_platform == "win32"'), None),
    (_metadata('rich>=13; sys_platform == "win32"'), _metadata('rich>=14; sys_platform == "win32"'), None),
    (_metadata('rich>=13; python_version < "3.12"'), _metadata('rich>=14; python_version < "3.12"'), None),
    (_metadata('rich>=13'), _metadata('rich @ https://example.invalid/rich.whl'), None),
    (_metadata('rich>=13'), {'project': {'name': 'renamed', 'dependencies': ['rich>=14']}}, None),
    (_metadata('rich>=13'), {'project': {'name': 'example'}, 'dependency-groups': {'dev': ['rich>=14']}}, None),
])
def test_only_version_constraints_are_routine(before, after, expected) -> None:
    originals = copy.deepcopy((before, after))
    assert ci_policy.version_updates(before, after) == expected
    assert (before, after) == originals


def test_dev_updates_keep_their_group_and_normalize_package_names() -> None:
    before = {'project': {}, 'dependency-groups': {'dev': ['pytest_xdist>=3.8']}}
    after = {'project': {}, 'dependency-groups': {'dev': ['pytest-xdist>=3.9']}}
    assert ci_policy.version_updates(before, after) == {'pytest-xdist'}
    after['dependency-groups']['eval'] = []
    assert ci_policy.version_updates(before, after) is None


def test_runtime_updates_count_as_routine_candidates() -> None:
    before = {'project': {}, 'dependency-groups': {'runtime': ['rich>=13']}}
    after = {'project': {}, 'dependency-groups': {'runtime': ['rich>=14']}}
    assert ci_policy.version_updates(before, after) == {'rich'}


def test_ambiguous_requirements_cannot_select_lightweight_checks() -> None:
    with pytest.raises(ValueError, match='duplicate'):
        ci_policy.version_updates(_metadata('rich>=13', 'rich<20'), _metadata('rich>=14'))


def test_unresolved_optional_groups_cannot_select_lightweight_checks() -> None:
    before = {'project': {}, 'dependency-groups': {'eval': ['rich>=13']}}
    after = {'project': {}, 'dependency-groups': {'eval': ['rich>=14']}}
    assert ci_policy.version_updates(before, after) is None


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ['git', '-C', str(root), '-c', 'user.name=CI policy test', '-c', 'user.email=ci@example.invalid',
         '-c', 'commit.gpgsign=false', '-c', f'core.hooksPath={root / "no-hooks"}', *args],
        check=True, capture_output=True, text=True, encoding='utf-8', timeout=30,
    ).stdout.strip()


@pytest.fixture
def pr_checkout(tmp_path):
    """Make the tested merge, with unrelated main work absent from the PR diff."""
    def create(*, dependency='rich', extra_file=None):
        source = tmp_path / 'source'
        source.mkdir()
        _git(source, 'init', '-b', 'main')
        metadata = source / 'pyproject.toml'
        metadata.write_text(f'[project]\nname = "example"\ndependencies = ["{dependency}>=1"]\n', encoding='utf-8')
        _git(source, 'add', '.')
        _git(source, 'commit', '-m', 'Initial metadata')
        _git(source, 'checkout', '-b', 'dependency-update')
        metadata.write_text(metadata.read_text(encoding='utf-8').replace('>=1', '>=2'), encoding='utf-8')
        if extra_file:
            path = source / extra_file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('changed\n', encoding='utf-8')
        _git(source, 'add', '.')
        _git(source, 'commit', '-m', 'Update dependency')
        head = _git(source, 'rev-parse', 'HEAD')
        _git(source, 'checkout', 'main')
        (source / 'README.md').write_text('Unrelated main work\n', encoding='utf-8')
        _git(source, 'add', '.')
        _git(source, 'commit', '-m', 'Main advances')
        base = _git(source, 'rev-parse', 'HEAD')
        _git(source, 'merge', '--no-ff', 'dependency-update', '-m', 'Tested PR merge')
        checkout = tmp_path / 'checkout'
        _git(tmp_path, 'clone', '--depth=2', source.as_uri(), str(checkout))
        assert _git(checkout, 'rev-parse', '--is-shallow-repository') == 'true'
        event = {
            'repository': {'id': 123},
            'pull_request': {
                'user': {'login': 'dependabot[bot]', 'type': 'Bot'},
                'base': {'sha': base, 'repo': {'id': 123}},
                'head': {'sha': head, 'repo': {'id': 123}},
            },
        }
        return checkout, event
    return create


def test_depth_two_merge_and_cli_select_light_coverage(pr_checkout, tmp_path) -> None:
    root, event = pr_checkout()
    assert ci_policy.select_coverage('pull_request', event, root)[0] == 'light'
    # Exercise the script and GitHub output protocol, not just the classifier.
    script = root / 'scripts' / 'ci_policy.py'
    script.parent.mkdir()
    shutil.copyfile(ROOT / 'scripts' / 'ci_policy.py', script)
    event_path, output_path = tmp_path / 'event.json', tmp_path / 'output.txt'
    event_path.write_text(json.dumps(event), encoding='utf-8')
    result = subprocess.run(
        [sys.executable, str(script), 'plan'], capture_output=True, text=True, timeout=30,
        env={**os.environ, 'GITHUB_EVENT_NAME': 'pull_request', 'GITHUB_EVENT_PATH': str(event_path),
             'GITHUB_OUTPUT': str(output_path)},
    )
    assert result.returncode == 0, result.stderr
    assert output_path.read_text(encoding='utf-8') == 'coverage=light\n'


@pytest.mark.parametrize('dependency', [
    'onnxruntime', 'numpy', 'tokenizers', 'fastembed', 'cryptography', 'keyring',
    'pywin32', 'tzdata', 'mcp', 'pypdfium2', 'lxml', 'markdown-it-py', 'ruff', 'unknown-package',
])
def test_native_qualified_and_unknown_updates_keep_full_ci(pr_checkout, dependency) -> None:
    root, event = pr_checkout(dependency=dependency)
    assert ci_policy.select_coverage('pull_request', event, root)[0] == 'full'


@pytest.mark.parametrize('path', ['core/Cargo.lock', '.github/workflows/tests.yml', 'src/example.py'])
def test_mixed_changes_keep_full_ci(pr_checkout, path) -> None:
    root, event = pr_checkout(extra_file=path)
    assert ci_policy.select_coverage('pull_request', event, root)[0] == 'full'


def test_identity_and_event_boundaries_cannot_silently_skip_verification(pr_checkout) -> None:
    root, event = pr_checkout()
    for event_name in ('push', 'schedule', 'workflow_dispatch', 'pull_request_target'):
        assert ci_policy.select_coverage(event_name, event, root)[0] == 'full'
    variants = []
    for section, key, value in (
        ('user', 'login', 'maintainer'), ('user', 'type', 'User'),
        ('head', 'sha', '0' * 40), ('base', 'sha', '--invalid'),
        ('head', 'repo', {'id': 456}),
    ):
        variant = copy.deepcopy(event)
        variant['pull_request'][section][key] = value
        variants.append(variant)
    variants.extend([{}, {'pull_request': None}])
    for variant in variants:
        assert ci_policy.select_coverage('pull_request', variant, root)[0] == 'full'
    # Even a valid event is insufficient if checkout is the PR head, not merge.
    _git(root, 'checkout', '--detach', event['pull_request']['head']['sha'])
    assert ci_policy.select_coverage('pull_request', event, root)[0] == 'full'


def _needs(coverage: str) -> dict:
    return {
        'preflight': {'result': 'success', 'outputs': {'coverage': coverage}},
        **{name: {'result': 'skipped' if coverage == 'light' else 'success'} for name in ci_policy.FULL_JOBS},
    }


@pytest.mark.parametrize('coverage', ['light', 'full'])
def test_gate_accepts_only_the_complete_selected_verdict(coverage) -> None:
    needs = _needs(coverage)
    assert ci_policy.gate_errors(needs) == []
    for name in needs:
        for result in ('success', 'skipped', 'failure', 'cancelled', 'unknown', None):
            if result == needs[name]['result']:
                continue
            damaged = copy.deepcopy(needs)
            damaged[name]['result'] = result
            assert ci_policy.gate_errors(damaged), (coverage, name, result)
        assert ci_policy.gate_errors({key: value for key, value in needs.items() if key != name})
    assert ci_policy.gate_errors({**needs, 'unexpected': {'result': 'success'}})


@pytest.mark.parametrize('coverage', [None, '', 'unknown', 'FULL'])
def test_a_missing_or_unknown_plan_never_passes(coverage) -> None:
    assert ci_policy.gate_errors(_needs(coverage))


def test_gate_cli_needs_only_the_standard_library() -> None:
    for needs, expected in ((_needs('light'), 0), (_needs('full'), 0), ({}, 1)):
        result = subprocess.run(
            [sys.executable, '-S', str(ROOT / 'scripts' / 'ci_policy.py'), 'gate'],
            env={**os.environ, 'CI_NEEDS': json.dumps(needs)}, capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == expected, result.stdout + result.stderr


def test_preflight_and_resolution_use_the_project_requirements() -> None:
    metadata = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    groups = metadata['dependency-groups']
    declared = metadata['project']['dependencies'] + groups['runtime'] + groups['dev']
    tools = ci_policy.requirements(ROOT, tooling=True)
    assert {Requirement(raw).name for raw in tools} == ci_policy.PREFLIGHT_TOOLS
    assert all(raw in declared for raw in tools)
    resolved = ci_policy.requirements(ROOT)
    assert all(raw in resolved for raw in declared if Requirement(raw).name != 'daecore-core')
    assert not any(Requirement(raw).name == 'daecore-core' for raw in resolved)
    assert not any(Requirement(raw).name in ('scipy', 'scikit-learn') for raw in resolved)


def test_resolution_includes_core_metadata_but_refuses_dynamic_dependencies(tmp_path) -> None:
    (tmp_path / 'pyproject.toml').write_text(
        '[project]\ndependencies = []\n[dependency-groups]\nruntime = ["daecore-core==1"]\ndev = []\n',
        encoding='utf-8',
    )
    (tmp_path / 'core').mkdir()
    core = tmp_path / 'core' / 'pyproject.toml'
    core.write_text('[project]\ndependencies = ["packaging>=24"]\n', encoding='utf-8')
    assert ci_policy.requirements(tmp_path) == ['packaging>=24']
    core.write_text('[project]\ndynamic = ["dependencies"]\n', encoding='utf-8')
    with pytest.raises(ValueError, match='require a build'):
        ci_policy.requirements(tmp_path)
