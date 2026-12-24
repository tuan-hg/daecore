"""Select each run's coverage tier and compiled core, and enforce the matching CI verdict."""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL_JOBS = frozenset({'core-build', 'native-build', 'filesystem', 'relay', 'suite', 'release-checks', 'install-script'})
# The app always uses its pinned wheels when hashes are available.
LOCKED_CORE_JOB = 'locked-core'
COMPATIBILITY_JOB = 'core-compatibility'
CORES = {'pin-only': 'built', 'locked': 'locked', 'changed': 'locked'}
# Everything else needs runtime/platform evidence before merge, including the
# qualified MCP and document-parser pins. New dependencies default to full CI.
ROUTINE_PACKAGES = frozenset({
    'packaging', 'anyio', 'starlette', 'httpx2', 'huggingface-hub',
    'rich', 'tomlkit', 'questionary', 'prompt-toolkit',
    'pytest', 'pytest-xdist', 'hypothesis',
})
PREFLIGHT_TOOLS = frozenset({'packaging', 'pytest', 'hatchling', 'ruff', 'uv', 'pyyaml'})
# Hatchling builds the platform wheel in the release tool environment.
# Use that environment's packaging pin, which can differ from the test runner's.
RELAY_BUILD_TOOLS = ('hatchling', 'pathspec', 'pluggy', 'tomlkit', 'trove-classifiers')
# Preflight and local checks share these tests. They must work without the compiled core.
PREFLIGHT_TESTS = (
    'tests/packaging/test_ci_policy.py',
    'tests/packaging/test_ci_workflow_policy.py',
    'tests/packaging/test_native_workflows.py',
    'tests/packaging/test_nightly_workflow.py',
    'tests/packaging/test_publish_workflows.py',
    'tests/packaging/test_release_run.py',
    'tests/packaging/test_release_custody.py',
    'tests/packaging/test_build_release.py',
    'tests/packaging/test_later_release_contract.py',
    'tests/packaging/test_release_archive_safety.py',
    'tests/packaging/test_archive_limits.py',
    'tests/packaging/test_core_release.py',
    'tests/packaging/test_runtime_lock.py',
    'tests/packaging/test_model_transfer_dependencies.py',
    'tests/packaging/test_pyproject_dependencies.py::test_mcp_qualifies_one_exact_runtime_release',
    'tests/packaging/test_pyproject_dependencies.py::test_direct_runtime_imports_are_declared_directly',
    'tests/packaging/test_pyproject_dependencies.py::test_cpu_onnx_runtime_matches_the_execution_profile_contract',
    'tests/packaging/test_pyproject_dependencies.py::test_rich_is_declared_as_base_runtime_dependency',
    'tests/packaging/test_pyproject_dependencies.py::test_compiled_core_is_one_pinned_runtime_dependency',
    'tests/packaging/test_pyproject_dependencies.py::test_uv_is_declared_as_base_runtime_dependency',
    'tests/packaging/test_pyproject_dependencies.py::test_retired_optional_runtime_surfaces_are_absent',
)


def _name(requirement: str) -> str:
    """Read a declared name before packaging itself has been installed."""
    match = re.match(r'\s*([A-Za-z0-9][A-Za-z0-9._-]*)', requirement)
    if match is None:
        raise ValueError('missing dependency name')
    return re.sub(r'[-_.]+', '-', match[1]).lower()


def requirements(root: Path, *, tooling: bool = False) -> list[str]:
    metadata = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))
    groups = metadata['dependency-groups']
    declared = [*metadata['project']['dependencies'], *groups['runtime'], *groups['dev']]
    if tooling:
        selected = [raw for raw in declared if _name(raw) in PREFLIGHT_TOOLS]
        if {_name(raw) for raw in selected} != PREFLIGHT_TOOLS:
            raise ValueError('a preflight tool has no declared requirement')
        return selected
    # Full CI checks the app pin and the source build independently.
    # Include any third-party dependencies the source declares.
    core = tomllib.loads((root / 'core' / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    if 'dependencies' in core.get('dynamic', []):
        raise ValueError('core dependencies require a build to resolve')
    return [raw for raw in declared if _name(raw) != 'daecore-core'] + core.get('dependencies', [])


def _dependency_groups(document: dict) -> dict:
    from packaging.requirements import Requirement

    groups = {'dependencies': document['project'].pop('dependencies', [])}
    groups.update({f'group:{name}': values for name, values in document.pop('dependency-groups', {}).items()})
    parsed = {}
    for group, declarations in groups.items():
        entries = {}
        for raw in declarations:
            requirement = Requirement(raw)
            name = _name(requirement.name)
            if name in entries:
                raise ValueError('ambiguous duplicate dependency')
            entries[name] = requirement
        parsed[group] = entries
    return parsed


def version_updates(before: dict, after: dict) -> set[str] | None:
    """Return changed versions only; other metadata or requirement edits fail closed."""
    before, after = copy.deepcopy(before), copy.deepcopy(after)
    old, new = _dependency_groups(before), _dependency_groups(after)
    if before != after or old.keys() != new.keys():
        return None
    changed = set()
    for group, previous in old.items():
        updates = _group_updates(group, previous, new[group])
        if updates is None:
            return None
        changed.update(updates)
    return changed


def _group_updates(group, previous, current):
    if previous.keys() != current.keys():
        return None
    changed = set()
    for name, left in previous.items():
        right = current[name]
        if (left.extras, left.marker, left.url) != (right.extras, right.marker, right.url):
            return None
        if left.specifier == right.specifier:
            continue
        # The lightweight resolver cannot prove changes hidden by other groups or markers.
        if group not in ('dependencies', 'group:runtime', 'group:dev') or right.marker is not None:
            return None
        changed.add(name)
    return changed


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ['git', '-C', str(root), *args], check=True, capture_output=True,
        text=True, encoding='utf-8', timeout=30,
    ).stdout


def select_coverage(event_name: str, event: dict, root: Path) -> tuple[str, str]:
    if event_name != 'pull_request':
        return 'full', 'Only routine Dependabot pull requests use lightweight checks.'
    try:
        return _pull_request_coverage(event, root)
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError):
        return 'full', 'The pull request change could not be verified.'


def _same_repository(pr, repository):
    if not isinstance(repository, int) or repository <= 0:
        return False
    return all(pr[side]['repo']['id'] == repository for side in ('base', 'head'))


def _pull_request_coverage(event, root):
    pr = event['pull_request']
    if pr['user']['login'] != 'dependabot[bot]' or pr['user']['type'] != 'Bot':
        return 'full', 'The pull request author is not Dependabot.'
    repository = event['repository']['id']
    if not _same_repository(pr, repository):
        return 'full', 'The pull request is not from this repository.'
    base, head = pr['base']['sha'], pr['head']['sha']
    if not all(re.fullmatch(r'[0-9a-f]{40}', sha) for sha in (base, head)):
        return 'full', 'The pull request commit identities are unavailable.'
    # Compare the tested merge with its base to exclude unrelated changes.
    if _git(root, 'show', '-s', '--format=%P', 'HEAD').split() != [base, head]:
        return 'full', 'The checkout is not the expected pull request merge.'
    if _git(root, 'diff', '--name-only', '-z', base, 'HEAD', '--').split('\0') != ['pyproject.toml', '']:
        return 'full', 'The change includes files other than Python dependency metadata.'
    return _metadata_coverage(root, base)


def _metadata_coverage(root, base):
    before = tomllib.loads(_git(root, 'show', f'{base}:pyproject.toml'))
    after = tomllib.loads(_git(root, 'show', 'HEAD:pyproject.toml'))
    changed = version_updates(before, after)
    if changed and changed <= ROUTINE_PACKAGES:
        return 'light', 'Only version constraints for routine Python packages changed.'
    return 'full', 'The dependency or metadata changes require full verification.'


def select_core(root: Path) -> tuple[str, str]:
    """Return the app's Core selection and the checkout's relation to that pin."""
    import lock_runtime

    state, _ = lock_runtime.core_state(root)
    return CORES[state], state


def gate_errors(needs: dict, *, ref: str) -> list[str]:
    """A skipped job passes only when the selected tier or core deliberately excludes it."""
    optional = {LOCKED_CORE_JOB, COMPATIBILITY_JOB, 'release-profile'}
    if not isinstance(needs, dict) or set(needs) != FULL_JOBS | {'preflight'} | optional:
        return ['The gate did not receive every verification job.']
    preflight = needs['preflight']
    if not isinstance(preflight, dict) or preflight.get('result') != 'success':
        return ['Preflight checks did not succeed.']
    outputs = preflight.get('outputs', {})
    coverage = outputs.get('coverage') if isinstance(outputs, dict) else None
    if coverage not in ('light', 'full'):
        return ['Preflight did not select a recognized coverage tier.']
    core = outputs.get('core')
    if core not in ('built', 'locked'):
        return ['Preflight did not say which core the jobs install.']
    state = outputs.get('core_state')
    if not isinstance(state, str) or CORES.get(state) != core:
        return ['Preflight did not select the expected Core for the app.']
    expected = _expected_jobs(coverage, core, state, ref)
    return [
        f'{name} must report {result} for {coverage} coverage with the {core} core.'
        for name, result in sorted(expected.items())
        if not isinstance(needs[name], dict) or needs[name].get('result') != result
    ]


def _expected_jobs(coverage, core, state, ref):
    expected = dict.fromkeys(FULL_JOBS, 'skipped' if coverage == 'light' else 'success')
    expected[COMPATIBILITY_JOB] = 'success' if coverage == 'full' and state == 'changed' else 'skipped'
    expected[LOCKED_CORE_JOB] = 'success' if coverage == 'full' and core == 'locked' else 'skipped'
    expected['release-profile'] = expected[LOCKED_CORE_JOB] if ref == 'refs/heads/main' else 'skipped'
    return expected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('tooling', 'requirements', 'relay-tools', 'preflight-tests',
                                            'plan', 'core', 'gate'))
    args = parser.parse_args()
    if args.command in ('tooling', 'requirements'):
        print('\n'.join(requirements(ROOT, tooling=args.command == 'tooling')))
    elif args.command == 'relay-tools':
        import lock_runtime
        dev = (ROOT / '.github/ci-dev.lock').read_text(encoding='utf-8')
        print(lock_runtime.locked_subset(dev, RELAY_BUILD_TOOLS, 'CI development'), end='')
    elif args.command == 'preflight-tests':
        print('\n'.join(PREFLIGHT_TESTS))
    elif args.command == 'plan':
        event = json.loads(Path(os.environ['GITHUB_EVENT_PATH']).read_text(encoding='utf-8'))
        coverage, reason = select_coverage(os.environ['GITHUB_EVENT_NAME'], event, ROOT)
        with Path(os.environ['GITHUB_OUTPUT']).open('a', encoding='utf-8') as output:
            output.write(f'coverage={coverage}\n')
        print(f'{coverage}: {reason}')
    elif args.command == 'core':
        _report_core()
    else:
        return _gate()
    return 0


def _report_core():
    core, state = select_core(ROOT)
    with Path(os.environ['GITHUB_OUTPUT']).open('a', encoding='utf-8') as output:
        output.write(f'core={core}\ncore_state={state}\n')
    print(f'App Core: {core}')
    if state == 'changed':
        print('Core source differs from the app pin. Full CI tests the source build separately.')
    elif state == 'pin-only':
        print('::notice title=This commit cannot be released as Daecore::'
              'core.lock has no wheel hashes. Only the source build can be tested.')


def _gate():
    errors = gate_errors(json.loads(os.environ['CI_NEEDS']), ref=os.environ['GITHUB_REF'])
    for error in errors:
        print(f'::error::{error}')
    if errors:
        return 1
    print('All checks required by the selected coverage tier succeeded.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
