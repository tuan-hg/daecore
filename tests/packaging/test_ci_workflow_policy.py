"""Structural guarantees about the verification and publish workflows.

Remote execution is not always available, and it is never available while
authoring a change. These tests hold the properties that can be decided from
the workflow files alone: the ones whose absence historically converted a real
failure into a green run, and the shape of the tiers the project pays for.

The tiers are deliberate. Every push proves lint, the structural contracts,
the smoke gate, the whole suite on Windows, and the attested wheel on every
supported platform and Python, through the same file a release candidate
calls; the compiled core is rebuilt only when its inputs change.

What these tests cannot do is prove the workflows run. A structurally valid
workflow that fails on a hosted runner is still a failure, and nothing here
should be read as evidence that any platform passed.
"""
from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

import check_launcher
import ci_policy
import install_ci_tests
import lock_runtime
import pytest
import relay_matrix
import release_run
import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO / '.github' / 'workflows'
TEST_WORKFLOW = WORKFLOWS / 'tests.yml'
PUBLISH_WORKFLOW = WORKFLOWS / 'publish.yml'
CORE_PUBLISH_WORKFLOW = WORKFLOWS / 'core-publish.yml'
CORE_BUILD_WORKFLOW = WORKFLOWS / 'core-build.yml'
RELAY_BUILD_WORKFLOW = WORKFLOWS / 'relay-build.yml'
RELAY_WORKFLOW = WORKFLOWS / 'relay.yml'
RELEASE_CHECKS_WORKFLOW = WORKFLOWS / 'release-checks.yml'
RELEASE_PROFILE_WORKFLOW = WORKFLOWS / 'release-profile.yml'
DEPENDABOT = REPO / '.github' / 'dependabot.yml'
PYTEST_CLASS_PATTERNS = tomllib.loads((REPO / 'pyproject.toml').read_text(encoding='utf-8'))[
    'tool'
]['pytest']['ini_options']['python_classes']

# The Pythons the source dependency set must resolve on. The runtime always runs
# on the release's locked Python, and onnxruntime publishes no wheel past 3.14.
SUPPORTED_PYTHONS = {'3.12', '3.13', '3.14'}
# Every Python a launcher may run on: its wheel is pure Python and declares no
# upper limit, so the newest release is tested as well.
LAUNCHER_PYTHONS = SUPPORTED_PYTHONS | {'3.15'}
# The newest Python every dependency publishes wheels for (operator ruling, 2026-11-03).
DEFAULT_PYTHON = '3.14'
ALL_PLATFORMS = ['ubuntu-latest', 'windows-latest', 'macos-latest']
# What every push builds and tests (operator ruling, 2026-10-28).
TESTED_PLATFORMS = ALL_PLATFORMS
# Where every push runs the whole suite: a system joins once that suite has
# passed twice in a row on a hosted runner.
SUITE_PLATFORMS = ['windows-latest', 'ubuntu-latest', 'macos-latest']
PUBLISHING_ENVIRONMENTS = {'testpypi', 'pypi', 'core-testpypi', 'core-pypi'}

# A 40-character hex commit SHA. A tag is mutable, so a tag-pinned action can
# change what executes inside a job that holds publishing credentials without
# any change to this repository. Matched against the parsed value, which the
# YAML loader has already stripped of the readability comment beside it.
_SHA_PIN = re.compile(r'^[^@]+@[0-9a-f]{40}$')


def _load(path: Path) -> dict:
    # `on:` is the YAML 1.1 boolean `True`, so the parsed mapping keys it under
    # `True` rather than the string. Normalizing here keeps every assertion
    # below written in terms of what the file says.
    document = yaml.safe_load(path.read_text(encoding='utf-8'))
    if True in document:
        document['on'] = document.pop(True)
    return document


@pytest.fixture(scope='module')
def test_workflow() -> dict:
    return _load(TEST_WORKFLOW)


@pytest.fixture(scope='module')
def publish_workflow() -> dict:
    return _load(PUBLISH_WORKFLOW)


@pytest.fixture(scope='module')
def core_publish_workflow() -> dict:
    return _load(CORE_PUBLISH_WORKFLOW)


@pytest.fixture(scope='module')
def core_build_workflow() -> dict:
    return _load(CORE_BUILD_WORKFLOW)


@pytest.fixture(scope='module')
def release_checks_workflow() -> dict:
    return _load(RELEASE_CHECKS_WORKFLOW)


@pytest.fixture(scope='module')
def all_workflows():
    return [(_load(path), path.stem) for path in sorted(WORKFLOWS.glob('*.yml'))]


def _steps(workflow: dict):
    for job_name, job in workflow.get('jobs', {}).items():
        for step in job.get('steps', []) or []:
            yield job_name, step


def _runs(workflow: dict, job_name: str) -> str:
    return ' '.join(str(step.get('run', '')) for job, step in _steps(workflow) if job == job_name)


def _index(steps: list[dict], **match) -> int:
    (key, needle), = match.items()
    return next(index for index, step in enumerate(steps) if needle in str(step.get(key, '')))


# --- Properties every workflow file must hold ------------------------------

def test_no_step_converts_a_product_failure_into_success(all_workflows) -> None:
    """`|| true` and `continue-on-error` make a red run green.

    Bounded retry for an identified external download is permitted by the CI
    contract; blanket suppression is not, and the two are distinguishable only
    by reading the workflow.
    """
    offenders = []
    for workflow, label in all_workflows:
        for job_name, job in workflow.get('jobs', {}).items():
            if job.get('continue-on-error'):
                offenders.append(f'{label}:{job_name} sets continue-on-error')
        for job_name, step in _steps(workflow):
            if step.get('continue-on-error'):
                offenders.append(f'{label}:{job_name}:{step.get("name", "?")} sets continue-on-error')
            if '|| true' in str(step.get('run', '')):
                offenders.append(f'{label}:{job_name}:{step.get("name", "?")} uses "|| true"')
    assert not offenders, offenders


def test_every_action_is_pinned_to_a_commit(all_workflows) -> None:
    unpinned = [
        f'{label}:{job_name}: {step["uses"]}'
        for workflow, label in all_workflows
        for job_name, step in _steps(workflow)
        if 'uses' in step and not _SHA_PIN.match(str(step['uses']).strip())
    ]
    for workflow, label in all_workflows:
        for name, job in workflow.get('jobs', {}).items():
            if 'uses' not in job:
                continue
            target = str(job['uses'])
            if target.startswith('./.github/workflows/'):
                assert (WORKFLOWS / target.removeprefix('./.github/workflows/')).is_file()
            elif not _SHA_PIN.match(target):
                unpinned.append(f'{label}:{name}: {target}')
    assert not unpinned, unpinned


def test_every_workflow_limits_publishing_authority_to_a_release(all_workflows):
    """Only a release-event job in a named publishing environment may upload."""
    seen = set()
    for workflow, label in all_workflows:
        assert workflow.get('permissions') == {'contents': 'read'}, label
        for name, job in workflow.get('jobs', {}).items():
            publishes = any('pypi-publish' in str(step.get('uses', '')) for step in job.get('steps', []) or [])
            privileged = bool(job.get('environment')) or any(
                value == 'write' for value in job.get('permissions', {}).values()
            )
            if not (publishes or privileged):
                continue
            assert publishes and privileged, (label, name)
            # A final release also reads its rehearsal's run and artifacts; nothing else may be granted.
            assert job['permissions'] in ({'contents': 'read', 'id-token': 'write'},
                                          {'contents': 'read', 'actions': 'read', 'id-token': 'write'}), (label, name)
            assert set(workflow['on']) == {'release'}, (label, name)
            assert 'github.event.action' in job['if'], (label, name)
            environment = job['environment']['name']
            assert environment in PUBLISHING_ENVIRONMENTS, (label, name, environment)
            seen.add(environment)
    assert seen == PUBLISHING_ENVIRONMENTS


def test_every_job_bounds_its_own_runtime() -> None:
    """A hung job must time out rather than occupy a runner until the cap."""
    paths = tuple(WORKFLOWS.glob('*.yml'))
    for path in paths:
        for name, job in _load(path)['jobs'].items():
            if 'uses' in job:
                target = job['uses'].removeprefix('./.github/workflows/')
                assert WORKFLOWS / target in paths, f'{path.name}:{name} calls an unchecked workflow'
            else:
                assert job.get('timeout-minutes', 0) > 0, f'{path.name}:{name} has no runtime bound'


def test_artifacts_are_built_only_by_the_canonical_builder(test_workflow, publish_workflow) -> None:
    """`python -m build` anywhere would produce bytes custody never saw."""
    offenders = []
    for workflow, label in ((test_workflow, 'test'), (publish_workflow, 'publish')):
        for job_name, step in _steps(workflow):
            if re.search(r'python\s+-m\s+build\b', str(step.get('run', ''))):
                offenders.append(f'{label}:{job_name}')
    assert not offenders, offenders


def test_release_reuses_the_passing_push_artifacts(publish_workflow) -> None:
    """An unpinned builder on a push would first meet the release's pinned one on release day."""
    install = 'python -m pip install --require-hashes -r .github/release-tools.lock'
    steps = publish_workflow['jobs']['package']['steps']
    assert [step['run'] for step in steps if 'pip install' in step.get('run', '')] == [install]
    download = _index(steps, uses='download-artifact')
    assert steps[download]['with']['name'] == 'release-custody'
    assert steps[download]['with']['run-id'] == '${{ needs.gate.outputs.run-id }}'
    assert download < _index(steps, run='--release-tag') <= _index(steps, run='--verify-manifest')
    assert _index(steps, run='--verify-manifest') < _index(steps, uses='upload-artifact')


def test_verification_artifacts_expire_after_the_job_handoff(test_workflow, core_build_workflow):
    assert test_workflow['jobs']['core-build']['with']['artifact-retention-days'] == 1
    uploads = [step for _, step in _steps(test_workflow)
               if 'actions/upload-artifact@' in step.get('uses', '')]
    assert uploads and all(step['with']['retention-days'] == 1 for step in uploads)
    option = core_build_workflow['on']['workflow_call']['inputs']['artifact-retention-days']
    assert option['type'] == 'number' and option['default'] == 0
    core_uploads = [step for _, step in _steps(core_build_workflow)
                      if 'actions/upload-artifact@' in step.get('uses', '')]
    assert core_uploads and all(step['with']['retention-days'] == '${{ inputs.artifact-retention-days || 0 }}'
                                  for step in core_uploads)


def test_pytest_jobs_upload_their_own_reports_on_failure(test_workflow):
    for name, artifact, reports in (
        ('preflight', 'pytest-preflight', ('preflight',)),
        ('core-compatibility', 'pytest-core-${{ matrix.os }}', ('core',)),
        ('suite', 'pytest-suite-${{ matrix.os }}-${{ matrix.part }}', ()),
    ):
        steps = test_workflow['jobs'][name]['steps']
        upload = steps[-1]
        assert upload['if'] == 'failure()' and 'actions/upload-artifact@' in upload['uses']
        assert upload['with']['name'] == artifact
        assert upload['with']['path'] == '${{ runner.temp }}/pytest-reports/'
        body = _runs(test_workflow, name)
        for report in reports:
            assert f'ci_pytest.py "$RUNNER_TEMP/pytest-reports/{report}"' in body
        if name == 'suite':
            assert '--report-dir "$RUNNER_TEMP/pytest-reports"' in body


@pytest.mark.parametrize(('core', 'core_install'), [
    ('built', ['--find-links', 'core-wheels', 'daecore-core']),
    ('locked', ['--find-links', 'locked-core', '--require-hashes', '-r', 'src/daecore/_release/core.lock']),
])
def test_full_test_jobs_install_hash_locked_packages_and_the_selected_core(monkeypatch, core, core_install):
    calls = []

    def capture(command, *, check):
        assert check and command[:5] == ['uv', 'pip', 'install', '--python', sys.executable]
        calls.append(command[5:])

    monkeypatch.setattr(install_ci_tests.subprocess, 'run', capture)
    install_ci_tests.main(['--core', core])
    runtime = ['--group', 'runtime'] if core == 'locked' else lock_runtime.source_runtime_group()
    assert calls == [
        ['--no-cache', '--no-index', *core_install],
        ['--require-hashes', '-r', 'src/daecore/_release/runtime.lock', '-r', '.github/ci-dev.lock'],
        ['--no-deps', '--build-constraint', '.github/ci-dev.lock', '-e', '.'],
        ['--no-cache', '--no-index', *runtime, '--group', 'dev'],
    ]


@pytest.mark.parametrize('arguments', [[], ['--core', ''], ['--core', 'changed'], ['--core', 'pin-only']])
def test_the_test_install_refuses_a_core_it_was_not_told(monkeypatch, arguments) -> None:
    """The caller names the core. A missing or unknown name installs nothing; no folder is probed."""
    monkeypatch.setattr(install_ci_tests.subprocess, 'run', lambda *args, **kwargs: pytest.fail('installed'))
    with pytest.raises(SystemExit):
        install_ci_tests.main(arguments)


def test_test_jobs_install_the_core_that_preflight_selected(test_workflow) -> None:
    """With the released core, the tests run what a release of the commit would ship.

    The suite downloads exactly one core: the wheels core.lock names when
    preflight selected them, and this run's own build otherwise.
    """
    selected = 'needs.preflight.outputs.core'
    built = 'core-${{ matrix.os }}'
    assert test_workflow['jobs']['preflight']['outputs']['core'] == '${{ steps.policy.outputs.core }}'
    steps = test_workflow['jobs']['suite']['steps']
    downloads = {step['with']['name']: step for step in steps if 'download-artifact' in str(step.get('uses', ''))}
    assert set(downloads) == {'locked-core-wheels', built}
    assert downloads['locked-core-wheels']['if'] == f"{selected} == 'locked'"
    assert downloads['locked-core-wheels']['with']['path'] == 'locked-core'
    assert downloads[built]['if'] == f"{selected} != 'locked'"
    assert downloads[built]['with']['path'] == 'core-wheels'
    install = steps[_index(steps, run='scripts/install_ci_tests.py')]
    assert 'python scripts/install_ci_tests.py --core "$CORE"' in install['run']
    assert install['env']['CORE'] == '${{ ' + selected + ' }}'
    assert steps[_index(steps, run='scripts/run_full_suite.py')]['env']['CI_TEST_CORE'] == install['env']['CORE']


def test_compatibility_only_uses_this_runs_core_and_exercises_native_consumers(test_workflow):
    job = test_workflow['jobs']['core-compatibility']
    assert job['strategy'] == {'fail-fast': False, 'matrix': {'os': SUITE_PLATFORMS}}
    assert job['runs-on'] == '${{ matrix.os }}'
    steps = job['steps']
    download, = [step for step in steps if 'download-artifact' in step.get('uses', '')]
    assert download['with'] == {'name': 'core-${{ matrix.os }}', 'path': 'core-wheels'}
    assert next(step['with']['python-version'] for step in steps if 'setup-python' in step.get('uses', '')) == DEFAULT_PYTHON
    install = _index(steps, run='python scripts/install_ci_tests.py --core built')
    run = _index(steps, run='scripts/ci_pytest.py')
    assert steps.index(download) < _index(steps, run='bash scripts/create_ci_venv.sh') < install < run
    assert steps[run]['env']['CI_TEST_CORE'] == 'built'
    for test in ('packaging/test_development_environment', 'storage/test_native', 'storage/test_encrypted_open',
                 'storage/test_lexical', 'storage/test_vector_contract'):
        assert f'tests/{test}.py' in steps[run]['run']


def test_every_downloaded_custody_bundle_is_verified_before_use(release_checks_workflow, publish_workflow) -> None:
    for workflow, job_name in (
        (release_checks_workflow, 'installed-wheel'),
        (publish_workflow, 'rehearse'),
        (publish_workflow, 'publish'),
    ):
        steps = workflow['jobs'][job_name]['steps']
        download = next(
            index for index, step in enumerate(steps)
            if 'download-artifact' in str(step.get('uses', '')) and 'release-custody' in str(step.get('with', {}))
            or 'fetch-rehearsal' in str(step.get('run', ''))
        )
        verify = _index(steps, run='--verify-manifest')
        consume = next(
            index for index, step in enumerate(steps)
            if 'pip install' in str(step.get('run', '')) and '"$wheel"' in str(step.get('run', ''))
            or 'pypi-publish' in str(step.get('uses', ''))
        )
        assert download < verify < consume, job_name


def test_console_commands_are_loaded_rather_than_help_probed(release_checks_workflow, monkeypatch) -> None:
    """The MCP server exits non-zero on `--help` by design, so a `--help` probe
    would need its status suppressed and thereby also suppress an ImportError.
    Loading the entry point proves the same import chain with a meaningful
    exit status. The launcher check owns it, with only the wheel and uv installed."""
    steps = release_checks_workflow['jobs']['installed-wheel']['steps']
    launcher = _index(steps, run='python scripts/check_launcher.py')
    assert 'if' not in steps[launcher], 'every Python and system checks the launcher'
    assert _index(steps, run='"$wheel"') < launcher < _index(steps, run='runtime.lock')
    loaded = []

    class Entry:
        def __init__(self, name):
            self.name = name

        def load(self):
            loaded.append(self.name)

    present = [Entry('daecore'), Entry('daecore-mcp'), Entry('unrelated')]
    monkeypatch.setattr(check_launcher.importlib.metadata, 'entry_points', lambda group: present)
    check_launcher._load_commands()
    assert loaded == ['daecore', 'daecore-mcp']
    del present[1]
    with pytest.raises(AssertionError, match='daecore-mcp'):
        check_launcher._load_commands()


def test_installed_document_checks_run_after_the_attested_wheel_install(release_checks_workflow):
    steps = release_checks_workflow['jobs']['installed-wheel']['steps']
    assert _index(steps, run='"$wheel"') < _index(steps, run='scripts/check_document_formats.py')
    artifact = next(step for step in steps if step.get('with', {}).get('path') == 'core-wheels')
    assert artifact['with']['name'] == 'core-${{ matrix.os }}'


@pytest.mark.parametrize('installation', ['absent', 'other-root', 'editable'])
def test_installed_document_check_refuses_a_foreign_source_checkout(tmp_path, installation):
    import os
    import shutil
    import subprocess
    import sys

    copied = tmp_path / 'elsewhere' / 'scripts' / 'check_document_formats.py'
    copied.parent.mkdir(parents=True)
    shutil.copyfile(REPO / 'scripts' / copied.name, copied)
    # These synthetic import/metadata roots isolate the guard from whichever
    # package, if any, is installed in the developer's interpreter.
    source = tmp_path / 'foreign' / 'src'
    package = source / 'daecore'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('', encoding='utf-8')
    installed = source if installation == 'editable' else tmp_path / 'site-packages'
    if installation != 'absent':
        info = installed / 'daecore-0.2.0.dist-info'
        info.mkdir(parents=True)
        (info / 'METADATA').write_text('Metadata-Version: 2.1\nName: daecore\nVersion: 0.2.0\n', encoding='utf-8')
        if installation == 'editable':
            (info / 'direct_url.json').write_text('{"dir_info":{"editable":true}}', encoding='utf-8')
    probe = 'import runpy, sys; sys.path[:0] = sys.argv[1:3]; runpy.run_path(sys.argv[3], run_name="__main__")'
    result = subprocess.run([sys.executable, '-S', '-c', probe, str(source), str(installed), str(copied)],
                            env={**os.environ, 'PYTHONPATH': ''}, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert 'This check requires' in result.stderr and 'Daecore wheel' in result.stderr


# --- The per-push tier -------------------------------------------------------

def test_every_push_tests_every_platform_and_the_whole_suite(test_workflow) -> None:
    """Every push runs the whole suite on each tested system, in shards that
    together leave nothing out.

    Windows and macOS joined Linux on every push by operator ruling on
    2026-10-28, and the whole suite replaced its nightly run by ruling on
    2026-11-04. It ran on Windows alone until Linux and then macOS each passed
    it twice in a row on 2026-12-09; the contracts job, which repeated part of
    it on each system, was removed then.
    """
    assert set(test_workflow['on']) == {'push', 'pull_request', 'schedule', 'workflow_dispatch'}
    assert test_workflow['on']['schedule'] == [{'cron': '0 6 * * 1'}]
    assert not (WORKFLOWS / 'full-suite.yml').exists(), 'the whole suite runs in the per-push workflow'
    jobs = test_workflow['jobs']
    assert set(jobs) == {
        'core-build', 'locked-core', 'preflight', 'suite', 'release-checks', 'install-script',
        'release-profile', 'relay-build', 'relay', 'ci-gate', 'core-compatibility',
    }
    assert jobs['install-script']['strategy']['matrix']['os'] == SUITE_PLATFORMS
    # The README's Windows command eases no execution policy, and it can be
    # pasted into either PowerShell, so CI runs it in both under Restricted.
    assert jobs['install-script']['strategy']['matrix']['include'] == [{'os': 'windows-latest', 'powershell': 'pwsh'}]
    installer = _runs(test_workflow, 'install-script')
    assert '-ExecutionPolicy Restricted -Command $run' in installer and 'ByPass' not in installer
    suite = jobs['suite']
    assert suite['runs-on'] == '${{ matrix.os }}'
    assert suite['strategy']['fail-fast'] is False
    assert suite['strategy']['matrix']['os'] == SUITE_PLATFORMS
    matrix = suite['strategy']['matrix']
    assert set(matrix) == {'os', 'part', 'exclude'}
    run = suite['steps'][_index(suite['steps'], run='run_full_suite.py')]
    assert run['env']['PART'] == '${{ matrix.part }}'
    assert run['env']['SHARDS'] == "${{ matrix.os == 'macos-latest' && '3' || '4' }}"
    for system in SUITE_PLATFORMS:
        parts = [part for part in matrix['part'] if {'os': system, 'part': part} not in matrix['exclude']]
        shards = 3 if system == 'macos-latest' else 4
        assert parts == [*(f'main {shard}' for shard in range(1, shards + 1)), 'perf'], system
    assert 'phases=(--phases perf)' in run['run']
    assert 'phases=(--phases main --shard "${PART#main }/$SHARDS")' in run['run']
    assert '--workers "$WORKERS" "${phases[@]}"' in run['run']
    for name, job in jobs.items():
        if 'uses' in job or name in {'suite', 'install-script', 'core-compatibility'}:
            continue
        assert job['runs-on'] == 'ubuntu-latest', name
        assert 'strategy' not in job, name


def test_ci_proves_the_python_every_installation_runs_on(test_workflow, release_checks_workflow) -> None:
    """Setup installs the Python the release pins, so CI must prove that same Python.

    Every system runs the default on each push, and the whole suite and the
    runtime part of the install checks use it. The rest of the range holds
    only the launcher, which the guides install on any supported Python;
    their fallback for an older one names the default.
    """
    def installed(steps):
        return next(step['with']['python-version'] for step in steps
                    if str(step.get('uses', '')).startswith('actions/setup-python'))

    assert installed(test_workflow['jobs']['suite']['steps']) == DEFAULT_PYTHON
    checks = release_checks_workflow['jobs']['installed-wheel']
    assert installed(checks['steps']) == '${{ matrix.python }}'
    runtime_only = [step for step in checks['steps'] if any(
        mark in str(step.get('run', '')) for mark in ('runtime.lock', 'core/smoke.py', 'check_document_formats.py'))]
    assert len(runtime_only) == 3
    assert all(step['if'] == f"matrix.python == '{DEFAULT_PYTHON}'" for step in runtime_only)
    pinned = (REPO / 'src/daecore/_release/python-version').read_text(encoding='utf-8').strip()
    assert pinned.rpartition('.')[0] == DEFAULT_PYTHON
    for guide in ('README.md', 'docs/quickstart.md', 'install.sh', 'install.ps1'):
        assert f'--python {DEFAULT_PYTHON}' in (REPO / guide).read_text(encoding='utf-8'), guide


def test_source_and_installed_relay_use_the_same_private_python(test_workflow):
    # A shared writable Python can run pytest but the relay must refuse to launch it.
    for workflow, job in ((test_workflow, 'suite'), (_load(RELAY_WORKFLOW), 'verify')):
        steps = workflow['jobs'][job]['steps']
        create = _index(steps, run='bash scripts/create_ci_venv.sh')
        assert steps[create]['run'].strip() == 'bash scripts/create_ci_venv.sh'
        assert 'if' not in steps[create] and create < _index(steps, run='install_ci_tests.py')
    setup = (REPO / 'scripts/create_ci_venv.sh').read_text(encoding='utf-8')
    assert '--require-hashes -r src/daecore/_release/tools.lock' in setup
    assert 'export UV_PYTHON_INSTALL_DIR="$RUNNER_TEMP/relay-python"' in setup
    assert '--managed-python --python "$(cat src/daecore/_release/python-version)"' in setup
    assert 'chmod -R go-w "$UV_PYTHON_INSTALL_DIR"' in setup


def test_suite_keeps_rust_outside_the_changing_test_homes(test_workflow):
    steps = test_workflow['jobs']['suite']['steps']
    suite = steps[_index(steps, run='scripts/run_full_suite.py')]
    for name in ('CARGO_HOME', 'RUSTUP_HOME'):
        assert re.fullmatch(r'\$\{\{ runner\.temp \}\}/[\w-]+', suite['env'][name])
    assert suite['env']['CARGO_HOME'] != suite['env']['RUSTUP_HOME']


def test_full_verification_waits_for_preflight_and_its_required_artifacts(test_workflow) -> None:
    """Cheap failures stop expensive work; independent full-tier jobs still run.

    Preflight owns the coverage decision. After it succeeds, a failed platform
    build must not suppress evidence from the other platforms or packaging.
    """
    allowed = {
        'core-build': {'preflight'},
        'core-compatibility': {'preflight', 'core-build'},
        'locked-core': {'preflight'},
        'suite': {'preflight', 'core-build', 'locked-core'},
        'relay-build': {'preflight'},
        'relay': {'preflight', 'relay-build', 'core-build', 'locked-core'},
        'release-checks': {'preflight', 'relay', 'core-build', 'locked-core'},
        'release-profile': {'relay-build', 'locked-core'},
        'install-script': {'preflight'},
    }
    coupled = {
        name: set([job['needs']] if isinstance(job['needs'], str) else job['needs'])
        for name, job in test_workflow['jobs'].items()
        if job.get('needs') and name != 'ci-gate'
    }
    assert coupled == allowed, coupled
    selected = "!cancelled() && needs.preflight.result == 'success' && needs.preflight.outputs.coverage == 'full'"
    for name in ('core-build', 'suite', 'relay-build', 'install-script'):
        assert test_workflow['jobs'][name]['if'] == '${{ ' + selected + ' }}'
    assert test_workflow['jobs']['relay']['if'] == (
        '${{ ' + selected + " && needs.relay-build.result == 'success' }}")
    # Each condition holds a status function, so the job that gathers the locked
    # core may be skipped without skipping the jobs that name it.
    assert test_workflow['jobs']['release-checks']['if'] == (
        '${{ ' + selected + " && needs.relay.result == 'success' }}")
    assert ' '.join(test_workflow['jobs']['locked-core']['if'].split()) == (
        '${{ ' + selected + " && needs.preflight.outputs.core == 'locked' }}")
    assert ' '.join(test_workflow['jobs']['core-compatibility']['if'].split()) == (
        '${{ ' + selected + " && needs.preflight.outputs.core_state == 'changed' && needs.core-build.result == 'success' }}")


def test_relay_wheels_are_built_from_one_app_archive(test_workflow):
    call = test_workflow['jobs']['relay-build']
    assert call['uses'] == './.github/workflows/relay-build.yml'
    assert 'with' not in call, 'the wheels do not depend on which core the tests use'
    workflow = _load(RELAY_BUILD_WORKFLOW)
    assert call['name'] == workflow['name'] == 'relay build'
    jobs = workflow['jobs']
    assert set(jobs) == {'source', 'wheel', 'candidate'}
    assert jobs['wheel']['needs'] == 'source'
    assert jobs['wheel']['strategy']['matrix']['os'] == SUITE_PLATFORMS
    assert jobs['wheel']['strategy']['fail-fast'] is False
    source = _runs(workflow, 'source')
    assert 'scripts/build_release.py --relay-source "$RUNNER_TEMP/control"' in source
    for job in jobs:
        run = _runs(workflow, job)
        assert 'ci_policy.py relay-tools' in run
        assert '--require-hashes -r .github/release-tools.lock -r "$RUNNER_TEMP/hatchling.lock"' in run
    assert 'cargo deny --locked check advisories licenses sources' in source
    assert jobs['source']['outputs']['digest'] == '${{ steps.source.outputs.digest }}'
    upload, = [s for s in jobs['source']['steps'] if 'actions/upload-artifact' in s.get('uses', '')]
    assert upload['with']['path'] == '${{ runner.temp }}/control'
    assert upload['with']['retention-days'] == 1 and upload['with']['if-no-files-found'] == 'error'
    steps = jobs['wheel']['steps']
    downloads = {s['with']['name'] for s in steps if 'actions/download-artifact' in s.get('uses', '')}
    assert downloads == {upload['with']['name']}
    unpack = _index(steps, run='--unpack-relay')
    assert jobs['wheel']['env']['DIGEST'] == '${{ needs.source.outputs.digest }}'
    package = _index(steps, run='--relay-build')
    for stage in (unpack, package):
        assert '--relay-from "$RUNNER_TEMP/incoming"' in steps[stage]['run']
        assert '--relay-manifest-sha256 "$DIGEST"' in steps[stage]['run']
    assert '--relay-sha256 "$native"' in steps[package]['run']
    compare = _index(steps, run='relay_source.py compare')
    builders = [i for i, s in enumerate(steps) if 'relay_artifact.py' in s.get('run', '')]
    assert {steps[i]['if'] for i in builders} == {"runner.os == 'Linux'", "runner.os != 'Linux'"}
    assert all(unpack < i < compare for i in builders)
    assert all('$RUNNER_TEMP/source/scripts/relay_artifact.py' in steps[i]['run'] for i in builders)
    assert _index(steps, run='relay_build.py check') < compare < package
    assert re.fullmatch(r'quay.io/pypa/manylinux_2_28_x86_64@sha256:[0-9a-f]{64}',
                        jobs['wheel']['env']['RELAY_LINUX_IMAGE'])
    assert '--network=none' in _runs(workflow, 'wheel')
    # Both digests leave as job outputs, apart from the wheel they identify.
    assert steps[package]['id'] == 'package'
    assert 'echo "$target=$sha $native" >> "$GITHUB_OUTPUT"' in steps[package]['run']
    handed = workflow['on']['workflow_call']['outputs']
    assert set(handed) == {'source', 'win32', 'linux', 'darwin', 'linux-image'}
    assert handed['source']['value'] == '${{ jobs.source.outputs.digest }}'
    for key in ('win32', 'linux', 'darwin'):
        assert jobs['wheel']['outputs'][key] == '${{ steps.package.outputs.' + key + ' }}'
        assert handed[key]['value'] == '${{ jobs.wheel.outputs.' + key + ' }}'
    assert jobs['wheel']['outputs']['linux-image'] == '${{ env.RELAY_LINUX_IMAGE }}'
    assert handed['linux-image']['value'] == '${{ jobs.wheel.outputs.linux-image }}'
    assert steps[-1]['with']['name'] == 'relay-build-${{ matrix.os }}'
    assert steps[-1]['with']['path'] == '${{ runner.temp }}/package'
    assert steps[-1]['with']['retention-days'] == 1 and steps[-1]['with']['if-no-files-found'] == 'error'


def test_only_the_installed_verifier_receives_the_untested_bundle():
    """The candidate exists before the relay tests finish, so no release step may take it."""
    job = _load(RELAY_BUILD_WORKFLOW)['jobs']['candidate']
    assert set(job['needs']) == {'source', 'wheel'} and 'if' not in job
    bundle = job['steps'][_index(job['steps'], run='relay_matrix.py candidate')]
    assert bundle['env'] == {
        'DIGEST': '${{ needs.source.outputs.digest }}', 'WINDOWS': '${{ needs.wheel.outputs.win32 }}',
        'LINUX': '${{ needs.wheel.outputs.linux }}', 'MACOS': '${{ needs.wheel.outputs.darwin }}',
    }
    assert '--source-sha256 "$DIGEST"' in bundle['run']
    for key, variable in (('win32', 'WINDOWS'), ('linux', 'LINUX'), ('darwin', 'MACOS')):
        assert f'--{key} "${variable}"' in bundle['run']
    upload = job['steps'][-1]
    assert 'actions/upload-artifact' in upload['uses']
    assert upload['with']['name'] == 'release-candidate'
    assert upload['with']['retention-days'] == 1 and upload['with']['if-no-files-found'] == 'error'
    named = {path.name for path in WORKFLOWS.glob('*.yml') if 'release-candidate' in path.read_text(encoding='utf-8')}
    assert named == {RELAY_BUILD_WORKFLOW.name, RELEASE_PROFILE_WORKFLOW.name}


def test_relay_jobs_install_the_wheels_the_build_reported(test_workflow):
    call = test_workflow['jobs']['relay']
    assert call['uses'] == './.github/workflows/relay.yml'
    reported = ('source', 'win32', 'linux', 'darwin', 'linux-image')
    assert call['with'] == {
        'core': '${{ needs.preflight.outputs.core }}',
        **{key: '${{ needs.relay-build.outputs.' + key + ' }}' for key in reported},
    }
    workflow = _load(RELAY_WORKFLOW)
    assert call['name'] == workflow['name'] == 'relay'
    inputs = workflow['on']['workflow_call']['inputs']
    assert set(inputs) == set(call['with']) and all(value['required'] is True for value in inputs.values())
    jobs = workflow['jobs']
    assert set(jobs) == {'verify', 'assemble'}
    verify = jobs['verify']
    assert 'needs' not in verify
    assert verify['strategy']['matrix']['os'] == SUITE_PLATFORMS
    assert verify['strategy']['fail-fast'] is False
    assert verify['env'] == {'DIGEST': '${{ inputs.source }}', 'RELAY_LINUX_IMAGE': '${{ inputs.linux-image }}'}
    steps = verify['steps']
    downloads = {s['with']['name'] for s in steps if 'actions/download-artifact' in s.get('uses', '')}
    assert downloads == {'relay-build-${{ matrix.os }}', 'locked-core-wheels', 'core-${{ matrix.os }}'}
    assert 'relay_artifact.py' not in _runs(workflow, 'verify'), 'a rebuilt program is not the one that ships'
    check = _index(steps, run='release_run.py app-wheel')
    assert ' '.join(steps[check]['env']['BUILD'].split()) == (
        "${{ matrix.os == 'windows-latest' && inputs.win32 || matrix.os == 'macos-latest' && inputs.darwin "
        "|| inputs.linux }}")
    assert steps[check]['run'].index('[[ "$actual" == "$sha" ]]') < steps[check]['run'].index('RELAY_WHEEL=$wheel')
    tools = _index(steps, run='runtime.lock')
    assert '--only-binary=:all: --require-hashes' in steps[tools]['run']
    assert '-r src/daecore/_release/runtime.lock' in steps[tools]['run']
    assert 'core.lock' not in steps[tools]['run']
    offline = steps[_index(steps, run='scripts/install_ci_tests.py')]
    assert offline['env']['CORE'] == '${{ inputs.core }}'
    assert '--require-hashes --no-index' in offline['run']
    assert '--find-links locked-core -r src/daecore/_release/core.lock -d "$RUNNER_TEMP/tools"' in offline['run']
    assert 'cp core-wheels/*.whl "$RUNNER_TEMP/tools/"' in offline['run']
    floor = _index(steps, run='tests/relay/contract/linux_floor.py')
    assert 'python -m zipfile -e "$RELAY_WHEEL"' in steps[floor]['run'], 'the program comes from the finished wheel'
    assert '--native-relay="$program"' in steps[floor]['run'] and steps[floor]['if'] == "runner.os == 'Linux'"
    run = _index(steps, run='--relay-evidence')
    assert check < tools < floor < run < _index(steps, run='relay_matrix.py record')
    for path in ('test_*.py', 'installed.py', 'portable.py', 'managed.py', 'qualification.py'):
        assert 'tests/relay/contract/' + path in steps[run]['run']
    for option in ('--relay-wheel="$RELAY_WHEEL"', '--relay-wheel-sha256="$WHEEL_SHA"',
                   '--relay-tools="$RUNNER_TEMP/tools"', '--relay-evidence="$RUNNER_TEMP/results.json"'):
        assert option in steps[run]['run']
    assert '--native-relay' not in steps[run]['run']


def test_relay_assembly_requires_independent_receipts_and_the_selected_core():
    jobs = _load(RELAY_WORKFLOW)['jobs']
    verify = jobs['verify']
    record = next(step for step in verify['steps'] if step.get('id') == 'record')
    assert record['env'] == {'CORE': '${{ inputs.core }}', 'RUNNER': '${{ matrix.os }}'}
    for text in ('relay_matrix.py record', '--source-sha256 "$DIGEST"', '--runner "$RUNNER"',
                 '--core "$CORE"', '--cores "$cores"', '--native-sha256 "$NATIVE_SHA"',
                 '--results "$RUNNER_TEMP/results.json"', '>> "$GITHUB_OUTPUT"'):
        assert text in record['run']
    install_upload = verify['steps'][-1]
    assert install_upload['with']['name'] == 'relay-check-${{ matrix.os }}'
    assert install_upload['with']['path'] == '${{ runner.temp }}/package'
    assemble = jobs['assemble']
    assert assemble['needs'] == 'verify' and 'if' not in assemble
    steps = assemble['steps']
    downloads = {step['with'].get('pattern', step['with'].get('name')): step for step in steps
                 if 'actions/download-artifact' in step.get('uses', '')}
    assert set(downloads) == {'relay-source', 'relay-check-*', 'locked-core-wheels', 'core-*-latest'}
    assert not downloads['relay-check-*']['with'].get('merge-multiple')
    assert downloads['core-*-latest']['with']['merge-multiple'] is True
    for key, origin in (('core-*-latest', 'built'), ('locked-core-wheels', 'locked')):
        assert downloads[key]['if'] == f"inputs.core == '{origin}'"
    gate = steps[_index(steps, run='relay_matrix.py assemble')]
    assert gate['env']['DIGEST'] == '${{ inputs.source }}'
    assert gate['env']['CORE'] == '${{ inputs.core }}'
    assert '--core "$CORE" --cores "$RUNNER_TEMP/cores"' in gate['run']
    assert '--source-sha256 "$DIGEST"' in gate['run']
    for key, variable in (('win32', 'WINDOWS'), ('linux', 'LINUX'), ('darwin', 'MACOS')):
        assert verify['outputs'][key] == '${{ steps.record.outputs.' + key + ' }}'
        assert gate['env'][variable] == '${{ needs.verify.outputs.' + key + ' }}'
        assert f'--{key} "${variable}"' in gate['run']
    assert steps[-1]['with']['name'] == 'release-custody'
    assert steps[-1]['with']['path'] == '${{ runner.temp }}/rehearsal'
    assert install_upload['with']['retention-days'] == 1
    assert steps[-1]['with']['retention-days'] == (
        "${{ github.ref == 'refs/heads/main' && inputs.core == 'locked' && 90 || 1 }}")
    assert gate['run'].index('--verify-manifest') > gate['run'].index('relay_matrix.py assemble')
    for upload in (install_upload, steps[-1]):
        assert 'actions/upload-artifact' in upload['uses']
        assert upload['with']['if-no-files-found'] == 'error'


def test_a_single_stable_aggregator_reports_the_verdict(test_workflow) -> None:
    """Branch rules must require a name that does not change with the matrix."""
    gate = test_workflow['jobs']['ci-gate']
    assert gate['if'] == 'always()', (
        'the aggregator must run even when an upstream job fails, or a red run reports no verdict at all'
    )
    others = set(test_workflow['jobs']) - {'ci-gate'}
    assert set(gate['needs']) == others, f'the aggregator does not cover every job: missing {sorted(others - set(gate["needs"]))}'
    assert others == ci_policy.FULL_JOBS | {'preflight', ci_policy.LOCKED_CORE_JOB, 'release-profile',
                                           ci_policy.COMPATIBILITY_JOB}, (
        'the gate would refuse every run, but only on a hosted runner')
    verdict = next(step for step in gate['steps'] if 'ci_policy.py gate' in step.get('run', ''))
    assert verdict['env'] == {'CI_NEEDS': '${{ toJSON(needs) }}'}
    # test_ci_policy.py exercises failures, cancellation, missing results and
    # required versus deliberately skipped jobs through this same owner.


def test_verification_never_requests_write_or_publishing_permission(test_workflow) -> None:
    assert test_workflow['permissions'] == {'contents': 'read'}
    assert not any('environment' in job for job in test_workflow['jobs'].values()), (
        'a verification job must not be able to enter a publishing environment'
    )


def test_preflight_lints_the_source_and_the_workflow_files(test_workflow) -> None:
    """Six runs in August 2026 never started on an invalid workflow file."""
    body = _runs(test_workflow, 'preflight')
    assert 'actionlint' in body and 'ruff check' in body


def test_preflight_scans_every_commit_with_checksum_pinned_tools(test_workflow) -> None:
    """An unpinned scanner could change what passes without any change here,
    and a scan that prints what it finds would publish the secret in the log."""
    steps = test_workflow['jobs']['preflight']['steps']
    install = steps[_index(steps, name='Install gitleaks and actionlint')]
    env = install['env']
    assert re.fullmatch(r'\d+\.\d+\.\d+', str(env['GITLEAKS_VERSION']))
    assert re.fullmatch(r'\d+\.\d+\.\d+', str(env['ACTIONLINT_VERSION']))
    assert re.fullmatch(r'[0-9a-f]{64}', env['GITLEAKS_SHA256'])
    assert re.fullmatch(r'[0-9a-f]{64}', env['ACTIONLINT_SHA256'])
    assert 'sha256sum --check --strict' in install['run']
    body = _runs(test_workflow, 'preflight')
    assert 'actionlint-py' not in body
    scan = steps[_index(steps, run='gitleaks git')]['run']
    # Without a merge diff, git log shows nothing that a merge resolution wrote.
    assert '--redact' in scan and '--diff-merges=first-parent' in scan
    assert _index(steps, name='Install gitleaks and actionlint') < _index(steps, name='The workflow files pass actionlint') < _index(
        steps, run='gitleaks git')


def test_the_secret_scan_exception_covers_only_tokenizer_checksums() -> None:
    """The one configured exception must not turn into a way past the scan."""
    config = tomllib.loads((REPO / '.gitleaks.toml').read_text(encoding='utf-8'))
    assert config['extend'] == {'useDefault': True}
    (allowlist,) = config['allowlists']
    # Matched text, not the line: another finding beside a checksum still counts.
    assert allowlist['targetRules'] == ['generic-api-key'] and allowlist['regexTarget'] == 'match'
    (pattern,) = allowlist['regexes']
    checksum = 'fd0ed01e5ece1180b4ab14645493e7df6b18906717ace3075fafa53b35928b76'
    # The text gitleaks matched in each checksum it reported.
    for match in (f'content_tokenizer_sha256="{checksum}"',
                  f"content_tokenizer_sha256='{checksum}'",
                  f'spec.content_tokenizer_sha256 == "{checksum}"',
                  f'spec.content_tokenizer_sha256, "{checksum}"',
                  f'tokenizer_sha256": "{checksum}"',
                  f"tokenizer.json', '{checksum}'",
                  f"tokenizer_config.json', '{checksum}'"):
        assert re.search(pattern, match), match
    for match in (f'api_key = "{checksum}"',
                  f'tokenizer_api_key = "{checksum}"',
                  f'tokenizer_secret = "{checksum}"',
                  f'content_tokenizer_sha256="{checksum}0"',
                  f'content_tokenizer_sha256="{checksum[:-1]}"'):
        assert not re.search(pattern, match), match


def test_preflight_installs_the_ruff_range_the_project_declares(test_workflow) -> None:
    """A second copy of Ruff's range in the workflow kept linting with an older
    release after the project adopted a newer one."""
    body = _runs(test_workflow, 'preflight')
    assert 'ci_policy.py tooling' in body
    assert '-r "$RUNNER_TEMP/preflight.txt" -c .github/ci-dev.lock' in body
    assert 'ruff>' not in body and 'ruff<' not in body
    # The tooling-output test compares actual requirements with pyproject.toml.


def test_preflight_runs_metadata_checks_and_resolves_only_the_light_tier(test_workflow) -> None:
    preflight = test_workflow['jobs']['preflight']
    assert preflight['outputs'] == {'coverage': '${{ steps.policy.outputs.coverage }}',
                                    'core_state': '${{ steps.policy.outputs.core_state }}',
                                    'core': '${{ steps.policy.outputs.core }}'}
    checkout = next(step for step in preflight['steps'] if step.get('uses', '').startswith('actions/checkout@'))
    # The coverage policy needs the PR merge and both parents; the secret scan
    # needs every commit; the core state needs the core's release tag. A
    # full-history checkout supplies all three.
    assert checkout['with']['fetch-depth'] == 0
    plan = next(step for step in preflight['steps'] if step.get('id') == 'policy')
    assert plan['run'].split('\n') == ['python scripts/ci_policy.py plan', 'python scripts/ci_policy.py core', '']
    assert 'if' not in plan
    constraints = next(step for step in preflight['steps'] if '--confcutdir' in step.get('run', ''))
    assert 'if' not in constraints
    # One list names the checks, for this step and for the local check before a push.
    assert 'ci_policy.py preflight-tests > "$RUNNER_TEMP/preflight-tests.txt"' in constraints['run']
    assert '"@$RUNNER_TEMP/preflight-tests.txt"' in constraints['run']
    # The release-structure modules run here too: a broken release rule shows in the first minute.
    for module in ('test_ci_workflow_policy.py', 'test_release_run.py', 'test_release_custody.py',
                   'test_core_release.py', 'test_runtime_lock.py'):
        assert f'tests/packaging/{module}' in ci_policy.PREFLIGHT_TESTS
    for check in ('test_ci_policy.py', 'test_model_transfer_dependencies.py',
                  'test_cpu_onnx_runtime_matches_the_execution_profile_contract',
                  'test_compiled_core_is_one_pinned_runtime_dependency'):
        assert any(check in test for test in ci_policy.PREFLIGHT_TESTS)
    assert all((REPO / test.partition('::')[0]).is_file() for test in ci_policy.PREFLIGHT_TESTS)
    resolution = next(step for step in preflight['steps'] if 'uv pip compile' in step.get('run', ''))
    assert resolution['if'] == "steps.policy.outputs.coverage == 'light'"
    for argument in ('ci_policy.py requirements', '--only-binary :all:', '--python-version "$python"',
                     '--python-platform x86_64-unknown-linux-gnu'):
        assert argument in resolution['run']
    assert f"for python in {' '.join(sorted(SUPPORTED_PYTHONS))}; do" in resolution['run']


def test_core_builds_every_tested_platform(test_workflow, core_build_workflow) -> None:
    """Every push builds the compiled core for exactly the systems the whole
    suite runs on, and every platform by default, which is what a release
    calls.

    Until 2026-10-28 a push built Windows only when core sources changed.
    Now every tested platform needs its wheel on every push; wheels are cached
    by their exact core build inputs, so an unchanged core still costs no build.
    """
    core = test_workflow['jobs']['core-build']
    assert core['uses'] == './.github/workflows/core-build.yml'
    assert yaml.safe_load(core['with']['platforms']) == TESTED_PLATFORMS
    assert set(TESTED_PLATFORMS) == set(SUITE_PLATFORMS)
    assert core['needs'] == 'preflight'
    platforms = core_build_workflow['on']['workflow_call']['inputs']['platforms']
    assert yaml.safe_load(platforms['default']) == ALL_PLATFORMS
    matrix = core_build_workflow['jobs']['wheels']['strategy']['matrix']['os']
    assert 'fromJSON(inputs.platforms' in matrix


def test_a_core_wheel_set_is_cached_only_after_a_complete_build(core_build_workflow) -> None:
    """A single cache step saves whatever a failed build left behind."""
    steps = core_build_workflow['jobs']['wheels']['steps']
    restore = next(i for i, s in enumerate(steps) if 'actions/cache/restore@' in str(s.get('uses', '')))
    rust = _index(steps, run='cargo test --locked')
    build = _index(steps, run='cibuildwheel core')
    save = next(i for i, s in enumerate(steps) if 'actions/cache/save@' in str(s.get('uses', '')))
    upload = _index(steps, uses='upload-artifact')
    assert restore < rust < build < save < upload
    assert steps[restore]['id'] == 'wheels'
    cached = "format('{0}', inputs.use-cache) != 'false'"
    missed = "steps.wheels.outputs.cache-hit != 'true'"
    assert steps[restore]['if'] == cached
    assert steps[rust]['if'] == f"matrix.os == 'ubuntu-latest' && {missed}"
    assert steps[rust]['working-directory'] == 'core'
    metadata = tomllib.loads((REPO / 'core' / 'pyproject.toml').read_text(encoding='utf-8'))
    assert metadata['tool']['cibuildwheel']['test-command'] == 'python {package}/smoke.py'
    assert steps[build]['if'] == missed
    assert steps[save]['if'] == f'{cached} && {missed}'
    openssl = next(step for step in steps if step.get('with', {}).get('path') == '.ci-conan')
    assert openssl['if'] == f'{cached} && {missed}'
    assert steps[save]['with']['key'] == '${{ steps.wheels.outputs.cache-primary-key }}'
    assert not any(
        str(step.get('uses', '')).startswith('actions/cache@') and step.get('with', {}).get('path') == 'core-wheels'
        for step in steps
    ), 'the wheel set must never be saved by a post-job hook'
    assert 'CIBW_ENVIRONMENT_PASS_LINUX' in steps[build]['env']
    assert 'CIBW_ENVIRONMENT_LINUX' not in steps[build]['env'], 'that variable replaces the cargo PATH entry'


# --- Core build and step names ------------------------------------------------

def test_a_release_builds_the_core_in_its_own_run(core_publish_workflow, core_build_workflow, test_workflow) -> None:
    """The files a core release publishes are built on the tagged commit, with no cache in their path.

    A push keeps the caches. An absent input, as on a manual run, reads as an
    empty text, so only an explicit false turns them off.
    """
    option = core_build_workflow['on']['workflow_call']['inputs']['use-cache']
    assert option['type'] == 'boolean' and option['default'] is True
    assert core_publish_workflow['jobs']['core-build']['with']['use-cache'] is False
    assert 'use-cache' not in test_workflow['jobs']['core-build']['with']


def test_the_core_wheel_cache_key_names_every_build_input(core_build_workflow) -> None:
    """A build input the key left out would let a push, and the tests, use a stale wheel."""
    steps = core_build_workflow['jobs']['wheels']['steps']
    key = next(step for step in steps if step.get('id') == 'wheels')['with']['key']
    patterns = re.findall(r"'([^']+)'", key[key.index('hashFiles('):])
    declared = tomllib.loads((REPO / 'core' / 'pyproject.toml').read_text(encoding='utf-8'))[
        'tool']['daecore-core']['build-inputs']
    assert declared

    def covered(entry: str) -> bool:
        path = f'core/{entry}'
        if entry.endswith('/'):
            return f'{path}**' in patterns
        return any(path == pattern or (pattern.endswith('/**') and path.startswith(pattern[:-2]))
                   for pattern in patterns)

    assert [entry for entry in declared if not covered(entry)] == []
    # The builder's own files rebuild the wheels too.
    assert {'.github/workflows/core-build.yml', '.github/cibuildwheel.lock'} <= set(patterns)


def test_every_core_build_checks_the_complete_release_set(core_build_workflow, core_publish_workflow, test_workflow):
    """The check a release runs before its upload also runs on every push, before any tag exists."""
    jobs = core_build_workflow['jobs']
    assert set(jobs) == {'wheels', 'source', 'wheel-set'}
    assert set(jobs['wheel-set']['needs']) == {'wheels', 'source'}
    assert jobs['wheel-set']['if'] == "format('{0}', inputs.check-wheel-set) != 'false'"
    assert 'python core/check_release.py core-dist' == jobs['wheel-set']['steps'][-1]['run']
    assert 'python core/check_release.py core-source --source-only' in _runs(core_build_workflow, 'source')
    assert 'check-wheel-set' not in test_workflow['jobs']['core-build']['with'], 'a push checks the set'
    assert 'check-wheel-set' not in core_publish_workflow['jobs']['core-build']['with']
    # The release still proves that the tag names these files.
    assert 'check_release.py core-dist --tag "$RELEASE_TAG"' in _runs(core_publish_workflow, 'rehearse')


def test_the_core_build_installs_its_tools_by_hash(core_build_workflow) -> None:
    """A release calls this workflow to build what it publishes, so it follows the release's rule."""
    installs = [line.strip() for _, step in _steps(core_build_workflow)
                for line in str(step.get('run', '')).splitlines() if 'pip install' in line]
    assert installs == ['python -m pip install --require-hashes -r .github/cibuildwheel.lock',
                        'python -m pip install --require-hashes -r .github/release-tools.lock']
    lock = (REPO / '.github' / 'cibuildwheel.lock').read_text(encoding='utf-8')
    assert re.search(r'^cibuildwheel==\d+\.\d+\.\d+ \\$', lock, re.MULTILINE)


def test_every_step_has_a_name_and_the_same_work_has_one_name(all_workflows) -> None:
    """A red step is read by its name. An action step starts with a verb and a
    check step states what it proves; that part is kept by review. This holds
    what a test can: every step but checkout and Python setup has a name, in
    sentence case, and two steps with the same commands share it."""
    unnamed, shape, names = [], [], {}
    for workflow, label in all_workflows:
        for job_name, step in _steps(workflow):
            uses = str(step.get('uses', ''))
            if uses.startswith(('actions/checkout@', 'actions/setup-python@')):
                continue
            name = step.get('name')
            if not name:
                unnamed.append(f'{label}:{job_name}: {uses or step.get("run", "")[:40]}')
                continue
            if not name[0].isupper() or name.endswith('.'):
                shape.append(f'{label}:{job_name}: {name}')
            if 'run' in step:
                names.setdefault(' '.join(step['run'].split()), set()).add(name)
    assert unnamed == []
    assert shape == []
    assert {body[:60]: sorted(found) for body, found in names.items() if len(found) > 1} == {}


# --- The release tier ----------------------------------------------------------

RELEASE_WORKFLOWS =[(PUBLISH_WORKFLOW, 'v', 'daecore'), (CORE_PUBLISH_WORKFLOW, 'core-v', 'daecore-core')]


@pytest.mark.parametrize(('workflow_path', 'prefix', 'package'), RELEASE_WORKFLOWS)
def test_a_prerelease_builds_once_rehearses_and_records_what_it_proved(workflow_path, prefix, package) -> None:
    """A pre-release checks its commit, builds once, rehearses on TestPyPI and
    reads every file back; only a rehearsal that got that far leaves the
    receipt its release will need."""
    workflow = _load(workflow_path)
    assert workflow['on'] == {'release': {'types': ['published', 'released']}}
    assert workflow['concurrency']['cancel-in-progress'] is False, 'a half-finished publication must finish'
    jobs = workflow['jobs']
    gate = jobs['gate']
    for name in ('gate', 'rehearse'):
        condition = jobs[name]['if']
        assert f"startsWith(github.event.release.tag_name, '{prefix}')" in condition
        assert "'published'" in condition and "'released'" not in condition
        assert 'github.event.release.prerelease' in condition and '!github.event.release.prerelease' not in condition
    assert 'release_run.py gate' in _runs(workflow, 'gate') and gate['permissions'] == {'contents': 'read', 'actions': 'read'}
    builder = 'core-build' if package == 'daecore-core' else 'package'
    assert jobs[builder]['needs'] == 'gate', 'nothing is built for a commit that did not pass ci-gate'
    scope = 'core-' if package == 'daecore-core' else ''
    rehearse = jobs['rehearse']
    assert rehearse['environment']['name'] == f'{scope}testpypi'
    steps = rehearse['steps']
    upload = _index(steps, uses='pypi-publish')
    assert steps[upload]['with']['repository-url'] == 'https://test.pypi.org/legacy/'
    assert steps[upload]['with']['skip-existing'] is True, 'a repeated rehearsal tolerates files TestPyPI already holds'
    readback = _index(steps, run='readback --index testpypi')
    assert f'--project {package}' in steps[readback]['run']
    receipt = _index(steps, run='release_run.py receipt')
    keep = _index(steps, uses='upload-artifact')
    assert upload < readback < receipt < keep
    # A check that failed after the upload would use up the version number for
    # a reason the upload did not cause, so only the read-back and the receipt follow it.
    assert [readback, receipt, keep] == list(range(upload + 1, len(steps)))
    assert steps[keep]['with']['name'] == 'rehearsal-receipt-${{ github.event.release.id }}'
    assert steps[keep]['with']['retention-days'] == 90
    body = _runs(workflow, 'rehearse')
    assert 'test.pypi.org/simple' not in body and 'extra-index-url' not in body, (
        'TestPyPI hosts unrelated uploads under real names, so nothing is resolved from it')


@pytest.mark.parametrize(('workflow_path', 'prefix', 'package'), RELEASE_WORKFLOWS)
def test_a_release_publishes_only_the_build_its_rehearsal_proved(workflow_path, prefix, package) -> None:
    """Converting the pre-release builds nothing: an rc, a release never
    rehearsed, or any file PyPI already holds with other bytes stops it."""
    workflow = _load(workflow_path)
    publish = workflow['jobs']['publish']
    assert f"startsWith(github.event.release.tag_name, '{prefix}')" in publish['if']
    assert "'released'" in publish['if'] and '!github.event.release.prerelease' in publish['if']
    assert 'needs' not in publish, 'the release must run with every build job skipped'
    scope = 'core-' if package == 'daecore-core' else ''
    assert publish['environment']['name'] == f'{scope}pypi'
    steps = publish['steps']
    order = [_index(steps, run='release_run.py stable'), _index(steps, run='release_run.py fetch-rehearsal'),
             _index(steps, run='release_run.py precheck --index pypi'), _index(steps, uses='pypi-publish'),
             _index(steps, run='release_run.py readback --index pypi')]
    assert order == sorted(order)
    assert f'--project {package}' in steps[order[-1]]['run'] and f'--package {package}' in steps[order[1]]['run']
    assert steps[order[3]]['with'].get('repository-url') is None
    assert steps[order[3]]['with']['skip-existing'] is True, 'only after the precheck proved those files identical'
    body = _runs(workflow, 'publish')
    assert 'build_release.py --release-tag' not in body and 'core-build' not in str(publish)
    if package == 'daecore':
        assert order[0] < _index(steps, run='release_run.py core-ready') < order[3], 'the compiled core goes first'


def test_a_push_and_a_release_candidate_run_the_same_install_checks(
        test_workflow, publish_workflow, release_checks_workflow) -> None:
    """One file owns "the built wheel installs and works", on every supported platform and Python.

    Both workflows call it, so a release meets no check and no matrix cell
    that a push has not already run. Neither caller keeps an install check of
    its own, which would be the second owner that let them drift apart.
    """
    for workflow in (test_workflow, publish_workflow):
        assert workflow['jobs']['release-checks']['uses'] == './.github/workflows/release-checks.yml'
        own = ' '.join(str(step.get('run', '')) for _, step in _steps(workflow))
        for check in ('check_launcher.py', 'check_document_formats.py', 'core/smoke.py', '"$wheel"', 'pip check'):
            assert check not in own
    assert test_workflow['jobs']['release-checks']['with'] == {
        'core': '${{ needs.preflight.outputs.core }}', 'clean-setup': '${{ inputs.clean_setup == true }}'}
    assert publish_workflow['jobs']['release-checks']['with'] == {'core': 'locked'}, (
        'a release always installs the released core that core.lock names')
    assert set(publish_workflow['jobs']['release-checks']['needs']) == {'package', 'locked-core'}
    assert set(publish_workflow['jobs']['rehearse']['needs']) == {
        'gate', 'package', 'release-checks', 'locked-core'}
    assert release_checks_workflow['on'] == {'workflow_call': {'inputs': {
        'core': {'description': release_checks_workflow['on']['workflow_call']['inputs']['core']['description'],
                 'type': 'string', 'required': True},
        'clean-setup': {'description': 'Also check clean setup at the default home on Windows and macOS',
                        'type': 'boolean', 'default': False},
    }}}
    assert set(release_checks_workflow['jobs']) == {'installed-wheel'}
    job = release_checks_workflow['jobs']['installed-wheel']
    assert job['strategy'] == {'fail-fast': False, 'matrix': {
        'os': ALL_PLATFORMS, 'python': sorted(LAUNCHER_PYTHONS)}}
    body = _runs(release_checks_workflow, 'installed-wheel')
    assert '--index-url https://pypi.org/simple --require-hashes -r src/daecore/_release/runtime.lock' in body
    # The compiled core comes from downloaded wheels, never from an index lookup:
    # by the lock's hashes when it is the released core, otherwise this run's build.
    assert 'locked) python -m pip install --no-index --find-links locked-core --require-hashes -r src/daecore/_release/core.lock ;;' in body
    assert 'built) python -m pip install --no-index --find-links core-wheels --no-deps daecore-core ;;' in body
    assert "*) echo \"::error::unknown core '$CORE'\"; exit 1 ;;" in body
    smoke = job['steps'][_index(job['steps'], run='core/smoke.py')]
    assert smoke['env']['CORE'] == '${{ inputs.core }}'
    assert 'from scripts.lock_runtime import core_tag' in smoke['run']
    assert 'git show "refs/tags/$tag:core/smoke.py"' in smoke['run']
    assert 'python "$RUNNER_TEMP/core-smoke.py"' in smoke['run']
    assert 'python core/smoke.py' in smoke['run']


def test_the_locked_core_is_gathered_once_and_checked_against_its_lock(test_workflow, publish_workflow) -> None:
    """One job per run gathers the wheels core.lock names; every other job takes its artifact."""
    gather = 'release_run.py core-wheels'
    for workflow in (test_workflow, publish_workflow):
        assert [job for job, step in _steps(workflow) if gather in str(step.get('run', ''))] == ['locked-core']
        job = workflow['jobs']['locked-core']
        assert job['permissions'] == {'contents': 'read', 'actions': 'read'}, 'a core pre-release is read from its run'
        upload = job['steps'][-1]
        assert upload['with']['name'] == 'locked-core-wheels' and upload['with']['path'] == 'locked-core/'
    def commands(workflow):
        return [step['run'] for step in workflow['jobs']['locked-core']['steps'] if 'run' in step]

    assert commands(test_workflow) == commands(publish_workflow)
    # The record of where the core came from travels with the wheels to the rehearsal's receipt.
    assert '--dest locked-core --source-out locked-core/core-source.json' in commands(publish_workflow)[0]
    record = next(step for step in publish_workflow['jobs']['rehearse']['steps']
                  if step.get('with', {}).get('name') == 'locked-core-wheels')
    assert record['with']['path'] == 'core-record'
    assert '--core-source core-record/core-source.json' in _runs(publish_workflow, 'rehearse')


def test_a_daecore_release_needs_a_commit_that_tested_the_released_core(
        test_workflow, publish_workflow, core_publish_workflow) -> None:
    """Only the app release requires evidence for the app's pinned wheels."""
    assert '--locked-core' in _runs(publish_workflow, 'gate')
    assert '--locked-core' not in _runs(core_publish_workflow, 'gate')
    for workflow in (test_workflow, publish_workflow):
        assert workflow['jobs']['locked-core']['name'] == release_run.LOCKED_CORE_JOB


def test_the_wheel_and_its_uv_install_by_locked_hashes(release_checks_workflow) -> None:
    """Where the built wheel is installed, uv comes from tools.lock by hash and the wheel brings nothing else."""
    installs = [line.strip() for line in _runs(release_checks_workflow, 'installed-wheel').splitlines()
                if 'pip install' in line and '--upgrade pip' not in line]
    wheel = [line for line in installs if 'dist/packages' in line or '"$wheel"' in line]
    assert wheel and all('--no-deps' in line for line in wheel)
    assert ('python -m pip install --index-url https://pypi.org/simple --require-hashes '
            '-r src/daecore/_release/tools.lock') in installs
    assert all('--no-deps' in line or '--require-hashes' in line for line in installs)


def test_main_runs_the_release_profile_on_its_own_build(test_workflow) -> None:
    caller = test_workflow['jobs']['release-profile']
    assert caller['uses'] == './.github/workflows/release-profile.yml'
    assert set(caller['needs']) == {'relay-build', 'locked-core'}
    assert caller['if'] == ("${{ !cancelled() && github.ref == 'refs/heads/main' && "
                            "needs.relay-build.result == 'success' && needs.locked-core.result == 'success' }}")
    workflow = _load(RELEASE_PROFILE_WORKFLOW)
    job = workflow['jobs']['release-profile']
    assert set(workflow['on']) == {'workflow_call'}
    systems = set(job['strategy']['matrix']['os'])
    assert systems == set(release_run.PROFILE_RUNNERS) == {'windows-latest', 'macos-latest', 'ubuntu-latest'}
    assert job['strategy']['fail-fast'] is False
    for system in systems:
        name = job['name'].replace('${{ matrix.os }}', system)
        assert release_run.profile_job(system) == f"{caller['name']} / {name}"
    downloads = [step['with'] for step in job['steps'] if 'download-artifact' in step.get('uses', '')]
    assert downloads == [{'name': 'release-candidate', 'path': 'dist'}, {'name': 'locked-core-wheels', 'path': 'locked-core'}]
    assert job['runs-on'] == '${{ matrix.os }}'
    body = _runs(workflow, 'release-profile')
    assert 'bash scripts/create_ci_venv.sh' in body
    assert 'profile-wheel --runner "$PROFILE_RUNNER" --core-dir locked-core' in body
    assert '--dependency-wheel "$wheel"' in body
    assert 'macOS) verify+=(--macos-keychain)' in body
    assert 'Linux) verify=(dbus-run-session -- "${verify[@]}" --linux-keyring)' in body
    assert job['steps'][_index(job['steps'], run='gnome-keyring')]['if'] == "runner.os == 'Linux'"
    assert job['steps'][_index(job['steps'], run='Get-MpComputerStatus')]['if'] == "runner.os == 'Windows'"
    assert 'install_ci_tests.py --core locked' in body, 'a release proves the released core that core.lock names'
    assert f'verify_installation.py --profile release --manifest dist/{relay_matrix.CANDIDATE_FILENAME}' in body
    assert '--start-budget' not in body and '--keep-sandbox' not in body, "the product's own start budget"
    steps = job['steps']
    # The receipt holds a digest of each failed command's output, and the
    # runner is gone after the job: the text must leave with the receipt.
    keep = _index(steps, run='installation-verifier/tooling/diagnostics')
    assert steps[keep].get('if') == 'failure()', 'a step without it is skipped exactly when the job fails'
    assert _index(steps, run='verify_installation.py') < keep < _index(steps, uses='upload-artifact')


def test_rehearsal_checks_files_against_the_passing_gate_run_before_upload(publish_workflow) -> None:
    jobs = publish_workflow['jobs']
    assert 'release-profile' not in jobs
    gate = jobs['gate']
    assert gate['outputs']['run-id'] == '${{ steps.ci.outputs.gate_run_id }}'
    assert '--locked-core' in next(step['run'] for step in gate['steps'] if step.get('id') == 'ci')
    steps = jobs['rehearse']['steps']
    download = next(i for i, step in enumerate(steps)
                    if step.get('with', {}).get('pattern') == 'release-profile-receipt-*')
    assert steps[download]['with']['run-id'] == '${{ needs.gate.outputs.run-id }}'
    assert steps[download]['with']['path'] == 'ci-verifier'
    assert 'merge-multiple' not in steps[download]['with']
    check = _index(steps, run='verify-profile')
    assert '--receipts ci-verifier' in steps[check]['run']
    assert '--sha "$GITHUB_SHA" --dist dist/packages --core-dir core-record' in steps[check]['run']
    assert download < check < _index(steps, uses='pypi-publish')


@pytest.mark.parametrize(('workflow_path', 'job_name'), [
    (PUBLISH_WORKFLOW, 'rehearse'), (PUBLISH_WORKFLOW, 'publish'), (CORE_PUBLISH_WORKFLOW, 'publish'),
])
def test_jobs_that_only_carry_verified_files_install_nothing(workflow_path, job_name) -> None:
    """Daecore's rehearsal and both PyPI jobs run only standard-library scripts and the publisher.

    The two PyPI jobs hold the upload token, and every file they carry was
    checked, installed and exercised by an earlier job.
    """
    assert 'pip install' not in _runs(_load(workflow_path), job_name)


def test_the_core_is_exercised_before_its_rehearsal_upload(core_publish_workflow) -> None:
    steps = core_publish_workflow['jobs']['rehearse']['steps']
    assert _index(steps, run='twine check') < _index(steps, run='core/smoke.py') < _index(steps, uses='pypi-publish')


@pytest.mark.parametrize(('workflow_path', 'prefix', 'package'), RELEASE_WORKFLOWS)
def test_release_jobs_install_their_tools_by_hash(workflow_path, prefix, package) -> None:
    """pip, build and twine come from .github/release-tools.lock; nothing is installed by name alone.

    The smoke and rehearsal jobs still let pip upgrade itself before their
    hashed installs; that is the one named exception.
    """
    workflow = _load(workflow_path)
    installs = [line.strip() for job in workflow['jobs'] for line in _runs(workflow, job).splitlines()
                if 'pip install' in line]
    assert installs
    unhashed = [line for line in installs if '--require-hashes' not in line and '--no-deps' not in line
                and line != 'python -m pip install --upgrade pip']
    assert unhashed == []
    assert any('-r .github/release-tools.lock' in line for line in installs), workflow_path


def test_the_jobs_the_release_script_asks_about_keep_their_names(test_workflow) -> None:
    """GitHub reports a job by its `name:`, or else its key; scripts/release_run.py asks for `ci-gate` and `rehearse`."""
    assert test_workflow['jobs']['ci-gate'].get('name', 'ci-gate') == 'ci-gate'
    for workflow_path, _, _ in RELEASE_WORKFLOWS:
        assert _load(workflow_path)['jobs']['rehearse'].get('name', 'rehearse') == 'rehearse', workflow_path


def test_release_builds_are_kept_until_the_release_can_use_them(publish_workflow, core_publish_workflow) -> None:
    """A release may follow its rehearsal by up to 90 days."""
    uploads = {step['with']['name']: step['with']['retention-days']
               for workflow in (publish_workflow, _load(RELEASE_PROFILE_WORKFLOW)) for _, step in _steps(workflow)
               if 'upload-artifact' in step.get('uses', '')}
    assert set(uploads) == {'release-custody', 'locked-core-wheels', 'rehearsal-receipt-${{ github.event.release.id }}',
                            "${{ job.status == 'success' && 'release-profile-receipt' || "
                            "format('release-profile-failure-{0}', github.run_attempt) }}-${{ matrix.os }}"}
    assert set(uploads.values()) == {90}, 'a failed job re-run, or the release itself, needs every one of them'
    build = core_publish_workflow['jobs']['core-build']
    assert build['uses'] == './.github/workflows/core-build.yml'
    assert build['with'] == {'artifact-retention-days': 90, 'use-cache': False}, (
        'a release builds the default, complete platform set')


# --- Dependency updates -------------------------------------------------------------

def test_dependency_updates_arrive_monthly_and_grouped() -> None:
    """One grouped pull request per ecosystem per month bounds what the
    per-push tier runs for; security updates are governed separately. ONNX
    Runtime alone arrives apart: it lands only with a newly qualified reranker
    score mapping, so it must not hold back the Python group."""
    config = yaml.safe_load(DEPENDABOT.read_text(encoding='utf-8'))
    assert config['version'] == 2
    updates = config['updates']
    assert {entry['package-ecosystem'] for entry in updates} == {'pip', 'cargo', 'github-actions'}
    assert {entry['directory'] for entry in updates if entry['package-ecosystem'] == 'cargo'} == {'/core', '/relay'}
    for entry in updates:
        assert entry['schedule'] == {'interval': 'monthly'}, entry
        (group,) = entry['groups'].values()
        apart = {'exclude-patterns': ['onnxruntime']} if entry['package-ecosystem'] == 'pip' else {}
        assert group == {'patterns': ['*'], **apart}, entry
