"""Check the CI rules shared by verification and publishing workflows."""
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
import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO / '.github' / 'workflows'
TEST_WORKFLOW = WORKFLOWS / 'tests.yml'
PUBLISH_WORKFLOW = WORKFLOWS / 'publish.yml'
CORE_PUBLISH_WORKFLOW = WORKFLOWS / 'core-publish.yml'
CORE_BUILD_WORKFLOW = WORKFLOWS / 'core-build.yml'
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

# A tag can move after review. Require the full commit for external actions.
_SHA_PIN = re.compile(r'^[^@]+@[0-9a-f]{40}$')


def _load(path: Path) -> dict:
    # PyYAML reads the workflow key 'on' as a boolean.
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


def test_no_step_converts_a_product_failure_into_success(all_workflows) -> None:
    offenders = [problem for workflow, label in all_workflows for problem in _suppressed_failures(workflow, label)]
    assert not offenders, offenders


def _suppressed_failures(workflow, label):
    yield from (
        f'{label}:{name} sets continue-on-error'
        for name, job in workflow.get('jobs', {}).items() if job.get('continue-on-error')
    )
    for job_name, step in _steps(workflow):
        if step.get('continue-on-error'):
            yield f'{label}:{job_name}:{step.get("name", "?")} sets continue-on-error'
        if '|| true' in str(step.get('run', '')):
            yield f'{label}:{job_name}:{step.get("name", "?")} uses "|| true"'


def test_every_action_is_pinned_to_a_commit(all_workflows) -> None:
    unpinned = [
        f'{label}:{job_name}: {step["uses"]}'
        for workflow, label in all_workflows
        for job_name, step in _steps(workflow)
        if 'uses' in step and not _SHA_PIN.match(str(step['uses']).strip())
    ]
    for workflow, label in all_workflows:
        unpinned.extend(_unpinned_workflows(workflow, label))
    assert not unpinned, unpinned


def _unpinned_workflows(workflow, label):
    for name, job in workflow.get('jobs', {}).items():
        if 'uses' not in job:
            continue
        target = str(job['uses'])
        if target.startswith('./.github/workflows/'):
            assert (WORKFLOWS / target.removeprefix('./.github/workflows/')).is_file()
        elif not _SHA_PIN.match(target):
            yield f'{label}:{name}: {target}'


def test_every_workflow_limits_publishing_authority_to_a_release(all_workflows):
    """Only a release-event job in a named publishing environment may upload."""
    seen = set()
    for workflow, label in all_workflows:
        assert workflow.get('permissions') == {'contents': 'read'}, label
        for name, job in workflow.get('jobs', {}).items():
            if _publishes(job, label, name):
                _check_release_permissions(workflow, label, name, job)
                seen.add(job['environment']['name'])
    assert seen == PUBLISHING_ENVIRONMENTS


def _publishes(job, label, name):
    publishes = any('pypi-publish' in str(step.get('uses', '')) for step in job.get('steps', []) or [])
    privileged = bool(job.get('environment')) or any(
        value == 'write' for value in job.get('permissions', {}).values()
    )
    assert publishes == privileged, (label, name)
    return publishes


def _check_release_permissions(workflow, label, name, job):
    # A final release also reads its rehearsal's run and artifacts; nothing else may be granted.
    assert job['permissions'] in ({'contents': 'read', 'id-token': 'write'},
                                  {'contents': 'read', 'actions': 'read', 'id-token': 'write'}), (label, name)
    assert set(workflow['on']) == {'release'}, (label, name)
    assert 'github.event.action' in job['if'], (label, name)
    environment = job['environment']['name']
    assert environment in PUBLISHING_ENVIRONMENTS, (label, name, environment)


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
    """The suite must install the exact Core selected for this build."""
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
    """The MCP server deliberately refuses --help. Resolve its entry point instead."""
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
    """Every supported runner must cover all its shards."""
    assert set(test_workflow['on']) == {'push', 'pull_request', 'schedule', 'workflow_dispatch'}
    assert test_workflow['on']['schedule'] == [{'cron': '0 6 * * 1'}]
    assert not (WORKFLOWS / 'full-suite.yml').exists(), 'the whole suite runs in the per-push workflow'
    jobs = test_workflow['jobs']
    assert set(jobs) == {
        'core-build', 'locked-core', 'preflight', 'suite', 'release-checks', 'install-script',
        'release-profile', 'native-build', 'filesystem', 'relay', 'ci-gate', 'core-compatibility',
    }
    assert jobs['install-script']['strategy']['matrix']['os'] == SUITE_PLATFORMS
    # The README's Windows command eases no execution policy, and it can be
    # pasted into either PowerShell, so CI runs it in both under Restricted.
    assert jobs['install-script']['strategy']['matrix']['include'] == [{'os': 'windows-latest', 'powershell': 'pwsh'}]
    installer = _runs(test_workflow, 'install-script')
    assert '-ExecutionPolicy Restricted -Command $run' in installer and 'ByPass' not in installer
    _check_suite_shards(jobs['suite'])
    _check_non_matrix_jobs(jobs)


def _check_suite_shards(suite):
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


def _check_non_matrix_jobs(jobs):
    for name, job in jobs.items():
        if 'uses' in job or name in {'suite', 'install-script', 'core-compatibility'}:
            continue
        assert job['runs-on'] == 'ubuntu-latest', name
        assert 'strategy' not in job, name


def test_ci_proves_the_python_every_installation_runs_on(test_workflow, release_checks_workflow) -> None:
    """Test the runtime pin on every platform and the launcher on the supported Python range."""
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
    """Independent jobs can continue after another build fails."""
    allowed = {
        'core-build': {'preflight'},
        'core-compatibility': {'preflight', 'core-build'},
        'locked-core': {'preflight'},
        'suite': {'preflight', 'core-build', 'locked-core'},
        'native-build': {'preflight'},
        'filesystem': {'preflight', 'core-build', 'locked-core'},
        'relay': {'preflight', 'native-build', 'core-build', 'locked-core'},
        'release-checks': {'preflight', 'relay', 'core-build', 'locked-core'},
        'release-profile': {'native-build', 'locked-core'},
        'install-script': {'preflight'},
    }
    coupled = {
        name: set([job['needs']] if isinstance(job['needs'], str) else job['needs'])
        for name, job in test_workflow['jobs'].items()
        if job.get('needs') and name != 'ci-gate'
    }
    assert coupled == allowed, coupled
    selected = "!cancelled() && needs.preflight.result == 'success' && needs.preflight.outputs.coverage == 'full'"
    for name in ('core-build', 'suite', 'native-build', 'filesystem', 'install-script'):
        assert test_workflow['jobs'][name]['if'] == '${{ ' + selected + ' }}'
    assert test_workflow['jobs']['relay']['if'] == (
        '${{ ' + selected + " && needs.native-build.result == 'success' }}")
    # Each condition holds a status function, so the job that gathers the locked
    # core may be skipped without skipping the jobs that name it.
    assert test_workflow['jobs']['release-checks']['if'] == (
        '${{ ' + selected + " && needs.relay.result == 'success' }}")
    assert ' '.join(test_workflow['jobs']['locked-core']['if'].split()) == (
        '${{ ' + selected + " && needs.preflight.outputs.core == 'locked' }}")
    assert ' '.join(test_workflow['jobs']['core-compatibility']['if'].split()) == (
        '${{ ' + selected + " && needs.preflight.outputs.core_state == 'changed' && needs.core-build.result == 'success' }}")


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
    # The merge parents, secret scan and Core tag all need full history.
    assert checkout['with']['fetch-depth'] == 0
    plan = next(step for step in preflight['steps'] if step.get('id') == 'policy')
    assert plan['run'].split('\n') == ['python scripts/ci_policy.py plan', 'python scripts/ci_policy.py core', '']
    assert 'if' not in plan
    constraints = next(step for step in preflight['steps'] if '--confcutdir' in step.get('run', ''))
    assert 'if' not in constraints
    # One list names the checks, for this step and for the local check before a push.
    assert 'ci_policy.py preflight-tests > "$RUNNER_TEMP/preflight-tests.txt"' in constraints['run']
    assert '"@$RUNNER_TEMP/preflight-tests.txt"' in constraints['run']
    _check_preflight_selection()
    _check_light_resolution(preflight)


def _check_preflight_selection():
    for module in ('test_ci_workflow_policy.py', 'test_native_workflows.py', 'test_publish_workflows.py', 'test_release_run.py', 'test_release_custody.py',
                   'test_core_release.py', 'test_runtime_lock.py'):
        assert f'tests/packaging/{module}' in ci_policy.PREFLIGHT_TESTS
    for check in ('test_ci_policy.py', 'test_model_transfer_dependencies.py',
                  'test_cpu_onnx_runtime_matches_the_execution_profile_contract',
                  'test_compiled_core_is_one_pinned_runtime_dependency'):
        assert any(check in test for test in ci_policy.PREFLIGHT_TESTS)
    assert all((REPO / test.partition('::')[0]).is_file() for test in ci_policy.PREFLIGHT_TESTS)


def _check_light_resolution(preflight):
    resolution = next(step for step in preflight['steps'] if 'uv pip compile' in step.get('run', ''))
    assert resolution['if'] == "steps.policy.outputs.coverage == 'light'"
    for argument in ('ci_policy.py requirements', '--only-binary :all:', '--python-version "$python"',
                     '--python-platform x86_64-unknown-linux-gnu'):
        assert argument in resolution['run']
    assert f"for python in {' '.join(sorted(SUPPORTED_PYTHONS))}; do" in resolution['run']


def test_core_builds_every_tested_platform(test_workflow, core_build_workflow) -> None:
    """Build Core for each system in the test matrix."""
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
    """Release builds must never use a cached wheel from a push."""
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


def _named_steps(workflow):
    for job, step in _steps(workflow):
        if not str(step.get('uses', '')).startswith(('actions/checkout@', 'actions/setup-python@')):
            yield job, step


def test_every_step_has_a_name_and_the_same_work_has_one_name(all_workflows) -> None:
    """One command should have the same visible name everywhere."""
    unnamed, shape, names = [], [], {}
    for workflow, label in all_workflows:
        for job_name, step in _named_steps(workflow):
            uses = str(step.get('uses', ''))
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


def test_dependency_updates_arrive_monthly_and_grouped() -> None:
    """Group routine updates by ecosystem while keeping security updates independent."""
    config = yaml.safe_load(DEPENDABOT.read_text(encoding='utf-8'))
    assert config['version'] == 2
    updates = config['updates']
    assert {entry['package-ecosystem'] for entry in updates} == {'pip', 'cargo', 'github-actions'}
    crates = {f'/{path.parent.name}' for path in REPO.glob('*/Cargo.toml')}
    assert {entry['directory'] for entry in updates if entry['package-ecosystem'] == 'cargo'} == crates
    for entry in updates:
        assert entry['schedule'] == {'interval': 'monthly'}, entry
        (group,) = entry['groups'].values()
        apart = {'exclude-patterns': ['onnxruntime']} if entry['package-ecosystem'] == 'pip' else {}
        assert group == {'patterns': ['*'], **apart}, entry
