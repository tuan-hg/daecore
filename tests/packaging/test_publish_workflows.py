"""Check that publication uses the release files and checks proved by CI."""
from __future__ import annotations

import json

import pytest
import relay_matrix
import release_run

from tests.packaging.test_ci_workflow_policy import (
    ALL_PLATFORMS,
    CORE_PUBLISH_WORKFLOW,
    LAUNCHER_PYTHONS,
    PUBLISH_WORKFLOW,
    RELEASE_PROFILE_WORKFLOW,
    WORKFLOWS,
    _index,
    _load,
    _runs,
    _steps,
)
from tests.packaging.test_ci_workflow_policy import (
    core_publish_workflow as core_publish_workflow,
)
from tests.packaging.test_ci_workflow_policy import (
    publish_workflow as publish_workflow,
)
from tests.packaging.test_ci_workflow_policy import (
    release_checks_workflow as release_checks_workflow,
)
from tests.packaging.test_ci_workflow_policy import (
    test_workflow as test_workflow,
)

RELEASE_WORKFLOWS = [(PUBLISH_WORKFLOW, 'v', 'daecore'), (CORE_PUBLISH_WORKFLOW, 'core-v', 'daecore-core')]


@pytest.mark.parametrize(('workflow_path', 'prefix', 'package'), RELEASE_WORKFLOWS)
def test_a_prerelease_builds_once_rehearses_and_records_what_it_proved(workflow_path, prefix, package) -> None:
    """The rehearsal must verify each uploaded file before publication."""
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
    """Use one installed-wheel workflow for both candidates and pushes."""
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
    nightly_workflow = _load(WORKFLOWS / 'nightly.yml')
    for workflow in (test_workflow, publish_workflow, nightly_workflow):
        assert [job for job, step in _steps(workflow) if gather in str(step.get('run', ''))] == ['locked-core']
        job = workflow['jobs']['locked-core']
        assert job['permissions'] == {'contents': 'read', 'actions': 'read'}, 'a core pre-release is read from its run'
        upload = job['steps'][-1]
        assert upload['with']['name'] == 'locked-core-wheels' and upload['with']['path'] == 'locked-core/'
    def commands(workflow):
        return [step['run'] for step in workflow['jobs']['locked-core']['steps'] if 'run' in step]

    assert commands(test_workflow) == commands(publish_workflow) == commands(nightly_workflow)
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


def _package_installs(body):
    return [line.strip() for line in body.splitlines() if 'pip install' in line and '--upgrade pip' not in line]


def test_the_wheel_and_its_uv_install_by_locked_hashes(release_checks_workflow) -> None:
    """Where the built wheel is installed, uv comes from tools.lock by hash and the wheel brings nothing else."""
    installs = _package_installs(_runs(release_checks_workflow, 'installed-wheel'))
    wheel = [line for line in installs if 'dist/packages' in line or '"$wheel"' in line]
    assert wheel and all('--no-deps' in line for line in wheel)
    assert ('python -m pip install --index-url https://pypi.org/simple --require-hashes '
            '-r src/daecore/_release/tools.lock') in installs
    assert all('--no-deps' in line or '--require-hashes' in line for line in installs)


def test_main_runs_the_release_profile_on_its_own_build(test_workflow) -> None:
    caller = test_workflow['jobs']['release-profile']
    assert caller['uses'] == './.github/workflows/release-profile.yml'
    assert set(caller['needs']) == {'native-build', 'locked-core'}
    assert caller['if'] == ("${{ !cancelled() && github.ref == 'refs/heads/main' && "
                            "needs.native-build.result == 'success' && needs.locked-core.result == 'success' }}")
    workflow = _load(RELEASE_PROFILE_WORKFLOW)
    job = workflow['jobs']['release-profile']
    assert set(workflow['on']) == {'workflow_call'}
    # The push passes nothing, so a release proves these defaults.
    assert 'with' not in caller
    inputs = workflow['on']['workflow_call']['inputs']
    assert inputs['accelerator']['default'] == 'cpu'
    assert job['strategy']['matrix']['os'] == '${{ fromJSON(inputs.runners) }}'
    systems = set(json.loads(inputs['runners']['default']))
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
    """Release jobs carrying verified files need no installer."""
    assert 'pip install' not in _runs(_load(workflow_path), job_name)


def test_the_core_is_exercised_before_its_rehearsal_upload(core_publish_workflow) -> None:
    steps = core_publish_workflow['jobs']['rehearse']['steps']
    assert _index(steps, run='twine check') < _index(steps, run='core/smoke.py') < _index(steps, uses='pypi-publish')


@pytest.mark.parametrize(('workflow_path', 'prefix', 'package'), RELEASE_WORKFLOWS)
def test_release_jobs_install_their_tools_by_hash(workflow_path, prefix, package) -> None:
    """Install publishing tools exclusively from the lock."""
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
                            "format('release-profile-failure-{0}', github.run_attempt) }}-${{ matrix.os }}"
                            # A release reads the CPU receipts, whose names have no ending.
                            "${{ inputs.accelerator != 'cpu' && format('-{0}', inputs.accelerator) || '' }}"}
    assert set(uploads.values()) == {90}, 'a failed job re-run, or the release itself, needs every one of them'
    build = core_publish_workflow['jobs']['core-build']
    assert build['uses'] == './.github/workflows/core-build.yml'
    assert build['with'] == {'artifact-retention-days': 90, 'use-cache': False}, (
        'a release builds the default, complete platform set')


# --- Dependency updates -------------------------------------------------------------
