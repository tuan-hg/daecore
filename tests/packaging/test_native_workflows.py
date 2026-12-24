"""Verify the native wheel build, installed tests and release assembly."""
import re

from tests.packaging.test_ci_workflow_policy import (
    RELAY_WORKFLOW,
    RELEASE_PROFILE_WORKFLOW,
    SUITE_PLATFORMS,
    WORKFLOWS,
    _index,
    _load,
    _runs,
)
from tests.packaging.test_ci_workflow_policy import (
    test_workflow as test_workflow,
)

NATIVE_BUILD_WORKFLOW = WORKFLOWS / 'native-build.yml'


def test_checker_has_its_own_required_platform_jobs(test_workflow):
    call = test_workflow['jobs']['filesystem']
    assert call['uses'] == './.github/workflows/filesystem.yml'
    workflow = _load(WORKFLOWS / 'filesystem.yml')
    assert call['name'] == workflow['name'] == 'filesystem'
    assert call['with'] == {'core': '${{ needs.preflight.outputs.core }}'}
    assert workflow['on']['workflow_call']['inputs'] == {'core': {'type': 'string', 'required': True}}
    job = workflow['jobs']['checker']
    assert job['runs-on'] == '${{ matrix.os }}'
    assert job['strategy'] == {'fail-fast': False, 'matrix': {'os': SUITE_PLATFORMS}}
    assert 'if' not in job
    steps = job['steps']
    rust = _index(steps, run='cargo fmt')
    assert 'if' not in steps[rust] and steps[rust]['working-directory'] == 'filesystem'
    assert steps[rust]['run'].splitlines() == [
        'cargo fmt --all --check',
        'cargo clippy --locked --release --all-targets -- -D warnings',
        'cargo test --locked --release',
        'cargo build --locked --release',
    ]
    assert rust < _index(steps, run='scripts/create_ci_venv.sh')
    _check_checker_tests(steps)


def _check_checker_tests(steps):
    locked = steps[_index(steps, name='Download the locked core wheels')]
    built = steps[_index(steps, name="Download this run's core wheels")]
    assert locked['if'] == "inputs.core == 'locked'" and locked['with']['name'] == 'locked-core-wheels'
    assert built['if'] == "inputs.core != 'locked'" and built['with']['name'] == 'core-${{ matrix.os }}'
    install = _index(steps, run='scripts/install_ci_tests.py')
    test = _index(steps, run='scripts/ci_pytest.py')
    assert install < test and 'if' not in steps[test]
    assert steps[install]['env']['CORE'] == steps[test]['env']['CI_TEST_CORE'] == '${{ inputs.core }}'
    assert 'tests/filesystem tests/workspace/test_checker_faults.py' in steps[test]['run']
    assert steps[-1]['if'] == 'failure()' and 'actions/upload-artifact@' in steps[-1]['uses']
    assert steps[-1]['with']['name'] == 'pytest-filesystem-${{ matrix.os }}'


def test_linux_build_runs_the_exact_packaged_checker_before_upload():
    job = _load(NATIVE_BUILD_WORKFLOW)['jobs']['wheel']
    steps = job['steps']
    probe = _index(steps, run='tests/filesystem/linux_floor.py')
    assert _index(steps, run='--relay-wheel') < probe < _index(steps, uses='upload-artifact')
    assert steps[probe]['if'] == "runner.os == 'Linux'"
    assert steps[probe]['env'] == {'BUILD': '${{ steps.package.outputs.linux }}'}
    run = steps[probe]['run']
    assert 'read -r sha _ <<< "$BUILD"' in run
    assert '--network=none' in run and '$RUNNER_TEMP/package:/package:ro' in run
    assert '"$RELAY_LINUX_IMAGE" python3.14 -I -S /probe.py /package "$sha"' in run


def test_native_wheels_are_built_from_one_app_archive(test_workflow):
    call = test_workflow['jobs']['native-build']
    assert call['uses'] == './.github/workflows/native-build.yml'
    assert 'with' not in call, 'the wheels do not depend on which core the tests use'
    workflow = _load(NATIVE_BUILD_WORKFLOW)
    assert call['name'] == workflow['name'] == 'native build'
    jobs = workflow['jobs']
    assert set(jobs) == {'source', 'wheel', 'candidate'}
    assert jobs['wheel']['needs'] == 'source'
    assert jobs['wheel']['strategy']['matrix']['os'] == SUITE_PLATFORMS
    assert jobs['wheel']['strategy']['fail-fast'] is False
    _check_source_archive(workflow)
    _check_wheel_build(workflow)
    _check_build_outputs(workflow)


def _check_source_archive(workflow):
    jobs = workflow['jobs']
    source = _runs(workflow, 'source')
    assert 'scripts/build_release.py --relay-source "$RUNNER_TEMP/control"' in source
    for job in jobs:
        run = _runs(workflow, job)
        assert 'ci_policy.py relay-tools' in run
        assert '--require-hashes -r .github/release-tools.lock -r "$RUNNER_TEMP/hatchling.lock"' in run
    assert 'cargo deny --locked check advisories licenses sources' in source
    assert 'cd ../filesystem' in source
    assert 'cargo deny --locked --config ../relay/deny.toml check advisories licenses sources' in source
    assert jobs['source']['outputs']['digest'] == '${{ steps.source.outputs.digest }}'
    upload, = [s for s in jobs['source']['steps'] if 'actions/upload-artifact' in s.get('uses', '')]
    assert upload['with']['path'] == '${{ runner.temp }}/control'
    assert upload['with']['retention-days'] == 1 and upload['with']['if-no-files-found'] == 'error'
    _source_download(jobs, upload)


def _source_download(jobs, upload):
    steps = jobs['wheel']['steps']
    downloads = {s['with']['name'] for s in steps if 'actions/download-artifact' in s.get('uses', '')}
    assert downloads == {upload['with']['name']}


def _check_wheel_build(workflow):
    jobs = workflow['jobs']
    steps = jobs['wheel']['steps']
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
    assert _index(steps, run='relay_build.py check --relay-only') < compare < package
    assert re.fullmatch(r'quay.io/pypa/manylinux_2_28_x86_64@sha256:[0-9a-f]{64}',
                        jobs['wheel']['env']['RELAY_LINUX_IMAGE'])
    assert '--network=none' in _runs(workflow, 'wheel')


def _check_build_outputs(workflow):
    jobs = workflow['jobs']
    steps = jobs['wheel']['steps']
    package = _index(steps, run='--relay-build')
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
    assert steps[-1]['with']['name'] == 'native-build-${{ matrix.os }}'
    assert steps[-1]['with']['path'] == '${{ runner.temp }}/package'
    assert steps[-1]['with']['retention-days'] == 1 and steps[-1]['with']['if-no-files-found'] == 'error'


def test_only_the_installed_verifier_receives_the_untested_bundle():
    """The candidate exists before the relay tests finish, so no release step may take it."""
    job = _load(NATIVE_BUILD_WORKFLOW)['jobs']['candidate']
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
    verifiers = {RELEASE_PROFILE_WORKFLOW.name, 'published-update.yml'}
    assert named == {NATIVE_BUILD_WORKFLOW.name} | verifiers
    for publishing in ('publish.yml', 'core-publish.yml'):
        called = {str(job.get('uses', '')).rpartition('/')[2] for job in _load(WORKFLOWS / publishing)['jobs'].values()}
        assert not called & verifiers, publishing


def test_relay_jobs_install_the_wheels_the_build_reported(test_workflow):
    call = test_workflow['jobs']['relay']
    assert call['uses'] == './.github/workflows/relay.yml'
    reported = ('source', 'win32', 'linux', 'darwin', 'linux-image')
    assert call['with'] == {
        'core': '${{ needs.preflight.outputs.core }}',
        **{key: '${{ needs.native-build.outputs.' + key + ' }}' for key in reported},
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
    assert downloads == {'native-build-${{ matrix.os }}', 'locked-core-wheels', 'core-${{ matrix.os }}'}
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
    assert 'tests/filesystem/test_file_checker.py' in steps[run]['run']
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
    assert set(downloads) == {'native-source', 'relay-check-*', 'locked-core-wheels', 'core-*-latest'}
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
