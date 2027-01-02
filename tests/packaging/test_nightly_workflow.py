"""The checks that run outside ci-gate: they test today's build as users get it, and can block nothing."""
from __future__ import annotations

import json
import shlex
import tomllib

import install_agent_app
import relay_matrix
import release_run
from installation_verifier import profiles

from tests.packaging.test_ci_workflow_policy import (
    PUBLISH_WORKFLOW,
    REPO,
    TEST_WORKFLOW,
    WORKFLOWS,
    _index,
    _load,
    _runs,
)

NIGHTLY = _load(WORKFLOWS / 'nightly.yml')
UPDATE = _load(WORKFLOWS / 'published-update.yml')
INSTALL = _load(WORKFLOWS / 'public-install.yml')
AGENTS = _load(WORKFLOWS / 'agent-apps.yml')
MONDAY = '23 7 * * 1'


def _called(name):
    return f'./.github/workflows/{name}'


def test_the_nightly_run_tests_the_newest_main_with_the_released_core():
    assert set(NIGHTLY['on']) == {'schedule', 'workflow_dispatch'}, 'a release commit is checked by hand before its tag'
    crons = [entry['cron'] for entry in NIGHTLY['on']['schedule']]
    assert crons == ['23 7 * * 0,2-6', MONDAY], 'one run a day'
    jobs = NIGHTLY['jobs']
    assert set(jobs) == {'native-build', 'locked-core', 'release-profile', 'metal-profile', 'published-update',
                         'agent-apps', 'core-lint', 'core-crates', 'python-sdk', 'speed', 'public-install'}
    assert jobs['native-build']['uses'] == _called('native-build.yml')
    for name in ('release-profile', 'metal-profile', 'published-update', 'agent-apps'):
        assert set(jobs[name]['needs']) == {'native-build', 'locked-core'}, 'both read what this run built and gathered'


def test_a_nightly_check_never_decides_a_push():
    """A failure here must block no push and no release."""
    called = {job.get('uses') for job in _load(TEST_WORKFLOW)['jobs'].values()}
    assert not called & {_called(name) for name in ('nightly.yml', 'published-update.yml', 'public-install.yml',
                                                    'agent-apps.yml')}


def test_the_full_installation_is_verified_with_each_installer_people_use():
    """The public installers use uv, and a push installs with pipx."""
    profile = _load(WORKFLOWS / 'release-profile.yml')
    assert profile['on']['workflow_call']['inputs']['installer']['default'] == 'pipx'
    assert 'with' not in _load(TEST_WORKFLOW)['jobs']['release-profile']
    assert NIGHTLY['jobs']['release-profile']['uses'] == _called('release-profile.yml')
    assert NIGHTLY['jobs']['release-profile']['with'] == {'installer': 'uv'}
    steps = profile['jobs']['release-profile']['steps']
    run = steps[_index(steps, run='verify_installation.py')]
    assert run['env']['INSTALLER'] == '${{ inputs.installer }}' and '--installer "$INSTALLER"' in run['run']


def test_the_mac_is_also_verified_on_its_gpu():
    profile = _load(WORKFLOWS / 'release-profile.yml')
    inputs = profile['on']['workflow_call']['inputs']
    assert inputs['accelerator']['default'] == 'cpu'
    assert set(json.loads(inputs['runners']['default'])) == set(release_run.PROFILE_RUNNERS)
    metal = NIGHTLY['jobs']['metal-profile']
    assert metal['uses'] == _called('release-profile.yml')
    assert metal['with'] == {'installer': 'uv', 'accelerator': 'metal', 'runners': '["macos-latest"]'}
    steps = profile['jobs']['release-profile']['steps']
    run = steps[_index(steps, run='verify_installation.py')]
    assert run['env']['ACCELERATOR'] == '${{ inputs.accelerator }}' and '--accelerator "$ACCELERATOR"' in run['run']
    # Both runs upload a receipt for the Mac, and GitHub keeps one file per name.
    name = steps[_index(steps, uses='upload-artifact')]['with']['name']
    assert name.endswith("${{ inputs.accelerator != 'cpu' && format('-{0}', inputs.accelerator) || '' }}")


def test_the_newest_agent_apps_start_the_nights_wheel_every_monday():
    caller, job = NIGHTLY['jobs']['agent-apps'], AGENTS['jobs']['app']
    assert caller['if'] == f"github.event_name == 'workflow_dispatch' || github.event.schedule == '{MONDAY}'"
    assert caller['uses'] == _called('agent-apps.yml')
    assert caller['with'] == {'linux': '${{ needs.native-build.outputs.linux }}'}
    assert set(job['strategy']['matrix']['app']) == set(install_agent_app.APPS)
    assert job['strategy']['fail-fast'] is False, 'one app says nothing about another'
    # The apps are third-party programs, so nothing of value may be in reach.
    assert AGENTS['permissions'] == {'contents': 'read'} and 'permissions' not in job
    checkout = next(step for step in job['steps'] if 'actions/checkout' in step.get('uses', ''))
    assert checkout['with'] == {'persist-credentials': False}
    text = (WORKFLOWS / 'agent-apps.yml').read_text(encoding='utf-8')
    assert 'secrets' not in text and 'github.token' not in text
    steps = job['steps']
    install = _index(steps, run='install_agent_app.py "$APP" "$RUNNER_TEMP/app" "$RUNNER_TEMP/readers.json"')
    drill = _index(steps, run='tests/relay/contract/host_readers.py')
    assert install < drill
    for option in ('--host-readers="$RUNNER_TEMP/readers.json"', '--relay-wheel="$RELAY_WHEEL"',
                   '--relay-wheel-sha256="$WHEEL_SHA"', '--relay-tools="$RUNNER_TEMP/tools"'):
        assert option in steps[drill]['run']


def test_the_core_is_linted_where_each_part_compiles():
    job = NIGHTLY['jobs']['core-lint']
    assert set(job['strategy']['matrix']['os']) == set(release_run.PROFILE_RUNNERS)
    (step,) = [step for step in job['steps'] if 'run' in step]
    assert step['working-directory'] == 'core'
    assert step['run'].rstrip().endswith(
        'cargo clippy --locked --all-targets -- -D clippy::correctness -D clippy::suspicious -D clippy::perf')


def test_the_cores_crates_are_checked_with_the_pinned_tool_for_its_systems():
    (step,) = [step for step in NIGHTLY['jobs']['core-crates']['steps'] if 'run' in step]
    source = next(step for step in _load(WORKFLOWS / 'native-build.yml')['jobs']['source']['steps']
                  if 'cargo deny' in step.get('run', ''))
    assert step['env'] == source['env'], 'one version of cargo-deny'
    assert 'cargo deny --locked --config ../.github/core-deny.toml check licenses sources' in step['run']
    core, relay = (tomllib.loads((REPO / name).read_text(encoding='utf-8')) for name in ('.github/core-deny.toml', 'relay/deny.toml'))
    assert core['graph'] == relay['graph'] and core['sources'] == relay['sources']


def test_the_sdk_is_checked_as_a_package_on_the_oldest_python_it_supports():
    job = NIGHTLY['jobs']['python-sdk']
    package = tomllib.loads((REPO / 'sdk/python/pyproject.toml').read_text(encoding='utf-8'))['project']
    matrix, steps = job['strategy']['matrix'], job['steps']
    assert set(matrix['os']) == set(release_run.PROFILE_RUNNERS)
    assert package['requires-python'] == f'>={matrix["python"][0]}' and package['dependencies'] == []
    types, check = _index(steps, run='python -m mypy'), _index(steps, run='sdk/python/smoke.py')
    assert _index(steps, run='hatchling build') < check == types + 2
    assert steps[types + 1]['with'] == {'python-version': '${{ matrix.python }}'}
    assert '--require-hashes -r .github/mypy.lock' in steps[types]['run'] and 'if' not in steps[types]
    assert 'pip install --no-index "$RUNNER_TEMP"/dist/*.whl' in steps[check]['run']


def test_the_speed_check_reads_the_receipts_of_pushes():
    job = NIGHTLY['jobs']['speed']
    assert job['permissions'] == {'contents': 'read', 'actions': 'read'} and 'needs' not in job
    (step,) = [step for step in job['steps'] if 'run' in step]
    assert step['run'] == 'python scripts/compare_speed.py --repo "$GITHUB_REPOSITORY"'


# --- the published update ----------------------------------------------------

def test_every_system_updates_from_each_release_the_script_names():
    assert set(UPDATE['on']) == {'workflow_call'}
    earlier, update = UPDATE['jobs']['earlier-releases'], UPDATE['jobs']['update']
    fetch = earlier['steps'][_index(earlier['steps'], run='release_run.py update-baselines')]
    assert earlier['outputs'] == {'versions': f'${{{{ steps.{fetch["id"]}.outputs.versions }}}}'}
    assert earlier['permissions'] == {'contents': 'read', 'actions': 'read'}, 'an earlier build is read from its run'
    assert NIGHTLY['jobs']['published-update']['permissions'] == earlier['permissions'], 'a caller must grant it'
    matrix = update['strategy']['matrix']
    assert set(matrix['os']) == set(release_run.PROFILE_RUNNERS)
    assert matrix['from'] == '${{ fromJSON(needs.earlier-releases.outputs.versions) }}'
    assert update['needs'] == 'earlier-releases' and update['strategy']['fail-fast'] is False
    # GitHub refuses an empty matrix, and a build with nothing to update from has one.
    upload = earlier['steps'][_index(earlier['steps'], uses='upload-artifact')]
    assert update['if'] == "needs.earlier-releases.outputs.versions != '[]'"
    assert upload['if'] == f"steps.{fetch['id']}.outputs.versions != '[]'"


def test_the_update_starts_from_the_fetched_release_and_ends_at_this_runs_build():
    earlier, steps = UPDATE['jobs']['earlier-releases']['steps'], UPDATE['jobs']['update']['steps']
    upload = earlier[_index(earlier, uses='upload-artifact')]['with']
    downloads = {step['with']['name']: step['with']['path'] for step in steps if 'download-artifact' in step.get('uses', '')}
    assert downloads == {'release-candidate': 'dist', 'locked-core-wheels': 'locked-core', upload['name']: 'earlier-releases'}
    assert '--dest earlier-releases' in _runs(UPDATE, 'earlier-releases') and upload['path'] == 'earlier-releases/'
    run = steps[_index(steps, run='verify_installation.py')]
    assert run['env']['FROM'] == 'earlier-releases/${{ matrix.from }}'
    assert f'--profile {profiles.PUBLISHED} --installer uv' in run['run']
    command = shlex.split(run['run'].rpartition('"${verify[@]}"')[2].replace('\\\n', ' '))
    options = dict(zip(command[::2], command[1::2], strict=True))
    assert options == {
        '--baseline-manifest': '$FROM/release-custody.json', '--baseline-dependency-wheel': '$earlier_core',
        '--manifest': f'dist/{relay_matrix.CANDIDATE_FILENAME}', '--dependency-wheel': '$core',
        '--receipt': '$RUNNER_TEMP/published-update/update-receipt.json',
    }
    assert '--core-dir "$FROM/core"' in run['run'] and '--core-dir locked-core' in run['run']
    # A new program may be refused the key an older one stored, and setup refuses a Linux without a keyring.
    assert 'macOS) verify+=(--macos-keychain)' in run['run']
    assert 'Linux) verify=(dbus-run-session -- "${verify[@]}" --linux-keyring)' in run['run']
    keyring = _index(steps, run='gnome-keyring')
    assert steps[keyring]['if'] == "runner.os == 'Linux'" and keyring < steps.index(run)


def test_a_failed_update_leaves_what_it_printed():
    steps = UPDATE['jobs']['update']['steps']
    keep = _index(steps, run='installation-verifier/tooling/diagnostics')
    assert steps[keep]['if'] == 'failure()', 'a step without it is skipped exactly when the job fails'
    assert _index(steps, run='verify_installation.py') < keep < _index(steps, uses='upload-artifact')
    assert steps[_index(steps, uses='upload-artifact')]['if'] == '${{ !cancelled() }}'


# --- the public install ------------------------------------------------------

def test_each_system_installs_the_release_once_pypi_serves_it():
    publish = _load(PUBLISH_WORKFLOW)['jobs']
    caller = publish['public-install']
    assert caller['uses'] == NIGHTLY['jobs']['public-install']['uses'] == _called('public-install.yml')
    # Without its own condition the job is skipped whenever `publish` is, as in a rehearsal.
    assert caller['needs'] == 'publish' and 'if' not in caller
    assert caller['with'] == {'version': '${{ needs.publish.outputs.version }}'}
    assert publish['publish']['outputs'] == {'version': '${{ steps.version.outputs.version }}'}
    assert 'with' not in NIGHTLY['jobs']['public-install'], 'the nightly run takes the newest release'
    job = INSTALL['jobs']['first-setup']
    assert set(job['strategy']['matrix']['os']) == set(release_run.PROFILE_RUNNERS)


def test_linux_gets_the_private_desktop_session_its_keyring_needs():
    steps = INSTALL['jobs']['first-setup']['steps']
    run = steps[_index(steps, run='check_public_install.py')]
    assert run['env'] == {'VERSION': '${{ inputs.version }}'}
    assert 'python scripts/check_public_install.py --version "$VERSION"' in run['run']
    assert 'if [[ "$RUNNER_OS" == Linux ]]; then check=(dbus-run-session -- "${check[@]}"); fi' in run['run']
    assert steps[_index(steps, run='gnome-keyring')]['if'] == "runner.os == 'Linux'"
