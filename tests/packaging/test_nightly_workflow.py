"""The checks that run outside ci-gate: they test today's build as users get it, and can block nothing."""
from __future__ import annotations

import re

from tests.packaging.test_ci_workflow_policy import (
    TEST_WORKFLOW,
    WORKFLOWS,
    _index,
    _load,
)

NIGHTLY = _load(WORKFLOWS / 'nightly.yml')


def _called(name):
    return f'./.github/workflows/{name}'


def test_the_nightly_run_tests_the_newest_main_with_the_released_core():
    assert set(NIGHTLY['on']) == {'schedule', 'workflow_dispatch'}
    (entry,) = NIGHTLY['on']['schedule']
    assert re.fullmatch(r'\d+ \d+ \* \* \*', entry['cron'])
    jobs = NIGHTLY['jobs']
    assert set(jobs) == {'native-build', 'locked-core', 'release-profile'}
    assert jobs['native-build']['uses'] == _called('native-build.yml')
    assert set(jobs['release-profile']['needs']) == {'native-build', 'locked-core'}, 'it reads what this run built'


def test_a_nightly_check_never_decides_a_push():
    """A failure here must block no push and no release."""
    called = {job.get('uses') for job in _load(TEST_WORKFLOW)['jobs'].values()}
    assert _called('nightly.yml') not in called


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
