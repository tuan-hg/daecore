"""Structural guarantees about the verification and publish workflows.

Remote execution is not always available, and it is never available while
authoring a change. These tests hold the properties that can be decided from
the workflow files alone — the ones whose absence historically converted a real
failure into a green run.

The specific defects being pinned are not hypothetical. The workflow this
replaced ran `daecore-mcp --help || true`, which reports success for an
ImportError, and ran lint, tests, a CLI smoke and a residue scan in one
serialized job, so a lint failure suppressed every later piece of evidence.

What these tests cannot do is prove the workflows run. A structurally valid
workflow that fails on a hosted runner is still a failure, and nothing here
should be read as evidence that Linux or macOS passed.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / '.github' / 'workflows'
TEST_WORKFLOW = WORKFLOWS / 'test.yml'
PUBLISH_WORKFLOW = WORKFLOWS / 'publish.yml'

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
def all_workflows():
    return [(_load(path), path.stem) for path in sorted(WORKFLOWS.glob('*.yml'))]


def _steps(workflow: dict):
    for job_name, job in workflow.get('jobs', {}).items():
        for step in job.get('steps', []) or []:
            yield job_name, step


def test_no_step_converts_a_product_failure_into_success(
    all_workflows,
) -> None:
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
                offenders.append(
                    f'{label}:{job_name}:{step.get("name", "?")} '
                    'sets continue-on-error'
                )
            body = str(step.get('run', ''))
            if '|| true' in body:
                offenders.append(
                    f'{label}:{job_name}:{step.get("name", "?")} uses "|| true"'
                )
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
    for workflow, label in all_workflows:
        assert workflow.get('permissions') == {'contents': 'read'}, label
        for name, job in workflow.get('jobs', {}).items():
            publishes = any('pypi-publish' in str(step.get('uses', '')) for step in job.get('steps', []))
            privileged = bool(job.get('environment')) or any(
                value == 'write' for value in job.get('permissions', {}).values()
            )
            if not (publishes or privileged):
                continue
            assert publishes and privileged, (label, name)
            assert job['permissions'] == {'contents': 'read', 'id-token': 'write'}, (label, name)
            assert 'release' in workflow['on'], (label, name)
            if set(workflow['on']) != {'release'}:
                assert job.get('if') == "github.event_name == 'release'", (label, name)


def test_verification_jobs_are_independent_of_each_other(test_workflow) -> None:
    """One failure must not suppress every other piece of evidence.

    Source and installed tests consume the native wheels from this candidate;
    wheel checks also consume the attested main package. Other checks remain
    independent so a lint failure cannot suppress runtime evidence.
    """
    allowed = {'ci-gate', 'wheel-smoke', 'source-suite', 'architecture'}
    coupled = {
        name: job['needs']
        for name, job in test_workflow['jobs'].items()
        if job.get('needs') and name not in allowed
    }
    assert not coupled, coupled
    assert set(test_workflow['jobs']['wheel-smoke']['needs']) == {'package', 'native'}
    for name in ('source-suite', 'architecture'):
        assert test_workflow['jobs'][name]['needs'] == 'native'


def test_a_single_stable_aggregator_reports_the_verdict(test_workflow) -> None:
    """Branch rules must require a name that does not change with the matrix.

    A matrix job's name embeds its OS and Python version, so requiring one
    directly means the requirement silently lapses the next time the supported
    set changes.
    """
    gate = test_workflow['jobs']['ci-gate']
    assert gate['if'] == 'always()', (
        'the aggregator must run even when an upstream job fails, or a red run '
        'reports no verdict at all'
    )
    needs = set(gate['needs'])
    others = set(test_workflow['jobs']) - {'ci-gate'}
    assert needs == others, (
        f'the aggregator does not cover every job: missing {sorted(others - needs)}'
    )
    body = ' '.join(
        str(step.get('run', '')) for _job, step in _steps(test_workflow)
        if _job == 'ci-gate'
    )
    for outcome in ('failure', 'cancelled', 'skipped'):
        assert outcome in body, (
            f'the aggregator does not treat a {outcome} dependency as a failure'
        )


def test_the_supported_platform_matrix_is_declared(test_workflow) -> None:
    """The wheel check covers every declared operating system and Python.

    This is the cheap check the contract puts on the whole matrix; the
    model-heavy installed scenarios are release-profile work and deliberately
    absent here.
    """
    matrix = test_workflow['jobs']['wheel-smoke']['strategy']['matrix']
    assert set(matrix['os']) == {'ubuntu-latest', 'windows-latest', 'macos-latest'}
    assert set(matrix['python-version']) == {'3.12', '3.13'}
    assert set(
        test_workflow['jobs']['source-suite']['strategy']['matrix']['python-version']
    ) == {'3.12', '3.13'}


def test_the_full_source_suite_installs_its_collection_dependencies(
    test_workflow,
) -> None:
    for job_name in ('source-suite', 'architecture'):
        body = ' '.join(
            str(step.get('run', ''))
            for step in test_workflow['jobs'][job_name]['steps']
        )
        assert '.[dev,eval,training]' in body, (
            f'{job_name} collects tracked tests that import training dependencies'
        )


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


def test_other_platform_build_failures_do_not_skip_available_runtime_checks(test_workflow):
    for name in ('source-suite', 'architecture'):
        assert test_workflow['jobs'][name]['if'] == '${{ !cancelled() }}'
    assert test_workflow['jobs']['wheel-smoke']['if'] == "${{ !cancelled() && needs.package.result == 'success' }}"


def test_main_release_requires_a_public_native_wheel(publish_workflow):
    steps = publish_workflow['jobs']['build']['steps']
    gate = next(i for i, step in enumerate(steps) if '--only-binary=daecore-core' in step.get('run', ''))
    upload = next(i for i, step in enumerate(steps) if 'upload-artifact' in step.get('uses', ''))
    assert gate < upload
    assert steps[gate]['if'] == "github.event_name == 'release'"
    assert '--index-url https://pypi.org/simple' in steps[gate]['run']
    assert 'native/smoke.py' in steps[gate]['run']


def test_verification_never_requests_write_or_publishing_permission(
    test_workflow,
) -> None:
    assert test_workflow['permissions'] == {'contents': 'read'}
    assert not any(
        'environment' in job for job in test_workflow['jobs'].values()
    ), 'a verification job must not be able to enter a publishing environment'


def test_only_a_release_event_can_publish(publish_workflow) -> None:
    """Manual dispatch may build and verify, but must never upload.

    The workflow accepts `workflow_dispatch` so a rehearsal bundle can be built
    from an arbitrary commit. That is only safe while the publishing step is
    conditioned on the release event, because a rehearsal manifest records that
    its own artifacts are not publishable.
    """
    publish_steps = [
        step for _job, step in _steps(publish_workflow)
        if 'pypi-publish' in str(step.get('uses', ''))
    ]
    assert publish_steps, 'no PyPI publishing step found'
    for step in publish_steps:
        assert step.get('if') == "github.event_name == 'release'", (
            'the publishing step is not conditioned on a release event'
        )


def test_publishing_authority_exists_only_in_the_release_only_job(
    publish_workflow,
) -> None:
    assert publish_workflow['permissions'] == {'contents': 'read'}
    privileged = [
        (name, job)
        for name, job in publish_workflow['jobs'].items()
        if job.get('permissions', {}).get('id-token') == 'write'
        or 'environment' in job
    ]
    assert len(privileged) == 1
    name, job = privileged[0]
    assert job.get('if') == "github.event_name == 'release'"
    assert job['permissions'] == {'contents': 'read', 'id-token': 'write'}
    assert any(
        'pypi-publish' in str(step.get('uses', ''))
        for step in job.get('steps', [])
    ), f'{name} holds publishing authority but does not publish'


def test_every_downloaded_custody_bundle_is_verified_before_use(
    test_workflow,
    publish_workflow,
) -> None:
    for workflow, job_name in (
        (test_workflow, 'wheel-smoke'),
        (publish_workflow, 'publish'),
    ):
        steps = workflow['jobs'][job_name]['steps']
        download = next(
            index for index, step in enumerate(steps)
            if 'download-artifact' in str(step.get('uses', ''))
        )
        verify = next(
            index for index, step in enumerate(steps)
            if '--verify-manifest' in str(step.get('run', ''))
        )
        consume = next(
            index for index, step in enumerate(steps)
            if (
                'pip install "$wheel"' in str(step.get('run', ''))
                or 'pypi-publish' in str(step.get('uses', ''))
            )
        )
        assert download < verify < consume


def test_artifacts_are_built_only_by_the_canonical_builder(
    test_workflow, publish_workflow
) -> None:
    """`python -m build` anywhere would produce bytes custody never saw."""
    offenders = []
    for workflow, label in ((test_workflow, 'test'), (publish_workflow, 'publish')):
        for job_name, step in _steps(workflow):
            body = str(step.get('run', ''))
            if re.search(r'python\s+-m\s+build\b', body):
                offenders.append(f'{label}:{job_name}')
    assert not offenders, offenders


def test_the_mcp_entry_point_is_loaded_rather_than_help_probed(
    test_workflow,
) -> None:
    """The replacement for `daecore-mcp --help || true` must actually assert.

    The MCP server exits non-zero on `--help` by design, which is why the old
    step suppressed its status and thereby also suppressed ImportError. Loading
    the entry point proves the same import chain and has a meaningful exit
    status.
    """
    body = ' '.join(
        str(step.get('run', '')) for job, step in _steps(test_workflow)
        if job == 'wheel-smoke'
    )
    assert 'daecore-mcp' in body
    assert 'entry.load()' in body, (
        'the wheel job does not load the console entry points'
    )
    assert '--help' not in body.split('daecore-mcp')[1][:200], (
        'the MCP check reverted to a --help probe'
    )


def test_event_semantics_use_the_internal_validator_not_a_retired_cli(
    test_workflow,
) -> None:
    """CI runs the non-empty writer/reader contract without reviving ``verify``."""
    body = ' '.join(
        str(step.get('run', '')) for job, step in _steps(test_workflow)
        if job == 'architecture'
    )
    assert 'daecore verify' not in body
    assert 'test_current_event_writers_pass_whole_home_verification' in body
    assert 'tests/fixtures/event-home' not in body


def test_native_release_rehearses_a_prerelease_on_testpypi_before_publishing() -> None:
    """One core-v tag: its pre-release rehearses on TestPyPI, its release publishes.

    A manual dispatch holds no publishing authority in either direction, so
    the rehearsal itself runs through the protected release path.
    """
    workflow = _load(WORKFLOWS / 'core-publish.yml')
    assert workflow['on'] == {'release': {'types': ['published', 'released']}}
    jobs = workflow['jobs']
    assert set(jobs) == {'build', 'rehearse', 'publish'}
    assert 'prerelease' in jobs['build']['if'] and repr('released') in jobs['build']['if']
    for name, environment, action, repository in (
        ('rehearse', 'core-rehearsal', repr('published'), 'https://test.pypi.org/legacy/'),
        ('publish', 'core-release', repr('released'), None),
    ):
        job = jobs[name]
        assert job['environment']['name'] == environment
        assert action in job['if'] and 'github.event.release.prerelease' in job['if']
        assert ('!github.event.release.prerelease' in job['if']) == (name == 'publish')
        steps = job['steps']
        download = next(i for i, s in enumerate(steps) if 'download-artifact' in str(s.get('uses', '')))
        verify = next(i for i, s in enumerate(steps) if 'check_release.py' in str(s.get('run', '')))
        upload = next(i for i, s in enumerate(steps) if 'pypi-publish' in str(s.get('uses', '')))
        assert download < verify < upload
        assert steps[upload]['with'].get('repository-url') == repository
        assert steps[upload]['with'].get('skip-existing', False) is (name == 'rehearse'), \
            'a repeated rehearsal tolerates files TestPyPI already holds; a release never does'
