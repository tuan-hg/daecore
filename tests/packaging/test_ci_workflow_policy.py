"""Structural guarantees about the verification and publish workflows.

Remote execution is not always available, and it is never available while
authoring a change. These tests hold the properties that can be decided from
the workflow files alone: the ones whose absence historically converted a real
failure into a green run, and the shape of the tiers the project pays for.

The tiers are deliberate. Every push proves lint, the structural contracts,
the smoke gate and the attested wheel, and the whole suite on Windows; every
supported platform and Python is exercised on a release candidate; the compiled
core is rebuilt only when its inputs change.

What these tests cannot do is prove the workflows run. A structurally valid
workflow that fails on a hosted runner is still a failure, and nothing here
should be read as evidence that any platform passed.
"""
from __future__ import annotations

import ast
import re
import tomllib
from fnmatch import fnmatchcase
from pathlib import Path

import ci_policy
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO / '.github' / 'workflows'
TEST_WORKFLOW = WORKFLOWS / 'tests.yml'
PUBLISH_WORKFLOW = WORKFLOWS / 'publish.yml'
CORE_PUBLISH_WORKFLOW = WORKFLOWS / 'core-publish.yml'
CORE_BUILD_WORKFLOW = WORKFLOWS / 'core-build.yml'
DEPENDABOT = REPO / '.github' / 'dependabot.yml'
PYTEST_CLASS_PATTERNS = tomllib.loads((REPO / 'pyproject.toml').read_text(encoding='utf-8'))[
    'tool'
]['pytest']['ini_options']['python_classes']

SUPPORTED_PYTHONS = {'3.12', '3.13', '3.14'}
# The newest Python every dependency publishes wheels for (operator ruling, 2026-11-03).
DEFAULT_PYTHON = '3.14'
ALL_PLATFORMS = ['ubuntu-latest', 'windows-latest', 'macos-latest', 'macos-15-intel']
# What every push builds and tests (operator ruling, 2026-10-28); the Intel
# macOS runner stays release-only.
TESTED_PLATFORMS = ['ubuntu-latest', 'windows-latest', 'macos-latest']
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
            assert job['permissions'] == {'contents': 'read', 'id-token': 'write'}, (label, name)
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


def test_verification_artifacts_expire_after_the_job_handoff(test_workflow, core_build_workflow):
    assert test_workflow['jobs']['core']['with']['artifact-retention-days'] == 1
    uploads = [step for _, step in _steps(test_workflow)
               if 'actions/upload-artifact@' in step.get('uses', '')]
    assert uploads and all(step['with']['retention-days'] == 1 for step in uploads)
    option = core_build_workflow['on']['workflow_call']['inputs']['artifact-retention-days']
    assert option['type'] == 'number' and option['default'] == 0
    core_uploads = [step for _, step in _steps(core_build_workflow)
                      if 'actions/upload-artifact@' in step.get('uses', '')]
    assert core_uploads and all(step['with']['retention-days'] == '${{ inputs.artifact-retention-days || 0 }}'
                                  for step in core_uploads)


def test_every_downloaded_custody_bundle_is_verified_before_use(test_workflow, publish_workflow) -> None:
    for workflow, job_name in (
        (test_workflow, 'wheel'),
        (publish_workflow, 'wheel-smoke'),
        (publish_workflow, 'rehearse'),
        (publish_workflow, 'publish'),
    ):
        steps = workflow['jobs'][job_name]['steps']
        download = next(
            index for index, step in enumerate(steps)
            if 'download-artifact' in str(step.get('uses', '')) and 'release-custody' in str(step.get('with', {}))
        )
        verify = _index(steps, run='--verify-manifest')
        consume = next(
            index for index, step in enumerate(steps)
            if 'pip install' in str(step.get('run', '')) and '"$wheel"' in str(step.get('run', ''))
            or 'pypi-publish' in str(step.get('uses', ''))
        )
        assert download < verify < consume, job_name


def test_console_entry_points_are_loaded_rather_than_help_probed(test_workflow, publish_workflow) -> None:
    """The MCP server exits non-zero on `--help` by design, so a `--help` probe
    would need its status suppressed and thereby also suppress an ImportError.
    Loading the entry point proves the same import chain with a meaningful
    exit status."""
    for workflow, job_name in ((test_workflow, 'wheel'), (publish_workflow, 'wheel-smoke')):
        body = _runs(workflow, job_name)
        assert 'daecore-mcp' in body and 'entry.load()' in body, job_name
        assert '--help' not in body.split('daecore-mcp')[1][:200], job_name


def test_installed_document_checks_run_after_the_attested_wheel_install(test_workflow, publish_workflow):
    for workflow, job_name in ((test_workflow, 'wheel'), (publish_workflow, 'wheel-smoke')):
        steps = workflow['jobs'][job_name]['steps']
        install = 'pip install "$wheel"' if job_name == 'wheel' else '--only-binary=daecore-core "$wheel"'
        assert _index(steps, run=install) < _index(steps, run='scripts/check_document_formats.py')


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

def test_every_push_tests_every_platform_and_the_whole_suite_on_windows(test_workflow) -> None:
    """Every push proves the contracts on each tested platform and the whole
    suite on Windows, in shards that together leave nothing out.

    Windows and macOS joined Linux on every push by operator ruling on
    2026-10-28, though their minutes bill at a multiple of the Linux rate, and
    the whole suite replaced its nightly run by ruling on 2026-11-04. Only the
    contracts and suite jobs leave Linux.
    """
    assert set(test_workflow['on']) == {'push', 'pull_request', 'schedule', 'workflow_dispatch'}
    assert test_workflow['on']['schedule'] == [{'cron': '0 6 * * 1'}]
    assert not (WORKFLOWS / 'full-suite.yml').exists(), 'the whole suite runs in the per-push workflow'
    jobs = test_workflow['jobs']
    assert set(jobs) == {'core', 'lint', 'contracts', 'suite', 'package', 'wheel', 'ci-gate'}
    suite = jobs['suite']
    assert suite['runs-on'] == 'windows-latest'
    assert suite['strategy']['fail-fast'] is False
    assert [part['arguments'] for part in suite['strategy']['matrix']['include']] == [
        *(f'--phases main --shard {shard}/4' for shard in range(1, 5)), '--phases eval,perf',
    ]
    assert '--workers 4 ${{ matrix.arguments }}' in _runs(test_workflow, 'suite')
    contracts = jobs['contracts']
    assert contracts['runs-on'] == '${{ matrix.os }}'
    assert contracts['strategy'] == {'fail-fast': False, 'matrix': {
        'os': TESTED_PLATFORMS, 'python': [DEFAULT_PYTHON],
        'include': [{'os': 'ubuntu-latest', 'python': python}
                    for python in sorted(SUPPORTED_PYTHONS - {DEFAULT_PYTHON})],
    }}
    for name, job in jobs.items():
        if 'uses' in job or name in {'contracts', 'suite'}:
            continue
        assert job['runs-on'] == 'ubuntu-latest', name
        assert 'strategy' not in job, name


def test_the_default_python_is_the_one_ci_tests_and_the_guides_install(test_workflow) -> None:
    """An installation follows the guides, so CI must prove that same Python.

    Every system runs the default on each push; Linux covers the rest of the
    range at the lowest rate, and the whole suite and the wheel check use it.
    """
    def installed(steps):
        return next(step['with']['python-version'] for step in steps
                    if str(step.get('uses', '')).startswith('actions/setup-python'))

    assert installed(test_workflow['jobs']['suite']['steps']) == DEFAULT_PYTHON
    assert installed(test_workflow['jobs']['wheel']['steps']) == DEFAULT_PYTHON
    assert installed(test_workflow['jobs']['contracts']['steps']) == '${{ matrix.python }}'
    assert '--managed-python --python "${{ matrix.python }}"' in _runs(test_workflow, 'contracts')
    for guide in ('README.md', 'docs/quickstart.md'):
        assert f'uv tool install --python {DEFAULT_PYTHON} daecore' in (REPO / guide).read_text(encoding='utf-8')


def test_full_verification_waits_for_preflight_and_its_required_artifacts(test_workflow) -> None:
    """Cheap failures stop expensive work; independent full-tier jobs still run.

    Preflight owns the coverage decision. After it succeeds, a failed platform
    build must not suppress evidence from the other platforms or packaging.
    """
    allowed = {
        'core': {'lint'},
        'package': {'lint'},
        'contracts': {'lint', 'core'},
        'suite': {'lint', 'core'},
        'wheel': {'lint', 'package', 'core'},
    }
    coupled = {
        name: set([job['needs']] if isinstance(job['needs'], str) else job['needs'])
        for name, job in test_workflow['jobs'].items()
        if job.get('needs') and name != 'ci-gate'
    }
    assert coupled == allowed, coupled
    selected = "!cancelled() && needs.lint.result == 'success' && needs.lint.outputs.coverage == 'full'"
    for name in ('core', 'package', 'contracts', 'suite'):
        assert test_workflow['jobs'][name]['if'] == '${{ ' + selected + ' }}'
    assert test_workflow['jobs']['wheel']['if'] == '${{ ' + selected + " && needs.package.result == 'success' }}"
    steps = test_workflow['jobs']['contracts']['steps']
    install = steps[_index(steps, run=".[dev]'")]
    smoke = steps[_index(steps, run='-m smoke')]
    assert install['id'] == 'dependencies'
    assert smoke['if'] == "${{ !cancelled() && steps.dependencies.outcome == 'success' }}"


def test_a_single_stable_aggregator_reports_the_verdict(test_workflow) -> None:
    """Branch rules must require a name that does not change with the matrix."""
    gate = test_workflow['jobs']['ci-gate']
    assert gate['if'] == 'always()', (
        'the aggregator must run even when an upstream job fails, or a red run reports no verdict at all'
    )
    others = set(test_workflow['jobs']) - {'ci-gate'}
    assert set(gate['needs']) == others, f'the aggregator does not cover every job: missing {sorted(others - set(gate["needs"]))}'
    assert others == ci_policy.FULL_JOBS | {'lint'}, 'the gate would refuse every run, but only on a hosted runner'
    verdict = next(step for step in gate['steps'] if 'ci_policy.py gate' in step.get('run', ''))
    assert verdict['env'] == {'CI_NEEDS': '${{ toJSON(needs) }}'}
    # test_ci_policy.py exercises failures, cancellation, missing results and
    # required versus deliberately skipped jobs through this same owner.


def test_verification_never_requests_write_or_publishing_permission(test_workflow) -> None:
    assert test_workflow['permissions'] == {'contents': 'read'}
    assert not any('environment' in job for job in test_workflow['jobs'].values()), (
        'a verification job must not be able to enter a publishing environment'
    )


def test_lint_covers_the_workflow_files(test_workflow) -> None:
    """Six runs in August 2026 never started on an invalid workflow file."""
    body = _runs(test_workflow, 'lint')
    assert 'actionlint' in body and 'ruff check' in body


def test_lint_installs_the_ruff_range_the_project_declares(test_workflow) -> None:
    """A second copy of Ruff's range in the workflow kept linting with an older
    release after the project adopted a newer one."""
    body = _runs(test_workflow, 'lint')
    assert 'ci_policy.py tooling' in body
    assert 'pip install -r "$RUNNER_TEMP/preflight.txt"' in body
    assert 'ruff>' not in body and 'ruff<' not in body
    # The tooling-output test compares actual requirements with pyproject.toml.


def test_preflight_runs_metadata_checks_and_resolves_only_the_light_tier(test_workflow) -> None:
    lint = test_workflow['jobs']['lint']
    assert lint['outputs'] == {'coverage': '${{ steps.policy.outputs.coverage }}'}
    checkout = next(step for step in lint['steps'] if step.get('uses', '').startswith('actions/checkout@'))
    assert checkout['with']['fetch-depth'] == 2
    plan = next(step for step in lint['steps'] if step.get('id') == 'policy')
    assert plan['run'] == 'python scripts/ci_policy.py plan'
    assert 'if' not in plan
    constraints = next(step for step in lint['steps'] if '--confcutdir' in step.get('run', ''))
    assert 'if' not in constraints
    for check in ('test_ci_policy.py', 'test_model_transfer_dependencies.py',
                  'test_cpu_onnx_runtime_matches_the_execution_profile_contract',
                  'test_compiled_core_is_one_pinned_runtime_dependency'):
        assert check in constraints['run']
    resolution = next(step for step in lint['steps'] if 'uv pip compile' in step.get('run', ''))
    assert resolution['if'] == "steps.policy.outputs.coverage == 'light'"
    for argument in ('ci_policy.py requirements', '--only-binary :all:', '--python-version "$python"',
                     '--python-platform x86_64-unknown-linux-gnu'):
        assert argument in resolution['run']
    assert f"for python in {' '.join(sorted(SUPPORTED_PYTHONS))}; do" in resolution['run']


def test_the_contract_job_installs_only_what_collection_needs(test_workflow) -> None:
    """Marker filtering happens after collection, so every test module is
    imported here. The research extras are not installed: the evaluation
    conftest leaves the modules that need them uncollected, which keeps
    roughly 750 MB out of a job that runs almost none of their tests."""
    body = _runs(test_workflow, 'contracts')
    assert ".[dev]'" in body
    for absent in ('torch', 'eval,training', 'download.pytorch.org'):
        assert absent not in body, f'the contracts job still installs {absent}'
    # The contract selection is a marker, so a test keeps its CI coverage when
    # a layout change moves it.
    assert re.search(r'pytest tests -m ci\b', body)
    assert 'daecore verify' not in body and 'tests/fixtures/event-home' not in body
    assert re.search(r'pytest tests/ -m smoke', body)


# Test modules outside tests/architecture and tests/packaging that the
# contracts job selects through their own `pytest.mark.ci`, by file name so a
# move keeps them: a lost mark would silently drop them from every push.
CI_MARKED_MODULES = frozenset({
    'test_backup_encrypted_cleanup.py',
    'test_check_doc_links.py',
    'test_contracts_catalog.py',
    'test_corpus_date.py',
    'test_labeler.py',
    'test_dense_codes.py',
    'test_diagnostics.py',
    'test_doc_lint.py',
    'test_document_extraction.py',
    'test_document_extraction_admission.py',
    'test_document_extraction_build.py',
    'test_durable_file.py',
    'test_encrypted_open.py',
    'test_encrypted_schema.py',
    'test_entry_capture.py',
    'test_entry_containment.py',
    'test_environment.py',
    'test_gen_env_vars_doc.py',
    'test_gen_mcp_doc.py',
    'test_gen_settings_doc.py',
    'test_generated_reference.py',
    'test_handoff_environment.py',
    'test_lexical.py',
    'test_maintenance_family_hash.py',
    'test_meta_store.py',
    'test_outdated_runtime_gate.py',
    'test_projection_outbox_retry_policy.py',
    'test_projection_transactions.py',
    'test_public_voice_contract.py',
    'test_reader_admission.py',
    'test_repeatable_install_recipe.py',
    'test_runtime_custody.py',
    'test_search_atoms.py',
    'test_semconv.py',
    'test_setup_render_relay_stability.py',
    'test_shared_generations.py',
    'test_sqlite_identity.py',
    'test_subprocess_policies.py',
    'test_update_convergence.py',
    'test_execution_state.py',
    'test_lifecycle_gate.py',
    'test_memory_state.py',
    'test_process_memory.py',
})


def _is_ci_mark(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        node = node.func
    return isinstance(node, ast.Attribute) and ast.unparse(node) == 'pytest.mark.ci'


def _applies_ci_mark(tree: ast.Module) -> bool:
    """True where pytest applies ``pytest.mark.ci``: ``pytestmark`` or a test's decorator.

    A mark bound to any other name, or decorating a helper, selects nothing.
    """
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if any(isinstance(target, ast.Name) and target.id == 'pytestmark' for target in targets):
            marks = value.elts if isinstance(value, ast.List | ast.Tuple) else [value]
            if any(_is_ci_mark(mark) for mark in marks):
                return True
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
               and any(fnmatchcase(node.name, pattern) for pattern in PYTEST_CLASS_PATTERNS)]
    tests = [
        node for scope in (tree.body, *(cls.body for cls in classes)) for node in scope
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith('test')
    ]
    return any(_is_ci_mark(decorator) for test in (*classes, *tests) for decorator in test.decorator_list)


@pytest.mark.parametrize(('source', 'applied'), [
    ('import pytest\npytestmark = pytest.mark.ci\n', True),
    ("import pytest\npytestmark = [pytest.mark.usefixtures('x'), pytest.mark.ci]\n", True),
    ('import pytest\npytestmark: list = [pytest.mark.ci]\n', True),
    ('import pytest\n@pytest.mark.ci\ndef test_one():\n    pass\n', True),
    ('import pytest\nclass TestGroup:\n    @pytest.mark.ci\n    def test_one(self):\n        pass\n', True),
    ('import pytest\n@pytest.mark.ci\nclass TestGroup:\n    def test_one(self):\n        pass\n', True),
    ('import pytest\nclass GroupTests:\n    @pytest.mark.ci\n    def test_one(self):\n        pass\n', True),
    ('import pytest\n@pytest.mark.ci\nclass GroupTests:\n    def test_one(self):\n        pass\n', True),
    ('import pytest\npytestmark = pytest.mark.ci()\n', True),
    ('import pytest\n@pytest.mark.ci()\ndef test_one():\n    pass\n', True),
    ('import pytest\nmarks = pytest.mark.ci\n', False),
    ('import pytest\n@pytest.mark.ci\ndef helper():\n    pass\n', False),
    ('import pytest\n@pytest.mark.ci\nclass Helper:\n    def test_one(self):\n        pass\n', False),
], ids=['pytestmark', 'pytestmark-list', 'annotated', 'test', 'test-method', 'test-class',
        'suffix-method', 'suffix-class', 'pytestmark-call', 'decorator-call', 'other-name', 'helper', 'helper-class'])
def test_a_ci_mark_counts_only_where_pytest_applies_it(source, applied) -> None:
    assert _applies_ci_mark(ast.parse(source)) is applied


def test_the_contract_modules_keep_their_ci_mark() -> None:
    marked_directories = {REPO / 'tests' / 'architecture', REPO / 'tests' / 'packaging'}
    marked = set()
    for path in (REPO / 'tests').rglob('test_*.py'):
        if marked_directories.intersection(path.parents) or '__pycache__' in path.parts:
            continue
        text = path.read_text(encoding='utf-8')
        if 'mark.ci' in text and _applies_ci_mark(ast.parse(text)):
            marked.add(path.name)
    assert marked == CI_MARKED_MODULES


@pytest.mark.parametrize(('module', 'test_name'), [
    ('observability/test_semconv.py', 'test_current_event_writers_pass_whole_home_verification'),
    ('retrieval/test_corpus_date.py', 'test_real_git_preserves_exact_special_filenames'),
    ('core/test_subprocess_policies.py', 'test_capture_cancellation_cleans_group_after_leader_exit'),
])
def test_named_event_and_platform_contracts_run_in_ci(module, test_name) -> None:
    tree = ast.parse((REPO / 'tests' / module).read_text(encoding='utf-8'))
    contract = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == test_name
    )
    assert 'pytest.mark.ci' in {ast.unparse(decorator) for decorator in contract.decorator_list}


def test_packaging_tests_carry_the_ci_marker(request) -> None:
    """tests/packaging/conftest.py marks this whole directory for the contracts job."""
    assert request.node.get_closest_marker('ci') is not None


def test_core_builds_every_tested_platform(test_workflow, core_build_workflow) -> None:
    """Every push builds the compiled core for exactly the platforms the
    contracts job tests, and every platform by default, which is what a
    release calls.

    Until 2026-10-28 a push built Windows only when core sources changed.
    Now every tested platform needs its wheel on every push; wheels are cached
    by their exact core build inputs, so an unchanged core still costs no build.
    """
    core = test_workflow['jobs']['core']
    assert core['uses'] == './.github/workflows/core-build.yml'
    assert yaml.safe_load(core['with']['platforms']) == TESTED_PLATFORMS
    assert core['needs'] == 'lint'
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
    assert steps[rust]['if'] == "matrix.os == 'ubuntu-latest' && steps.wheels.outputs.cache-hit != 'true'"
    assert steps[rust]['working-directory'] == 'core'
    metadata = tomllib.loads((REPO / 'core' / 'pyproject.toml').read_text(encoding='utf-8'))
    assert metadata['tool']['cibuildwheel']['test-command'] == 'python {package}/smoke.py'
    for index in (build, save):
        assert steps[index]['if'] == "steps.wheels.outputs.cache-hit != 'true'"
    assert steps[save]['with']['key'] == '${{ steps.wheels.outputs.cache-primary-key }}'
    assert not any(
        str(step.get('uses', '')).startswith('actions/cache@') and step.get('with', {}).get('path') == 'core-wheels'
        for step in steps
    ), 'the wheel set must never be saved by a post-job hook'
    assert 'CIBW_ENVIRONMENT_PASS_LINUX' in steps[build]['env']
    assert 'CIBW_ENVIRONMENT_LINUX' not in steps[build]['env'], 'that variable replaces the cargo PATH entry'


# --- The release tier ----------------------------------------------------------

@pytest.mark.parametrize(('workflow_path', 'prefix', 'package'), [
    (PUBLISH_WORKFLOW, 'v', 'daecore'),
    (CORE_PUBLISH_WORKFLOW, 'core-v', 'daecore-core'),
])
def test_a_prerelease_rehearses_on_testpypi_and_reads_itself_back(workflow_path, prefix, package) -> None:
    """One tag: its pre-release rehearses on TestPyPI, its release publishes.

    The read-back downloads the exact version alone from TestPyPI, compares
    its digest with the wheel this run attested, and only then installs it:
    TestPyPI hosts unrelated uploads under real package names.
    """
    workflow = _load(workflow_path)
    assert workflow['on'] == {'release': {'types': ['published', 'released']}}
    jobs = workflow['jobs']
    assert {'build', 'rehearse', 'publish'} <= set(jobs)
    assert f"startsWith(github.event.release.tag_name, '{prefix}')" in jobs['build']['if']
    assert 'prerelease' in jobs['build']['if'] and repr('released') in jobs['build']['if']
    scope = 'core-' if package == 'daecore-core' else ''
    environments = {'rehearse': f'{scope}testpypi', 'publish': f'{scope}pypi'}
    for name, action, repository in (('rehearse', 'published', 'https://test.pypi.org/legacy/'), ('publish', 'released', None)):
        job = jobs[name]
        assert job['environment']['name'] == environments[name]
        assert repr(action) in job['if'] and 'github.event.release.prerelease' in job['if']
        assert ('!github.event.release.prerelease' in job['if']) == (name == 'publish')
        steps = job['steps']
        upload = _index(steps, uses='pypi-publish')
        assert steps[upload]['with'].get('repository-url') == repository
        assert steps[upload]['with'].get('skip-existing', False) is (name == 'rehearse'), (
            'a repeated rehearsal tolerates files TestPyPI already holds; a release never does'
        )
    steps = jobs['rehearse']['steps']
    upload = _index(steps, uses='pypi-publish')
    readback = _index(steps, run='test.pypi.org/simple/')
    assert upload < readback
    body = steps[readback]['run']
    assert '--no-deps' in body and f'"{package}==$version"' in body
    assert 'hashlib.sha256' in body and 'exit 1' in body
    assert 'extra-index-url' not in body, 'a second index would let TestPyPI resolve a dependency'


def test_the_release_candidate_is_exercised_on_every_supported_platform_and_python(publish_workflow) -> None:
    job = publish_workflow['jobs']['wheel-smoke']
    assert set(job['strategy']['matrix']['os']) == {'ubuntu-latest', 'windows-latest', 'macos-latest'}
    assert set(job['strategy']['matrix']['python-version']) == SUPPORTED_PYTHONS
    for name in ('rehearse', 'publish'):
        assert set(publish_workflow['jobs'][name]['needs']) == {'build', 'wheel-smoke'}
    body = _runs(publish_workflow, 'wheel-smoke')
    assert '--index-url https://pypi.org/simple --only-binary=daecore-core' in body
    assert 'core/smoke.py' in body


def test_the_core_release_builds_every_platform(core_publish_workflow) -> None:
    build = core_publish_workflow['jobs']['build']
    assert build['uses'] == './.github/workflows/core-build.yml'
    assert 'with' not in build, 'a release builds the default, complete platform set'


# --- Dependency updates -------------------------------------------------------------

def test_module_scope_research_imports_have_collection_guards() -> None:
    """Lean CI must not import tests whose required research dependencies are absent."""
    evaluation_tests = REPO / 'tests' / 'eval'
    tree = ast.parse((evaluation_tests / 'conftest.py').read_text(encoding='utf-8'))
    declaration = next(
        node.value for node in tree.body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == '_OPTIONAL_DEPENDENCIES'
                for target in node.targets)
    )
    dependencies = ast.literal_eval(declaration)
    missing = []
    for path in evaluation_tests.glob('test_*.py'):
        imports = set()
        for node in ast.parse(path.read_text(encoding='utf-8')).body:
            if isinstance(node, ast.Import):
                imports.update(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split('.')[0])
        missing.extend(f'{path.name}: {module}' for module in imports & dependencies.keys()
                       if path.name not in dependencies[module])
    assert not missing, f'unguarded module-scope research imports: {sorted(missing)}'


def test_every_smoke_test_the_contracts_job_skips_is_declared_here() -> None:
    """A smoke test the verification tier does not run must be named.

    The contracts job installs no research extras, so the evaluation conftest
    leaves the modules needing them uncollected. A file that is never visited
    cannot trip the root conftest's zero-collection guard, so losing a smoke
    test that way would be silent. Pinning the intersection makes it an edit:
    marking a test in an excluded module, or excluding a module that holds
    one, fails here until the decision is recorded.
    """
    conftest = REPO / 'tests' / 'eval' / 'conftest.py'
    excluded = {
        node.value
        for node in ast.walk(ast.parse(conftest.read_text(encoding='utf-8')))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.endswith('.py')
    }
    assert excluded, 'the evaluation conftest no longer names any module'
    carries_smoke = {
        path.name
        for path in (REPO / 'tests' / 'eval').glob('test_*.py')
        if 'pytest.mark.smoke' in path.read_text(encoding='utf-8')
    }
    assert not excluded & carries_smoke, (
        'continuous integration would skip an evaluation smoke test; '
        'excluding one needs its own decision'
    )


def test_dependency_updates_arrive_monthly_and_grouped() -> None:
    """One grouped pull request per ecosystem per month bounds what the
    per-push tier runs for; security updates are governed separately. ONNX
    Runtime alone arrives apart: it lands only with a newly qualified reranker
    score mapping, so it must not hold back the Python group."""
    config = yaml.safe_load(DEPENDABOT.read_text(encoding='utf-8'))
    assert config['version'] == 2
    updates = config['updates']
    assert {entry['package-ecosystem'] for entry in updates} == {'pip', 'cargo', 'github-actions'}
    for entry in updates:
        assert entry['schedule'] == {'interval': 'monthly'}, entry
        (group,) = entry['groups'].values()
        apart = {'exclude-patterns': ['onnxruntime']} if entry['package-ecosystem'] == 'pip' else {}
        assert group == {'patterns': ['*'], **apart}, entry
