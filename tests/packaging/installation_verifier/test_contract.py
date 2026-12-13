"""Focused tests for the installation verifier's own guarantees.

A verifier is only worth its receipt if its isolation and its comparisons are
themselves tested. Two failure modes matter more than the rest: a sandbox that
leaks into the operator's state, and a comparison that reports "identical"
because it never looked. Both are silent — a leaking run still prints a verdict,
and a blind comparison still prints a member count.

These tests do not start a daemon, install a wheel, or download a model. They
exercise the environment allow-list, the sentinel containment rule, the receipt
contract, and the payload comparison against deliberately corrupted inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from installation_verifier import (
    checkpoint_restore,
    daemon_lifecycle,
    doctor_readback,
    equivalence,
    host_wiring,
    lifecycle,
    measurements,
    memory_readback,
    receipt,
    runner,
    sandbox,
    tooling,
)


@pytest.fixture
def box(tmp_path, monkeypatch):
    """A sandbox rooted under the test's own temp directory."""
    monkeypatch.setattr(sandbox, 'SANDBOX_BASE', tmp_path / 'dt')
    made = sandbox.create()
    yield made
    # Some tests deliberately corrupt the sentinel so that cleanup refuses; the
    # refusal is the assertion, and pytest's own tmp_path reclaims the tree.
    try:
        if made.root.exists():
            sandbox.remove(made)
    except sandbox.SandboxError:
        pass


# --- payload comparison -----------------------------------------------------

def _members() -> dict[str, str]:
    return {'daecore/__init__.py': 'a' * 64, '_daecore_entry.py': 'b' * 64}


@pytest.mark.parametrize(('holds', 'status', 'detail'), [
    ({'pid': 42}, receipt.STATUS_PASSED, 'it held'),
    (None, receipt.STATUS_FAILED, 'it did not'),
])
def test_one_check_records_the_sentence_of_its_own_outcome(holds, status, detail):
    recorded = []
    drive = SimpleNamespace(record=lambda name, **fields: recorded.append((name, fields)))

    verdict = runner.check(drive, 'step', holds, passed='it held', failed='it did not', data={'key': 1})

    assert verdict is bool(holds)
    assert recorded == [('step', {'status': status, 'detail': detail, 'data': {'key': 1}})]


@pytest.mark.parametrize(('stdout', 'expected'), [
    ('{"ok": true}', {'ok': True}),
    ('{}', {}),
    ('[1]', None),
    ('7', None),
    ('not json', None),
    ('', None),
    (None, None),
])
def test_only_a_printed_json_object_counts_as_an_answer(stdout, expected):
    assert runner.json_object(SimpleNamespace(stdout=stdout)) == expected


def test_verifier_digest_binds_its_source_test_support(tmp_path, monkeypatch, verify_installation):
    scripts = tmp_path / 'scripts'
    support = tmp_path / 'src/daecore'
    inputs = [scripts / 'verify_installation.py', scripts / 'build_release.py',
              scripts / 'installation_verifier/runner.py', support / 'testing/launch.py',
              support / 'held_lock.py', support / 'lifecycle_gate.py',
              support / 'relay_support/identity.py', tmp_path / 'tests/_helpers/extracted_documents.py']
    for path in inputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'# original\n')
    monkeypatch.setattr(verify_installation, '__file__', str(inputs[0]))
    original = verify_installation.verifier_closure_sha256()
    for path in inputs:
        path.write_bytes(b'# changed\n')
        assert verify_installation.verifier_closure_sha256() != original, path
        path.write_bytes(b'# original\n')
    (tmp_path / 'README.md').write_bytes(b'unrelated documentation\n')
    assert verify_installation.verifier_closure_sha256() == original


@pytest.mark.parametrize(('weak', 'crash_at', 'expected'), [
    (True, None, True), (False, None, False), (False, 'selected', True),
])
def test_runner_admits_only_test_commands_without_replacing_the_launcher(
    box, tmp_path, monkeypatch, weak, crash_at, expected,
):
    from daecore.testing.launch import TEST_LAUNCH_ENV, activate, admitted

    observed = []

    def child(command, **kwargs):
        observed.append((command, kwargs['env']))
        with monkeypatch.context() as child_environment:
            child_environment.delenv(TEST_LAUNCH_ENV, raising=False)
            if TEST_LAUNCH_ENV in kwargs['env']:
                child_environment.setenv(TEST_LAUNCH_ENV, kwargs['env'][TEST_LAUNCH_ENV])
            assert admitted() is expected
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr(runner.subprocess, 'run', child)
    with activate(tmp_path) as admission:
        drive = runner.Runner(box, _receipt(tmp_path, roles=box.roles()),
                              allow_weak_encryption=weak, test_admission=admission)
        assert drive.run('status', crash_at=crash_at).ok
    command, environment = observed[0]
    assert command == (str(box.daecore_exe), 'status')
    assert ('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK' in environment) is weak
    assert environment.get('DAECORE_CRASHPOINT') == (f'drill:{crash_at}' if crash_at else None)
    assert 'PYTHONPATH' not in environment
    if expected:
        monkeypatch.setenv(TEST_LAUNCH_ENV, environment[TEST_LAUNCH_ENV])
        assert not admitted()


@pytest.mark.parametrize('budget', [None, 300])
def test_a_start_budget_reaches_every_child_and_degrades_the_run(
    box, tmp_path, monkeypatch, verify_installation, budget,
):
    observed = []
    monkeypatch.setattr(runner.subprocess, 'run', lambda command, **kwargs: observed.append(kwargs['env'])
                        or SimpleNamespace(returncode=0, stdout='', stderr=''))
    drive = runner.Runner(box, _receipt(tmp_path, roles=box.roles()))
    verify_installation._apply_start_budget(drive, budget)
    assert drive.run('status').ok
    expected = None if budget is None else str(budget)
    assert observed[0].get('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC') == observed[0].get('DAECORE_SPAWN_TIMEOUT') == expected
    written = tmp_path / 'receipt.json'
    steps = json.loads(written.read_text(encoding='utf-8'))['steps'] if written.exists() else []
    # A run that waited longer than the product would proves less, so its receipt can never pass.
    assert [step['status'] for step in steps if step['name'] == 'start_budget_override'] == (
        [] if budget is None else [receipt.STATUS_DEGRADED])


def test_background_child_uses_isolated_environment_and_is_reaped_on_failure(box, tmp_path):
    import time

    import psutil

    drive = runner.Runner(box, _receipt(tmp_path, roles=box.roles()))
    ready = box.root / 'background-ready.json'
    script = (
        "import os, json, time, psutil; from pathlib import Path; "
        f"partial = Path({str(ready)!r} + '.partial'); "
        "partial.write_text(json.dumps(dict(environment=dict(os.environ), "
        "pid=os.getpid(), created=psutil.Process().create_time()))); "
        # The rename publishes the report whole, so this test never reads it half written.
        f"os.replace(partial, {str(ready)!r}); time.sleep(30)"
    )
    actual = None
    try:
        with pytest.raises(RuntimeError, match='proof failed'):
            with drive.background_python(script, python=Path(sys.executable), stderr=box.root / 'background.log') as child:
                deadline = time.monotonic() + 15
                while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
                assert ready.exists()
                observed = json.loads(ready.read_text())
                actual = psutil.Process(observed['pid'])
                assert actual.create_time() == observed['created']
                assert actual.pid == child.pid, 'the owned process must be the script interpreter'
                environment = observed['environment']
                assert environment['DAECORE_HOME'] == str(box.home)
                # Each platform redirects its own profile variable.
                assert environment['USERPROFILE' if os.name == 'nt' else 'HOME'] == str(box.profile)
                assert 'PYTHONPATH' not in environment
                raise RuntimeError('proof failed')
        assert child.poll() is not None
        # Windows can keep listing an exited process while another program
        # holds a handle to it, so ask for its exit rather than its listing.
        try:
            actual.wait(timeout=5)
        except psutil.TimeoutExpired:
            pytest.fail('terminating a redirector must not leave the interpreter alive')
    finally:
        # A broken implementation must not leak the negative control itself.
        if actual is not None and actual.is_running():
            actual.terminate()
            actual.wait(timeout=10)


def test_dependency_wheels_are_captured_and_bound_for_both_installers(box, tmp_path, monkeypatch):
    wheel = tmp_path / 'daecore_core-0.1.0-py3-none-any.whl'
    with ZipFile(wheel, 'w') as archive:
        archive.writestr('daecore_core-0.1.0.dist-info/METADATA', 'Name: daecore-core\nVersion: 0.1.0\n')
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    book = _receipt(tmp_path, roles=box.roles())
    drive = runner.Runner(box, book)
    drive.bind_dependency_wheels([wheel])
    wheel.write_bytes(b'changed external source')
    observed = []

    def child(command, **kwargs):
        observed.append(kwargs['env'])
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr(runner.subprocess, 'run', child)
    drive.run('update')
    host_wiring.setup_installed(drive, '--accelerator', 'cpu')
    constraint = box.root / 'candidate-dependencies' / 'constraints.txt'
    assert observed[0]['PIP_CONSTRAINT'] == observed[0]['UV_CONSTRAINT'] == constraint.as_uri()
    # A command that reinstalls the installed bytes by path runs without the pin.
    assert 'PIP_CONSTRAINT' not in observed[1] and 'UV_CONSTRAINT' not in observed[1]
    captured = box.root / 'candidate-dependencies' / wheel.name
    assert hashlib.sha256(captured.read_bytes()).hexdigest() == digest
    assert constraint.read_text().strip() == f'daecore-core @ {captured.as_uri()}#sha256={digest}'
    book.close()


@pytest.mark.parametrize('name,metadata_name', [('daecore', 'daecore'), ('example', 'unrelated')])
def test_dependency_override_cannot_replace_main_artifact_or_lie_about_identity(box, tmp_path, name, metadata_name):
    wheel = tmp_path / f'{name}-1.0-py3-none-any.whl'
    with ZipFile(wheel, 'w') as archive:
        archive.writestr(f'{name}-1.0.dist-info/METADATA', f'Name: {metadata_name}\nVersion: 1.0\n')
    book = _receipt(tmp_path, roles=box.roles())
    with pytest.raises(ValueError):
        runner.Runner(box, book).bind_dependency_wheels([wheel])
    assert not (box.root / 'candidate-dependencies').exists()
    book.close()


def test_update_dependencies_keep_both_artifacts_and_switch_only_future_children(box, tmp_path, monkeypatch):
    book = _receipt(tmp_path, roles=box.roles())
    drive = runner.Runner(box, book)
    observed = []

    def child(command, **kwargs):
        observed.append(kwargs['env'])
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr(runner.subprocess, 'run', child)
    digests = {}
    for role in ('baseline', 'candidate'):
        directory = tmp_path / role
        directory.mkdir()
        wheel = directory / 'daecore_core-0.1.0-py3-none-any.whl'
        with ZipFile(wheel, 'w') as archive:
            archive.writestr('daecore_core-0.1.0.dist-info/METADATA', 'Name: daecore-core\nVersion: 0.1.0\n')
            archive.writestr('daecore_core/identity', role)
        digests[role] = hashlib.sha256(wheel.read_bytes()).hexdigest()
        drive.bind_dependency_wheels([wheel], artifact_role=role)
        drive.run('version')
    for position, role in enumerate(('baseline', 'candidate')):
        captured = box.root / f'{role}-dependencies' / wheel.name
        assert hashlib.sha256(captured.read_bytes()).hexdigest() == digests[role]
        constraint = captured.parent / 'constraints.txt'
        assert observed[position]['PIP_CONSTRAINT'] == observed[position]['UV_CONSTRAINT'] == constraint.as_uri()
        assert book.payload['artifact'][f'{role}_dependency_wheels'][0]['sha256'] == digests[role]
    drive.bind_dependency_wheels([])
    drive.run('version')
    assert 'PIP_CONSTRAINT' not in observed[-1] and 'UV_CONSTRAINT' not in observed[-1]
    book.close()


def test_identical_inventories_compare_equal() -> None:
    assert equivalence.compare('l', _members(), 'r', _members()).identical


def test_a_dropped_member_is_reported_not_tolerated() -> None:
    right = _members()
    del right['_daecore_entry.py']

    result = equivalence.compare('wheel', _members(), 'installed', right)

    assert not result.identical
    assert result.missing_from_right == ('_daecore_entry.py',)


def test_an_added_member_is_reported() -> None:
    right = _members()
    right['daecore/stowaway.py'] = 'c' * 64

    result = equivalence.compare('wheel', _members(), 'installed', right)

    assert not result.identical
    assert result.unexpected_in_right == ('daecore/stowaway.py',)


def test_one_changed_byte_is_reported_as_a_digest_mismatch() -> None:
    right = _members()
    right['daecore/__init__.py'] = 'd' * 64

    result = equivalence.compare('wheel', _members(), 'installed', right)

    assert not result.identical
    assert result.digest_mismatches and 'daecore/__init__.py' in result.digest_mismatches[0]


def test_manifest_members_normalize_into_wheel_coordinates(tmp_path) -> None:
    """The source archive keeps `src/`; the wheel lays the payload at its root.

    Without this normalization the two archives compare as entirely disjoint —
    which is what the first run of this verifier actually reported.
    """
    manifest = tmp_path / 'custody.json'
    manifest.write_text(
        json.dumps({
            'artifacts': {
                'sdist': {
                    'members': [
                        {'path': 'src/daecore/__init__.py', 'sha256': 'a' * 64},
                        {'path': 'src/_daecore_entry.py', 'sha256': 'b' * 64},
                        {'path': 'README.md', 'sha256': 'e' * 64},
                        {'path': 'docs/quickstart.md', 'sha256': 'f' * 64},
                    ]
                },
                'wheel': {
                    'members': [
                        {'path': 'daecore/__init__.py', 'sha256': 'a' * 64},
                        {'path': '_daecore_entry.py', 'sha256': 'b' * 64},
                        {'path': 'daecore-0.2.0.dist-info/RECORD', 'sha256': 'c' * 64},
                    ]
                },
            }
        }),
        encoding='utf-8',
    )

    sdist = equivalence.manifest_payload(manifest, 'sdist')
    wheel = equivalence.manifest_payload(manifest, 'wheel')

    assert sdist == wheel == _members()


def test_artifact_resolution_refuses_a_manifest_custody_never_validated(
    tmp_path,
    verify_installation,
) -> None:
    packages = tmp_path / 'packages'
    packages.mkdir()
    wheel = packages / 'daecore-9.9.9-py3-none-any.whl'
    sdist = packages / 'daecore-9.9.9.tar.gz'
    wheel.write_bytes(b'not a wheel')
    sdist.write_bytes(b'not a source archive')
    manifest = tmp_path / 'release-custody.json'
    manifest.write_text(
        json.dumps({
            'artifacts': {
                'wheel': {
                    'filename': wheel.name,
                    'size': wheel.stat().st_size,
                    'sha256': hashlib.sha256(wheel.read_bytes()).hexdigest(),
                },
                'sdist': {
                    'filename': sdist.name,
                    'size': sdist.stat().st_size,
                    'sha256': hashlib.sha256(sdist.read_bytes()).hexdigest(),
                },
            },
        }),
        encoding='utf-8',
    )

    with pytest.raises(SystemExit, match='custody manifest'):
        verify_installation._resolve_artifacts(manifest)


@pytest.mark.parametrize('omitted', ['build input', 'runtime module'])
def test_a_baseline_is_bound_by_its_custody_not_by_the_candidates_contents(
    tmp_path, monkeypatch, build_release, verify_installation, omitted,
) -> None:
    from tests.packaging.test_release_custody import RUNTIME_PAYLOAD, SDIST_METADATA, make_bundle

    # Released before the candidate required this content.
    if omitted == 'build input':
        monkeypatch.delitem(SDIST_METADATA, 'scripts/relay_bundle.py')
        packages, payload = make_bundle(build_release, tmp_path)
        refusal = 'wheel build inputs'
    else:
        packages, payload = make_bundle(build_release, tmp_path, payload={
            name: data for name, data in RUNTIME_PAYLOAD.items() if name != 'daecore/relay_support/protocol.py'
        })
        refusal = 'missing required release payload'
    manifest = tmp_path / 'release-custody.json'
    manifest.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(SystemExit, match=refusal):
        verify_installation._resolve_artifacts(manifest)
    wheel, sdist, _ = verify_installation._resolve_artifacts(manifest, baseline=True)
    assert wheel.parent == sdist.parent == packages
    with sdist.open('ab') as handle:
        handle.write(b'tamper')
    with pytest.raises(SystemExit, match='SHA-256'):
        verify_installation._resolve_artifacts(manifest, baseline=True)


def test_receipt_artifact_facts_bind_manifest_source_and_release_disposition(
    tmp_path,
    verify_installation,
) -> None:
    manifest = tmp_path / 'release-custody.json'
    manifest.write_bytes(b'canonical manifest bytes\n')
    payload = {
        'builder_contract': 'daecore-release-custody/1',
        'manifest_version': 1,
        'package': {'version': '9.9.9'},
        'source': {'revision': 'a' * 40, 'dirty': True},
        'release': {
            'production_eligible': False,
            'release_tag': None,
        },
        'artifacts': {
            'wheel': {'sha256': 'b' * 64},
            'sdist': {'sha256': 'c' * 64},
        },
        'runtime_payload': {'identity': 'd' * 64},
    }

    facts = verify_installation._artifact_digests(
        payload,
        manifest_path=manifest,
    )

    assert facts == {
        'builder_contract': 'daecore-release-custody/1',
        'manifest_version': 1,
        'package_version': '9.9.9',
        'source_revision': 'a' * 40,
        'source_dirty': True,
        'production_eligible': False,
        'release_tag': None,
        'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'wheel_sha256': 'b' * 64,
        'sdist_sha256': 'c' * 64,
        'runtime_payload_identity': 'd' * 64,
    }


# --- receipt contract -------------------------------------------------------

def _receipt(tmp_path, roles=None) -> receipt.Receipt:
    return receipt.Receipt(
        path=tmp_path / 'receipt.json',
        profile='test',
        run_id='r1',
        started_at='2026-08-19T00:00:00Z',
        roles=roles or {},
    )


@pytest.mark.parametrize('blocked_attempts', [1, 5])
def test_receipt_replace_retries_brief_windows_readers_but_reports_denied_writes(
    tmp_path, monkeypatch, blocked_attempts,
):
    book = _receipt(tmp_path)
    book.flush()
    before = (tmp_path / 'receipt.json').read_bytes()
    replace = receipt.os.replace
    attempts = []

    def observed_replace(source, target):
        attempts.append(True)
        if len(attempts) <= blocked_attempts:
            error = PermissionError('receipt is being read')
            error.winerror = 32
            raise error
        return replace(source, target)

    monkeypatch.setattr(receipt.os, 'replace', observed_replace)
    monkeypatch.setattr(receipt.time, 'sleep', lambda _seconds: None)
    try:
        if blocked_attempts == 5:
            with pytest.raises(PermissionError):
                book.finish(finished_at='2026-08-19T00:00:01Z')
            assert (tmp_path / 'receipt.json').read_bytes() == before
            staged, = tmp_path.glob('.receipt.json.*.staged')
            assert json.loads(staged.read_text())['finished_at'] == '2026-08-19T00:00:01Z'
        else:
            book.finish(finished_at='2026-08-19T00:00:01Z')
            assert json.loads((tmp_path / 'receipt.json').read_text(encoding='utf-8')) == book.payload
        assert len(attempts) == min(blocked_attempts + 1, 5)
    finally:
        book.close()


def test_sandbox_paths_are_replaced_by_role_names(tmp_path) -> None:
    # A role is an absolute path, and what counts as absolute is the running
    # platform's answer: a Windows-shaped literal is a relative name elsewhere.
    home = tmp_path / 'abc' / 'home'
    book = _receipt(tmp_path, roles={str(home): 'sandbox_home'})

    assert book.redact(f'store at {home / "projects"}') == (
        f'store at <sandbox_home>{os.sep}projects'
    )


def test_profile_label_cannot_smuggle_an_operator_path(tmp_path) -> None:
    book = receipt.Receipt(
        path=tmp_path / 'receipt.json',
        profile=f'local:{Path.home()}',
        run_id='r1',
        started_at='2026-08-19T00:00:00Z',
        roles={},
    )

    assert str(Path.home()) not in json.dumps(book.payload)
    assert book.operator_path_leaks() == [str(Path.home())]


def test_the_longest_role_wins_so_a_prefix_cannot_mask_it(tmp_path) -> None:
    """`sandbox_root` prefixes every other role and must not swallow them."""
    root = tmp_path / 'abc'
    home = root / 'home'
    book = _receipt(
        tmp_path,
        roles={str(root): 'sandbox_root', str(home): 'sandbox_home'},
    )

    assert book.redact(str(home)) == '<sandbox_home>'


def test_an_operator_path_in_the_receipt_is_reported(tmp_path) -> None:
    book = _receipt(tmp_path)
    book.step(receipt.Step(name='leaky', status='passed', detail=str(Path.home())))

    assert book.operator_path_leaks()


def test_a_role_pointed_at_the_operator_cannot_hide_a_leak(tmp_path) -> None:
    """Redaction runs first, and one role is operator-supplied.

    A future caller can still supply a bad role map. Aimed inside the operator's
    own tree it would rewrite exactly the paths the scan exists to find, so the
    scan reads the raw text at record time rather than the sealed payload.
    """
    operator_models = Path.home() / '.daecore' / 'models'
    book = _receipt(tmp_path, roles={str(operator_models): 'sandbox_models'})

    book.step(
        receipt.Step(name='m', status='passed', detail=f'cache at {operator_models}')
    )

    assert book.operator_path_leaks() == [str(Path.home())]


def test_a_verified_run_root_under_an_operator_parent_is_not_a_false_leak(
    tmp_path,
) -> None:
    operator_parent = tmp_path / 'operator-profile'
    run_root = operator_parent / 'verifier' / 'runs' / 'abc123'
    run_root.mkdir(parents=True)
    book = receipt.Receipt(
        path=tmp_path / 'receipt.json',
        profile='quick',
        run_id='abc123',
        started_at='2026-08-27T00:00:00Z',
        roles={str(run_root): 'sandbox_root'},
        operator_roots=(str(operator_parent),),
        trusted_roots=(str(run_root),),
    )
    book.step(receipt.Step(
        name='sandbox', status='passed', detail=str(run_root / 'home'),
    ))

    assert book.operator_path_leaks() == []
    assert book.payload['steps'][0]['detail'] == f'<sandbox_root>{os.sep}home'
    book.close()


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows path comparison')
def test_operator_path_detection_is_case_insensitive(tmp_path) -> None:
    operator_root = tmp_path / 'Mixed Case Root'
    operator_root.mkdir()
    book = receipt.Receipt(
        path=tmp_path / 'receipt.json',
        profile='quick',
        run_id='case1',
        started_at='2026-08-27T00:00:00Z',
        roles={},
        operator_roots=(str(operator_root),),
    )
    book.step(receipt.Step(
        name='case-leak', status='passed', detail=str(operator_root).swapcase(),
    ))

    assert str(operator_root.resolve()) in book.operator_path_leaks()
    book.close()


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows short paths')
def test_operator_path_detection_recognises_short_names(
    tmp_path,
    monkeypatch,
) -> None:
    operator_root = Path(r'C:\Users\Long Profile Name')
    short = r'C:\Users\LONGPR~1'
    monkeypatch.setattr(
        receipt,
        '_windows_path_aliases',
        lambda path: {str(path), short} if path == operator_root else {str(path)},
    )
    book = receipt.Receipt(
        path=tmp_path / 'receipt.json',
        profile='quick',
        run_id='short1',
        started_at='2026-08-27T00:00:00Z',
        roles={},
        operator_roots=(str(operator_root),),
    )
    book.step(receipt.Step(
        name='short-leak', status='passed', detail=str(Path(short) / 'private'),
    ))

    assert str(operator_root) in book.operator_path_leaks()
    book.close()


def test_path_redaction_keeps_the_literal_spelling_of_a_resolved_root(
    tmp_path,
    monkeypatch,
) -> None:
    literal = tmp_path / 'public-link'
    target = tmp_path / 'private-target'
    original_resolve = Path.resolve

    def resolve(path, *args, **kwargs):
        if path == literal:
            return target
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', resolve)

    spellings = receipt._path_spellings(literal)

    assert str(literal) in spellings
    assert str(target) in spellings


def test_a_path_inside_the_checkout_is_reported_as_a_leak(tmp_path) -> None:
    """The escape this scan was added for wrote into the working tree.

    On a host where the checkout is not under the home directory, scanning only
    the profile would call that run clean.
    """
    book = _receipt(tmp_path)
    book.step(
        receipt.Step(
            name='w',
            status='passed',
            detail=str(sandbox.repository_root() / 'pip' / 'http-v2'),
        )
    )

    assert str(sandbox.repository_root()) in book.operator_path_leaks()


@pytest.mark.parametrize('suffix', ['-run', '_old', '.old', '+old'])
def test_an_operator_root_never_stands_for_a_sibling_that_extends_its_name(tmp_path, suffix) -> None:
    root = str(tmp_path / 'checkout')
    named = f'{root}{suffix}{os.sep}private.txt'

    for text in (named, json.dumps(named)):
        assert receipt._operator_paths_in(text, roots=(root,)) == set(), text
    assert receipt._redact_operator_paths(named, roots=(root,)) == named


@pytest.mark.parametrize('sentence', [
    '{root}', '{root}{sep}pip', 'it ended at {root}.', 'failed ({root}).', 'failed [{root}]; retry',
    '"{root}", then', 'PATH={root};elsewhere', '{root}>daecore update', 'HOME={root}|more', 'cd {root}&& run',
    'at {root}.;next', '{root}=value', '{root}<input', '{root}*.log', 'is it {root}?',
])
def test_an_operator_root_is_named_wherever_its_name_ends(tmp_path, sentence) -> None:
    root = str(tmp_path / 'checkout')
    text = sentence.format(root=root, sep=os.sep)

    for form in (text, json.dumps(text)):
        assert receipt._operator_paths_in(form, roots=(root,)) == {root}, form
    assert root not in receipt._redact_operator_paths(text, roots=(root,))


@pytest.mark.parametrize('suffix', ['-run', '_old', '.old', '+old', ' old', "'old", 'é'])
def test_a_trusted_root_never_exempts_a_path_beside_it(tmp_path, suffix) -> None:
    operator = str(tmp_path / 'operator')
    trusted = f'{operator}{os.sep}sandbox'
    beside = f'{trusted}{suffix}'
    named = f'{beside}{os.sep}private.txt'

    for text in (named, json.dumps(named)):
        # Neither the operator root it lies in nor a root of its own is hidden.
        assert receipt._operator_paths_in(text, roots=(operator,), trusted_roots=(trusted,)) == {operator}, text
        assert receipt._operator_paths_in(text, roots=(beside,), trusted_roots=(trusted,)) == {beside}, text


@pytest.mark.parametrize('sentence', [
    '{trusted}{sep}x', '{trusted}', 'removed {trusted}.', '{trusted} was removed', '(see {trusted}).',
    'PATH={trusted};C:{sep}Windows',
])
def test_a_trusted_root_exempts_its_own_paths(tmp_path, sentence) -> None:
    operator = str(tmp_path / 'operator')
    trusted = f'{operator}{os.sep}sandbox'
    text = sentence.format(trusted=trusted, sep=os.sep)

    for form in (text, json.dumps(text)):
        assert receipt._operator_paths_in(form, roots=(operator,), trusted_roots=(trusted,)) == set(), form


@pytest.mark.parametrize('steps', [
    ('..', '..'), ('child', '..', '..'), ('.', '..'), ('', '..'),
])
@pytest.mark.parametrize('sep', ['\\', '/'])
def test_a_trusted_root_never_exempts_a_path_that_steps_out_of_it(tmp_path, steps, sep) -> None:
    operator = str(tmp_path / 'operator')
    trusted = f'{operator}{os.sep}sandbox'
    named = trusted + sep + sep.join((*steps, 'Documents', 'notes.txt'))

    for text in (named, json.dumps(named)):
        assert receipt._operator_paths_in(text, roots=(operator,), trusted_roots=(trusted,)) == {operator}, text


def test_a_leaking_receipt_cannot_finish_as_passed(tmp_path) -> None:
    book = _receipt(tmp_path)
    book.step(receipt.Step(name='ok', status=receipt.STATUS_PASSED))
    book.step(receipt.Step(name='leaky', status='passed', detail=str(Path.home())))

    assert book.finish(finished_at='2026-08-19T00:01:00Z') == receipt.STATUS_FAILED


def test_command_content_and_output_never_enter_the_receipt(box, tmp_path) -> None:
    private_text = 'synthetic-private-utterance-9261'
    book = _receipt(tmp_path, roles=box.roles())
    drive = runner.Runner(box, book)
    outcome = runner.Outcome(
        command=(str(box.daecore_exe), 'remember', private_text),
        returncode=2,
        stdout='',
        stderr=f'could not write {private_text}',
        duration_ms=12.5,
    )

    drive.step('memory_write', outcome)

    encoded = json.dumps(book.payload)
    assert private_text not in encoded
    evidence = book.payload['steps'][-1]['data']
    assert evidence['operation'] == 'remember'
    assert evidence['argument_count'] == 1
    assert len(evidence['argv_sha256']) == 64
    assert len(evidence['output_sha256']) == 64


def test_open_claims_apply_the_same_path_redaction_as_steps(tmp_path) -> None:
    book = _receipt(tmp_path)
    book.open_claim(
        name='blocked',
        status=receipt.STATUS_NOT_RUN,
        reason=f'could not use {Path.home() / "private-cache"}',
    )

    assert str(Path.home()) not in json.dumps(book.payload)
    assert book.operator_path_leaks() == [str(Path.home())]


def test_an_obligation_that_produced_no_data_lowers_the_verdict(tmp_path) -> None:
    """A gap in the evidence is not a clean run."""
    book = _receipt(tmp_path)
    book.step(receipt.Step(name='ok', status=receipt.STATUS_PASSED))
    book.open_claim(
        name='measurement:recall_warm',
        status=receipt.STATUS_NOT_RUN,
        reason='no index was published',
    )

    assert book.finish(finished_at='2026-08-19T00:01:00Z') == receipt.STATUS_DEGRADED


def test_an_undriven_required_obligation_prevents_a_clean_verdict(tmp_path) -> None:
    """Naming missing release evidence does not satisfy it."""
    book = _receipt(tmp_path)
    book.step(receipt.Step(name='ok', status=receipt.STATUS_PASSED))
    book.open_claim(
        name='measurement:daemon_restart',
        status=receipt.STATUS_UNDRIVEN,
        reason='this profile defines no scenario that drives it',
    )

    assert book.finish(finished_at='2026-08-19T00:01:00Z') == receipt.STATUS_DEGRADED


def test_a_later_duplicate_cannot_overwrite_a_failed_required_scenario(
    tmp_path,
) -> None:
    book = receipt.Receipt(
        path=tmp_path / 'receipt.json',
        profile='release',
        required_scenarios=('required-boundary',),
        run_id='duplicate',
        started_at='2026-08-27T00:00:00Z',
        roles={},
    )
    book.step(receipt.Step(
        name='required-boundary', status=receipt.STATUS_FAILED,
    ))
    book.step(receipt.Step(
        name='required-boundary', status=receipt.STATUS_PASSED,
    ))

    assert book.finish(finished_at='2026-08-27T00:01:00Z') == receipt.STATUS_FAILED
    assert book.payload['scenario_coverage']['unsatisfied'] == ['required-boundary']
    book.close()


def test_two_runs_cannot_own_the_same_explicit_receipt_path(tmp_path) -> None:
    path = tmp_path / 'receipt.json'
    first = receipt.Receipt(
        path=path,
        profile='quick',
        run_id='first',
        started_at='2026-08-27T00:00:00Z',
        roles={},
    )
    try:
        with pytest.raises(receipt.ReceiptError, match='another verifier run'):
            receipt.Receipt(
                path=path,
                profile='quick',
                run_id='second',
                started_at='2026-08-27T00:00:01Z',
                roles={},
            )
        assert json.loads(path.read_text(encoding='utf-8'))['run_id'] == 'first'
    finally:
        first.close()


def test_an_unapproved_measurement_stays_open_rather_than_passing(tmp_path) -> None:
    """Deriving a threshold from the run that produced the numbers is not a gate."""
    book = _receipt(tmp_path)

    row = book.measure(
        name='refresh',
        unit='ms',
        samples=[10.0, 20.0, 30.0],
        threshold=None,
        threshold_source='no approved limit',
        cost_class='cold',
    )

    assert row['verdict'] == 'open'
    assert row['threshold'] is None


def test_an_approved_threshold_is_applied_to_p95(tmp_path) -> None:
    book = _receipt(tmp_path)

    passing = book.measure(
        name='recall', unit='ms', samples=[100.0] * 10,
        threshold=3000.0, threshold_source='canon', cost_class='warm',
    )
    failing = book.measure(
        name='recall_slow', unit='ms', samples=[100.0] * 9 + [9000.0],
        threshold=3000.0, threshold_source='canon', cost_class='warm',
    )

    assert passing['verdict'] == 'passed'
    assert failing['verdict'] == 'failed'


def test_an_empty_sample_set_is_not_run_rather_than_passed(tmp_path) -> None:
    """A measurement that never produced a sample must not read as a pass."""
    book = _receipt(tmp_path)

    row = book.measure(
        name='recall', unit='ms', samples=[],
        threshold=3000.0, threshold_source='canon', cost_class='warm',
    )

    assert row['verdict'] == receipt.STATUS_NOT_RUN
    assert row['p95'] is None


def test_an_unjudged_empty_measurement_is_still_not_run(tmp_path) -> None:
    """The emptiness is tested before the threshold.

    With no approved limit the row would otherwise read `open` — the same word
    a clean measurement carries — so every sample failing would be
    indistinguishable from a measurement nobody set a limit for.
    """
    book = _receipt(tmp_path)

    row = book.measure(
        name='status', unit='ms', samples=[],
        threshold=None, threshold_source='no approved limit', cost_class='warm',
    )

    assert row['verdict'] == receipt.STATUS_NOT_RUN
    assert book.finish(finished_at='2026-08-19T00:01:00Z') != receipt.STATUS_PASSED


def test_the_receipt_is_readable_after_every_step(tmp_path) -> None:
    """A run killed part-way must still leave its last completed boundary."""
    book = _receipt(tmp_path)
    book.step(receipt.Step(name='first', status='passed'))

    written = json.loads((tmp_path / 'receipt.json').read_text(encoding='utf-8'))

    assert written['schema'] == receipt.SCHEMA
    assert [row['name'] for row in written['steps']] == ['first']


def test_one_failed_step_decides_the_verdict(tmp_path) -> None:
    book = _receipt(tmp_path)
    book.step(receipt.Step(name='ok', status=receipt.STATUS_PASSED))
    book.step(receipt.Step(name='bad', status=receipt.STATUS_FAILED))

    assert book.finish(finished_at='2026-08-19T00:01:00Z') == receipt.STATUS_FAILED


def test_percentiles_report_observations_that_actually_happened(tmp_path) -> None:
    """Nearest-rank, so every reported value traces to one real run."""
    samples = [float(value) for value in range(1, 101)]

    assert receipt.percentile(samples, 0.50) == 50.0
    assert receipt.percentile(samples, 0.95) == 95.0
    assert receipt.percentile(samples, 0.99) == 99.0
    assert receipt.percentile([], 0.95) is None


def test_receipt_construction_failure_reclaims_the_new_sandbox(
    box,
    tmp_path,
    monkeypatch,
    verify_installation,
) -> None:
    manifest = tmp_path / 'release-custody.json'
    manifest.write_text('{}', encoding='utf-8')
    wheel = tmp_path / 'daecore.whl'
    sdist = tmp_path / 'daecore.tar.gz'
    removed = []
    monkeypatch.setattr(
        verify_installation,
        '_resolve_artifacts',
        lambda _manifest: (wheel, sdist, {}),
    )
    monkeypatch.setattr(
        verify_installation.sandbox,
        'create',
        lambda **_kwargs: box,
    )
    monkeypatch.setattr(
        verify_installation,
        'Receipt',
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError('receipt failed')),
    )
    monkeypatch.setattr(
        verify_installation.sandbox,
        'remove',
        lambda made: removed.append(made.root),
    )

    with pytest.raises(RuntimeError, match='receipt failed'):
        verify_installation.main([
            '--manifest', str(manifest),
            '--pipx-python', str(tmp_path / 'python'),
            '--tooling-root', str(tmp_path / 'tooling'),
        ])

    assert removed == [box.root]


def test_unexpected_exception_summary_is_content_free(verify_installation) -> None:
    private_text = 'synthetic-private-exception-4872'

    summary = verify_installation._exception_summary(
        RuntimeError(f'failed while handling {private_text}')
    )

    assert private_text not in summary
    assert summary.startswith('RuntimeError; message_sha256=')
    assert summary.endswith(f'; message_chars={len("failed while handling " + private_text)}')


@pytest.mark.parametrize('value', ['0', '-2', 'not-a-number'])
def test_measurement_repeats_must_be_positive(value, verify_installation) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        verify_installation._positive_int(value)


def test_positive_measurement_repeats_are_accepted(verify_installation) -> None:
    assert verify_installation._positive_int('3') == 3


def test_measurement_identity_does_not_change_with_sample_count(
    box,
    tmp_path,
    monkeypatch,
) -> None:
    def measure(repeats: int, name: str) -> str:
        book = receipt.Receipt(
            path=tmp_path / f'{name}.json',
            profile='release',
            run_id=name,
            started_at='2026-08-27T00:00:00Z',
            roles=box.roles(),
        )
        drive = runner.Runner(box, book)
        monkeypatch.setattr(
            drive,
            'run',
            lambda *command: runner.Outcome(command, 0, '', '', 1.0),
        )
        row = drive.measure(
            'memory_write_ack',
            args=lambda sample: ('remember', f'distinct sample {sample}'),
            repeats=repeats,
            cost_class='warm',
        )
        book.close()
        return row['extra']['argv_sha256']

    assert measure(1, 'one-sample') == measure(5, 'five-samples')


def test_a_later_success_keeps_the_failed_restart_evidence(box, tmp_path, monkeypatch):
    book = _receipt(tmp_path, roles=box.roles())
    drive = runner.Runner(box, book)
    failed = runner.Outcome(('restart',), 1, '', 'identity unproven', 10.0)
    outcomes = iter([failed, runner.Outcome(('restart',), 0, 'done', '', 12.0)])
    monkeypatch.setattr(drive, 'run', lambda *args: next(outcomes))
    row = drive.measure('daemon_restart', args=('restart',), repeats=2, cost_class='cold')
    assert row['extra']['last_failure_output_sha256'] == failed.receipt_evidence()['output_sha256']
    assert row['extra']['failed'] == 1
    assert book.payload['steps'][-1]['status'] == receipt.STATUS_DEGRADED


def test_payload_equivalence_reads_the_selected_candidate_source(
    box,
    tmp_path,
    monkeypatch,
) -> None:
    selected = tmp_path / 'alternate-source'
    selected.mkdir()
    observed = []
    book = _receipt(tmp_path, roles=box.roles())
    drive = runner.Runner(box, book)
    monkeypatch.setattr(
        equivalence,
        'source_payload',
        lambda root: observed.append(root) or {},
    )

    drive.prove_payload_equivalence(
        tmp_path / 'missing-manifest.json',
        artifact_role='candidate',
        source_root=selected,
    )

    assert observed == [selected.resolve()]
    book.close()


def test_a_clean_run_writes_no_failure_transcript(box, tmp_path) -> None:
    drive = runner.Runner(box, _receipt(tmp_path, roles=box.roles()))

    assert drive.write_failure_transcript(tmp_path / 'r.transcript.txt') is None


@pytest.mark.parametrize('timeout', [False, True])
def test_child_failure_is_durable_before_verifier_finalization(box, tmp_path, monkeypatch, timeout):
    import subprocess

    def child(*args, **kwargs):
        if timeout:
            raise subprocess.TimeoutExpired(args[0], 1, output=b'partial output', stderr=b'native failure')
        return SimpleNamespace(returncode=1, stdout='partial output', stderr='native failure')

    monkeypatch.setattr(runner.subprocess, 'run', child)
    drive = runner.Runner(box, SimpleNamespace())
    target = tmp_path / 'immediate-diagnosis.txt'
    drive.failure_transcript_path = target
    outcome = drive.run('--version', timeout=1)
    assert outcome.returncode == (124 if timeout else 1)
    # No _finish or final receipt is needed: a killed later command cannot
    # erase this completed child's diagnostic output.
    saved = target.read_text(encoding='utf-8')
    assert 'partial output' in saved and 'native failure' in saved
    assert ('timed out after 1s' in saved) is timeout
    drive.retain_for_diagnosis(outcome)
    assert target.read_text(encoding='utf-8').count('command :') == 1
    assert not (tmp_path / 'r.transcript.txt').exists()


def test_a_failing_child_is_recoverable_in_full_from_the_transcript(
    box, tmp_path,
) -> None:
    """The receipt digests a failure; the operator still has to read one.

    A receipt that records `exit 1; output <sha256>` and nothing else says
    that something broke and refuses to say what. The digest keeps the receipt
    publishable, so the words have to survive somewhere else.
    """
    drive = runner.Runner(box, _receipt(tmp_path, roles=box.roles()))
    drive.failures.append(
        runner.Outcome(
            ('daecore', 'setup', '--yes'),
            1,
            'planning the install',
            'accelerator remediation could not resolve a published release',
            12.5,
        )
    )
    target = tmp_path / 'r.transcript.txt'

    digest = drive.write_failure_transcript(target)

    written = target.read_text(encoding='utf-8')
    assert digest == hashlib.sha256(target.read_bytes()).hexdigest()
    assert 'daecore setup --yes' in written
    assert 'exit    : 1' in written
    assert 'planning the install' in written
    assert 'could not resolve a published release' in written


def test_an_exit_zero_command_that_proved_nothing_is_kept_for_diagnosis(
    box, tmp_path,
) -> None:
    """`assert_names` fails commands that succeeded; those need words too."""
    drive = runner.Runner(box, _receipt(tmp_path, roles=box.roles()))
    outcome = runner.Outcome(('daecore', 'search', 'zarvintel'), 0, 'no hits', '', 3.0)

    drive.assert_names('recall', outcome, 'zarvintel', why='recall found nothing')

    assert drive.failures == [outcome]


def test_interrupted_restore_proves_the_registered_rollback_side(
    verify_installation,
    tmp_path,
) -> None:
    from types import SimpleNamespace

    checked = []
    status_payloads = iter((
        {
            'maintenance': {
                'active': True,
                'recovery_required': True,
                'operation': 'daecore.cli.store.restore',
                'action': 'retry the owning command',
            },
        },
        {
            'maintenance': {
                'active': False,
                'recovery_required': False,
            },
        },
    ))

    class FakeReceipt:
        def open_claim(self, **fields):
            checked.append(('claim', fields['name']))

    class FakeDrive:
        receipt = FakeReceipt()
        box = SimpleNamespace(home=tmp_path, port=0)

        def run(self, *args, **kwargs):
            if args[:2] == ('memory', 'restore'):
                checked.append(('restore_args', args))
                return runner.Outcome(
                    tuple(args), 97, '', '', 1.0, accept=kwargs.get('accept', (0,)),
                )
            if args == ('status', '--json'):
                return runner.Outcome(
                    tuple(args), 0, json.dumps(next(status_payloads)), '', 1.0,
                )
            if args[0] == 'search':
                checked.append(('search', args[1]))
                return runner.Outcome(tuple(args), 0, json.dumps({'ok': True, 'items': [
                    {'channel': 'memory', 'excerpt': args[1]},
                ]}), '', 1.0)
            return runner.Outcome(tuple(args), 0, 'remembered', '', 1.0)

        def record(self, name, **fields):
            checked.append((name, fields['status']))

        def retain_for_diagnosis(self, outcome):
            raise AssertionError(f'unexpected failure: {outcome}')

    assert checkpoint_restore._exercise_interrupted_restore(
        FakeDrive(),
        tmp_path / 'checkpoint',
        rollback_token='quolvane',
    )
    restore_args = next(value for kind, value in checked if kind == 'restore_args')
    assert '--yes' in restore_args
    assert '--force' not in restore_args
    assert ('recovered_home_matches_rollback_side', receipt.STATUS_PASSED) in checked
    assert ('search', 'quolvane') in checked
    assert ('claim', 'interrupted_restore_side_consistency') not in checked


def test_forget_safety_check_parses_pretty_json_instead_of_matching_whitespace(
    verify_installation,
) -> None:
    recorded = {}
    status_calls = 0

    class FakeDrive:
        def run(self, *args, **kwargs):
            nonlocal status_calls
            if args == ('forget', 'status', '--json'):
                status_calls += 1
                return runner.Outcome(
                    tuple(args), 0,
                    json.dumps({
                        'action': 'status', 'ok': True,
                        'requests': [], 'schema_version': 1,
                    }, indent=2),
                    '', 1.0,
                )
            if args == ('forget', '--all', '--json'):
                return runner.Outcome(
                    tuple(args), 1, 'approval-required', '', 1.0,
                    accept=kwargs.get('accept', (0,)),
                )
            if args[:2] == ('search', 'zarvintel'):
                return runner.Outcome(tuple(args), 0, json.dumps({'ok': True, 'items': [
                    {'channel': 'memory', 'excerpt': 'zarvintel'},
                ]}), '', 1.0)
            raise AssertionError(args)

        def record(self, name, **fields):
            recorded[name] = fields

        def retain_for_diagnosis(self, outcome):
            raise AssertionError(f'unexpected failure: {outcome}')

    lifecycle._exercise_forget(FakeDrive())

    assert status_calls == 2
    assert recorded['a_refused_forget_schedules_nothing']['status'] == (
        receipt.STATUS_PASSED
    )


@pytest.mark.parametrize(
    ('keep_sandbox', 'expected_exit', 'cleanup_event'),
    [
        (False, 0, ('record', 'sandbox_removed', receipt.STATUS_PASSED)),
        (True, 1, ('record', 'sandbox_retained', receipt.STATUS_DEGRADED)),
    ],
)
def test_finish_stops_daemon_and_records_sandbox_disposition(
    box,
    cleanup_event,
    expected_exit,
    keep_sandbox,
    monkeypatch,
    verify_installation,
) -> None:
    events = []
    box.daecore_exe.parent.mkdir(parents=True, exist_ok=True)
    box.daecore_exe.write_text('launcher', encoding='utf-8')

    class FakeReceipt:
        payload = {'measurements': [], 'open_claims': [], 'steps': []}

        def open_claim(self, **fields):
            self.payload['open_claims'].append(fields)

        def finish(self, *, finished_at):
            events.append(('finish', finished_at))
            statuses = {row['status'] for row in self.payload['steps']}
            return (
                receipt.STATUS_DEGRADED
                if receipt.STATUS_DEGRADED in statuses
                else receipt.STATUS_PASSED
            )

    class FakeDrive:
        receipt = FakeReceipt()

        def active_runtime_python(self):
            return Path('runtime-python')

        def run(self, *args, **_kwargs):
            events.append(('run', args))
            return runner.Outcome(args, 0, '', '', 1.0)

        def step(self, name, outcome, **_kwargs):
            events.append(('step', name, outcome.returncode))
            self.receipt.payload['steps'].append(
                {'name': name, 'status': receipt.STATUS_PASSED}
            )

        def record(self, name, **fields):
            events.append(('record', name, fields['status']))
            self.receipt.payload['steps'].append(
                {'name': name, 'status': fields['status']}
            )

        failures = ()
        attachments = ()

        def write_failure_transcript(self, _path):
            return None

    monkeypatch.setattr(
        verify_installation.sandbox,
        'port_in_use',
        lambda _port: events.append(('probe',)) or False,
    )
    monkeypatch.setattr(
        verify_installation.sandbox,
        'remove',
        lambda _box: events.append(('remove',)),
    )

    assert verify_installation._finish(
        FakeReceipt(), FakeDrive(), box,
        SimpleNamespace(
            keep_sandbox=keep_sandbox,
            receipt=box.root / 'installation-verification.json',
        ),
    ) == expected_exit
    assert events.index(('run', ('disable',))) < events.index(('probe',))
    assert events.index(('probe',)) < events.index(cleanup_event)
    if keep_sandbox:
        assert ('remove',) not in events
    else:
        assert events.index(('remove',)) < events.index(cleanup_event)


def test_diagnostic_failure_is_recorded_and_receipt_still_seals(
    box,
    tmp_path,
    monkeypatch,
    verify_installation,
) -> None:
    sealed = []

    class FakeReceipt:
        payload = {'measurements': [], 'open_claims': [], 'steps': []}

        def open_claim(self, **fields):
            self.payload['open_claims'].append(fields)

        def finish(self, *, finished_at):
            sealed.append(finished_at)
            return receipt.STATUS_FAILED

    class FakeDrive:
        receipt = FakeReceipt()
        failures = ()
        attachments = ()

        def record(self, name, **fields):
            self.receipt.payload['steps'].append({
                'name': name,
                'status': fields['status'],
                'detail': fields.get('detail', ''),
            })

        def write_failure_transcript(self, _path):
            raise AssertionError('diagnostic write should not be reached')

    monkeypatch.setattr(
        verify_installation.sandbox, 'port_in_use', lambda _port: False,
    )
    monkeypatch.setattr(verify_installation.sandbox, 'remove', lambda _box: None)
    monkeypatch.setattr(
        verify_installation.tooling,
        'diagnostic_path',
        lambda *_args: (_ for _ in ()).throw(
            tooling.ToolingError('diagnostic lock unavailable')
        ),
    )
    tooling_root = tooling.ensure_root(tmp_path / 'tooling')

    rc = verify_installation._finish(
        FakeReceipt(),
        FakeDrive(),
        box,
        SimpleNamespace(
            keep_sandbox=False,
            receipt=tmp_path / 'receipt.json',
            measurement_obligations=(),
        ),
        tooling_root=tooling_root,
    )

    assert rc == 1
    assert len(sealed) == 1
    row = FakeDrive.receipt.payload['steps'][-1]
    assert row['name'] == 'failure_transcript'
    assert row['status'] == receipt.STATUS_FAILED
    assert 'diagnostic lock unavailable' not in row['detail']


def test_low_free_memory_does_not_replace_the_product_residency_gate(
    tmp_path,
    monkeypatch,
    verify_installation,
) -> None:
    """The verifier records host memory but still drives the public command."""
    calls = []

    class FakeReceipt:
        payload = {'measurements': [], 'open_claims': []}

        def environment_policy(self, **_fields):
            return None

        def open_claim(self, **fields):
            self.payload['open_claims'].append(fields)

    class FakeDrive:
        box = SimpleNamespace(
            workspace=tmp_path / 'workspace',
            root=tmp_path,
            home=tmp_path / 'home',
            port=0,
        )
        receipt = FakeReceipt()

        def run(self, *args, **_kwargs):
            calls.append(args)
            if args == ('setup', '--accelerator', 'cpu'):
                return runner.Outcome(tuple(args), 0, 'CPU verified', '', 1.0)
            return runner.Outcome(tuple(args), 1, '', '', 1.0)

        def step(self, *_args, **_kwargs):
            return None

        def record(self, *_args, **_kwargs):
            return None

        def assert_names(self, *_args, **_kwargs):
            return None

        def retain_for_diagnosis(self, _outcome):
            return None

        def measure(self, *_args, **_kwargs):
            return {}

        def store_provisioned(self):
            return False

        def attach_diagnosis(self, _label, _source):
            return False

    monkeypatch.setattr(lifecycle, '_exercise_isolated_update', lambda *_args: True)
    monkeypatch.setattr(verify_installation.runner, 'free_memory_mb', lambda: 1.0)
    monkeypatch.setattr(verify_installation.runner, 'directory_bytes', lambda _root: 0)
    monkeypatch.setattr(verify_installation.sandbox, 'port_in_use', lambda _p: False)

    lifecycle.exercise_lifecycle(
        FakeDrive(), SimpleNamespace(repeats=1), candidate_wheel=tmp_path / 'candidate.whl',
    )

    assert ('add', '--yes') in calls
    assert ('refresh',) in calls


def test_a_failing_run_writes_and_names_its_transcript(
    tmp_path,
    monkeypatch,
    verify_installation,
) -> None:
    """A receipt of digests cannot explain anything without its transcript.

    The transcript branch only runs when a child actually failed, so a fake
    that reports no failures leaves the path expression, the file write, the
    receipt row and the console pointer all unexecuted -- in the one case where
    the harness itself must not fall over.
    """
    from installation_verifier import receipt as receipt_mod
    from installation_verifier import runner as runner_mod

    said: list[str] = []
    box = SimpleNamespace(
        daecore_exe=tmp_path / 'missing.exe',
        port=61999,
        root=tmp_path / 'box',
        run_id='fa11fa11fa11',
    )

    class FakeReceipt:
        payload = {'measurements': [], 'open_claims': [], 'steps': []}

        def open_claim(self, **fields):
            self.payload['open_claims'].append(fields)

        def finish(self, *, finished_at):
            del finished_at
            return receipt_mod.STATUS_DEGRADED

    class FakeDrive:
        receipt = FakeReceipt()
        failures = [
            runner_mod.Outcome(
                (str(tmp_path / 'daecore.exe'), 'doctor'), 1, 'out', 'err', 2.0,
            ),
        ]
        attachments = []

        def record(self, name, **fields):
            self.receipt.payload['steps'].append(
                {'name': name, 'status': fields['status'], 'data': fields.get('data')}
            )

        write_failure_transcript = runner_mod.Runner.write_failure_transcript

    monkeypatch.setattr(
        verify_installation.sandbox, 'port_in_use', lambda _port: False,
    )
    monkeypatch.setattr(verify_installation.sandbox, 'remove', lambda _box: None)
    monkeypatch.setattr(measurements, '_close_all_remaining', lambda _d: None)
    monkeypatch.setattr(verify_installation, '_say', said.append)

    receipt_path = tmp_path / 'out' / 'installation-verification.json'
    tooling_root = tooling.ensure_root(tmp_path / 'tooling')
    rc = verify_installation._finish(
        FakeReceipt(),
        FakeDrive(),
        box,
        SimpleNamespace(keep_sandbox=False, receipt=receipt_path),
        tooling_root=tooling_root,
    )

    transcript = tooling.diagnostic_path(tooling_root, box.run_id)
    assert rc == 1
    assert transcript.is_file()
    assert 'doctor' in transcript.read_text(encoding='utf-8')
    rows = {row['name']: row for row in FakeDrive.receipt.payload['steps']}
    assert rows['failure_transcript']['data']['file'] == transcript.name
    assert len(rows['failure_transcript']['data']['sha256']) == 64
    assert any(str(transcript) in line for line in said)


def test_a_clean_run_removes_the_previous_runs_transcript(
    tmp_path,
    monkeypatch,
    verify_installation,
) -> None:
    """A stale transcript beside a fresh receipt reads as this run's.

    The file carries the receipt's own name, and the clean receipt holds
    no digest to disprove the association -- so the clean run deletes it.
    """
    from installation_verifier import receipt as receipt_mod
    from installation_verifier import runner as runner_mod

    box = SimpleNamespace(
        daecore_exe=tmp_path / 'missing.exe',
        port=61999,
        root=tmp_path / 'box',
        run_id='c1eac1eac1ea',
    )

    class FakeReceipt:
        payload = {'measurements': [], 'open_claims': [], 'steps': []}

        def open_claim(self, **fields):
            self.payload['open_claims'].append(fields)

        def finish(self, *, finished_at):
            del finished_at
            return receipt_mod.STATUS_PASSED

    class FakeDrive:
        receipt = FakeReceipt()
        failures = []
        attachments = []

        def record(self, name, **fields):
            self.receipt.payload['steps'].append(
                {'name': name, 'status': fields['status']}
            )

        write_failure_transcript = runner_mod.Runner.write_failure_transcript

    monkeypatch.setattr(
        verify_installation.sandbox, 'port_in_use', lambda _port: False,
    )
    monkeypatch.setattr(verify_installation.sandbox, 'remove', lambda _box: None)
    monkeypatch.setattr(
        measurements, '_close_all_remaining', lambda _d: None,
    )
    monkeypatch.setattr(verify_installation, '_say', lambda _line: None)

    receipt_path = tmp_path / 'out' / 'installation-verification.json'
    tooling_root = tooling.ensure_root(tmp_path / 'tooling')
    stale = tooling.diagnostic_path(tooling_root, box.run_id)
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text('failures from an earlier run', encoding='utf-8')

    verify_installation._finish(
        FakeReceipt(),
        FakeDrive(),
        box,
        SimpleNamespace(keep_sandbox=False, receipt=receipt_path),
        tooling_root=tooling_root,
    )

    assert not stale.exists()
    recorded = {row['name'] for row in FakeDrive.receipt.payload['steps']}
    assert 'failure_transcript' not in recorded


@pytest.mark.parametrize('kept', [False, True])
def test_model_cache_publication_happens_only_after_daemon_shutdown(
    tmp_path,
    monkeypatch,
    verify_installation,
    kept,
) -> None:
    """A purged run publishes the blobs it kept; any other run reads the home."""
    from installation_verifier import receipt as receipt_mod

    events = []
    daecore_exe = tmp_path / 'daecore.exe'
    daecore_exe.touch()
    box = SimpleNamespace(
        daecore_exe=daecore_exe,
        models_home=tmp_path / 'models',
        port=61999,
        root=tmp_path / 'box',
        run_id='ca11ca11ca11',
    )

    class FakeReceipt:
        payload = {'measurements': [], 'open_claims': [], 'steps': []}

        def open_claim(self, **fields):
            self.payload['open_claims'].append(fields)

        def finish(self, *, finished_at):
            del finished_at
            return receipt_mod.STATUS_DEGRADED

    class FakeDrive:
        receipt = FakeReceipt()
        failures = []
        attachments = []

        def active_runtime_python(self):
            return Path('runtime-python')

        def run(self, *args, **_kwargs):
            events.append(('run', args))
            return runner.Outcome(tuple(args), 0, '', '', 1.0)

        def step(self, name, *_args, **_kwargs):
            events.append(('step', name))

        def record(self, name, **_fields):
            events.append(('record', name))

        def write_failure_transcript(self, _path):
            return None

    tooling_root = tooling.ensure_root(tmp_path / 'tooling')
    monkeypatch.setattr(
        daemon_lifecycle,
        'port_settles',
        lambda *_args, **_kwargs: False,
    )
    published_from = []
    monkeypatch.setattr(
        verify_installation.tooling,
        'publish_model_blobs',
        lambda _root, source: (
            events.append(('publish',))
            or published_from.append(source)
            or tooling.BlobTransfer(files=1, bytes=3)
        ),
    )
    monkeypatch.setattr(verify_installation, '_say', lambda _line: None)
    model_blobs = tmp_path / 'box' / 'model-cache' if kept else None

    verify_installation._finish(
        FakeReceipt(),
        FakeDrive(),
        box,
        SimpleNamespace(
            keep_sandbox=True,
            receipt=tmp_path / 'receipt.json',
            measurement_obligations=(),
        ),
        tooling_root=tooling_root,
        publish_model_cache=True,
        model_blobs=model_blobs,
    )

    assert events.index(('run', ('disable',))) < events.index(('publish',))
    assert events.index(('record', 'no_daemon_left_listening')) < events.index(
        ('publish',)
    )
    assert published_from == [model_blobs if kept else box.models_home]


# --- update-profile Doctor attention --------------------------------------


def _attention(health_id: str, reason: str, **counts) -> dict:
    return {
        'id': health_id, 'verdict': 'attention', 'reason_code': reason,
        'counts': dict(counts),
    }


def test_an_unlisted_attention_reason_is_not_accepted() -> None:
    rows = [
        _attention('models.acceleration.health', 'acceleration_not_active'),
        _attention('background.services.health', 'service_unresponsive'),
    ]
    assert doctor_readback._supported_update_attention(rows) is False


# --- projection poll ----------------------------------------------------------


def _outcome(stdout: str, accepted: bool = True) -> SimpleNamespace:
    return SimpleNamespace(stdout=stdout, stderr='', accepted=accepted)


def test_the_poll_returns_as_soon_as_the_answer_satisfies_the_reader() -> None:
    answers = iter([_outcome(''), _outcome(''), _outcome('1. quolvane ledger')])
    clock = iter([0.0, 0.4, 0.8, 1.2, 1.2])
    slept: list[float] = []
    outcome, waited = memory_readback.poll_until(
        lambda: next(answers), lambda answer: 'quolvane' in answer.stdout,
        deadline_sec=20.0, interval_sec=0.5,
        clock=lambda: next(clock), sleep=slept.append,
    )
    assert 'quolvane' in outcome.stdout
    assert waited['attempts'] == 3
    assert slept == [0.5, 0.5]


def test_the_poll_gives_up_at_the_deadline_with_the_last_output() -> None:
    clock = iter([0.0, 5.0, 25.0, 25.0])
    outcome, waited = memory_readback.poll_until(
        lambda: _outcome('nothing yet'), lambda answer: 'quolvane' in answer.stdout,
        deadline_sec=20.0, interval_sec=0.5,
        clock=lambda: next(clock), sleep=lambda _s: None,
    )
    assert outcome.stdout == 'nothing yet'
    assert waited['attempts'] == 2
    assert waited['waited_ms'] == 25000.0


def test_the_poll_stops_on_a_command_that_did_not_run() -> None:
    calls: list[int] = []

    def _run():
        calls.append(1)
        return _outcome('', accepted=False)

    outcome, waited = memory_readback.poll_until(
        _run, lambda _answer: True, clock=lambda: 0.0, sleep=lambda _s: None,
    )
    assert outcome.accepted is False
    assert waited['attempts'] == 1 and len(calls) == 1


_MARKER = 'The promotaris marker must survive installed-runtime promotion.'


def _search_answer(*, items=(), pending=()) -> str:
    """A ``search --json`` body: the query echo and the pending sidecar both name the marker."""
    return json.dumps({
        'ok': True,
        'items': list(items),
        'pending': [{'excerpt': text, 'reference': 'mem_pending'} for text in pending],
        'request': {'query': 'promotaris', 'mode': 'search', 'id_prefix': ['mem_', 'imp_']},
    })


def test_the_memory_readback_keeps_asking_while_the_write_is_only_pending() -> None:
    answers = iter([
        _search_answer(pending=[_MARKER]),
        _search_answer(pending=[_MARKER]),
        _search_answer(items=[{'channel': 'memory', 'excerpt': _MARKER}]),
    ])
    calls: list[tuple[str, ...]] = []

    class FakeDrive:
        def run(self, *args, **_kwargs):
            calls.append(args)
            return runner.Outcome(('daecore', *args), 0, next(answers), '', 1.0)

    clock = iter([0.0, 0.5, 1.0, 1.5])
    outcome, found, evidence = memory_readback.memory_search_readback(
        FakeDrive(), token='promotaris',
        deadline_sec=20.0, interval_sec=0.5,
        clock=lambda: next(clock), sleep=lambda _s: None,
    )
    assert found is True
    assert calls == [('search', 'promotaris', '--type', 'memory', '--json')] * 3
    assert evidence['attempts'] == 3
    assert evidence['waited_ms'] == 1500.0
    assert evidence['returned_items'] == 1 and evidence['response_ok'] is True
    assert 'promotaris' in outcome.stdout


def test_the_memory_readback_gives_up_with_the_pending_write_on_record() -> None:
    class FakeDrive:
        def run(self, *args, **_kwargs):
            return runner.Outcome(
                ('daecore', *args), 0, _search_answer(pending=[_MARKER]), '', 1.0,
            )

    clock = iter([0.0, 30.0, 30.0])
    _outcome_, found, evidence = memory_readback.memory_search_readback(
        FakeDrive(), token='promotaris',
        deadline_sec=20.0, interval_sec=0.5,
        clock=lambda: next(clock), sleep=lambda _s: None,
    )
    assert found is False
    assert evidence['attempts'] == 1 and evidence['waited_ms'] == 30000.0
    assert evidence['returned_items'] == 0 and evidence['response_ok'] is True


@pytest.mark.parametrize(('code', 'retryable', 'returncode', 'retried'), [
    ('models_warming', True, 1, True),
    ('models_warming', False, 1, False),
    ('models_warming', None, 1, False),
    ('models_warming', True, 2, False),
    # A starting daemon whose health answer came too late for the client.
    ('daemon_unavailable', True, 1, True),
    ('daemon_unavailable', False, 1, False),
    ('store_locked', True, 1, False),
    (None, True, 1, False),
])
def test_memory_readback_retries_only_the_documented_temporary_answers(code, retryable, returncode, retried):
    cold = runner.Outcome(('daecore', 'search'), returncode, json.dumps({
        'ok': False, 'code': code, 'retryable': retryable, 'items': [],
    }) if code else '{malformed', '', 1.0)
    warm = runner.Outcome(('daecore', 'search'), 0,
                          _search_answer(items=[{'channel': 'memory', 'excerpt': _MARKER}]), '', 1.0)
    answers = iter([cold, warm])
    clock = iter([0.0, 0.5, 1.0])

    class FakeDrive:
        def run(self, *_args, **_kwargs):
            return next(answers)

    outcome, found, evidence = memory_readback.memory_search_readback(
        FakeDrive(), token='promotaris', clock=lambda: next(clock), sleep=lambda _: None,
    )
    assert cold.accepted is False and cold.ok is False
    assert found is retried
    assert outcome is (warm if retried else cold)
    assert evidence['attempts'] == (2 if retried else 1)


def test_memory_readback_fails_if_models_are_still_warming_at_the_deadline():
    cold = runner.Outcome(('daecore', 'search'), 1, json.dumps({
        'ok': False, 'code': 'models_warming', 'retryable': True, 'items': [],
    }), '', 1.0)
    clock = iter([0.0, 0.5, 2.0, 2.0])

    class FakeDrive:
        def run(self, *_args, **_kwargs):
            return cold

    outcome, found, evidence = memory_readback.memory_search_readback(
        FakeDrive(), token='promotaris', deadline_sec=1.0,
        clock=lambda: next(clock), sleep=lambda _: None,
    )
    assert not found and outcome is cold
    assert evidence['attempts'] == 2 and evidence['waited_ms'] == 2000.0
    assert evidence['response_ok'] is False and evidence['returned_items'] == 0


def test_the_verifier_pins_the_candidates_pidfile_format():
    from installation_verifier.daemon_transport import PIDFILE_SCHEMA as VERIFIER_PIDFILE_SCHEMA

    from daecore.relay_support.protocol import PIDFILE_SCHEMA

    assert VERIFIER_PIDFILE_SCHEMA == PIDFILE_SCHEMA
