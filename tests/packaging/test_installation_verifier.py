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

import pytest
from installation_verifier import equivalence, receipt, runner, sandbox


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


# --- environment containment ------------------------------------------------

def test_operator_daecore_variables_never_reach_a_child(box, monkeypatch) -> None:
    """The measured leak: an ordinary shell already exports these.

    Inheriting `DAECORE_HOME` would point a scenario at the operator's real
    installation; inheriting a tuning variable would silently change what the
    run proves while still reporting a pass.
    """
    monkeypatch.setenv('DAECORE_HOME', str(Path.home() / '.daecore'))
    monkeypatch.setenv('DAECORE_BANNER', '0')
    monkeypatch.setenv('DAECORE_DISABLE_RERANKER', '1')

    env = sandbox.child_env(box)

    assert env['DAECORE_HOME'] == str(box.home)
    assert 'DAECORE_BANNER' not in env
    assert 'DAECORE_DISABLE_RERANKER' not in env
    assert sandbox.assert_no_ambient_leak(), (
        'the fixture set operator variables; the leak report must see them'
    )


def test_pythonpath_never_reaches_a_child(box, monkeypatch) -> None:
    """A PYTHONPATH entry is exactly how the checkout would shadow the wheel."""
    monkeypatch.setenv('PYTHONPATH', str(sandbox.repository_root() / 'src'))

    assert 'PYTHONPATH' not in sandbox.child_env(box)


def test_a_daemon_url_on_the_allow_list_is_refused_outright(
    box, monkeypatch
) -> None:
    """`DAECORE_DAEMON_URL` bypasses daemon ownership checks.

    A run that carried it could not distinguish its own daemon from the
    operator's, which is the one mistake that could send an administrative call
    to a real installation. The regression this guards is a name being added to
    the allow-list, so that is the path exercised rather than an argument no
    caller supplies.
    """
    monkeypatch.setattr(
        sandbox, '_ALLOWED_AMBIENT', (*sandbox._ALLOWED_AMBIENT, 'DAECORE_DAEMON_URL')
    )
    monkeypatch.setenv('DAECORE_DAEMON_URL', 'http://127.0.0.1:1')

    with pytest.raises(sandbox.SandboxError, match='forbidden variable'):
        sandbox.child_env(box)


def test_the_child_path_is_the_sandbox_bin_plus_the_operating_system(box) -> None:
    """Nothing resolvable on PATH may belong to the operator.

    Asserted as a positive property rather than as an absence of known-bad
    substrings: a negative check over an allow-listed PATH passes vacuously,
    and would keep passing if an operator entry point were later added under a
    name nobody thought to exclude.
    """
    separator = ';' if sys.platform == 'win32' else ':'
    entries = sandbox.child_env(box)['PATH'].split(separator)

    assert entries[0] == str(box.bin_dir)
    system_roots = (
        [os.environ.get('SystemRoot', r'C:\Windows')]
        if sys.platform == 'win32'
        else ['/usr/bin', '/bin']
    )
    stray = [
        entry for entry in entries[1:]
        if not any(entry.startswith(root) for root in system_roots)
    ]
    assert not stray, stray


def test_package_caches_are_pinned_inside_the_run_root(box) -> None:
    """The one containment rule that actually escaped.

    Left unset, an installer resolves its own cache location: a measured run
    wrote a 1.8 MB `pip/` tree into the repository root. Receipt redaction
    could not have caught it, because a filesystem escape leaves no trace in
    the receipt body — which is why this is asserted here rather than trusted
    to the leak scan.
    """
    env = sandbox.child_env(box)

    # Every cache and temp root a child consults, including the POSIX spelling:
    # a child that finds no TMPDIR falls back to `/tmp`.
    for name in (
        'PIP_CACHE_DIR',
        'UV_CACHE_DIR',
        'TEMP',
        'TMP',
        'TMPDIR',
        'HF_HOME',
        'HUGGINGFACE_HUB_CACHE',
        'FASTEMBED_CACHE_PATH',
    ):
        assert name in env, f'{name} is unset; the child would pick its own'
        assert Path(env[name]).is_relative_to(box.root) or Path(
            env[name]
        ).is_relative_to(box.models_home), (
            f'{name}={env[name]} resolves outside the run root'
        )


def test_model_cache_is_owned_by_this_run(box) -> None:
    assert box.models_home.is_relative_to(box.root)


def test_partial_sandbox_creation_is_reclaimed(tmp_path, monkeypatch) -> None:
    base = tmp_path / 'dt'
    monkeypatch.setattr(sandbox, 'SANDBOX_BASE', base)
    original = Path.mkdir

    def fail_midway(path, *args, **kwargs):
        if path.name == 'Roaming':
            raise OSError('injected directory failure')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'mkdir', fail_midway)

    with pytest.raises(sandbox.SandboxError, match='create sandbox'):
        sandbox.create()

    assert not base.exists() or list(base.iterdir()) == []


def test_host_roots_are_redirected_into_the_sandbox(box) -> None:
    """A measured run with only USERPROFILE redirected still found `~/.codex`."""
    env = sandbox.child_env(box)

    assert env['CODEX_HOME'].startswith(str(box.profile))
    if sys.platform == 'win32':
        assert env['USERPROFILE'] == str(box.profile)
        assert env['APPDATA'].startswith(str(box.profile))
        assert env['LOCALAPPDATA'].startswith(str(box.profile))


def test_the_control_root_is_a_sibling_of_the_data_home(box) -> None:
    """Lifecycle-lock validation refuses control state inside the data home."""
    assert box.control.parent == box.home.parent
    assert box.control not in box.home.parents


def test_the_pipx_home_keeps_the_shape_the_updater_recognises(box) -> None:
    """The updater uses `pipx/venvs/<package>` to detect a first migration."""
    assert box.pipx_home.name == 'pipx'
    assert box.venv_python.parent.parent.parent.name == 'venvs'


# --- cleanup containment ----------------------------------------------------

def test_cleanup_refuses_a_root_without_this_run_s_sentinel(box, tmp_path) -> None:
    foreign = box.root.parent / 'not-ours'
    foreign.mkdir()
    (foreign / 'precious.txt').write_text('operator data', encoding='utf-8')
    impostor = sandbox.Sandbox(
        **{**box.__dict__, 'run_id': foreign.name, 'root': foreign}
    )

    with pytest.raises(sandbox.SandboxError, match='unsentinelled'):
        sandbox.remove(impostor)

    assert (foreign / 'precious.txt').exists()


def test_cleanup_refuses_a_sentinel_that_names_another_path(box) -> None:
    """A copied sandbox tree carries a sentinel for the path it came from."""
    sentinel = box.root / sandbox.SENTINEL_NAME
    payload = json.loads(sentinel.read_text(encoding='utf-8'))
    payload['canonical_path'] = str(box.root.parent / 'somewhere-else')
    sentinel.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(sandbox.SandboxError, match='different canonical path'):
        sandbox.remove(box)

    assert box.root.exists()


def test_cleanup_refuses_a_forged_sentinel_outside_the_sandbox_base(
    box,
    tmp_path,
) -> None:
    foreign = tmp_path / 'foreign-root'
    foreign.mkdir()
    precious = foreign / 'precious.txt'
    precious.write_text('operator data', encoding='utf-8')
    (foreign / sandbox.SENTINEL_NAME).write_text(
        json.dumps({
            'schema': sandbox.SENTINEL_SCHEMA,
            'run_id': box.run_id,
            'canonical_path': str(foreign.resolve()),
            'created_by_pid': os.getpid(),
            'platform': 'test',
        }),
        encoding='utf-8',
    )
    impostor = sandbox.Sandbox(**{**box.__dict__, 'root': foreign})

    with pytest.raises(sandbox.SandboxError, match='sandbox base'):
        sandbox.remove(impostor)

    assert precious.read_text(encoding='utf-8') == 'operator data'


# --- shadow detection -------------------------------------------------------

def test_a_checkout_package_root_is_reported_as_shadowed() -> None:
    repo = sandbox.repository_root()

    assert not sandbox.shadow_free(str(repo / 'src' / 'daecore' / '__init__.py'))
    assert sandbox.shadow_free(r'C:\somewhere\site-packages\daecore\__init__.py')


def test_import_proof_requires_this_sandbox_venv(box, tmp_path, monkeypatch) -> None:
    """A foreign global install is not the exact wheel this run installed."""
    book = _receipt(tmp_path, roles=box.roles())
    drive = runner.Runner(box, book)
    foreign = tmp_path / 'foreign' / 'site-packages' / 'daecore' / '__init__.py'
    monkeypatch.setattr(
        sandbox,
        'interpreter_report',
        lambda _box: {
            'package_root': str(foreign),
            'version': '0.2.0',
            'sys_path': [str(foreign.parent.parent)],
            'executable': str(tmp_path / 'foreign' / 'python'),
        },
    )

    step = drive.prove_not_shadowed()

    assert step.status == receipt.STATUS_FAILED
    assert 'exact sandbox venv' in step.detail


def test_installed_distribution_records_pip_check_inventory_and_entry_points(
    box,
    tmp_path,
    monkeypatch,
) -> None:
    book = _receipt(tmp_path, roles=box.roles())
    drive = runner.Runner(box, book)
    box.daecore_exe.touch()
    box.mcp_exe.touch()
    outcomes = iter((
        runner.Outcome(
            command=(str(box.venv_python), '-m', 'pip', 'check'),
            returncode=0,
            stdout='No broken requirements found.\n',
            stderr='',
            duration_ms=10.0,
        ),
        runner.Outcome(
            command=(str(box.venv_python), '-c', 'probe'),
            returncode=0,
            stdout=json.dumps({
                'distributions': [
                    {'name': 'daecore', 'version': '0.2.0'},
                    {'name': 'mcp', 'version': '1.0.0'},
                ],
                'entry_points': {
                    'daecore': '_daecore_entry:main',
                    'daecore-mcp': 'daecore.scripts.mcp_launcher:main',
                },
            }) + '\n',
            stderr='',
            duration_ms=20.0,
        ),
    ))
    monkeypatch.setattr(drive, '_launch', lambda *_args, **_kwargs: next(outcomes))

    steps = drive.verify_installed_distribution(expected_version='0.2.0')

    assert [step.status for step in steps] == [
        receipt.STATUS_PASSED,
        receipt.STATUS_PASSED,
    ]
    inventory = steps[1].data['distributions']
    assert inventory[0] == {'name': 'daecore', 'version': '0.2.0'}
    assert steps[1].data['entry_points'] == {
        'daecore': '_daecore_entry:main',
        'daecore-mcp': 'daecore.scripts.mcp_launcher:main',
    }


def test_installed_distribution_rejects_wrong_version_or_missing_entry_point(
    box,
    tmp_path,
    monkeypatch,
) -> None:
    book = _receipt(tmp_path, roles=box.roles())
    drive = runner.Runner(box, book)
    outcomes = iter((
        runner.Outcome(
            command=(str(box.venv_python), '-m', 'pip', 'check'),
            returncode=0,
            stdout='',
            stderr='',
            duration_ms=1.0,
        ),
        runner.Outcome(
            command=(str(box.venv_python), '-c', 'probe'),
            returncode=0,
            stdout=json.dumps({
                'distributions': [{'name': 'daecore', 'version': '9.9.9'}],
                'entry_points': {'daecore': '_daecore_entry:main'},
            }) + '\n',
            stderr='',
            duration_ms=1.0,
        ),
    ))
    monkeypatch.setattr(drive, '_launch', lambda *_args, **_kwargs: next(outcomes))

    steps = drive.verify_installed_distribution(expected_version='0.2.0')

    assert steps[1].status == receipt.STATUS_FAILED


# --- payload comparison -----------------------------------------------------

def _members() -> dict[str, str]:
    return {'daecore/__init__.py': 'a' * 64, '_daecore_entry.py': 'b' * 64}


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


def test_sandbox_paths_are_replaced_by_role_names(tmp_path) -> None:
    book = _receipt(tmp_path, roles={r'C:\dt\abc\home': 'sandbox_home'})

    assert book.redact(r'store at C:\dt\abc\home\projects') == (
        'store at <sandbox_home>\\projects'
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
    book = _receipt(
        tmp_path,
        roles={r'C:\dt\abc': 'sandbox_root', r'C:\dt\abc\home': 'sandbox_home'},
    )

    assert book.redact(r'C:\dt\abc\home') == '<sandbox_home>'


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


def test_a_clean_run_writes_no_failure_transcript(box, tmp_path) -> None:
    drive = runner.Runner(box, _receipt(tmp_path, roles=box.roles()))

    assert drive.write_failure_transcript(tmp_path / 'r.transcript.txt') is None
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
            ('daecore', 'install', '--yes'),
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
    assert 'daecore install --yes' in written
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
            if args == ('update',):
                return runner.Outcome(
                    tuple(args),
                    2,
                    'this runtime was installed from file:///candidate.whl, '
                    'not from a package index; pass --source <local-tree>',
                    '',
                    1.0,
                    accept=(2,),
                )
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

    monkeypatch.setattr(verify_installation.runner, 'free_memory_mb', lambda: 1.0)
    monkeypatch.setattr(verify_installation.runner, 'directory_bytes', lambda _root: 0)
    monkeypatch.setattr(verify_installation.sandbox, 'port_in_use', lambda _p: False)

    verify_installation._exercise_lifecycle(
        FakeDrive(),
        SimpleNamespace(repeats=1),
    )

    assert ('absorb', '--yes') in calls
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
    monkeypatch.setattr(verify_installation, '_close_all_remaining', lambda _d: None)
    monkeypatch.setattr(verify_installation, '_say', said.append)

    receipt_path = tmp_path / 'out' / 'installation-verification.json'
    rc = verify_installation._finish(
        FakeReceipt(),
        FakeDrive(),
        box,
        SimpleNamespace(keep_sandbox=False, receipt=receipt_path),
    )

    transcript = receipt_path.with_suffix('.transcript.txt')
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
        verify_installation, '_close_all_remaining', lambda _d: None,
    )
    monkeypatch.setattr(verify_installation, '_say', lambda _line: None)

    receipt_path = tmp_path / 'out' / 'installation-verification.json'
    stale = receipt_path.with_suffix('.transcript.txt')
    stale.parent.mkdir(parents=True)
    stale.write_text('failures from an earlier run', encoding='utf-8')

    verify_installation._finish(
        FakeReceipt(),
        FakeDrive(),
        box,
        SimpleNamespace(keep_sandbox=False, receipt=receipt_path),
    )

    assert not stale.exists()
    recorded = {row['name'] for row in FakeDrive.receipt.payload['steps']}
    assert 'failure_transcript' not in recorded
