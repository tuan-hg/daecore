"""Sandbox, process-identity, and installed-distribution verifier contracts."""
from __future__ import annotations

import json
import os
import sys
import tomllib
from pathlib import Path

import pytest
from installation_verifier import receipt, runner, sandbox


def test_tooling_contention_waits_on_the_lock_without_reading_a_locked_byte(tmp_path):
    import subprocess

    from installation_verifier import tooling

    from daecore.private_files import create_private_directory

    root = tmp_path / 'tooling'
    create_private_directory(root)

    probe = '''
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from installation_verifier import tooling
try:
    with tooling._exclusive_lock(Path(sys.argv[2]), timeout=0.2):
        print('acquired')
except tooling.ToolingError as exc:
    assert str(exc) == 'verifier tooling lock timed out'
    print('busy')
'''
    argv = [sys.executable, '-c', probe, str(Path(tooling.__file__).parents[1]), str(root)]
    # On Windows the child starts PowerShell to check the root's ACL, which a
    # busy machine can take well over 15 seconds to do.
    with tooling._exclusive_lock(root):
        blocked = subprocess.run(argv, capture_output=True, text=True, timeout=120)
        assert blocked.returncode == 0, blocked.stderr
        assert blocked.stdout.strip() == 'busy'
    acquired = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    assert acquired.returncode == 0, acquired.stderr
    assert acquired.stdout.strip() == 'acquired'


@pytest.fixture
def box(tmp_path, monkeypatch):
    """A sandbox rooted under the test's own temp directory."""
    monkeypatch.setattr(sandbox, 'SANDBOX_BASE', tmp_path / 'dt')
    made = sandbox.create()
    yield made
    try:
        if made.root.exists():
            sandbox.remove(made)
    except sandbox.SandboxError:
        pass


def _receipt(tmp_path, roles=None) -> receipt.Receipt:
    return receipt.Receipt(
        path=tmp_path / 'receipt.json',
        profile='test',
        run_id='r1',
        started_at='2026-08-19T00:00:00Z',
        roles=roles or {},
    )


@pytest.mark.parametrize('installer', ['uv', 'pipx'])
def test_installer_uses_its_own_layout_and_downloads_requested_python(box, tmp_path, monkeypatch, installer):
    from dataclasses import replace
    from types import SimpleNamespace

    box = replace(box, installer=installer)
    environment = sandbox.child_env(box)
    assert Path(environment['UV_TOOL_DIR']).is_relative_to(box.root)
    assert Path(environment['UV_PYTHON_INSTALL_DIR']).is_relative_to(box.root)
    assert Path(environment['UV_TOOL_BIN_DIR']) == box.bin_dir
    assert box.venv_python.is_relative_to(box.root / ('uv-tools' if installer == 'uv' else 'pipx'))
    drive = runner.Runner(box, _receipt(tmp_path, roles=box.roles()))
    calls = []

    def install(command, **kwargs):
        calls.append(command)
        box.daecore_exe.touch()
        return SimpleNamespace(ok=True, duration_ms=1)

    monkeypatch.setattr(drive, '_launch', install)
    result = drive.install_exact_wheel(tmp_path / 'candidate.whl', Path(sys.executable),
                                      artifact_role='candidate', python_request='3.13')
    assert result.status == receipt.STATUS_PASSED
    command = calls[0]
    assert command[command.index('--python') + 1] == '3.13'
    assert ('tool' in command) == (installer == 'uv')
    assert ('--fetch-python=missing' in command) == (installer == 'pipx')
    drive.receipt.close()


@pytest.mark.parametrize(('installer', 'removal'), [
    ('uv', ('-m', 'uv', '--no-config', 'tool', 'uninstall', 'daecore')),
    ('pipx', ('-m', 'pipx', 'uninstall', 'daecore')),
])
def test_package_removal_uses_the_installer_that_installed_it(box, tmp_path, monkeypatch, installer, removal):
    """The one step product uninstall leaves to the user, through the sandbox's installer."""
    from dataclasses import replace

    box = replace(box, installer=installer)
    drive = runner.Runner(box, _receipt(tmp_path, roles=box.roles()))
    calls = []
    monkeypatch.setattr(drive, '_launch', lambda command, **kwargs: calls.append((command, kwargs)) or 'outcome')

    assert drive.uninstall_package(Path(sys.executable)) == 'outcome'
    command, kwargs = calls[0]
    assert command == (str(Path(sys.executable)), *removal)
    assert kwargs['cwd'] == box.root
    drive.receipt.close()


# --- environment containment ------------------------------------------------

def test_operator_daecore_variables_never_reach_a_child(box, monkeypatch) -> None:
    """The measured leak: an ordinary shell already exports these.

    Inheriting `DAECORE_HOME` would point a scenario at the operator's real
    installation; inheriting a tuning variable would silently change what the
    run proves while still reporting a pass.
    """
    monkeypatch.setenv('DAECORE_HOME', str(Path.home() / '.daecore'))
    monkeypatch.setenv('DAECORE_PROFILE_RECALL', '0')
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')

    env = sandbox.child_env(box)

    assert env['DAECORE_HOME'] == str(box.home)
    assert 'DAECORE_PROFILE_RECALL' not in env
    assert 'DAECORE_RERANK_MODE' not in env
    assert sandbox.assert_no_ambient_leak(), (
        'the fixture set operator variables; the leak report must see them'
    )


def test_pythonpath_never_reaches_a_child(box, monkeypatch) -> None:
    """A PYTHONPATH entry is exactly how the checkout would shadow the wheel."""
    monkeypatch.setenv('PYTHONPATH', str(sandbox.repository_root() / 'src'))

    assert 'PYTHONPATH' not in sandbox.child_env(box)


def test_the_program_files_roots_reach_a_child_for_the_driver_probe(
    box, monkeypatch
) -> None:
    """NVML resolves the driver's management library under the program-files root.

    Without it ``nvidia-smi`` exits 255, the residency probe reads free
    accelerator memory as unknown, and a candidate update that must re-embed
    escalates to the offline path on every host below 16 GiB of VRAM, which is
    how a whole update rehearsal failed on 2026-09-10. The variables name
    operating-system locations, never operator state, so passing them keeps
    the allow-list honest rather than widening it.
    """
    monkeypatch.setenv('ProgramFiles', 'C:/Program Files')
    monkeypatch.setenv('ProgramW6432', 'C:/Program Files')

    env = sandbox.child_env(box)

    assert env['ProgramFiles'] == 'C:/Program Files'
    assert env['ProgramW6432'] == 'C:/Program Files'


def test_release_children_block_the_operator_keychain_and_weak_fallback(box) -> None:
    release_env = sandbox.child_env(box, allow_weak_encryption=False)
    quick_env = sandbox.child_env(box, allow_weak_encryption=True)

    assert release_env['PYTHON_KEYRING_BACKEND'] == (
        'keyring.backends.null.Keyring'
    )
    assert 'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK' not in release_env
    assert quick_env['DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK'] == '1'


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
        'HF_HUB_CACHE',
        'FASTEMBED_CACHE_PATH',
    ):
        assert name in env, f'{name} is unset; the child would pick its own'
        assert Path(env[name]).is_relative_to(box.root) or Path(
            env[name]
        ).is_relative_to(box.models_home), (
            f'{name}={env[name]} resolves outside the run root'
        )


def test_model_cache_uses_the_ordinary_installation_location(box) -> None:
    env = sandbox.child_env(box)
    assert Path(env['DAECORE_MODELS_HOME']) == Path(env['DAECORE_HOME']) / 'models'


def test_product_authority_persists_the_run_port_for_host_rendering(box) -> None:
    authority = sandbox.write_product_authority(box)

    assert authority == box.home / 'daecore.toml'
    assert f'port = {box.port}' in authority.read_text(encoding='utf-8')
    with pytest.raises(sandbox.SandboxError, match='already exists'):
        sandbox.write_product_authority(box)


def test_update_authority_keeps_only_its_sandbox_daemon_resident(box) -> None:
    from daecore.config import parse_authority_document

    authority = sandbox.write_product_authority(
        box,
        keep_daemon_running=True,
    )

    parsed = tomllib.loads(authority.read_text(encoding='utf-8'))
    assert parsed['daemon']['keep_running'] is True
    # An ignored key would surface as Doctor attention the verifier refuses.
    assert parse_authority_document(authority.read_bytes(), source=authority).unknown_keys == ()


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

    assert [path.name for path in base.iterdir()] == [sandbox.BASE_SENTINEL_NAME]


def test_a_root_another_run_claims_first_is_never_reclaimed(tmp_path, monkeypatch) -> None:
    """Two runs can see one name free; the run that loses the race takes another, never the winner's root."""
    base = tmp_path / 'dt'
    monkeypatch.setattr(sandbox, 'SANDBOX_BASE', base)
    original = Path.mkdir
    claimed = []

    def another_run_claims_it(path, *args, **kwargs):
        if not claimed and len(path.name) == sandbox.RUN_DIRECTORY_DIGITS and path.parent.name == base.name:
            original(path)
            (path / 'winner.txt').write_text('another run', encoding='utf-8')
            claimed.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'mkdir', another_run_claims_it)
    made = sandbox.create()
    try:
        assert claimed and made.root != claimed[0]
        assert (claimed[0] / 'winner.txt').read_text(encoding='utf-8') == 'another run'
    finally:
        try:
            sandbox.remove(made)
        except sandbox.SandboxError:
            pass


def test_sandbox_refuses_a_foreign_existing_runs_root(tmp_path, monkeypatch) -> None:
    base = tmp_path / 'foreign-runs'
    base.mkdir()
    (base / 'operator.txt').write_text('keep', encoding='utf-8')
    monkeypatch.setattr(sandbox, 'SANDBOX_BASE', base)

    with pytest.raises(sandbox.SandboxError, match='without its sentinel'):
        sandbox.create()

    assert (base / 'operator.txt').read_text(encoding='utf-8') == 'keep'


def test_runs_root_sentinel_cannot_override_a_foreign_owner(
    tmp_path,
    monkeypatch,
) -> None:
    base = tmp_path / 'foreign-owner'
    base.mkdir()
    current_sid = 'S-1-5-21-1-2-3-1001'
    (base / sandbox.BASE_SENTINEL_NAME).write_text(
        json.dumps({
            'schema': sandbox.BASE_SENTINEL_SCHEMA,
            'canonical_path': str(base.resolve(strict=False)),
            'created_by_pid': os.getpid(),
            'created_at_unix': 1_800_000_000.0,
            'user_sid': current_sid,
        }),
        encoding='utf-8',
    )
    monkeypatch.setattr(
        sandbox,
        '_windows_path_security',
        lambda _path: {
            'owner_sid': 'S-1-5-21-9-8-7-1002',
            'protected': True,
            'rules': [],
        },
    )

    with pytest.raises(sandbox.SandboxError, match='not owned by the current user'):
        sandbox._validate_existing_base(base.resolve(strict=False), current_sid)


def test_a_root_another_account_created_is_refused_by_name(tmp_path) -> None:
    """One account owns the fixed sandbox root; another account is told so."""
    base = tmp_path / 'other-account'
    base.mkdir()
    (base / sandbox.BASE_SENTINEL_NAME).write_text(
        json.dumps({
            'schema': sandbox.BASE_SENTINEL_SCHEMA,
            'canonical_path': str(base.resolve(strict=False)),
            'created_by_pid': os.getpid(),
            'created_at_unix': 1_800_000_000.0,
            'user_sid': 'S-1-5-21-9-8-7-1002',
        }),
        encoding='utf-8',
    )

    with pytest.raises(sandbox.SandboxError, match='belongs to another account'):
        sandbox._validate_existing_base(base.resolve(strict=False), 'S-1-5-21-1-2-3-1001')


def test_runs_root_refuses_a_weakened_acl(tmp_path, monkeypatch) -> None:
    base = tmp_path / 'shared-runs'
    base.mkdir()
    current_sid = 'S-1-5-21-1-2-3-1001'
    (base / sandbox.BASE_SENTINEL_NAME).write_text(
        json.dumps({
            'schema': sandbox.BASE_SENTINEL_SCHEMA,
            'canonical_path': str(base.resolve(strict=False)),
            'created_by_pid': os.getpid(),
            'created_at_unix': 1_800_000_000.0,
            'user_sid': current_sid,
        }),
        encoding='utf-8',
    )
    monkeypatch.setattr(
        sandbox,
        '_windows_path_security',
        lambda _path: {
            'owner_sid': current_sid,
            'protected': False,
            'rules': [],
        },
    )

    with pytest.raises(sandbox.SandboxError, match='ACL is not private'):
        sandbox._validate_existing_base(base.resolve(strict=False), current_sid)


@pytest.mark.skipif(os.name != 'nt', reason='Windows ACL contract')
def test_existing_runs_root_does_not_reapply_inheritable_acl(
    tmp_path,
    monkeypatch,
) -> None:
    base = tmp_path / 'owned-runs'
    base.mkdir()
    user_sid = sandbox._windows_user_sid()
    (base / sandbox.BASE_SENTINEL_NAME).write_text(
        json.dumps({
            'schema': sandbox.BASE_SENTINEL_SCHEMA,
            'canonical_path': str(base.resolve(strict=False)),
            'created_by_pid': os.getpid(),
            'created_at_unix': 1_800_000_000.0,
            'user_sid': user_sid,
        }),
        encoding='utf-8',
    )
    monkeypatch.setattr(sandbox, 'SANDBOX_BASE', base)
    monkeypatch.setattr(
        sandbox,
        '_restrict_windows_base',
        lambda *_args: pytest.fail('an owned populated base must not be rewritten'),
    )

    assert sandbox._ensure_base() == base.resolve(strict=False)


def _age_run_sentinel(box, *, retained: bool = False) -> float:
    path = box.root / sandbox.SENTINEL_NAME
    payload = json.loads(path.read_text(encoding='utf-8'))
    payload['created_at_unix'] = 1_800_000_000.0
    payload['retained'] = retained
    path.write_text(json.dumps(payload), encoding='utf-8')
    return payload['created_at_unix']


def test_a_live_verifier_lease_prevents_orphan_reaping(box, monkeypatch) -> None:
    created = _age_run_sentinel(box)
    monkeypatch.setattr(sandbox, 'port_in_use', lambda _port: False)

    removed = sandbox._reap_abandoned(
        box.root.parent, now=created + 7200, min_age_sec=3600,
    )

    assert removed == ()
    assert box.root.exists()


def test_a_hard_killed_run_is_reaped_after_the_safety_grace(
    box,
    monkeypatch,
) -> None:
    created = _age_run_sentinel(box)
    sandbox._release_run_lock(box.run_id)
    monkeypatch.setattr(sandbox, 'port_in_use', lambda _port: False)

    removed = sandbox._reap_abandoned(
        box.root.parent, now=created + 7200, min_age_sec=3600,
    )

    assert removed == (box.run_id,)
    assert not box.root.exists()


def test_an_explicitly_retained_run_is_never_reaped(box, monkeypatch) -> None:
    created = _age_run_sentinel(box, retained=True)
    sandbox._release_run_lock(box.run_id)
    monkeypatch.setattr(sandbox, 'port_in_use', lambda _port: False)

    removed = sandbox._reap_abandoned(
        box.root.parent, now=created + 7200, min_age_sec=3600,
    )

    assert removed == ()
    assert box.root.exists()


def test_an_unexpected_abort_can_mark_an_existing_run_retained(
    box,
    monkeypatch,
) -> None:
    created = _age_run_sentinel(box)
    sandbox.retain(box)
    sandbox._release_run_lock(box.run_id)
    monkeypatch.setattr(sandbox, 'port_in_use', lambda _port: False)

    removed = sandbox._reap_abandoned(
        box.root.parent, now=created + 7200, min_age_sec=3600,
    )

    assert removed == ()
    payload = json.loads(
        (box.root / sandbox.SENTINEL_NAME).read_text(encoding='utf-8')
    )
    assert payload['retained'] is True


def test_cleanup_validates_the_existing_base_without_recreating_it(
    box,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        sandbox,
        '_ensure_base',
        lambda: pytest.fail('cleanup must not create or repair its parent'),
    )

    sandbox.remove(box)

    assert not box.root.exists()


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

    with pytest.raises(sandbox.SandboxError, match='not owned|unsentinelled'):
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


@pytest.mark.parametrize('shared_binary', [False, True])
def test_running_daemon_proof_matches_pidfile_health_and_sandbox_python(
    box,
    monkeypatch,
    shared_binary,
) -> None:
    python = box.root / 'runtime' / 'python.exe'
    python.parent.mkdir()
    if shared_binary:
        try:
            python.symlink_to(sys.executable)
        except OSError as exc:
            if os.name == 'nt' and getattr(exc, 'winerror', None) == 1314:
                pytest.skip('this Windows account cannot create the POSIX interpreter link')
            raise
    else:
        python.touch()
    (box.home / 'daemon.pid').write_text(
        json.dumps({
            'schema': 3,
            'state': 'running',
            'pid': 4312,
            'host': '127.0.0.1',
            'port': box.port,
            'runtime_fingerprint': 'a' * 32,
            'python_executable': str(python),
            'attach_token': 'run-secret',
        }),
        encoding='utf-8',
    )

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return json.dumps({
                'pid': 4312,
                'runtime_fingerprint': 'a' * 32,
            }).encode('utf-8')

    monkeypatch.setattr(sandbox, 'open_daemon_request', lambda *_args, **_kwargs: Response())

    assert sandbox.owned_daemon_health(box) == {
        'pidfile_schema': 3,
        'pid': 4312,
        'runtime_fingerprint': 'a' * 32,
        'pid_matches_health': True,
        'fingerprint_matches_health': True,
        'port_matches_sandbox': True,
        'python_environment_inside_sandbox': True,
    }


def test_a_bare_listener_cannot_prove_daemon_ownership(box, monkeypatch) -> None:
    monkeypatch.setattr(
        sandbox,
        'open_daemon_request',
        lambda *_args, **_kwargs: pytest.fail('health must not run without a pidfile'),
    )

    assert sandbox.owned_daemon_health(box) is None


def test_daemon_identity_rejects_a_health_fingerprint_mismatch(
    box,
    monkeypatch,
) -> None:
    python = box.root / 'runtime' / 'python.exe'
    python.parent.mkdir()
    python.touch()
    (box.home / 'daemon.pid').write_text(
        json.dumps({
            'schema': 3,
            'state': 'running',
            'pid': 4312,
            'host': '127.0.0.1',
            'port': box.port,
            'runtime_fingerprint': 'a' * 32,
            'python_executable': str(python),
            'attach_token': 'run-secret',
        }),
        encoding='utf-8',
    )

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return json.dumps({
                'pid': 4312,
                'runtime_fingerprint': 'b' * 32,
            }).encode('utf-8')

    monkeypatch.setattr(sandbox, 'open_daemon_request', lambda *_args, **_kwargs: Response())

    assert sandbox.owned_daemon_health(box) is None


# --- shadow detection -------------------------------------------------------

def test_a_checkout_package_root_is_reported_as_shadowed(tmp_path) -> None:
    repo = sandbox.repository_root()

    assert not sandbox.shadow_free(str(repo / 'src' / 'daecore' / '__init__.py'))
    # Outside the checkout on any platform: a Windows-shaped literal resolves
    # under the working directory elsewhere, which would be inside the repo.
    assert sandbox.shadow_free(str(tmp_path / 'site-packages' / 'daecore' / '__init__.py'))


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

    step = drive.prove_not_shadowed(artifact_role='candidate')

    assert step.status == receipt.STATUS_FAILED
    assert 'exact sandbox venv' in step.detail


@pytest.mark.parametrize('actual,passed', [('3.13.16', True), ('3.14.7', False), ('', False)])
def test_import_proof_checks_requested_python(box, tmp_path, monkeypatch, actual, passed):
    book = _receipt(tmp_path, roles=box.roles())
    drive = runner.Runner(box, book)
    root = box.venv_python.parent.parent / 'Lib/site-packages/daecore/__init__.py'
    monkeypatch.setattr(sandbox, 'interpreter_report', lambda _box: {
        'package_root': str(root), 'version': '0.2.0', 'python_version': actual,
        'sys_path': [], 'executable': str(box.venv_python),
    })
    step = drive.prove_not_shadowed(artifact_role='candidate', expected_python='3.13')
    assert (step.status == receipt.STATUS_PASSED) == passed
    assert step.data['python_version'] == actual
    assert step.data['requested_python_matches'] == passed


def test_installed_distribution_records_dependency_check_inventory_and_entry_points(
    box,
    tmp_path,
    monkeypatch,
) -> None:
    book = _receipt(tmp_path, roles=box.roles())
    drive = runner.Runner(box, book)
    box.daecore_exe.touch()
    box.mcp_exe.touch()
    uv = box.venv_python.with_name('uv.exe' if os.name == 'nt' else 'uv')
    check = (str(uv), 'pip', 'check', '--no-config', '--python', str(box.venv_python))
    outcomes = iter((
        runner.Outcome(
            command=check,
            returncode=0,
            stdout='All installed packages are compatible\n',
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
                    'daecore-mcp': '_daecore_entry:main',
                },
            }) + '\n',
            stderr='',
            duration_ms=20.0,
        ),
    ))
    launched = []
    monkeypatch.setattr(
        drive, '_launch', lambda command, **kwargs: launched.append((command, kwargs)) or next(outcomes),
    )

    steps = drive.verify_installed_distribution(
        artifact_role='candidate', expected_version='0.2.0',
    )

    assert [step.status for step in steps] == [
        receipt.STATUS_PASSED,
        receipt.STATUS_PASSED,
    ]
    # The runtime carries no pip: its own uv checks it without pinned installs.
    assert launched[0][0] == check and launched[0][1]['pin_dependencies'] is False
    inventory = steps[1].data['distributions']
    assert inventory[0] == {'name': 'daecore', 'version': '0.2.0'}
    assert steps[1].data['entry_points'] == {
        'daecore': '_daecore_entry:main',
        'daecore-mcp': '_daecore_entry:main',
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
            command=('uv', 'pip', 'check'),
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

    steps = drive.verify_installed_distribution(
        artifact_role='candidate', expected_version='0.2.0',
    )

    assert steps[1].status == receipt.STATUS_FAILED
