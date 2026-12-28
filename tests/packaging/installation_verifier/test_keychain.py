"""Hosted verifier runs isolate strong keys in the installed child's home."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from installation_verifier import keychain, profiles, runner, sandbox


@pytest.fixture
def linux_session(monkeypatch):
    monkeypatch.setattr(keychain, 'sys', SimpleNamespace(platform='linux'))
    monkeypatch.setenv('GITHUB_ACTIONS', 'true')
    monkeypatch.setenv('RUNNER_ENVIRONMENT', 'github-hosted')
    monkeypatch.setenv('DBUS_SESSION_BUS_ADDRESS', 'unix:path=/tmp/private-verifier-bus')


@pytest.mark.parametrize('name,value', [
    ('GITHUB_ACTIONS', 'false'), ('RUNNER_ENVIRONMENT', 'self-hosted'),
    ('DBUS_SESSION_BUS_ADDRESS', ''), ('DBUS_SESSION_BUS_ADDRESS', 'tcp:host=localhost'),
])
def test_linux_requires_a_hosted_session_with_a_local_bus(linux_session, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match='private D-Bus'):
        keychain.require_linux_session()


@pytest.mark.parametrize('accepted', [
    ['--profile', 'release'], ['--profile', 'published-update', '--baseline-manifest', 'earlier.json'],
])
def test_linux_keyring_is_only_an_option_where_setup_proves_it(verify_installation, linux_session, accepted, capsys):
    parser = verify_installation._argument_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(['--profile', 'release', '--macos-keychain', '--linux-keyring'])
    args = parser.parse_args(['--profile', 'quick', '--linux-keyring'])
    with pytest.raises(SystemExit):
        verify_installation._refuse_incoherent_options(parser, args, profiles.resolve(args.profile))
    assert '--linux-keyring requires --profile published-update or release' in capsys.readouterr().err
    args = parser.parse_args([*accepted, '--linux-keyring'])
    verify_installation._refuse_incoherent_options(parser, args, profiles.resolve(args.profile))


def test_linux_keyring_refuses_storage_outside_the_run(tmp_path, linux_session):
    with pytest.raises(RuntimeError, match='inside the sandbox'):
        keychain.start_linux_keyring(tmp_path, environment={'HOME': str(tmp_path), 'XDG_DATA_HOME': str(tmp_path.parent)})


@pytest.fixture
def daemon(monkeypatch):
    import io
    import subprocess

    class PrivatePipe(io.BytesIO):
        def close(self):
            self.password = self.getvalue()
            super().close()

    class Process:
        pid = 42
        code = None
        stdin = PrivatePipe()

        def __init__(self, command, **options):
            self.command = command
            self.options = options

        def poll(self):
            return self.code

        def wait(self, timeout):
            if self.code is None:
                raise subprocess.TimeoutExpired(self.command, timeout)
            return self.code

        def terminate(self):
            self.code = -15

    children = []

    def launch(*args, **options):
        process = Process(*args, **options)
        children.append(process)
        return process

    monkeypatch.setattr(keychain.subprocess, 'Popen', launch)
    return children


def test_only_the_opted_in_linux_children_use_the_private_bus(tmp_path, linux_session, monkeypatch, daemon):
    monkeypatch.setattr(sandbox, 'SANDBOX_BASE', tmp_path / 'runs')
    box = sandbox.create()
    try:
        calls = []
        with monkeypatch.context() as linux:
            linux.setattr(sandbox, 'os', SimpleNamespace(name='posix', environ=os.environ, pathsep=':'))
            def bus(command, **options):
                calls.append(command)
                return SimpleNamespace(returncode=int(len(calls) == 1), stdout='uint32 42')

            linux.setattr(keychain.subprocess, 'run', bus)
            drive = runner.Runner(box, SimpleNamespace(), allow_weak_encryption=False)
            default = drive.child_environment()
            assert 'DBUS_SESSION_BUS_ADDRESS' not in default
            drive.linux_keyring = keychain.start_linux_keyring(box.root, environment=default)
            env = drive.child_environment()
            assert env['DBUS_SESSION_BUS_ADDRESS'] == os.environ['DBUS_SESSION_BUS_ADDRESS']
            assert env['PYTHON_KEYRING_BACKEND'] == 'keyring.backends.SecretService.Keyring'
            assert Path(env['XDG_RUNTIME_DIR']).parent == box.root.resolve()
            assert 'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK' not in env
            child, = daemon
            assert child.command == ['/usr/bin/gnome-keyring-daemon', '--foreground', '--unlock', '--components=secrets']
            assert child.options['env'] == env and child.options['start_new_session']
            assert child.stdin.closed and child.options['stdin'] == keychain.subprocess.PIPE
            assert child.stdin.password and child.stdin.password.decode() not in repr((env, child.command, calls))
            assert len(calls) == 2 and all('string:org.freedesktop.secrets' in command for command in calls)
            child.code = -9
            with pytest.raises(RuntimeError, match='private Linux keyring exited .*status -9'):
                drive.child_environment()
            drive.linux_keyring.close()
            drive.allow_weak_encryption = True
            with pytest.raises(RuntimeError, match='cannot allow weak'):
                drive.child_environment()
    finally:
        sandbox.remove(box)


def test_an_unexpected_secret_service_cannot_replace_the_owned_process(tmp_path, linux_session, monkeypatch, daemon):
    monkeypatch.setattr(keychain.subprocess, 'run', lambda *a, **kw: SimpleNamespace(returncode=0, stdout='uint32 99'))
    with pytest.raises(RuntimeError, match='another process owns'):
        keychain.start_linux_keyring(tmp_path, environment={'HOME': str(tmp_path), 'XDG_DATA_HOME': str(tmp_path)})
    child, = daemon
    assert child.code == -15


@pytest.fixture
def security(tmp_path, monkeypatch):
    monkeypatch.setattr(keychain, 'sys', SimpleNamespace(platform='darwin'))
    monkeypatch.setenv('GITHUB_ACTIONS', 'true')
    monkeypatch.setenv('RUNNER_ENVIRONMENT', 'github-hosted')
    initial = [str(tmp_path / 'login with spaces.keychain-db')]
    state = {'default-keychain': initial[:], 'list-keychains': initial[:],
             'calls': [], 'homes': [], 'fail': None, 'initial': initial}

    def command(*args, environment):
        state['calls'].append(args[0])
        state['homes'].append(environment['HOME'])
        if args[0] == state['fail']:
            raise RuntimeError('injected keychain failure')
        if args[0] in ('default-keychain', 'list-keychains'):
            if '-s' in args:
                state[args[0]] = list(args[args.index('-s') + 1:])
            return '\n'.join(json.dumps(path) for path in state[args[0]])
        if args[0] == 'create-keychain':
            Path(args[-1]).write_bytes(b'owned keychain')
        if args[0] == 'delete-keychain':
            Path(args[-1]).unlink()
        return ''

    monkeypatch.setattr(keychain, '_security', command)
    return state


def test_keychain_restores_exact_paths_before_deletion(tmp_path, security):
    owned = keychain.DisposableKeychain(tmp_path, environment={'HOME': str(tmp_path)})
    assert security['default-keychain'] == security['list-keychains'] == [str(owned.path)]
    assert owned.child_backend() == 'keyring.backends.macOS.Keyring'
    owned.close()
    owned.close()
    assert security['default-keychain'] == security['list-keychains'] == security['initial']
    assert security['calls'].count('delete-keychain') == 1
    assert not owned.path.exists()
    with pytest.raises(RuntimeError, match='no longer active'):
        owned.child_backend()


def test_partial_setup_restores_account_and_removes_only_its_keychain(tmp_path, security):
    security['fail'] = 'unlock-keychain'
    with pytest.raises(RuntimeError, match='injected'):
        keychain.DisposableKeychain(tmp_path, environment={'HOME': str(tmp_path)})
    assert security['default-keychain'] == security['list-keychains'] == security['initial']
    assert not (tmp_path / 'qualification.keychain-db').exists()


def test_failed_restoration_retains_evidence_and_can_be_retried(tmp_path, security):
    owned = keychain.DisposableKeychain(tmp_path, environment={'HOME': str(tmp_path)})
    security['fail'] = 'default-keychain'
    with pytest.raises(RuntimeError, match='injected'):
        owned.close()
    assert security['list-keychains'] == security['initial']
    assert owned.path.exists() and not owned.closed
    security['fail'] = None
    owned.close()
    assert not owned.path.exists()


@pytest.mark.parametrize('variable,value', [
    ('GITHUB_ACTIONS', 'false'), ('RUNNER_ENVIRONMENT', 'self-hosted'),
])
def test_only_disposable_hosted_accounts_may_be_changed(tmp_path, security, monkeypatch, variable, value):
    monkeypatch.setenv(variable, value)
    with pytest.raises(RuntimeError, match='disposable GitHub-hosted'):
        keychain.DisposableKeychain(tmp_path, environment={'HOME': str(tmp_path)})
    assert security['calls'] == []


def test_runner_requires_strong_encryption_for_its_owned_keychain(tmp_path, security, monkeypatch):
    monkeypatch.setattr(sandbox, 'SANDBOX_BASE', tmp_path / 'runs')
    box = sandbox.create()
    try:
        with monkeypatch.context() as mac:
            mac.setattr(sandbox, 'os', SimpleNamespace(name='posix', environ=os.environ, pathsep=':'))
            drive = runner.Runner(box, SimpleNamespace(), allow_weak_encryption=False)
            owned = keychain.DisposableKeychain(box.root, environment=drive.child_environment())
            try:
                drive.macos_keychain = owned
                environment = drive.child_environment()
                assert environment['PYTHON_KEYRING_BACKEND'] == 'keyring.backends.macOS.Keyring'
                assert environment.get('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK') != '1'
                assert set(security['homes']) == {environment['HOME']} == {str(box.profile)}
                drive.allow_weak_encryption = True
                with pytest.raises(RuntimeError, match='cannot allow weak'):
                    drive.child_environment()
            finally:
                owned.close()
    finally:
        sandbox.remove(box)


def test_keychain_cannot_configure_preferences_outside_its_owned_home(tmp_path, security):
    with pytest.raises(RuntimeError, match='inside the sandbox'):
        keychain.DisposableKeychain(tmp_path, environment={'HOME': str(tmp_path.parent)})
    assert security['calls'] == []


@pytest.mark.parametrize('error,absent', [
    ('security: SecKeychainCopyDomainDefault user: A default keychain could not be found.', True),
    ('security: access denied', False),
])
def test_missing_default_is_distinct_from_an_unreadable_keychain(monkeypatch, error, absent):
    environment = {'HOME': '/owned/profile'}
    calls = []

    def command(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(returncode=1, stdout='', stderr=error)

    monkeypatch.setattr(keychain.subprocess, 'run', command)
    if absent:
        assert keychain._security('default-keychain', '-d', 'user', environment=environment) == ''
    else:
        with pytest.raises(RuntimeError, match='failed'):
            keychain._security('default-keychain', '-d', 'user', environment=environment)
    assert calls[0]['env'] is environment
