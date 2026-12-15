"""Explicit drills for an installed platform wheel. Keep destructive probes on separate copies."""
from __future__ import annotations

import base64
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.relay._support import ROOT
from tests.relay.contract._peer import serving
from tests.relay.contract._process import Relay, result


def test_tool_install_exposes_the_verified_app_in_an_empty_home(wheel_trial, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    from installation_verifier import sandbox

    monkeypatch.setattr(sandbox, 'SANDBOX_BASE', tmp_path / 'runs')
    box = sandbox.create(installer='uv')
    try:
        env = sandbox.child_env(box, allow_weak_encryption=False)
        wheel = wheel_trial.wheel
        # Tool install has no runtime --require-hashes. Offer only the two
        # checked wheels in a fresh directory inside this verifier sandbox.
        local = box.root / 'packages'
        local.mkdir()
        app = local / wheel.path.name
        shutil.copyfile(wheel.path, app)
        assert hashlib.sha256(app.read_bytes()).hexdigest() == wheel.sha256
        uv, = wheel_trial.tools.glob('uv-*.whl')
        dep = local / uv.name
        shutil.copyfile(uv, dep)
        lock = (ROOT / 'src/daecore/_release/tools.lock').read_text(encoding='utf-8')
        assert '--hash=sha256:' + hashlib.sha256(dep.read_bytes()).hexdigest() in lock.split()
        subprocess.run([*wheel_trial.uv, 'tool', 'install', '--no-index', '--find-links', local,
                        '--link-mode', 'copy', '--python', wheel_trial.python, app],
                       env=env, cwd=box.workspace, check=True, timeout=90)
        program, _ = wheel.installed(box.venv_python)
        if os.name == 'nt':
            import win32api

            # Read the installed executable through Windows, including the
            # translation a process viewer uses to find its display name.
            language, encoding = win32api.GetFileVersionInfo(str(program), r'\VarFileInfo\Translation')[0]
            prefix = f'\\StringFileInfo\\{language:04x}{encoding:04x}\\'
            assert win32api.GetFileVersionInfo(str(program), prefix + 'FileDescription') == 'Daecore Agent Connection'
            assert win32api.GetFileVersionInfo(str(program), prefix + 'ProductName') == 'Daecore'
            assert win32api.GetFileVersionInfo(str(program), prefix + 'OriginalFilename') == program.name
        assert box.daecore_exe.is_file()
        result = subprocess.run([box.daecore_exe, '--version'], cwd=box.workspace, capture_output=True, text=True,
                                check=True, env=env, timeout=30)
        assert result.stdout.strip() == f"daecore {wheel.path.name.split('-')[1]}"
    finally:
        sandbox.remove(box)


def test_a_different_archive_never_reaches_the_installer(wheel_trial, tmp_path):
    wheel = wheel_trial.wheel
    copy = tmp_path / wheel.path.name
    copy.write_bytes(wheel.path.read_bytes() + b'different')
    with pytest.raises(ValueError, match='SHA-256'):
        wheel.read(copy, wheel.sha256)
    with pytest.raises(ValueError, match='SHA-256'):
        wheel.read(wheel.path, '0' * 64)


def test_a_modified_install_does_not_get_a_command_even_if_record_agrees(wheel_trial):
    wheel_trial.install()
    command = wheel_trial.command()
    program, launcher = Path(command[0]), Path(command[-1])
    package = launcher.parent
    record, = package.parent.glob('daecore-*.dist-info/RECORD')
    original = record.read_bytes()

    def digest(data):
        return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=')

    for path in (program, launcher, program.with_name('THIRD-PARTY.txt'), package / '__init__.py'):
        data = path.read_bytes()
        changed = data[:-1] + bytes([data[-1] ^ 1])
        path.write_bytes(changed)
        assert digest(data) in original
        record.write_bytes(original.replace(digest(data), digest(changed)))
        with pytest.raises(ValueError, match='installed payload differs'):
            wheel_trial.command()
        path.write_bytes(data)
        record.write_bytes(original)
    record.write_bytes(b'')
    launcher.unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        wheel_trial.command()
    assert program.is_file()


def test_links_unexpected_neighbors_and_missing_execution_permission_are_refused(wheel_trial, tmp_path):
    wheel_trial.install()
    command = wheel_trial.command()
    program, launcher = Path(command[0]), Path(command[-1])
    for path in (program, launcher):
        alias = tmp_path / 'alias'
        alias.hardlink_to(path)
        with pytest.raises(ValueError, match='private regular copy'):
            wheel_trial.command()
        alias.unlink()
    other = program.with_name('extra.dll')
    other.write_bytes(b'')
    with pytest.raises(ValueError, match='unexpected contents'):
        wheel_trial.command()
    other.unlink()
    if os.name != 'nt':
        program.chmod(0o600)
        with pytest.raises(ValueError, match='not executable'):
            wheel_trial.command()
        program.chmod(0o700)
    assert wheel_trial.command() == command


def test_same_version_repair_must_restore_exact_bytes_before_launch(wheel_trial, tmp_path):
    wheel_trial.install()
    command = wheel_trial.command()
    program = Path(command[0])
    program.write_bytes(b'broken')
    with pytest.raises(ValueError, match='installed payload differs'):
        wheel_trial.command()
    wheel_trial.install()
    # An installer may reuse this version or repair it. Neither is proof.
    if program.read_bytes() == b'broken':
        print('Same-version install reused the damaged file')
        with pytest.raises(ValueError, match='installed payload differs'):
            wheel_trial.command()
    else:
        assert wheel_trial.command() == command
        print('Same-version install replaced the damaged file')
        program.write_bytes(b'broken')
    wheel_trial.install(repair=True)
    assert wheel_trial.command() == command
    relay = Relay(wheel_trial.command(), tmp_path)
    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        assert host.call('tools/call', 1, name='remember') == result(1, {'echo': 1})
        assert [frame['id'] for frame in peer.matching('tools/call')] == [1]
