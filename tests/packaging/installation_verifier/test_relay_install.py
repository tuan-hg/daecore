"""Installed comparisons must keep using the wheel inventory when local files change."""
import hashlib
import os
from pathlib import Path

import pytest
import relay_artifact
import relay_wheel
from installation_verifier.relay_install import RelayWheel


@pytest.fixture
def installation(tmp_path):
    site = tmp_path / 'Lib/site-packages'
    folder = site / relay_wheel.DIRECTORY
    folder.mkdir(parents=True)
    program = folder / relay_wheel.program_name()
    launcher = site / 'daecore/relay.py'
    checker = folder / relay_artifact.checker_name()
    files = (program, checker, launcher, folder / 'THIRD-PARTY.txt', site / '_daecore_entry.py')
    for path in files:
        path.write_text(path.name, encoding='utf-8')
        path.chmod(0o700 if path in (program, checker) else 0o600)
    members = {file.relative_to(site).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest() for file in files}
    wheel = RelayWheel(Path('fixture.whl'), '0' * 64, members)
    return wheel, tmp_path / 'Scripts/python.exe', program, launcher


def test_disk_readback_checks_the_whole_package_and_all_neighbors(installation):
    wheel, python, program, launcher = installation
    assert wheel.installed(python) == (program, launcher)
    (program.parent / 'extra.dist-info').mkdir()
    with pytest.raises(ValueError, match='unexpected contents'):
        wheel.installed(python)
    (program.parent / 'extra.dist-info').rmdir()
    (launcher.parent.parent / '_daecore_entry.py').write_bytes(b'changed')
    with pytest.raises(ValueError, match='installed payload differs'):
        wheel.installed(python)


def test_the_same_bytes_through_an_alias_do_not_qualify(installation, tmp_path):
    wheel, python, program, launcher = installation
    alias = tmp_path / 'alias'
    for path in (program, launcher, program.with_name('THIRD-PARTY.txt'),
                 program.with_name(relay_artifact.checker_name())):
        alias.hardlink_to(path)
        with pytest.raises(ValueError, match='regular copy'):
            wheel.installed(python)
        alias.unlink()
    assert wheel.installed(python) == (program, launcher)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX directory links and permission bits')
def test_writable_or_redirected_installation_is_refused(installation, tmp_path):
    wheel, python, program, launcher = installation
    launcher.chmod(0o620)
    with pytest.raises(ValueError, match='regular copy'):
        wheel.installed(python)
    launcher.chmod(0o600)
    program.parent.chmod(0o770)
    with pytest.raises(ValueError, match='untrusted'):
        wheel.installed(python)
    program.parent.chmod(0o700)
    target = program.parent.rename(tmp_path / 'elsewhere')
    program.parent.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match='redirected'):
        wheel.installed(python)
