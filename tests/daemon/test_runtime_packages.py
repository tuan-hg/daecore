"""Same-release snapshots preserve actual package bytes, not version labels."""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
import subprocess
import sys
import zipfile

import pytest

from daecore.daemon.runtime.packages import capture_packages


def _distribution(site, name, files, *, origin=None):
    info = f'{name}-1.0.dist-info'
    content = {
        **files,
        f'{info}/METADATA': f'Metadata-Version: 2.1\nName: {name.replace("_", "-")}\nVersion: 1.0\n'.encode(),
        f'{info}/WHEEL': b'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n',
    }
    if origin is not None:
        content[f'{info}/direct_url.json'] = json.dumps(origin).encode()
    rows = []
    for member, data in content.items():
        path = site / member
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
        rows.append([member, f'sha256={digest}', str(len(data))])
    record = f'{info}/RECORD'
    rows.append([record, '', ''])
    with (site / record).open('w', newline='', encoding='utf-8') as output:
        csv.writer(output).writerows(rows)


@pytest.fixture
def installed(tmp_path):
    runtime = tmp_path / 'runtime'
    site = runtime / 'Lib' / 'site-packages'
    _distribution(site, 'daecore', {'daecore/__init__.py': b'__version__ = "1.0"\ndef main():\n    print("exact installed command")\n',
                                 'daecore/resource.txt': b'exact installed resource',
                                 'daecore-1.0.dist-info/entry_points.txt': b'[console_scripts]\ndaecore = daecore:main\n'},
                  origin={'url': 'file:///a/source/tree', 'dir_info': {}})
    _distribution(site, 'daecore_core', {'daecore_core/__init__.py': b'CORE = "local build"\n'})
    output = tmp_path / 'wheels'
    output.mkdir()
    return runtime, site, output


def test_snapshot_reinstalls_exact_packages_through_real_pip(installed, tmp_path):
    runtime, site, output = installed
    snapshot = capture_packages(runtime, output)
    assert snapshot.version == '1.0'
    assert len(snapshot.wheels) == 2
    # An unrelated checkout changes while the already-installed package is kept.
    (tmp_path / 'source.py').write_text('newer source bytes')
    candidate = tmp_path / 'candidate'
    subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(candidate)], check=True, capture_output=True)
    python = candidate / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    result = subprocess.run([sys.executable, '-m', 'pip', '--python', str(python), 'install',
                             '--no-index', '--no-deps', *map(str, snapshot.wheels)],
                            check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    snapshot.verify_and_restore_origins(candidate)
    from daecore.relay_support.runtime_selection import installed_package_root
    actual = installed_package_root(candidate)
    assert (actual / 'resource.txt').read_bytes() == b'exact installed resource'
    origin = actual.parent / 'daecore-1.0.dist-info' / 'direct_url.json'
    assert json.loads(origin.read_text()) == {'url': 'file:///a/source/tree', 'dir_info': {}}
    assert not (actual.parent / 'daecore_core-1.0.dist-info/direct_url.json').exists()
    launcher = candidate / ('Scripts/daecore.exe' if os.name == 'nt' else 'bin/daecore')
    env = {key: value for key, value in os.environ.items() if key not in {'PYTHONPATH', 'PYTHONHOME'}}
    invocation = subprocess.run([str(launcher)], capture_output=True, text=True, check=True, env=env)
    assert invocation.stdout.strip() == 'exact installed command'


@pytest.mark.parametrize('fault', ['changed', 'missing', 'unhashed', 'external'])
def test_snapshot_refuses_unverifiable_package(installed, fault):
    runtime, site, output = installed
    target = site / 'daecore/resource.txt'
    if fault == 'changed':
        target.write_bytes(b'different bytes, same package version')
    elif fault == 'missing':
        target.unlink()
    else:
        record = site / 'daecore-1.0.dist-info/RECORD'
        with record.open(newline='', encoding='utf-8') as source:
            rows = list(csv.reader(source))
        if fault == 'unhashed':
            rows[1][1] = ''
        else:
            rows[1][0] = '../../../outside.txt'
        with record.open('w', newline='', encoding='utf-8') as dest:
            csv.writer(dest).writerows(rows)
    with pytest.raises((RuntimeError, OSError)):
        capture_packages(runtime, output)


def test_snapshot_is_a_wheel_not_an_installed_environment_archive(installed):
    runtime, site, output = installed
    (site / 'daecore/__pycache__').mkdir()
    (site / 'daecore/__pycache__/cached.pyc').write_bytes(b'not source')
    snapshot = capture_packages(runtime, output)
    # The snapshot lists its wheels in the order the system lists the installed distributions.
    daecore_wheel, = (wheel for wheel in snapshot.wheels if os.path.basename(wheel).startswith('daecore-'))
    with zipfile.ZipFile(daecore_wheel) as archive:
        assert archive.read('daecore/resource.txt') == b'exact installed resource'
        assert all('direct_url.json' not in name and '__pycache__' not in name for name in archive.namelist())


@pytest.mark.parametrize('has_checker', [False, True])
def test_profile_change_keeps_only_the_bundled_programs_executable(tmp_path, monkeypatch, has_checker):
    from daecore import package_install, relay_payload
    from daecore.relay_support.runtime_selection import installed_package_root

    # Exercise cache sharing even on systems where uv defaults to cloning.
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'cache'))
    monkeypatch.setenv('UV_LINK_MODE', 'hardlink')
    runtime = tmp_path / 'runtime'
    site = runtime / 'lib/python3/site-packages'
    output = tmp_path / 'wheels'
    output.mkdir()
    member = relay_payload.PROGRAM_PATH
    files = {'daecore/__init__.py': b'', 'daecore/relay.py': b'helper', member: b'program',
             'daecore/_relay/THIRD-PARTY.txt': b'license'}
    if has_checker:
        files[relay_payload.CHECKER_PATH] = b'checker'
    _distribution(site, 'daecore', files)
    _distribution(site, 'daecore_core', {'daecore_core/__init__.py': b''})
    (site / member).chmod(0o755)
    if has_checker:
        (site / relay_payload.CHECKER_PATH).chmod(0o755)
    (site / 'daecore/relay.py').chmod(0o755)
    snapshot = capture_packages(runtime, output)
    candidate = tmp_path / 'restored'
    subprocess.run([sys.executable, '-m', 'venv', '--without-pip', candidate], check=True, capture_output=True)
    python = package_install.runtime_executable(candidate, 'python')
    package_install.install_wheels(str(python), snapshot.wheels)
    package = installed_package_root(candidate)
    program = package / '_relay' / relay_payload.PROGRAM
    snapshot.verify_and_restore_origins(candidate)
    for path in (program, package / 'relay.py', program.with_name(relay_payload.NOTICES)):
        assert path.stat().st_nlink == 1, path
    if has_checker:
        checker = program.with_name(relay_payload.CHECKER)
        assert checker.stat().st_nlink == 1 and checker.read_bytes() == b'checker'
        assert os.access(checker, os.X_OK)
    if os.name == 'nt':
        return  # Only POSIX encodes executable permissions in the wheel.
    assert os.access(program, os.X_OK)
    assert not os.access(package / 'relay.py', os.X_OK)
    assert not os.access(package / '_relay/THIRD-PARTY.txt', os.X_OK)
    program.chmod(0o600)
    with pytest.raises(RuntimeError, match='executable'):
        snapshot.verify_and_restore_origins(candidate)
    (site / member).chmod(0o600)
    second = tmp_path / 'later'
    second.mkdir()
    with pytest.raises(RuntimeError, match='executable'):
        capture_packages(runtime, second)


@pytest.mark.parametrize('namespace', ['daecore', 'daecore_core'])
@pytest.mark.parametrize('boundary', ['capture', 'candidate'])
def test_both_package_trees_refuse_unrecorded_content(installed, namespace, boundary):
    runtime, site, output = installed
    if boundary == 'candidate':
        snapshot = capture_packages(runtime, output)
    (site / namespace / 'extra.py').write_text('unrecorded executable code')
    with pytest.raises(RuntimeError, match='tree and its file record disagree'):
        if boundary == 'capture':
            capture_packages(runtime, output)
        else:
            snapshot.verify_and_restore_origins(runtime)
