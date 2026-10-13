"""The pip process owns its wheel dependency through parent exit and failure."""
from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
import time
import venv
from pathlib import Path

import pytest

from daecore.package_install import pip_command
from daecore.work import WorkArea


@pytest.fixture
def pip_runtime(tmp_path):
    """A selected installed pip double, independent of ambient import paths."""
    root = tmp_path / 'runtime'
    venv.EnvBuilder(with_pip=False).create(root)
    python = root / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    result = subprocess.run([str(python), '-I', '-c', 'import sysconfig; print(sysconfig.get_path("purelib"))'],
                            capture_output=True, text=True, check=True, timeout=15)
    modules = Path(result.stdout.strip())
    # Production leased builds use the prepared current Daecore runtime. Pin
    # that runtime's installed dependencies here, including Windows file ACLs,
    # instead of inheriting the unrelated base interpreter's packages.
    (modules / 'prepared-runtime.pth').write_text(
        f'import site; site.addsitedir({sysconfig.get_path("purelib")!r})\n', encoding='utf-8',
    )
    return str(python), modules


@pytest.mark.parametrize('operation', ['wheel', 'install'])
def test_pip_keeps_work_alive_after_its_creator_releases_it(tmp_path, operation, pip_runtime):
    python, source = pip_runtime
    (source / 'pip.py').write_text('''import sys
from pathlib import Path
operation, payload = sys.argv[1:]
payload = Path(payload)
print('ready', flush=True)
assert sys.stdin.readline().strip() == 'continue'
if operation == 'wheel':
    (payload / 'candidate.whl').write_bytes(b'complete wheel')
else:
    assert (payload / 'candidate.whl').read_bytes() == b'complete wheel'
print('completed', flush=True)
''')
    area = WorkArea(tmp_path / 'home')
    child = None
    try:
        with area.allocate('source-wheels', reason='local installation finished') as work:
            work.payload.mkdir()
            if operation == 'install':
                (work.payload / 'candidate.whl').write_bytes(b'complete wheel')
            child = subprocess.Popen(
                pip_command(python, (operation, str(work.payload)), work_path=work.path),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            line = child.stdout.readline().strip()
            assert line == 'ready', child.stderr.read() if not line else line
        assert work.cleanup.status == 'deferred'
        assert work.payload.is_dir()
        assert any(item.status == 'deferred' for item in area.collect())
        output, error = child.communicate('continue\n', timeout=15)
        assert child.returncode == 0, error
        assert output.strip() == 'completed'
        assert not work.path.exists()
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.communicate(timeout=5)


def test_a_late_pip_process_cannot_recreate_released_work(tmp_path, pip_runtime):
    python, modules = pip_runtime
    marker = tmp_path / 'pip-started'
    (modules / 'pip.py').write_text(f'from pathlib import Path; Path({str(marker)!r}).touch()')
    area = WorkArea(tmp_path / 'home')
    with area.allocate('source-wheels', reason='local installation finished') as work:
        work.payload.mkdir()
        command = pip_command(python, ('wheel',), work_path=work.path)
    child = subprocess.run(command, capture_output=True, text=True, timeout=15)
    assert child.returncode != 0
    assert not marker.exists()
    assert not work.path.exists()


def test_pip_outlives_a_killed_parent_without_losing_its_wheel_directory(tmp_path, pip_runtime):
    python, modules = pip_runtime
    ready, release, finished = (tmp_path / name for name in ('ready', 'release', 'finished'))
    (modules / 'pip.py').write_text('''import sys, time
from pathlib import Path
payload, ready, release, finished = map(Path, sys.argv[1:])
ready.touch()
deadline = time.monotonic() + 15
while not release.exists():
    if time.monotonic() > deadline:
        raise TimeoutError('test did not release pip')
    time.sleep(0.02)
(payload / 'wheel.whl').write_bytes(b'complete')
finished.touch()
''')
    owner = tmp_path / 'home'
    code = '''import os, subprocess, sys
from pathlib import Path
from daecore.package_install import pip_command
from daecore.work import WorkArea
home, python, ready, release, finished = map(Path, sys.argv[1:])
with WorkArea(home).allocate('source-wheels', work_id='a' * 32, reason='build finished') as work:
    work.payload.mkdir()
    subprocess.Popen(pip_command(str(python), tuple(map(str, (work.payload, ready, release, finished))), work_path=work.path),
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sys.stdin.readline()
'''
    parent = subprocess.Popen([sys.executable, '-c', code, str(owner), python, str(ready), str(release), str(finished)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    work = owner / 'work' / ('source-wheels-' + 'a' * 32)
    try:
        deadline = time.monotonic() + 10
        while not ready.exists() and parent.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists()
        parent.kill()
        parent.communicate(timeout=5)
        assert WorkArea(owner).collect_released(work).status == 'deferred'
        assert (work / 'payload').is_dir()
        release.touch()
        deadline = time.monotonic() + 10
        while work.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert finished.exists()
        assert not work.exists()
    finally:
        release.touch()
        if parent.poll() is None:
            parent.kill()
            parent.communicate(timeout=5)


def test_work_protection_preserves_real_pip_build_and_install(tmp_path):
    """A local no-dependency backend needs no network or installed-runtime changes."""
    source = tmp_path / 'project'
    source.mkdir()
    (source / 'pyproject.toml').write_text('''[build-system]
requires = []
build-backend = "backend"
backend-path = ["."]
''')
    (source / 'backend.py').write_text('''from pathlib import Path
from zipfile import ZipFile
def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    name = 'work_fixture-1.0-py3-none-any.whl'
    with ZipFile(Path(wheel_directory) / name, 'w') as archive:
        archive.writestr('work_fixture.py', 'VALUE = 42\\n')
        archive.writestr('work_fixture-1.0.dist-info/METADATA', 'Metadata-Version: 2.1\\nName: work-fixture\\nVersion: 1.0\\n')
        archive.writestr('work_fixture-1.0.dist-info/WHEEL', 'Wheel-Version: 1.0\\nGenerator: test\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n')
        archive.writestr('work_fixture-1.0.dist-info/RECORD', '')
    return name
''')
    environment = {**os.environ, 'PIP_NO_INDEX': '1', 'PIP_NO_CACHE_DIR': '1',
                   'PIP_DISABLE_PIP_VERSION_CHECK': '1'}
    target = tmp_path / 'installed'
    with WorkArea(tmp_path / 'home').allocate('source-wheels', reason='fixture installation finished') as work:
        work.payload.mkdir()
        build = subprocess.run(pip_command(sys.executable, (
            'wheel', '--no-deps', '--no-build-isolation', '-w', str(work.payload), str(source),
        ), work_path=work.path), env=environment, capture_output=True, text=True, timeout=30)
        assert build.returncode == 0, build.stdout + build.stderr
        [wheel] = work.payload.glob('*.whl')
        install = subprocess.run(pip_command(sys.executable, (
            'install', '--no-deps', '--target', str(target), str(wheel),
        ), work_path=work.path), env=environment, capture_output=True, text=True, timeout=30)
        assert install.returncode == 0, install.stdout + install.stderr
        assert (target / 'work_fixture.py').read_text() == 'VALUE = 42\n'
    assert not work.path.exists()
